# native9d: spin audit, selection inputs and merge note

Engine state: branch `reassess-9d-20261206` at 2266c78 (= `origin/reassess-sporc-20261121`).

## How spins reach the 4D likelihood now

Every channel returns weighted draws (m1, m2, c1, c2) from frozen keys. The
columns c1 and c2 are aligned spin components. Channels are concatenated in
`two_channel_pl_demo.py:519-590`. Model names map to channels in
`hier_map_laplace.py:70-76`.

chi_eff is formed once, in `native4d_population.mc_eta_chieff`
(`native4d_population.py:193-196`), as (m1 c1 + m2 c2)/(m1 + m2).
`event_inner` (`native4d_population.py:207-216`) appends z on Gauss-Legendre
nodes in log Mc_det and calls `native4d_likelihood.log_likelihood`.

| Channel | Spin content of a draw | Generated at | Missing for six Cartesian components |
|---|---|---|---|
| A, natal 1g | magnitude a ~ TN(0, spin_chi) on [0, 1]; after the cascade c_i = a_i cos t_i with cos t_i ~ U[-1, 1] | `two_channel_pl_demo.py:156-166` | azimuths phi1, phi2; a and cos t are not kept separately |
| Cascade remnants | magnitude from the aligned Barausse-Rezzolla fit; same post-hoc isotropic tilt as A | `backup_particle_mc.py:2018-2036`, `src/.../remnants/spin.py:78` | azimuths; remnant magnitude and kick assume aligned spins while the tilt is isotropic |
| Field B (NULL, B_b, B_c, B_d) | one chi ~ N(mu_chiB, sig_chiB), clipped to 0.99, written to both columns | `two_channel_demo.py:34-35` | magnitudes, tilts, azimuths; only a chi_eff law exists |
| Bmix | same spin law as B, new mass law | `two_channel_pl_demo.py:298-308` | as B |
| C in B_c (pl), B_d (gauss) | chi_eff ~ N(0, C_CHI_SIG) in both columns (0.2 for B_c, 0.1 for B_d) | `two_channel_pl_demo.py:346-347` | everything |
| C in B_b (alignedseed cascade) | moment-matched chi_eff Gaussian from generation-tilt moments (g = 1 aligned, g >= 2 isotropic) | `two_channel_pl_demo.py:216-240`, `backup_particle_mc.py:1223-1247` | explicit tilts per generation, azimuths |
| NULLG | as NULL; g(eta) changes only the pairing rate | `backup_particle_mc.py:842-852` | as NULL |

## What a 9D path needs

1. Each channel must emit (s1x, s1y, s1z, s2x, s2y, s2z). Draws must stay
   reparameterised from frozen keys so gradients survive.
2. The 9D fits have no mass on aligned or zero spins. Their support requires
   |s_i| > 0 and nonzero total transverse spin T. A draw with both in-plane
   spins zero, such as today's field channel, gets log L = -inf.
3. `event_inner` hard-codes three non-z coordinates (`native4d_population.py:212`).
   The z change of variables to log Mc_det still applies.
4. The per-event log Mc_det windows (`native4d_event_tables.py`) must be rebuilt
   from the 9D fits.
5. Cost per (draw, node) rises. The 9D term evaluates up to 64 Gaussian
   components and 400 to 800 trees.

## Modelling choices for the user

1. Field B: keep a chi_eff Gaussian and draw hidden components from a reference
   conditional, or switch to component magnitudes and tilts.
2. Channel C (B_c, B_d): match the chi_eff width, or replace it with magnitudes
   and isotropic tilts.
3. Natal A: magnitude law (TN(spin_chi) or other), tilt law, and whether B_b's
   g = 1 seeds stay exactly aligned (they would sit outside the 9D support).
4. Remnants: aligned remnant fit with post-hoc isotropic tilt, or the vector
   remnant path (`backup_particle_mc.py:2037-2061`); and the direction law in
   later pairings.
5. Azimuths: phi1 and phi2 independent uniform, or a phi12 law; any correlation
   with tilts.
6. Reference frequency: the fits use the 20 Hz L frame. Either assign
   population spins at 20 Hz or evolve tilts and phi12 by precession.
7. Selection: keep it spin independent, or reweight injections with spins.
8. B_b: hard tilt draws per generation, or the current moment-matched Gaussian.

## Selection inputs on cardassia

The 4D selection does not depend on spin. `ZSelection` reads
`inputs/combined_pdet_grid_mmin2_refinedz.npz`. `InjectionSelection` reads
`inputs/derived/gwtc5_o4ab_found.npz`, which has no spin columns.

| File (under `~/20261120-hier-reassess/inputs/`) | Size | Content |
|---|---|---|
| `gwtc5_mixture-semi_o1_o2-real_o3_o4a_o4b-polar_spins_20260410130052UTC-clipped.hdf` | 1.14 GB | 2,504,653 O1-O4b injections; per-injection `weights`; spin magnitudes, polar and azimuthal angles; joint `lnpdraw` over masses, z and all six spin angles; per-pipeline FAR for O3, O4a, O4b |
| `gwtc5_o4ab_samples-rpo4ab-1366933504-55469568-clipped.hdf` | 2.94 GB | O4a+O4b sensitivity samples (source of the derived found set) |
| `derived/gwtc5_o4ab_found.npz` | 40 MB | 986,829 found O4a/O4b injections; m1, m2, z, lnpdraw_m1m2z, weights, run; no spins |
| `derived/gwtc5_spin_draw_tables.npz` | 29 kB | tabulated spin magnitude and polar-angle draw densities (400 nodes) |
| `o3/endo3_bbhpop-LIGO-T2100113-v12-1238166018-15843600.hdf5` | 49 MB | O3 BBH injections |
| `combined_pdet_grid_mmin2_refinedz.npz` | 1.1 MB | pdet(m1, m2, z) grid used now |

The mixture file has what a 9D selection needs: O1-O4b, per-run mixture weights,
and the full spin draw density. Its spin reference frequency is not recorded in
the fields listed; check it before use. Copies of the mixture and pdet grids
also sit in `~/20260613-Me-RebootAuto/data/gwtc5/`.

## Merging the path-weighted cascade

`origin/reassess-exactweight-20261128` shares merge base 0fde60f with this branch.
It adds `red_team/pathweight_cascade.py`, `demo/inference/hier_nuts.py`,
`pathweight_gates.py`, `bias_laplace*.py` and `bs_nuts_*`. It edits
`two_channel_pl_demo.py` (+121, `make_sampler_A_pathweight`),
`backup_particle_mc.py` (+37) and `hier_map_laplace.py` (+53).

A trial `git merge-tree` reports three conflicts, all in `hier_map_laplace.py`:
module globals near line 62, the `configure` signature (next to sporc's
`FIELD_SEED`), and `build()` (sporc's `load_catalog` and `thin`). The other files
merge without conflict. `hier_nuts.py` would need sporc's `build` signature.
Its spin handling matches this branch: aligned remnant fit, post-hoc isotropic
tilt, four-column records.
