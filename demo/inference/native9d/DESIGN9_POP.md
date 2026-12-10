# native9d phase 2: component spins in the B-series

Opt-in `hier_map_laplace.py --likelihood native9d`. Without the flag the 4D
path runs unchanged (see the regression check in GATES9.md).

## Spin models (user choices, 2026-12-06)

| Channel | Magnitude | Tilt | Azimuth | Parameters |
|---|---|---|---|---|
| Field B, Bmix | bounded exponential on [0, 1], scale lam_B | p(cos t) = (1 + beta_B cos t)/2 | uniform | lam_B in [0.02, 1], beta_B in [-1, 1], shared by both components |
| Channel C (B_c, B_d) | bounded exponential, fixed scale | isotropic | uniform | none |
| Natal A | truncnorm(0, spin_chi) on [0, 1] (unchanged) | isotropic per merger | uniform | spin_chi |
| Cascade remnants | vector-path remnant spin | isotropic per merger | uniform | none |
| B_b first generation | aligned-seed natal law (unchanged) | vMF about L, kappa = 50 | uniform | none |

The bounded exponential is p(a) = exp(-a/lam) / (lam (1 - exp(-1/lam))). Here
lam is the scale of the untruncated law. If the CIT arm uses the truncated mean
instead, map between the two with `spin9d_samplers.mag_moments`.

Spins are assigned in the L frame at the fits' reference frequency (20 Hz). They
are not evolved by precession.

### Fixed values

| Constant | Value | Rule |
|---|---|---|
| Channel C magnitude scale, B_c | 0.7776 | isotropic chi_eff sd = 0.2 for q ~ Beta(4, 1) |
| Channel C magnitude scale, B_d | 0.1794 | isotropic chi_eff sd = 0.1 for q ~ Beta(6, 1) |
| B_b first-generation tilt kappa | 50 | median tilt 9.5 deg; nonzero in-plane spin keeps draws inside the fits' support |

### Cascade

The cascades of A and B_b run on the vector path of `particle_mc_jax_soft`
(`Isotropic` orientation, frozen stream `ORIENT_SEED`). Each merger draws one
orientation. The remnant spin and kick use it, and retention is the soft sigmoid
of that path. The record gains four columns: cos t1, cos t2, phi1, phi2,
heavier first. For B_b, `ORIENT_G1_KAPPA` switches first-generation bodies to
vMF tilts during tracing only.

## Draw positions are frozen

Every 9D channel draws positions from frozen keys and a proposal reference set
at build time. The field channel uses importance weights against
(mu_B, sig_B, lam_B, beta_B) at the reference, which the fit loop recentres
with the cascade proposal. Hyperparameters enter only through the weights.

Positions are checked at build: the build evaluates the sampler at two
parameter points and stops if any row moves. B_d is refused, because its channel
C masses are reparametrised in (mu_C, sig_C).

## Event term

    log I_i = log sum_j w_j exp(log I_ij)
    log I_ij = log int dz p(z | kappa) L_i(x_j, z)

kappa is fixed, so log I_ij is computed once per build
(`native9d_population.precompute_log_I_parallel`, 8 single-thread processes).
The z integral uses Gauss-Legendre nodes in log Mc_det, as native4d does. Each
event's window is the 0.05% to 99.95% range of Mc_det over 1000 supported
fit-proposal draws, widened by 25% of its log span on each side. A pair is
skipped when the draw cannot reach the window for z in (0, 2.5], when its mass
ratio lies outside the fit's bounds, or when a spin magnitude exceeds the fit's
cap. Free kappa is refused in this mode.

The default is 32 nodes. Against 64 nodes on wider windows, 32 nodes gives at
most 0.022 per event and 16 nodes gives up to 0.48 (GATES9.md). At n_seed 8000
the precompute takes about 5 min on 8 processes. After it, one lnL costs 20 s,
mostly the vector-path cascade.

## Selection

`InjectionSelection9D` uses the GWTC-5 O1-O4b mixture injections with polar
spins (1.14 GB file). Found means semianalytic SNR > 10 or min FAR < 1/yr, which
keeps 1,578,148 of 2,504,653. The population density at an injection is:

- a cloud-in-cell estimate in (ln m1, ln m2, a1, a2), with 100 x 100 x 11 x 11 cells;
- times the tilt density of each direction-law group;
- times uniform azimuths.

| Run | Spin reference frequency |
|---|---|
| O4a, O4b | 16 Hz (`fref` column of the O4a+O4b sensitivity file, IMRPhenomXPHM) |
| O1, O2, O3 | not recorded in the mixture file, its attributes or the release notes on cardassia |

## Cohort

259 events: the 267 population events minus GW170817, GW190425, GW200105_162426,
GW200115_042309, GW230529_181500, GW190426_152155, GW190814 and GW190917_114630.
The list is in `native9d-scratch/tables/cohort_259.txt` on cardassia.

## Files

| File | Role |
|---|---|
| `spin9d_samplers.py` | 9D channels, spin laws, chi_eff moment map |
| `native9d_population.py` | event tables, z integrals, injection selection |
| `native9d_build.py` | the objective for `hier_map_laplace` |
| `native9d/prep9d.py` | builds tables and the found-injection file |
| `native9d/gates9d.py` | gates G0 to G4 |
| `native9d/chain9d.sh`, `launch9d.sh` | run scripts |
