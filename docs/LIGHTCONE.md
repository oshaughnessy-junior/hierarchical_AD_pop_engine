# Light-cone layer

`hierarchical_ad_pop_engine.lightcone` turns a bank of solver output into the mergers
visible on our past light cone. The bank is a set of environments and the mergers each
one produces, with the time of every merger. Cosmic history is applied afterwards, so
one bank serves many formation histories, environment distributions and cosmologies.

## What it computes

For merger atom `a` from environment `e`, drawn from proposal density `q`, the comoving
merger rate at redshift `z` is

    R_a(z) = w_a psi(z_f) p(env_e | z_f) / (E q(env_e)),    t(z_f) = t(z) - age_a

and the detector sees `dN_a/(dt_det dz) = R_a(z) (dVc/dz)/(1+z)`. Here `w_a` is the
number of mergers the atom stands for in one environment, `psi` is the comoving
formation rate of environments and `E` is the number of environments in the bank.

This differs from `universe.py`, which multiplies the response by a fixed merger-rate
profile. There, mergers have no delay, the escape-speed distribution is the same at all
redshifts, and escape speed is the only environment property.

## Conventions

- `EnvBatch.log_q` is a density per unit **natural log** of each property that has a
  factor in `EnvironmentPopulation`. Derived properties need no factor.
- For a quadrature grid use `log_q = grid_log_q(widths)`, not zero. Zero would average
  the density over the grid instead of integrating it.
- Ages are in Gyr and formation rates in Gpc^-3 yr^-1, both in the source frame.
- Atoms with `has_clock=False` are refused unless the cone has `delays=False`.
- Turn on `jax_enable_x64` before comparing small differences.

## Using it

```python
env = star_cluster_batch(mass, r_half, log_q)
atoms = flatten(ClockedCoagulation(n_max=256).solve(theta, env, key))
cone = LightCone(
    MadauRate(log_r0=0.0),
    EnvironmentPopulation((PowerLaw("mass", -2.0, 1e4, 1e8),
                           LogNormal("r_half", 0.4, 0.5, slope=-0.5))))
cone.merger_rate(atoms, env, z)                    # Gpc^-3 yr^-1 at each z
cone.expected_count(atoms, env, pdet, t_obs)       # Poisson mean
cone.log_likelihood(atoms, env, event_log_like, pdet, t_obs)
draw_catalog(cone, atoms, env, seed=0, t_obs=1.0)  # one synthetic universe
```

All of these except `draw_catalog` are differentiable in the formation history,
environment distribution and cosmology. `demo/lightcone/star_cluster_universe.py` is a
complete example.

Several formation channels are separate banks. Add their rates and expected counts.

## When to rebuild the bank

- `proposal_check(env, z_form)` returns the effective number of environments under the
  target population and the mean of `p/q`. The mean should be 1.
- `rate_ess(atoms, env, z, select)` counts the effective environments behind a rate.
  Check it for the tail you care about. In the demo with 3,000 clusters, about 2,200
  support the total local rate but only about 10 support mergers with `m1 > 60`.

## Thinning a bank

`thin(atoms, env, references, n_keep, seed)` keeps each merger with a probability set by
its largest share of the rate in the reference populations, and reweights the survivors.
Rates stay unbiased for any population. Mergers with `m1 > 60` or with a parent of
generation 3 or higher are always kept. Keep the whole `EnvBatch`.

The result stores the references and the inclusion probabilities. Run `check_thinning`
with a population that is **not** a reference, and reject the bank if `ess_ratio` is below
0.9 for all mergers or for `m1 > 60`. Measured for an outside population at z = 0, 1, 2:

| Bank | Kept | Lowest ESS ratio, all | Remnant parent | `m1 > 60` |
|---|---|---|---|---|
| `PairFlowSolver`, 600 clusters, 1.8 million mergers | 5.5% | 0.98 | 0.97 | 1.00 |
| `ClockedCoagulation`, 10,000 clusters, 0.76 million mergers | 20.5% | 0.89 | 0.87 | 1.00 |

Thinning helps when environments hold many mergers each. The exact solver has about 76
per cluster here, so there is little to remove.

## Solvers

`PairFlowSolver` is the production solver and is differentiable. `ClockedCoagulation` is
the exact reference: it simulates each environment one merger at a time in physical time.
Both use the published recoil and radiated-mass fits, can keep every remnant, and let
clusters expand as they evolve, which lowers the escape speed and slows encounters.

With 1,500 star clusters in common, the two give the same merger rate at z = 0, 1 and 2 to
0.5%, the same rate with a remnant parent to 1.5%, and agree within errors of 5 to 7% for
parents of generation 3 or higher.

## Solver settings for a bank

One environment with an escape speed of 300 km/s, 20,000 black holes, 91% of them
merged away by 13.8 Gyr in the mean-field limit. Cost is on 4 CPU cores. The last column is mergers with
`m1 > 60` per 10,000 black holes; the exact solver gives 16.9 +- 0.2, and that value does
not change between 256 and 2,048 simulated black holes.

| `n_seed`, `births`, `n_steps` | ms per environment | All mergers vs exact | `m1 > 60` |
|---|---|---|---|
| 512, 32, 96 (default) | 16 | within 0.1% at 1000 km/s | 16.4 +- 0.5 |
| 512, 32, 192 | not timed | not measured | 16.7 +- 0.2 |
| 256, 16, 96 | 8.5 | within 0.1% | 16.0 +- 0.2 |
| 128, 8, 48 | 1.5 | -0.1% | 15.5 +- 0.2 |
| 64, 4, 48 | 0.8 | -0.4% | 14.0 +- 0.2 |

Over a population of clusters, small settings give about 11 times more effective
environments per core hour for the total rate, but at most 1.5 times more above 60 Msun,
where the number of sampled heavy mergers is the limit. Use 128, 8, 48 when the total rate
and generation 2 are the target. Keep 512 seeds when the mass tail is.

## Star clusters fitted to CMC

`cmc_cluster_batch` adds the black holes that clusters eject unmerged. In 8 CMC models
with black-hole counts, 70 to 95% of those lost after 0.1 Gyr never merged. The model:

- Black holes leave at a rate `0.151 N / t_rh(t)`, fitted to those counts.
- One merger happens per `7.1 (v_esc / 100 km/s)^-1.02 (Z / 0.0002)^0.06` black holes lost.
- About half of the mergers happen inside the cluster, and 80% at 213 km/s. Only those can
  leave a remnant behind.
- An unmerged ejection removes the lighter member of an encounter.

Write ``D = removed_per_merger`` for the total number lost per merger (minimum two)
and ``R = removal_rate`` for the initial fractional removal rate. For retention probability
``p`` including the inside fraction, the unmerged losses per merger must be ``D - 2 + p``.
The reference solver proposes at rate ``R N / (1 + t/t_expand)``. Each proposal merges
with probability ``1/D``, does nothing with probability ``(1-p)/D``, and otherwise ejects
the lighter member. The expected removal is exactly one per proposal until fewer
than two particles remain. PairFlow estimates ``p`` from the sampled flow at each step.
Ordinary clusters can still set ``event_rate`` and ``loss_per_merger`` separately.
Supply ``metallicity`` directly or via ``extras``, never both. Its default is 0.002.
The natal mass cutoff remains a separate input (``extras["m_max"]``).

The merger constants are fitted to the total counts of 173 public CMC models
([Zenodo 20739155](https://zenodo.org/records/20739155), CC BY 4.0; grid of
[Kremer et al. 2020](https://arxiv.org/abs/1911.00018) and later additions). One model
(N = 8e5, 0.5 pc, 2 kpc, Z = 0.0002) lists no ejected mergers and is left out.

### Reproducing the count check and table

Download both original merger lists from the Zenodo record above. From the repository
root in the engine environment run

```sh
PYTHONPATH=src python demo/lightcone/check_cmc.py \
  BBHmergers_CMC_metallicitygrid_old.dat BBHmergers_CMC_metallicitygrid_new.dat --simulate
```

The script verifies the release checksums, excludes model 3, and cuts at 13.8 Gyr.
It assumes ``M = 0.603 N`` solar masses and ``r_half = 0.82 r_vir``. For IDs 149 and
177 the recorded size is 1. We interpret these two as the 10-million-star models
in the calibration. For the other entries the size unit is 100,000 stars.
Of 128 models with at least 20 mergers, 121 fall within 30% of the default count.
An independent unweighted least-squares fit of log removed per merger on that subset
gives 7.171, -1.001 and 0.0602 for the normalization and two exponents. We retain the
original calibration (7.12, -1.02, 0.061). This check holds the removal and expansion
rates fixed. The merger lists alone do not measure the evolving black-hole inventory.

### Limits of the calibration

1. **Metallicity: 0.0002 to 0.025.** The black-hole counts behind the removal rate come
   from Z = 0.0002 only. Fitted below Z = 0.01, the model predicts 10 to 23% too many
   mergers above it.
2. **Escape speed: 21 to 213 km/s, and only two models lie above 171 km/s.** Both have
   1e7 stars and the fit gives 1.5 times their mergers (1.6 times when they are held out).
   In this range, 94% of models with at least 20 mergers are within 30%. Above it, treat
   the scalings as free parameters with wide priors.
3. **The hierarchical share depends strongly on natal spin.** CMC black holes are born
   without spin. At 120 km/s (N = 1.6e6) the updated zero-spin model gives 17.7% of mergers a
   remnant parent, and 10.5% for half-normal spins of scale 0.1. CMC has 17.1%.

### Hierarchical mergers against CMC

`CMC_PAIRING` is the pairing law `(m1 + m2)^7 q^2`. The exponents were chosen on the
remnant shares and the `m1 > 60` tail of eight cluster sizes at Z <= 0.002, with natal masses
`m^-0.6` on 5 to 40.5 Msun and zero spin. Exponents of 6 to 8 on the total mass do about
as well, so vary them in a fit. Model at Z = 0.0006, CMC averaged over Z <= 0.002:

| Stars, virial radius | `v_esc` | Remnant parent, model | CMC | `m1 > 60`, model | CMC |
|---|---|---|---|---|---|
| 8e5, 2 pc | 60 | 10.6% | 6.7% | 5.4% | 5.4% |
| 8e5, 1 pc | 85 | 13.7% | 13.4% | 5.0% | 5.5% |
| 8e5, 0.5 pc | 120 | 18.0% | 14.8% | 5.6% | 4.2% |
| 1.6e6, 1 pc | 120 | 17.7% | 17.1% | 5.8% | 7.3% |
| 1.6e6, 0.5 pc | 170 | 24.8% | 23.8% | 6.4% | 4.6% |
| 3.2e6, 1 pc | 170 | 25.1% | 26.5% | 7.3% | 8.6% |
| 1e7, 2 pc | 213 | 34.0% | 33.1% | 12.6% | 14.9% |

Each row pools mergers from 64 simulated clusters at ``n_max=1024``. For this steep
kernel use at least 1,024 particles and check convergence for the observable of
interest. In a separate 213 km/s run (64 clusters, seed 87), increasing ``n_max``
from 1,024 to 2,048 changed the remnant share from 33.44% to 33.48% and the heavy
share from 12.81% to 12.72%. The default 256 gave 34.11% and 13.84%.

Sizes and metallicities not used to choose the pairing law, with 48 simulated clusters
each at ``n_max=1024``, zero spin and statistical errors of 0.5% or less:

| Stars, virial radius | Z, model (CMC range) | Natal cutoff | Remnant parent, model | CMC |
|---|---|---|---|---|
| 1.6e6, 2 pc | 0.0006 (to 0.002) | 40.5 | 13.6% | 11.5% |
| 1.6e6, 4 pc | 0.0006 (to 0.002) | 40.5 | 11.4% | 6.5% |
| 3.2e6, 2 pc | 0.0006 (to 0.002) | 40.5 | 17.8% | 20.7% |
| 8e5, 1 pc | 0.008 (0.0063 to 0.011) | 26 | 12.9% | 14.0% |
| 1.6e6, 1 pc | 0.008 (0.0063 to 0.011) | 26 | 16.8% | 19.3% |
| 1.6e6, 1 pc | 0.02 | 15 | 16.7% | 20.2% |
| 3.2e6, 1 pc | 0.02 | 15 | 23.6% | 28.7% |
| 1e7, 2 pc | 0.02 | 15 | 30.3% | 35.1% |

Seven of eight are within 25%. Loose clusters (1.6e6, 4 pc) come out 75% too high, so
use the hierarchical share there with care.

Why a steep law: the recoil fits keep the same fraction of remnants as CMC, event by
event (for example 86.0% in both for first-generation mergers at 100 to 140 km/s). The
shallower `(m1 + m2)^2` paired black holes of too unequal mass (median ratio 0.58 against
0.87 in CMC), so recoils were too large and too few remnants stayed.

The natal masses must follow metallicity. The upper end for first-generation members of
CMC mergers is about 42 Msun at Z = 0.002, 28 at 0.0063, 21 at 0.011 and 15 at 0.02, apart
from rare products of stellar collisions.

### Above 213 km/s: runaway growth and the encounter limit

Under this steep law one black hole can take most encounters of a fast cluster. In 96
simulated clusters at 216 to 585 km/s, drawn towards those with many heavy mergers, the
heaviest black hole reached a median of 1.3e4 Msun. The public CMC set has no cluster this
fast, so nothing here says whether that is right.

`theta["max_encounter_ratio"]` bounds it: no black hole meets others more than that many
times as often as the average black hole of its cluster. It is off by default. Use it to
bracket the uncertainty. The table uses the same 96 clusters, each with its full number of
black holes (`n_max=12288`), weighted to an illustrative population above 213 km/s:

| Quantity | No limit | Limit 10 | Ratio |
|---|---|---|---|
| Median heaviest black hole (unweighted) | 12,600 Msun | 560 Msun | |
| `m1 > 60` share, z = 0 | 3.2 +- 0.8% | 4.0 +- 0.9% | 1.25 +- 0.14 |
| `m1 > 60` share, z = 1 | 13.0 +- 2.0% | 8.8 +- 1.3% | 0.67 +- 0.06 |
| `m1 > 200` share, z = 1 | 6.7 +- 1.5% | 0.8 +- 0.2% | 0.12 +- 0.02 |

Total rates agree within 1%. A limit of 10 leaves the calibrated clusters nearly as they
were: the remnant share at 213 km/s is 32.5 +- 0.2% against 33.2 +- 0.3% without it, and the
`m1 > 60` share 13.0% against 12.6%. A limit of 5 lowers that remnant share to 30.5%, and 3
to 27.5% (CMC: 33.1%), so CMC disfavours limits well below 10.

Without the limit, use the full number of black holes above 213 km/s. `n_max=1024` gives a
rate above 60 Msun that is 1.38 +- 0.11 times too high at z = 0 and 1.14 +- 0.06 at z = 1.
With a limit of 10 these ratios are 0.93 +- 0.16 and 0.93 +- 0.04.

`PairFlowSolver` models these clusters too. Set `mass_bins=16` for `CMC_PAIRING`. It is a
mean-field solver: in clusters with escape speeds of 120 km/s and above, single runs can run
away because rare heavy black holes take most encounters, and results at 185 and 213 km/s
are wrong. Use `solve_with_report`, and redo environments whose `max_capped` is close to 1
with `ClockedCoagulation`. Use `ClockedCoagulation` throughout above 140 km/s.

## Limits

- Gradients with respect to natal masses, spins and the pairing kernel need
  `PairFlowSolver`. The reference solver is not differentiable in them.
- The merger time is the encounter time. There is no gravitational-wave inspiral delay,
  no binary-single exchange and no ejected binaries that merge later.
- `star_cluster_batch` is a scaling relation with no ejection of black holes that never
  merge. It overpredicts merger counts by about 2.5 against CMC. Use `cmc_cluster_batch`
  for absolute rates, within its range.
- Each atom is carried at every redshift node, so the cost is atoms times `n_z`.
