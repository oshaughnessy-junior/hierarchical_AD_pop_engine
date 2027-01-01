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

## Limits

- Gradients with respect to natal masses, spins and the pairing kernel need
  `PairFlowSolver`. The reference solver is not differentiable in them.
- The merger time is the encounter time. There is no gravitational-wave inspiral delay,
  no binary-single exchange and no ejected binaries that merge later.
- `star_cluster_batch` is a scaling relation. Calibrate it against
  cluster models before using absolute rates. `n_relax` sets only when mergers happen.
  The model has no dynamical ejection of black holes that never merge, so with the default
  `bh_per_msun`, which counts all black holes formed, it overpredicts the merger count.
- Each atom is carried at every redshift node, so the cost is atoms times `n_z`.
