# Plan: an engine for whole synthetic universes

Started 2027-01-01. This plan covers the work after the version used for the paper.

## Goal

Predict the detected merger population of a universe whose dense environments
differ in escape speed, size, density and formation time. Fit the distribution of
those environments without rerunning the merger cascade at every step.

## Starting point

| State | What it holds |
|---|---|
| `main` (d789282) | The July prototype, 169 commits behind `observables` |
| `reassess-9d-repairs-20261210` (d82632b) | Every later engine branch except a results branch and a spin-filter demo |
| `claude/project-thread-kd15hf` | d82632b, `main`, this plan and `contracts.py` |

New branches start from the third row. Pull requests 2, 3 and 4 bring d82632b into
`main`. Until they merge, new pull requests target this branch.

## What limits the engine today

1. **Cascade settings are module globals.** The cascade behind the population fits is
   `red_team/backup_particle_mc.py`. Exchange mode, the mass-ratio kernel and the
   retention width are globals there, so two configurations cannot safely share a
   process.
2. **The cascade has no clock.** It stops at a chosen depletion fraction. Mergers
   have no time, so the engine cannot delay them after their environment forms.
3. **Escape speed is the only environment axis.** `SyntheticUniverse` integrates over
   `v_esc` alone, and only for the grid solvers. The particle solvers fix `v_esc`
   when they are built and ignore the value passed later.
4. **Redshift is a fixed merger-rate profile.** Environments cannot change with
   formation redshift.
5. **Pair grids are large.** At the default 96 masses and 32 spins there are 9.4
   million ordered pairs. One double-precision array of that size takes 75 MB, or
   1.8 GB for 24 environments at once.
6. **Remnant fits need updating.** The aligned-spin recoil coefficient is 6.0e4 km/s,
   where the published fit has 6.9e3 (arXiv:0904.3541), and `q` multiplies the wrong
   spin. Equal nonspinning masses radiate 1.7% of their mass, where published fits
   give about 4.8%. Escape speed acts only through recoil, so this must be settled
   before any fit to the spread of escape speeds.
   The superkick phase is also fixed at its maximum, and the cross term between mass
   asymmetry and aligned spin is missing.
7. **The cascade needs four numerical repairs.**
   - Natal importance weights bias later generations, so natal masses should be drawn
     from the target distribution, or the weights carried through pairing correctly.
   - Partly used particles merge too rarely.
   - The default step limit can stop a deep cascade short without warning. It should
     raise an error.
   - The remnant-spin fit expects the heavier black hole first, and the aligned path
     does not guarantee that.

## Design

```
EnvBatch -> solver -> MergerAtoms -> light cone -> selection and likelihood
```

The solver runs on a bank of environments and returns weighted mergers. Each has
masses, spins, generations, a weight and an age since its environment formed. The
light-cone layer reweights that bank:

    d2N / (dt_obs dz) = dVc/dz / (1 + z)
        * (1/E) * sum over atoms a of
            w_a * psi(z_f) * p(env_a | z_f) / q(env_a)

Here `E` is the number of environments and `psi` is the number forming per comoving
volume and source-frame time. `z_f` is the redshift one merger age before `z`. `p`
is the model for environment properties and `q` is the density the bank was drawn
from, both per unit natural log of each property. On a deterministic grid,
`1/(E q)` is the cell size.

Changing `p`, `psi`, cosmology or selection reuses the bank and stays
differentiable. Changing natal masses, spins or kernels needs a new solve, unless
the solver also supplies importance weights. The effective sample size of `p/q`
shows when a bank no longer covers the model.

The arrays and their rules are in `src/hierarchical_ad_pop_engine/contracts.py`.

## Work in parallel

| Work | Owns | First result |
|---|---|---|
| Review | Reference outputs at the paper's engine version, list of failing tests | Frozen cascade outputs at fixed keys |
| Solver speed | Cascade and grid solvers | A solver object with explicit settings, then batches of environments, then a clock |
| Light cone | New `lightcone/` package | Bank reweighting with formation delay |
| Plan | `contracts.py`, this file, merge order | This document |

Only the solver work edits `red_team/backup_particle_mc.py`. Changes to
`contracts.py` go through the plan.

## Test baseline

At d82632b, 517 engine tests pass, 9 fail, 6 are skipped and 8 fail as expected. All
nine failures come from installed packages: six in `test_mc_distribution_log_prob.py`
from Equinox 0.13.8, and three in `test_gwkokab_sampled_bridge.py` because the PyPI
`gwkokab` lacks `inference.event_likelihoods`. Run `test_misalignment_invariants.py`
alone on a 15 GB machine, and put `tests` on `PYTHONPATH` for
`test_redteam_Nx_parity.py`.

`tests/test_paper_engine_reference.py` holds the old cascade to outputs frozen at
1059af0. Those outputs include its known errors, so they check refactoring, not
physics.

## Milestones and how each is accepted

1. **Same answers, explicit settings.** With the legacy remnant option, the solver
   object reproduces the frozen outputs bit for bit at fixed keys. Published fits are
   the default for new work and are checked against published values.
   Ejection can be switched off by name. A large escape speed does not stand in for
   that: at 1000 km/s the old recoil fit still ejects many second-generation remnants.
2. **Batches of environments.** A batch matches one-at-a-time solves. Time and peak
   memory are reported for 1, 24 and 256 environments.
3. **Merger ages.** The clocked cascade matches an independent reference solver in
   total mergers and age distribution, within Monte Carlo error.
4. **One environment, no delay.** The light cone reproduces `DeltaFormation`.
5. **A full universe.** A mock with a known spread of escape speeds and formation
   times is recovered. Gradients match finite differences. The bank is rebuilt
   whenever the effective sample size falls below a stated floor.
6. **Real selection and events.** The existing per-event likelihood and selection
   code accept light-cone output.

Milestones 1 and 4 can proceed together. Milestone 5 needs 2, 3 and 4.

## Physics choices to settle

- Which properties vary first. The proposal is escape speed, number of black holes
  and rate constant, with metallicity carried in `extras`.
- Whether escape speed changes during an environment's life. The first version holds
  it fixed.
- How black holes are replenished. The cascade has an optional steady supply, but the
  first version treats each environment as formed once.
- Whether natal masses depend on metallicity. If so, natal parameters become
  per-environment inputs to the solver.

## Compute

| Work | Machine | Why |
|---|---|---|
| Tests, contracts, milestones 1, 3 and 4 | Any CPU machine | Small grids |
| Banks from the particle cascade | Many independent CPU jobs | Its sequential scan gains nothing from a GPU: 1.4 s on an A100 against 1.5 s on two CPU threads |
| Batched grid solves, milestone 2 | One large-memory GPU | Pair grids are dense and parallel |
| Fits with event likelihoods, milestone 6 | GPU | The 4D likelihood took 1.7 s on an A100 against 41 s on four CPU cores |

The timings are from November 2026 fits with the current engine. Banks use synthetic
environments and carry no event data, so they can run on shared pools. Event tables
stay on machines cleared for them.

Solver timings on four CPU cores, isotropic spins, from PR 7:

| Solver | Environments at once | Value | Value and gradient | Peak memory |
|---|---|---|---|---|
| New cascade | 1 | 0.03 s | 0.08 s | 0.5 GB |
| New cascade | 24 | 0.53 s | 1.3 s | 0.8 GB |
| New cascade | 256 | 5.2 s | 18.5 s | 0.95 GB |
| Earlier cascade, in a loop | 24 | 1.23 s | 5.8 s | 0.6 GB |

Cost grows in proportion to the number of environments, and memory levels off because
environments are solved in groups. A GPU timing is still needed.

Bank sizes on four CPU cores. Only the first row is measured in full. The others are
extrapolated from small runs.

| Bank | Solver | Environments | Mergers stored | Time | Size |
|---|---|---|---|---|---|
| Test | Clocked reference | 30,000 | 1.7 million | 18 s | 75 MB |
| One population model | Clocked reference | 300,000 | 17 million | 3 to 5 min | 0.75 GB |
| One population model | New cascade | 300,000 | 920 million | 2.5 h | 40 GB, or 2 GB thinned |

For 500 population models that is about 150 core hours with the reference solver and
5,000 with the new cascade. Use the reference solver for banks unless gradients in
natal or kernel parameters are needed. The new cascade stores 3,072 mergers per
environment by default.

Smaller settings of the new cascade (128 slots, 8 births, 48 steps) give about 11 times
more effective environments per core hour for total rates, with 0.1% bias. They are not
safe for heavy mergers: above 60 solar masses at 300 km/s they come out about 8% low, and
256 slots about 5% low. Use them for totals and keep 512 slots for the heavy tail.

Each job thins its own part of a bank before returning it. In a test on 1.8 million
mergers, keeping 5.5% left at least 96% of the effective environments and changed
rates by about 1%.

Mergers above 60 solar masses set the size. The test bank has 22,000 effective
environments for the total local rate but only 93 for that tail. Neither solver has
exchange interactions in this mode, and the cluster scalings had to be calibrated
against 173 public cluster models ([Zenodo 20739155](https://zenodo.org/records/20739155),
metallicities 0.0002 to 0.025, initial escape speeds 21 to 213 km/s). Status:

- **Counts:** within 30% for 94% of the models with 20 or more mergers, once black holes
  ejected before they merge are included. The two largest clusters get 1.5 times too many.
- **Hierarchical shares:** a pairing law `(m1+m2)^7 q^2` with zero natal spin matches the
  share with a remnant parent from 85 to 213 km/s, and roughly the share above 60 solar
  masses (12.6% against 14.9% at 213 km/s). On models not used to choose it, 7 of 8
  shares agree within 25%. Loose clusters come out 75% too high.
- **To vary in the grid:** mass exponent 6 to 8, natal spin, and an upper natal mass that
  falls with metallicity.
- **Above 213 km/s:** nothing to calibrate against. The scalings are free parameters with
  wide priors.

The new cascade supports the calibrated clusters. With the steep pairing law it agrees with
the clocked reference solver up to 120 km/s. At 213 km/s it fails, because rare heavy
black holes should meet partners one at a time and the mean-field equations do not describe
that. Use the clocked reference solver there, with
`n_max` of at least 1024: at 213 km/s the default of 256 gives 13.8% of mergers above 60
solar masses, against 12.7% at 2048.

## Grid size, from a pilot

A pilot with 12 models of 4,096 clusters each, on the clocked reference solver with `n_max`
1024, replaces the 500-model estimate above. One model costs about 350 core seconds.

- **Done, at or below 213 km/s:** 24 models of 12,000 clusters with `n_max` 1024, in 5.9 core
  hours. Across models the local share above 60 solar masses runs from 0.52 to 1.23% and the
  share with a remnant parent from 11.3 to 19.9%. These shares describe only such clusters.
- **Interpolation there:** a quadratic in the three parameters, plus a cubic term in natal
  spin, predicts left-out models within 1.8%. The cubic term was chosen after seeing them,
  so it still needs an independent test.
- **Not started, above 213 km/s:** the same 24 models for faster clusters, following every
  black hole at 7.3 core seconds per cluster instead of 0.08. With `n_max` 1024 these
  clusters give 1.40 ± 0.10 times too many local mergers above 60 solar masses.
- **Growth of one black hole:** without a limit, the median heaviest black hole there reaches
  12,600 solar masses. PR 10 adds an optional limit, `max_encounter_ratio`. At 10 times the
  average encounter rate it lowers that to 560 solar masses, leaves the calibrated clusters
  nearly unchanged, and changes the rate above 60 by 1.25 ± 0.14 at z = 0 and 0.67 ± 0.06 at
  z = 1. Running both versions takes about 145 core hours.
- **Main weakness:** 69% of the local rate above 60 solar masses comes from clusters faster
  than 213 km/s, where nothing is calibrated. That share comes from the pilot with `n_max`
  1024, so it is probably too high. The fast set
  must vary that physics, and a fit in those parameters is untested.

Use the same clusters and seeds in every model. Changing cluster masses, radii or formation
history needs no new runs.

## Merge status

PRs 5 (this plan), 7 (solvers), 6 (light cone) and 8 (cluster calibration) are merged into
`reassess-9d-repairs-20261210`. PRs 2, 3 and 4 still carry that branch into `main`.
