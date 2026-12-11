# native9d likelihood repairs (2026-12-10)

Three defects in the population9 fits are repaired in the event tables. The
source audit is upstream's (gw-event-likelihood-fits @b051e7d). Tables, grids
and coefficients stay outside this repository.

## What is repaired

| Repair | Events | Change |
|---|---|---|
| Distance divisor | 9 (plus 2 that also get a new waveform fit) | D_L^2 replaced by the source-frame merger-rate density of the released prior |
| Mass support | 128 | log L = -inf outside detector-frame total mass 60 to 400 |
| Waveform | 20 | upstream's replacement fit, evaluated by `cartesian9d_likelihood.py` |

The distance and support repairs keep the event's targeted draws. A replaced
fit gets new draws: 8192 points resampled from likelihood times a proposal
prior that puts half of its spin magnitudes near zero.

## Scripts

| Script | Role |
|---|---|
| `build_repairs.py` | writes repaired tables and targeted draws under new names |
| `gates_repairs.py` | gates R1 to R4 below |
| `repair_impact.py`, `summarize_impact.py` | change of each event term at a fitted MAP, on the same draws |
| `spin_coverage.py` | share of the event evidence from spins the native PE barely covers; field-draw error |
| `fit_systematics.py`, `lowspin_pairs.py` | change of the gaps when the fits are swapped for a second family |
| `mc_bias.py` | finite-sample bias of the cascade terms |

## Gates

| Gate | Result |
|---|---|
| Cartesian evaluator against upstream, 20 replacements, 43,191 rows | max difference 6.6e-10, no support mismatch |
| Same, 258 experimental fits, 547,472 rows | max difference 5.0e-9, no support mismatch |
| R1 unaffected events | 102 events, tables and draws bitwise equal |
| R2 distance repair against an independent prior ratio | max difference 6.4e-8; contrast z = 1 against 0.2 is 2.4012 |
| R3 support | no finite value outside the interval; inside unchanged |
| R4 stored draw weights against direct evaluation | 7e-15 |

Distance grids absent from the companion are rebuilt from the recorded
cosmology and bounds. The recipe reproduces all 47 held contracts to 2e-11.
The recorded hashes do not match, because the last digits depend on the
library versions.

## Effect on the population fits (f_dep 0.4, n_seed 8000, keys 11/202/3003)

At the earlier MAPs the repairs move every gap to NULL by less than 1.6 nats
and every BB lead by at most +1.6. The support repair changes sum log I by at
most 0.003 for any member. NULL and BB were refitted:

| Quantity | Before | After |
|---|---|---|
| kappa, NULL, before L-BFGS | 1.40 | 1.43 |
| kappa, NULL, after L-BFGS | 1.31 | 1.42 |
| kappa, BB, before L-BFGS | 1.35 | 1.43 |
| lnL(BB) - lnL(NULL), mean (key sd) | 42.8 (5.3) | 44.7 (3.2) |

The Laplace width of kappa is 0.42 for both models, so no shift is significant.
Every fit stopped at the 20-iteration limit of L-BFGS. The old NULL fit kept the
point after L-BFGS and the others kept the point before it, so compare kappa at
the same stage.

## Does the fit quality limit BB's lead?

| Model | BB lead, repaired | Key error of the mean | Field-draw error (BB, model) | S(BB) - S(model), c < 1e-3 | Certified pairs, scaled | Same, low spins only | Experimental fits, keys 11 and 202 |
|---|---|---|---|---|---|---|---|
| BD | 22.4 | 3.2 | 0.33, 0.51 | +1.7 | 7 | 4 | -1, +2 |
| BMIX | 22.2 | 3.3 | 0.33, 0.44 | +1.9 | 8 | 11 | +15, +19 |
| REFRC | 21.8 | 3.5 | 0.33, 0.45 | +1.0 | 7 | 12 | +16, +20 |

- S(t) is the evidence lost if the likelihood were zero wherever the native PE
  has probability below t in a 0.1 by 0.1 box of spin magnitudes. It measures
  reliance on poorly covered spins. It is not a fit error. It covers magnitudes
  only, not tilts.
- Certified pairs: sd over 20 events of the change in the BB lead when the old
  fit is replaced, times sqrt(259). It assumes independent errors. The 20 events
  were chosen upstream for waveform tension, and the swap changes the waveform.
- Experimental fits are uncertified upstream (status candidate_unvalidated) and
  known to fail at zero spin for at least one event. Their column is a
  sensitivity check: the change of the lead over 238 shared events. They use the
  same PE samples, so an error common to both families does not show.

The per-event scatter of the lead times sqrt(259) is 10 to 14, so the lead is
about two sigma from event-to-event scatter alone. For BMIX one event moves the
lead by 13 between keys, because a single cascade draw carries its term.

No fit swap lowers the lead by more than 1 nat. The random fit error is 4 to 12, so
the lead stands at about two to five times that error. A bias shared by all fits
at low spin is untested, because no direct likelihoods at low spin are
available here for these events.

## Cost changes

`hier_map_laplace.hoist` passes captured tables to jit as arguments. It cuts
memory by more than half and agrees with the old path to 2e-14.
`--native9d-cut 30` skips the tree tilt at negligible nodes. It reproduces the
earlier NULL value at n_seed 8000 to the printed 0.001.
