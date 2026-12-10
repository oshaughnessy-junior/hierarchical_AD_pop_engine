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
| `spin_coverage.py` | share of the event evidence from spins the native PE barely covers |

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
