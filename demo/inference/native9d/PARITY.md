# native9d parity, 2026-12-06

JAX `native9d_likelihood` against the unmodified reference
`population9_evaluate` (fits b051e7d) with the companion bundle
(sha256 17470ecf...acc6f3). All 267 events. Run on cardassia.

## Setup

| Item | Value |
|---|---|
| Reference env | `venv-A` python 3.12.4, numpy 2.5.1, scipy 1.18.0, astropy 8.0.3; sklearn import stub (unused at evaluation) |
| JAX env | `/opt/miniconda3` python, jax 0.6.2, float64, CPU |
| Rows per event | 8 archived validation rows, 1000 supported draws from `draw_unconditioned`, up to 100 unsupported finite draws |
| Rows in total | 294,857 (268,335 supported) |

## Results

| Check | Result |
|---|---|
| `population9_evaluate check` in this env (tolerance 1e-7) | pass, 2136 rows, 267 events |
| Support masks, JAX vs reference | identical on all 294,857 rows |
| max abs dlnL on supported rows | 1.86e-9 |
| Rows with abs dlnL > 1e-9 | 2 of 268,335 |
| max abs dlnL / max(1, abs lnL) | 3.1e-12 |
| JAX vs archived validation values | max 2.05e-8, masks identical |
| Reference in this env vs archived values | max 2.24e-8 |
| Nonfinite gradients at supported rows | 0 of 268,335 |
| Gradient vs central differences (smooth part, 4 rows per event) | max relative error 4.1e-4 (best of steps 1e-4 to 1e-9) |

The two rows above 1e-9 have abs lnL near 7.7e6 and 1.5e6. Their error is one
or two ulps of lnL. The reference rerun here differs from the archived values by
2.2e-8. That run used numpy 2.5.1 where the archive used numpy 1.26.4. The drift
is ten times the port error.

The gradient check switches off the tree and histogram tilts, which are piecewise
constant. Its largest errors sit at eta within 1e-6 of 1/4, where d q/d eta
diverges and finite differences need steps below 1e-8.

## Throughput

`bench_jax.py`, 16 stacked events, 1000 shared rows, 9 CPU threads.

| Pass | Time per event-row |
|---|---|
| value | 4.2e-5 s |
| value and gradient | 5.2e-5 s |

## Worst events

| Event | max abs dlnL | max abs lnL | Family | Chart | Correction |
|---|---|---|---|---|---|
| GW170817 | 1.86e-9 | 7.7e6 | geometric-v4 | source | none |
| GW240520_213616 | 1.16e-9 | 1.5e6 | legacy-baseline | source | none |
| GW241102_124058 | 9.3e-10 | 2.7e6 | legacy-baseline | source | none |
| GW250114_082203 | 8.1e-10 | 8.4e5 | geometric-v4 | source | histogram |
| GW241231_054133 | 7.0e-10 | 1.3e6 | legacy-baseline | source | none |

## Reproduce

```sh
B=~/20261120-hier-reassess; S=$B/native9d-scratch; N=$B/engine-9d/demo/inference/native9d
cd $B/fits-9d; export PYTHONPATH=src:$S/stubs
$B/venv-A/bin/python $N/gen_parity_points.py --bundle $B/inputs/population9_companion/unpacked --out $S/parity
$B/venv-A/bin/python -m population9_evaluate evaluate --bundle $B/inputs/population9_companion/unpacked \
    --acknowledge-native-scope --queries $S/parity/queries.json > $S/parity/ref.json
/opt/miniconda3/bin/python3 $N/parity_jax.py --dir $S/parity --ref $S/parity/ref.json \
    --validation $B/inputs/population9_companion/unpacked/validation.json --out $S/parity/parity.json
```

`$S/stubs/sklearn` is a two-file import stub. The fit evaluators import
scikit-learn at module load but use it only for training.
