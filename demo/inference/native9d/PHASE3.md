# native9d phase 3: noise, rails, B_d, ranking (2026-12-06/07)

Progress log with times: `runs/BS9D/README.md` on cardassia.

## What changed

| Change | Why |
|---|---|
| Field B / Bmix and channel C (B_c, B_d) event terms use event-targeted importance sampling: 8192 fit-proposal draws per event, weights p(x \| theta) p(z \| kappa) L / q | removes key and proposal noise for these channels; validated against z quadrature over 20,000 field draws (40 events, agreement within MC error where both ESS > 20) |
| Field and channel-C selection use the exact density at each injection | the CIC estimate under-counted mu by 12% for a sharp spin law (251 vs 284 at the smoke MAP) |
| Cascade z integrals stored per node | kappa is free in (-1, 7) |
| Field spin law in CIT run_population9 form: slope_B in (-18, 12) on [0, 0.99], dipole_B in (-0.999, 0.999) | comparable to the CIT component-spin arm; mean magnitude and P(cos t > 0) = 1/2 + dipole/4 are derived |
| Channel-C slopes -1.231 (B_c) and -5.561 (B_d) | isotropic chi_eff sd 0.2 and 0.1 |
| `--native9d-orient K --native9d-orient-events FILE` | averages a cascade draw's event integral over K spin-direction draws for the listed events (exact) |
| `--native9d-rb-natal`, `--native9d-jitter`, `--native9d-pool` | further noise options; tested or available, not used in the ranking |
| `--log-r-range -10 16`, held-out keys optional | rate rails; run time |

B_d now runs: its channel-C masses enter only through targeted weights and the
exact selection density, so frozen positions are no longer needed.

## Noise diagnosis (NULL smoke MAP)

| Setting | Key 11 | Key 202 | Key 3003 | Key sd |
|---|---|---|---|---|
| n_seed 3000, v3, 1 direction | -1099.6 | -1102.5 | -1096.5 | 3.0 |
| n_seed 8000, 16 directions for 31 events | -1124.8 | -1128.7 | -1122.9 | 2.97 |

The two rows differ in level because the second uses the exact field selection
(mu 284 instead of 253).

At n_seed 3000, 97% of the event-term variance sits in cascade-dominated
events, and GW190412 alone contributes sd 5.4 (cascade ESS 1). Spin-direction
averaging and natal-magnitude integration changed the key spread little, so the
scarce quantity is the cascade masses near these events.

Recentring at n_seed 8000, key 11, proposal moved from the MAP toward the
stage-1 proposal:

| Step | lnL shift | mu shift |
|---|---|---|
| quarter | +0.4 | +0.2 |
| half | +1.6 | +1.7 |
| full | +11.5 | +4.2 |

Keys fix the natal draw positions, which move with the proposal. The full step
is a new cascade realisation, so the key spread understates realisation noise.

## Gate verdict

Key sd at n_seed 8000 passes (2.97). The full recentring step (11.5) fails. Fits
use two recentring stages so their last step is small, but cascade realisation
noise of roughly 5 to 10 in lnL remains between proposals. Rankings are
provisional until that is reduced (pooled realisations or more cascade draws
near the low-ESS events).
