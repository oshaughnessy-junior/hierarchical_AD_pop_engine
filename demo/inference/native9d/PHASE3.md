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

At the fitted NULL MAP (f_dep 0.4, free kappa), n_seed 8000, keys 11/202/3003
give -1098.34, -1098.29, -1095.12: key sd 1.8 (pass). The 11.5 shift above came
from the unconverged smoke point. In the converged fits the final recentring
step moved lnL by 0.9 (NULL), 0.7 (BC) and 6.5 (NULLG). NULLG fails the
threshold of 3, so differences under about 5 are not resolved.

## Final ranking, 2026-12-07 15:00 (f_dep 0.4)

n_seed 8000: 16 spin directions for the 31 events, keys 11/202/3003. lnZ is
edge-corrected (ln 2 per parameter on a bound), shifted to the n_seed 8000
mean. Recentring: L-BFGS point recentred minus previous proposal; for BB also
the MAP on the stage-2 and stage-1 proposals.

| model | n_seed 8000 mean (sd) | lnZ raw | lnZ edge-corr. | lnZ edge-corr., n_seed 8000 level | Hessian | recentring shift | on prior edge |
|---|---|---|---|---|---|---|---|
| BB | -1054.5 (5.5) | -1081.3 | -1082.7 | -1079.6 | FD, PD | -1.4; -3.4, -6.4 | dipole_B, m_max_A |
| REFRC | -1075.1 (2.7) | -1119.5 | -1120.2 | -1104.3 | FD, PD | +3.7 | m_max_A |
| BD | -1075.3 (1.0) | | | | FD, not PD | -1.2 | dipole_B, m_max_A |
| BMIX | -1075.3 (1.2) | -1111.7 | -1112.4 | -1104.5 | FD, PD | -12.7 | m_max_A |
| BC | -1086.9 (0.8) | -1113.9 | -1114.6 | -1113.6 | jvp, PD | +0.7 | m_max_A |
| NULLG | -1092.7 (3.3) | -1127.4 | -1128.1 | -1117.2 | jvp, PD | +6.5 | m_max_A |
| NULL | -1097.2 (1.8) | -1128.8 | -1130.2 | -1121.9 | jvp, PD | -0.9 | m_max_A, sig_B |

BD's FD Hessian has eigenvalue -38 (prior-width units) along sig_B -0.66,
mu_C -0.61, sig_C +0.37, so its point is a saddle and no lnZ is given. Newton
gains with the railed parameters fixed are 0.1 to 0.7. f_dep 0.3 and 0.5 were
not run. Full table with kappa and derived spins: runs/BS9D/README.md.
