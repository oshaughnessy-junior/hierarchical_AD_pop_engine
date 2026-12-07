# native9d phase 2 gates, 2026-12-06

Run on cardassia, 9 cores (taskset 0-8). The scripts are `native9d/gates9d.py`
and `native9d/chain9d*.sh`. Raw output is in `native9d-scratch/runs9d/gates.json`.

The starting points are the 4D MAPs `runs/BS4D_scan/NULL_f0.4` and
`REFRC_f0.5`, the best plain runs of each model. Their (mu_chiB, sig_chiB) were
mapped to (lam_B, beta_B) by matching the field chi_eff mean and sd.

| Model | 4D mu_chiB, sig_chiB | lam_B | beta_B |
|---|---|---|---|
| NULL | 0.0698, 0.1524 | 0.368 | 0.704 |
| REFRC | 0.0758, 0.1186 | 0.259 | 0.959 |

The mapping reproduces both moments to 2e-5.

## Results

| Gate | Check | NULL | REFRC | Pass |
|---|---|---|---|---|
| G0 | chi_eff mean, sampler vs analytic | +0.5 sigma (ref), +1.7 sigma (shifted point) | | yes |
| G0 | chi_eff sd, sampler vs analytic | -0.38% and -0.51%; MC error 0.2% | | marginal (1.8 and 2.6 sigma, one draw set reweighted) |
| G1 | lnL finite, 259 events | yes | yes | yes |
| G1 | events with draw ESS < 10 | 21 (min 1.05, GW190412) | 18 (min 1.00, GW241011_233834) | flagged |
| G1 | median event ESS | 92 | 80 | |
| G3 | selection N_eff (limit 1036) | 56,704 | 16,930 | yes |
| G3 | MC variance of lnL from selection | 1.2 | 4.0 | |
| G4 | n_seed 8000: one lnL | 19.9 s | | |
| G4 | n_seed 8000: one gradient | about 18 s (timing breakdown) | | |

G1 was run at n_seed 3000 with 16 nodes. The events with ESS < 10 at NULL are
GW190412, GW231123_135430, GW241011_233834, GW241113_163507, GW231028_153006,
GW240925_005809, GW231226_101520, GW190521, GW241127_061008 and GW191109_010717,
plus 11 more.

## G2: 9D vs 4D at the NULL draws

These are the 10 O4 events with both fits. The 4D term uses the chi_eff of the same
draws. The shift moves the field law from (0.368, 0.704) to (0.552, 0.204).

| Event | ESS 9D | ESS 4D | Spearman log I_ij | d log I_i, 9D | d log I_i, 4D |
|---|---|---|---|---|---|
| GW230627_015337 | 9.5 | 16.0 | 0.87 | -0.55 | -0.37 |
| GW231224_024321 | 51.9 | 87.3 | 0.91 | -0.18 | -0.15 |
| GW230723_101834 | 30.6 | 27.6 | 0.95 | +0.62 | +0.86 |
| GW231108_125142 | 83.7 | 139.6 | 0.90 | 0.00 | 0.00 |
| GW230708_053705 | 250.3 | 447.1 | 0.93 | 0.00 | 0.00 |
| GW230606_004305 | 149.4 | 380.5 | 0.97 | 0.00 | 0.00 |
| GW231008_142521 | 301.4 | 537.6 | 0.93 | 0.00 | 0.00 |
| GW230825_041334 | 151.5 | 305.5 | 0.92 | 0.00 | 0.00 |
| GW240107_013215 | 141.0 | 208.7 | 0.94 | 0.00 | 0.00 |
| GW231029_111508 | 65.1 | 89.6 | 0.97 | 0.00 | 0.00 |

The 9D event ESS is 0.5 to 1.1 times the 4D value. Events above the field mass
range do not respond to the field spin law in either path.

## Redshift quadrature

40 events spread in window width, NULL draws at n_seed 3000. The reference is 64
nodes on windows widened by half their span per side.

| Nodes | Max per-event error | Sum over 40 events | Extrapolated to 259 |
|---|---|---|---|
| 16 | 0.48 | -0.031 | -0.20 |
| 24 | 0.36 | -0.32 | -2.1 |
| 32 | 0.022 | -0.004 | -0.03 |
| 48 | 0.040 | -0.005 | -0.03 |

32 nodes is the default. The 32 and 48 node errors are of the same size, so the
window margin contributes about 0.02 to 0.04 per event.

## Cost

| Item | n_seed 3000 | n_seed 8000 |
|---|---|---|
| draws | 6600 | 12,600 |
| (event, draw) pairs kept | 1.05 M of 1.64 M | 2.02 M of 3.10 M |
| z-integral precompute, 16 nodes, 8 processes | 141 s | 155 s |
| same, 32 nodes (projected) | 280 s | 310 s |
| one lnL after precompute | | 19.9 s |

Timing breakdown at n_seed 8000, one evaluation:

| Part | Value | Gradient |
|---|---|---|
| 9D sampler (vector-path cascade) | 11.0 s | 11.7 s |
| sampler plus selection | 15.0 s | 18.3 s |
| selection alone | 0.48 s | 1.08 s |
| event-term sum | 0.03 s | 0.05 s |
| committed 4D sampler, for scale | 19.1 s | 19.6 s |

Direct quadrature at every evaluation would cost 2.0 M pairs x 32 nodes x
1.2e-5 s, about 13 min per lnL. The per-build integral replaces it. A build
happens once per proposal recentre.

## 4D path unchanged

`--likelihood native4d`, NULL, n_seed 500, tree before and after phase 2:

| Tree | lnL | mu | Gradient |
|---|---|---|---|
| 4a090c0 | -4139.713057037 | 578.404281 | identical |
| phase 2 | -4139.713057037 | 578.404281 | identical |

## Smoke MAP, NULL

`hier_map_laplace.py --mode fit --likelihood native9d --model NULL --n-seed 3000
--f-dep 0.4 --native9d-nodes 32`, shortened plan: Adam 30 + 20 steps, one
recentre, 15 L-BFGS-B iterations, one held-out key. It started from the
committed NULL init, mapped to (lam_B, beta_B) = (0.208, 1.0). Wall time was
about 0.6 h over two runs, because the first stopped in the Laplace step.

| Quantity | Value |
|---|---|
| lnL at MAP | -1189.05 |
| lnL, held-out key 202 | -1193.53 |
| mu | 251.5 for 259 events |
| detected field fraction | 0.238 |
| lam_B, beta_B | 0.107, 1.00 |
| spin_chi, mu_B, sig_B | 0.082, 9.02, 1.85 |
| parameters on a prior edge | beta_B (1), log_R_B (upper), m_max_A (40) |
| Laplace | not finite: the Hessian diverges at beta_B = 1 |

The run goes end to end. Three findings for a production fit:

- beta_B sits at 1, the most aligned law the linear cos-tilt density allows.
- log_R_B sits at logr0 + 8. Widen `--log-r-range`.
- lnL moved by 25 to 85 when the proposal was recentred: -1124, -1209, -1215
  and -1189 on successive proposals. That is realisation noise at n_seed 3000.
  The events with draw ESS < 10 drive it.
