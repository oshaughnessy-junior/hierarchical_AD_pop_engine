# native9d: JAX full-spin event likelihood

`demo/inference/native9d_likelihood.py` ports the population9 event likelihood
to JAX. It covers all 267 GWTC-5.0 events with FAR below 1 per year. The
reference is gw-event-likelihood-fits at b051e7d (`population9_evaluate.py`,
`geometric4_archive.log_likelihood`) plus the producer modules pinned by each
collection and the three legacy module sets of the companion bundle.

## Coordinates

    x = [Mc_s, eta, s1x, s1y, s1z, s2x, s2y, s2z, z]

Masses are source frame. Spins are Cartesian in the L frame at the fit's
reference frequency (20 Hz in every fit). Below, q is the mass ratio from eta,
M_d = Mc_s (1+z), and c1, c2 are the spin caps.

## Log likelihood

    log L(x) = log g(y(x)) + log J(x) + log r(x) - log N - log pi(x)

off the support, log L = -inf. The constant is arbitrary per event.

| Term | Meaning |
|---|---|
| y(x) | 9D fit chart |
| g | Gaussian mixture in y, wrapped in the azimuth axis y5 |
| J | Jacobian of x -> y |
| r | density-ratio tilt (trees, plus an optional histogram or spline factor) |
| N | `posterior_normalization` of the tilted density |
| pi | native PE prior in x |

### Chart y(x)

The geometric4 spin chart uses the transverse total spin T and a residual.

| Symbol | Definition |
|---|---|
| w1, w2 | 1/(1+q)^2, q^2/(1+q)^2 |
| T | w1 s1_perp + w2 s2_perp |
| h | hypot(w1, w2) |
| R, theta | polar radius and angle of T, theta wrapped to [-pi, pi) |
| r_res | (-w2 s1_perp + w1 s2_perp)/h, rotated by -theta into (par, perp) |

| Axis | Source chart |
|---|---|
| y0 | log Mc_s |
| y1 | logit((q - q_min)/(q_max - q_min)) |
| y2 | artanh(s1z/c1) |
| y3 | artanh(s2z/c2) |
| y4 | log R |
| y5 | wrap(theta - azimuth_offset) to [-pi, pi) |
| y6, y7 | par, perp |
| y8 | logit((z - z_min)/(z_max - z_min)) |

Charts differ only in y0 and y2.

| Chart | y0 | y2 | Events |
|---|---|---|---|
| source | log Mc_s | artanh(s1z/c1) | 207 |
| detector | log Mc_s + log1p(z) | as source | 52 |
| legacy detector | log(Mc_s (1+z)) | as source | 1 |
| mu | mu1 = U0 . psi | mu2 = U1 . psi | 7 |

Here psi = (psi0, psi2, psi3)(M_d, q, s1z, s2z) are the PN phase coefficients of
`pn_tools` at f_ref = 200 Hz, and U is its fixed 3x3 rotation.

### Mixture g

Each component k has weight w_k, mean m_k and covariance C_k in y. The density
conditions the azimuth y5 on the other eight axes (index set I):

    a_k = C_II^-1 C_I5,  s_k^2 = C_55 - C_5I a_k,  mean5 = m_5 + (y_I - m_I) . a_k
    log g_k = log w_k + log N_8(y_I; m_I, C_II)
              + log sum_{|j| <= K_k} N(y5 + 2 pi (c + j); mean5, s_k^2)

with c = rint((mean5 - y5)/2pi) and K_k = ceil(8 s_k/2pi) + 1 (at most 4 here).
The port masks images with |j| > K_k so the sum matches the reference term for
term.

### Jacobian J

    log J = -log Mc_s - log[(1-q)/(1+q)^3] - log[(q-q_min)(q_max-q)/(q_max-q_min)]
            - log[c1(1 - (s1z/c1)^2)] - log[c2(1 - (s2z/c2)^2)]
            + log[(1+q^4)/(1+q)^4] - 2 log R - log[(z-z_min)(z_max-z)/(z_max-z_min)]

The h^2 term is the determinant of the linear map (s1_perp, s2_perp) -> (T, r_res).
The -2 log R term converts T to (log R, theta). The mu chart adds

    log | U12 (-(5/3) a psi0 - b psi2) (dpsi3/ds1z) c1 (1 - (s1z/c1)^2) |

with a = U00 - U02 U10/U12 and b = U01 - U02 U11/U12.

### Tilt r

    log r = b0 + lr sum_t v_t(leaf_t(F)) + lambda sum_f H_f(cell_f) + S(O)

| Part | Definition | Events |
|---|---|---|
| Trees | gradient-boosted trees on 14 features F, cast to float32 before each split | 267 |
| Tree mass features | log Mc_s and log Mc_d appended to F | 2 |
| Histogram | 9 (or 9 x sweeps) 2D cell tables on physical observables O, strength lambda | 122 |
| Spline | 8 bilinear tensor splines on O, coefficients include the strength | 11 |

F is y0..y4, sin y5, cos y5, y6..y8, |s1|, |s2|, chi_eff and chi_p. O is Mc_s,
eta, z, q, chi_eff, Mc_d, chi_p, |s1| and |s2|. Trees and histograms are
piecewise constant in x.

### Native prior pi

    log pi = log Mc_s - 1.2 log q + 0.4 log1p(q) - log[(1-q)/(1+q)^3] + 2 log1p(z)
             - log|s1|^2 - log|s2|^2 + log p_DL(d_L) + log(d d_L/dz)

The mass part is uniform in detector-frame component masses. The spin part is
uniform in magnitude and isotropic. The distance part is the archived grid:

    d_L = (1+z) D_C(z),  d d_L/dz = D_C + (1+z) c/H(z)
    log p_DL = linear interpolation of log_pdf_dl in log d_L, clamped at the ends

The cosmology is FlatLambdaCDM(H0 = 67.9, Om0 = 0.3065, Tcmb0 = 0) for every fit.
The grid itself encodes the PE distance prior.

| Grid kind | Events |
|---|---|
| source_time (uniform in source-frame time and comoving volume) | 241 |
| DL_squared | 25 |
| comoving_volume | 1 |

Grids come from the companion bundle (57 distinct files). `reconcile_distance_endpoints`
widens the lookup gate by one ulp past d_L(z_min) and d_L(z_max). On the open
support the gate always passes, so the port omits it.

### Support

The point must pass `precessing_recovery.support` on detector masses: finite
values, 0 < eta <= 1/4, q in [q_min, q_max], mass bounds on Mc_d, m1_d, m2_d and
M_d, and |s_i| <= c_i. The open chart domain then adds q strictly inside its
bounds, eta < 1/4, |s_iz| < c_i, |s_i| > 0, |T| > 0 and z_min < z < z_max. These
use the top-level `z_min` and `z_max`. These differ from `bounds.z_*` by up to 5.6e-11.

## Legacy families

The 62 O4b events in `precessing/20261102-o4b-cosmo-prior-corrected-v2` load the
bundle's legacy modules. All three reduce to the same math.

| Family | Events | Difference from the current producer |
|---|---|---|
| baseline | 60 | none in evaluation |
| detector | 1 | y0 = log(Mc_s (1+z)); evaluated as chart 3 |
| stronger | 1 | 800 depth-3 trees |

One event (GW231223_202619) uses the `geometric-v3` family. Its
`geometric_density` module evaluates the same likelihood as `geometric_density_v4`.

Each legacy `native.py` differs from the current one only in `distance()`, which
builds grids and is not called at evaluation. Older producer versions in git
history use `posterior_support_probability` for N and a smaller support. No
pinned evaluator uses them.

## JAX port

| Item | Choice |
|---|---|
| D_C(z) | table on z in [0, 4] at step 1/512, cumulative 16-point Gauss-Legendre, plus 16-point GL over the last partial cell |
| Triangular solve | `solve_triangular` per component; the reference uses a general LU solve |
| Packing | `pack_model(model, contract)`, `stack_models`, `as_jax`, as in native4d |
| Padding | components (log weight -1e30), trees (leaf value 0), factors, spline pairs, grids |
| Masking | unsupported rows are replaced by a finite safe point before evaluation |
| Precision | float64 throughout; tree features rounded to float32 as in the reference |

The contract is `{family, chart, correction, tree_mass_features}` from the
collection manifest's `runtime` block, or `legacy-<family>` for O4b.

Gradients are exact for the mixture, chart, Jacobian, prior and spline tilt. The
tree and histogram tilts have zero gradient and jump at their cuts. A
gradient-based sampler over population parameters sees these jumps whenever a
population draw moves across a cut. Per event, the trees hold 400 to 800 depth-2
or depth-3 splits.

The eta derivative diverges as eta -> 1/4, because dq/deta grows as
(1 - 4 eta)^(-1/2). Equal-mass draws (eta = 1/4 exactly) lie outside the open
support and get log L = -inf.

## Parity

Scripts in this directory:

| Script | Role |
|---|---|
| `gen_parity_points.py` | restores each model with its bundle grid, draws 1000 supported points and up to 100 unsupported points with the producer's `draw_unconditioned`, dumps model and contract |
| `parity_jax.py` | compares JAX against `population9_evaluate evaluate` on those rows, and against the archived `validation.json` |

Reference values come from the unmodified `population9_evaluate`. Results are in
`PARITY.md`.
