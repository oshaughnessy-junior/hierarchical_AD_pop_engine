"""JAX port of the full-spin (9D) event likelihood of the population9 fits.

Reference: gw-event-likelihood-fits @b051e7d, src/population9_evaluate.py and
src/geometric4_archive.log_likelihood, with the producer modules pinned by each
collection (geometric_density_v4 656cf95c91, rf_density 788c5adf61,
inspiral_chart 999dffa4f2, pn_tools 2fb3558919, conditional_tilt 6512196be8 /
b662480a56, spline_tilt ba11c0b977, physical_tree_features d6f40d9622) and the
three legacy O4b module sets of the companion bundle (baseline, detector,
stronger). The math is written out in native9d/DESIGN.md.

    log L(x) = log q_GMM(y(x)) + log|dy/dx| + log r(x) - log N - log pi_native(x)

for x = [Mc_source, eta, s1x, s1y, s1z, s2x, s2y, s2z, z]; -inf off the open
support. The event constant is arbitrary (as in the reference).

Packing mirrors native4d_likelihood: `pack_model(model, contract)` gives a
fixed-shape pytree, `stack_models` pads and stacks events on a leading axis, and
`log_likelihood_events = jax.vmap(log_likelihood, (None, 0))`.

Gradients: the mixture, chart, Jacobian, native prior and spline tilt are
differentiable. The tree tilt and the histogram tilt are piecewise constant, so
their gradient is zero almost everywhere and the likelihood jumps across cuts.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp, logit
from jax.scipy.linalg import solve_triangular

jax.config.update("jax_enable_x64", True)

SCHEMA = "precessing-geometric4-joint9d-density-ratio-v1"
LEGACY_DETECTOR_SCHEMA = "precessing-geometric4-detectorMc-chart-source9d-density-ratio-repair-v1"
COORDS = ("mc_source", "eta", "s1x", "s1y", "s1z", "s2x", "s2y", "s2z", "redshift")
CHARTS = {"source": 0, "detector": 1, "mu": 2, "detector_md": 3}
H0, OM0, C_KMS = 67.9, 0.3065, 299792.458
DH = C_KMS / H0
TWO_PI = 2 * np.pi
_NEG = -1e30
_IX = np.array([0, 1, 2, 3, 4, 6, 7, 8])          # chart axes other than the azimuth
OBS = ("mc_source", "eta", "redshift", "q", "chi_eff", "mc_detector", "chi_p", "a1", "a2")
DEPTH_MAX = 3                                       # deepest exported tree (legacy "stronger")
KWRAP = 6                                           # max wrapped-azimuth images per side
NFEAT = 16                                          # 14 tree features + 2 optional mass features
MASS_KEYS = ("mc_det", "m1_det", "m2_det", "mtotal_det")

# pn_tools (2fb3558919) constants for the mu chart
U = np.array([[0.97437198, 0.20868103, 0.08397302],
              [-0.22132704, 0.82273827, 0.52356096],
              [0.04016942, -0.52872863, 0.84783987]])
FREF, MSUN_T = 200., 4.92659 * 10.0 ** (-6.0)


# ---- cosmology: FlatLambdaCDM(67.9, 0.3065, Tcmb0=0) ------------------------------
_ZT_H, _ZT_N = 1.0 / 512, 2049                     # table on [0, 4]
_GX, _GW = np.polynomial.legendre.leggauss(16)


def _E_np(z):
    return np.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0)


def _dc_table():
    z = np.arange(_ZT_N) * _ZT_H
    a, b = z[:-1], z[1:]
    zz = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * _GX
    inc = (b - a) / 2 * np.sum(_GW / _E_np(zz), 1)
    return z, DH * np.concatenate([[0.0], np.cumsum(inc)])


_ZT, _DCT = _dc_table()
_ZT_J, _DCT_J = jnp.asarray(_ZT), jnp.asarray(_DCT)


def E(z):
    return jnp.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0)


def comoving_distance(z):
    """Table node plus 16-point Gauss-Legendre over the last partial cell (z <= 4)."""
    i = jnp.clip(jnp.floor(z / _ZT_H).astype(jnp.int32), 0, _ZT_N - 2)
    a = _ZT_J[i]
    half = (z - a) / 2
    zz = (a + half)[..., None] + half[..., None] * _GX
    return _DCT_J[i] + DH * half * jnp.sum(_GW / E(zz), -1)


def luminosity_distance(z):
    return (1 + z) * comoving_distance(z)


# ---- packing ------------------------------------------------------------------
def _density(model):
    g = model["density"]
    logc, mu, Ls, slope, sd, kw = [], [], [], [], [], []
    for w, m, c in zip(g["weights"], g["means"], g["covariances"]):
        m = np.asarray(m, float); c = np.asarray(c, float)
        cv = c[np.ix_(_IX, _IX)]; L = np.linalg.cholesky(cv); s = np.linalg.solve(cv, c[_IX, 5])
        var = c[5, 5] - c[5, _IX] @ s
        if var <= 0:
            raise ValueError("Nonpositive wrapped conditional variance")
        logc.append(np.log(w) - .5 * (8 * np.log(TWO_PI) + 2 * np.log(np.diag(L)).sum())
                    - np.log(np.sqrt(var) * np.sqrt(TWO_PI)))
        mu.append(m); Ls.append(L); slope.append(s); sd.append(np.sqrt(var))
        kw.append(int(np.ceil(8 * np.sqrt(var) / TWO_PI)) + 1)
        if kw[-1] > KWRAP:
            raise ValueError("wrapped azimuth needs more than KWRAP images")
    return dict(logc=np.array(logc), mu=np.array(mu), L=np.array(Ls), slope=np.array(slope),
                sd=np.array(sd), kw=np.array(kw, np.int32))


def _trees(rf):
    trees = rf["trees"]; T = len(trees); nn = max(len(t["feature"]) for t in trees)
    feat = np.full((T, nn), -2, np.int32); thr = np.zeros((T, nn)); val = np.zeros((T, nn))
    left = np.zeros((T, nn), np.int32); right = np.zeros((T, nn), np.int32)
    for i, t in enumerate(trees):
        n = len(t["feature"])
        feat[i, :n] = t["feature"]; thr[i, :n] = t["threshold"]; val[i, :n] = t["value"]
        left[i, :n] = t["left"]; right[i, :n] = t["right"]
    left[left < 0] = 0; right[right < 0] = 0
    if rf["max_depth"] > DEPTH_MAX:
        raise ValueError("tree deeper than DEPTH_MAX")
    return dict(rf_base=np.float64(rf["baseline_logodds"]), rf_lr=np.float64(rf["learning_rate"]),
                rf_depth=np.int32(rf["max_depth"]), rf_feat=feat, rf_thr=thr, rf_val=val,
                rf_left=left, rf_right=right)


def _histogram(spec):
    if not spec or not spec["selected_strength"]:
        return dict(h_str=np.float64(0.), h_feat=np.zeros((1, 2), np.int32),
                    h_edges=np.full((1, 2, 1), np.inf), h_width=np.ones(1, np.int32), h_lr=np.zeros((1, 1)))
    F = len(spec["factors"])
    emax = max(len(e) for f in spec["factors"] for e in f["edges"])
    cmax = max(len(f["log_ratio"]) for f in spec["factors"])
    feat = np.zeros((F, 2), np.int32); edges = np.full((F, 2, emax), np.inf)
    width = np.zeros(F, np.int32); lr = np.zeros((F, cmax))
    for i, f in enumerate(spec["factors"]):
        feat[i] = [OBS.index(n) for n in f["features"]]
        for j, e in enumerate(f["edges"]):
            edges[i, j, :len(e)] = e
        width[i] = len(f["edges"][1]) + 1
        if len(f["log_ratio"]) != (len(f["edges"][0]) + 1) * width[i]:
            raise ValueError("histogram factor size")
        lr[i, :len(f["log_ratio"])] = f["log_ratio"]
    return dict(h_str=np.float64(spec["selected_strength"]), h_feat=feat, h_edges=edges, h_width=width, h_lr=lr)


def _spline(spec):
    if not spec or not spec["selected"]["strength"]:
        return dict(s_feat=np.zeros((1, 2), np.int32), s_knots=np.tile([0., 1.], (1, 2, 1)),
                    s_n=np.full((1, 2), 2, np.int32), s_coef=np.zeros((1, 3, 3)))
    pairs = spec["pairs"]; P = len(pairs)
    km = max(len(k) for p in pairs for k in p["knots"])
    feat = np.zeros((P, 2), np.int32); knots = np.full((P, 2, km), np.inf)
    n = np.zeros((P, 2), np.int32); coef = np.zeros((P, km + 1, km + 1))
    c = np.asarray(spec["coefficients"], float); off = 0
    for i, p in enumerate(pairs):
        feat[i] = [OBS.index(f) for f in p["features"]]
        for j, k in enumerate(p["knots"]):
            if len(k) < 2:
                raise ValueError("single-knot spline axis is not ported")
            knots[i, j, :len(k)] = k; n[i, j] = len(k)
        a, b = n[i]
        coef[i, :a, :b] = c[off:off + a * b].reshape(a, b); off += a * b
    if off != len(c):
        raise ValueError("spline coefficient count")
    return dict(s_feat=feat, s_knots=knots, s_n=n, s_coef=coef)


def _grid(dist, gmax=None):
    ldl = np.log(np.asarray(dist["dl"], float)); lp = np.asarray(dist["log_pdf_dl"], float)
    if not (np.all(np.diff(ldl) > 0) and np.isfinite(lp).all()):
        raise ValueError("distance grid must be increasing with finite log pdf")
    return ldl, lp


def contract_flags(contract, model):
    """Map an evaluator contract (collection runtime or legacy family) to static options."""
    fam = contract.get("family", "geometric-v4")
    chart = contract.get("chart", "source")
    if fam == "legacy-detector":
        chart = "detector_md"
    elif fam in ("geometric-v4", "geometric-v3", "legacy-baseline", "legacy-stronger"):
        if model.get("inspiral_chart", "source") != chart and not fam.startswith("legacy"):
            raise ValueError("model chart differs from collection chart")
    else:
        raise ValueError("unknown evaluator family " + fam)
    if model.get("mass_chart") is not None:
        raise ValueError("mass_chart option is not in any pinned evaluator")
    corr = contract.get("correction")
    if corr not in (None, "conditional_histogram", "conditional_spline"):
        raise ValueError("unknown correction " + str(corr))
    tree = list(contract.get("tree_mass_features") or [])
    if tree not in ([], ["log_mc_source", "log_mc_detector"]) or tree != list(model.get("tree_mass_features") or []):
        raise ValueError("tree mass features")
    return CHARTS[chart], corr, bool(tree)


def _safe_point(model):
    b = model["bounds"]; z = .5 * (model["z_min"] + model["z_max"])
    q = math.sqrt(b["q_min"] * b["q_max"]); eta = q / (1 + q) ** 2
    lo = b.get("mc_det_min") or 1.0; hi = b.get("mc_det_max") or 10 * lo
    return np.array([math.sqrt(lo * hi) / (1 + z), eta, .1, .05, .1, -.05, .1, .1, z])


def pack_model(model, contract):
    """model: restored and endpoint-reconciled fit dict; contract: see contract_flags."""
    if model.get("schema") not in (SCHEMA, LEGACY_DETECTOR_SCHEMA):
        raise ValueError("not a population9 model: %r" % model.get("schema"))
    if tuple(model["coordinates"]) != COORDS:
        raise ValueError("coordinate order")
    chart, corr, tree = contract_flags(contract, model)
    b = model["bounds"]
    mlo = np.array([b[k + "_min"] if b.get(k + "_min") is not None else -np.inf for k in MASS_KEYS], float)
    mhi = np.array([b[k + "_max"] if b.get(k + "_max") is not None else np.inf for k in MASS_KEYS], float)
    ldl, lp = _grid(b["distance"])
    P = dict(chart=np.int32(chart), tree_mass=np.bool_(tree),
             q_min=np.float64(b["q_min"]), q_max=np.float64(b["q_max"]),
             caps=np.asarray(b["spin_caps"], float), mlo=mlo, mhi=mhi,
             z_min=np.float64(model["z_min"]), z_max=np.float64(model["z_max"]),
             az_off=np.float64(model["azimuth_offset"]),
             log_norm=np.float64(np.log(model.get("posterior_normalization", model["posterior_support_probability"]))),
             g_ldl=ldl, g_lp=lp, x_safe=_safe_point(model))
    P.update(_density(model)); P.update(_trees(model["rf_correction"]))
    P.update(_histogram(model.get("conditional_histogram_correction") if corr == "conditional_histogram" else None))
    P.update(_spline(model.get("conditional_spline_correction") if corr == "conditional_spline" else None))
    return P


def _pad_to(a, shape, value):
    out = np.full(shape, value, dtype=np.asarray(a).dtype)
    out[tuple(slice(0, s) for s in np.shape(a))] = a
    return out


_PAD = dict(logc=_NEG, mu=0., L=None, slope=0., sd=1., kw=0,
            rf_feat=-2, rf_thr=0., rf_val=0., rf_left=0, rf_right=0,
            h_feat=0, h_edges=np.inf, h_width=1, h_lr=0.,
            s_feat=0, s_knots=None, s_n=2, s_coef=0.)


def stack_models(packed):
    """Pad every array field to the largest shape and stack on a leading event axis."""
    out = {}
    for k in packed[0]:
        arrs = [np.asarray(p[k]) for p in packed]
        if k == "g_ldl" or k == "g_lp":
            continue
        shape = tuple(max(s) for s in zip(*[a.shape for a in arrs])) if arrs[0].ndim else ()
        if all(a.shape == shape for a in arrs):
            pass
        elif k == "L":
            arrs = [np.concatenate([a, np.tile(np.eye(8), (shape[0] - len(a), 1, 1))]) for a in arrs]
        elif k == "s_knots":
            res = []
            for a in arrs:
                x = _pad_to(a, (a.shape[0], 2, shape[2]), np.inf)
                pad = np.tile(np.r_[0., 1., np.full(shape[2] - 2, np.inf)], (shape[0] - len(a), 2, 1))
                res.append(np.concatenate([x, pad]))
            arrs = res
        else:
            arrs = [_pad_to(a, shape, _PAD[k]) for a in arrs]
        out[k] = jnp.asarray(np.stack(arrs))
    G = max(len(p["g_ldl"]) for p in packed)
    ldl, lp = [], []
    for p in packed:
        n = len(p["g_ldl"]); ext = p["g_ldl"][-1] + np.arange(1, G - n + 1)
        ldl.append(np.r_[p["g_ldl"], ext]); lp.append(np.r_[p["g_lp"], np.full(G - n, p["g_lp"][-1])])
    out["g_ldl"] = jnp.asarray(np.stack(ldl)); out["g_lp"] = jnp.asarray(np.stack(lp))
    return out


def as_jax(p):
    return {k: jnp.asarray(v) for k, v in p.items()}


# ---- physics ------------------------------------------------------------------
def q_from_eta(e):
    return 2 * e / (1 - 2 * e + jnp.sqrt(jnp.maximum(1 - 4 * e, 0)))


def log_jac_q(q):
    return jnp.log1p(-q) - 3 * jnp.log1p(q)


def _psi0(mc):
    return (3. / 4.) * (8. * np.pi * mc * MSUN_T * FREF) ** (-5. / 3.)


def _psi2(mc, eta):
    return _psi0(mc) * (20. / 9.) * (743. / 336. + 11. * eta / 4.) * eta ** (-2. / 5.) * (np.pi * mc * MSUN_T * FREF) ** (2. / 3.)


def _psi3(mc, q, a1z, a2z):
    beta = ((113. / 12. + 25. * q / 4.) * a1z + q ** 2. * (113. / 12. + 25. / (4. * q)) * a2z) / ((1. + q) ** 2.)
    eta = q / ((1 + q) ** 2.0)
    return _psi0(mc) * (4. * beta - 16. * np.pi) * eta ** (-3. / 5.) * np.pi * mc * MSUN_T * FREF


def support_mask(x, P):
    """geometric_density_v4.support: closed native domain and the open chart domain."""
    mc_s, e, z = x[..., 0], x[..., 1], x[..., 8]
    s1, s2 = x[..., 2:5], x[..., 5:8]
    mc = mc_s * (1 + z)
    q = q_from_eta(e); m1 = mc * (1 + q) ** .2 / q ** .6; m2 = q * m1
    good = jnp.isfinite(x[..., :8]).all(-1) & (mc > 0) & (e > 0) & (e <= .25)
    good &= (q >= P["q_min"]) & (q <= P["q_max"])
    vals = jnp.stack([mc, m1, m2, m1 + m2], -1)
    good &= jnp.all((vals >= P["mlo"]) & (vals <= P["mhi"]), -1)
    a2 = jnp.sum(s1 ** 2, -1); b2 = jnp.sum(s2 ** 2, -1)
    good &= (a2 <= P["caps"][0] ** 2) & (b2 <= P["caps"][1] ** 2)
    w1 = 1 / (1 + q) ** 2; w2 = q * q * w1
    T = w1[..., None] * s1[..., :2] + w2[..., None] * s2[..., :2]
    good &= (q > P["q_min"]) & (q < P["q_max"]) & (e < .25)
    good &= (jnp.abs(s1[..., 2]) < P["caps"][0]) & (jnp.abs(s2[..., 2]) < P["caps"][1])
    good &= (a2 > 0) & (b2 > 0) & (jnp.sum(T * T, -1) > 0) & (z > P["z_min"]) & (z < P["z_max"])
    return good


def chart(x, P):
    """Fit chart y(x) (geometric_density_v4.forward plus the inspiral_chart adapter)."""
    mc_s, e, z = x[..., 0], x[..., 1], x[..., 8]
    s1, s2 = x[..., 2:5], x[..., 5:8]
    q = q_from_eta(e)
    md = mc_s * (1 + z); m1 = md * (1 + q) ** .2 / q ** .6; m2 = m1 * q
    qq = m2 / m1; w1 = 1 / (1 + qq) ** 2; w2 = qq * qq * w1
    T = w1[..., None] * s1[..., :2] + w2[..., None] * s2[..., :2]
    radius = jnp.hypot(T[..., 0], T[..., 1])
    theta = jnp.where(radius == 0., 0., jnp.arctan2(T[..., 1], T[..., 0]))
    theta = (theta + np.pi) % TWO_PI - np.pi
    h = jnp.hypot(w1, w2)
    r = (-w2[..., None] * s1[..., :2] + w1[..., None] * s2[..., :2]) / h[..., None]
    co, si = jnp.cos(theta), jnp.sin(theta)
    par = co * r[..., 0] + si * r[..., 1]; perp = -si * r[..., 0] + co * r[..., 1]
    angle = (theta - P["az_off"] + np.pi) % TWO_PI - np.pi
    y0 = jnp.log(mc_s)
    y2 = jnp.arctanh(s1[..., 2] / P["caps"][0])
    # detector chart (inspiral_chart): y0 + log1p(z); legacy detector family: log(md)
    y0 = jnp.where(P["chart"] == 1, y0 + jnp.log1p(z), y0)
    y0 = jnp.where(P["chart"] == 3, jnp.log(md), y0)
    # mu chart: (mu1, mu2) replace (y0, y2)
    qm = 2 * e / (1 - 2 * e + jnp.sqrt(1 - 4 * e))
    psis = jnp.stack([_psi0(md), _psi2(md, qm / ((1 + qm) ** 2.0)), _psi3(md, qm, s1[..., 2], s2[..., 2])], -1)
    mu1 = psis @ U[0]; mu2 = psis @ U[1]
    is_mu = P["chart"] == 2
    y0 = jnp.where(is_mu, mu1, y0); y2 = jnp.where(is_mu, mu2, y2)
    return jnp.stack([y0, logit((q - P["q_min"]) / (P["q_max"] - P["q_min"])), y2,
                      jnp.arctanh(s2[..., 2] / P["caps"][1]), jnp.log(radius), angle, par, perp,
                      logit((z - P["z_min"]) / (P["z_max"] - P["z_min"]))], -1)


def log_jacobian(x, y, P):
    mc_s, e, z = x[..., 0], x[..., 1], x[..., 8]
    q = q_from_eta(e); c0, c1 = P["caps"][0], P["caps"][1]
    dqdt = (q - P["q_min"]) * (P["q_max"] - q) / (P["q_max"] - P["q_min"])
    d1 = c0 * (1 - (x[..., 4] / c0) ** 2); d2 = c1 * (1 - (x[..., 7] / c1) ** 2)
    dz = (z - P["z_min"]) * (P["z_max"] - z) / (P["z_max"] - P["z_min"])
    h2 = (1 + q ** 4) / (1 + q) ** 4
    J = (-jnp.log(mc_s) - log_jac_q(q) - jnp.log(dqdt) - jnp.log(d1) - jnp.log(d2)
         + jnp.log(h2) - 2 * y[..., 4] - jnp.log(dz))
    # inspiral_chart.mu_log_jacobian
    qm = 2 * e / (1 - 2 * e + jnp.sqrt(1 - 4 * e)); mass = mc_s * (1 + z)
    a = U[0, 0] - U[0, 2] / U[1, 2] * U[1, 0]; b = U[0, 1] - U[0, 2] / U[1, 2] * U[1, 1]
    cd = -(5 / 3) * a * _psi0(mass) - b * _psi2(mass, e)
    sd = _psi3(mass, qm, 1., 0.) - _psi3(mass, qm, 0., 0.)
    Jmu = jnp.log(jnp.abs(U[1, 2] * cd * sd * d1))
    return jnp.where(P["chart"] == 2, J + Jmu, J)


def log_native_prior(x, P, dc=None):
    mc_s, e, z = x[..., 0], x[..., 1], x[..., 8]
    q = q_from_eta(e)
    dc = comoving_distance(z) if dc is None else dc
    dl = (1 + z) * dc
    dd = dl / (1 + z) + (1 + z) * C_KMS / (H0 * E(z))
    lpdl = jnp.interp(jnp.log(dl), P["g_ldl"], P["g_lp"])
    return (jnp.log(mc_s) - 1.2 * jnp.log(q) + .4 * jnp.log1p(q) - log_jac_q(q) + 2 * jnp.log1p(z)
            - jnp.log(jnp.sum(x[..., 2:5] ** 2, -1)) - jnp.log(jnp.sum(x[..., 5:8] ** 2, -1)) + lpdl + jnp.log(dd))


def latent_logpdf(y, P):
    """Wrapped-azimuth Gaussian mixture in the chart (WrappedDensity.latent_logpdf)."""
    dx = y[..., None, _IX] - P["mu"][:, _IX]                               # (...,K,8)
    flat = dx.reshape((-1,) + dx.shape[-2:])                               # (N,K,8)
    v = jax.vmap(lambda L, d: solve_triangular(L, d.T, lower=True).T, (0, 1), 1)(P["L"], flat)
    quad = jnp.sum(v * v, -1).reshape(dx.shape[:-1])
    mean = P["mu"][:, 5] + jnp.sum(dx * P["slope"], -1)                   # (...,K)
    center = jnp.rint((mean - y[..., 5, None]) / TWO_PI)
    ks = jnp.arange(-KWRAP, KWRAP + 1)
    arg = (y[..., 5, None, None] + TWO_PI * (center[..., None] + ks) - mean[..., None]) / P["sd"][:, None]
    tt = jnp.where(jnp.abs(ks) <= P["kw"][:, None], -.5 * arg ** 2, -jnp.inf)
    terms = P["logc"] - .5 * quad + logsumexp(tt, -1)
    return logsumexp(terms, -1)


def observables(x):
    e = x[..., 1]; q = q_from_eta(e)
    s1, s2 = x[..., 2:5], x[..., 5:8]
    chi_p = jnp.maximum(jnp.hypot(s1[..., 0], s1[..., 1]),
                        q * (4 * q + 3) / (4 + 3 * q) * jnp.hypot(s2[..., 0], s2[..., 1]))
    return jnp.stack([x[..., 0], e, x[..., 8], q, (s1[..., 2] + q * s2[..., 2]) / (1 + q),
                      x[..., 0] * (1 + x[..., 8]), chi_p,
                      jnp.linalg.norm(s1, axis=-1), jnp.linalg.norm(s2, axis=-1)], -1)


def tree_features(x, y, P):
    q = q_from_eta(x[..., 1]); s1, s2 = x[..., 2:5], x[..., 5:8]
    a = jnp.linalg.norm(s1, axis=-1); b = jnp.linalg.norm(s2, axis=-1)
    chi = (s1[..., 2] + q * s2[..., 2]) / (1 + q)
    cp = jnp.maximum(jnp.linalg.norm(s1[..., :2], axis=-1),
                     q * (4 * q + 3) / (4 + 3 * q) * jnp.linalg.norm(s2[..., :2], axis=-1))
    src = jnp.log(x[..., 0]); det = src + jnp.log1p(x[..., 8])
    tm = P["tree_mass"]
    return jnp.stack([y[..., 0], y[..., 1], y[..., 2], y[..., 3], y[..., 4], jnp.sin(y[..., 5]), jnp.cos(y[..., 5]),
                      y[..., 6], y[..., 7], y[..., 8], a, b, chi, cp,
                      jnp.where(tm, src, 0.), jnp.where(tm, det, 0.)], -1)


def tree_logratio(V, P, chunk=50, depth_max=None):
    """Gradient-boosted tree tilt (rf_density.logratio). V (N, NFEAT) float64."""
    V = jax.lax.stop_gradient(V).astype(jnp.float32).astype(jnp.float64)
    T, NN = P["rf_feat"].shape
    nc = -(-T // chunk); pad = nc * chunk - T
    def padt(a, v):
        return jnp.concatenate([a, jnp.full((pad,) + a.shape[1:], v, a.dtype)]).reshape((nc, chunk) + a.shape[1:])
    arrs = (padt(P["rf_feat"], -2), padt(P["rf_thr"], 0.), padt(P["rf_left"], 0),
            padt(P["rf_right"], 0), padt(P["rf_val"], 0.))
    cols = jnp.arange(chunk)[None, :]

    def body(acc, a):
        feat, thr, left, right, val = a
        node = jnp.zeros((V.shape[0], chunk), jnp.int32)
        for _ in range((DEPTH_MAX if depth_max is None else depth_max) + 1):
            f = feat[cols, node]
            v = jnp.take_along_axis(V, jnp.maximum(f, 0), axis=1)
            nxt = jnp.where(v <= thr[cols, node], left[cols, node], right[cols, node])
            node = jnp.where(f >= 0, nxt, node)
        return acc + jnp.sum(P["rf_lr"] * val[cols, node], -1), None
    out, _ = jax.lax.scan(body, jnp.zeros(V.shape[0]), arrs)
    return P["rf_base"] + out


def histogram_logratio(O, P):
    """conditional_tilt.prediction times its selected strength. O (N, 9) observables."""
    O = jax.lax.stop_gradient(O)
    a = O[:, P["h_feat"][:, 0]]; b = O[:, P["h_feat"][:, 1]]                # (N,F)
    i = jnp.sum(P["h_edges"][None, :, 0, :] <= a[..., None], -1)
    j = jnp.sum(P["h_edges"][None, :, 1, :] <= b[..., None], -1)
    idx = i * P["h_width"] + j
    vals = P["h_lr"][jnp.arange(idx.shape[-1])[None, :], idx]
    return P["h_str"] * jnp.sum(vals, -1)


def _axis(v, knots, n):
    lower = jnp.clip(jnp.sum(knots <= v[..., None], -1) - 1, 0, n - 2)
    lo = jnp.take_along_axis(knots, lower[..., None], -1)[..., 0]
    hi = jnp.take_along_axis(knots, (lower + 1)[..., None], -1)[..., 0]
    frac = jnp.clip((v - lo) / (hi - lo), 0., 1.)
    return lower, frac


def spline_logratio(O, P):
    """spline_tilt.prediction (coefficients already carry the strength)."""
    kn = P["s_knots"][None]                                               # (1,P,2,K)
    a = O[:, P["s_feat"][:, 0]]; b = O[:, P["s_feat"][:, 1]]               # (N,P)
    i, fa = _axis(a, jnp.broadcast_to(kn[:, :, 0], a.shape + kn.shape[-1:]), P["s_n"][:, 0])
    j, fb = _axis(b, jnp.broadcast_to(kn[:, :, 1], b.shape + kn.shape[-1:]), P["s_n"][:, 1])
    pidx = jnp.arange(P["s_coef"].shape[0])
    c = lambda ii, jj: P["s_coef"][pidx, ii, jj]
    out = (c(i, j) * ((1 - fa) * (1 - fb)) + c(i, j + 1) * ((1 - fa) * fb)
           + c(i + 1, j) * (fa * (1 - fb)) + c(i + 1, j + 1) * (fa * fb))
    return jnp.sum(out, -1)


def log_likelihood_unmasked(x, P, dc=None):
    shape = x.shape[:-1]
    xf = x.reshape(-1, 9)
    y = chart(xf, P)
    O = observables(xf)
    lr = (tree_logratio(tree_features(xf, y, P), P) + histogram_logratio(O, P) + spline_logratio(O, P))
    dcf = None if dc is None else dc.reshape(-1)
    out = (latent_logpdf(y, P) + log_jacobian(xf, y, P) + lr - P["log_norm"]
           - log_native_prior(xf, P, dcf))
    return out.reshape(shape)


def log_smooth(x, P):
    """log L of a native (tree-tilted) fit without its tree, histogram and spline tilts, -inf off support.
    The tilts are a few nats; callers use this to skip the tree evaluation at negligible points."""
    good = support_mask(x, P); x = jnp.where(good[..., None], x, P["x_safe"]); y = chart(x, P)
    return jnp.where(good, latent_logpdf(y, P) + log_jacobian(x, y, P) - P["log_norm"] - log_native_prior(x, P), -jnp.inf)


def log_likelihood(x, P, dc=None):
    """x (..., 9) physical rows in COORDS order; -inf off support. Safe under grad."""
    if "cart" in P:                                 # replaced fit in the Cartesian-spin family
        import cartesian9d_likelihood as C9
        return C9.log_likelihood(x, P)
    x = jnp.asarray(x)
    good = support_mask(x, P)
    safe = jnp.where(good[..., None], x, P["x_safe"])
    if dc is not None:
        dc = jnp.where(good, dc, comoving_distance(P["x_safe"][8]))
    return jnp.where(good, log_likelihood_unmasked(safe, P, dc), -jnp.inf)


# vmapped over a stacked event axis, shared points
log_likelihood_events = jax.vmap(log_likelihood, in_axes=(None, 0))
