"""JAX port of the Cartesian-spin event likelihood of the low-mass waveform replacements.

Reference: gw-event-likelihood-fits @b051e7d, src/cartesian_spin_likelihood.py with the native
distance prior of src/cartesian_spin_archive.evaluate. The fit is a Gaussian mixture times a smooth
tilt in a signed chart of (log Mc, log q, six spin components, log(1+z)), so it is finite at zero
spin. Rows here use the native9d order x = [Mc_s, eta, s1, s2, z]; the reference takes q in place
of eta.

    log L = log g(y) + log tilt(y) + log|dy/dx| - log pi_mass - log p(z)

`pack_model(model)` returns a flat dict of arrays. Options of a fit (spin chart, mass frame, tilt
blocks) are encoded by which keys are present, so jit traces each structure once.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import expit, logsumexp

import native9d_likelihood as N9

jax.config.update("jax_enable_x64", True)

MARK = "cart"                                       # key marking a Cartesian event in the tables
SPIN_CHARTS = ("cartesian", "weighted_cartesian", "pn_phase")
MASS_KEYS = ("mc_det", "m1_det", "m2_det", "mtotal_det")
_T_ARR = ("center", "scale", "pivots", "coefficients", "condition_knots", "aligned_spin_knots", "q_knots",
          "primary_spin2_knots", "mass_redshift_knots", "mass_redshift_bandwidths", "primary_magnitude_knots",
          "primary_transverse_tail_pivots", "joint_cdf_knots", "joint_cdf_bandwidth",
          "physical_conditional_knots", "physical_conditional_bandwidth", "conditional_axes_order",
          "local_redshift_knots", "massspin_gate_knots", "massspin_gate_bandwidth", "massspin_response_knots",
          "massspin_response_bandwidth", "precession_redshift_pivots", "precession_redshift_cutoffs")
_T_SCALAR = ("bandwidth", "condition_bandwidth", "aligned_spin_bandwidth", "q_bandwidth",
             "primary_spin2_gate_bandwidth", "primary_magnitude_bandwidth", "primary_transverse_tail_bandwidth",
             "local_redshift_bandwidth", "precession_redshift_width", "precession_radius_width", "log_factor_limit")


# ---- packing ------------------------------------------------------------------
def pack_model(model):
    b = model["bounds"]; g = model["density"]
    if model["spin_chart"] not in SPIN_CHARTS or model["mass_frame"] not in ("source", "detector"):
        raise ValueError("unknown chart")
    extra = set(b) - {"mc_det_min", "mc_det_max", "q_min", "q_max", "m1_det_min", "m1_det_max", "m2_det_min",
                      "m2_det_max", "z_min", "z_max", "spin_caps", "distance", "mtotal_det_min", "mtotal_det_max",
                      "a1max", "a2max", "amax", "mc_min", "mc_max"}          # the reference ignores the last five
    if extra:
        raise ValueError("unported bounds: %s" % sorted(extra))
    w = np.asarray(g["weights"], float); mu = np.asarray(g["means"], float)
    L = np.linalg.cholesky(np.asarray(g["covariances"], float))
    lim = lambda k, d: float(d if b.get(k) is None else b[k])
    P = {MARK: np.float64(1.0), "g_mu": mu, "g_L": L,
         "g_logc": np.log(w) - 4.5 * np.log(2 * np.pi) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1),
         "caps": np.asarray(b["spin_caps"], float),
         "q_min": np.float64(lim("q_min", 0.0)), "q_max": np.float64(min(1.0, lim("q_max", 1.0))),
         "z_min": np.float64(lim("z_min", 0.0)), "z_max": np.float64(lim("z_max", np.inf)),
         "mlo": np.array([lim(k + "_min", -np.inf) for k in MASS_KEYS]),
         "mhi": np.array([lim(k + "_max", np.inf) for k in MASS_KEYS]),
         "g_ldl": np.log(np.asarray(b["distance"]["dl"], float)),
         "g_lp": np.asarray(b["distance"]["log_pdf_dl"], float)}
    P["chart_" + model["spin_chart"]] = np.float64(1.0)
    P["frame_" + model["mass_frame"]] = np.float64(1.0)
    c = model.get("correction")
    if c is not None:
        for k in ("center", "scale", "frequencies", "phases", "coefficients"):
            P["c_" + k] = np.asarray(c[k], float)
        if c.get("radial_features"):
            P["c_radial"] = np.float64(1.0)
    t = model.get("transverse_calibration")
    if t is not None:
        unk = {k for k in t if k not in _T_ARR + _T_SCALAR and isinstance(t[k], (int, float, list))}
        P["unported_fields"] = np.array(sorted(unk)) if unk else None
        if unk:
            raise ValueError("unported tilt fields: %s" % sorted(unk))
        P.pop("unported_fields")
        for k in _T_ARR:
            if t.get(k) is not None:
                P["t_" + k] = np.asarray(t[k], int if k == "conditional_axes_order" else float)
        for k in _T_SCALAR:
            if t.get(k) is not None:
                P["t_" + k] = np.float64(t[k])
    # a supported row for padding: the heaviest component mean, with q and spins pulled inside
    m = mu[np.argmax(w)]
    z = float(np.clip(np.expm1(m[8]), P["z_min"] * 1.001 + 1e-6, min(P["z_max"], 4.0) * 0.999))
    q = float(np.clip(np.exp(m[1]), P["q_min"] * 1.001, 0.999))
    md = float(np.exp(m[0])) * (1.0 if model["mass_frame"] == "detector" else 1 + z)
    md = float(np.clip(md, (P["mlo"][0] if P["mlo"][0] > 0 else md) * 1.0001, P["mhi"][0] * 0.9999))
    P["x_safe"] = np.array([md / (1 + z), q / (1 + q) ** 2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, z])
    return P


def is_cartesian(P):
    return MARK in P


# ---- chart --------------------------------------------------------------------
def _pn(mass, q, z):
    eta = q / (1 + q) ** 2
    b1 = (113 / 12 + 25 * q / 4) / (1 + q) ** 2
    b2 = (q ** 2 * 113 / 12 + 25 * q / 4) / (1 + q) ** 2
    return b2 / b1, 4 * np.pi / jnp.hypot(b1, b2), -2 / 3 * jnp.log(mass * (1 + z) / 10) - 3 / 5 * jnp.log(eta / .25)


def chart(mc, q, s, z, P):
    """(N, 9) chart rows from source chirp mass, q, spins (N, 6) and z."""
    y0 = jnp.log(mc) + (jnp.log1p(z) if "frame_detector" in P else 0.0)
    if "chart_cartesian" in P:
        r = s
    else:
        w = jnp.stack([q ** 2, q ** 2, q], -1)
        if "chart_pn_phase" in P:
            wz, shift, ls = _pn(mc, q, z)
            w = w.at[:, 2].set(wz)
        sc = jnp.sqrt(1 + w ** 2)
        a, b = s[:, :3], s[:, 3:]
        r = jnp.concatenate([(a + w * b) / sc, (b - w * a) / sc], -1)
        if "chart_pn_phase" in P:
            r = r.at[:, 2].set((r[:, 2] - shift) * jnp.exp(ls))
    return jnp.concatenate([y0[:, None], jnp.log(q)[:, None], r, jnp.log1p(z)[:, None]], -1)


def inverse_chart(y, P):
    """numpy inverse: (mc_source, q, spins, z) for chart rows."""
    z = np.expm1(y[:, 8]); q = np.exp(y[:, 1])
    mc = np.exp(y[:, 0] - (y[:, 8] if "frame_detector" in P else 0.0))
    s = y[:, 2:8].copy()
    if "chart_cartesian" not in P:
        w = np.column_stack([q ** 2, q ** 2, q])
        if "chart_pn_phase" in P:
            wz, shift, ls = (np.asarray(v) for v in _pn(mc, q, z))
            w[:, 2] = wz; s[:, 2] = s[:, 2] * np.exp(-ls) + shift
        sc = np.sqrt(1 + w ** 2); a, b = s[:, :3], s[:, 3:]
        s = np.column_stack([(a - w * b) / sc, (b + w * a) / sc])
    return mc, q, s, z


def log_chart_jacobian(mc, q, z, P):
    """log|d chart / d(Mc_s, q, s1, s2, z)|."""
    J = -jnp.log(mc) - jnp.log(q) - jnp.log1p(z)
    return J + (_pn(mc, q, z)[2] if "chart_pn_phase" in P else 0.0)


def log_mixture(y, P, idx=None):
    """mixture density in the chart, or its marginal in columns idx."""
    if idx is None:
        mu, L, logc = P["g_mu"], P["g_L"], P["g_logc"]
    else:
        idx = np.asarray(idx); C = P["g_L"] @ jnp.swapaxes(P["g_L"], 1, 2)
        lw = P["g_logc"] + 4.5 * math.log(2 * math.pi) + jnp.log(jnp.diagonal(P["g_L"], axis1=1, axis2=2)).sum(1)
        mu, L = P["g_mu"][:, idx], jnp.linalg.cholesky(C[:, idx][:, :, idx])
        logc = lw - .5 * len(idx) * math.log(2 * math.pi) - jnp.log(jnp.diagonal(L, axis1=1, axis2=2)).sum(1)
        y = y[:, idx]

    def one(Lk, mk, ck):
        v = solve_triangular(Lk, (y - mk).T, lower=True)
        return ck - .5 * jnp.sum(v * v, 0)
    return logsumexp(jax.vmap(one)(L, mu, logc), 0)


# ---- tilt ---------------------------------------------------------------------
def _cols(a):
    return a.reshape(a.shape[0], -1)


def _smooth(y, s, P):
    v = 4 * jnp.tanh((y - P["c_center"]) / P["c_scale"] / 4)
    i, j = np.triu_indices(9)
    cols = [v, v[:, i] * v[:, j], jnp.cos(v @ P["c_frequencies"].T + P["c_phases"])]
    if "c_radial" in P:
        r2 = jnp.stack([jnp.sum(s[:, :3] ** 2, 1), jnp.sum(s[:, 3:] ** 2, 1)], -1) / P["caps"] ** 2
        p, t = (4 * jnp.tanh(r2 / 2) - 1).T
        ns = v[:, np.array([0, 1, 8])]
        cols += [c[:, None] for c in (p, t, p ** 2, t ** 2, p * t, p ** 2 * t, p * t ** 2, p ** 2 * t ** 2)]
        cols += [p[:, None] * ns, t[:, None] * ns]
    return jnp.concatenate(cols, 1) @ P["c_coefficients"]


def _gates(edges):
    """differences of a sigmoid ladder with 0 and 1 appended on the last axis."""
    z = jnp.zeros(edges.shape[:-1] + (1,))
    return jnp.diff(jnp.concatenate([z, edges, z + 1], -1), axis=-1)


def _transverse(mc, q, s, z, P):
    """features of transverse_features, in the reference order, dotted with the coefficients."""
    T = {k[2:]: v for k, v in P.items() if k.startswith("t_")}
    s1, s2 = s[:, :3], s[:, 3:]
    r2 = s1[:, 0] ** 2 + s1[:, 1] ** 2
    a1sq, a2sq = jnp.sum(s1 ** 2, 1), jnp.sum(s2 ** 2, 1)
    primary = mc * (1 + q) ** .2 / q ** .6
    l1z, lmd = jnp.log1p(z), jnp.log(mc * (1 + z))
    aligned = (s1[:, 2] + q * s2[:, 2]) / (1 + q)
    ratio = q * (4 * q + 3) / (4 + 3 * q)
    perp2 = ratio ** 2 * (s2[:, 0] ** 2 + s2[:, 1] ** 2)
    prec2 = .012 * (jnp.logaddexp(r2 / .012, perp2 / .012) - math.log(2))
    sc = (jnp.stack([jnp.log(primary), q, l1z], -1) - T["center"]) / T["scale"]
    if "condition_knots" in T:
        local = _cols(_gates(expit((T["condition_knots"] - sc[:, :, None]) / T.get("condition_bandwidth", .14))))
    else:
        local = _cols(expit((sc[:, :, None] - np.array([-1., 0., 1.])) / .45)) - .5
    piv = T["pivots"]
    scdf = expit((piv ** 2 - r2[:, None]) / (2 * piv * T["bandwidth"]))
    F = [scdf, _cols(scdf[:, :, None] * local[:, None, :])]
    if "condition_knots" in T:
        F.append(local)
    if "aligned_spin_knots" in T:
        ac = expit((T["aligned_spin_knots"] - aligned[:, None]) / T["aligned_spin_bandwidth"])
        F += [ac, _cols(ac[:, :, None] * local[:, None, :]), expit((T["q_knots"] - q[:, None]) / T["q_bandwidth"])]
    if "primary_spin2_knots" in T:
        gates = _gates(expit((T["primary_spin2_knots"] - a1sq[:, None]) / T.get("primary_spin2_gate_bandwidth", .035)))
        sec = expit((piv ** 2 - a2sq[:, None]) / (2 * piv * .035))
        F += [_cols(gates[:, :, None] * sec[:, None, :]), gates]
    if "mass_redshift_knots" in T:
        ex = jnp.stack([lmd, l1z], -1)
        c = expit((T["mass_redshift_knots"] - ex[:, :, None]) / T["mass_redshift_bandwidths"][:, None])
        F += [_cols(c), _cols(c[:, 0, ::2, None] * c[:, 1, None, ::2])]
    if "primary_magnitude_knots" in T:
        F.append(expit((T["primary_magnitude_knots"] - a1sq[:, None]) / T["primary_magnitude_bandwidth"]))
    if "primary_transverse_tail_pivots" in T:
        tp = T["primary_transverse_tail_pivots"]
        F.append(expit((tp ** 2 - r2[:, None]) / (2 * tp * T["primary_transverse_tail_bandwidth"])))
    if "joint_cdf_knots" in T:
        ax = jnp.concatenate([lmd[:, None], q[:, None], s, l1z[:, None], prec2[:, None]], -1)
        cdf = expit((T["joint_cdf_knots"] - ax[:, :, None]) / T["joint_cdf_bandwidth"][:, None])
        F.append(_cols(cdf))
        i, j = np.triu_indices(9, k=1)
        body = cdf[:, :, np.array([1, 3])]
        F.append(_cols(body[:, i, :, None] * body[:, j, None, :]))
        F.append(_cols(body[:, np.array([0, 1, 8]), :, None] * body[:, 9, None, None, :]))
    if "physical_conditional_knots" in T:
        sp = jnp.stack([jnp.log(mc), prec2, aligned, a2sq], -1)
        spc = expit((T["physical_conditional_knots"] - sp[:, :, None]) / T["physical_conditional_bandwidth"][:, None])
        F.append(_cols(spc))
        resp = spc[:, np.array([0, 1, 1, 2, 2, 2]), :]
        F.append(_cols(resp[:, :, :, None] * cdf[:, T["conditional_axes_order"], :][:, :, None, :]))
        F.append(_cols(spc[:, 3, :, None] * gates[:, None, :]))
    if "local_redshift_knots" in T:
        zg = _gates(expit((T["local_redshift_knots"] - l1z[:, None]) / T["local_redshift_bandwidth"]))
        dep = jnp.concatenate([scdf, spc[:, 1, :], spc[:, 2, :]], -1)
        F.append(_cols(dep[:, :, None] * zg[:, None, :]))
    if "massspin_gate_knots" in T:
        lx = jnp.stack([jnp.log(mc), lmd, jnp.log(primary), q, l1z, r2, prec2], -1)
        ga = _gates(expit((T["massspin_gate_knots"] - lx[:, :5, None]) / T["massspin_gate_bandwidth"][:, None]))
        rs = expit((T["massspin_response_knots"] - lx[:, :, None]) / T["massspin_response_bandwidth"][:, None])
        for cnd, res in ((0, 4), (1, 4), (2, 5), (3, 5), (4, 5), (3, 6), (4, 6)):
            F.append(_cols(rs[:, res, :, None] * ga[:, cnd, None, :]))
    if "precession_redshift_pivots" in T:
        ed = expit((T["precession_redshift_cutoffs"] - l1z[:, None]) / T["precession_redshift_width"])
        rad = T["precession_redshift_pivots"]; wd = 2 * rad * T["precession_radius_width"]
        F.append(expit((rad ** 2 - r2[:, None]) / wd) * expit((rad ** 2 - perp2[:, None]) / wd)
                 * (ed[:, 1] - ed[:, 0])[:, None])
    out = jnp.concatenate(F, 1) @ T["coefficients"]
    if "log_factor_limit" in T:
        out = T["log_factor_limit"] * jnp.tanh(out / T["log_factor_limit"])
    return out


# ---- likelihood ---------------------------------------------------------------
def support_mask(x, P):
    """physical_support of the reference in native9d rows."""
    mc_s, e, z = x[..., 0], x[..., 1], x[..., 8]
    mc = mc_s * (1 + z); q = N9.q_from_eta(e)
    m1 = mc * (1 + q) ** .2 / q ** .6; m2 = m1 * q
    good = jnp.isfinite(x).all(-1) & (mc_s > 0) & (e > 0) & (e <= .25) & (q > 0) & (q <= 1) & (z >= 0)
    good &= (q >= P["q_min"]) & (q <= P["q_max"]) & (z >= P["z_min"]) & (z <= P["z_max"])
    v = jnp.stack([mc, m1, m2, m1 + m2], -1)
    good &= jnp.all((v >= P["mlo"]) & (v <= P["mhi"]), -1)
    return (good & (jnp.sum(x[..., 2:5] ** 2, -1) <= P["caps"][0] ** 2)
            & (jnp.sum(x[..., 5:8] ** 2, -1) <= P["caps"][1] ** 2))


def log_mass_prior(mc, q, z):
    """native mass prior per d(Mc_s) dq: uniform in detector-frame component masses."""
    return jnp.log(mc) - 1.2 * jnp.log(q) + .4 * jnp.log1p(q) + 2 * jnp.log1p(z)


def log_distance_prior(z, P):
    dc = N9.comoving_distance(z); dl = (1 + z) * dc
    dd = dl / (1 + z) + (1 + z) * N9.C_KMS / (N9.H0 * N9.E(z))
    return jnp.interp(jnp.log(dl), P["g_ldl"], P["g_lp"]) + jnp.log(dd)


def _unmasked(xf, P):
    mc, q, s, z = xf[:, 0], N9.q_from_eta(xf[:, 1]), xf[:, 2:8], xf[:, 8]
    y = chart(mc, q, s, z, P)
    out = (log_mixture(y, P) + log_chart_jacobian(mc, q, z, P) - log_mass_prior(mc, q, z) - log_distance_prior(z, P))
    if "c_coefficients" in P:
        out = out + _smooth(y, s, P)
    if "t_coefficients" in P:
        out = out + _transverse(mc, q, s, z, P)
    return out


def log_likelihood_unmasked(x, P, block=1024):
    xf = x.reshape(-1, 9); n = xf.shape[0]
    if n <= block:
        return _unmasked(xf, P).reshape(x.shape[:-1])
    nb = -(-n // block)                              # blocks keep the feature matrix small
    xp = jnp.concatenate([xf, jnp.tile(P["x_safe"], (nb * block - n, 1))])
    return jax.lax.map(lambda b: _unmasked(b, P), xp.reshape(nb, block, 9)).reshape(-1)[:n].reshape(x.shape[:-1])


def log_likelihood(x, P):
    """x (..., 9) rows [Mc_s, eta, s1, s2, z]; -inf off support."""
    x = jnp.asarray(x); good = support_mask(x, P)
    return jnp.where(good, log_likelihood_unmasked(jnp.where(good[..., None], x, P["x_safe"]), P), -jnp.inf)
