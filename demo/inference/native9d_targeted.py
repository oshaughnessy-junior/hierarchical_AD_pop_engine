"""Event-targeted estimators for the analytic channels (field B / Bmix, channel C of B_c, B_d).

For an analytic channel with normalised density p(x | theta) over x = (Mc_s, eta, s1, s2) and
redshift law p(z | kappa), event i contributes

    I_i = R int dx dz p(x | theta) p(z | kappa) L_i(x, z).

We draw M points per event from the event fit's own untilted wrapped-Gaussian proposal q_i
(the producer's draw_unconditioned; it approximates the native PE posterior) and use

    I_i ~ R (1/M) sum_m p(x_m | theta) p(z_m | kappa) L_i(x_m, z_m) / q_i(x_m, z_m),

unbiased because q_i > 0 on the whole chart domain (draws outside the fit's support count
as zero). log q_i = latent_logpdf(y(x)) + log|dy/dx| in the fit chart. The draws and
log L_i - log q_i are fixed (no dependence on theta, kappa, the cascade key or the proposal),
so these terms carry no recentring or key noise.

Population densities in the event coordinates:
  masses   p(m1, m2) |d(m1, m2)/d(Mc, eta)|, |J| = Mc eta^(-6/5) / sqrt(1 - 4 eta)
           field: 2 tn(m1) tn(m2) on [FIELD_MLO, FIELD_MHI] (sorted iid pair);
           Bmix: 2 p_mix(m1) p_mix(m2); channel C: p(m1) Beta(m2/m1) / m1.
  spins    per component p(a) p(cos t) / (2 pi a^2) (Cartesian).
"""
import math, os, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import beta as _jbeta

import native9d_likelihood as N9
from native4d_population import log_pz

jax.config.update("jax_enable_x64", True)


# ---- preparation (theta independent) --------------------------------------------
def _base_fn():
    def f(x, P):
        good = N9.support_mask(x, P)
        safe = jnp.where(good[..., None], x, P["x_safe"])
        y = N9.chart(safe, P)
        lq = N9.latent_logpdf(y, P) + N9.log_jacobian(safe, y, P)
        ll = N9.log_likelihood_unmasked(safe, P)
        return jnp.where(good, ll - lq, -jnp.inf)
    return jax.jit(f)


def geometry(x):
    """theta-independent pieces for draws x (..., 9)."""
    mc, eta, z = x[..., 0], x[..., 1], x[..., 8]
    d = np.sqrt(np.clip(1 - 4 * eta, 1e-300, None))
    M = mc * eta ** -0.6
    m1, m2 = M * (1 + d) / 2, M * (1 - d) / 2
    a1 = np.linalg.norm(x[..., 2:5], axis=-1); a2 = np.linalg.norm(x[..., 5:8], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c1 = np.where(a1 > 0, x[..., 4] / a1, 0.0); c2 = np.where(a2 > 0, x[..., 7] / a2, 0.0)
        logJ = np.log(mc) - 1.2 * np.log(eta) - np.log(d)
        lspin = -2 * math.log(2 * math.pi) - 2 * np.log(a1) - 2 * np.log(a2)
    return dict(m1=m1, m2=m2, a1=a1, a2=a2, c1=c1, c2=c2, z=z, logJ=logJ, lspin=lspin)


_W = {}


def _winit(tables_npz):
    import native9d_population as NP9
    _W["tab"] = NP9.EventTables9D(tables_npz); _W["f"] = _base_fn()


def _wrun(task):
    events, draws_dir, names = task
    out = {}
    for i in events:
        x = np.load(os.path.join(draws_dir, names[i] + ".npy"))
        fin = np.isfinite(x).all(1)
        P = N9.as_jax(_W["tab"].params(i))
        xs = np.where(fin[:, None], x, np.asarray(P["x_safe"]))
        b = np.asarray(_W["f"](jnp.asarray(xs), P))
        out[i] = np.where(fin, b, -np.inf)
    return out


def prepare(tables_npz, draws_dir, out_npz, workers=8):
    """log L - log q and geometry for every event's draws -> out_npz."""
    import multiprocessing as mp
    import native9d_population as NP9
    tab = NP9.EventTables9D(tables_npz); names = tab.names; E = len(names)
    M = len(np.load(os.path.join(draws_dir, names[0] + ".npy")))
    old = os.environ.get("XLA_FLAGS")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    try:
        with mp.get_context("spawn").Pool(workers, initializer=_winit, initargs=(tables_npz,)) as pool:
            parts = pool.map(_wrun, [(list(range(w, E, workers)), draws_dir, names) for w in range(workers)], chunksize=1)
    finally:
        os.environ.pop("XLA_FLAGS", None) if old is None else os.environ.__setitem__("XLA_FLAGS", old)
    base = np.full((E, M), -np.inf)
    for p in parts:
        for i, b in p.items():
            base[i] = b
    X = np.stack([np.load(os.path.join(draws_dir, n + ".npy")) for n in names])
    g = geometry(np.where(np.isfinite(X), X, 0.5))
    np.savez(out_npz, names=np.array(names), base=base, **g)
    return out_npz


# ---- runtime --------------------------------------------------------------------
class TargetedTerms:
    def __init__(self, npz, names):
        z = np.load(npz, allow_pickle=True)
        order = [list(map(str, z["names"])).index(n) for n in names]
        self.M = z["base"].shape[1]
        base = z["base"][order]
        self.valid = np.isfinite(base)
        self.base = jnp.asarray(np.where(self.valid, base, -1e30))
        for k in ("m1", "m2", "a1", "a2", "c1", "c2", "z", "logJ", "lspin"):
            v = z[k][order]
            setattr(self, k, jnp.asarray(np.where(self.valid, v, {"m1": 20.0, "m2": 10.0, "a1": 0.3, "a2": 0.3,
                                                                  "z": 0.3}.get(k, 0.0))))
        self.lnM = math.log(self.M)

    def _reduce(self, la):
        a = jnp.where(self.valid, la + self.base, -jnp.inf)
        # an event with no contributing draw would give logsumexp(-inf...) a NaN gradient:
        # use a finite floor instead (its weight in any sum is exp(-1e30) = 0)
        a = jnp.where(jnp.isfinite(a), a, -1e30)
        lse = logsumexp(a, 1)
        return lse - self.lnM, jnp.exp(2 * lse - logsumexp(2 * a, 1))

    def field(self, pl, S9, th, kappa, mix=False):
        """(log I_i / R_B, ESS_i) for field B (or Bmix)."""
        if mix:
            lpm = self._log_p_mix(pl, th, self.m1) + self._log_p_mix(pl, th, self.m2)
        else:
            lpm = (pl._tn_logpdf_trunc(self.m1, th["mu_B"], th["sig_B"], S9.FIELD_MLO, S9.FIELD_MHI)
                   + pl._tn_logpdf_trunc(self.m2, th["mu_B"], th["sig_B"], S9.FIELD_MLO, S9.FIELD_MHI))
        s, d = th["slope_B"], th["dipole_B"]
        lps = (S9.log_p_mag_slope(self.a1, s) + S9.log_p_mag_slope(self.a2, s)
               + S9.log_p_cos(self.c1, d) + S9.log_p_cos(self.c2, d))
        la = math.log(2.0) + lpm + self.logJ + lps + self.lspin + log_pz(self.z, kappa)
        return self._reduce(la)

    @staticmethod
    def _log_p_mix(pl, th, m):
        lo, hi = pl.BMIX_MLO, pl.BMIX_MHI
        grid = jnp.linspace(lo, hi, 2001); dg = grid[1] - grid[0]
        alpha, f = th["alpha_B"], th["f_peakB"]
        log_pl = -alpha * jnp.log(m) - jnp.log(jnp.sum(grid ** (-alpha)) * dg)
        log_pl = jnp.where((m >= lo) & (m <= hi), log_pl, -jnp.inf)
        log_pk = pl._tn_logpdf_trunc(m, th["mu_B"], th["sig_B"], lo, hi)
        fl = lambda v: jnp.where(jnp.isfinite(v), v, -1e30)     # keeps d/d f_peakB finite outside [lo, hi]
        return jnp.logaddexp(fl(jnp.log1p(-f) + log_pl), fl(jnp.log(f) + log_pk))

    def channel_c(self, pl, S9, th, kappa):
        """(log I_i / R_C, ESS_i) for the analytic channel C (pl or gauss)."""
        m1, m2 = self.m1, self.m2
        if pl.CHANNEL_C == "pl":
            a1 = 1.0 - pl.C_ALPHA
            lp1 = (math.log(abs(a1)) - pl.C_ALPHA * jnp.log(m1)
                   - math.log(abs(pl.C_MHI ** a1 - pl.C_MLO ** a1)))
            lp1 = jnp.where((m1 >= pl.C_MLO) & (m1 <= pl.C_MHI), lp1, -jnp.inf)
        else:
            lo, hi = S9.c_mass_bounds(pl)
            lp1 = pl._tn_logpdf_trunc(m1, th["mu_C"], th["sig_C"], lo, hi)
        q = m2 / m1
        lpm = lp1 + _jbeta.logpdf(q, pl.C_QA, pl.C_QB) - jnp.log(m1)
        s = S9.C9_SLOPE[pl.CHANNEL_C]
        lps = S9.log_p_mag_slope(self.a1, s) + S9.log_p_mag_slope(self.a2, s) + 2 * math.log(0.5)
        la = lpm + self.logJ + lps + self.lspin + log_pz(self.z, kappa)
        return self._reduce(la)
