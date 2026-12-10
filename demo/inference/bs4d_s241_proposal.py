"""S241011k's event term at fixed population points with an event-targeted estimator (no fitting).

lnI = log sum_ch R_ch I_ch,  I_ch = int p_ch(x) f(x) dx,  x = (source Mc, eta, chi_eff).
f is the event likelihood: fit4 (4D fit, z integrated under p(z|kappa) at the point's kappa), fit3 (the same at kappa 0),
nal (3D NAL Gaussian), samp (kernel estimate on the 3D reference samples; cardassia only, as bs4d_s241_samples.py).

Analytic channels (field B: Gaussian pair or PL+peak mixture; channel C of B_c and B_d) are integrated by importance
sampling. The proposal is a mixture of Student-t components in y = (Mc, q, chi_eff), adapted to p_ch * f by weighted EM
(population Monte Carlo), plus a fixed broad component so the weights stay bounded. The engine clips m2 at 1.01 M_MIN;
the draws that land on that line are a separate 2D integral in (Mc, chi_eff).

Cascade channels (A; channel C of B_b) keep the engine's draws (masses, generations, weights). chi_eff is integrated
exactly over its law given each draw: for A the tilts are drawn after the cascade (cos t ~ U[-1,1], independent of
the weights), so chi_eff is a sum of two uniforms; for the aligned-seed cascade it is the frozen-normal draw around the
tilt moments, so it is Gaussian. This conditioning is unbiased for the implemented model. It removes tilt noise only:
which masses the cascade reaches is unchanged, and the cascade cannot be retargeted without bias because its merger
weight is 0.5 (w_i + w_j), exact only when the natal weights are uniform.

Modes:
  point OUT_JSON RESULT_JSON [--configs 50005:None,...] [--kinds fit4,fit3,nal,samp] [--ref REF_NPZ] [--checks]
  synth OUT_JSON          known-answer test: Gaussian-pair field x NAL against direct quadrature.
"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy import stats, special
from scipy.special import logsumexp as lse
import jax, jax.numpy as jnp
import hier_map_laplace as H
import native4d_population as NP

EV = "S241011k"
WS = os.environ.get("HIER_WS", os.path.expanduser("~/20261120-hier-reassess"))
H.M_MAX_LO = 20.0; H.FREE_KAPPA = (-1.0, 7.0); H.KAPPA_INIT = 2.7; H.LOG_R_RANGE = (-8.0, 12.0)   # as bs4d_s241_fitterm.py
MULT = {"N_C": 1}
_orig_configure = H.configure


def _configure(pl, *a, **k):
    out = _orig_configure(pl, *a, **k); pl.N_C = 2500 * MULT["N_C"]; return out


H.configure = _configure
REF_BOX = dict(chi=(0.45, 0.593), eta=(0.150, 0.206))      # reference 1% / 99% quantiles (README Table 4)


SELECTION = {"v": "injections"}       # the event term does not use selection; "grid" skips loading the injections


def make_args(f_dep):
    return argparse.Namespace(catalog=f"{WS}/inputs/full_o3_o4a_o4b_catalog_NAL_exNSBH_etafix.npz", pdet_grid=f"{WS}/inputs/mass_pdet_grid_kappa2.7.npz",
        pdet_z_grid=f"{WS}/inputs/combined_pdet_grid_mmin2_refinedz.npz", likelihood="native4d", kappa=2.7, native4d_tables=f"{WS}/runs/A_tables/native4d_events.npz",
        native4d_tiers="primary", native4d_nodes=32, native4d_window=False, selection=SELECTION["v"], injection_file=f"{WS}/inputs/derived/gwtc5_o4ab_found.npz",
        event_subset="o4", f_dep=f_dep, exclude_events=None)


def nal_event():
    cat = np.load(f"{WS}/inputs/full_o3_o4a_o4b_catalog_NAL_exNSBH_etafix.npz", allow_pickle=True)
    i = [str(n) for n in cat["names"]].index(EV)
    return np.asarray(cat["centers"][i], float), np.asarray(cat["covs"][i], float)


# ---------------------------------------------------------------- event likelihoods
class KDE:
    """bs4d_s241_samples.py's L_samp: weighted Gaussian kernel, Scott bandwidth, standardised coordinates; -inf outside the 8h box."""
    def __init__(self, path):
        r = np.load(path); self.xs = np.asarray(r["x"], float); w = np.asarray(r["w"], float); self.ws = w / w.sum()
        self.mu = (self.ws[:, None] * self.xs).sum(0); self.sd = np.sqrt((self.ws[:, None] * (self.xs - self.mu) ** 2).sum(0))
        self.neff = 1.0 / np.sum(self.ws ** 2); self.h = self.neff ** (-1.0 / 7.0)
        self.us = (self.xs - self.mu) / self.sd; self.lognorm = -1.5 * np.log(2 * np.pi) - 3 * np.log(self.h) - np.sum(np.log(self.sd))
        self.lo, self.hi = self.us.min(0) - 8 * self.h, self.us.max(0) + 8 * self.h
        self.lw = np.log(np.maximum(self.ws, 1e-300)); self.uu = np.sum(self.us ** 2, 1)

    def logL(self, xd, chunk=1024, with_dist=False):
        ud = (xd - self.mu) / self.sd; inside = np.where(np.all((ud > self.lo) & (ud < self.hi), 1))[0]
        out = np.full(len(xd), -np.inf); dmin = np.full(len(xd), np.inf)
        for c0 in range(0, len(inside), chunk):
            sel = inside[c0:c0 + chunk]; u = ud[sel]
            d2 = np.maximum((np.sum(u ** 2, 1)[:, None] + self.uu[None, :] - 2 * u @ self.us.T) / self.h ** 2, 0)
            lk = self.lw[None, :] - 0.5 * d2; out[sel] = lse(lk, 1) + self.lognorm
            if with_dist: dmin[sel] = np.sqrt(d2.min(1))
        return (out, dmin) if with_dist else out


class Event:
    def __init__(self, like, ref=None):
        j = like.names4.index(EV)
        self.P = jax.tree_util.tree_map(lambda a: a[j], like.P); self.t, self.lwt = like.t[j], like.lwt[j]
        self.C, V = nal_event(); V = 0.5 * (V + V.T); self.prec = np.linalg.inv(V); self.ld = np.linalg.slogdet(V)[1]; self.V = V
        self.kde = KDE(ref) if ref else None
        P, t, lwt = self.P, self.t, self.lwt
        self._f = jax.jit(lambda x, kp: NP.event_inner(P, t, lwt, x, kp, NP.log_norm_pz(kp)))

    def logf(self, kind, x, kappa=0.0, chunk=8192):
        x = np.asarray(x, float); out = np.full(len(x), -np.inf)
        ok = np.all(np.isfinite(x), 1) & (x[:, 0] > 0) & (x[:, 1] > 0) & (x[:, 1] <= 0.25)
        idx = np.where(ok)[0]
        if kind == "nal":
            d = x[idx] - self.C; out[idx] = -0.5 * np.einsum("ni,ij,nj->n", d, self.prec, d) - 0.5 * self.ld - 1.5 * np.log(2 * np.pi)
        elif kind == "samp":
            out[idx] = self.kde.logL(x[idx])
        else:
            kp = jnp.asarray(float(kappa) if kind == "fit4" else 0.0)
            for c0 in range(0, len(idx), chunk):
                sel = idx[c0:c0 + chunk]; xx = np.zeros((chunk, 3)); xx[:] = [9.0, 0.2, 0.0]; xx[:len(sel)] = x[sel]
                v = np.asarray(self._f(jnp.asarray(xx), kp))[:len(sel)]
                out[sel] = np.where(v < -1e9, -np.inf, v)
        return out


# ---------------------------------------------------------------- coordinates
def y2m(y):
    Mc, q, chi = y[:, 0], y[:, 1], y[:, 2]
    with np.errstate(all="ignore"):
        m1 = Mc * (1 + q) ** 0.2 * q ** -0.6
    return m1, q * m1, chi


def y2x(y):
    q = y[:, 1]
    return np.column_stack([y[:, 0], q / (1 + q) ** 2, y[:, 2]])


def mc_of(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def line_m1(Mc, c):
    """m1 on the m2 = c line with chirp mass Mc (Mc is increasing in m1); nan where Mc < Mc(c, c)."""
    lo = np.full(len(Mc), c, float); hi = np.full(len(Mc), 1e4)
    for _ in range(80):
        mid = 0.5 * (lo + hi); up = mc_of(mid, c) < Mc; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    m1 = 0.5 * (lo + hi)
    return np.where(Mc >= mc_of(c, c), m1, np.nan)


def lnorm(x, mu, sig):
    return -0.5 * ((x - mu) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi)


# ---------------------------------------------------------------- analytic channels
class Analytic:
    """Density of an analytic channel in (m1, m2, chi_eff) (continuous part, m1 >= m2) and on the m2 = c clip line
    (density in (m1, chi_eff)). Mirrors two_channel_demo.make_channelB_sampler, make_channelB_mix_sampler and
    make_channelC_sampler; the chi clip at +-0.99 puts mass P(|chi| > 0.99) on two planes, bounded separately."""
    def __init__(self, kind, th, pl):
        M = pl.M; self.kind = kind; self.c = M.M_MIN * 1.01; self.chi_clip = 0.99
        if kind in ("Bgauss", "Bmix"):
            self.logR = float(th["log_R_B"]); self.mchi, self.schi = float(th["mu_chiB"]), float(th["sig_chiB"])
        else:
            self.logR = float(th["log_R_C"]); self.mchi, self.schi = 0.0, float(pl.C_CHI_SIG); self.qa, self.qb = float(pl.C_QA), float(pl.C_QB)
        if kind == "Bgauss":
            self.mu, self.sig = float(th["mu_B"]), float(th["sig_B"]); self.hi = M.M_MAX * 0.99
        elif kind == "Bmix":
            self.lo, self.hi = float(pl.BMIX_MLO), float(pl.BMIX_MHI)
            f, mu, sig, al = (float(th[k]) for k in ("f_peakB", "mu_B", "sig_B", "alpha_B"))
            grid = np.linspace(self.lo, self.hi, 2001); dg = grid[1] - grid[0]; norm_pl = np.sum(grid ** (-al)) * dg
            a_, b_ = (self.lo - mu) / sig, (self.hi - mu) / sig; Zt = stats.norm.cdf(b_) - stats.norm.cdf(a_)
            def lp(m):   # engine's log_p_mix (grid-normalised PL + truncated normal)
                return np.logaddexp(np.log1p(-f) - al * np.log(m) - np.log(norm_pl), np.log(f) + lnorm(m, mu, sig) - np.log(Zt))
            fine = np.linspace(self.lo, self.hi, 400001); self.logZ = np.log(np.trapezoid(np.exp(lp(fine)), fine))
            self._lp = lp
        elif kind == "Cgauss":
            self.mu, self.sig = float(th["mu_C"]), float(th["sig_C"]); self.m1lo, self.m1hi = M.M_MIN * 1.2, pl.M_MAX_PROP * 0.99
        elif kind == "Cpl":
            self.m1lo, self.m1hi, self.al = float(pl.C_MLO), float(pl.C_MHI), float(pl.C_ALPHA)
            a1 = 1 - self.al; self.lpn = np.log(a1 / (self.m1hi ** a1 - self.m1lo ** a1))
        self.has_line = kind != "Bmix"

    def lchi(self, chi):
        return np.where(np.abs(chi) < self.chi_clip, lnorm(chi, self.mchi, self.schi), -np.inf)

    def p_chi_clip(self):
        return float(stats.norm.sf((self.chi_clip - self.mchi) / self.schi) + stats.norm.cdf((-self.chi_clip - self.mchi) / self.schi))

    def _lm1C(self, m1):
        if self.kind == "Cgauss":
            return np.where((m1 > self.m1lo) & (m1 < self.m1hi), lnorm(m1, self.mu, self.sig), -np.inf)
        return np.where((m1 >= self.m1lo) & (m1 <= self.m1hi), self.lpn - self.al * np.log(m1), -np.inf)

    def logp_m(self, m1, m2, chi):
        with np.errstate(all="ignore"):
            if self.kind == "Bgauss":
                ok = (m2 > self.c) & (m2 <= m1) & (m1 < self.hi)
                v = np.log(2) + lnorm(m1, self.mu, self.sig) + lnorm(m2, self.mu, self.sig)
            elif self.kind == "Bmix":
                ok = (m2 >= self.lo) & (m2 <= m1) & (m1 <= self.hi)
                v = np.log(2) + self._lp(m1) + self._lp(m2) - 2 * self.logZ
            else:
                q = m2 / m1; ok = (m2 > self.c) & (q <= 1)
                v = self._lm1C(m1) + stats.beta.logpdf(q, self.qa, self.qb) - np.log(m1)
            return np.where(ok & np.isfinite(m1) & np.isfinite(m2), v, -np.inf) + self.lchi(chi)

    def logp_line(self, m1, chi):
        with np.errstate(all="ignore"):
            if self.kind == "Bgauss":
                ok = (m1 > self.c) & (m1 < self.hi)
                v = np.log(2) + lnorm(m1, self.mu, self.sig) + stats.norm.logcdf((self.c - self.mu) / self.sig)
            else:
                ok = m1 > self.c
                v = self._lm1C(m1) + stats.beta.logcdf(self.c / m1, self.qa, self.qb)
            return np.where(ok & np.isfinite(m1), v, -np.inf) + self.lchi(chi)

    # target densities in the integration coordinates
    def logp_y(self, y):
        m1, m2, chi = y2m(y)
        ok = (y[:, 1] > 0) & (y[:, 1] <= 1) & (y[:, 0] > 0)
        with np.errstate(all="ignore"):
            v = self.logp_m(m1, m2, chi) + 2 * np.log(m1) - np.log(y[:, 0])
        return np.where(ok, v, -np.inf)

    def line_x(self, z):
        m1 = line_m1(z[:, 0], self.c); c = self.c
        return m1, np.column_stack([z[:, 0], m1 * c / (m1 + c) ** 2, z[:, 1]])

    def logp_z(self, z):
        m1, _ = self.line_x(z); c = self.c
        with np.errstate(all="ignore"):
            dmc = z[:, 0] * (0.6 / m1 - 0.2 / (m1 + c))
            v = self.logp_line(m1, z[:, 1]) - np.log(dmc)
        return np.where(np.isfinite(m1), v, -np.inf)


# ---------------------------------------------------------------- adaptive importance sampling
class TMix:
    def __init__(self, w, mus, covs, df=5.0):
        w = np.asarray(w, float); self.w = w / w.sum(); self.mus = [np.asarray(m, float) for m in mus]
        self.covs = [0.5 * (np.asarray(c, float) + np.asarray(c, float).T) for c in covs]; self.d = len(self.mus[0])
        self.dfs = list(df) if isinstance(df, (list, tuple)) else [float(df)] * len(self.mus)
        self.comp = [stats.multivariate_t(loc=m, shape=c, df=f) for m, c, f in zip(self.mus, self.covs, self.dfs)]

    def sample(self, n, rng):
        cnt = rng.multinomial(n, self.w)
        Y = [np.asarray(c.rvs(size=k, random_state=rng)).reshape(-1, self.d) for c, k in zip(self.comp, cnt) if k > 0]
        Y = np.concatenate(Y, 0); return Y[rng.permutation(len(Y))]

    def logpdf(self, Y):
        return lse(np.stack([np.log(w) + c.logpdf(Y) for w, c in zip(self.w, self.comp)], 0), 0)

    def mixed(self, other, a):
        return TMix(np.concatenate([(1 - a) * self.w, a * other.w]), self.mus + other.mus, self.covs + other.covs, self.dfs + other.dfs)


def wem(Y, w, K, rng, iters=80):
    """Weighted EM for a K-component Gaussian mixture (means, covariances, weights)."""
    w = w / w.sum(); n, d = Y.shape
    gm = (w[:, None] * Y).sum(0); gc = np.cov(Y.T, aweights=w) + 1e-12 * np.eye(d); reg = 1e-4 * np.diag(np.diag(gc))
    mus = Y[rng.choice(n, size=K, p=w)]; covs = [gc.copy() for _ in range(K)]; pis = np.full(K, 1.0 / K)
    for _ in range(iters):
        lr = np.stack([np.log(pis[k]) + stats.multivariate_normal(mus[k], covs[k], allow_singular=True).logpdf(Y) for k in range(K)], 1)
        r = np.exp(lr - lse(lr, 1, keepdims=True)) * w[:, None]; Nk = r.sum(0)
        keep = Nk > 1e-4
        if not keep.all():
            r, Nk = r[:, keep], Nk[keep]; K = int(keep.sum())
        pis = Nk / Nk.sum(); mus = (r.T @ Y) / Nk[:, None]
        covs = [((r[:, k:k + 1] * (Y - mus[k])).T @ (Y - mus[k])) / Nk[k] + reg for k in range(K)]
    return pis, list(mus), covs


def adapt(logt, mix0, broad, rng, n=20000, rounds=5, K=3, infl=1.5, a_def=0.15, log=None):
    mix = mix0; hist = []
    for r in range(rounds):
        Y = mix.sample(n, rng); lw = logt(Y) - mix.logpdf(Y); ok = np.isfinite(lw)
        if ok.sum() < 10:
            hist.append(dict(round=r, n_ok=int(ok.sum()))); continue
        w = np.exp(lw[ok] - lw[ok].max()); ess = w.sum() ** 2 / np.sum(w ** 2)
        hist.append(dict(round=r, n_ok=int(ok.sum()), ess=float(ess), logI=float(lse(lw[ok]) - np.log(n))))
        pis, mus, covs = wem(Y[ok], w, K if ess > 30 else 1, rng)
        mix = TMix(pis, mus, [infl * c for c in covs]).mixed(broad, a_def)
    return mix, hist


def estimate(logt, mix, rng, n, Xmap=None):
    Y = mix.sample(n, rng); lt = logt(Y); lw = lt - mix.logpdf(Y); lw = np.where(np.isfinite(lw), lw, -np.inf)
    logI = lse(lw) - np.log(n); w = np.exp(lw - lw.max())
    m1w, m2w = np.mean(w), np.mean(w ** 2)
    rel_sd = float(np.sqrt(max(m2w - m1w ** 2, 0) / n) / m1w) if m1w > 0 else float("nan")
    return dict(logI=float(logI), rel_sd=rel_sd, ess=float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0,
                logS1=float(lse(lw) - np.log(n)), logS2=float(lse(2 * lw) - 2 * np.log(n))), Y, lw


def wquant(v, w, p):
    o = np.argsort(v); c = np.cumsum(w[o]); c /= c[-1]
    return float(np.interp(p, c, v[o]))


def location(X, lw):
    """Where the integrand sits: weighted quantiles of chi and eta, share inside the reference 1-99% box."""
    ok = np.isfinite(lw)
    if not ok.any():
        return {}
    X, w = X[ok], np.exp(lw[ok] - lw[ok].max())
    inbox = (X[:, 2] >= REF_BOX["chi"][0]) & (X[:, 2] <= REF_BOX["chi"][1]) & (X[:, 1] >= REF_BOX["eta"][0]) & (X[:, 1] <= REF_BOX["eta"][1])
    return dict(chi_q50=wquant(X[:, 2], w, .5), chi_q05=wquant(X[:, 2], w, .05), chi_q95=wquant(X[:, 2], w, .95),
                eta_q50=wquant(X[:, 1], w, .5), Mc_q50=wquant(X[:, 0], w, .5), share_in_ref_box=float(w[inbox].sum() / w.sum()))


def init_mixes(ev, rng):
    """Event component from NAL draws mapped to y = (Mc, q, chi), broad defensive component, and their 2D line versions."""
    X = rng.multivariate_normal(ev.C, ev.V, 20000); eta = np.clip(X[:, 1], 0.02, 0.2499)
    q = (1 - 2 * eta - np.sqrt(1 - 4 * eta)) / (2 * eta); Y = np.column_stack([X[:, 0], q, X[:, 2]])
    evm = TMix([1.0], [Y.mean(0)], [4.0 * np.cov(Y.T)])
    broad = TMix([1.0], [np.array([ev.C[0], 0.45, 0.25])], [np.diag([0.35, 0.30, 0.35]) ** 2], df=3.0)
    evz = TMix([1.0], [Y.mean(0)[[0, 2]]], [4.0 * np.cov(Y[:, [0, 2]].T)])
    broadz = TMix([1.0], [np.array([ev.C[0], 0.25])], [np.diag([0.35, 0.35]) ** 2], df=3.0)
    return evm.mixed(broad, 0.5), broad, evz.mixed(broadz, 0.5), broadz


def analytic_term(ch, ev, kinds, kappa, rng, mixes, n_adapt=20000, rounds=5, n_final=200000):
    """Per kind: log(R_ch I_ch) for the continuous part plus the clip line, IS diagnostics and integrand location."""
    mix0, broad, mixz0, broadz = mixes; out = {}
    for kind in kinds:
        t0 = time.time()
        lt = lambda Y: ch.logp_y(Y) + ev.logf(kind, y2x(Y), kappa)
        mix, hist = adapt(lt, mix0, broad, rng, n=n_adapt, rounds=rounds)
        res, Y, lw = estimate(lt, mix, rng, n_final); loc = location(y2x(Y), lw)
        d = dict(cont=res, adapt=hist, loc=loc)
        if ch.has_line:
            ltz = lambda Z: ch.logp_z(Z) + ev.logf(kind, ch.line_x(Z)[1], kappa)
            mixz, histz = adapt(ltz, mixz0, broadz, rng, n=n_adapt // 2, rounds=rounds)
            rz, Z, lwz = estimate(ltz, mixz, rng, n_final // 4); d.update(line=rz, line_adapt=histz)
        parts = [res] + ([d["line"]] if ch.has_line else [])
        logI = lse([p["logI"] for p in parts]); var = sum((np.exp(p["logI"] - logI) * p["rel_sd"]) ** 2 for p in parts if np.isfinite(p["logI"]))
        # chi clip planes (mass P(|chi| > 0.99) at chi = +-0.99): record that mass and how far f at chi = 0.99 sits below its peak
        fin = np.isfinite(lw); Yc = Y[fin][:2000].copy()
        if len(Yc):
            lf0 = ev.logf(kind, y2x(Yc), kappa); Yc[:, 2] = 0.99; lf1 = ev.logf(kind, y2x(Yc), kappa)
            clip_drop = float(np.max(lf1) - np.max(lf0))
        else:
            clip_drop = float("nan")
        d.update(logRI=float(ch.logR + logI), rel_sd=float(math.sqrt(var)), ess=res["ess"], logS1=float(ch.logR + res["logS1"]), logS2=float(2 * ch.logR + res["logS2"]),
                 line_share=float(np.exp(d["line"]["logI"] - logI)) if ch.has_line else 0.0, p_chi_clip=ch.p_chi_clip(), logf_drop_at_chi_0p99=clip_drop,
                 seconds=time.time() - t0)
        out[kind] = d
    return out


# ---------------------------------------------------------------- cascade channels with chi_eff integrated
def cells_uniform_sum(A1, A2, n=400):
    """chi = A1 c1 + A2 c2, c ~ U[-1,1]^2: cell midpoints and log cell masses on [-S, S] (trapezoid CDF)."""
    S = A1 + A2; e = np.linspace(-1, 1, n + 1)[None, :] * S[:, None]
    a, b = np.maximum(A1, A2)[:, None], np.minimum(A1, A2)[:, None]
    g = lambda s: np.maximum(s, 0) ** 2 / 2
    with np.errstate(all="ignore"):
        F = (g(e + a + b) - g(e + a - b) - g(e - a + b) + g(e - a - b)) / (4 * a * b)
        Fu = np.clip((e + S[:, None]) / (2 * S[:, None]), 0, 1)
    F = np.where(b / np.maximum(a, 1e-300) < 1e-3, Fu, np.clip(F, 0, 1)); F[:, 0], F[:, -1] = 0.0, 1.0
    p = np.maximum(np.diff(F, axis=1), 0); mid = 0.5 * (e[:, 1:] + e[:, :-1])
    tiny = S < 1e-9
    mid[tiny] = 0.0; p[tiny] = 0.0; p[tiny, n // 2] = 1.0
    with np.errstate(divide="ignore"):
        return mid, np.log(p)


def cells_normal(mu, sd, n=400, clip=0.999):
    lo = np.maximum(mu - 8 * sd, -clip); hi = np.minimum(mu + 8 * sd, clip); hi = np.maximum(hi, lo + 1e-12)
    e = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n + 1)[None, :]
    s = np.maximum(sd, 1e-12)[:, None]; C = stats.norm.cdf((e - mu[:, None]) / s)
    p = np.diff(C, axis=1); mid = 0.5 * (e[:, 1:] + e[:, :-1])
    plo = stats.norm.cdf((-clip - mu) / np.maximum(sd, 1e-12)); phi = stats.norm.sf((clip - mu) / np.maximum(sd, 1e-12))
    mid = np.concatenate([mid, np.full((len(mu), 1), -clip), np.full((len(mu), 1), clip)], 1)
    p = np.concatenate([p, plo[:, None], phi[:, None]], 1)
    tiny = sd < 1e-9
    if tiny.any():
        p[tiny] = 0.0; mid[tiny, 0] = np.clip(mu[tiny], -clip, clip); p[tiny, 0] = 1.0
    with np.errstate(divide="ignore"):
        return mid, np.log(np.maximum(p, 0))


def cascade_term(m1, m2, cells, lw, ev, kinds, kappa, logR, mcwin):
    """Per kind: log sum_i w_i E[f | draw i] over draws in the chirp-mass window, per-draw ESS, sd, location."""
    mc = mc_of(m1, m2); win = np.where((mc >= mcwin[0]) & (mc <= mcwin[1]))[0]
    out = {"n_draws": int(len(m1)), "n_window": int(len(win))}
    if len(win) == 0:
        for k in kinds: out[k] = dict(logRI=float("-inf"), ess=0.0, logS1=float("-inf"), logS2=float("-inf"), rel_sd=float("nan"))
        return out
    mid, lp = cells(win); nc = mid.shape[1]
    eta = m1[win] * m2[win] / (m1[win] + m2[win]) ** 2
    X = np.column_stack([np.repeat(mc[win], nc), np.repeat(eta, nc), mid.ravel()])
    for kind in kinds:
        lf = ev.logf(kind, X, kappa).reshape(len(win), nc)
        with np.errstate(invalid="ignore"):
            ci = lse(lp + lf, 1)                       # log E[f | draw]
        a = lw[win] + ci; a = np.where(np.isfinite(a), a, -np.inf)
        tot = lse(a)
        if not np.isfinite(tot):
            out[kind] = dict(logRI=float("-inf"), ess=0.0, logS1=float("-inf"), logS2=float("-inf"), rel_sd=float("nan")); continue
        w = np.exp(a - tot); n = len(m1)
        with np.errstate(invalid="ignore"):
            cl = np.exp(lp + lf - ci[:, None]) * w[:, None]                     # integrand mass per (draw, cell)
        cl = np.where(np.isfinite(cl), cl, 0.0)
        loc = location(X, np.log(np.maximum(cl.ravel(), 1e-300)) + np.where(cl.ravel() > 0, 0, -np.inf))
        top = np.argsort(-a)[:3]
        out[kind] = dict(logRI=float(tot), ess=float(1.0 / np.sum(w ** 2)), logS1=float(tot), logS2=float(lse(2 * a)),
                         rel_sd=float(np.sqrt(max(np.sum(w ** 2) - 1.0 / n, 0.0))), loc=loc,
                         top=[dict(Mc=float(mc[win][i]), eta=float(eta[i]), share=float(w[i])) for i in top])
    return out


def alignedseed_raw(pl, n_c, log_R, v_esc):
    """Re-run the B_b channel-C aligned-seed cascade exactly as two_channel_pl_demo.make_sampler_alignedseed, but keep the
    tilt moments (mu, sd) of chi_eff instead of the frozen-normal draw. Returns m1, m2, mu, sd, log_w, chi_eff(engine)."""
    M, bpm = pl.M, pl.bpm
    if pl.AS_C_PROP_EXACT:
        _mu, _sg, _cm, _cs = pl.AS_MU_C, pl.AS_SIG_C, pl.AS_CHIMU_C, pl.AS_CHISIG_C
        _k1, _k2 = jax.random.split(pl.AS_C_PROP_KEY)
        m_prop = pl._tn_draw(jax.random.uniform(_k1, (n_c,)), _mu, _sg, pl.AS_SEED_LO, pl.AS_SEED_HI)
        chi_prop = pl._tn_draw(jax.random.uniform(_k2, (n_c,)), _cm, _cs, 0.0, 1.0)
        log_q = pl._tn_logpdf_trunc(m_prop, _mu, _sg, pl.AS_SEED_LO, pl.AS_SEED_HI) + pl._tn_logpdf_trunc(chi_prop, _cm, _cs, 0.0, 1.0)
    else:
        m_prop, chi_prop, log_q = M.make_proposal(n_c)

    def cfg(weight_array, v_esc=M.V_ESC):
        return M.MCConfig(m_min=jnp.asarray(M.M_MIN), m_max=jnp.asarray(pl.M_MAX_PROP), natal_spin_loc=jnp.asarray(M.CFG_SPIN_LOC0),
                          natal_spin_scale=jnp.asarray(M.CFG_SPIN_SCALE0), kernel_a=jnp.asarray(M.KERNEL_A), kernel_b=jnp.asarray(M.KERNEL_B),
                          v_esc=jnp.asarray(v_esc), n_seed=int(n_c), depletion_fraction=float(pl.AS_F_DEP), mu_natal=jnp.asarray(M.CFG_MU0),
                          sigma_natal=jnp.asarray(M.CFG_SIGMA0), proposal=lambda _k: (m_prop, chi_prop, log_q), weight_array=weight_array)
    log_p_cfg = M._natal_log_pdf_jax(m_prop, chi_prop, cfg(None))
    log_p_target = (pl._tn_logpdf_trunc(m_prop, pl.AS_MU_C, pl.AS_SIG_C, pl.AS_SEED_LO, pl.AS_SEED_HI)
                    + pl._tn_logpdf_trunc(chi_prop, pl.AS_CHIMU_C, pl.AS_CHISIG_C, 0.0, 1.0))
    out = M.particle_mc_jax_soft(cfg(jnp.exp(log_p_target - log_p_cfg), v_esc), M.SAMPLER_KEY)
    mg = out["mergers"]; m1, m2, a1, a2, g1, g2 = (mg[:, i] for i in range(6))
    mu, var = bpm.generation_tilt_chieff_moments(m1, m2, a1, a2, g1, g2, pl.AS_TWOG_MEMORY)
    z = jax.random.normal(pl.AS_Z_KEY, (mg.shape[0],)); sd = jnp.sqrt(jnp.maximum(var, 0.0))
    chieff = jnp.clip(mu + sd * z, -0.999, 0.999)
    w_eff = out["w_mergers"] * out["step_active"]; lw = jnp.log(jnp.maximum(w_eff, 1e-300)); lw = lw - jax.scipy.special.logsumexp(lw) + log_R
    m1, m2, mu, sd, chieff = (np.array(v, dtype=float) for v in (m1, m2, mu, sd, chieff))
    bad = ~(np.isfinite(m1) & np.isfinite(m2) & np.isfinite(chieff))
    m1[bad], m2[bad], mu[bad], sd[bad], chieff[bad] = 10.0, 8.0, 0.0, 0.0, 0.0
    return m1, m2, mu, sd, np.asarray(lw, float), chieff


# ---------------------------------------------------------------- one point
def channel_layout(model):
    sp = H.BSERIES.get(model)
    if model in ("REF", "REFRC") or (sp and sp["bmix"]):
        b = "Bmix"
    else:
        b = "Bgauss"
    c = {"pl": "Cpl", "gauss": "Cgauss", "alignedseed": "Cas", "off": None}[sp["chc"]] if sp else None
    return b, c


def combine(chans, kind):
    S1 = [c[kind]["logS1"] for c in chans.values() if kind in c]; S2 = [c[kind]["logS2"] for c in chans.values() if kind in c]
    L = [c[kind]["logRI"] for c in chans.values() if kind in c]; tot = lse(L)
    var = sum((math.exp(l - tot) * c[kind]["rel_sd"]) ** 2 for l, c in zip(L, [c for c in chans.values() if kind in c]) if np.isfinite(l) and np.isfinite(c[kind]["rel_sd"]))
    return dict(lnI=float(tot), sd_within=float(math.sqrt(var)), ess=float(np.exp(2 * lse(S1) - lse(S2))),
                share={ch: float(np.exp(c[kind]["logRI"] - tot)) for ch, c in chans.items() if kind in c})


def run_point(rp, key, fs, kinds, ref, rng, mult=10, checks=False, nc_mult=None):
    r = json.load(open(rp)); model = r["model"]; args = make_args(r["f_dep"])
    H.FIELD_SEED = fs; MULT["N_C"] = mult if nc_mult is None else nc_mult; t0 = time.time()
    B = H.build(args, model, key, 24000, 18000 * mult, r.get("final_proposal"))
    pl, like, nA = B["pl"], B["like"], B["nA"]
    th = {n: float(r["theta_map"][n]) for n in B["names"]}; full = dict(th); full.update(B["consts"]); kap = full.pop("kappa")
    s, lw = B["comb"](**full); s, lw = np.asarray(s, float), np.asarray(lw, float); nB = 18000 * mult
    ev = Event(like, ref if "samp" in kinds else None); tb = time.time() - t0
    bname, cname = channel_layout(model)
    sl = {"A": slice(0, nA), "B": slice(nA, nA + nB), "C": slice(nA + nB, len(lw))}
    X = NP.mc_eta_chieff(jnp.asarray(s)); X = np.asarray(X, float)
    std = {}                                              # the engine estimator at these draws (bs4d_s241_fitterm.py)
    for kind in kinds:
        a = lw + ev.logf(kind, X, kap)
        std[kind] = dict(lnI=float(lse(a)), ess=float(np.exp(2 * lse(a) - lse(2 * a))),
                         share={k: float(np.exp(lse(a[v]) - lse(a))) for k, v in sl.items() if v.stop > v.start})
    chans = {}
    mcwin = (float(like_meta(like, "mcs_lo")), float(like_meta(like, "mcs_hi")))
    # channel A: magnitudes recovered from the tilted draws (cos t from SPIN_ORIENT_KEY, applied after the cascade)
    cost = np.asarray(jax.random.uniform(pl.M.SPIN_ORIENT_KEY, (nA, 2), minval=-1.0, maxval=1.0), float)
    sA = s[:nA]; aA = sA[:, 2:4] / cost
    A1 = sA[:, 0] * np.abs(aA[:, 0]) / (sA[:, 0] + sA[:, 1]); A2 = sA[:, 1] * np.abs(aA[:, 1]) / (sA[:, 0] + sA[:, 1])
    chans["A"] = cascade_term(sA[:, 0], sA[:, 1], lambda idx: cells_uniform_sum(A1[idx], A2[idx]), lw[:nA], ev, kinds, kap, None, mcwin)
    chans["A"]["mag_max"] = float(np.nanmax(np.abs(aA)))
    chans["A"]["outside_window_share"] = {k: float(np.exp(lse((lw + ev.logf(k, X, kap))[:nA][(X[:nA, 0] < mcwin[0]) | (X[:nA, 0] > mcwin[1])]) - std[k]["lnI"])) for k in kinds}
    mixes = init_mixes(ev, rng)
    chans["B"] = analytic_term(Analytic(bname, th, pl), ev, kinds, kap, rng, mixes)
    cas_check = None
    if cname == "Cas":
        m1, m2, mu, sd, lwC, chiE = alignedseed_raw(pl, pl.N_C, th["log_R_C"], full["v_esc"])
        sC = s[sl["C"]]; cas_check = dict(max_abs_diff_m=float(np.max(np.abs(sC[:, :2] - np.column_stack([m1, m2])))),
                                          max_abs_diff_chi=float(np.max(np.abs(sC[:, 2] - chiE))), max_abs_diff_lw=float(np.max(np.abs(lw[sl["C"]] - lwC))))
        chans["C"] = cascade_term(m1, m2, lambda idx: cells_normal(mu[idx], sd[idx]), lwC, ev, kinds, kap, None, mcwin)
        xc = X[sl["C"]]; chans["C"]["outside_window_share"] = {k: float(np.exp(lse((lw[sl["C"]] + ev.logf(k, xc, kap))[(xc[:, 0] < mcwin[0]) | (xc[:, 0] > mcwin[1])]) - std[k]["lnI"])) for k in kinds}
    elif cname:
        chans["C"] = analytic_term(Analytic(cname, th, pl), ev, kinds, kap, rng, mixes)
    res = dict(tag=os.path.basename(os.path.dirname(rp)), model=model, key=key, field_seed=fs, mult=mult, kappa=kap, nA=nA, n_b=nB,
               n_c=int(len(lw) - nA - nB), channels={"A": "cascade", "B": bname, "C": cname}, build_seconds=tb, std=std, chans=chans,
               cas_check=cas_check, total={k: combine(chans, k) for k in kinds}, mcwin=mcwin)
    if checks:
        res["checks"] = run_checks(pl, s, lw, X, sl, nA, A1, A2, ev, th, bname, cname, rng, kap, cas=(m1, m2, mu, sd, lwC) if cname == "Cas" else None)
    res["seconds"] = time.time() - t0
    return res


def like_meta(like, k):
    """Per-event window bound from the event table (mcs_lo / mcs_hi)."""
    z = np.load(f"{WS}/runs/A_tables/native4d_events.npz", allow_pickle=True); j = [str(n) for n in z["name"]].index(EV)
    return z[k][j]


def run_checks(pl, s, lw, X, sl, nA, A1, A2, ev, th, bname, cname, rng, kap, cas=None):
    """Density and conditioning checks with a broad test likelihood (NAL with 5x the sd), where the engine draws have a
    large ESS: (1) each analytic channel, targeted vs the engine's own draws; (2) each cascade, chi_eff-integrated vs the
    engine estimator averaged over 64 fresh tilt (or frozen-normal) draws."""
    class Broad:                                    # NAL with covariance x 25
        def __init__(self, e): self.C, self.V = e.C, 25 * e.V; self.prec = np.linalg.inv(self.V); self.ld = np.linalg.slogdet(self.V)[1]; self.kde = None
        logf = Event.logf
    bev = Broad(ev); out = {}
    mixes = init_mixes(bev, rng)
    chs = [("B", bname)] + ([("C", cname)] if cname and cname != "Cas" else [])
    for k, nm in chs:
        a = lw[sl[k]] + bev.logf("nal", X[sl[k]])
        eng = dict(lnRI=float(lse(a)), ess=float(np.exp(2 * lse(a) - lse(2 * a))), n=int(len(a)))
        tg = analytic_term(Analytic(nm, th, pl), bev, ["nal"], kap, rng, mixes, n_final=100000)["nal"]
        out[f"{k}:{nm}"] = dict(engine=eng, targeted=dict(lnRI=tg["logRI"], rel_sd=tg["rel_sd"], ess=tg["ess"], line_share=tg["line_share"]),
                                diff=tg["logRI"] - eng["lnRI"], engine_sd=float(1 / math.sqrt(max(eng["ess"], 1))))
    # cascade A
    mc = mc_of(s[:nA, 0], s[:nA, 1]); eta = s[:nA, 0] * s[:nA, 1] / (s[:nA, 0] + s[:nA, 1]) ** 2
    cond = cascade_term(s[:nA, 0], s[:nA, 1], lambda idx: cells_uniform_sum(A1[idx], A2[idx]), lw[:nA], bev, ["nal"], kap, None, (0, 1e9))["nal"]["logRI"]
    reps = []
    for i in range(64):
        c = rng.uniform(-1, 1, (nA, 2)); chi = A1 * c[:, 0] + A2 * c[:, 1]
        reps.append(lse(lw[:nA] + bev.logf("nal", np.column_stack([mc, eta, chi]))))
    reps = np.array(reps); m = lse(reps) - np.log(len(reps))
    out["A:cascade"] = dict(conditioned=float(cond), engine_mean=float(m), engine_sd_single=float(np.std(np.exp(reps - m))), diff=float(cond - m),
                            diff_sd=float(np.std(np.exp(reps - m)) / math.sqrt(len(reps))))
    if cas is not None:
        m1, m2, mu, sd, lwC = cas; mcC = mc_of(m1, m2); etaC = m1 * m2 / (m1 + m2) ** 2
        cond = cascade_term(m1, m2, lambda idx: cells_normal(mu[idx], sd[idx]), lwC, bev, ["nal"], kap, None, (0, 1e9))["nal"]["logRI"]
        reps = np.array([lse(lwC + bev.logf("nal", np.column_stack([mcC, etaC, np.clip(mu + sd * rng.standard_normal(len(mu)), -0.999, 0.999)]))) for _ in range(64)])
        m = lse(reps) - np.log(len(reps))
        out["C:alignedseed"] = dict(conditioned=float(cond), engine_mean=float(m), diff=float(cond - m), diff_sd=float(np.std(np.exp(reps - m)) / math.sqrt(len(reps))))
    return out


# ---------------------------------------------------------------- known-answer test
def run_synth(out, rng):
    """Gaussian-pair field x NAL. Exact: chi_eff integrated analytically (Gaussian x Gaussian), then a fine 2D grid in
    (Mc, q) plus the m2 clip line on a 1D grid. Compared with the targeted estimator at a wide-spin and a narrow-spin point."""
    import types
    C, V = nal_event(); V = 0.5 * (V + V.T)
    ev = types.SimpleNamespace(C=C, V=V, prec=np.linalg.inv(V), ld=np.linalg.slogdet(V)[1], kde=None); ev.logf = lambda kind, x, kappa=0.0: Event.logf(ev, kind, x, kappa)
    pl = types.SimpleNamespace(M=types.SimpleNamespace(M_MIN=5.0, M_MAX=70.0))
    Vaa, Vab, Vbb = V[:2, :2], V[:2, 2], V[2, 2]; Pa = np.linalg.inv(Vaa); vc = Vbb - Vab @ Pa @ Vab
    def exact(ch):
        def inner(Mc, eta):
            a = np.stack([Mc - C[0], eta - C[1]], -1); l2 = -0.5 * np.einsum("...i,ij,...j->...", a, Pa, a) - 0.5 * np.linalg.slogdet(Vaa)[1] - np.log(2 * np.pi)
            mcond = C[2] + a @ (Pa @ Vab); return l2 + lnorm(ch.mchi, mcond, np.sqrt(ch.schi ** 2 + vc))
        sMc = math.sqrt(V[0, 0]); Mc = np.linspace(C[0] - 14 * sMc, C[0] + 14 * sMc, 1201); q = np.linspace(1e-3, 1.0, 4001)
        MM, QQ = np.meshgrid(Mc, q, indexing="ij"); m1 = MM * (1 + QQ) ** 0.2 * QQ ** -0.6; m2 = QQ * m1
        lm = ch.logp_m(m1, m2, np.full_like(m1, ch.mchi)) - ch.lchi(np.full_like(m1, ch.mchi)) + 2 * np.log(m1) - np.log(MM)
        g = np.exp(lm + inner(MM, QQ / (1 + QQ) ** 2)); Icont = np.trapezoid(np.trapezoid(g, q, axis=1), Mc)
        m1l = line_m1(Mc, ch.c); etal = m1l * ch.c / (m1l + ch.c) ** 2; dmc = Mc * (0.6 / m1l - 0.2 / (m1l + ch.c))
        gl = np.exp(ch.logp_line(m1l, np.full_like(Mc, ch.mchi)) - ch.lchi(np.full_like(Mc, ch.mchi)) - np.log(dmc) + inner(Mc, etal))
        Iline = np.trapezoid(np.where(np.isfinite(gl), gl, 0.0), Mc)
        return math.log(Icont + Iline), Icont, Iline
    res = {}
    cases = {"wide (B_b b1)": dict(mu_B=7.964, sig_B=2.674, mu_chiB=0.069, sig_chiB=0.188, log_R_B=0.0),
             "narrow (B_d b1)": dict(mu_B=8.679, sig_B=1.492, mu_chiB=0.041, sig_chiB=0.029, log_R_B=0.0),
             "narrow, shifted mass (mu_B 12)": dict(mu_B=12.0, sig_B=1.5, mu_chiB=0.041, sig_chiB=0.029, log_R_B=0.0)}
    for nm, th in cases.items():
        ch = Analytic("Bgauss", th, pl); lx, Ic, Il = exact(ch)
        reps = [analytic_term(ch, ev, ["nal"], 0.0, rng, init_mixes(ev, rng))["nal"] for _ in range(4)]
        v = np.array([r_["logRI"] for r_ in reps])
        res[nm] = dict(exact=lx, line_share_exact=Il / (Ic + Il), targeted_mean=float(v.mean()), targeted_sd=float(v.std(ddof=1)),
                       targeted_rel_sd_reported=[r_["rel_sd"] for r_ in reps], ess=[r_["ess"] for r_ in reps], diff=float(v.mean() - lx))
        print(nm, json.dumps(res[nm]), flush=True)
    # Jacobian check: |d(m1, m2)/d(Mc, q)| = m1^2 / Mc against finite differences
    y = np.array([[9.1, 0.3, 0.5], [9.0, 0.8, 0.1]]); h = 1e-6; J = []
    for yy in y:
        d = []
        for i in range(2):
            e = np.zeros(3); e[i] = h; a = np.array(y2m((yy + e)[None])[:2]).ravel(); b = np.array(y2m((yy - e)[None])[:2]).ravel(); d.append((a - b) / (2 * h))
        m1 = y2m(yy[None])[0][0]; J.append(dict(numeric=float(abs(np.linalg.det(np.array(d).T))), analytic=float(m1 ** 2 / yy[0])))
    res["jacobian"] = J
    json.dump(res, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("result", nargs="?")
    ap.add_argument("--configs", default="50005:None,60006:None,70007:None,50005:1,50005:2,50005:3")
    ap.add_argument("--kinds", default="fit4,fit3,nal,samp"); ap.add_argument("--ref", default=None)
    ap.add_argument("--checks", action="store_true"); ap.add_argument("--seed", type=int, default=20261126); ap.add_argument("--mult", type=int, default=10)
    ap.add_argument("--nc-mult", type=int, default=None, help="channel-C draw multiplier (N_C = 2500 x this); default --mult")
    ap.add_argument("--selection", default="injections", help="injections (as the campaign) or grid (faster; the event term is unchanged)")
    a = ap.parse_args(); NP.install_rift_stub(); SELECTION["v"] = a.selection
    if a.mode == "synth":
        return run_synth(a.out, np.random.default_rng(a.seed))
    kinds = a.kinds.split(","); res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for i, c in enumerate(a.configs.split(",")):
        k, fs = c.split(":"); nm = f"{k}|{fs}|{a.mult}"
        if nm in res: continue
        rng = np.random.default_rng([a.seed, int(k), 0 if fs == "None" else 1 + int(fs)])
        out = run_point(a.result, int(k), None if fs == "None" else int(fs), kinds, a.ref, rng, mult=a.mult, checks=a.checks and i == 0, nc_mult=a.nc_mult)
        out["selection"] = a.selection
        res[nm] = out
        json.dump(res, open(a.out + ".tmp", "w"), indent=1, default=float); os.replace(a.out + ".tmp", a.out)
        print(out["tag"], nm, " | ".join(f"{kd} {out['total'][kd]['lnI']:.2f} (ess {out['total'][kd]['ess']:.0f}; std {out['std'][kd]['lnI']:.2f}) "
                                         + "/".join(f"{ch}:{v:.2f}" for ch, v in out["total"][kd]["share"].items()) for kd in kinds),
              "(%.0fs, build %.0fs)" % (out["seconds"], out["build_seconds"]), flush=True)


if __name__ == "__main__":
    main()
