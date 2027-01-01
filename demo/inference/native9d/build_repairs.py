"""Event tables and targeted draws with repaired likelihoods, written under new names.

    build_repairs.py --tables NPZ --targeted NPZ --out-dir DIR [--distance JSON] [--support JSON]
                     [--cartesian DIR] --tag TAG

  --distance   {event: grid.json}: replace the event's distance-prior grid (keys dl, log_pdf_dl)
  --support    {"events": [...], "mtotal_det_min": lo, "mtotal_det_max": hi}: detector-frame
               total-mass interval outside which the likelihood is zero
  --cartesian  directory of restored Cartesian fits EVENT.json: replace the event's fit
               (cartesian9d_likelihood); takes precedence over the other two

Distance and support repairs keep the event's targeted draws: the proposal is the fitted mixture,
which does not change, so log L - log q moves by the prior ratio or becomes -inf. A replaced fit
gets new draws (see `cartesian_draws`). Unlisted events are copied unchanged.
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import numpy as np
import jax, jax.numpy as jnp
import cartesian9d_likelihood as C9
import native9d_likelihood as N9
import native9d_targeted as NT

GEO = ("m1", "m2", "a1", "a2", "c1", "c2", "z", "logJ", "lspin")
S_LOW, AMAX = -8.0, 0.99


def _log_mag(a):
    """proposal magnitude law: half uniform, half exp(S_LOW a), on [0, AMAX]."""
    lo = S_LOW * a + math.log(S_LOW / math.expm1(S_LOW * AMAX))
    return jnp.where(a <= AMAX, jnp.logaddexp(-math.log(AMAX), lo) - math.log(2), -jnp.inf)


def _draw_mag(rng, n):
    u = rng.random(n)
    return np.where(rng.random(n) < .5, AMAX * u, np.log1p(u * math.expm1(S_LOW * AMAX)) / S_LOW)


def _log_spin(s):
    """isotropic spins with the magnitude law above, per d^3s1 d^3s2."""
    r = [jnp.sqrt(jnp.sum(s[:, k:k + 3] ** 2, 1)) for k in (0, 3)]
    return sum(_log_mag(a) - math.log(4 * math.pi) - 2 * jnp.log(a) for a in r)


def cartesian_draws(P, M, seed, n_prop=1 << 19, chunk=8192, log=print):
    """M draws from p(x) = L(x) pi(x) / Z with pi = native masses x native distance x low-spin
    defensive spins, by resampling an exact-density defensive proposal (half the fitted mixture, half
    its (Mc, q, z) marginal times the spin law of pi). Returns rows, base = log L - log p, stats.
    pi puts half its spin mass near zero: the fitted density itself is taken in Cartesian spin volume
    and would leave almost no draws at the spins the populations use."""
    rng = np.random.default_rng(seed); Pj = N9.as_jax(P)
    lw = P["g_logc"] + np.log(np.diagonal(P["g_L"], axis1=1, axis2=2)).sum(1); w = np.exp(lw - lw.max()); w /= w.sum()
    k = rng.choice(len(w), n_prop, p=w)
    y = P["g_mu"][k] + np.einsum("nij,nj->ni", P["g_L"][k], rng.standard_normal((n_prop, 9)))
    mc, q, s, z = C9.inverse_chart(y, P)
    half = rng.random(n_prop) < .5
    if half.any():
        n = int(half.sum())
        for j in (0, 3):
            v = rng.standard_normal((n, 3)); v *= (_draw_mag(rng, n) / np.linalg.norm(v, axis=1))[:, None]
            t = s[half]; t[:, j:j + 3] = v; s[half] = t
    with np.errstate(invalid="ignore"):
        x = np.column_stack([mc, q / (1 + q) ** 2, s, z])
    ok = np.isfinite(x).all(1) & (q < 1)

    @jax.jit
    def f(x, Pj):
        good = C9.support_mask(x, Pj); xs = jnp.where(good[:, None], x, Pj["x_safe"])
        mc, q, s, z = xs[:, 0], N9.q_from_eta(xs[:, 1]), xs[:, 2:8], xs[:, 8]
        y = C9.chart(mc, q, s, z, Pj); ls = _log_spin(s)
        # chart columns (0, 1, 8) depend on (Mc, q, z) only, so the marginal transforms by the nonspin Jacobian
        J3 = -jnp.log(mc) - jnp.log(q) - jnp.log1p(z)
        lq = jnp.logaddexp(C9.log_mixture(y, Pj) + C9.log_chart_jacobian(mc, q, z, Pj),
                           C9.log_mixture(y, Pj, (0, 1, 8)) + J3 + ls) - math.log(2)
        lpi = C9.log_mass_prior(mc, q, z) + C9.log_distance_prior(z, Pj) + ls
        return jnp.where(good, C9.log_likelihood_unmasked(xs, Pj) + lpi - lq, -jnp.inf), lpi - N9.log_jac_q(q), \
            jnp.where(good, C9.log_likelihood_unmasked(xs, Pj) - lq + N9.log_jac_q(q), -jnp.inf)
    lW, lpi, lLq = np.full(n_prop, -np.inf), np.zeros(n_prop), np.full(n_prop, -np.inf)
    x[~ok] = P["x_safe"]
    for a in range(0, n_prop, chunk):
        r = [np.asarray(v) for v in f(jnp.asarray(x[a:a + chunk]), Pj)]
        lW[a:a + chunk], lpi[a:a + chunk], lLq[a:a + chunk] = r
    lW[~ok] = -np.inf; lLq[~ok] = -np.inf
    m = lW.max(); W = np.exp(lW - m); logZ = m + math.log(W.sum() / n_prop)
    ess = W.sum() ** 2 / (W ** 2).sum()
    u = (np.arange(M) + rng.random()) / M
    pick = rng.permutation(np.minimum(np.searchsorted(np.cumsum(W) / W.sum(), u), n_prop - 1))
    st = dict(prop_ess=float(ess), logZ=float(logZ), unique=int(len(np.unique(pick))), max_w=float(W.max() / W.sum()))
    # p(x) per d(Mc, eta, s, z) = L pi / Z, so log L - log p = log Z - log pi (pi per d eta)
    return x[pick], logZ - lpi[pick], st, (x, lLq)


def window(x, bounds_lo, bounds_hi, margin=0.25):
    lm = np.log(x[:, 0] * (1 + x[:, 8])); a, b = np.quantile(lm, [0.0005, 0.9995]); w = b - a
    return max(a - margin * w, math.log(bounds_lo) if bounds_lo > 0 else -np.inf), min(b + margin * w, math.log(bounds_hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True); ap.add_argument("--targeted", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--distance"); ap.add_argument("--support"); ap.add_argument("--cartesian")
    ap.add_argument("--cartesian-events", nargs="*"); ap.add_argument("--n-prop", type=int, default=1 << 19)
    a = ap.parse_args()
    fT = os.path.join(a.out_dir, "native9d_events_%s.npz" % a.tag); fD = os.path.join(a.out_dir, "targeted_8192_%s.npz" % a.tag)
    for f in (fT, fD):
        if os.path.exists(f):
            raise SystemExit("exists: " + f)
    T = dict(np.load(a.tables, allow_pickle=True)); D = dict(np.load(a.targeted, allow_pickle=True))
    names = [str(n) for n in T["names"]]; tn = [str(n) for n in D["names"]]
    cart = sorted(f[:-5] for f in os.listdir(a.cartesian) if f.endswith(".json")) if a.cartesian else []
    cart = [e for e in cart if e in names and (a.cartesian_events is None or e in a.cartesian_events)]
    dist = {e: g for e, g in (json.load(open(a.distance)) if a.distance else {}).items() if e not in cart}
    sup = json.load(open(a.support)) if a.support else dict(events=[])
    log = dict(distance=sorted(dist), support=[e for e in sup["events"] if e not in cart], cartesian=cart, draws={})
    local = np.array([np.sum(T["group"][:i] == g) for i, g in enumerate(T["group"])])
    for e, gf in dist.items():
        i, j = names.index(e), tn.index(e); k = "g%d__" % T["group"][i]; l = local[i]
        g = json.load(open(gf)); n = T[k + "g_ldl"].shape[1]
        if len(g["dl"]) != n:
            raise SystemExit("grid length " + e)
        z = D["z"][j]; dl = np.log(np.asarray(N9.luminosity_distance(jnp.asarray(z))))
        old = np.interp(dl, T[k + "g_ldl"][l], T[k + "g_lp"][l])
        T[k + "g_ldl"][l] = np.log(g["dl"]); T[k + "g_lp"][l] = g["log_pdf_dl"]
        D["base"][j] += old - np.interp(dl, T[k + "g_ldl"][l], T[k + "g_lp"][l])
    for e in log["support"]:
        i, j = names.index(e), tn.index(e); k = "g%d__" % T["group"][i]; l = local[i]
        lo = max(T[k + "mlo"][l][3], sup["mtotal_det_min"]); hi = min(T[k + "mhi"][l][3], sup["mtotal_det_max"])
        T[k + "mlo"][l][3], T[k + "mhi"][l][3] = lo, hi
        Md = (D["m1"][j] + D["m2"][j]) * (1 + D["z"][j])
        D["base"][j] = np.where((Md >= lo) & (Md <= hi), D["base"][j], -np.inf)
    old_group = T["group"].copy(); nxt = int(T["group"].max()) + 1; M = D["base"].shape[1]
    for e in cart:
        P = C9.pack_model(json.load(open(os.path.join(a.cartesian, e + ".json"))))
        i, j = names.index(e), tn.index(e)
        x, base, st, _ = cartesian_draws(P, M, 900000 + sum(map(ord, e)), n_prop=a.n_prop)
        T["group"][i] = nxt                       # its own group: structures differ between fits
        for k, v in P.items():
            T["g%d__%s" % (nxt, k)] = np.asarray(v)[None]
        nxt += 1
        T["lmcd_lo"][i], T["lmcd_hi"][i] = window(x, P["mlo"][0], P["mhi"][0])
        for k, v in NT.geometry(x).items():
            D[k][j] = v
        D["base"][j] = base; log["draws"][e] = st
        print(e, st, flush=True)
    # drop the replaced events' rows from their old groups (EventTables9D indexes members in order)
    for g in sorted(set(old_group[names.index(e)] for e in cart)):
        rows = [local[names.index(e)] for e in cart if old_group[names.index(e)] == g]
        for k in [k for k in T if k.startswith("g%d__" % g)]:
            T[k] = np.delete(T[k], rows, axis=0)
    np.savez(fT, **T); np.savez(fD, **D)
    json.dump(log, open(os.path.join(a.out_dir, "repairs_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
