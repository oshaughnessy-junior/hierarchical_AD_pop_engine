"""How much of each model's event evidence comes from spins the native PE barely covers.

    spin_coverage.py --tables NPZ --targeted NPZ --impact JSON --draws PREFIX --key 11 --fitdir DIR --out JSON

For event i the native posterior of the spin magnitudes is estimated from its targeted draws (weights
L pi_native / q). Every term of I_i (cascade draws and targeted draws) is assigned the native
posterior probability c of the box |a1 - a1'| < 0.05, |a2 - a2'| < 0.05 around it. f_i(t) is the fraction of
I_i from terms with c < t, and S(t) = sum_i -log(1 - f_i(t)) is the evidence that would be lost if the
likelihood were zero there. A flat native magnitude prior gives c of about 0.01 away from the edges.
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np

THR = (1e-4, 3e-4, 1e-3, 3e-3); G = 50                      # magnitude histogram cells of 0.02


def native_posterior(tab, D):
    """(E, G, G) native-posterior probability of (a1, a2) cells, and its ESS."""
    import jax, jax.numpy as jnp
    import native9d_likelihood as N9, cartesian9d_likelihood as C9
    f = jax.jit(lambda x, P: N9.log_native_prior(x, P))
    out, ess = [], []
    for i in range(len(tab.names)):
        P = tab.params(i); m1, m2, z = D["m1"][i], D["m2"][i], D["z"][i]; mt = m1 + m2; eta = np.minimum(m1 * m2 / mt ** 2, .25 - 1e-15)
        a1, a2 = D["a1"][i], D["a2"][i]; ok = np.isfinite(D["base"][i]) & (a1 > 0) & (a2 > 0)
        if C9.is_cartesian(P):
            Pj = N9.as_jax(P); mc = mt * eta ** .6; q = np.asarray(N9.q_from_eta(jnp.asarray(eta)))
            lp = np.asarray(C9.log_mass_prior(mc, q, z) + C9.log_distance_prior(jnp.asarray(z), Pj)) - np.asarray(N9.log_jac_q(q))
            lp = lp - 2 * np.log(np.where(ok, a1, 1)) - 2 * np.log(np.where(ok, a2, 1))
        else:
            o = np.zeros_like(a1); x = np.stack([mt * eta ** .6, eta, np.where(ok, a1, .3), o, o, np.where(ok, a2, .3), o, o, z], 1)
            lp = np.asarray(f(jnp.asarray(np.where(np.isfinite(x), x, .3)), N9.as_jax(P)))
        lw = np.where(ok, D["base"][i] + lp, -np.inf); w = np.exp(lw - np.nanmax(lw)); w = np.where(np.isfinite(w), w, 0)
        h = np.histogram2d(a1, a2, bins=G, range=((0, 1), (0, 1)), weights=w)[0]
        out.append(h / w.sum()); ess.append(w.sum() ** 2 / (w ** 2).sum())
    return np.array(out), np.array(ess)


def box(h):
    """probability of the box of half width 0.05 around each cell centre (5 x 5 cells)."""
    c = np.pad(h, ((3, 2), (3, 2))).cumsum(0).cumsum(1)
    return c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("tables", "targeted", "impact", "draws", "fitdir", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--key", type=int, default=11); ap.add_argument("--native-cache"); a = ap.parse_args()
    import gates9d, repair_impact as RI, native9d_population as NP9, spin9d_samplers as S9
    import jax.numpy as jnp
    tab = NP9.EventTables9D(a.tables); D = dict(np.load(a.targeted, allow_pickle=True)); E = len(tab.names)
    if a.native_cache and os.path.exists(a.native_cache):
        c = np.load(a.native_cache); hist, ess = c["hist"], c["ess"]
    else:
        hist, ess = native_posterior(tab, D)
        if a.native_cache: np.savez(a.native_cache, hist=hist, ess=ess)
    cov = np.stack([box(h) for h in hist]); cell = lambda v: np.clip((v * G).astype(int), 0, G - 1)
    H = gates9d.load_hml(); r, B, th, kap, _, _ = RI.build_model(H, a.fitdir, a.key, 300, a.tables, a.targeted)
    pl, tt = B["pl"], B["targeted"]; store = {}
    tt._reduce = lambda la: (store.setdefault("a", np.where(np.asarray(tt.valid), np.asarray(la + tt.base), -np.inf)), 0)[0:1] + (0,)
    tt.field(pl, S9, th, kap, mix=bool(pl.CHANNEL_B_MIX)); LB = store.pop("a") + th["log_R_B"] - tt.lnM; LC = None
    if pl.CHANNEL_C in ("pl", "gauss"):
        tt.channel_c(pl, S9, th, kap); LC = store.pop("a") + th["log_R_C"] - tt.lnM
    W = np.load(a.draws + "_k%d.npz" % a.key); orient = set(W["orient"].tolist()); mg = lambda R: (np.linalg.norm(R[:, 2:5], axis=1), np.linalg.norm(R[:, 5:8], axis=1))
    mags = {False: mg(W["rows"]), True: mg(W["V"]) if len(W["V"]) else None}
    imp = json.load(open(a.impact))["keys"][str(a.key)]["old"]; tot = np.array(imp["total"])
    LBT = np.array(imp["field"]); f = np.zeros((E, len(THR))); low = np.zeros(E); fpe = hist[:, :G // 5, :G // 5].sum((1, 2)); chk = np.zeros(E)
    for i in range(E):
        L, A1, A2 = [LB[i]], [D["a1"][i]], [D["a2"][i]]
        if LC is not None: L.append(LC[i]); A1.append(D["a1"][i]); A2.append(D["a2"][i])
        if "j0_%d" % i in W.files:
            j = W["j0_%d" % i]; m = mags[i in orient]; L.append(W["l0_%d" % i]); A1.append(m[0][j]); A2.append(m[1][j])
        L = np.concatenate(L); a1, a2 = np.concatenate(A1), np.concatenate(A2); w = np.where(np.isfinite(L), np.exp(L - tot[i]), 0); chk[i] = w.sum(); w = w / w.sum()
        c = cov[i][cell(np.nan_to_num(a1)), cell(np.nan_to_num(a2))]
        f[i] = [w[c < t].sum() for t in THR]; low[i] = w[(a1 < .2) & (a2 < .2)].sum()
    Si = -np.log1p(-np.minimum(f, 1 - 1e-12))
    share, essf = np.exp(LBT - tot), np.array(imp["ess_field"]); mc = float(np.sqrt(np.sum(share ** 2 / np.maximum(essf, 1))))
    S = {str(t): float(-np.log1p(-np.minimum(f[:, k], 1 - 1e-12)).sum()) for k, t in enumerate(THR)}
    res = dict(model=r["model"], key=a.key, S=S, field_draw_error=mc, n_low_field_ess=int(((essf < 30) & (share > .5)).sum()), Si=Si.tolist(), n_half={str(t): int((f[:, k] > .5).sum()) for k, t in enumerate(THR)}, median_model_weight_both_below_0p2=float(np.median(low)),
               median_pe_prob_both_below_0p2=float(np.median(fpe)), sum_check=float(np.abs(np.log(chk)).max()), native_ess_min=float(ess.min()),
               f=f.tolist(), low=low.tolist(), pe_low=fpe.tolist(), names=tab.names)
    json.dump(res, open(a.out, "w")); print({k: v for k, v in res.items() if k not in ("f", "low", "Si", "pe_low", "names")})


if __name__ == "__main__":
    main()
