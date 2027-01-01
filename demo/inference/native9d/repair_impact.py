"""Per-event change in log I_i at a fitted MAP when event likelihoods are repaired, on the same draws.

    repair_impact.py --fitdir DIR --keys 11 202 3003 --n-seed 8000 --old NPZ NPZ --new TAG:NPZ:NPZ ...
                     --events FILE|all --out JSON [--orient 16 --orient-events FILE] [--save-draws]

--old / --new give (tables, targeted draws). Cascade draws, weights and z nodes are shared between the
old and repaired tables (the window of a replaced fit is its own). mu does not depend on the tables.
With --save-draws the per-draw cascade terms of the old tables are kept for the spin-coverage study.
"""
import argparse, json, math, multiprocessing as mp, os, pickle, sys, time
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np

_W = {}
CUT = 30.0       # nats below the event's largest smooth term at which a node is dropped before the tilt is evaluated


def _smooth():
    import jax
    import native9d_likelihood as N9
    return _W.setdefault("smooth", jax.jit(N9.log_smooth))


def _eval(f, pts, Pj, safe, chunk):
    import jax.numpy as jnp
    ll = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        b = pts[s:s + chunk]; n = len(b)
        if n < chunk:
            b = np.concatenate([b, np.tile(safe, (chunk - n, 1))])
        ll[s:s + n] = np.asarray(f(jnp.asarray(b), Pj))[:n]
    return ll


def _init(paths):
    import native9d_population as NP9
    _W["tab"] = [NP9.EventTables9D(p) for p in paths]


def _event(task):
    """{table index: log sum_j w_j I_ij}, ESS, optionally the finite per-draw log terms."""
    import jax.numpy as jnp
    import native9d_likelihood as N9
    import native9d_population as NP9
    i, which, rows, lw, kappa, nodes, chunk, group, nv, keep = task
    x = NP9.rows_to_x(rows); mc = x[:, 0]; q = rows[:, 1] / rows[:, 0]
    a1 = np.linalg.norm(rows[:, 2:5], axis=1); a2 = np.linalg.norm(rows[:, 5:8], axis=1)
    gx, gw = np.polynomial.legendre.leggauss(nodes); lnorm = float(NP9.log_norm_pz(kappa)); f = NP9._evaluator(chunk)
    out = {}; seen = []; base0 = None
    for t in which:
        tab = _W["tab"][t]; P = tab.params(i); lo, hi = tab.lo[i], tab.hi[i]
        dup = [u for u, Q, l, h in seen if l == lo and h == hi and set(Q) == set(P) and all(np.array_equal(Q[k], P[k]) for k in P)]
        if dup:                                     # same parameters as an earlier variant
            out[t] = out[dup[0]]; continue
        seen.append((t, P, lo, hi)); Pj = N9.as_jax(P)
        ch = None if base0 is None or set(P) != set(base0[0]) else {k for k in P if not np.array_equal(P[k], base0[0][k])}
        tt = (lo + hi) / 2 + (hi - lo) / 2 * gx; lwt = np.log((hi - lo) / 2 * gw)
        J = np.flatnonzero(np.isfinite(lw) & (mc * (1 + NP9.ZMAX_POP) >= math.exp(lo)) & (mc <= math.exp(hi)) & (q >= P["q_min"])
                           & (q <= P["q_max"]) & (a1 < P["caps"][0]) & (a2 < P["caps"][1]))
        if len(J) == 0:
            out[t] = (-np.inf, 0.0, None); continue
        z = np.exp(tt)[None, :] / mc[J, None] - 1.0; jj, kk = np.nonzero((z > 0) & (z <= NP9.ZMAX_POP)); zz = z[jj, kk]
        if ch is not None and ch <= {"g_ldl", "g_lp", "mlo", "mhi"} and (lo, hi) == base0[1]:
            # distance or total-mass repair: same nodes, so move the old values by the prior ratio and cut
            Q, _, ll0, J0 = base0; assert np.array_equal(J0, J)
            dl = np.log(np.asarray(N9.luminosity_distance(jnp.asarray(zz))))
            ll = ll0 + np.interp(dl, Q["g_ldl"], Q["g_lp"]) - np.interp(dl, P["g_ldl"], P["g_lp"])
            Md = (rows[J[jj], 0] + rows[J[jj], 1]) * (1 + zz); ll = np.where((Md >= P["mlo"][3]) & (Md <= P["mhi"][3]), ll, -np.inf)
        else:
            pts = np.concatenate([x[J[jj]], zz[:, None]], 1)
            if "cart" in P:                       # smooth tilts of these fits are not bounded: evaluate everywhere
                ll = _eval(f, pts, Pj, P["x_safe"], chunk)
            else:
                pre = (_eval(_smooth(), pts, Pj, P["x_safe"], chunk) + lwt[kk] + tt[kk] - np.log(mc[J[jj]]) + lw[J[jj]]
                       + np.asarray(NP9.log_pz(jnp.asarray(zz), kappa, lnorm)))
                hot = np.flatnonzero(pre > pre.max() - CUT); ll = np.full(len(pts), -np.inf)
                ll[hot] = _eval(f, pts[hot], Pj, P["x_safe"], chunk)
            if base0 is None:
                base0 = (P, (lo, hi), ll, J)
        a = lwt[kk] + tt[kk] - np.log(mc[J[jj]]) + np.asarray(NP9.log_pz(jnp.asarray(zz), kappa, lnorm)) + ll + lw[J[jj]] - math.log(nv)
        m = a.max()
        if not np.isfinite(m):
            out[t] = (-np.inf, 0.0, None); continue
        w = np.bincount(J[jj], np.exp(a - m), len(rows))           # per (virtual) draw
        ww = w if group is None else np.bincount(group, w)
        rec = None
        if keep:
            k = np.flatnonzero(w > w.max() * 1e-9); rec = (k.astype(np.int32), np.log(w[k]) + m)
        out[t] = (m + math.log(w.sum()), float(ww.sum() ** 2 / (ww ** 2).sum()), rec)
    return i, out


def build_model(H, fitdir, key, n_seed, tables, targeted):
    """the fit's model without the z precompute: pl, draws at the MAP, weights."""
    import types
    import native9d_population as NP9
    WS = os.path.expanduser("~/20261120-hier-reassess/")
    r = json.load(open(os.path.join(fitdir, "result.json")))
    H.SPIN9D = True; H.LOG_R_RANGE = (-10.0, 16.0); H.FREE_KAPPA = tuple(r["bounds"]["kappa"]); H.KAPPA_INIT = 2.7
    args = types.SimpleNamespace(likelihood="native9d", kappa=2.7, f_dep=r["f_dep"], native9d_nodes=32, native9d_tables=tables,
                                 native9d_workers=1, native9d_targeted=targeted, n_seed=n_seed, event_subset="all", selection="grid",
                                 native9d_injections=WS + "native9d-scratch/tables/o1o4b_found_polar.npz",
                                 catalog=WS + "inputs/full_o3_o4a_o4b_catalog_NAL_exNSBH_etafix.npz")
    real = NP9.precompute_sparse_parallel
    e = np.zeros(0, np.int32)
    NP9.precompute_sparse_parallel = lambda *a, **k: (dict(pair_i=e, pair_j=e, node_pair=e, base=np.zeros(0), l1pz=np.zeros(0), kappa0=2.7),
                                                      dict(n_pairs=0, n_points=0, n_kept=0, seconds=0.0))
    try:
        B = H.build(args, r["model"], key, n_seed, r["n_b"], r["final_proposal"])
    finally:
        NP9.precompute_sparse_parallel = real
    th = {**r["theta_map"], **r["constants"]}; kap = th.pop("kappa")
    rows, lw = B["comb"](**th)
    lw = np.where(B["cascade_rows"] & ~B["padding"], np.asarray(lw), -np.inf)
    return r, B, th, kap, np.asarray(rows), lw


def main():
    import gates9d
    import jax, jax.numpy as jnp
    import native9d_population as NP9, native9d_targeted as NT, spin9d_samplers as S9
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fitdir", required=True); ap.add_argument("--keys", type=int, nargs="+", default=[11, 202, 3003])
    ap.add_argument("--n-seed", type=int, default=8000); ap.add_argument("--old", nargs=2, required=True)
    ap.add_argument("--new", nargs="*", default=[]); ap.add_argument("--events", default="changed")
    ap.add_argument("--orient", type=int, default=16); ap.add_argument("--orient-events"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True); ap.add_argument("--save-draws")
    ap.add_argument("--skip", help="file of events whose repair cannot act (bounds already imply the interval)")
    a = ap.parse_args()
    H = gates9d.load_hml(); new = [n.split(":") for n in a.new]
    paths = [a.old[0]] + [n[1] for n in new]; tabs = [NP9.EventTables9D(p) for p in paths]; names = tabs[0].names; E = len(names)
    same = lambda i, t: (tabs[0].lo[i] == tabs[t].lo[i] and tabs[0].hi[i] == tabs[t].hi[i] and set(tabs[0].params(i)) == set(tabs[t].params(i))
                         and all(np.array_equal(v, tabs[t].params(i)[k]) for k, v in tabs[0].params(i).items()))
    chg = {t: [i for i in range(E) if not same(i, t)] for t in range(1, len(tabs))}
    if a.skip:
        sk = {names.index(l.strip()) for l in open(a.skip) if l.strip()}
        chg = {t: [i for i in v if i not in sk] for t, v in chg.items()}
    if a.events not in ("all", "changed"):
        only = {names.index(l.strip()) for l in open(a.events) if l.strip()}
        chg = {t: [i for i in v if i in only] for t, v in chg.items()}
    ev = list(range(E)) if a.events == "all" else sorted({i for v in chg.values() for i in v})
    orient = {names.index(l.strip()) for l in open(a.orient_events)} if a.orient_events else set()
    out = dict(fitdir=a.fitdir, n_seed=a.n_seed, names=names, tags=["old"] + [n[0] for n in new], changed={new[t - 1][0]: [names[i] for i in v] for t, v in chg.items()}, keys={})
    TT = {}
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(paths,), maxtasksperchild=12) as pool:
        for key in a.keys:
            t0 = time.time(); r, B, th, kap, rows, lw = build_model(H, a.fitdir, key, a.n_seed, *a.old)
            V = grp = None
            if a.orient > 1 and any(i in orient for i in ev):
                V, grp = NP9.expand_orientations(rows, a.orient, np.isfinite(lw), kappa_vmf=S9.AS_G1_KAPPA)
            tasks = []
            for i in sorted(ev, key=lambda i: -(i in orient)):
                w = [0] + [t for t in chg if i in chg[t]]
                tasks.append((i, w, V, lw[grp], kap, 32, 8192, grp, a.orient, bool(a.save_draws)) if i in orient and V is not None
                             else (i, w, rows, lw, kap, 32, 8192, None, 1, bool(a.save_draws)))
            part = a.out + ".k%d.part" % key; res = {}          # finished events, so a stopped run resumes
            if os.path.exists(part):
                with open(part, "rb") as fh:
                    try:
                        while True:
                            i, o = pickle.load(fh); res[i] = o
                    except (EOFError, pickle.UnpicklingError):
                        pass
            with open(part, "wb") as fh:
                for i, o in res.items():
                    pickle.dump((i, o), fh)
                for i, o in pool.imap_unordered(_event, [t for t in tasks if t[0] not in res], chunksize=1):
                    res[i] = o; pickle.dump((i, o), fh); fh.flush()
            pl = B["pl"]; mix = bool(pl.CHANNEL_B_MIX); T = len(tabs); K = {}
            for t in range(T):
                if t and t not in TT:
                    TT[t] = NT.TargetedTerms(new[t - 1][2], names)
                tt = TT[t] if t else B["targeted"]
                lb, eb = tt.field(pl, S9, th, kap, mix=mix); lb = np.asarray(lb) + th["log_R_B"]; tot = lb.copy(); lc = None
                if pl.CHANNEL_C in ("pl", "gauss"):
                    lc, _ = tt.channel_c(pl, S9, th, kap); lc = np.asarray(lc) + th["log_R_C"]; tot = np.logaddexp(tot, lc)
                cas = np.full(E, np.nan); es = np.full(E, np.nan)
                for i in ev:
                    c = res[i].get(t, res[i][0]) if t and i in chg[t] else res[i][0]
                    cas[i], es[i] = c[0], c[1]
                K[out["tags"][t]] = dict(cascade=cas.tolist(), ess_cascade=es.tolist(), field=lb.tolist(), ess_field=np.asarray(eb).tolist(),
                                         chanC=None if lc is None else lc.tolist(), total=np.logaddexp(tot, cas).tolist())
            out["keys"][str(key)] = K
            if a.save_draws:
                np.savez(a.save_draws + "_k%d.npz" % key, rows=rows, lw=lw, V=V if V is not None else np.zeros((0, 12)), orient=np.array(sorted(orient)),
                         **{"%s%d_%d" % (c, t, i): res[i][t][2][n] for i in ev for t in res[i] if res[i][t][2] is not None for n, c in enumerate("jl")})
            s = {g: float(np.nansum(np.array(K[g]["total"]) - np.array(K["old"]["total"]))) for g in out["tags"]}
            print(os.path.basename(a.fitdir), "key", key, "sum old %.3f" % np.nansum(K["old"]["total"]), "change", {k: round(v, 3) for k, v in s.items()}, "%.0fs" % (time.time() - t0), flush=True)
            json.dump(out, open(a.out, "w")); os.remove(part)


if __name__ == "__main__":
    main()
