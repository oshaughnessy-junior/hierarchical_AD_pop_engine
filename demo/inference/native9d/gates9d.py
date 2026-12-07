"""Gates G0-G4 for the native9d B-series path (2026-12-06).

  G0  field-law chi_eff moments: analytic vs importance-weighted draws (at the proposal
      reference and at a shifted point), and the match to the 4D chi_eff Gaussian.
  G1  lnL finite for all events at the NULL and REFRC 4D MAPs mapped to (lam_B, beta_B);
      per-event draw ESS, flag ESS < 10.
  G2  9D vs 4D event terms at the same draws for 10 events (4D uses chi_eff of the
      same draws): ESS, per-draw rank correlation, response to a field-spin shift.
  G3  selection N_eff at the G1 points (limit 4 N_events).
  G4  timing of one lnL and one gradient (separate --g4 run at n_seed 8000).

Run from hier_map_laplace's directory environment (env9d.sh). Writes JSON to --out.
"""
import argparse, json, math, os, sys, time, types
import numpy as np
import jax, jax.numpy as jnp
from jax.scipy.special import logsumexp

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, HERE)
WS = os.path.expanduser("~/20261120-hier-reassess")


def load_hml():
    import importlib.util
    spec = importlib.util.spec_from_file_location("hml", os.path.join(HERE, "hier_map_laplace.py"))
    H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
    sys.modules["hml"] = H
    return H


ORIENT = 1
ORIENT_EVENTS = None
POOL = 1
RB = False
JITTER = 0.0
MAPS = {"NULL": "runs/BS4D_scan/NULL_f0.4/result.json", "REFRC": "runs/BS4D_scan/REFRC_f0.5/result.json"}


def mapped_theta(H, model):
    import spin9d_samplers as S9
    r = json.load(open(os.path.join(WS, MAPS[model])))
    th = dict(r["theta_map"])
    lam, beta = S9.map_chi_gaussian(th.pop("mu_chiB"), th.pop("sig_chiB"), th["mu_B"], th["sig_B"])
    th.update(lam_B=lam, beta_B=beta)
    return th, r


def make_args(n_seed, nodes, f_dep):
    return types.SimpleNamespace(
        likelihood="native9d", kappa=2.7, f_dep=f_dep, native9d_nodes=nodes,
        native9d_tables=os.path.join(WS, "native9d-scratch/tables/native9d_events.npz"), native9d_workers=8,
        native9d_orient=ORIENT, native9d_orient_events=ORIENT_EVENTS, native9d_pool=POOL, native9d_rb_natal=RB, native9d_jitter=JITTER,
        native9d_injections=os.path.join(WS, "native9d-scratch/tables/o1o4b_found_polar.npz"),
        native9d_targeted=os.path.join(WS, "native9d-scratch/tables/targeted_8192.npz"),
        catalog=os.path.join(WS, "inputs/full_o3_o4a_o4b_catalog_NAL_exNSBH_etafix.npz"),
        event_subset="all", selection="grid", n_seed=n_seed)


def build_at(H, model, th, n_seed, n_b, nodes, f_dep, key=11):
    args = make_args(n_seed, nodes, f_dep)
    H.SPIN9D = True
    prop = H.prop_ref_from(model, th)
    B = H.build(args, model, key, n_seed, n_b, prop)
    theta = jnp.asarray([th[k] for k in B["names"]])
    return B, theta, args


def g0(H, out):
    import spin9d_samplers as S9
    res = {}
    for model in ("NULL", "REFRC"):
        th, r = mapped_theta(H, model)
        q_rng = np.random.default_rng(1)
        m = np.clip(th["mu_B"] + th["sig_B"] * q_rng.standard_normal((400000, 2)), 5.05, 69.3)
        mean4, sd4 = S9.field_chieff_moments(th["lam_B"], th["beta_B"], m.min(1) / m.max(1))
        res[model] = dict(target_4d=dict(mean=r["theta_map"]["mu_chiB"], sd=r["theta_map"]["sig_chiB"]),
                          lam_B=th["lam_B"], beta_B=th["beta_B"], mapped_moments=dict(mean=mean4, sd=sd4))
    # sampler check (NULL field channel): IS-weighted chi_eff moments vs analytic
    th, _ = mapped_theta(H, "NULL")
    import spin9d_samplers as S9
    pl = H.load_pl(); pl.M.M_MAX = 70.0
    ref = {k: th[k] for k in ("mu_B", "sig_B", "lam_B", "beta_B")}
    samp = S9.make_channelB_9d(pl, 200000, ref)
    checks = []
    for lab, lam, beta in (("reference", th["lam_B"], th["beta_B"]),
                           ("shifted", th["lam_B"] * 1.5, max(-1.0, th["beta_B"] - 0.3))):
        rows, lw = samp(th["mu_B"], th["sig_B"], lam, beta, 0.0)
        rows = np.asarray(rows); w = np.exp(np.asarray(lw) - logsumexp(lw)); w = w / w.sum()
        ce = (rows[:, 0] * rows[:, 4] + rows[:, 1] * rows[:, 7]) / (rows[:, 0] + rows[:, 1])
        mean = float(w @ ce); sd = float(np.sqrt(w @ (ce - mean) ** 2)); ess = float(1 / (w @ w))
        q = rows[:, 1] / rows[:, 0]
        # analytic moments at the IS-weighted mass-ratio distribution
        Ea, Ea2 = S9.mag_moments(lam); m1x = Ea * beta / 3; m2x = Ea2 / 3
        w1, w2 = 1 / (1 + q), q / (1 + q)
        sec = float(w @ ((w1 ** 2 + w2 ** 2) * m2x + 2 * w1 * w2 * m1x ** 2))
        amean, asd = m1x, math.sqrt(sec - m1x ** 2)
        checks.append(dict(point=lab, lam_B=lam, beta_B=beta, mc_mean=mean, mc_sd=sd, analytic_mean=amean,
                           analytic_sd=asd, ess=ess, mean_z=(mean - amean) / (sd / math.sqrt(ess)),
                           sd_rel_err=(sd - asd) / asd, sd_rel_mc_err=1 / math.sqrt(2 * ess)))
    res["sampler_checks"] = checks
    out["G0"] = res
    print(json.dumps(res, indent=1), flush=True)


def g1_g3(H, out, n_seed, nodes, f_dep_map, g2_events):
    res = {}
    for model in ("NULL", "REFRC"):
        th, r = mapped_theta(H, model)
        t0 = time.time()
        B, theta, args = build_at(H, model, th, n_seed, r["n_b"], nodes, r["f_dep"])
        tb = time.time() - t0
        L, (mu, muA) = jax.jit(B["parts"])(theta)
        lse, ess = B["event_diag"](theta)
        sd = B["sel_diag"](theta)
        names = B["tables"].names
        order = np.argsort(ess)
        res[model] = dict(f_dep=r["f_dep"], n_seed=n_seed, n_b=r["n_b"], theta={k: float(v) for k, v in th.items()},
                          lnL=float(L), mu=float(mu), all_finite=bool(np.all(np.isfinite(lse)) and np.all(lse > -1e9)),
                          n_events=len(names), n_ess_below_10=int(np.sum(ess < 10)),
                          ess_min=float(ess.min()), ess_median=float(np.median(ess)),
                          lowest_ess={names[i]: float(ess[i]) for i in order[:10]},
                          selection=sd, build_s=tb, precompute=B["precompute"])
        print(model, json.dumps({k: v for k, v in res[model].items() if k != "theta"}, indent=1), flush=True)
        if model == "NULL":
            res["G2"] = g2(H, B, th, g2_events)
            print(json.dumps(res["G2"], indent=1), flush=True)
            res["quadrature_bias"] = gbias(B, theta, lse)
            print(json.dumps(res["quadrature_bias"], indent=1), flush=True)
    out["G1_G3"] = res


def gbias(B, theta, lse16, n_events=40, nodes=64, widen=0.5, ladder=()):
    """Event terms at the production nodes vs 64 nodes on windows widened by `widen` x span per side."""
    import native9d_population as NP9
    tab = B["tables"]
    span = tab.hi - tab.lo
    order = np.argsort(span)
    pick = sorted(set(order[np.linspace(0, len(order) - 1, n_events).astype(int)].tolist()))
    lo = tab.lo - widen * span; hi = tab.hi + widen * span
    t0 = time.time()
    logI, st = NP9.precompute_log_I_parallel(os.path.join(WS, "native9d-scratch/tables/native9d_events.npz"), tab,
                                             B["rows0"], B["kappa"], nodes=nodes, workers=8,
                                             padding_rows=B["padding"], events=pick, windows=(lo, hi))
    lw = B["comb"](**{**dict(zip(B["names"], np.asarray(theta).tolist())), **B["consts"]})[1]
    d, ess = NP9.event_terms(jnp.asarray(np.where(np.isfinite(logI), logI, NP9._MASKED)), lw)
    d = np.asarray(d)

    def summary(lse):
        diff = {tab.names[i]: float(lse[i] - d[i]) for i in pick}
        v = np.array(list(diff.values()))
        return dict(max_abs=float(np.abs(v).max()), mean=float(v.mean()), sum=float(v.sum()),
                    per_event_extrapolated_total=float(v.mean() * len(tab.names)),
                    worst={k: diff[k] for k in sorted(diff, key=lambda k: -abs(diff[k]))[:5]})
    out = dict(nodes_ref=nodes, widen=widen, n_events=len(pick), production=summary(lse16),
               ref_ess_min=float(np.asarray(ess)[pick].min()))
    for k in ladder:                    # same production window, k nodes
        lk, _ = NP9.precompute_log_I_parallel(os.path.join(WS, "native9d-scratch/tables/native9d_events.npz"), tab,
                                              B["rows0"], B["kappa"], nodes=k, workers=8,
                                              padding_rows=B["padding"], events=pick)
        dk, _ = NP9.event_terms(jnp.asarray(np.where(np.isfinite(lk), lk, NP9._MASKED)), lw)
        out["nodes_%d" % k] = summary(np.asarray(dk))
    out["seconds"] = time.time() - t0
    return out


def g2(H, B, th, events):
    """9D vs 4D event terms at the NULL-map draws."""
    import native4d_population as NP4
    NP4.install_rift_stub()
    P4, meta = NP4.load_event_tables(os.path.join(WS, "runs/A_tables/native4d_events.npz"))
    names4 = [str(n) for n in meta["name"]]
    rows = jnp.asarray(B["rows0"]); pad = B["padding"]
    names9 = B["tables"].names
    t, lwt = NP4.gl_nodes(meta["lmcd_lo"], meta["lmcd_hi"], 32)
    m1, m2 = rows[:, 0], rows[:, 1]; mt = m1 + m2; eta = m1 * m2 / mt ** 2
    x4 = jnp.stack([mt * eta ** 0.6, eta, (m1 * rows[:, 4] + m2 * rows[:, 7]) / mt], 1)
    ln = NP4.log_norm_pz(2.7)
    th_alt = dict(th); th_alt["beta_B"] = float(np.clip(th["beta_B"] - 0.5, -1, 1)); th_alt["lam_B"] = th["lam_B"] * 1.5
    names = B["names"]
    lw0 = B["comb"](**{**{k: th[k] for k in names}, **B["consts"]})[1]
    lw1 = B["comb"](**{**{k: th_alt[k] for k in names}, **B["consts"]})[1]
    rowsout = {}
    common = [n for n in names9 if n in names4]
    if sum(e in common for e in events) < 10:          # fill from the overlap, spread in Mc window
        rest = [n for n in common if n not in events]
        cen = np.array([B["tables"].lo[names9.index(n)] + B["tables"].hi[names9.index(n)] for n in rest])
        add = [rest[i] for i in np.argsort(cen)[np.linspace(0, len(rest) - 1, 10).astype(int)]]
        events = [e for e in events if e in common] + add
        events = events[:10]
    for ev in events:
        if ev not in names4 or ev not in names9:
            continue
        i4 = names4.index(ev); i9 = names9.index(ev)
        P = {k: v[i4] for k, v in P4.items()}
        l4 = np.asarray(NP4.event_inner(P, t[i4], lwt[i4], x4, 2.7, ln))
        l4 = np.where(pad | ~np.isfinite(l4) | (l4 < -1e9), -np.inf, l4)
        l9 = B["logI"][i9]
        both = np.isfinite(l4) & np.isfinite(l9)

        def term(lw, l):
            a = np.asarray(lw) + np.where(np.isfinite(l), l, -np.inf)
            s = logsumexp(a); return float(s), float(np.exp(2 * s - logsumexp(2 * a)))
        s9a, e9 = term(lw0, l9); s9b, _ = term(lw1, l9)
        s4a, e4 = term(lw0, l4); s4b, _ = term(lw1, l4)
        from scipy.stats import spearmanr
        rho = float(spearmanr(l4[both], l9[both])[0]) if both.sum() > 10 else None
        rowsout[ev] = dict(ess9=e9, ess4=e4, n_draws9=int(np.isfinite(l9).sum()), n_draws4=int(np.isfinite(l4).sum()),
                           spearman_logI=rho, d_spinshift_9d=s9b - s9a, d_spinshift_4d=s4b - s4a)
    return dict(shift=dict(beta_B=th_alt["beta_B"], lam_B=th_alt["lam_B"]), events=rowsout)


def g4(H, out, n_seed, nodes):
    th, r = mapped_theta(H, "NULL")
    t0 = time.time()
    B, theta, args = build_at(H, "NULL", th, n_seed, r["n_b"], nodes, r["f_dep"])
    tb = time.time() - t0
    f = jax.jit(lambda t: B["parts"](t)[0]); g = jax.jit(jax.grad(lambda t: B["parts"](t)[0]))
    res = dict(n_seed=n_seed, n_b=r["n_b"], nodes=nodes, build_s=tb, precompute=B["precompute"],
               n_draws=int(len(B["rows0"])), n_padding=int(B["padding"].sum()))
    for lab, fn in (("lnL", f), ("grad", g)):
        t1 = time.time(); jax.block_until_ready(fn(theta)); t2 = time.time()
        jax.block_until_ready(fn(theta)); t3 = time.time()
        res[lab] = dict(first_s=t2 - t1, second_s=t3 - t2)
    gv = np.asarray(g(theta))
    res["grad_finite"] = bool(np.all(np.isfinite(gv)))
    res["grad_values"] = dict(zip(B["names"], gv.tolist()))
    out["G4"] = res
    print(json.dumps(res, indent=1), flush=True)


def gtime(H, out, n_seed):
    """Per-component timing at n_seed (no z precompute): sampler, selection, event-term sum; 9D vs 4D sampler."""
    import spin9d_samplers as S9, native9d_build as NB, native9d_population as NP9
    th, r = mapped_theta(H, "NULL")
    args = make_args(n_seed, 16, r["f_dep"])
    H.SPIN9D = True
    pl = H.load_pl(); prop = H.prop_ref_from("NULL", th)
    H.configure(pl, "NULL", r["f_dep"], 11, prop)
    comb, nA = S9.make_combined_9d(pl, n_seed, r["n_b"])
    names = sorted(th); consts = dict(alpha_A=0.0, v_esc=1000.0)
    theta = jnp.asarray([th[k] for k in names])
    unpack = lambda t: {**{k: t[i] for i, k in enumerate(names)}, **consts}
    sel = NB.injsel(args, NB.combos_for(pl))
    rows, lw = comb(**unpack(theta)); N = rows.shape[0]
    LI = jnp.asarray(np.random.default_rng(0).normal(-5, 3, (259, N)))
    fns = {
        "sampler": lambda t: jnp.sum(comb(**unpack(t))[1]),
        "selection": lambda t: sel.log_mu(rows, comb(**unpack(t))[1], 2.7, t[names.index("beta_B")]),
        "selection_only": lambda t: sel.log_mu(rows, lw + 0.0 * t[0], 2.7, t[names.index("beta_B")]),
        "event_sum_only": lambda t: jnp.sum(logsumexp(lw[None, :] + 0.0 * t[0] + LI, 1)),
    }
    res = dict(n_seed=n_seed, n_draws=int(N), n_injections=sel.n_inj)
    for lab, fn in fns.items():
        for mode, F in (("value", jax.jit(fn)), ("grad", jax.jit(jax.grad(fn)))):
            jax.block_until_ready(F(theta)); t1 = time.time(); jax.block_until_ready(F(theta))
            res[lab + "_" + mode + "_s"] = time.time() - t1
    # the committed 4D sampler at the same n_seed, for scale
    H.SPIN9D = False
    pl4 = H.load_pl(); H.configure(pl4, "NULL", r["f_dep"], 11, dict(alpha=0.0, m_max=th["m_max_A"], spin=th["spin_chi"]))
    comb4, _ = pl4.make_combined_pl(n_seed, r["n_b"])
    th4 = dict(r["theta_map"]); names4 = sorted(th4); t4 = jnp.asarray([th4[k] for k in names4])
    f4 = lambda t: jnp.sum(comb4(**{**{k: t[i] for i, k in enumerate(names4)}, **consts})[1])
    for mode, F in (("value", jax.jit(f4)), ("grad", jax.jit(jax.grad(f4)))):
        jax.block_until_ready(F(t4)); t1 = time.time(); jax.block_until_ready(F(t4))
        res["sampler4d_" + mode + "_s"] = time.time() - t1
    out["timing_breakdown"] = res
    print(json.dumps(res, indent=1), flush=True)


def gnoise(H, out, n_seed, nodes, keys=(11, 202, 3003), tag="gn"):
    """Noise decomposition at the NULL smoke MAP: per-event log I_i split by channel, for each
    (key, proposal). Proposals: the smoke run's final proposal and its stage-1 proposal."""
    import native9d_population as NP9
    r = json.load(open(os.path.join(WS, "native9d-scratch/runs9d/smoke_map_NULL/result.json")))
    th = dict(r["theta_map"])
    props = {"final": r["final_proposal"],
             "stage1": dict(r["final_proposal"], m_max=40.06588276174, spin=0.09186964587369333, mu_B=9.03301312911658,
                            sig_B=1.881937146108809, lam_B=0.11038998940207631, beta_B=0.99999871)}
    res = {}
    for pname, prop in props.items():
        for key in keys:
            args = make_args(n_seed, nodes, r["f_dep"]); H.SPIN9D = True
            B = H.build(args, "NULL", key, n_seed, r["n_b"], prop)
            theta = jnp.asarray([th[k] for k in B["names"]])
            rows, lw = B["comb"](**{**th, **B["consts"]})
            LI = jnp.asarray(np.where(np.isfinite(B["logI"]), B["logI"], NP9._MASKED))
            nA = B["nA"]; lw = np.asarray(lw)
            a = lw[None, :] + np.asarray(LI)
            from scipy.special import logsumexp as lse
            tot, A, Bf = lse(a, 1), lse(a[:, :nA], 1), lse(a[:, nA:], 1)
            ess = np.exp(2 * tot - lse(2 * a, 1))
            essA = np.exp(2 * A - lse(2 * a[:, :nA], 1)); essB = np.exp(2 * Bf - lse(2 * a[:, nA:], 1))
            L, (mu, muA) = jax.jit(B["parts"])(theta)
            res["%s_k%d" % (pname, key)] = dict(lnL=float(L), mu=float(mu), muA=float(muA), logI=tot.tolist(),
                                                logIA=A.tolist(), logIB=Bf.tolist(), ess=ess.tolist(),
                                                essA=essA.tolist(), essB=essB.tolist())
            print(pname, key, "lnL %.3f mu %.3f" % (float(L), float(mu)), flush=True)
    res["names"] = B["tables"].names
    out[tag] = res
    json.dump(res, open(os.path.join(WS, "native9d-scratch/runs9d/%s_n%d.json" % (tag, n_seed)), "w"))


def _v3_point():
    """NULL smoke-MAP point and its two proposals, in the v3 (slope, dipole) parameters."""
    r = json.load(open(os.path.join(WS, "native9d-scratch/runs9d/smoke_map_NULL/result.json")))
    conv = lambda d: {**{k: v for k, v in d.items() if k not in ("lam_B", "beta_B")},
                      "slope_B": -1.0 / d["lam_B"], "dipole_B": float(min(d["beta_B"], 0.999))}
    th = conv(dict(r["theta_map"]))
    fin = conv(dict(r["final_proposal"]))
    st1 = conv(dict(r["final_proposal"], m_max=40.06588276174, spin=0.09186964587369333, mu_B=9.03301312911658,
                    sig_B=1.881937146108809, lam_B=0.11038998940207631, beta_B=0.99999871))
    mix = lambda f: {k: (fin[k] + f * (st1[k] - fin[k]) if isinstance(fin[k], float) else fin[k]) for k in fin}
    return th, {"final": fin, "stage1": st1, "half": mix(0.5), "quarter": mix(0.25)}, r


def gnoise3(H, out, n_seed, nodes, keys=(11, 202, 3003), props=("final", "stage1"), tag="gn3", log_r=None):
    """v3 noise decomposition: lnL and per-event channel terms for each (proposal, key)."""
    th, P, r = _v3_point()
    res = {}
    for pname in props:
        for key in keys:
            args = make_args(n_seed, nodes, r["f_dep"]); H.SPIN9D = True
            if log_r is not None:
                H.LOG_R_RANGE = tuple(log_r)
            B = H.build(args, "NULL", key, n_seed, r["n_b"], P[pname])
            theta = jnp.asarray([th[k] for k in B["names"]])
            L, (mu, muA) = jax.jit(B["parts"])(theta)
            d = B["event_diag"](theta)
            res["%s_k%d" % (pname, key)] = dict(lnL=float(L), mu=float(mu), muA=float(muA),
                                                **{k: np.asarray(v).tolist() for k, v in d.items()})
            print(pname, key, "lnL %.3f mu %.3f" % (float(L), float(mu)), flush=True)
            res["names"] = B["tables"].names; res["theta"] = th
            json.dump(res, open(os.path.join(WS, "native9d-scratch/runs9d/%s_n%d.json" % (tag, n_seed)), "w"))
    out[tag] = res
    json.dump(res, open(os.path.join(WS, "native9d-scratch/runs9d/%s_n%d.json" % (tag, n_seed)), "w"))


def gvalid(H, out, n_b=20000, nodes=32, n_events=40):
    """Targeted field estimator vs z-quadrature over many shared field draws (same law), 40 events."""
    import native9d_population as NP9, native9d_build as NB, spin9d_samplers as S9
    th, P, r = _v3_point()
    th["dipole_B"] = 0.4; th["slope_B"] = -3.9          # CIT-like interior point
    args = make_args(3000, nodes, r["f_dep"]); H.SPIN9D = True
    pl = H.load_pl(); prop = dict(P["final"], slope_B=th["slope_B"], dipole_B=th["dipole_B"])
    H.configure(pl, "NULL", r["f_dep"], 11, prop)
    tab = NB.tables(args); tt = NB.targeted(args, tab.names)
    samp = S9.make_channelB_9d(pl, n_b, pl.B9_REF)
    rows, lw = samp(th["mu_B"], th["sig_B"], th["slope_B"], th["dipole_B"], 0.0)
    rows = np.asarray(rows); lw = np.asarray(lw)
    span = tab.hi - tab.lo
    pick = sorted(set(np.argsort(span)[np.linspace(0, len(span) - 1, n_events).astype(int)].tolist()))
    logI, st = NP9.precompute_log_I_parallel(args.native9d_tables, tab, rows, 2.7, nodes=nodes, workers=8, events=pick)
    from scipy.special import logsumexp as lse
    a = lw[None, :] + np.where(np.isfinite(logI), logI, -np.inf)
    quad = lse(a, 1); essq = np.exp(2 * quad - lse(2 * a, 1))
    targ, esst = tt.field(pl, S9, {**th, "log_R_B": 0.0}, 2.7)
    targ, esst = np.asarray(targ), np.asarray(esst)
    rows_out = {tab.names[i]: dict(quad=float(quad[i]), targ=float(targ[i]), ess_quad=float(essq[i]),
                                   ess_targ=float(esst[i]),
                                   z=float((targ[i] - quad[i]) / np.sqrt(1 / max(essq[i], 1) + 1 / max(esst[i], 1))))
                for i in pick}
    zs = np.array([v["z"] for v in rows_out.values()])
    res = dict(n_b=n_b, theta=th, mean_z=float(zs.mean()), rms_z=float(np.sqrt((zs ** 2).mean())),
               max_abs_z=float(np.abs(zs).max()), events=rows_out)
    out["G_targeted_vs_quadrature"] = res
    print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1), flush=True)


def glap(H, out, fitdir, rel=1e-3, workers=2):
    """Laplace evidence from a finite-difference Hessian of jax.grad (for fits whose jvp Hessian is not
    finite). Central differences with step rel x prior width, one-sided at a bound. Works in coordinates
    scaled by the prior widths. Writes FITDIR/laplace_fd.json. If -H is not positive definite, no lnZ is
    given; the smallest eigenvalues and their directions are recorded instead."""
    r = json.load(open(os.path.join(fitdir, "result.json")))
    H.SPIN9D = True
    args = make_args(r["n_seed"], 32, r["f_dep"]); args.native9d_workers = workers     # 24 GB cap
    if "kappa" in r["names"]:
        H.FREE_KAPPA = tuple(r["bounds"]["kappa"]); H.KAPPA_INIT = 2.7
    H.LOG_R_RANGE = (-10.0, 16.0)          # as the BS9D fits
    B = H.build(args, r["model"], r["key"], r["n_seed"], r["n_b"], r["final_proposal"])
    names = B["names"]; assert names == r["names"], (names, r["names"])
    th = np.array([r["theta_map"][k] for k in names])
    lo = np.array([r["bounds"][k][0] for k in names]); hi = np.array([r["bounds"][k][1] for k in names])
    w = hi - lo
    f = jax.jit(lambda t: B["parts"](t)[0])
    g = jax.jit(jax.grad(lambda t: B["parts"](t)[0]))
    L = float(f(jnp.asarray(th)))
    g0 = np.asarray(g(jnp.asarray(th)))
    d = len(names); Hm = np.zeros((d, d)); kind = []
    for j in range(d):
        h = rel * w[j]; e = np.zeros(d); e[j] = h
        if th[j] + h > hi[j]:
            Hm[:, j] = (g0 - np.asarray(g(jnp.asarray(th - e)))) / h; kind.append("backward")
        elif th[j] - h < lo[j]:
            Hm[:, j] = (np.asarray(g(jnp.asarray(th + e))) - g0) / h; kind.append("forward")
        else:
            Hm[:, j] = (np.asarray(g(jnp.asarray(th + e))) - np.asarray(g(jnp.asarray(th - e)))) / (2 * h); kind.append("central")
    finite = bool(np.all(np.isfinite(Hm)) and np.all(np.isfinite(g0)) and np.isfinite(L))
    rail = [k for i, k in enumerate(names) if min(th[i] - lo[i], hi[i] - th[i]) < 0.01 * w[i]]
    res = dict(lnL=L, names=names, railing=rail, step_rel=rel, steps=kind, finite=finite,
               grad_scaled=dict(zip(names, (g0 * w).tolist())), lnZ_laplace=None, lnZ_laplace_bdy=None)
    if finite:
        Hm = 0.5 * (Hm + Hm.T)
        As = -Hm * np.outer(w, w)              # -H in prior-width units
        ev, V = np.linalg.eigh(As)
        pd = bool(np.all(ev > 0))
        res.update(negH_pd=pd, negH_eigs_scaled=ev.tolist())
        low = []
        for k in range(min(3, d)):
            v = V[:, k]; o = np.argsort(-np.abs(v))
            low.append(dict(eig=float(ev[k]), direction={names[i]: round(float(v[i]), 3) for i in o if abs(v[i]) > 0.2}))
        res["smallest"] = low
        res["negH_scaled"] = As.tolist()
        # Newton step with the railed parameters held at their bounds: how far the MAP is from stationary
        fr = np.array([k not in rail for k in names])
        gs = g0 * w
        Aff = As[np.ix_(fr, fr)]
        if np.all(np.linalg.eigvalsh(Aff) > 0):
            st = np.linalg.solve(Aff, gs[fr])
            res["grad_term_interior"] = 0.5 * float(gs[fr] @ st)
            res["newton_step_interior"] = {n: float(v) for n, v in zip(np.array(names)[fr], st * w[fr])}
        if pd:
            # prior uniform on the box: lnZ = L + d/2 ln 2pi - 1/2 ln det(As)  (widths cancel)
            lnZ = L + 0.5 * d * math.log(2 * math.pi) - 0.5 * float(np.sum(np.log(ev)))
            gs = g0 * w
            step = np.linalg.solve(As, gs)
            res.update(lnZ_laplace=lnZ, lnZ_laplace_bdy=lnZ - math.log(2) * len(rail),
                       grad_term=0.5 * float(gs @ step),
                       newton_step=dict(zip(names, (step * w).tolist())))
    else:
        res["negH_pd"] = False
        res["nonfinite_columns"] = [names[j] for j in range(d) if not np.all(np.isfinite(Hm[:, j]))]
    json.dump(res, open(os.path.join(fitdir, "laplace_fd.json"), "w"), indent=1)
    out["laplace_fd_" + os.path.basename(fitdir)] = res
    print(json.dumps(res, indent=1), flush=True)


def grc(H, out, fitdir, fitlog, stages=(2, 1), workers=2):
    """Recentring check at a fit MAP: lnL at theta_map (same n_seed and key as the fit) on the proposals of
    earlier stages, read from the fit log, against the fit value on the final proposal."""
    import ast
    r = json.load(open(os.path.join(fitdir, "result.json")))
    props = {}
    for line in open(fitlog, errors="replace"):
        if line.startswith("stage ") and ": proposal {" in line:
            st = int(line.split()[1].rstrip(":"))
            props[st] = ast.literal_eval(line[line.index("{"):line.index("}") + 1])
    H.SPIN9D = True
    if "kappa" in r["names"]:
        H.FREE_KAPPA = tuple(r["bounds"]["kappa"]); H.KAPPA_INIT = 2.7
    H.LOG_R_RANGE = (-10.0, 16.0)
    res = dict(lnL_final=r["lnL"], final_proposal=r["final_proposal"], evals={})
    for st in stages:
        args = make_args(r["n_seed"], 32, r["f_dep"]); args.native9d_workers = workers
        B = H.build(args, r["model"], r["key"], r["n_seed"], r["n_b"], props[st])
        theta = jnp.asarray([r["theta_map"][k] for k in B["names"]])
        L, (mu, muA) = jax.jit(B["parts"])(theta)
        res["evals"]["stage%d" % st] = dict(proposal=props[st], lnL=float(L), mu=float(mu), shift=float(L) - r["lnL"])
        print("stage %d proposal: lnL %.3f (shift %+.3f) mu %.2f" % (st, float(L), float(L) - r["lnL"], float(mu)), flush=True)
        json.dump(res, open(os.path.join(fitdir, "recentre_check.json"), "w"), indent=1)
    out["recentre_" + os.path.basename(fitdir)] = res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gates", nargs="+", default=["g0", "g1"])
    ap.add_argument("--n-seed", type=int, default=3000)
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", type=int, nargs="+", default=[11, 202, 3003])
    ap.add_argument("--props", nargs="+", default=["final", "stage1"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--g2-events", nargs="*", default=[
        "GW190412", "GW190521", "GW190517_055101", "GW191109_010717", "GW200129_065458",
        "GW230627_015337", "GW231123_135430", "GW240615_160735", "GW241011_233834", "GW250114_082203"])
    ap.add_argument("--orient", type=int, default=1)
    ap.add_argument("--orient-events", default=None)
    ap.add_argument("--pool", type=int, default=1)
    ap.add_argument("--rb", action="store_true", help="integrate first-generation magnitudes over the natal law")
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--fitdir", default=None)
    ap.add_argument("--fitlog", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stages", type=int, nargs="+", default=[2, 1])
    a = ap.parse_args()
    global ORIENT, ORIENT_EVENTS, POOL, RB, JITTER
    ORIENT, ORIENT_EVENTS, POOL, RB, JITTER = a.orient, a.orient_events, a.pool, a.rb, a.jitter
    H = load_hml()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if "g0" in a.gates:
        g0(H, out)
    if "g1" in a.gates:
        g1_g3(H, out, a.n_seed, a.nodes, None, a.g2_events)
    if "gq" in a.gates:                 # G2 and the node ladder on one NULL build
        th, r = mapped_theta(H, "NULL")
        B, theta, args = build_at(H, "NULL", th, a.n_seed, r["n_b"], a.nodes, r["f_dep"])
        lse, ess = B["event_diag"](theta)
        out["G2"] = g2(H, B, th, a.g2_events)
        print(json.dumps(out["G2"], indent=1), flush=True)
        out["quadrature_bias"] = gbias(B, theta, lse, ladder=(24, 32, 48))
        print(json.dumps(out["quadrature_bias"], indent=1), flush=True)
    if "g4" in a.gates:
        g4(H, out, a.n_seed, a.nodes)
    if "gn" in a.gates:
        gnoise(H, out, a.n_seed, a.nodes)
    if "gn3" in a.gates:
        gnoise3(H, out, a.n_seed, a.nodes, keys=tuple(a.keys), props=tuple(a.props), tag="gn3_" + a.tag)
    if "gv" in a.gates:
        gvalid(H, out)
    if "glap" in a.gates:
        glap(H, out, a.fitdir, workers=a.workers)
    if "grc" in a.gates:
        grc(H, out, a.fitdir, a.fitlog, stages=tuple(a.stages), workers=a.workers)
    if "gt" in a.gates:
        gtime(H, out, a.n_seed)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
