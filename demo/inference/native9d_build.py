"""hier_map_laplace --likelihood native9d: build the 9D B-series objective (v3, 2026-12-07).

    lnL(theta) = sum_i log I_i + N log T - mu(theta),
    I_i = sum_{j in cascade} w_j I_ij(kappa) + R_B I_i^B(theta) + R_C I_i^C(theta)

Cascade draws (channel A; channel C of B_b) keep the per-build z quadrature, stored sparsely
so kappa can be free (native9d_population.precompute_sparse). Analytic channels (field B or
Bmix; channel C of B_c and B_d) use event-targeted importance sampling over fixed fit-proposal
draws (native9d_targeted), which has no key or proposal dependence. mu comes from the
spin-weighted O1-O4b mixture injections and the shared draws of every channel.
"""
import math, os, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

import native9d_population as NP9
import native9d_targeted as NT
import spin9d_samplers as S9

WS = os.path.expanduser("~/20261120-hier-reassess")
# channel-C magnitude slopes on [0, 0.99]: isotropic chi_eff sd = C_CHI_SIG (calibrate_c9_slope)
C9_SLOPE = {"pl": -1.2313302526370853, "gauss": -5.561163888376518}   # B_c (sd 0.2), B_d (sd 0.1)
_CACHE = {}


def tables(args):
    k = ("tables", args.native9d_tables)
    if k not in _CACHE:
        _CACHE[k] = NP9.EventTables9D(args.native9d_tables)
    return _CACHE[k]


def targeted(args, names):
    k = ("targeted", args.native9d_targeted)
    if k not in _CACHE:
        _CACHE[k] = NT.TargetedTerms(args.native9d_targeted, names)
    return _CACHE[k]


def injsel(args, combos):
    k = ("inj", args.native9d_injections, tuple(combos))
    if k not in _CACHE:
        _CACHE[k] = NP9.InjectionSelection9D(args.native9d_injections, combos, kappa_vmf=S9.AS_G1_KAPPA)
    return _CACHE[k]


def T_obs(args):
    d = np.load(args.native9d_injections)
    return float(d["total_analysis_time"]) / (365.25 * 86400.0)


def dry(args, model, H):
    n_obs = len(tables(args).names)
    logr0 = float(np.log(n_obs / T_obs(args) / 2.0))
    bounds, consts = H.model_spec(model, logr0)
    return dict(names=sorted(bounds), bounds=bounds, consts=consts, n_obs=n_obs, logr0=logr0)


def combos_for(pl):
    """direction-law groups of the cascade draws (the analytic channels use exact densities)."""
    c = [(NP9.DIR_ISO, NP9.DIR_ISO)]
    if pl.CHANNEL_C == "alignedseed":
        c += [(NP9.DIR_VMF, NP9.DIR_VMF), (NP9.DIR_VMF, NP9.DIR_ISO), (NP9.DIR_ISO, NP9.DIR_VMF)]
    return c


def build(args, model, pl, M, n_seed, n_b, H, log=print):
    t0 = time.time()
    tab = tables(args); n_obs = len(tab.names)
    sel = injsel(args, combos_for(pl))
    tt = targeted(args, tab.names)
    T = sel.T_obs_years
    logr0 = float(np.log(n_obs / T / 2.0))
    bounds, consts = H.model_spec(model, logr0)
    names = sorted(bounds)
    ref = H.default_init(model, logr0); ref.update(consts)
    kappa0 = float(ref.pop("kappa", args.kappa))
    if pl.B9_REF is None:
        pl.B9_REF = {k: float(ref[k]) for k in ("mu_B", "sig_B", "slope_B", "dipole_B")}
    for kind in ("pl", "gauss"):
        S9.C9_SLOPE[kind] = C9_SLOPE[kind]
    comb, nA = S9.make_combined_9d(pl, n_seed, n_b, pool=int(getattr(args, "native9d_pool", 1)))
    lay = comb.layout
    rows0, lw0 = comb(**ref)
    N = int(rows0.shape[0])
    casc = np.zeros(N, bool); casc[:nA] = True
    if lay["cascade_C"]:
        casc[nA + lay["nB"]: nA + lay["nB"] + lay["nC"]] = True
    pert = {k: (v * 1.03 if isinstance(v, float) and k != "v_esc" else v) for k, v in ref.items()}
    pert["dipole_B"] = float(np.clip(ref["dipole_B"] * 0.9 + 0.05, -0.99, 0.99))
    rows1, _ = comb(**pert)
    if not np.array_equal(np.asarray(rows0)[casc], np.asarray(rows1)[casc]):
        raise SystemExit("native9d: cascade draw positions depend on theta")
    rows0 = np.asarray(rows0)
    pad = np.all(rows0 == S9.BENIGN[None, :], axis=1) | ~casc
    log(f"NATIVE9D build: {N} draws ({casc.sum()} cascade, {(casc & ~pad).sum()} live), {n_obs} events, "
        f"nodes {args.native9d_nodes}, kappa0 {kappa0}, B9_REF {pl.B9_REF}")
    K = int(getattr(args, "native9d_orient", 1))
    W = int(getattr(args, "native9d_workers", 8))
    ofile = getattr(args, "native9d_orient_events", None)
    sel_ev = [] if K <= 1 else (list(range(n_obs)) if not ofile else
                               [tab.names.index(l.strip()) for l in open(ofile) if l.strip() in tab.names])
    rest = [i for i in range(n_obs) if i not in set(sel_ev)]
    sp, st = NP9.precompute_sparse_parallel(args.native9d_tables, tab, rows0, kappa0, nodes=args.native9d_nodes,
                                            workers=W, padding_rows=pad, events=rest)
    if sel_ev:     # average these events' cascade integrals over K spin-direction draws per draw
        rlw = None
        jit = float(getattr(args, "native9d_jitter", 0.0))   # ln-mass kernel (selection CIC tent: 0.0237)
        if getattr(args, "native9d_rb_natal", False):     # and first-generation magnitudes (exact at prop = theta)
            V, grp, rlw = NP9.expand_natal(rows0, K, ~pad, float(pl.PL_PROP_REF[2]), kappa_vmf=S9.AS_G1_KAPPA,
                                           natal_rows=np.arange(N) < nA, jitter=jit)
        else:
            V, grp = NP9.expand_orientations(rows0, K, ~pad, kappa_vmf=S9.AS_G1_KAPPA, jitter=jit)
        sp2, st2 = NP9.precompute_sparse_parallel(args.native9d_tables, tab, V, kappa0, nodes=args.native9d_nodes,
                                                  workers=W, events=sel_ev, group=grp, n_virtual=K, row_logw=rlw)
        off = len(sp["pair_i"])
        sp = {k: (np.concatenate([sp[k], sp2[k] + (off if k == "node_pair" else 0)]) if k != "kappa0" else sp[k])
              for k in sp}
        for k in ("n_pairs", "n_points", "n_kept", "seconds"):
            st[k] += st2[k]
    st.update(orientations=K, orient_events=len(sel_ev))
    log(f"NATIVE9D precompute: {st['n_pairs']} pairs, {st['n_points']} points ({st['n_kept']} kept), "
        f"{st['seconds']:.0f}s")
    SC = NP9.SparseCascadeTerms(sp, n_obs, N)
    analytic_c = pl.CHANNEL_C in ("pl", "gauss")
    mix = bool(pl.CHANNEL_B_MIX)

    def unpack(theta):
        th = {k: theta[i] for i, k in enumerate(names)}
        th.update(consts)
        kap = th.pop("kappa", kappa0)
        return th, kap

    def channel_terms(th, kap, rows, lw):
        """per-event log I split by channel: (cascade, field, C or None) and ESS."""
        LI = SC.dense(kap)
        ac = jnp.where(jnp.asarray(casc)[None, :], lw[None, :] + LI, -jnp.inf)
        lc = logsumexp(ac, 1)
        essc = jnp.exp(2 * lc - logsumexp(2 * ac, 1))
        lb, essb = tt.field(pl, S9, th, kap, mix=mix)
        lb = lb + th["log_R_B"]
        if analytic_c:
            lcc, essC = tt.channel_c(pl, S9, th, kap)
            lcc = lcc + th["log_R_C"]
        else:
            lcc, essC = None, None
        return lc, essc, lb, essb, lcc, essC

    cascj = jnp.asarray(casc)

    def sel_terms(th, kap, rows, lw):
        """per-injection log weights: cascade draws by CIC, field and channel C exactly."""
        lv = sel.log_v(rows, jnp.where(cascj, lw, -jnp.inf), kap)
        lvA = sel.log_v(rows, jnp.where(jnp.arange(N) < nA, lw, -jnp.inf), kap)
        lv = jnp.logaddexp(lv, sel.log_v_field(pl, S9, th, kap, mix=mix))
        if analytic_c:
            lv = jnp.logaddexp(lv, sel.log_v_c(pl, S9, th, kap))
        return lv, lvA

    def parts(theta):
        th, kap = unpack(theta)
        rows, lw = comb(**th)
        lc, _, lb, _, lcc, _ = channel_terms(th, kap, rows, lw)
        lse = jnp.logaddexp(lc, lb) if lcc is None else jnp.logaddexp(jnp.logaddexp(lc, lb), lcc)
        lv, lvA = sel_terms(th, kap, rows, lw)
        mu = jnp.exp(sel.log_mu_from(lv)); muA = jnp.exp(sel.log_mu_from(lvA))
        return jnp.sum(lse) + n_obs * math.log(T) - mu, (mu, muA)

    def prof(theta):
        L, (mu, muA) = parts(theta)
        return L + mu - n_obs * jnp.log(mu) + n_obs * math.log(n_obs) - n_obs, (mu, muA)

    def sel_diag(theta):
        th, kap = unpack(theta); rows, lw = comb(**th)
        out = sel.diagnostics_from(sel_terms(th, kap, rows, lw)[0], n_obs)
        out.update(neff_flag=bool(out["neff"] < 4 * n_obs), T_obs_years=T)
        return out

    def event_diag(theta):
        th, kap = unpack(theta); rows, lw = comb(**th)
        lc, essc, lb, essb, lcc, essC = channel_terms(th, kap, rows, lw)
        out = dict(cascade=np.asarray(lc), ess_cascade=np.asarray(essc), field=np.asarray(lb), ess_field=np.asarray(essb))
        tot = jnp.logaddexp(lc, lb)
        if lcc is not None:
            out.update(chanC=np.asarray(lcc), ess_C=np.asarray(essC)); tot = jnp.logaddexp(tot, lcc)
        out["total"] = np.asarray(tot)
        return out

    log(f"NATIVE9D build done in {time.time() - t0:.0f}s")
    return dict(prof=prof, pl=pl, M=M, names=names, bounds=bounds, consts=consts, parts=parts, n_obs=n_obs,
                logr0=logr0, nA=nA, comb=comb, pdet=None, sel_diag=sel_diag, event_diag=event_diag,
                sparse=sp, precompute=st, tables=tab, injsel=sel, rows0=rows0, padding=pad, kappa=kappa0,
                cascade_rows=casc, targeted=tt)
