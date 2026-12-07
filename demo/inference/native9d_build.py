"""hier_map_laplace --likelihood native9d: build the 9D B-series objective.

    lnL(theta) = sum_i log sum_j w_j(theta) I_ij + N log T - mu(theta)

I_ij is integrated over z once per build (native9d_population.precompute_log_I), because
draw positions are frozen at a given proposal (spin9d_samplers). mu comes from the
spin-weighted O1-O4b mixture injections (InjectionSelection9D). kappa is fixed (--kappa).
The 259-event cohort is the event list of --native9d-tables.
"""
import math, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

import native9d_population as NP9
import spin9d_samplers as S9

# channel-C magnitude scales: isotropic chi_eff sd = C_CHI_SIG (calibrate_c9_lam, 4e5 draws)
C9_LAM = {"pl": 0.7775804322505128, "gauss": 0.1794440644528265}   # B_c (sd 0.2), B_d (sd 0.1)
_CACHE = {}


def tables(args):
    k = ("tables", args.native9d_tables)
    if k not in _CACHE:
        _CACHE[k] = NP9.EventTables9D(args.native9d_tables)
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
    c = [(NP9.DIR_ISO, NP9.DIR_ISO), (NP9.DIR_FIELD, NP9.DIR_FIELD)]
    if pl.CHANNEL_C == "alignedseed":
        c += [(NP9.DIR_VMF, NP9.DIR_VMF), (NP9.DIR_VMF, NP9.DIR_ISO), (NP9.DIR_ISO, NP9.DIR_VMF)]
    return c


def build(args, model, pl, M, n_seed, n_b, H, log=print):
    t0 = time.time()
    tab = tables(args); n_obs = len(tab.names)
    sel = injsel(args, combos_for(pl))
    T = sel.T_obs_years
    logr0 = float(np.log(n_obs / T / 2.0))
    bounds, consts = H.model_spec(model, logr0)
    names = sorted(bounds)
    ref = H.default_init(model, logr0); ref.update(consts); ref.pop("kappa", None)
    if pl.B9_REF is None:
        pl.B9_REF = {k: float(ref[k]) for k in ("mu_B", "sig_B", "lam_B", "beta_B")}
    for kind in ("pl", "gauss"):
        S9.C9_LAM[kind] = C9_LAM[kind]
    kappa = float(args.kappa)
    comb, nA = S9.make_combined_9d(pl, n_seed, n_b)
    rows0, lw0 = comb(**ref)
    pert = {k: (v * 1.03 if isinstance(v, float) and k not in ("v_esc",) else v) for k, v in ref.items()}
    pert["beta_B"] = float(np.clip(ref["beta_B"] * 0.9 + 0.05, -0.99, 0.99))
    rows1, _ = comb(**pert)
    if not np.array_equal(np.asarray(rows0), np.asarray(rows1)):
        raise SystemExit("native9d: draw positions depend on theta for this model; the per-build z integral "
                         "needs frozen positions (B_d channel C masses are reparametrised)")
    rows0 = np.asarray(rows0)
    pad = np.all(rows0 == S9.BENIGN[None, :], axis=1)
    log(f"NATIVE9D build: {len(rows0)} draws ({pad.sum()} padding), {n_obs} events, nodes {args.native9d_nodes}, "
        f"kappa {kappa}, B9_REF {pl.B9_REF}")
    W = int(getattr(args, "native9d_workers", 8))
    if W > 1:
        logI, st = NP9.precompute_log_I_parallel(args.native9d_tables, tab, rows0, kappa, nodes=args.native9d_nodes,
                                                 workers=W, padding_rows=pad)
    else:
        logI, st = NP9.precompute_log_I(tab, rows0, kappa, nodes=args.native9d_nodes, padding_rows=pad, log=log)
    log(f"NATIVE9D precompute: {st['n_pairs']} pairs, {st['n_points']} points, {st['seconds']:.0f}s "
        f"({st['s_per_point']:.2e} s/point)")
    LI = jnp.asarray(np.where(np.isfinite(logI), logI, NP9._MASKED))
    isA = jnp.arange(rows0.shape[0]) < nA

    def unpack(theta):
        th = {k: theta[i] for i, k in enumerate(names)}
        th.update(consts); th.pop("kappa", None)
        return th

    def parts(theta):
        th = unpack(theta)
        rows, lw = comb(**th)
        lse = logsumexp(lw[None, :] + LI, 1)
        beta = th.get("beta_B", 0.0)
        mu = jnp.exp(sel.log_mu(rows, lw, kappa, beta))
        muA = jnp.exp(sel.log_mu(rows, jnp.where(isA, lw, -jnp.inf), kappa, beta))
        return jnp.sum(lse) + n_obs * math.log(T) - mu, (mu, muA)

    def prof(theta):
        L, (mu, muA) = parts(theta)
        return L + mu - n_obs * jnp.log(mu) + n_obs * math.log(n_obs) - n_obs, (mu, muA)

    def sel_diag(theta):
        th = unpack(theta); rows, lw = comb(**th)
        out = sel.diagnostics(rows, lw, kappa, n_obs, th.get("beta_B", 0.0))
        out.update(neff_flag=bool(out["neff"] < 4 * n_obs), T_obs_years=T)
        return out

    def event_diag(theta):
        th = unpack(theta); rows, lw = comb(**th)
        lse, ess = NP9.event_terms(LI, lw)
        return np.asarray(lse), np.asarray(ess)

    log(f"NATIVE9D build done in {time.time() - t0:.0f}s")
    return dict(prof=prof, pl=pl, M=M, names=names, bounds=bounds, consts=consts, parts=parts, n_obs=n_obs,
                logr0=logr0, nA=nA, comb=comb, pdet=None, sel_diag=sel_diag, event_diag=event_diag,
                logI=logI, precompute=st, tables=tab, injsel=sel, rows0=rows0, padding=pad, kappa=kappa)
