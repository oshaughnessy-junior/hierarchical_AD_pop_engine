"""9D event terms and spin-weighted injection selection for the B-series (native9d path).

Event term. For population draws x_j = (Mc_j, eta_j, s1_j, s2_j) with log weights lw_j,

    I_i = sum_j w_j int dz p(z|kappa) L_i(x_j, z),

with L_i the population9 9D likelihood (native9d_likelihood). As in native4d_population,
z is integrated by Gauss-Legendre nodes in log Mc_det over a per-event window, with
z = Mc_det/Mc_j - 1 and p(z|kappa) the native4d redshift law on (0, 2.5].

Draw positions are frozen per build (spin9d_samplers), so the inner integrals
log I_ij = log int dz p(z|kappa) L_i(x_j, z) do not depend on the hyperparameters at a
fixed kappa. `precompute_log_I` evaluates them once per build; an lnL evaluation is then
sum_i logsumexp_j (lw_j + log I_ij). Pairs that cannot contribute (draw outside the
event's chirp-mass, mass-ratio or spin-cap range, or a padding row) are skipped.

Selection. `InjectionSelection9D` uses the GWTC-5 O1-O4b mixture injections (polar spins,
mixture weights; found = semianalytic SNR > 10 or min FAR < 1/yr). The population density
at an injection is a cloud-in-cell estimate in (ln m1, ln m2, a1, a2) from the draws,
times an analytic tilt density per direction law (spin9d_samplers codes), times uniform
azimuths.
"""
import json, math, os, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

import native9d_likelihood as N9
from native4d_population import log_pz, log_norm_pz, ZMAX_POP, _MASKED

jax.config.update("jax_enable_x64", True)

NS_SYSTEMS = ("GW170817", "GW190425", "GW200105_162426", "GW200115_042309", "GW230529_181500")
EXTRA_EXCLUDED = ("GW190426_152155", "GW190814", "GW190917_114630")


def cohort_259(all_events):
    """CIT expanded BBH cohort: the 267 population events minus 5 NS systems and 3 others."""
    out = sorted(e for e in all_events if e not in NS_SYSTEMS + EXTRA_EXCLUDED)
    if len(all_events) == 267 and len(out) != 259:
        raise ValueError("cohort size %d" % len(out))
    return out


# ---- event tables --------------------------------------------------------------
def _signature(P):
    return (len(P["logc"]), P["rf_feat"].shape[0], P["rf_feat"].shape[1], P["h_lr"].shape, P["s_coef"].shape,
            len(P["g_ldl"]))


def build_event_tables(models_dir, points_dir, events, out_npz, margin=0.25):
    """Pack each event's restored model (from gen_parity_points.py) and its log Mc_det window.
    Window: [q_0.0005, q_0.9995] of Mc_det over 1000 supported fit-proposal draws, widened by
    `margin` x the log span on each side and clipped to the fit's Mc_det bounds."""
    packed, lo, hi = [], [], []
    for ev in events:
        rec = json.load(open(os.path.join(models_dir, ev + ".json")))
        P = N9.pack_model(rec["model"], rec["contract"])
        x = np.load(os.path.join(points_dir, ev + ".npy"))[8:1008]
        lm = np.log(x[:, 0] * (1 + x[:, 8]))
        a, b = np.quantile(lm, [0.0005, 0.9995]); w = b - a
        a, b = a - margin * w, b + margin * w
        bd = rec["model"]["bounds"]
        if bd.get("mc_det_min"):
            a = max(a, math.log(bd["mc_det_min"]))
        if bd.get("mc_det_max"):
            b = min(b, math.log(bd["mc_det_max"]))
        packed.append(P); lo.append(a); hi.append(b)
    sigs = sorted({_signature(P) for P in packed})
    group = np.array([sigs.index(_signature(P)) for P in packed])
    arrays = dict(names=np.array(events), group=group, lmcd_lo=np.array(lo), lmcd_hi=np.array(hi))
    for g in range(len(sigs)):
        idx = np.flatnonzero(group == g)
        st = N9.stack_models([packed[i] for i in idx])
        for k, v in st.items():
            arrays["g%d__%s" % (g, k)] = np.asarray(v)
    np.savez(out_npz, **arrays)
    return out_npz


class EventTables9D:
    def __init__(self, npz, events=None):
        z = np.load(npz, allow_pickle=True)
        names = [str(n) for n in z["names"]]
        group = z["group"]
        self.groups = []
        for g in range(int(group.max()) + 1):
            keys = [k for k in z.files if k.startswith("g%d__" % g)]
            self.groups.append({k.split("__", 1)[1]: z[k] for k in keys})
        local = np.zeros(len(names), int)
        for g in range(len(self.groups)):
            idx = np.flatnonzero(group == g); local[idx] = np.arange(len(idx))
        keep = range(len(names)) if events is None else [names.index(e) for e in events]
        self.names = [names[i] for i in keep]
        self.group = np.array([group[i] for i in keep]); self.local = np.array([local[i] for i in keep])
        self.lo = np.array([z["lmcd_lo"][i] for i in keep]); self.hi = np.array([z["lmcd_hi"][i] for i in keep])

    def params(self, i):
        G = self.groups[self.group[i]]
        return {k: v[self.local[i]] for k, v in G.items()}


# ---- inner integrals -------------------------------------------------------------
def rows_to_x(rows):
    m1, m2 = rows[:, 0], rows[:, 1]
    mt = m1 + m2; eta = m1 * m2 / mt ** 2
    return np.column_stack([mt * eta ** 0.6, eta, rows[:, 2:8]])


_EVAL = {}


def _evaluator(chunk):
    if chunk not in _EVAL:
        def f(x, P):
            return N9.log_likelihood(x, P)
        _EVAL[chunk] = jax.jit(f)
    return _EVAL[chunk]


def precompute_log_I(tables, rows, kappa, nodes=16, chunk=16384, events=None, log=None, padding_rows=None,
                     windows=None):
    """log I_ij (E, N): log int dz p(z|kappa) L_i(x_j, z), -inf where the pair cannot contribute.
    rows: numpy (N, >=8) draws. Returns (logI, stats)."""
    rows = np.asarray(rows); N = len(rows)
    x = rows_to_x(rows); mc = x[:, 0]
    q = rows[:, 1] / rows[:, 0]
    a1 = np.linalg.norm(rows[:, 2:5], axis=1); a2 = np.linalg.norm(rows[:, 5:8], axis=1)
    pad = np.zeros(N, bool) if padding_rows is None else np.asarray(padding_rows)
    gx, gw = np.polynomial.legendre.leggauss(nodes)
    lnorm = float(log_norm_pz(kappa))
    ev_idx = range(len(tables.names)) if events is None else events
    logI = np.full((len(tables.names), N), -np.inf)
    n_pairs = n_pts = 0; t0 = time.time()
    f = _evaluator(chunk)
    for i in ev_idx:
        P = tables.params(i); Pj = N9.as_jax(P)
        lo, hi = (tables.lo[i], tables.hi[i]) if windows is None else (windows[0][i], windows[1][i])
        t = (lo + hi) / 2 + (hi - lo) / 2 * gx; lwt = np.log((hi - lo) / 2 * gw)
        cand = (~pad & (mc * (1 + ZMAX_POP) >= math.exp(lo)) & (mc <= math.exp(hi))
                & (q >= P["q_min"]) & (q <= P["q_max"]) & (a1 < P["caps"][0]) & (a2 < P["caps"][1]))
        J = np.flatnonzero(cand)
        if len(J) == 0:
            continue
        z = np.exp(t)[None, :] / mc[J, None] - 1.0                     # (n, K)
        ok = (z > 0) & (z <= ZMAX_POP)
        jj, kk = np.nonzero(ok)
        pts = np.concatenate([x[J[jj]], z[jj, kk][:, None]], 1)
        base = lwt[kk] + t[kk] - np.log(mc[J[jj]]) + np.asarray(log_pz(jnp.asarray(z[jj, kk]), kappa, lnorm))
        ll = np.empty(len(pts))
        for s in range(0, len(pts), chunk):
            blk = pts[s:s + chunk]; n = len(blk)
            if n < chunk:
                blk = np.concatenate([blk, np.tile(P["x_safe"], (chunk - n, 1))])
            ll[s:s + n] = np.asarray(f(jnp.asarray(blk), Pj))[:n]
        a = base + ll
        # logsumexp over nodes per candidate draw
        out = np.full(len(J), -np.inf)
        order = np.argsort(jj, kind="stable"); jj_s, a_s = jj[order], a[order]
        starts = np.flatnonzero(np.r_[True, jj_s[1:] != jj_s[:-1]])
        mx = np.maximum.reduceat(a_s, starts)
        fin = np.isfinite(mx)
        sm = np.add.reduceat(np.exp(a_s - np.repeat(np.where(fin, mx, 0.0), np.diff(np.r_[starts, len(a_s)]))), starts)
        vals = np.where(fin, mx + np.log(sm), -np.inf)
        out[jj_s[starts]] = vals
        logI[i, J] = out
        n_pairs += len(J); n_pts += len(pts)
        if log is not None and (i % 25 == 0):
            log("  precompute event %d/%d %s: %d draws, %d points, %.0fs" % (
                i, len(tables.names), tables.names[i], len(J), len(pts), time.time() - t0))
    return logI, dict(n_pairs=n_pairs, n_points=n_pts, seconds=time.time() - t0, nodes=nodes,
                      s_per_point=(time.time() - t0) / max(n_pts, 1))


def jitter_masses(V, sigma, rng):
    """multiply each component mass by exp(sigma * N(0, 1)) and keep m1 >= m2 (spins follow
    their bodies). sigma = h/sqrt(6) matches the variance of the selection CIC tent in ln m."""
    m1 = V[:, 0] * np.exp(sigma * rng.standard_normal(len(V)))
    m2 = V[:, 1] * np.exp(sigma * rng.standard_normal(len(V)))
    sw = m2 > m1
    V[:, 0], V[:, 1] = np.where(sw, m2, m1), np.where(sw, m1, m2)
    s1, s2 = V[:, 2:5].copy(), V[:, 5:8].copy()
    V[sw, 2:5], V[sw, 5:8] = s2[sw], s1[sw]
    for a, b in ((8, 9), (10, 11)):
        if V.shape[1] > b:
            ca, cb = V[:, a].copy(), V[:, b].copy()
            V[sw, a], V[sw, b] = cb[sw], ca[sw]
    return V


def expand_orientations(rows, K, keep, seed=777, kappa_vmf=50.0, jitter=0.0):
    """K copies of each row in `keep` with fresh spin directions from the row's direction law
    (code 0 isotropic, 2 vMF about L; magnitudes and masses kept). Returns (virtual rows, group)
    where group maps each virtual row to its original row. The observed spin directions of a
    cascade merger are independent of its weight, so averaging I_ij over them is exact."""
    idx = np.flatnonzero(keep)
    rng = np.random.default_rng(seed)
    V = np.repeat(rows[idx], K, axis=0); grp = np.repeat(idx, K)
    for k, (a_cols, code_col) in enumerate((((2, 3, 4), 8), ((5, 6, 7), 9))):
        a = np.linalg.norm(V[:, list(a_cols)], axis=1)
        u = rng.random(len(V)); code = V[:, code_col]
        c_iso = 2 * u - 1
        c_vmf = 1 + np.log(u + (1 - u) * np.exp(-2 * kappa_vmf)) / kappa_vmf
        c = np.where(code == 2, c_vmf, c_iso)
        phi = 2 * np.pi * rng.random(len(V)); st = np.sqrt(np.clip(1 - c * c, 0, 1))
        V[:, a_cols[0]] = a * st * np.cos(phi); V[:, a_cols[1]] = a * st * np.sin(phi); V[:, a_cols[2]] = a * c
    if jitter > 0:
        V = jitter_masses(V, jitter, rng)
    return V, grp


def expand_natal(rows, K, keep, spin, seed=778, kappa_vmf=50.0, natal_rows=None, jitter=0.0):
    """As expand_orientations, and also integrate first-generation spin magnitudes over the natal
    law truncnorm(0, spin) on [0, 1] (defensive proposal 0.5 natal + 0.5 uniform, weights returned).
    Exact when the cascade proposal equals the target (w = 1): a record's weight does not depend on
    its own components' spins, so their observed magnitudes are independent natal draws."""
    from scipy.stats import truncnorm
    V, grp = expand_orientations(rows, K, keep, seed=seed, kappa_vmf=kappa_vmf, jitter=jitter)
    rng = np.random.default_rng(seed + 1)
    nat = truncnorm(0.0, 1.0 / spin, loc=0.0, scale=spin)
    logw = np.zeros(len(V))
    elig = np.ones(len(V), bool) if natal_rows is None else np.asarray(natal_rows)[grp]
    for a_cols, g_col in (((2, 3, 4), 10), ((5, 6, 7), 11)):
        g1 = (V[:, g_col] == 1) & elig
        n = int(g1.sum())
        if n == 0:
            continue
        pick = rng.random(n) < 0.5
        a_new = np.where(pick, nat.rvs(size=n, random_state=rng), rng.random(n))
        a_new = np.clip(a_new, 1e-6, 1.0)
        logw[g1] += nat.logpdf(a_new) - np.log(0.5 * nat.pdf(a_new) + 0.5)
        cols = list(a_cols)
        a_old = np.linalg.norm(V[g1][:, cols], axis=1)
        V[np.ix_(np.flatnonzero(g1), cols)] *= (a_new / np.maximum(a_old, 1e-300))[:, None]
    return V, grp, logw


def _blocks(f, pts, Pj, safe, chunk):
    """f over rows in fixed-size padded blocks (one compiled shape)."""
    ll = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        blk = pts[s:s + chunk]; n = len(blk)
        if n < chunk:
            blk = np.concatenate([blk, np.tile(safe, (chunk - n, 1))])
        ll[s:s + n] = np.asarray(f(jnp.asarray(blk), Pj))[:n]
    return ll


def precompute_sparse(tables, rows, kappa0, nodes=32, chunk=16384, events=None, padding_rows=None,
                      windows=None, prune=40.0, group=None, n_virtual=1, row_logw=None):
    """As precompute_log_I, but keep the per-node integrand so kappa can vary afterwards:
    returns pair_i, pair_j (pairs with a finite integral), node_pair (index into pairs),
    base (log integrand at kappa0, including log p(z|kappa0)) and l1pz = log(1 + z).
    Nodes more than `prune` below their pair's maximum are dropped (kappa in [-1, 7]
    changes node log weights relative to each other by at most 8 log 3.5 = 10)."""
    rows = np.asarray(rows); N = len(rows)
    x = rows_to_x(rows); mc = x[:, 0]
    q = rows[:, 1] / rows[:, 0]
    a1 = np.linalg.norm(rows[:, 2:5], axis=1); a2 = np.linalg.norm(rows[:, 5:8], axis=1)
    pad = np.zeros(N, bool) if padding_rows is None else np.asarray(padding_rows)
    gx, gw = np.polynomial.legendre.leggauss(nodes)
    lnorm = float(log_norm_pz(kappa0))
    ev_idx = range(len(tables.names)) if events is None else events
    PI, PJ, NP_, BASE, L1 = [], [], [], [], []
    npairs = 0; n_pts = 0; t0 = time.time()
    f = _evaluator(chunk)
    for i in ev_idx:
        P = tables.params(i); Pj = N9.as_jax(P)
        lo, hi = (tables.lo[i], tables.hi[i]) if windows is None else (windows[0][i], windows[1][i])
        t = (lo + hi) / 2 + (hi - lo) / 2 * gx; lwt = np.log((hi - lo) / 2 * gw)
        cand = (~pad & (mc * (1 + ZMAX_POP) >= math.exp(lo)) & (mc <= math.exp(hi))
                & (q >= P["q_min"]) & (q <= P["q_max"]) & (a1 < P["caps"][0]) & (a2 < P["caps"][1]))
        J = np.flatnonzero(cand)
        if len(J) == 0:
            continue
        z = np.exp(t)[None, :] / mc[J, None] - 1.0
        ok = (z > 0) & (z <= ZMAX_POP)
        jj, kk = np.nonzero(ok)
        pts = np.concatenate([x[J[jj]], z[jj, kk][:, None]], 1)
        base = lwt[kk] + t[kk] - np.log(mc[J[jj]]) + np.asarray(log_pz(jnp.asarray(z[jj, kk]), kappa0, lnorm))
        if row_logw is not None:
            base = base + row_logw[J[jj]]
        cut = float(os.environ.get("NATIVE9D_CUT", 0))
        if cut and "cart" not in P:       # tree tilt only where the smooth part is within cut of the event maximum
            pre = base + _blocks(_EVAL.setdefault("smooth", jax.jit(N9.log_smooth)), pts, Pj, P["x_safe"], chunk)
            hot = np.flatnonzero(pre > pre.max() - cut); ll = np.full(len(pts), -np.inf)
            ll[hot] = _blocks(f, pts[hot], Pj, P["x_safe"], chunk)
        else:
            ll = _blocks(f, pts, Pj, P["x_safe"], chunk)
        a = base + ll
        n_pts += len(pts)
        fin = np.isfinite(a) & (a > -1e9)
        if not fin.any():
            continue
        jj, kk, a, zz = jj[fin], kk[fin], a[fin], z[jj[fin], kk[fin]]
        mx = np.full(len(J), -np.inf); np.maximum.at(mx, jj, a)
        keep = a >= mx[jj] - prune
        jj, a, zz = jj[keep], a[keep], zz[keep]
        orig = J[jj] if group is None else group[J[jj]]
        uj, inv = np.unique(orig, return_inverse=True)
        PI.append(np.full(len(uj), i, np.int32)); PJ.append(uj.astype(np.int32))
        NP_.append((inv + npairs).astype(np.int32)); BASE.append(a - math.log(n_virtual)); L1.append(np.log1p(zz))
        npairs += len(uj)
    cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
    return dict(pair_i=cat(PI, np.int32), pair_j=cat(PJ, np.int32), node_pair=cat(NP_, np.int32),
                base=cat(BASE, float), l1pz=cat(L1, float), kappa0=float(kappa0)), \
        dict(n_pairs=npairs, n_points=n_pts, n_kept=int(sum(len(b) for b in BASE)), seconds=time.time() - t0,
             nodes=nodes)


def _worker_run_sparse(task):
    task = tuple(task)
    if len(task) == 7:                      # callers from before the orientation option
        task = task + (None, 1)
    if len(task) == 9:
        task = task + (None,)
    events, rows, kappa, nodes, chunk, pad, windows, group, nv, rlw = task
    return precompute_sparse(_WORKER["tables"], rows, kappa, nodes=nodes, chunk=chunk, events=events,
                             padding_rows=pad, windows=windows, group=group, n_virtual=nv, row_logw=rlw)


def precompute_sparse_parallel(npz, tables, rows, kappa0, nodes=32, chunk=8192, workers=8, padding_rows=None,
                               events=None, windows=None, group=None, n_virtual=1, row_logw=None):
    import multiprocessing as mp
    rows = np.asarray(rows)
    order = np.argsort(-(tables.hi - tables.lo))
    if events is not None:
        order = np.array([i for i in order if i in set(events)])
    tasks = [(sorted(order[w::workers].tolist()), rows, kappa0, nodes, chunk, padding_rows, windows, group, n_virtual,
              row_logw) for w in range(workers)]
    tasks = [t for t in tasks if t[0]]
    old = os.environ.get("XLA_FLAGS")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    t0 = time.time()
    try:
        with mp.get_context("spawn").Pool(len(tasks), initializer=_worker_init, initargs=(npz,)) as pool:
            res = pool.map(_worker_run_sparse, tasks, chunksize=1)
    finally:
        os.environ.pop("XLA_FLAGS", None) if old is None else os.environ.__setitem__("XLA_FLAGS", old)
    out = {k: [] for k in ("pair_i", "pair_j", "node_pair", "base", "l1pz")}
    off = 0; st = dict(n_pairs=0, n_points=0, n_kept=0)
    for sp, s in res:
        for k in ("pair_i", "pair_j", "base", "l1pz"):
            out[k].append(sp[k])
        out["node_pair"].append(sp["node_pair"] + off); off += len(sp["pair_i"])
        for k in st:
            st[k] += s[k]
    sp = {k: np.concatenate(v) for k, v in out.items()}; sp["kappa0"] = float(kappa0)
    st.update(seconds=time.time() - t0, nodes=nodes, workers=len(tasks))
    st["s_per_point"] = st["seconds"] / max(st["n_points"], 1)
    return sp, st


class SparseCascadeTerms:
    """log I_ij(kappa) for cascade draws from precompute_sparse output; dense (E, N) on demand."""

    def __init__(self, sp, E, N):
        self.pi, self.pj = jnp.asarray(sp["pair_i"]), jnp.asarray(sp["pair_j"])
        self.np_ = jnp.asarray(sp["node_pair"]); self.base = jnp.asarray(sp["base"])
        self.l1 = jnp.asarray(sp["l1pz"]); self.k0 = sp["kappa0"]; self.P = int(len(sp["pair_i"]))
        self.E, self.N = E, N
        self.ln0 = float(log_norm_pz(self.k0))

    def dense(self, kappa):
        lp = self.base + (kappa - self.k0) * self.l1
        m = jax.lax.stop_gradient(jax.ops.segment_max(lp, self.np_, num_segments=self.P))
        s = jax.ops.segment_sum(jnp.exp(lp - m[self.np_]), self.np_, num_segments=self.P)
        lI = m + jnp.log(s) - (log_norm_pz(kappa) - self.ln0)
        return jnp.full((self.E, self.N), _MASKED).at[self.pi, self.pj].set(lI)


_WORKER = {}


def _worker_init(npz):
    _WORKER["tables"] = EventTables9D(npz)


def _worker_run(task):
    events, rows, kappa, nodes, chunk, pad, windows = task
    logI, st = precompute_log_I(_WORKER["tables"], rows, kappa, nodes=nodes, chunk=chunk, events=events,
                                padding_rows=pad, windows=windows)
    return events, logI[events], st


def precompute_log_I_parallel(npz, tables, rows, kappa, nodes=16, chunk=8192, workers=8, padding_rows=None,
                              log=None, events=None, windows=None):
    """precompute_log_I over `workers` single-threaded processes (events split round-robin by cost)."""
    import multiprocessing as mp
    rows = np.asarray(rows); N = len(rows)
    order = np.argsort(-(tables.hi - tables.lo))            # wide windows first
    if events is not None:
        order = np.array([i for i in order if i in set(events)])
    tasks = [(sorted(order[w::workers].tolist()), rows, kappa, nodes, chunk, padding_rows, windows)
             for w in range(workers)]
    tasks = [t for t in tasks if t[0]]
    old = os.environ.get("XLA_FLAGS")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    t0 = time.time()
    try:
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(npz,)) as pool:
            res = pool.map(_worker_run, tasks, chunksize=1)
    finally:
        if old is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = old
    logI = np.full((len(tables.names), N), -np.inf)
    n_pairs = n_pts = 0
    for ev, part, st in res:
        logI[ev] = part; n_pairs += st["n_pairs"]; n_pts += st["n_points"]
    dt = time.time() - t0
    return logI, dict(n_pairs=n_pairs, n_points=n_pts, seconds=dt, nodes=nodes, workers=workers,
                      s_per_point=dt / max(n_pts, 1))


def event_terms(logI, log_w):
    """log I_i and per-event draw ESS for weights log_w (jax)."""
    a = log_w[None, :] + jnp.where(jnp.isfinite(logI), logI, _MASKED)
    lse = logsumexp(a, 1)
    ess = jnp.exp(2 * lse - logsumexp(2 * a, 1))
    return lse, ess


# ---- selection ---------------------------------------------------------------------
MIX_FILE = "gwtc5_mixture-semi_o1_o2-real_o3_o4a_o4b-polar_spins_20260410130052UTC-clipped.hdf"
LNPDRAW = ("lnpdraw_mass1_source_mass2_source_redshift_spin1_magnitude_spin1_polar_angle_"
           "spin1_azimuthal_angle_spin2_magnitude_spin2_polar_angle_spin2_azimuthal_angle")


def extract_found_injections(hdf, out_npz, snr_thr=10.0, far_thr=1.0, rows_per_chunk=200000):
    """Found O1-O4b mixture injections (Essick recipe) with masses, z, polar spins, weights."""
    import h5py
    with h5py.File(hdf, "r") as f:
        A = dict(f.attrs.items()); d = f["events"]; n = d.shape[0]
        searches = [s.decode() if isinstance(s, bytes) else str(s) for s in A["searches"]]
        keep = {k: [] for k in ("m1", "m2", "z", "a1", "a2", "t1", "t2", "weights", "lnpdraw")}
        for s in range(0, n, rows_per_chunk):
            r = d[s:s + rows_per_chunk]
            far = np.min(np.stack([r[k + "_far"] for k in searches]), 0)
            found = (r["semianalytic_observed_phase_maximized_snr_net"] > snr_thr) | (far < far_thr)
            r = r[found]
            for k, col in (("m1", "mass1_source"), ("m2", "mass2_source"), ("z", "redshift"),
                           ("a1", "spin1_magnitude"), ("a2", "spin2_magnitude"),
                           ("t1", "spin1_polar_angle"), ("t2", "spin2_polar_angle"),
                           ("weights", "weights"), ("lnpdraw", LNPDRAW)):
                keep[k].append(np.asarray(r[col], float))
        out = {k: np.concatenate(v) for k, v in keep.items()}
    np.savez(out_npz, total_generated=float(A["total_generated"]),
             total_analysis_time=float(A["total_analysis_time"]), n_events=n,
             searches=np.array(searches), snr_thr=snr_thr, far_thr=far_thr, **out)
    return out_npz


DIR_ISO, DIR_FIELD, DIR_VMF = 0, 1, 2


class InjectionSelection9D:
    """mu = (T/N_gen) sum_found weights_i rho(m1, m2, a1, a2, c1, c2 | theta) p(z|kappa)
    / p_draw(m1, m2, z, a1, t1, phi1, a2, t2, phi2), with population azimuths uniform and
    p(t) = p(cos t) sin t. rho per direction-law group is a CIC deposit of the draws in
    (ln m1, ln m2, a1, a2) times the group's analytic tilt density."""

    def __init__(self, npz, combos, kappa_vmf=50.0, lnm_lo=math.log(2.0), lnm_hi=math.log(600.0),
                 n_m=100, n_a=11):
        d = np.load(npz)
        self.T_obs_years = float(d["total_analysis_time"]) / (365.25 * 86400.0)
        self.NG = float(d["total_generated"])
        m1, m2 = np.asarray(d["m1"]), np.asarray(d["m2"])
        big, small = np.maximum(m1, m2), np.minimum(m1, m2)
        swap = m2 > m1
        a1 = np.where(swap, d["a2"], d["a1"]); a2 = np.where(swap, d["a1"], d["a2"])
        t1 = np.where(swap, d["t2"], d["t1"]); t2 = np.where(swap, d["t1"], d["t2"])
        self.c1, self.c2 = jnp.asarray(np.cos(t1)), jnp.asarray(np.cos(t2))
        self.m1, self.m2 = jnp.asarray(big), jnp.asarray(small)
        self.a1, self.a2 = jnp.asarray(a1), jnp.asarray(a2)
        self.z = jnp.asarray(d["z"]); self.n_inj = len(m1)
        self.base = jnp.asarray(np.log(d["weights"]) - d["lnpdraw"] - np.log(big) - np.log(small)
                                + np.log(np.sin(t1)) + np.log(np.sin(t2)) - 2 * math.log(2 * math.pi))
        self.lo, self.hm, self.n_m = lnm_lo, (lnm_hi - lnm_lo) / (n_m - 1), n_m
        self.ha, self.n_a = 1.0 / (n_a - 1), n_a
        self.combos = [tuple(c) for c in combos]; self.kvmf = float(kappa_vmf)
        self._idx, self._frac = self._coords(np.log(big), np.log(small), a1, a2)

    def _u(self, l1, l2, a1, a2, xp=np):
        um = lambda l: xp.clip((l - self.lo) / self.hm, 0, self.n_m - 1 - 1e-9)
        ua = lambda a: xp.clip(a / self.ha, 0, self.n_a - 1 - 1e-9)
        return um(l1), um(l2), ua(a1), ua(a2)

    def _coords(self, l1, l2, a1, a2):
        us = self._u(l1, l2, a1, a2)
        idx = tuple(jnp.asarray(np.floor(u).astype(np.int32)) for u in us)
        frac = tuple(jnp.asarray(u - np.floor(u)) for u in us)
        return idx, frac

    def _deposit(self, rows, w):
        l1, l2 = jnp.log(rows[:, 0]), jnp.log(rows[:, 1])
        a1 = jnp.linalg.norm(rows[:, 2:5], axis=1); a2 = jnp.linalg.norm(rows[:, 5:8], axis=1)
        us = self._u(l1, l2, a1, a2, jnp)
        idx = [jnp.floor(u).astype(jnp.int32) for u in us]; fr = [u - jnp.floor(u) for u in us]
        G = jnp.zeros((self.n_m, self.n_m, self.n_a, self.n_a))
        for b in range(16):
            bits = [(b >> k) & 1 for k in range(4)]
            ww = w
            for k in range(4):
                ww = ww * (fr[k] if bits[k] else 1 - fr[k])
            G = G.at[idx[0] + bits[0], idx[1] + bits[1], idx[2] + bits[2], idx[3] + bits[3]].add(ww)
        return G / (self.hm ** 2 * self.ha ** 2)

    def _interp(self, G):
        idx, fr = self._idx, self._frac
        v = 0.0
        for b in range(16):
            bits = [(b >> k) & 1 for k in range(4)]
            ww = 1.0
            for k in range(4):
                ww = ww * (fr[k] if bits[k] else 1 - fr[k])
            v = v + ww * G[idx[0] + bits[0], idx[1] + bits[1], idx[2] + bits[2], idx[3] + bits[3]]
        return v

    def _log_dir(self, code, c, beta):
        if code == DIR_ISO:
            return jnp.full_like(c, -math.log(2.0))
        if code == DIR_FIELD:
            return jnp.log1p(beta * c) - math.log(2.0)
        k = self.kvmf
        return math.log(k) + k * (c - 1.0) - math.log(-math.expm1(-2 * k))

    def log_v(self, rows, log_w, kappa, beta=0.0):
        w = jnp.exp(log_w)
        d1, d2 = rows[:, 8], rows[:, 9]
        terms = []
        for c1, c2 in self.combos:
            sel = ((d1 == c1) & (d2 == c2)).astype(w.dtype)
            # checkpointed: the reverse pass otherwise stores 16 corner products per combo at 1.6e6 injections
            rho = jax.checkpoint(lambda ws: self._interp(self._deposit(rows, ws)))(w * sel)
            terms.append(jnp.log(jnp.maximum(rho, 1e-300)) + self._log_dir(c1, self.c1, beta)
                         + self._log_dir(c2, self.c2, beta))
        return logsumexp(jnp.stack(terms), 0) + log_pz(self.z, kappa) + self.base

    # ---- analytic channels: exact population density at the injections (no draw noise) ----
    def _spin_terms(self, S9, slope, log_pc1, log_pc2):
        return (S9.log_p_mag_slope(self.a1, slope) + S9.log_p_mag_slope(self.a2, slope) + log_pc1 + log_pc2)

    def log_v_field(self, pl, S9, th, kappa, mix=False):
        """per-injection log weight of field B (or Bmix) at rate exp(log_R_B); base holds
        -log m1 - log m2 for the CIC path, so log m1 + log m2 is added back."""
        if mix:
            from native9d_targeted import TargetedTerms
            lpm = TargetedTerms._log_p_mix(pl, th, self.m1) + TargetedTerms._log_p_mix(pl, th, self.m2)
        else:
            lpm = (pl._tn_logpdf_trunc(self.m1, th["mu_B"], th["sig_B"], S9.FIELD_MLO, S9.FIELD_MHI)
                   + pl._tn_logpdf_trunc(self.m2, th["mu_B"], th["sig_B"], S9.FIELD_MLO, S9.FIELD_MHI))
        d = th["dipole_B"]
        sp = self._spin_terms(S9, th["slope_B"], jnp.log1p(d * self.c1) - math.log(2.0),
                              jnp.log1p(d * self.c2) - math.log(2.0))
        out = (th["log_R_B"] + math.log(2.0) + lpm + sp + jnp.log(self.m1) + jnp.log(self.m2)
               + log_pz(self.z, kappa) + self.base)
        return jnp.where(jnp.isfinite(out), out, -1e30)

    def log_v_c(self, pl, S9, th, kappa):
        """per-injection log weight of the analytic channel C (pl or gauss) at rate exp(log_R_C)."""
        from jax.scipy.stats import beta as _jbeta
        m1, m2 = self.m1, self.m2
        if pl.CHANNEL_C == "pl":
            a1 = 1.0 - pl.C_ALPHA
            lp1 = (math.log(abs(a1)) - pl.C_ALPHA * jnp.log(m1) - math.log(abs(pl.C_MHI ** a1 - pl.C_MLO ** a1)))
            lp1 = jnp.where((m1 >= pl.C_MLO) & (m1 <= pl.C_MHI), lp1, -jnp.inf)
        else:
            lo, hi = S9.c_mass_bounds(pl)
            lp1 = pl._tn_logpdf_trunc(m1, th["mu_C"], th["sig_C"], lo, hi)
        lpm = lp1 + _jbeta.logpdf(m2 / m1, pl.C_QA, pl.C_QB) - jnp.log(m1)
        sp = self._spin_terms(S9, S9.C9_SLOPE[pl.CHANNEL_C], -math.log(2.0), -math.log(2.0))
        out = th["log_R_C"] + lpm + sp + jnp.log(m1) + jnp.log(m2) + log_pz(self.z, kappa) + self.base
        return jnp.where(jnp.isfinite(out), out, -1e30)

    def log_mu_from(self, lv):
        return math.log(self.T_obs_years / self.NG) + logsumexp(lv)

    def diagnostics_from(self, lv, n_obs):
        c = self.T_obs_years / self.NG
        s1 = jnp.exp(logsumexp(lv)); s2 = jnp.exp(logsumexp(2 * lv))
        mu = c * s1; var = c * c * s2 - mu * mu / self.NG
        return dict(mu=float(mu), neff=float(s1 * s1 / s2), sd_mu=float(jnp.sqrt(jnp.maximum(var, 0.0))),
                    mc_var_lnL=float(n_obs ** 2 * var / mu ** 2), n_found=self.n_inj)

    def log_mu(self, rows, log_w, kappa, beta=0.0):
        return math.log(self.T_obs_years / self.NG) + logsumexp(self.log_v(rows, log_w, kappa, beta))

    def diagnostics(self, rows, log_w, kappa, n_obs, beta=0.0):
        lv = self.log_v(rows, log_w, kappa, beta); c = self.T_obs_years / self.NG
        s1 = jnp.exp(logsumexp(lv)); s2 = jnp.exp(logsumexp(2 * lv))
        mu = c * s1; var = c * c * s2 - mu * mu / self.NG
        return dict(mu=float(mu), neff=float(s1 * s1 / s2), sd_mu=float(jnp.sqrt(jnp.maximum(var, 0.0))),
                    mc_var_lnL=float(n_obs ** 2 * var / mu ** 2), n_found=self.n_inj)
