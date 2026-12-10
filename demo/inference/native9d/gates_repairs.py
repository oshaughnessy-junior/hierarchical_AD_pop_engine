"""Gates for repaired event tables.   gates_repairs.py --old NPZ NPZ --new NPZ NPZ --repairs JSON --out JSON [--parity-dir DIR --reference JSON]

R1 unaffected events: tables, windows and targeted draws bitwise equal, and (with --parity-dir) log L equal on
   the archived parity rows and within round-off of the upstream reference values.
R2 distance: change of log L at fixed detector-frame masses and spins along z against an independent prior
   ratio (adaptive quadrature of 1/E, no shared code), and the z = 1 versus 0.2 contrast of the ratio.
R3 support: -inf outside the interval, unchanged inside, at rows straddling both ends.
R4 targeted draws: stored log L - log q against a direct evaluation with the new tables.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import numpy as np
from scipy.integrate import quad
import jax, jax.numpy as jnp
import native9d_likelihood as N9, native9d_population as NP9, native9d_targeted as NT

H0, OM, C = 67.9, 0.3065, 299792.458


def log_ratio(z):
    """log [dL^2 ddL/dz] - log [dVc/dz/(1+z)]: the repair's change of log L up to a constant."""
    E = lambda u: np.sqrt(OM * (1 + u) ** 3 + 1 - OM)
    dc = C / H0 * quad(lambda u: 1 / E(u), 0, z, epsabs=0, epsrel=1e-13)[0]
    ddl = dc + (1 + z) * C / H0 / E(z)
    return np.log(((1 + z) * dc) ** 2 * ddl) - np.log(dc ** 2 * C / H0 / E(z) / (1 + z))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--old", nargs=2); ap.add_argument("--new", nargs=2); ap.add_argument("--repairs")
    ap.add_argument("--parity-dir"); ap.add_argument("--reference"); ap.add_argument("--out"); a = ap.parse_args()
    A, B = NP9.EventTables9D(a.old[0]), NP9.EventTables9D(a.new[0]); DA, DB = (np.load(p[1], allow_pickle=True) for p in (a.old, a.new))
    DA, DB = {k: DA[k] for k in DA.files}, {k: DB[k] for k in DB.files}
    R = json.load(open(a.repairs)); names = A.names; assert names == B.names and list(DA["names"]) == list(DB["names"]) == names
    hit = set(R["distance"]) | set(R["support"]) | set(R["cartesian"]); f = jax.jit(N9.log_likelihood); out = {}
    ref = json.load(open(a.reference)) if a.reference else None
    bad = []; dmax = 0.0; rmax = 0.0; n = 0
    for i, e in enumerate(names):
        if e in hit: continue
        p, q = A.params(i), B.params(i)
        ok = set(p) == set(q) and all(np.array_equal(p[k], q[k]) for k in p) and A.lo[i] == B.lo[i] and A.hi[i] == B.hi[i]
        ok &= all(np.array_equal(DA[k][i], DB[k][i], equal_nan=True) for k in DA if k != "names")
        if not ok: bad.append(e)
        n += 1
        if ref is not None:
            x = np.load(os.path.join(a.parity_dir, e + ".npy")); u, v = (np.asarray(f(jnp.asarray(x), N9.as_jax(P))) for P in (p, q))
            r = np.array([-np.inf if t is None else t for t in ref[e]]); s = np.isfinite(r)
            if not np.array_equal(u, v) or not np.array_equal(np.isfinite(v), s): bad.append(e + ":lnL")
            rmax = max(rmax, np.max(np.abs(v[s] - r[s]) / np.maximum(1, np.abs(r[s]))))
    out["R1"] = dict(events=n, different=bad, max_rel_vs_reference=rmax)
    worst = {}
    for e in R["distance"]:
        i = names.index(e); p, q = (N9.as_jax(T.params(i)) for T in (A, B)); x0 = np.asarray(q["x_safe"]); md = x0[0] * (1 + x0[8])
        zz = np.geomspace(max(0.02, 1.01 * float(q["z_min"])), .99 * float(q["z_max"]), 9); X = np.tile(x0, (9, 1)); X[:, 8] = zz; X[:, 0] = md / (1 + zz)
        d = np.asarray(N9.log_likelihood_unmasked(jnp.asarray(X), q) - N9.log_likelihood_unmasked(jnp.asarray(X), p)); r = np.array([log_ratio(z) for z in zz])
        c = (d - d.mean()) - (r - r.mean()); worst[e] = float(np.abs(c).max())
    out["R2"] = dict(max_abs=worst, contrast_z1_vs_z02=float(log_ratio(1.0) - log_ratio(.2)))
    nb = 0; nin = 0; dm = 0.0
    for e in R["support"]:
        i = names.index(e); P = B.params(i); p, q = N9.as_jax(A.params(i)), N9.as_jax(P); lo, hi = P["mlo"][3], P["mhi"][3]; x0 = np.asarray(q["x_safe"])
        eta = x0[1]; X = np.tile(x0, (6, 1)); Mt = np.r_[lo * (1 - 1e-3), lo * (1 - 1e-9), lo * (1 + 1e-9), hi * (1 - 1e-9), hi * (1 + 1e-9), hi * 1.001]
        X[:, 0] = Mt * eta ** .6 / (1 + x0[8]); u, v = (np.asarray(f(jnp.asarray(X), t)) for t in (p, q)); ins = np.array([0, 0, 1, 1, 0, 0], bool)
        nb += int(np.isfinite(v[~ins]).sum()); nin += int((np.isfinite(u[~ins])).sum()); dm = max(dm, np.abs(np.where(np.isfinite(u[ins]), v[ins] - u[ins], 0)).max() if (np.isfinite(u[ins]) == np.isfinite(v[ins])).all() else np.inf)
    out["R3"] = dict(events=len(R["support"]), exterior_finite_new=nb, exterior_finite_old=nin, max_change_inside=float(dm))
    g = NT._base_fn(); w4 = 0.0; m4 = 0
    for e in R["distance"] + R["support"]:
        i = names.index(e)
        Mt = DB["m1"][i] + DB["m2"][i]; eta = DB["m1"][i] * DB["m2"][i] / Mt ** 2
        x = np.load(os.path.expanduser("~/20261120-hier-reassess/native9d-scratch/targeted/draws/") + e + ".npy"); P = N9.as_jax(B.params(i))
        fin = np.isfinite(x).all(1); b = np.where(fin, np.asarray(g(jnp.asarray(np.where(fin[:, None], x, np.asarray(P["x_safe"]))), P)), -np.inf)
        s = np.isfinite(b); m4 += int((s != np.isfinite(DB["base"][i])).sum()); t = s & np.isfinite(DB["base"][i]); w4 = max(w4, np.abs(b[t] - DB["base"][i][t]).max())
    out["R4"] = dict(max_abs=float(w4), mask_mismatch=m4)
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
