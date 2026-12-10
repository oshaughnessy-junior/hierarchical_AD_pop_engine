"""Parity of native9d_likelihood (JAX) against the reference NumPy evaluator.

Inputs (from gen_parity_points.py and the unmodified reference CLI):
  DIR/models/EVENT.json, DIR/points/EVENT.npy
  REF  = output of `population9_evaluate evaluate --queries DIR/queries.json`
  VAL  = the companion's validation.json (archived expected values)

Reports per event: max |dlnL| on rows finite in both, support-mask mismatches,
and the same against the archived validation values. Then a gradient check:
jax.grad against central differences, with the tree and histogram tilts
switched off (they are piecewise constant), at 4 supported rows per event,
and finiteness of the full gradient at every supported row.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native9d_likelihood as N9  # noqa: E402

jax.config.update("jax_enable_x64", True)


STEPS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)   # small steps for eta within 1e-6 of 1/4


def compare(ours, ref):
    ref = np.array([-np.inf if v is None else v for v in ref], float)
    fin_o, fin_r = np.isfinite(ours), np.isfinite(ref)
    both = fin_o & fin_r
    d = np.abs(ours[both] - ref[both])
    return dict(n=len(ref), n_supported=int(fin_r.sum()), mask_mismatch=int((fin_o != fin_r).sum()),
                n_over_1e9=int((d > 1e-9).sum()),
                max_abs_lnl=float(np.abs(ref[both]).max()) if d.size else 0.0,
                max_abs=float(d.max()) if d.size else 0.0,
                max_rel=float((d / np.maximum(1, np.abs(ref[both]))).max()) if d.size else 0.0,
                nan=int(np.isnan(ours).sum()))


def smooth_params(P):
    Q = dict(P)
    Q["rf_val"] = jnp.zeros_like(P["rf_val"]); Q["h_str"] = jnp.zeros_like(P["h_str"])
    return Q


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--events", nargs="*")
    a = ap.parse_args()
    ref = json.loads(a.ref.read_text()); val = json.loads(a.validation.read_text())
    events = a.events or sorted(ref)
    f = jax.jit(N9.log_likelihood)
    g = jax.jit(jax.vmap(jax.grad(lambda x, P: N9.log_likelihood(x, P)), (0, None)))
    gs = jax.jit(jax.vmap(jax.grad(lambda x, P: N9.log_likelihood(x, P)), (0, None)))
    fs = jax.jit(N9.log_likelihood)
    rows = {}
    t0 = time.time()
    for ev in events:
        rec = json.loads((a.dir / "models" / (ev + ".json")).read_text())
        P = N9.as_jax(N9.pack_model(rec["model"], rec["contract"]))
        x = np.load(a.dir / "points" / (ev + ".npy"))
        ours = np.asarray(f(jnp.asarray(x), P))
        r = compare(ours, ref[ev]); r["validation"] = compare(ours[:8], val[ev]["log_likelihood"])
        # environment drift of the reference itself: this run's reference vs the archived values
        r["ref_vs_archived"] = compare(np.array([-np.inf if v is None else v for v in ref[ev][:8]]),
                                       val[ev]["log_likelihood"])
        r["contract"] = rec["contract"]
        sup = np.flatnonzero(np.isfinite(ours))
        grads = np.asarray(g(jnp.asarray(x[sup]), P))
        r["grad_nonfinite_rows"] = int((~np.isfinite(grads).all(1)).sum())
        # central differences on the smooth part
        S = smooth_params(P); pick = sup[8:12]
        gx = np.asarray(gs(jnp.asarray(x[pick]), S)); worst = 0.0
        for k, i in enumerate(pick):
            for j in range(9):
                errs = []
                for rel in STEPS:       # best of a step ladder: narrow events need small steps
                    h = rel * max(abs(x[i, j]), 1e-2)
                    xp, xm = x[i].copy(), x[i].copy(); xp[j] += h; xm[j] -= h
                    fp, fm = np.asarray(fs(jnp.asarray(np.stack([xp, xm])), S))
                    if np.isfinite(fp) and np.isfinite(fm):
                        fd = (fp - fm) / (2 * h)
                        errs.append(abs(fd - gx[k, j]) / max(1.0, abs(fd)))
                if errs:
                    worst = max(worst, min(errs))
        r["grad_fd_max_rel"] = worst
        rows[ev] = r
    dt = time.time() - t0
    a.out.write_text(json.dumps(rows, indent=1, sort_keys=True))
    worst = sorted(rows.items(), key=lambda kv: -kv[1]["max_abs"])
    print("events %d  rows %d  supported %d  time %.0fs" % (len(rows), sum(r["n"] for r in rows.values()),
          sum(r["n_supported"] for r in rows.values()), dt))
    print("max |dlnL| %.3e   mask mismatches %d   validation max %.3e, mismatches %d" % (
        max(r["max_abs"] for r in rows.values()), sum(r["mask_mismatch"] for r in rows.values()),
        max(r["validation"]["max_abs"] for r in rows.values()),
        sum(r["validation"]["mask_mismatch"] for r in rows.values())))
    print("rows over 1e-9: %d   max |dlnL|/max(1,|lnL|) %.2e   reference drift vs archived %.3e" % (
        sum(r["n_over_1e9"] for r in rows.values()), max(r["max_rel"] for r in rows.values()),
        max(r["ref_vs_archived"]["max_abs"] for r in rows.values())))
    print("grad: nonfinite rows %d   max FD rel err %.2e" % (
        sum(r["grad_nonfinite_rows"] for r in rows.values()), max(r["grad_fd_max_rel"] for r in rows.values())))
    for ev, r in worst[:8]:
        c = r["contract"]
        print("%-18s %.3e  n>1e-9 %d  max|lnL| %.0f  %s %s %s" % (ev, r["max_abs"], r["n_over_1e9"], r["max_abs_lnl"],
              c["family"], c["chart"], c["correction"]))


if __name__ == "__main__":
    main()
