"""Finite-sample bias of sum_i log I_i from the cascade draws.   mc_bias.py DIR --kind exper --key 11 [--halves 40]

log of a noisy estimate is biased low, by about 1/(2 ESS) per cascade-dominated event. Estimate per model:
  delta   sum_i s_i^2 / (2 ESS_i), s_i the cascade share;
  halves  the mean over random half samples of sum_i log I_i(half) minus the full value. Under a 1/n law the
          bias of the full sample has the same size (and sign) as this difference.
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir"); ap.add_argument("--kind", default="exper"); ap.add_argument("--key", type=int, default=11); ap.add_argument("--halves", type=int, default=40); ap.add_argument("--json")
    a = ap.parse_args(); out = {}; print("| model | delta | halves (sd) | events with cascade share > 0.5 and ESS < 5 |\n|---|---|---|---|")
    for m in ("BB", "REFRC", "BD", "BMIX", "BC", "NULLG", "NULL"):
        f = os.path.join(a.dir, "%s_%s_k%d.json" % (a.kind, m, a.key))
        if not os.path.exists(f): continue
        K = json.load(open(f))["keys"][str(a.key)]["old"]; tot, cas, ess = (np.array(K[k], float) for k in ("total", "cascade", "ess_cascade")); s = np.exp(cas - tot); E = len(tot)
        W = np.load(os.path.join(a.dir, "draws", "%s_%s_k%d.npz" % (a.kind, m, a.key))); n = len(W["rows"]); O = set(W["orient"].tolist()); live = np.flatnonzero(np.isfinite(W["lw"])); nv = len(W["V"]) // max(len(live), 1)
        grp = np.repeat(live, nv) if nv else None; rng = np.random.default_rng(5); d = []
        P = []
        for i in range(E):
            if "j0_%d" % i not in W.files: P.append(None); continue
            j = W["j0_%d" % i]; P.append((grp[j] if i in O and grp is not None else j, np.exp(W["l0_%d" % i] - tot[i])))
        for _ in range(a.halves):
            h = np.zeros(n); h[rng.permutation(live)[:len(live) // 2]] = 2.0
            d.append(sum(np.log(max(1 - s[i] + (P[i][1] * h[P[i][0]]).sum(), 1e-12)) if P[i] is not None else 0.0 for i in range(E)))
        d = np.array(d); b = (s ** 2 / 2 / np.maximum(ess, 1)).sum(); out[m] = dict(delta=float(b), halves=float(d.mean()), sd=float(d.std()))
        print("| %s | -%.1f | %+.1f (%.1f) | %d |" % (m, b, d.mean(), d.std(), ((s > .5) & (ess < 5)).sum()), flush=True)
    if a.json: json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
