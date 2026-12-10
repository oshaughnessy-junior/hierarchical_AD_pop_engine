"""Summarise a gn3 noise-decomposition JSON: lnL key spread, recentring shift, per-event sources.

    analyze_noise.py FILE.json [FILE2.json ...]
"""
import json, sys
import numpy as np


def summ(path):
    r = json.load(open(path))
    names = r["names"]
    runs = {k: v for k, v in r.items() if isinstance(v, dict) and "lnL" in v}
    props = sorted({k.split("_k")[0] for k in runs}); keys = sorted({int(k.split("_k")[1]) for k in runs})
    print("==", path)
    for p in props:
        L = np.array([runs["%s_k%d" % (p, k)]["lnL"] for k in keys])
        mu = np.array([runs["%s_k%d" % (p, k)]["mu"] for k in keys])
        print("  %-7s lnL %s  sd %.2f | mu %s sd %.2f" % (p, np.round(L, 2), L.std(ddof=1), np.round(mu, 1), mu.std(ddof=1)))
    if len(props) > 1:
        a, b = props
        sh = [runs["%s_k%d" % (a, k)]["lnL"] - runs["%s_k%d" % (b, k)]["lnL"] for k in keys]
        print("  shift %s-%s per key %s mean %.2f" % (a, b, np.round(sh, 2), np.mean(sh)))
    T = np.array([[runs["%s_k%d" % (p, k)]["total"] for k in keys] for p in props])     # (P, K, E)
    C = np.array([[runs["%s_k%d" % (p, k)]["cascade"] for k in keys] for p in props])
    F = np.array([[runs["%s_k%d" % (p, k)]["field"] for k in keys] for p in props])
    ess_c = np.array([[runs["%s_k%d" % (p, k)]["ess_cascade"] for k in keys] for p in props])
    frac_c = np.exp(C - T).mean((0, 1))
    var_ev = T.reshape(-1, T.shape[-1]).var(0, ddof=1)
    order = np.argsort(-var_ev)
    print("  total var of sum_i log I_i over all runs %.2f (sd %.2f); sum of per-event var %.2f" % (
        T.sum(-1).reshape(-1).var(ddof=1), T.sum(-1).reshape(-1).std(ddof=1), var_ev.sum()))
    print("  top events by variance across (proposal, key):")
    for i in order[:12]:
        print("   %-18s sd %.2f  cascade share %.2f  cascade ESS min %.1f  field ESS %.1f" % (
            names[i], np.sqrt(var_ev[i]), frac_c[i], ess_c[..., i].min(),
            runs[list(runs)[0]]["ess_field"][i]))
    hi = frac_c > 0.5
    print("  events with cascade share > 0.5: %d; their share of summed variance %.2f" % (
        hi.sum(), var_ev[hi].sum() / var_ev.sum()))


for p in sys.argv[1:]:
    summ(p)
