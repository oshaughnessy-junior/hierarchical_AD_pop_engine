"""Tables from repair_impact.py output.   summarize_impact.py DIR [--ref NULL]"""
import glob, json, os, sys
import numpy as np
d = sys.argv[1]; R = {os.path.basename(f)[7:-5]: json.load(open(f)) for f in sorted(glob.glob(d + "/impact_*.json"))}
order = [m for m in ("BB", "BD", "BMIX", "REFRC", "BC", "NULLG", "NULL") if m in R]; tags = [t for t in R[order[0]]["tags"] if t != "old"]
D = {(m, t): np.array([np.nan_to_num(np.array(K[t]["total"]) - np.array(K["old"]["total"])) for K in R[m]["keys"].values()]) for m in order for t in tags}   # (keys, E)
fmt = lambda v: "%+.2f (%.2f)" % (v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan)
print("Change of sum log I_i at the MAP, mean over keys (key sd). Waveform values carry one arbitrary constant per event, common to all models.\n")
print("| model | " + " | ".join(tags) + " |\n|---|" + "---|" * len(tags))
for m in order: print("| %s | " % m + " | ".join(fmt(D[m, t].sum(1)) for t in tags) + " |")
print("\nChange of the gap lnL(model) - lnL(NULL)\n\n| model | " + " | ".join(tags) + " |\n|---|" + "---|" * len(tags))
for m in order:
    if m != "NULL" and "NULL" in R and len(D[m, tags[0]]) == len(D["NULL", tags[0]]): print("| %s | " % m + " | ".join(fmt(D[m, t].sum(1) - D["NULL", t].sum(1)) for t in tags) + " |")
if "BB" in R:
    print("\nChange of the gap lnL(BB) - lnL(model)\n\n| model | " + " | ".join(tags) + " |\n|---|" + "---|" * len(tags))
    for m in order[1:]: print("| %s | " % m + " | ".join(fmt(D["BB", t].sum(1) - D[m, t].sum(1)) for t in tags) + " |")
nm = R[order[0]]["names"]
for t in tags:
    if t == "all": continue
    X = np.array([D[m, t].mean(0) for m in order]); S = X - (X.mean(0) if t == "wave" else 0); o = np.argsort(-np.abs(S).max(0))[:8]
    print("\nLargest per-event changes, %s%s\n\n| event | " % (t, " (relative to the mean over models)" if t == "wave" else "") + " | ".join(order) + " |\n|---|" + "---|" * len(order))
    for i in o: print("| %s | " % nm[i] + " | ".join("%+.2f" % v for v in S[:, i]) + " |")
