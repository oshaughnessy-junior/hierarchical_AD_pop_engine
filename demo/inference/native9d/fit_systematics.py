"""Change of every ranking gap when the event fits are swapped for a second family, at fixed MAPs.

    fit_systematics.py DIR --kind exper|pair --key 11

Reads DIR/{kind}_{MODEL}_k{KEY}.json and the saved draws. delta_i(M) = log I_i(second) - log I_i(first) has an
arbitrary constant per event, which cancels in delta_i(BB) - delta_i(M). Reported per model: the sum over the
shared events, the sum with the k largest events removed, the per-event sd, and its sqrt(N) scaling.
"""
import argparse, glob, json, os
import numpy as np

MODELS = ("BD", "BMIX", "REFRC", "BC", "NULLG", "NULL")


def load(d, kind, m, k):
    J = json.load(open(os.path.join(d, "%s_%s_k%d.json" % (kind, m, k)))); t = J["tags"][1]; K = J["keys"][str(k)]; nm = J["names"]
    idx = [nm.index(e) for e in J["changed"][t]]
    return J["changed"][t], (np.array(K[t]["total"], float) - np.array(K["old"]["total"], float))[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir"); ap.add_argument("--kind", default="exper"); ap.add_argument("--key", type=int, default=11); ap.add_argument("--json")
    a = ap.parse_args(); ev, b = load(a.dir, a.kind, "BB", a.key); out = dict(kind=a.kind, key=a.key, events=ev, models={})
    print("%s key %d: change of lnL(BB) - lnL(model), %d events" % (a.kind, a.key, len(ev)))
    print("| model | events | sum | without largest 1 / 3 / 10 | per-event sd | robust sd | sd sqrt(259) | largest events |\n|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        if not os.path.exists(os.path.join(a.dir, "%s_%s_k%d.json" % (a.kind, m, a.key))): continue
        e2, v = load(a.dir, a.kind, m, a.key); assert e2 == ev; d = b - v; ok = np.isfinite(d); o = np.argsort(-np.abs(np.where(ok, d, 0))); z = np.where(ok, d, 0)
        rob = 1.4826 * np.median(np.abs(d[ok] - np.median(d[ok])))
        print("| %s | %d | %+.1f | %s | %.2f | %.2f | %.1f | %s |" % (m, ok.sum(), z.sum(), " / ".join("%+.1f" % (z.sum() - z[o[:k]].sum()) for k in (1, 3, 10)), d[ok].std(ddof=1), rob, d[ok].std(ddof=1) * 259 ** .5,
              ", ".join("%s %+.1f" % (ev[i], z[i]) for i in o[:4])))
        out["models"][m] = dict(sum=float(z.sum()), sd=float(d[ok].std(ddof=1)), n=int(ok.sum()), d=z.tolist())
    if a.json: json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
