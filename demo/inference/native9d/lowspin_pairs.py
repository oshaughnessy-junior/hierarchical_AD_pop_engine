"""Old against replaced fits with every event term restricted to low spins (cascade and targeted draws).

    lowspin_pairs.py --dir D --old NPZ NPZ --new NPZ NPZ --fits DIR --key 11 --amax 0.2 --out JSON

Uses the draws saved by repair_impact.py (kind "pair"). For each replaced event and model, the low-spin part of
log I_i is recomputed with both fits. The event's constant cancels in the difference between models.
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True); ap.add_argument("--old", nargs=2, required=True); ap.add_argument("--new", nargs=2, required=True)
    ap.add_argument("--fits", required=True); ap.add_argument("--key", type=int, default=11); ap.add_argument("--amax", type=float, default=.2); ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["BB", "BD", "BMIX", "REFRC", "NULL"]); a = ap.parse_args()
    import gates9d, repair_impact as RI, native9d_population as NP9, native9d_targeted as NT, spin9d_samplers as S9
    H = gates9d.load_hml(); names = NP9.EventTables9D(a.old[0]).names; TT = [NT.TargetedTerms(p[1], names) for p in (a.old, a.new)]; out = {}
    for m in a.models:
        J = json.load(open(os.path.join(a.dir, "pair_%s_k%d.json" % (m, a.key)))); tag = J["tags"][1]; K = J["keys"][str(a.key)]; ev = [names.index(e) for e in J["changed"][tag]]
        r, B, th, kap, _, _ = RI.build_model(H, os.path.join(a.fits, "fit_%s_f0.4" % m), a.key, 300, *a.old); pl = B["pl"]
        W = np.load(os.path.join(a.dir, "draws", "pair_%s_k%d.npz" % (m, a.key))); mg = lambda R: np.maximum(np.linalg.norm(R[:, 2:5], axis=1), np.linalg.norm(R[:, 5:8], axis=1))
        A = {False: mg(W["rows"]), True: mg(W["V"]) if len(W["V"]) else None}; O = set(W["orient"].tolist()); low = np.zeros((2, len(ev))); sh = np.zeros((2, len(ev)))
        for q, tt in enumerate(TT):
            parts = []
            tt._reduce = lambda la, tt=tt: parts.append(np.where(np.asarray(tt.valid), np.asarray(la + tt.base), -np.inf)) or (0.0, 0.0)
            tt.field(pl, S9, th, kap, mix=bool(pl.CHANNEL_B_MIX)); L = [parts[0] + th["log_R_B"] - tt.lnM]
            if pl.CHANNEL_C in ("pl", "gauss"):
                tt.channel_c(pl, S9, th, kap); L.append(parts[1] + th["log_R_C"] - tt.lnM)
            am = np.maximum(np.asarray(tt.a1), np.asarray(tt.a2)); tot = np.array(K["old" if q == 0 else tag]["total"])
            for n, i in enumerate(ev):
                v = [np.logaddexp.reduce(x[i][am[i] < a.amax]) for x in L]
                if "j%d_%d" % (q, i) in W.files:
                    l = W["l%d_%d" % (q, i)][A[i in O][W["j%d_%d" % (q, i)]] < a.amax]
                    if len(l): v.append(np.logaddexp.reduce(l))
                low[q, n] = np.logaddexp.reduce(v); sh[q, n] = np.exp(low[q, n] - tot[i])
        out[m] = dict(d=(low[1] - low[0]).tolist(), share_old=sh[0].tolist(), share_new=sh[1].tolist(), events=[names[i] for i in ev])
    json.dump(out, open(a.out, "w")); b = np.array(out["BB"]["d"])
    print("draws with both magnitudes below %.2f, key %d: change of BB - model over %d pairs\n| model | median share old, new | sum | per-event sd | sd sqrt(259) | largest |\n|---|---|---|---|---|---|" % (a.amax, a.key, len(b)))
    for m in a.models[1:]:
        d = b - np.array(out[m]["d"]); o = np.argsort(-np.abs(d))[:3]
        print("| %s | %.2f, %.2f | %+.1f | %.2f | %.1f | %s |" % (m, np.median(out[m]["share_old"]), np.median(out[m]["share_new"]), d.sum(), d.std(ddof=1), d.std(ddof=1) * 259 ** .5, ", ".join("%s %+.1f" % (out[m]["events"][i], d[i]) for i in o)))
    print("BB median share", np.median(out["BB"]["share_old"]), np.median(out["BB"]["share_new"]))


if __name__ == "__main__":
    main()
