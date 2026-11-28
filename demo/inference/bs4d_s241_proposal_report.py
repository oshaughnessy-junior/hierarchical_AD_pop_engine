"""Tables for the targeted S241011k term (bs4d_s241_proposal.py output). Run on cardassia.
Writes gate.csv (wide-spin points: targeted 4D term vs the m = 10 fit-term values over the same 4 field seeds),
term_targeted.csv (every point and representation: mean and sd over configs, ESS, channel shares, where the integrand sits),
ranking_gaps.csv (README Table 5 pairs with the targeted term substituted at fixed parameters, per evaluation as bs4d_s241_report.py).
Usage: bs4d_s241_proposal_report.py PROPDIR FITTERMDIR EVALDIR OUTDIR"""
import csv, glob, itertools, json, os, sys
import numpy as np
PD, FT, EV, OUT = sys.argv[1:5]
P = {}
for f in sorted(glob.glob(f"{PD}/prop_*.json")):
    d = json.load(open(f))
    for k, v in d.items():
        P[(v["tag"], f"{v['key']}|{v['field_seed']}")] = v
tags = sorted({t for t, _ in P})
FS4 = [f"50005|{s}" for s in ("None", "1", "2", "3")]
ALL6 = ["50005|None", "60006|None", "70007|None", "50005|1", "50005|2", "50005|3"]
KINDS = ("fit4", "fit3", "nal", "samp")
f3 = lambda v: round(float(v), 3)


def stat(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"), len(v))


rows = []
for t in tags:
    for kd in KINDS:
        C4 = [P[(t, c)] for c in FS4 if (t, c) in P and kd in P[(t, c)]["total"]]
        C6 = [P[(t, c)] for c in ALL6 if (t, c) in P and kd in P[(t, c)]["total"]]
        if not C4: continue
        m4, s4, n4 = stat([c["total"][kd]["lnI"] for c in C4]); m6, s6, n6 = stat([c["total"][kd]["lnI"] for c in C6])
        sh = {ch: float(np.mean([c["total"][kd]["share"].get(ch, 0.0) for c in C4])) for ch in ("A", "B", "C")}
        locs = {}
        for ch in ("A", "B", "C"):
            L = [c["chans"][ch][kd].get("loc", {}) for c in C4 if ch in c["chans"] and kd in c["chans"][ch]]
            if L and L[0]:
                locs[ch] = {k: float(np.mean([l.get(k, np.nan) for l in L])) for k in ("chi_q50", "eta_q50", "share_in_ref_box")}
        dom = max(sh, key=sh.get)
        stdv = stat([c["std"][kd]["lnI"] for c in C4])
        rows.append(dict(tag=t, model=C4[0]["model"], kind=kd, n_fs=n4, lnI_mean_4fs=f3(m4), lnI_sd_4fs=f3(s4), n_all=n6, lnI_mean_all=f3(m6), lnI_sd_all=f3(s6),
                         ess_min=f3(min(c["total"][kd]["ess"] for c in C6)), ess_max=f3(max(c["total"][kd]["ess"] for c in C6)),
                         sd_within_max=f3(max(c["total"][kd]["sd_within"] for c in C6)),
                         share_A=f3(sh["A"]), share_B=f3(sh["B"]), share_C=f3(sh["C"]), dominant=f"{dom}:{C4[0]['channels'][dom] if dom != 'A' else 'cascade'}",
                         dom_chi_q50=f3(locs.get(dom, {}).get("chi_q50", np.nan)), dom_eta_q50=f3(locs.get(dom, {}).get("eta_q50", np.nan)),
                         dom_share_in_ref_box=f3(locs.get(dom, {}).get("share_in_ref_box", np.nan)),
                         ess_A_min=f3(min(c["chans"]["A"][kd]["ess"] for c in C6)), ess_C_min=f3(min(c["chans"]["C"][kd]["ess"] for c in C6)) if "C" in C4[0]["chans"] else "",
                         std_estimator_mean_4fs=f3(stdv[0]), std_estimator_sd_4fs=f3(stdv[1])))
with open(f"{OUT}/term_targeted.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
# gate: wide-spin points, targeted 4D term vs the m = 10 fit-term values at the same 4 field seeds (key 50005)
WIDE = ["BB_ALL168_b1_f0.3_xp", "BMIX_ALL168_b1_f0.3", "REFRC_ALL168_b1_f0.3", "BC_ALL168_b1_f0.4_xm", "BD_ALL168_b2_f0.4"]
gate = []
for t in WIDE:
    z = np.load(f"{FT}/fitterm_{t}.npz", allow_pickle=True)
    ex = np.array([float(z[f"{c}|10|lnI4"]) for c in FS4]); tg = np.array([P[(t, c)]["total"]["fit4"]["lnI"] for c in FS4])
    ess = min(P[(t, c)]["total"]["fit4"]["ess"] for c in FS4)
    d = tg.mean() - ex.mean(); sc = ex.std(ddof=1)
    gate.append(dict(tag=t, existing_m10_mean=f3(ex.mean()), existing_m10_sd=f3(sc), targeted_mean=f3(tg.mean()), targeted_sd=f3(tg.std(ddof=1)),
                     diff=f3(d), diff_over_existing_sd=f3(d / sc), paired_diff_mean=f3((tg - ex).mean()), paired_diff_sd=f3((tg - ex).std(ddof=1)),
                     existing_max=f3(ex.max()), targeted_ess_min=f3(ess), within_scatter=bool(abs(d) <= sc), ess_ge_100=bool(ess >= 100)))
with open(f"{OUT}/gate.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, list(gate[0])); w.writeheader(); [w.writerow(r) for r in gate]
# ranking gaps (as bs4d_s241_report.py; per evaluation config the rest of lnL comes from the campaign eval at n_seed 24000)
SETS = {"ALL168": {"B_b": "BB_ALL168_b1_f0.3_xp", "Bmix": "BMIX_ALL168_b1_f0.3", "REFRC": "REFRC_ALL168_b1_f0.3", "B_d": "BD_ALL168_b1_f0.3"},
        "NO241011": {"B_b": "BB_NO241011_b3_f0.3", "B_d": "BD_NO241011_b2_f0.3"}}
PAIRS = [("ALL168", "B_b", "Bmix"), ("ALL168", "B_b", "B_d"), ("ALL168", "Bmix", "B_d"), ("ALL168", "REFRC", "B_d"), ("ALL168", "B_b", "REFRC"),
         ("ALL168", "Bmix", "REFRC"), ("NO241011", "B_b", "B_d")]
L = {}
for ds, WIN in SETS.items():
    for m, t in WIN.items():
        z = np.load(f"{EV}/{t}.npz", allow_pickle=True); nm = [str(x) for x in z["names"]]
        for c in ALL6:
            key, fs = c.split("|"); e = f"24000|{key}|{fs}"; lnL = float(z[f"{e}|lnL"])
            rest = lnL - float(np.asarray(z[f"{e}|lnI"])[nm.index("S241011k")]) if "S241011k" in nm else lnL
            v = dict(committed=lnL, without=rest)
            if (t, c) in P:
                for kd in ("fit4", "nal", "samp"):
                    if kd in P[(t, c)]["total"]: v[f"targeted_{kd}"] = rest + P[(t, c)]["total"][kd]["lnI"]
            L[(ds, m, c)] = v
gaps = []
for ds, a, b in PAIRS:
    for var in ("committed", "without", "targeted_fit4", "targeted_nal", "targeted_samp"):
        for lab, cs in (("6 evals", ALL6), ("4 field seeds", FS4)):
            g = np.array([L[(ds, a, c)][var] - L[(ds, b, c)][var] for c in cs if var in L[(ds, a, c)] and var in L[(ds, b, c)]])
            if len(g) < 2 or not np.all(np.isfinite(g)): continue
            gaps.append(dict(dataset=ds, pair=f"{a} - {b}", variant=var, evals=lab, n=len(g), gap_mean=f3(g.mean()), gap_sd=f3(g.std(ddof=1))))
with open(f"{OUT}/ranking_gaps.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, list(gaps[0])); w.writeheader(); [w.writerow(r) for r in gaps]
# lnL at each evaluated ALL168 point with the committed term and with the targeted term substituted (fixed parameters)
pts = []
for t in tags:
    if "NO241011" in t or not os.path.exists(f"{EV}/{t}.npz"): continue
    z = np.load(f"{EV}/{t}.npz", allow_pickle=True); nm = [str(x) for x in z["names"]]; j = nm.index("S241011k")
    for lab, cs in (("6 evals", ALL6), ("4 field seeds", FS4)):
        cs = [c for c in cs if (t, c) in P]
        if len(cs) < 2: continue
        lnL = np.array([float(z[f"24000|{c}|lnL"]) for c in cs]); I = np.array([float(np.asarray(z[f"24000|{c}|lnI"])[j]) for c in cs])
        T = np.array([P[(t, c)]["total"]["fit4"]["lnI"] for c in cs]); E = np.array([P[(t, c)]["total"]["fit4"]["ess"] for c in cs])
        new_ = lnL - I + T
        pts.append(dict(tag=t, evals=lab, n=len(cs), lnL_committed_term_mean=f3(lnL.mean()), lnL_committed_term_sd=f3(lnL.std(ddof=1)),
                        term_committed_mean=f3(I.mean()), term_targeted_mean=f3(T.mean()), term_targeted_sd=f3(T.std(ddof=1)),
                        lnL_targeted_term_mean=f3(new_.mean()), lnL_targeted_term_sd=f3(new_.std(ddof=1)), lnL_without_event_mean=f3((lnL - I).mean()),
                        targeted_ess_min=f3(E.min()), targeted_ess_median=f3(np.median(E))))
with open(f"{OUT}/point_lnL.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, list(pts[0])); w.writeheader(); [w.writerow(r) for r in pts]
for r in gate + rows + gaps + pts: print(r)
