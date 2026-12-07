"""Collect BS9D fit results into a ranking table (markdown) and JSON.

    collect_rank9d.py RUNDIR
"""
import glob, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


def derived(th):
    import spin9d_samplers as S9
    out = {}
    if "slope_B" in th:
        out["mean_mag_B"] = S9.mean_mag_slope(th["slope_B"])
    if "dipole_B" in th:
        out["pos_cos_frac_B"] = 0.5 + th["dipole_B"] / 4
    return out


def main():
    d = sys.argv[1]
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "fit_*_f*/result.json"))):
        r = json.load(open(f))
        th = r["theta_map"]
        b = r["bounds"]
        near = [k for k in th if min(th[k] - b[k][0], b[k][1] - th[k]) < 2.0 and k.startswith("log_R_")]
        ree = {}
        for g in glob.glob(os.path.join(os.path.dirname(f), "reeval_n8000.json")):
            e = json.load(open(g)); ree = dict(lnL8000_mean=e["lnL_mean"], lnL8000_sd=e["lnL_sd"],
                                              lnL8000=[x["lnL"] for x in e["evals"]])
        rows.append(dict(model=r["model"], f_dep=r["f_dep"], lnL=r["lnL"], lnL_heldout=r["lnL_heldout_mean"],
                         lnZ=r["lnZ_laplace"], lnZ_bdy=r["lnZ_laplace_bdy"], negH_pd=r["negH_pd"],
                         railing=r["railing"], rate_within_2=near, kappa=th.get("kappa"),
                         mu=r["mu"], field_frac_det=r["field_frac_det"], theta=th, **derived(th), **ree,
                         dir=os.path.dirname(f)))
    json.dump(rows, open(os.path.join(d, "ranking.json"), "w"), indent=1)
    print("| model | f_dep | lnL | lnL held-out | lnZ (bdy) | kappa | mean |a|_B | P(cos>0)_B | rails | lnL n8000 (sd) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["model"], r["f_dep"])):
        n8 = "%.1f (%.1f)" % (r["lnL8000_mean"], r["lnL8000_sd"] or 0) if "lnL8000_mean" in r else ""
        print("| %s | %.1f | %.1f | %.1f | %.1f | %.2f | %s | %s | %s | %s |" % (
            r["model"], r["f_dep"], r["lnL"], r["lnL_heldout"], r["lnZ_bdy"], r["kappa"] or float("nan"),
            "%.3f" % r["mean_mag_B"] if "mean_mag_B" in r else "", "%.3f" % r["pos_cos_frac_B"] if "pos_cos_frac_B" in r else "",
            ",".join(r["railing"]), n8))


if __name__ == "__main__":
    main()
