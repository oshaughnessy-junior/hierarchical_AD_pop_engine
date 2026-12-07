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
        ev8 = {}
        for g in sorted(glob.glob(os.path.join(os.path.dirname(f), "reeval_n8000*.json"))):
            for x in json.load(open(g))["evals"]:
                ev8[int(x["key"])] = x["lnL"]
        if ev8:
            v = np.array([ev8[k] for k in sorted(ev8)])
            ree = dict(lnL8000=ev8, lnL8000_k11=ev8.get(11), lnL8000_mean=float(v.mean()),
                       lnL8000_sd=float(v.std(ddof=1)) if len(v) > 1 else None)
        fd = os.path.join(os.path.dirname(f), "laplace_fd.json")
        if os.path.exists(fd):
            z = json.load(open(fd))
            ree.update(lnZ_fd=z["lnZ_laplace"], lnZ_fd_bdy=z["lnZ_laplace_bdy"], fd_pd=z["negH_pd"], fd_rail=z["railing"])
        rows.append(dict(model=r["model"], f_dep=r["f_dep"], lnL=r["lnL"], lnL_heldout=r["lnL_heldout_mean"],
                         lnZ=r["lnZ_laplace"], lnZ_bdy=r["lnZ_laplace_bdy"], negH_pd=r["negH_pd"],
                         railing=r["railing"], rate_within_2=near, kappa=th.get("kappa"),
                         mu=r["mu"], field_frac_det=r["field_frac_det"], theta=th, **derived(th), **ree,
                         dir=os.path.dirname(f)))
    json.dump(rows, open(os.path.join(d, "ranking.json"), "w"), indent=1)
    print("| model | lnL (n_seed 3000) | lnL n_seed 8000, key 11 | n_seed 8000, all keys: mean (sd, n) | lnZ, edge-corrected | kappa | mean a_B | P(cos t>0)_B | on prior edge |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: -(r.get("lnL8000_k11") or r["lnL"] - 1e3)):
        k11 = "%.1f" % r["lnL8000_k11"] if r.get("lnL8000_k11") is not None else "pending"
        allk = ("%.1f (%s, %d)" % (r["lnL8000_mean"], "%.1f" % r["lnL8000_sd"] if r["lnL8000_sd"] is not None else "-",
                                   len(r["lnL8000"]))) if r.get("lnL8000") else ""
        if r["negH_pd"]:
            lz = "%.1f" % r["lnZ_bdy"]
        elif "lnZ_fd_bdy" in r:
            lz = "%.1f (FD%s)" % (r["lnZ_fd_bdy"], "" if r["fd_pd"] else ", not PD")
        else:
            lz = "Hessian not finite"
        rails = sorted(set(r["railing"]) | set(r["rate_within_2"]))
        print("| %s | %.1f | %s | %s | %s | %.2f | %s | %s | %s |" % (
            r["model"], r["lnL"], k11, allk, lz, r["kappa"] or float("nan"),
            "%.3f" % r["mean_mag_B"] if "mean_mag_B" in r else "", "%.3f" % r["pos_cos_frac_B"] if "pos_cos_frac_B" in r else "",
            ", ".join(rails)))


if __name__ == "__main__":
    main()
