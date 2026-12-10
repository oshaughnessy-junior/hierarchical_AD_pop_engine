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
        if r.get("negH_pd") and r.get("hessian") is not None:      # interior Newton gain from the jvp Hessian
            A = -np.array(r["hessian"]); fr = np.array([k not in r["railing"] for k in r["names"]])
            gv = np.array([r["grad_at_map"][k] for k in r["names"]])[fr]; Aff = A[np.ix_(fr, fr)]
            if np.all(np.linalg.eigvalsh(Aff) > 0):
                ree["newton_gain"] = 0.5 * float(gv @ np.linalg.solve(Aff, gv))
        fd = os.path.join(os.path.dirname(f), "laplace_fd.json")
        if os.path.exists(fd):
            z = json.load(open(fd))
            ree.update(lnZ_fd=z["lnZ_laplace"], lnZ_fd_bdy=z["lnZ_laplace_bdy"], fd_pd=z["negH_pd"], fd_rail=z["railing"],
                       fd_smallest=z.get("smallest"), fd_grad_term=z.get("grad_term"))
            if z.get("grad_term_interior") is not None:
                ree["newton_gain"] = z["grad_term_interior"]
        rc = os.path.join(os.path.dirname(f), "recentre_check.json")
        if os.path.exists(rc):
            ree["recentre_check"] = {k: v["shift"] for k, v in json.load(open(rc))["evals"].items()}
        # last recentring step of the fit: L-BFGS point on the previous proposal vs recentred (from the queue log)
        flog = os.path.join(d, os.path.basename(os.path.dirname(f)) + ".log")
        if os.path.exists(flog):
            c = [l for l in open(flog, errors="replace") if "candidate lbfgs: recentred lnL" in l]
            if c and r.get("lnL_before_final_recentre") is not None:
                ree["recentre_shift"] = float(c[-1].split()[-1]) - r["lnL_before_final_recentre"]
        rows.append(dict(model=r["model"], f_dep=r["f_dep"], lnL=r["lnL"], lnL_heldout=r["lnL_heldout_mean"],
                         lnZ=r["lnZ_laplace"], lnZ_bdy=r["lnZ_laplace_bdy"], negH_pd=r["negH_pd"],
                         railing=r["railing"], rate_within_2=near, kappa=th.get("kappa"),
                         mu=r["mu"], field_frac_det=r["field_frac_det"], theta=th, **derived(th), **ree,
                         dir=os.path.dirname(f)))
    json.dump(rows, open(os.path.join(d, "ranking.json"), "w"), indent=1)
    print("| model | lnL n_seed 3000 | n_seed 8000 key 11 | n_seed 8000 mean (sd, keys) | lnZ raw | lnZ edge-corrected | lnZ edge-corrected, at n_seed 8000 mean | Hessian | Newton gain | recentring shift | kappa | mean a_B | P(cos t>0)_B | on prior edge |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    f1 = lambda x: "%.1f" % x if x is not None else ""
    for r in sorted(rows, key=lambda r: -(r.get("lnL8000_mean") if r.get("lnL8000_mean") is not None else r["lnL"] - 1e3)):
        allk = ("%.1f (%s, %d)" % (r["lnL8000_mean"], "%.1f" % r["lnL8000_sd"] if r["lnL8000_sd"] is not None else "-",
                                   len(r["lnL8000"]))) if r.get("lnL8000") else "pending"
        if r["negH_pd"]:
            lz, lzb, hs = f1(r["lnZ"]), f1(r["lnZ_bdy"]), "jvp, PD"
        elif "fd_pd" in r:
            lz, lzb = f1(r["lnZ_fd"]), f1(r["lnZ_fd_bdy"])
            hs = "FD, PD" if r["fd_pd"] else "FD, not PD (min eig %.3g)" % r["fd_smallest"][0]["eig"] if r.get("fd_smallest") else "FD, not finite"
        else:
            lz, lzb, hs = "", "", "not finite"
        lz8 = ""
        try:
            lz8 = f1(float(lzb) + r["lnL8000_mean"] - r["lnL"]) if lzb and r.get("lnL8000_mean") is not None else ""
        except ValueError:
            pass
        sh = "%+.1f" % r["recentre_shift"] if "recentre_shift" in r else ""
        if "recentre_check" in r:
            sh += "; " + ", ".join("%s %+.1f" % kv for kv in sorted(r["recentre_check"].items()))
        rails = sorted(set(r["railing"]) | set(r["rate_within_2"]))
        print("| %s | %.1f | %s | %s | %s | %s | %s | %s | %s | %s | %.2f | %s | %s | %s |" % (
            r["model"], r["lnL"], f1(r.get("lnL8000_k11")) or "pending", allk, lz, lzb, lz8, hs, f1(r.get("newton_gain")), sh, r["kappa"] or float("nan"),
            "%.3f" % r["mean_mag_B"] if "mean_mag_B" in r else "", "%.3f" % r["pos_cos_frac_B"] if "pos_cos_frac_B" in r else "",
            ", ".join(rails)))

if __name__ == "__main__":
    main()
