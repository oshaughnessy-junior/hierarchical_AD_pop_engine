"""Synthetic check of o3_injection_selection (no real injections needed).

Draws injections from the documented BBH subpopulation, detects them with a known pdet,
writes a file in the GWTC-3 O3 format, builds the grid and compares mu with the exact value.
Checks: G1 on the synthetic file; sum_i c_i equals T sum_j w_j ZSelection.xi (identity);
mu within 3 sigma_mu + 2% smoothing allowance of the exact mu for each seed.
Usage: python o3_injection_selection_selftest.py GEOMETRY_NPZ OUTDIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import jax.numpy as jnp

import native4d_population as NP
import o3_injection_selection as S

GEOM, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
N_GEN = 2_000_000
T_S = S.RUNS["O3a"]["duration_s"]


def pdet_true(m1, m2, z):
    mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    z50 = 0.25 * (mc / 20.0) ** 0.9
    return 1.0 / (1.0 + (z / z50) ** 4)


def draw(rng, n, d=S.BBHPOP):
    a = d["pow_mass1"] + 1; lo, hi = d["min_mass1"], d["max_mass1"]
    m1 = (lo ** a + rng.uniform(size=n) * (hi ** a - lo ** a)) ** (1 / a)
    m2 = np.sqrt(4.0 + rng.uniform(size=n) * (m1 ** 2 - 4.0))
    zt = np.linspace(0, d["max_z"], 20001); cdf = np.cumsum(np.exp(S.bbhpop_log_pz(zt))); cdf /= cdf[-1]
    z = np.interp(rng.uniform(size=n), cdf, zt)
    return m1, m2, z


def write_file(path, seed):
    import h5py
    rng = np.random.default_rng(seed)
    m1, m2, z = draw(rng, N_GEN)
    p = pdet_true(m1, m2, z); found = rng.uniform(size=N_GEN) < p
    keep = found | (p > 0.02)                                   # synthetic "hopeless" cut
    pm = np.exp(S.bbhpop_log_pm(m1, m2)); pz = np.exp(S.bbhpop_log_pz(z))
    with h5py.File(path, "w") as f:
        g = f.create_group("injections")
        cols = dict(mass1_source=m1, mass2_source=m2, redshift=z, mass1_source_mass2_source_sampling_pdf=pm,
                    redshift_sampling_pdf=pz, spin1x_spin1y_spin1z_sampling_pdf=np.ones_like(z),
                    spin2x_spin2y_spin2z_sampling_pdf=np.ones_like(z), sampling_pdf=pm * pz,
                    mixture_weight=np.ones_like(z))
        for p_ in S.PIPELINES:
            cols["pastro_" + p_] = np.where(found, 0.9, 0.0) if p_ == "gstlal" else np.zeros_like(z)
            cols["ifar_" + p_] = np.where(found, 10.0, 0.0) if p_ == "gstlal" else np.zeros_like(z)
        for k, v in cols.items():
            g.create_dataset(k, data=v[keep])
        for k, v in dict(total_generated=N_GEN, n_accepted=int(keep.sum()),
                         n_rejected=int(N_GEN - keep.sum()), analysis_time_s=T_S).items():
            g.attrs[k] = v


def exact_mu_over_T(samples, w, kappa):
    zn = np.linspace(1e-4, NP.ZMAX_POP, 4000); dz = zn[1] - zn[0]
    pz = np.exp(np.asarray(NP.log_pz(jnp.asarray(zn), kappa)))
    out = 0.0
    for s in np.array_split(np.arange(len(samples)), 20):
        pd = pdet_true(samples[s, 0][:, None], samples[s, 1][:, None], zn[None, :])
        out += np.sum(w[s] * np.sum(pd * pz[None, :], 1) * dz)
    return out


def main():
    rng = np.random.default_rng(7)
    n = 20000
    m1 = np.exp(rng.normal(np.log(30.0), 0.3, n)); q = rng.uniform(0.3, 1.0, n)
    samples = np.stack([m1, q * m1, np.zeros(n), np.zeros(n)], 1)
    samples[:, 0] = np.clip(samples[:, 0], 2.5, 95.0); samples[:, 1] = np.clip(samples[:, 1], 2.5, 95.0)
    log_w = np.full(n, -np.log(n)); kappa = 2.7
    truth = exact_mu_over_T(samples, np.exp(log_w), kappa) * T_S / S.JULIAN_YEAR_S
    rows = []
    for seed in (1, 2, 3, 4):
        path = OUT / ("synthetic_injections_seed%d.hdf5" % seed)
        write_file(path, seed)
        inj = S.load_injections(path)
        g1 = S.check_draw_densities(inj)
        grid = S.RunGrid(inj, GEOM, "pastro_any>0.5", label="synthetic-O3a")
        gp = OUT / ("synthetic_grid_seed%d.npz" % seed)
        grid.save(gp)
        r = grid.mu_neff(samples, log_w, kappa)
        sel = NP.ZSelection(str(gp))
        mu_zsel = sel.T_obs_years * float(jnp.sum(jnp.exp(log_w) * sel.xi(jnp.asarray(samples), kappa)))
        rows.append(dict(seed=seed, g1_pass=g1["pass"], n_found=grid.n_found, mu=r["mu"],
                         sigma_mu=r["sigma_mu"], n_eff=r["n_eff"], mu_via_ZSelection=mu_zsel,
                         identity_relerr=abs(mu_zsel / r["mu"] - 1), truth=truth,
                         pull=(r["mu"] - truth) / r["sigma_mu"]))
        # synthetic files are kept (workspace rule: delete nothing)
        print(json.dumps(rows[-1]), flush=True)
    mus = np.array([x["mu"] for x in rows])
    summ = dict(truth=truth, mean_mu=float(mus.mean()), sd_mu_seeds=float(mus.std(ddof=1)),
                mean_sigma_mu=float(np.mean([x["sigma_mu"] for x in rows])),
                bias_rel=float(mus.mean() / truth - 1),
                identity_ok=all(x["identity_relerr"] < 1e-8 for x in rows),
                g1_ok=all(x["g1_pass"] for x in rows),
                within=all(abs(x["mu"] - truth) < 3 * x["sigma_mu"] + 0.02 * truth for x in rows))
    summ["pass"] = bool(summ["identity_ok"] and summ["g1_ok"] and summ["within"])
    (OUT / "selftest_summary.json").write_text(json.dumps(dict(rows=rows, summary=summ), indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
