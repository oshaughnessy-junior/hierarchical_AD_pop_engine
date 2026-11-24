"""Per-run injection selection grids for the native4d population code (draft, not yet gated).

Builds pdet(m1, m2, z) on the refinedz node geometry from one run's public injection summary
(GWTC-3 O3 format, Zenodo 10.5281/zenodo.5546676, LIGO-T2100113), so that the result loads
with native4d_population.ZSelection unchanged. Several runs combine into one grid

    P_comb = sum_r (f_r T_r / T_ref) P_r,   metadata T_obs_years = T_ref,

which gives mu = R sum_r f_r T_r E_pop[xi_r,kappa] through the existing HybridPoissonLikelihood.
f_r is the fraction of run r's catalog events that enter the likelihood (1 when every event
enters, by 4D fit or by 3D NAL fallback).

Estimator (cloud-in-cell on the trilinear basis that ZSelection interpolates with):

    P[a,b,k] = sum_found hat_a(m1) hat_b(m2) hat_k(z) / (N_gen p_draw(m1, m2) p_draw(z) A_a A_b B_k),

A, B the integrals of the hat functions. Each injection is deposited at (m1, m2) and (m2, m1),
so the table is symmetric and correct on the diagonal; ZSelection.xi orders masses before reading.
p_draw(m1, m2) and p_draw(z) are the factored source-frame draw densities of a subpopulation file
(mass1_source_mass2_source_sampling_pdf, redshift_sampling_pdf). Spins and extrinsic parameters
are marginalized at their injected distribution, as in the current GWTC-5 grid.

mu is linear in the injections, so its Monte Carlo variance is exact per population
(mu_neff). Gate: N_eff >= 4 N_obs (Farr 2019).
"""
import hashlib
import json
import math

import numpy as np

PIPELINES = ("cwb", "gstlal", "mbta", "pycbc_bbh", "pycbc_hyperbank")
JULIAN_YEAR_S = 365.25 * 86400.0
RUNS = {  # GPS span of the per-run files in Zenodo 5546676 (from the file names)
    "O3a": dict(gps_start=1238166018, duration_s=15843600),
    "O3b": dict(gps_start=1256655642, duration_s=12905976),
}
# Documented BBH subpopulation draw distribution (o3-sensitivity-estimates.md)
BBHPOP = dict(min_mass1=2.0, max_mass1=100.0, pow_mass1=-2.35, min_mass2=2.0, pow_mass2=1.0,
              max_spin=0.998, max_z=1.9, pow_z=1.0)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- reading ---------------------------------------------------------------------
def load_injections(path):
    """Read one injection summary. Returns dict of arrays plus 'attrs'. Masses are source frame."""
    import h5py
    keys = ["mass1_source", "mass2_source", "redshift", "gps_time", "sampling_pdf",
            "mass1_source_mass2_source_sampling_pdf", "redshift_sampling_pdf",
            "spin1x_spin1y_spin1z_sampling_pdf", "spin2x_spin2y_spin2z_sampling_pdf",
            "mixture_weight", "optimal_snr_net", "spin1z", "spin2z"]
    keys += ["%s_%s" % (s, p) for p in PIPELINES for s in ("ifar", "pastro")]
    out = {}
    with h5py.File(path, "r") as f:
        g = f["injections"]
        for k in keys:
            if k in g:
                out[k] = np.asarray(g[k][:])
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()}
        for k, v in f.attrs.items():
            attrs.setdefault(k, v.item() if hasattr(v, "item") else v)
    out["attrs"] = attrs
    return out


def found_mask(inj, criterion="pastro_any>0.5"):
    """'pastro_any>0.5' (GWTC-2.1 catalog membership) or 'ifar_any>1' (FAR < 1/yr, GWTC-3 pop)."""
    if criterion == "pastro_any>0.5":
        cols = [inj["pastro_" + p] for p in PIPELINES if "pastro_" + p in inj]
        return np.any(np.stack(cols) > 0.5, 0)
    if criterion == "ifar_any>1":
        cols = [inj["ifar_" + p] for p in PIPELINES if "ifar_" + p in inj]
        return np.any(np.stack(cols) > 1.0, 0)
    raise ValueError(criterion)


# ---- gate G1: draw densities ----------------------------------------------------------
def _log_dvc_dz(z, H0=67.9, Om0=0.3065):
    """log dVc/dz per steradian [Mpc^3], flat LCDM without radiation (the release cosmology)."""
    zt = np.linspace(0.0, max(3.0, float(np.max(z)) + 0.1), 30001)
    E = np.sqrt(Om0 * (1 + zt) ** 3 + 1 - Om0)
    dc = np.concatenate([[0.0], np.cumsum(np.diff(zt) * 0.5 * (1 / E[1:] + 1 / E[:-1]))]) * 299792.458 / H0
    dcz = np.interp(z, zt, dc)
    return np.log(299792.458 / H0) + 2 * np.log(np.maximum(dcz, 1e-300)) - 0.5 * np.log(Om0 * (1 + z) ** 3 + 1 - Om0)


def bbhpop_log_pm(m1, m2, d=BBHPOP):
    a, lo, hi = d["pow_mass1"], d["min_mass1"], d["max_mass1"]
    lp1 = a * np.log(m1) - np.log((hi ** (a + 1) - lo ** (a + 1)) / (a + 1))
    b, lo2 = d["pow_mass2"], d["min_mass2"]
    lp2 = b * np.log(m2) - np.log((m1 ** (b + 1) - lo2 ** (b + 1)) / (b + 1))
    return lp1 + lp2


def bbhpop_log_pz(z, d=BBHPOP):
    zt = np.linspace(0, d["max_z"], 20001)
    f = np.exp(_log_dvc_dz(zt) + (d["pow_z"] - 1) * np.log1p(zt))
    norm = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(zt))
    return _log_dvc_dz(z) + (d["pow_z"] - 1) * np.log1p(z) - np.log(norm)


def check_draw_densities(inj, rtol=1e-4):
    """G1. Factored densities multiply to sampling_pdf; mass and z densities match the document.
    The redshift check is up to a constant (4 pi and normalization conventions), reported."""
    pm = inj["mass1_source_mass2_source_sampling_pdf"]; pz = inj["redshift_sampling_pdf"]
    prod = pm * pz * inj["spin1x_spin1y_spin1z_sampling_pdf"] * inj["spin2x_spin2y_spin2z_sampling_pdf"]
    r_joint = prod / inj["sampling_pdf"]
    r_m = np.exp(np.log(pm) - bbhpop_log_pm(inj["mass1_source"], inj["mass2_source"]))
    r_z = np.exp(np.log(pz) - bbhpop_log_pz(inj["redshift"]))
    rep = dict(joint_ratio=[float(r_joint.min()), float(r_joint.max())],
               mass_ratio=[float(r_m.min()), float(r_m.max())],
               z_ratio=[float(r_z.min()), float(r_z.max())],
               mixture_weight=None if "mixture_weight" not in inj else
               [float(inj["mixture_weight"].min()), float(inj["mixture_weight"].max())])
    rep["pass"] = bool(np.allclose(r_joint, 1, rtol=rtol) and np.allclose(r_m, 1, rtol=rtol)
                       and np.ptp(r_z) / np.mean(r_z) < rtol
                       and (rep["mixture_weight"] is None or np.allclose(inj["mixture_weight"], 1)))
    return rep


# ---- trilinear cloud-in-cell ------------------------------------------------------------
def _hat(nodes, x):
    """Left node index and right weight for linear interpolation on nodes (clamped)."""
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    t = np.clip((x - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)
    return i, t


def _hat_area(nodes):
    d = np.diff(nodes)
    return np.concatenate([[d[0] / 2], (d[:-1] + d[1:]) / 2, [d[-1] / 2]])


def _deposits(mg, zg, m1, m2, z):
    """Flat node indices (n, 16) and weights (n, 16): 8 trilinear corners x 2 mass orderings."""
    n = len(mg); nz = len(zg)
    iz, tz = _hat(zg, z)
    idx, wts = [], []
    for a, b in ((m1, m2), (m2, m1)):
        ia, ta = _hat(mg, a); ib, tb = _hat(mg, b)
        for da, wa in ((0, 1 - ta), (1, ta)):
            for db, wb in ((0, 1 - tb), (1, tb)):
                for dz, wz in ((0, 1 - tz), (1, tz)):
                    idx.append(((ia + da) * n + (ib + db)) * nz + (iz + dz)); wts.append(wa * wb * wz)
    return np.stack(idx, 1), np.stack(wts, 1)


class RunGrid:
    """pdet(m1, m2, z) for one run on the node geometry of an existing refinedz grid."""

    def __init__(self, inj, geometry_npz, criterion, T_obs_years=None, label="O3a", n_gen=None):
        g = np.load(geometry_npz, allow_pickle=True)
        self.mg = np.asarray(g["m1_grid"], float); self.zg = np.asarray(g["z_grid"], float)
        assert np.allclose(self.mg, np.asarray(g["m2_grid"]))
        self.label, self.criterion = label, criterion
        at = inj["attrs"]
        self.n_gen = int(n_gen if n_gen is not None else at["total_generated"])
        self.T = float(T_obs_years if T_obs_years is not None else at["analysis_time_s"] / JULIAN_YEAR_S)
        f = found_mask(inj, criterion)
        m1, m2, z = inj["mass1_source"][f], inj["mass2_source"][f], inj["redshift"][f]
        self.u = 1.0 / (self.n_gen * inj["mass1_source_mass2_source_sampling_pdf"][f] * inj["redshift_sampling_pdf"][f])
        self.idx, self.w = _deposits(self.mg, self.zg, m1, m2, z)
        A = _hat_area(self.mg); B = _hat_area(self.zg)
        self.vol = (A[:, None, None] * A[None, :, None] * B[None, None, :]).ravel()
        self.n_found = int(f.sum()); self.n_stored = int(len(f))
        self.cover = dict(m1_max=float(inj["mass1_source"].max()), z_max=float(inj["redshift"].max()),
                          found_z_max=float(z.max()), found_m1_max=float(m1.max()))
        shape = (len(self.mg), len(self.mg), len(self.zg))
        s1 = np.zeros(np.prod(shape)); s2 = np.zeros(np.prod(shape))
        c = self.w * self.u[:, None]
        np.add.at(s1, self.idx.ravel(), c.ravel()); np.add.at(s2, self.idx.ravel(), (c ** 2).ravel())
        self.P = (s1 / self.vol).reshape(shape)
        var = np.maximum(s2 / self.vol ** 2 - (s1 / self.vol) ** 2 / self.n_gen, 0.0)
        self.sigma = np.sqrt(var).reshape(shape)

    def save(self, path, extra=None):
        meta = dict(schema="per-run-injection-selection-v1", era=self.label, T_obs_years=self.T,
                    found_definition=self.criterion, NGEN=self.n_gen, n_found=self.n_found,
                    n_stored=self.n_stored, coverage=self.cover,
                    estimator="trilinear cloud-in-cell of 1/(NGEN p_draw(m1,m2) p_draw(z)) over found "
                              "injections, symmetrized in (m1, m2); spins at injected distribution")
        meta.update(extra or {})
        np.savez(path, m1_grid=self.mg, m2_grid=self.mg, z_grid=self.zg, pdet=self.P,
                 sigma_pdet=self.sigma, metadata_json=json.dumps(meta))

    def mu_contributions(self, samples, log_w, kappa, thin=1.0):
        """Per-found-injection terms c_i with mu_r = sum c_i = thin T sum_j w_j xi(m_j).
        samples (n, >=2) source-frame (m1, m2); xi read as ZSelection.xi reads it (no floor)."""
        import native4d_population as NP
        cz = np.asarray(NP.ZSelection.zweights(_ZW(self.zg), kappa))      # c_k(kappa)
        a, b = np.asarray(samples[:, 0]), np.asarray(samples[:, 1])
        lo, hi = self.mg[0], self.mg[-1]
        m1 = np.clip(np.maximum(a, b), lo, hi); m2 = np.clip(np.minimum(a, b), lo, hi)
        n = len(self.mg); w = np.exp(np.asarray(log_w))
        G = np.zeros((n, n))
        i1, t1 = _hat(self.mg, m1); i2, t2 = _hat(self.mg, m2)
        for d1, w1 in ((0, 1 - t1), (1, t1)):
            for d2, w2 in ((0, 1 - t2), (1, t2)):
                np.add.at(G, (i1 + d1, i2 + d2), w * w1 * w2)
        G3 = (G[:, :, None] * cz[None, None, :]).ravel()
        return thin * self.T * self.u * np.sum(self.w * G3[self.idx] / self.vol[self.idx], 1)

    def mu_neff(self, samples, log_w, kappa, thin=1.0):
        c = self.mu_contributions(samples, log_w, kappa, thin)
        mu = c.sum(); var = np.sum(c ** 2) - mu ** 2 / self.n_gen
        return dict(mu=float(mu), sigma_mu=float(math.sqrt(max(var, 0.0))),
                    n_eff=float(mu ** 2 / var) if var > 0 else float("inf"))


class _ZW:
    """Minimal stand-in so ZSelection.zweights can be reused on any z node set."""

    def __init__(self, zg):
        import jax.numpy as jnp
        a, b = zg[:-1], zg[1:]; x, w = np.polynomial.legendre.leggauss(16)
        zz = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * x; ww = (b - a)[:, None] / 2 * w
        self._zz, self._ww, self._t = jnp.asarray(zz), jnp.asarray(ww), jnp.asarray((zz - a[:, None]) / (b - a)[:, None])


def combine_grids(entries, out_path, T_ref=None):
    """entries: list of dict(path=npz, thin=f_r, label=str). Same node geometry required.
    Writes P_comb = sum_r f_r T_r P_r / T_ref with T_obs_years = T_ref (default sum_r T_r)."""
    gs = [np.load(e["path"], allow_pickle=True) for e in entries]
    metas = [json.loads(str(g["metadata_json"])) for g in gs]
    for g in gs[1:]:
        for k in ("m1_grid", "m2_grid", "z_grid"):
            if not np.array_equal(g[k], gs[0][k]):
                raise ValueError("grid geometry differs in %s; rebuild on one geometry" % k)
    Ts = [float(m["T_obs_years"]) for m in metas]
    T_ref = float(T_ref if T_ref is not None else sum(Ts))
    P = sum(e.get("thin", 1.0) * T / T_ref * np.asarray(g["pdet"]) for e, g, T in zip(entries, gs, Ts))
    var = sum((e.get("thin", 1.0) * T / T_ref) ** 2 * np.asarray(g["sigma_pdet"]) ** 2
              for e, g, T in zip(entries, gs, Ts) if "sigma_pdet" in g.files)
    meta = dict(schema="combined-per-run-selection-v1", T_obs_years=T_ref,
                runs=[dict(label=e.get("label"), path=str(e["path"]), thin=e.get("thin", 1.0), T_obs_years=T,
                           found_definition=m.get("found_definition"), sha256=sha256(e["path"]))
                      for e, m, T in zip(entries, metas, Ts)])
    np.savez(out_path, m1_grid=gs[0]["m1_grid"], m2_grid=gs[0]["m2_grid"], z_grid=gs[0]["z_grid"],
             pdet=P, sigma_pdet=np.sqrt(var), metadata_json=json.dumps(meta))
    return meta


def main(argv=None):
    """G0 + G1 + build for one downloaded file. Writes OUTDIR/<label>_grid.npz and _report.json."""
    import argparse, hashlib as _h
    p = argparse.ArgumentParser()
    p.add_argument("injections"); p.add_argument("geometry_npz"); p.add_argument("outdir")
    p.add_argument("--label", default="O3a"); p.add_argument("--criterion", default="pastro_any>0.5")
    p.add_argument("--md5", required=True, help="md5 from the Zenodo record")
    a = p.parse_args(argv)
    from pathlib import Path
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    md5 = _h.md5(open(a.injections, "rb").read()).hexdigest()
    inj = load_injections(a.injections); at = inj["attrs"]
    dur = RUNS.get(a.label, {}).get("duration_s")
    g0 = dict(md5=md5, md5_ok=md5 == a.md5, sha256=sha256(a.injections), attrs=at,
              analysis_time_ok=None if dur is None else abs(float(at["analysis_time_s"]) - dur) < 1.0,
              gps_range=[float(inj["gps_time"].min()), float(inj["gps_time"].max())] if "gps_time" in inj else None)
    g1 = check_draw_densities(inj)
    rep = dict(G0=g0, G1=g1)
    if g0["md5_ok"] and g1["pass"]:
        grid = RunGrid(inj, a.geometry_npz, a.criterion, label=a.label)
        grid.save(out / ("%s_grid.npz" % a.label), extra=dict(injection_sha256=g0["sha256"], injection_md5=md5))
        rep["build"] = dict(n_found=grid.n_found, n_stored=grid.n_stored, n_gen=grid.n_gen,
                            T_obs_years=grid.T, coverage=grid.cover,
                            n_found_other_criterion=int(found_mask(inj, "ifar_any>1" if a.criterion != "ifar_any>1"
                                                                  else "pastro_any>0.5").sum()))
    (out / ("%s_report.json" % a.label)).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, default=str)[:2000])


if __name__ == "__main__":
    main()
