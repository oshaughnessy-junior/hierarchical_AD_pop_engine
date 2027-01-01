"""Check CMC counts and independently refit the three total-loss coefficients.

Input: unmodified Agrawal et al. CMC merger lists, doi:10.5281/zenodo.20739155
(CC BY 4.0). See docs/LIGHTCONE.md for the sample and model assumptions.
"""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hierarchical_ad_pop_engine.lightcone import CMC_PAIRING, ClockedCoagulation, cmc_cluster_batch

FILES = {"old": "5f66098ecd1b4fe4d1e2e35e2d220920", "new": "c113dca056a2296b7acdefa41d1c0364"}


def load(path, version):
    # Check against the file metadata in the Zenodo release.
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != FILES[version]:
        raise ValueError(f"unexpected {version} grid file: {path}")
    return np.loadtxt(path, usecols=(0, 1, 3, 4, 5, 8, 9, 12, 13))


def check(old, new, simulate):
    data = np.vstack([load(old, "old"), load(new, "new")])
    # Model 3 has no listed ejected mergers. Compare the same time horizon as the solver.
    rows = data[(data[:, 0] != 3) & (data[:, 4] <= 13800)]
    ids, first, counts = np.unique(rows[:, 0], return_index=True, return_counts=True)
    radius, z, size = rows[first, 1:4].T
    # The two Colossus entries use 1 in the size column. Adopt the 10^7-star
    # interpretation of the calibration, rather than 1 x 10^5.
    stars = np.where(np.isin(ids, [149, 177]), 1e7, size * 1e5)
    env = cmc_cluster_batch(0.603 * stars, 0.82 * radius, np.zeros_like(z), metallicity=z)
    x = env.extras
    duration = x["t_expand"] * np.log1p(13.8 / x["t_expand"])
    removed = env.n_bh * -np.expm1(-x["removal_rate"] * duration)
    pred = removed / x["removed_per_merger"]
    selected = counts >= 20
    within = np.abs(pred / counts - 1) <= 0.3
    print(f"{len(ids)} models, {within[selected].sum()}/{selected.sum()} within 30%")
    design = np.column_stack((np.ones_like(z), np.log(env.v_esc / 100), np.log(z / 2e-4)))
    log_d = np.log(removed / counts)
    fit = np.linalg.lstsq(design[selected], log_d[selected], rcond=None)[0]
    print("Independent log-linear fit (D0, speed slope, Z slope)", np.exp(fit[0]), *fit[1:])
    if not simulate:
        return

    theta = dict(alpha=0.6, m_min=5., m_max=40.5, chi_max=0., **CMC_PAIRING)
    solve = jax.jit(ClockedCoagulation(n_max=1024).solve)
    grid = [(8e5, 2), (8e5, 1), (8e5, .5), (1.6e6, 1), (1.6e6, .5), (3.2e6, 1), (1e7, 2)]
    print("Stars, radius, model and CMC remnant %, model and CMC heavy %")
    for i, (n, r) in enumerate(grid):
        full = jnp.ones(64)
        batch = cmc_cluster_batch(.603 * n * full, .82 * r * full, 0 * full, metallicity=.0006)
        a = solve(theta, batch, jax.random.PRNGKey(i))
        w = np.exp(a.log_w)
        use = ids[(stars == n) & (radius == r) & (z <= .002)]
        sample = rows[np.isin(rows[:, 0], use)]
        print(n, r, 100 * np.average(np.maximum(a.gen1, a.gen2) > 1, weights=w),
              100 * np.mean(sample[:, 7:9].max(axis=1) > 1),
              100 * np.average(a.m1 > 60, weights=w),
              100 * np.mean(sample[:, 5:7].max(axis=1) > 60), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--simulate", action="store_true")
    jax.config.update("jax_enable_x64", True)
    check(**vars(parser.parse_args()))
