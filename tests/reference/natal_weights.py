"""Does importance-weighting the natal draws leave the cascade unchanged? (It does not.)

Synthetic natal masses: 0.95 N(9, 1.5) + 0.05 N(33, 4), cut to [5, 45] solar masses.
"direct" draws from that density with unit weights. "weighted" draws from an equal
mixture of it and a log-uniform density, with weights target / proposal. "resampled"
draws the same proposal, then resamples by weight back to unit weights.
All three describe the same population and should give the same mergers.

    PYTHONPATH=src:. python tests/reference/natal_weights.py
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm, truncnorm

import red_team.backup_particle_mc as mc
from hierarchical_ad_pop_engine.spin_orientation import Isotropic

LO, HI, N, KEYS, DEPTH = 5.0, 45.0, 3000, range(8), 0.45
GRID = np.linspace(LO, HI, 8001)
DX = GRID[1] - GRID[0]


def shape(m):
    return 0.95 * norm.pdf(m, 9.0, 1.5) + 0.05 * norm.pdf(m, 33.0, 4.0)


NORM = shape(GRID).sum() * DX
CDF = np.cumsum(shape(GRID)) * DX / NORM


def natal(mode, rng):
    m = np.interp(rng.random(N), CDF / CDF[-1], GRID)
    chi = truncnorm.rvs(0, 1 / 0.15, scale=0.15, size=N, random_state=rng)
    if mode == "direct":
        return m, chi, np.ones(N)
    flat = LO * (HI / LO) ** rng.random(N)
    m = np.where(rng.random(N) < 0.5, m, flat)
    p = shape(m) / NORM
    w = p / (0.5 * p + 0.5 / (m * np.log(HI / LO)))
    if mode == "resampled":
        k = rng.choice(N, N, p=w / w.sum())
        return m[k], chi[k], np.ones(N)
    return m, chi, w


def simulate(mode, key):
    m, chi, w = (jnp.asarray(x) for x in natal(mode, np.random.default_rng(key)))

    def config(proposal, weights=None):
        return mc.MCConfig(
            mu_natal=10.0, sigma_natal=50.0, m_min=LO, m_max=HI, natal_spin_loc=0.0,
            natal_spin_scale=0.15, kernel_a=0.0, kernel_b=2.0, v_esc=1000.0, n_seed=N,
            depletion_fraction=DEPTH, proposal=proposal, weight_array=weights,
            orientation=Isotropic.default(), orientation_key_seed=9001 + key)

    # Cancel the configured natal density so that the particle weight is exactly w.
    log_q = mc._natal_log_pdf_jax(m, chi, config(None))
    out = mc.particle_mc_jax_soft(config(lambda _: (m, chi, log_q), w),
                                  jax.random.PRNGKey(key), n_steps_mult=10.0)
    weight = np.asarray(out["w_mergers"] * out["step_active"])
    r = np.asarray(out["mergers"])[weight > 0]
    weight = weight[weight > 0] / weight.sum()
    gen = np.maximum(r[:, 4], r[:, 5])
    return [weight[r[:, 0] > 60].sum(), weight[gen >= 3].sum(),
            weight[r[:, 1] < 0.5 * r[:, 0]].sum(), float(out["stats"]["depletion"])]


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    mc.ETA_KERNEL = True
    print("fractions of mergers: m1>60, generation>=3, q<0.5; depletion reached")
    for mode in ("direct", "weighted", "resampled"):
        x = np.array([simulate(mode, k) for k in KEYS])
        print(f"{mode:10s}", " ".join(f"{a:.4f}+-{b:.4f}" for a, b in
                                      zip(x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5)))
