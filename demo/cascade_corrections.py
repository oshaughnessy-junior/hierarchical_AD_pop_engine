"""Before/after tables for the corrections to the merger cascade.

    PYTHONPATH=src:. python demo/cascade_corrections.py recoil|mass|weighting

``recoil`` and ``mass`` change one remnant fit at a time in the new cascade. ``weighting``
compares the old and new cascades with a direct simulation of individual black holes, with
every remnant kept and the old mass fit, so that only the pair weighting differs.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from hierarchical_ad_pop_engine.cascade.pair_flow import PairFlowSolver  # noqa: E402
from hierarchical_ad_pop_engine.contracts import EnvBatch  # noqa: E402
from hierarchical_ad_pop_engine.spin_orientation import Isotropic  # noqa: E402

THETA = dict(
    mu=20.0, sigma=10.0, m_min=5.0, m_max=70.0, chi_loc=0.0, chi_scale=0.1,
    kernel_a=0.0, kernel_b=2.0,
)
N_ENV = 64


def env(v_esc, n_bh=200.0, rate=2e-3):
    one = jnp.ones(N_ENV)
    return EnvBatch(v_esc=v_esc * one, n_bh=n_bh * one, log_rate_const=np.log(rate) * one,
                    log_q=0 * one)


def summary(w, gen, m1):
    """Fraction of mergers by highest generation, and above 60 solar masses."""
    return [w[gen == 2].sum() / w.sum(), w[gen >= 3].sum() / w.sum(), w[m1 > 60].sum() / w.sum()]


def remnant_fits(rows):
    print("v_esc [km/s] | fits | mergers per environment | gen 2 | gen >=3 | m1 > 60")
    for v_esc in (100.0, 300.0, 1000.0, None):
        for label, recoil, mass in rows:
            if v_esc is None:
                recoil = "none"
            solver = PairFlowSolver(
                orientation=Isotropic.default(), recoil=recoil, radiated_mass=mass
            )
            a = jax.jit(solver.solve)(THETA, env(v_esc or 1.0), jax.random.PRNGKey(0))
            w = np.exp(a.log_w)
            out = summary(w, np.maximum(a.gen1, a.gen2), np.asarray(a.m1))
            name = "no ejection" if v_esc is None else f"{v_esc:.0f}"
            cells = " | ".join(f"{x:.4f}" for x in out)
            print(f"{name} | {label} | {w.sum() / N_ENV:.1f} | {cells}")


def direct(rng, n, depletion):
    m = rng.normal(THETA["mu"], THETA["sigma"], 4 * n)
    m = list(m[(m > THETA["m_min"]) & (m < THETA["m_max"])][:n])
    g, out = [1] * n, []
    while len(m) > n * (1 - depletion):
        i, j = rng.integers(len(m), size=2)
        a, b = max(m[i], m[j]), min(m[i], m[j])
        if i == j or rng.random() > (b / a) ** THETA["kernel_b"]:
            continue
        out.append((a, max(g[i], g[j])))
        eta = a * b / (a + b) ** 2
        # The old mass fit for slowly spinning holes.
        m[i], g[i] = (a + b) * (1 - 0.27 * eta**2), max(g[i], g[j]) + 1
        m[j], g[j] = m[-1], g[-1]
        m.pop(), g.pop()
    out = np.array(out)
    return summary(np.ones(len(out)), out[:, 1], out[:, 0])


def weighting(n=1000):
    import red_team.backup_particle_mc as mc

    flow = PairFlowSolver(t_max=150.0, recoil="none", radiated_mass="legacy")
    # Enough time to pass every depletion below; each run is cut where it gets there.
    a = jax.jit(flow.solve)(THETA, env(1.0, n_bh=n, rate=2e-4), jax.random.PRNGKey(0))
    w, age, m1 = (np.asarray(x) for x in (np.exp(a.log_w), a.age, a.m1))
    gen = np.maximum(a.gen1, a.gen2)
    print("merged fraction | cascade | gen 2 | gen >=3 | m1 > 60 (each +- standard error)")
    for depletion in (0.3, 0.45, 0.6):
        old, new = [], []
        cfg = mc.MCConfig(
            mu_natal=20.0, sigma_natal=10.0, m_min=5.0, m_max=70.0, natal_spin_loc=0.0,
            natal_spin_scale=0.1, kernel_a=0.0, kernel_b=2.0, v_esc=1e5, n_seed=n,
            depletion_fraction=depletion,
        )

        @jax.jit
        def run(key):
            o = mc.particle_mc_jax_soft(cfg, key, n_steps_mult=20.0)
            return o["mergers"], o["w_mergers"], o["stats"]["depletion"]

        for s in range(24):
            m, weight, reached = (np.asarray(x) for x in run(jax.random.PRNGKey(s)))
            assert reached > 0.99 * depletion
            m, weight = m[weight > 0], weight[weight > 0]
            old.append(summary(weight, np.maximum(m[:, 4], m[:, 5]), m[:, 0]))
        assert w.sum(1).min() > depletion * n, "raise t_max"
        for e in range(N_ENV):
            k = np.argsort(age[e])
            k = k[np.cumsum(w[e][k]) <= depletion * n]
            new.append(summary(w[e][k], gen[e][k], m1[e][k]))
        ref = [direct(np.random.default_rng(s), n, depletion) for s in range(64)]
        for label, x in (("old", old), ("new", new), ("direct", ref)):
            x = np.array(x)
            err = x.std(0) / np.sqrt(len(x))
            cells = " | ".join(f"{v:.4f} +- {s:.4f}" for v, s in zip(x.mean(0), err))
            print(f"{depletion} | {label} | {cells}", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "recoil":
        rows = [("old kicks", "legacy", "legacy"), ("published kicks", "published", "legacy")]
        remnant_fits(rows)
    elif kind == "mass":
        rows = [("old mass", "published", "legacy"), ("published mass", "published", "published")]
        remnant_fits(rows)
    else:
        weighting()
