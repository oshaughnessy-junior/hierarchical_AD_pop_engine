"""Time the cascade over many environments: one vmapped call against a Python loop.

    PYTHONPATH=src:. python demo/batch_timing.py batch|loop|old N_ENV [GROUP]

Prints seconds per call after compilation, for the atoms and for the gradient of a mass
summary with respect to four population parameters, and the peak memory of the process.
``old`` loops over the earlier cascade, one call per escape speed.
"""

import resource
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from hierarchical_ad_pop_engine.cascade.pair_flow import PairFlowSolver  # noqa: E402
from hierarchical_ad_pop_engine.contracts import EnvBatch  # noqa: E402
from hierarchical_ad_pop_engine.spin_orientation import Isotropic  # noqa: E402

FIXED = dict(m_min=5.0, m_max=70.0, chi_loc=0.0, chi_scale=0.1)
X = jnp.asarray([20.0, 10.0, 0.0, 2.0])  # mu, sigma, kernel_a, kernel_b


def timed(f, *args):
    jax.block_until_ready(f(*args))
    runs = []
    for _ in range(3):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        runs.append(time.perf_counter() - t)
    return float(np.median(runs))


def main(mode, n_env, group=32):
    speeds = jnp.geomspace(30.0, 1500.0, n_env)
    solver = PairFlowSolver(orientation=Isotropic.default(), batch=group)

    def new(x, v):
        theta = FIXED | dict(mu=x[0], sigma=x[1], kernel_a=x[2], kernel_b=x[3])
        one = jnp.ones_like(v)
        env = EnvBatch(v_esc=v, n_bh=200 * one, log_rate_const=np.log(2e-3) * one, log_q=0 * one)
        a = solver.solve(theta, env, jax.random.PRNGKey(0))
        return jnp.sum(jnp.exp(a.log_w) * a.m1)

    def old(x, v):
        import red_team.backup_particle_mc as mc

        cfg = mc.MCConfig(
            mu_natal=x[0], sigma_natal=x[1], m_min=5.0, m_max=70.0, natal_spin_loc=0.0,
            natal_spin_scale=0.1, kernel_a=x[2], kernel_b=x[3], v_esc=v[0], n_seed=1024,
            depletion_fraction=0.5, orientation=Isotropic.default(),
        )
        o = mc.particle_mc_jax_soft(cfg, jax.random.PRNGKey(0))
        return jnp.nansum(o["w_mergers"] * jnp.nan_to_num(o["mergers"][:, 0]))

    f = old if mode == "old" else new
    value, grad = jax.jit(f), jax.jit(jax.grad(f))
    if mode == "batch":
        t = [timed(g, X, speeds) for g in (value, grad)]
    else:
        t = [timed(lambda x: [g(x, v[None]) for v in speeds], X) for g in (value, grad)]
    gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{mode} {n_env}: value {t[0]:.3f} s, gradient {t[1]:.3f} s, peak {gb:.2f} GB")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
