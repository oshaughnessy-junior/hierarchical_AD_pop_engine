"""Small synthetic universe: an evolving star-cluster population on the past light cone.

    python demo/lightcone/star_cluster_universe.py --n-env 1000 [--pdet GRID.npz]

Runs one bank of clusters, then changes the cosmic history without running it again.
The cluster scaling relations and every number in ``THETA`` and ``FIDUCIAL`` are
illustrative, not fits. ``GRID.npz`` holds ``m1_grid``, ``m2_grid``, ``z_grid`` and
``pdet`` with axes in that order.
"""

import argparse
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from hierarchical_ad_pop_engine.contracts import flatten
from hierarchical_ad_pop_engine.lightcone import (
    ClockedCoagulation,
    EnvironmentPopulation,
    LightCone,
    LogNormal,
    LogNormalPeakRate,
    MadauRate,
    PowerLaw,
    draw_catalog,
    star_cluster_batch,
)

THETA = dict(m_min=5.0, m_max=40.0, alpha=2.3, chi_max=0.2, kernel_a=0.0, kernel_b=2.0)


def population(index=-2.0, mu_r=np.log(1.5), slope_r=-0.5):
    """Cluster masses and half-mass radii; clusters form more compact at high z."""
    return EnvironmentPopulation((
        PowerLaw("mass", index, 1e4, 1e8), LogNormal("r_half", mu_r, 0.5, slope=slope_r)))


# Unit formation rate at z = 0, so every rate scales to any normalisation.
CONE = dict(z_max=2.0, n_z=32)
FIDUCIAL = LightCone(MadauRate(0.0), population(), **CONE)


def load_pdet(path):
    d = np.load(path, allow_pickle=True)
    axes = [jnp.asarray(d[k]) for k in ("m1_grid", "m2_grid", "z_grid")]
    table = jnp.asarray(d["pdet"])

    def pdet(atoms, z):
        xs = (atoms.m1, atoms.m2, jnp.broadcast_to(z, atoms.m1.shape))
        index = [jnp.interp(x, a, jnp.arange(a.size, dtype=a.dtype)) for x, a in zip(xs, axes)]
        return jnp.where(z > axes[2][-1], 0.0, map_coordinates(table, index, order=1))

    return pdet


def build_bank(n_env, n_max, key):
    # Propose clusters flat in log mass, so that rare massive clusters are resolved.
    k_env, k_run = jax.random.split(key)
    proposal = EnvironmentPopulation((
        PowerLaw("mass", -1.0, 1e4, 1e8), LogNormal("r_half", np.log(1.0), 0.8)))
    x, log_q = proposal.sample(k_env, jnp.zeros(n_env))
    env = star_cluster_batch(x["mass"], x["r_half"], log_q)
    solver = ClockedCoagulation(n_max=n_max)
    # Batches of similar cost: a batch runs until its slowest member is done.
    cost = jnp.minimum(env.n_bh, n_max) * jnp.exp(env.log_rate_const) * env.n_bh
    order = jnp.argsort(cost)
    env = jax.tree_util.tree_map(lambda a: a[order], env)
    return env, flatten(eqx.filter_jit(solver.solve)(THETA, env, k_run))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-env", type=int, default=1000)
    p.add_argument("--n-max", type=int, default=256)
    p.add_argument("--pdet")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    env, atoms = build_bank(args.n_env, args.n_max, jax.random.PRNGKey(args.seed))
    atoms = jax.block_until_ready(atoms)
    live = np.isfinite(atoms.log_w)
    print(f"bank: {args.n_env} clusters, {live.sum()} mergers, {time.time() - t0:.1f} s")
    atoms = jax.tree_util.tree_map(lambda a: a[live], atoms)
    pdet = load_pdet(args.pdet) if args.pdet else lambda a, z: 1.0 * (a.m1 > 0)

    hier = jnp.maximum(atoms.gen1, atoms.gen2) > 1
    cuts = {"all": None, "hierarchical": hier, "m1 > 60": atoms.m1 > 60.0}
    z = jnp.array([0.0, 0.5, 1.0, 2.0])
    scenarios = {
        "fiducial: formation follows star formation": FIDUCIAL,
        "no delays": LightCone(MadauRate(0.0), population(), delays=False, **CONE),
        "no size evolution": LightCone(MadauRate(0.0), population(slope_r=0.0), **CONE),
        "formation peaked at z = 3.2": LightCone(
            LogNormalPeakRate(0.0, 3.2, 1.0), population(), **CONE),
    }
    for name, cone in scenarios.items():
        rates = {k: np.asarray(cone.merger_rate(atoms, env, z, s)) for k, s in cuts.items()}
        ess = {k: np.asarray(cone.rate_ess(atoms, env, z[:1], s))[0] for k, s in cuts.items()}
        det = {k: float(cone.expected_count(
            atoms, env, lambda a, zz, s=s: pdet(a, zz) * (1.0 if s is None else s)))
            for k, s in cuts.items()}
        print(f"\n{name}")
        for k in cuts:
            print(f"  {k:13s} R(z)/R_all(0) = {np.round(rates[k] / rates['all'][0], 4)}"
                  f"  detected fraction of total = {det[k] / det['all']:.4f}"
                  f"  effective clusters at z=0: {ess[k]:.0f}")
    n_eff, mean = FIDUCIAL.proposal_check(env, jnp.array([0.5, 3.2, 8.0]))
    print(f"\nproposal check: effective clusters {np.round(n_eff)}, mean p/q {np.round(mean, 3)}")

    @jax.jit
    def value_and_grad(x):
        def f(x):
            cone = LightCone(MadauRate(0.0, kappa=x[0], z_peak=x[1]),
                             population(x[2], x[3], x[4]), **CONE)
            return jnp.log(cone.expected_count(atoms, env, pdet))
        return jax.value_and_grad(f)(x)

    x = jnp.array([2.7, 1.9, -2.0, np.log(1.5), -0.5])
    jax.block_until_ready(value_and_grad(x))
    t0 = time.time()
    _, g = jax.block_until_ready(value_and_grad(x))
    print(f"\nd ln N_det / d(kappa, z_peak, mass index, mu_r, slope_r) = {np.round(g, 3)}"
          f"  ({time.time() - t0:.2f} s for value and gradient)")
    # Scale the formation rate so that the catalog holds about 300 detections.
    scale = 300.0 / float(FIDUCIAL.expected_count(atoms, env, pdet))
    cat = draw_catalog(FIDUCIAL, atoms, env, seed=args.seed, t_obs=scale, pdet=pdet)
    print(f"catalog: {len(cat['z'])} detections, median z {np.median(cat['z']):.2f}, "
          f"{np.mean(np.maximum(cat['gen1'], cat['gen2']) > 1):.3f} hierarchical, "
          f"{len(np.unique(cat['env_index']))} distinct source clusters")


if __name__ == "__main__":
    main()
