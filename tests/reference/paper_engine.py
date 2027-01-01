"""Small cascades that pin the behaviour of the engine at 1059af0.

They record what that engine does, including its known recoil, radiated-mass and
low-occupancy errors, so that a refactor can be shown to change nothing. They are
not physically correct reference values. Natal populations are synthetic.

Regenerate from a checkout of 1059af0 (64-bit, CPU):

    PYTHONPATH=src:. python <this file> OUTPUT.npz
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

COMMIT = "1059af0"
N_SEED = 400
KEYS = (11, 202)

# name: (exchange mode, pairing, orientation, escape speed in km/s, depletion)
CASES = {
    "pair_iso_1000": (0, "eta", "iso", 1000.0, 0.45),
    "pair_iso_300": (0, "eta", "iso", 300.0, 0.45),
    "pair_iso_1000_deep": (0, "eta", "iso", 1000.0, 0.80),
    "exchange_iso_1000": (1, "q", "iso", 1000.0, 0.45),
    "exchange_iso_300": (1, "q", "iso", 300.0, 0.45),
    "geta_iso_1000": (0, "geta", "iso", 1000.0, 0.45),
    "pair_fisher3_1000": (0, "eta", "fisher", 1000.0, 0.45),
    "exchange_fisher3_300": (1, "q", "fisher", 300.0, 0.45),
    "pair_aligned_300": (0, "q", "aligned", 300.0, 0.45),
}


def simulate(name, key):
    """Run one case. This is the only function that knows the engine's interface."""
    import red_team.backup_particle_mc as mc
    from hierarchical_ad_pop_engine.spin_orientation import Aligned, Fisher, Isotropic

    exchange, pairing, orient, v_esc, depth = CASES[name]
    settings = dict(
        EXCHANGE_MODE=exchange, EXCHANGE_C=1.0, EXCHANGE_INTRUDER_N=1.0, SEGREGATION_N=0.0,
        RETAIN_SOFT=False, RETAIN_TAU=50.0, ETA_KERNEL=pairing == "eta",
        KERNEL_GETA_ON=pairing == "geta", KERNEL_GETA_FORM="lor", KERNEL_GETA_ETA0=0.23,
        KERNEL_GETA_W=0.03, KERNEL_GETA_FLOOR=0.0,
    )
    old = {k: getattr(mc, k) for k in settings}
    model = {"iso": Isotropic.default, "fisher": lambda: Fisher.default(3.0), "aligned": Aligned}
    try:
        for k, v in settings.items():
            setattr(mc, k, v)
        cfg = mc.MCConfig(
            mu_natal=10.0, sigma_natal=6.0, m_min=5.0, m_max=45.0,
            natal_spin_loc=0.0, natal_spin_scale=0.15, kernel_a=0.0, kernel_b=2.0,
            v_esc=v_esc, n_seed=N_SEED, depletion_fraction=depth,
            orientation=model[orient](), orientation_key_seed=9001,
        )
        out = mc.particle_mc_jax_soft(cfg, jax.random.PRNGKey(key))
    finally:
        for k, v in old.items():
            setattr(mc, k, v)
    use = np.asarray(out["step_active"]) > 0
    return {
        # m1, m2, chi1, chi2, gen1, gen2, retained fraction
        "mergers": np.asarray(out["mergers"])[use, :7],
        "kick": np.asarray(out["v_kicks"])[use],
        "weight": np.asarray(out["w_mergers"])[use],
        "depletion": np.asarray(out["stats"]["depletion"]),
    }


def main(path):
    jax.config.update("jax_enable_x64", True)
    data = {f"{c}/{k}/{n}": v for c in CASES for k in KEYS for n, v in simulate(c, k).items()}
    np.savez_compressed(path, **data, commit=COMMIT, jax=jax.__version__)


if __name__ == "__main__":
    main(sys.argv[1])
