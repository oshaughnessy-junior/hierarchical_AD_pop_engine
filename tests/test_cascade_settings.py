"""The cascade options are an object, and the old module globals still work."""

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import red_team.backup_particle_mc as bpm  # noqa: E402
from hierarchical_ad_pop_engine.cascade import CascadeSettings  # noqa: E402

CFG = bpm.MCConfig(
    mu_natal=15.0, sigma_natal=8.0, m_min=5.0, m_max=70.0, natal_spin_loc=0.0,
    natal_spin_scale=0.1, kernel_a=0.0, kernel_b=2.0, v_esc=400.0, n_seed=100,
    depletion_fraction=0.5,
)


def _run(settings=None):
    return bpm.particle_mc_jax_soft(CFG, jax.random.PRNGKey(3), settings=settings)["mergers"]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"kernel_geta_on": True, "kernel_geta_form": "lor", "kernel_geta_eta0": 0.23},
        {"exchange_mode": 1, "retain_soft": True, "retain_tau": 80.0},
    ],
)
def test_object_and_globals_give_identical_mergers(options, monkeypatch):
    from_object = _run(CascadeSettings(**options))
    for name, value in options.items():
        monkeypatch.setattr(bpm, name.upper(), value)
    np.testing.assert_array_equal(from_object, _run())


def test_two_settings_in_one_jitted_process():
    f = jax.jit(lambda s: jnp.nansum(_run(s)[:, 0]))
    plain, exchange = CascadeSettings(), CascadeSettings(exchange_mode=1)
    first = float(f(plain))
    assert float(f(exchange)) != first
    assert float(f(plain)) == first


def test_gradient_reaches_a_setting():
    def f(c):
        s = CascadeSettings(exchange_mode=1, exchange_c=c)
        return bpm.particle_mc_jax_soft(CFG, jax.random.PRNGKey(3), settings=s)["w_mergers"].sum()

    assert np.isfinite(float(jax.grad(f)(0.5)))


def test_retain_all_keeps_every_remnant():
    settings = CascadeSettings(retain_all=True)
    slow, fast = (
        bpm.particle_mc_jax_soft(
            dataclasses.replace(CFG, v_esc=v), jax.random.PRNGKey(3), settings=settings
        )["mergers"]
        for v in (1.0, 1e6)
    )
    np.testing.assert_array_equal(slow, fast)
    assert np.nanmin(slow[:, 6]) == 1.0


def test_warns_when_the_depletion_target_is_missed():
    cfg = dataclasses.replace(CFG, depletion_fraction=0.95)
    with pytest.warns(UserWarning, match="short of the requested"):
        out = bpm.particle_mc_jax_soft(cfg, jax.random.PRNGKey(3), n_steps_mult=3.0)
    assert out["stats"]["depletion"] < 0.94
    # Inside jit nothing can be raised, so the achieved depletion is returned instead.
    jitted = jax.jit(lambda k: bpm.particle_mc_jax_soft(cfg, k)["stats"]["depletion"])
    assert np.isfinite(jitted(jax.random.PRNGKey(3)))
