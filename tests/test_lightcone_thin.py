"""Bank thinning: unbiased rates, a protected tail, and gradients through the survivors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hierarchical_ad_pop_engine.contracts import EnvBatch, MergerAtoms
from hierarchical_ad_pop_engine.lightcone import (
    EnvironmentPopulation,
    LightCone,
    LogNormal,
    LogNormalPeakRate,
    MadauRate,
    check_thinning,
    thin,
)

N_ENV, PER_ENV = 300, 60
Z = jnp.array([0.0, 1.0])


@pytest.fixture(autouse=True)
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def cone(median, history=None):
    return LightCone(
        MadauRate(0.0) if history is None else history,
        EnvironmentPopulation((LogNormal("v_esc", jnp.log(median), 0.6),)), n_z=16)


@pytest.fixture
def bank():
    rng = np.random.default_rng(0)
    proposal = LogNormal("v_esc", jnp.log(200.0), 1.0)
    v = jnp.asarray(np.exp(rng.normal(np.log(200.0), 1.0, N_ENV)))
    zero = jnp.zeros(N_ENV)
    env = EnvBatch(v, zero + 100.0, zero, proposal.log_prob(v, 0.0))
    n = N_ENV * PER_ENV
    m1 = np.minimum(5.0 * rng.uniform(size=n) ** (-1 / 1.5), 200.0)
    gen = 1.0 + (rng.uniform(size=n) < 0.2) + (rng.uniform(size=n) < 0.02)
    log_w = rng.normal(0.0, 1.0, n)
    log_w[::11] = -np.inf
    atoms = MergerAtoms(
        *map(jnp.asarray, (m1, 0.8 * m1, 0 * m1, 0 * m1, gen, 1.0 + 0 * gen,
                           10 ** rng.uniform(-2, 1, n), log_w,
                           np.repeat(np.arange(N_ENV), PER_ENV))))
    return env, atoms


def test_rates_are_unbiased_and_errors_are_honest(bank):
    env, atoms = bank
    references = [cone(150.0), cone(300.0)]
    outside = cone(220.0, LogNormalPeakRate(0.0, 3.0, 1.5))
    pulls = []
    for seed in range(16):
        thinned = thin(atoms, env, references, 2000, seed)
        check = check_thinning(atoms, thinned, env, outside, Z)
        pulls.append((check.ratio[:2] - 1) / check.error[:2])
    mean, spread = np.mean(pulls, 0), np.std(pulls, 0)
    assert np.all(np.abs(mean) < 4 * spread / np.sqrt(16))
    # Systematic sampling may do better than the quoted error, never much worse.
    assert np.all(spread < 1.7)


def test_tail_is_kept_and_padding_is_dropped(bank):
    env, atoms = bank
    thinned = thin(atoms, env, [cone(150.0)], 2000, 0)
    live = np.isfinite(atoms.log_w)
    certain = live & ((np.asarray(atoms.m1) > 60) | (np.asarray(atoms.gen1) >= 3))
    assert 0 < certain.sum() < 1500
    assert set(np.flatnonzero(certain)) <= set(np.asarray(thinned.index))
    assert np.all(live[np.asarray(thinned.index)])
    assert thinned.index.size == pytest.approx(2000 + certain.sum(), abs=2)
    assert float(thinned.inclusion.min()) >= 0.01
    np.testing.assert_allclose(
        check_thinning(atoms, thinned, env, cone(220.0), Z).ratio[2], 1.0, rtol=1e-12)


def test_asking_for_everything_changes_nothing(bank):
    env, atoms = bank
    thinned = thin(atoms, env, [cone(150.0)], 10**6, 0)
    assert thinned.index.size == np.isfinite(atoms.log_w).sum()
    np.testing.assert_allclose(
        cone(220.0).merger_rate(thinned.atoms, env, Z), cone(220.0).merger_rate(atoms, env, Z))


def test_gradient_through_survivors_treats_inclusion_as_constant(bank):
    env, atoms = bank
    thinned = thin(atoms, env, [cone(150.0)], 2000, 0)

    def rate(x):
        # A stand-in for solver output that depends on a population parameter.
        full = eqx.tree_at(lambda a: a.log_w, atoms, atoms.log_w + x * jnp.log(atoms.m1))
        return jnp.sum(cone(220.0).merger_rate(thinned.apply(full), env, Z))

    numeric = (rate(1e-5) - rate(-1e-5)) / 2e-5
    assert float(jax.grad(rate)(0.0)) == pytest.approx(float(numeric), rel=1e-6)


def test_extreme_and_zero_reference_shares():
    from hierarchical_ad_pop_engine.lightcone.thin import _inclusion

    v = np.array([1., 1e-320, 0., 0.])
    for budget in (1.5, 3.):
        with np.errstate(over="raise", invalid="raise"):
            p = _inclusion(v, budget, 0.01)
        assert p.sum() == pytest.approx(budget)
        assert np.all((p >= 0.01) & (p <= 1.))
