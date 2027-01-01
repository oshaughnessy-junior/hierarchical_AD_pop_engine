"""Batched cascade with a clock: exact limits, a direct simulation, gradients, batching."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from hierarchical_ad_pop_engine.cascade.pair_flow import PairFlowSolver, _react  # noqa: E402
from hierarchical_ad_pop_engine.cascade.settings import CascadeSettings  # noqa: E402
from hierarchical_ad_pop_engine.contracts import (  # noqa: E402
    EnvBatch,
    EnvironmentSolver,
    check_atoms,
)
from hierarchical_ad_pop_engine.remnants.spin import chi_rem  # noqa: E402
from hierarchical_ad_pop_engine.spin_orientation import Isotropic  # noqa: E402

THETA = {
    k: jnp.asarray(v)
    for k, v in dict(
        mu=20.0, sigma=10.0, m_min=5.0, m_max=70.0, chi_loc=0.0, chi_scale=0.1,
        kernel_a=0.0, kernel_b=2.0,
    ).items()
}
ISO = Isotropic.default()
KEY = jax.random.PRNGKey(0)


def _env(v_esc, n_bh=200.0, rate=1e-3):
    v = jnp.atleast_1d(jnp.asarray(v_esc, float))
    one = jnp.ones_like(v)
    return EnvBatch(v_esc=v, n_bh=n_bh * one, log_rate_const=jnp.log(rate) * one, log_q=0 * one)


def test_two_slot_reaction():
    o1, o2, c = 0.9, 0.4, 1.7
    dt, a, b = c / 20000, o1, o2
    for _ in range(20000):
        d = a * b * dt
        a, b = a - d, b - d
    assert float(_react(o1, o2, c)) == pytest.approx(o1 - a, rel=1e-4)
    assert float(_react(0.5, 0.5, c)) == pytest.approx(0.25 * c / (1 + 0.5 * c), rel=1e-12)
    assert float(_react(o1, o2, 1e9)) == pytest.approx(o2, rel=1e-9)


@pytest.mark.parametrize("recoil, v_esc, lost", [("none", 1.0, 1.0), ("published", 1e-9, 2.0)])
def test_flat_kernel_matches_smoluchowski(recoil, v_esc, lost):
    """``dn/dt = -lost/2 * Gamma n^2`` with every remnant kept (1) or ejected (2)."""
    theta = THETA | {"kernel_b": jnp.asarray(0.0)}
    # The error in the count falls with births / n_seed.
    solver = PairFlowSolver(t_max=10.0, recoil=recoil, births=8, n_steps=256)
    env = _env(np.full(32, v_esc))
    atoms, report = jax.jit(solver.solve_with_report)(theta, env, KEY)
    check_atoms(atoms, env)
    exact = 200.0 / (1 + lost * 200 * 1e-3 * 10 / 2)
    assert float(report.n_left.mean()) == pytest.approx(exact, rel=0.01)
    w = jnp.exp(atoms.log_w)
    assert float(w.sum(1).mean()) == pytest.approx((200 - exact) / lost, rel=0.02)
    early = jnp.where(atoms.age < 3.0, w, 0.0).sum(1).mean()
    assert float(early) == pytest.approx((200 - 200 / (1 + lost * 0.3)) / lost, rel=0.03)


def test_matches_direct_simulation():
    """Generations from a rejection-sampled simulation of 400 individual black holes."""
    n, rate, t_max = 400, 5e-3, 3.0

    def direct(rng):
        m = np.sort(rng.normal(20, 10, 4 * n)[:])
        m = list(rng.choice(m[(m > 5) & (m < 70)], n, replace=False))
        g, t, out = [1] * n, 0.0, []
        while len(m) > 1:
            size = len(m)
            t += rng.exponential(2 / (rate * size * (size - 1)))
            if t > t_max:
                break
            i, j = rng.choice(size, 2, replace=False)
            if rng.random() > (min(m[i], m[j]) / max(m[i], m[j])) ** 2:
                continue
            out.append(max(g[i], g[j]))
            # 5% radiated is close to the published fit for these masses and spins.
            m[i], g[i] = 0.95 * (m[i] + m[j]), max(g[i], g[j]) + 1
            m[j], g[j] = m[-1], g[-1]
            m.pop(), g.pop()
        return [np.sum(np.array(out) == k) for k in (1, 2)] + [np.sum(np.array(out) >= 3)]

    runs = np.array([direct(np.random.default_rng(s)) for s in range(40)], float)
    env = _env(np.full(40, 1e3), n_bh=float(n), rate=rate)
    atoms = jax.jit(PairFlowSolver(t_max=t_max, recoil="none").solve)(THETA, env, KEY)
    w, g = np.exp(atoms.log_w), np.maximum(atoms.gen1, atoms.gen2)
    flow = np.stack([(w * (g == 1)).sum(1), (w * (g == 2)).sum(1), (w * (g >= 3)).sum(1)], 1)
    err = np.hypot(runs.std(0), flow.std(0)) / np.sqrt(40)
    assert np.all(np.abs(runs.mean(0) - flow.mean(0)) < 4 * err + 0.02 * runs.mean(0))


def test_gradients_match_finite_differences():
    solver = PairFlowSolver(t_max=5.0, n_seed=128, births=8, n_steps=24, orientation=ISO)

    def f(x):
        theta = THETA | {"mu": x[0], "kernel_b": x[1], "kernel_a": x[2]}
        a = solver.solve(theta, _env(x[3]), KEY)
        return jnp.sum(jnp.exp(a.log_w) * jax.nn.sigmoid(a.m1 - 30.0) * a.age)

    f = jax.jit(f)
    x = jnp.asarray([20.0, 2.0, 0.1, 400.0])
    step = [1e-5, 1e-6, 1e-6, 1e-3]
    fd = [(f(x.at[i].add(h)) - f(x.at[i].add(-h))) / (2 * h) for i, h in enumerate(step)]
    grad = jax.grad(f)(x)
    assert np.all(np.asarray(grad) != 0)
    np.testing.assert_allclose(grad, jnp.asarray(fd), rtol=1e-3)


@pytest.mark.parametrize("orientation", [None, Isotropic.default()])
def test_batch_equals_loop_with_common_draws(orientation):
    solver = PairFlowSolver(n_seed=128, n_steps=16, common_draws=True, orientation=orientation)
    assert isinstance(solver, EnvironmentSolver)
    speeds = [30.0, 200.0, 900.0]
    batch = solver.solve(THETA, _env(speeds), KEY)
    check_atoms(batch, _env(speeds))
    for e, v in enumerate(speeds):
        one = solver.solve(THETA, _env(v), KEY)
        np.testing.assert_allclose(batch.log_w[e], one.log_w[0], rtol=1e-9)
        np.testing.assert_allclose(batch.m1[e], one.m1[0], rtol=1e-9)
    # Solving in smaller groups changes nothing, including a last group that is not full.
    grouped = dataclasses.replace(solver, batch=2).solve(THETA, _env(speeds), KEY)
    np.testing.assert_allclose(grouped.log_w, batch.log_w, rtol=1e-9)


def test_rejects_unsupported_options():
    with pytest.raises(ValueError, match="recoil"):
        PairFlowSolver(recoil="fast")
    settings = dataclasses.replace(PairFlowSolver().settings, exchange_mode=1)
    with pytest.raises(NotImplementedError):
        PairFlowSolver(settings=settings)


def test_expansion_and_mass_cutoff_from_extras():
    """With a flat kernel expansion only slows the clock: ``s = t_e log(1 + t / t_e)``."""
    theta = THETA | {"kernel_b": jnp.asarray(0.0)}
    solver = PairFlowSolver(t_max=10.0, recoil="none")
    env = _env(np.full(32, 1e3))
    one = jnp.ones(32)
    env = dataclasses.replace(env, extras={"t_expand": 2.0 * one, "m_max": 30.0 * one})
    atoms, report = jax.jit(solver.solve_with_report)(theta, env, KEY)
    s = 2.0 * np.log1p(5.0)
    assert float(report.n_left.mean()) == pytest.approx(200 / (1 + 0.1 * s), rel=0.01)
    assert 5.0 < float(atoms.age.max()) <= 10.0
    natal = jnp.where(atoms.gen1 == 1, atoms.m1, 0.0)
    assert 28.0 < float(natal.max()) <= 30.0
    # The escape speed falls with age, so fewer remnants stay than without expansion.
    slow = dataclasses.replace(env, extras={"t_expand": 1e9 * one}, v_esc=150.0 * one)
    fast = dataclasses.replace(env, extras={"t_expand": 0.05 * one}, v_esc=150.0 * one)
    kept = []
    for e in (slow, fast):
        a = PairFlowSolver(t_max=0.5, orientation=ISO).solve(theta, e, KEY)
        w = jnp.exp(a.log_w)
        kept.append(float(jnp.sum(w * (a.gen1 > 1)) / jnp.sum(w)))
    assert kept[1] < kept[0]


def test_rare_massive_natals_do_not_need_importance_weights():
    """A natal density with few massive holes, at a merged fraction of 0.45.

    The earlier cascade with a 50/50 mixture proposal and natal weights gave 0.0043 of
    mergers above 60 solar masses, against 0.0005 with direct draws.
    """
    lo, hi, n, depletion = 5.0, 45.0, 1000, 0.45

    def log_natal(theta, m):
        low = jnp.log(0.95 / 1.5) - 0.5 * ((m - 9.0) / 1.5) ** 2
        return jnp.logaddexp(low, jnp.log(0.05 / 4.0) - 0.5 * ((m - 33.0) / 4.0) ** 2)

    def summary(m1, m2, gen, w):
        parts = (m1 > 60, gen >= 3, m2 < 0.5 * m1)
        return [np.sum(w * p) / np.sum(w) for p in parts]

    def direct(rng):
        new = rng.random(n) < 0.05
        m = np.where(new, rng.normal(33.0, 4.0, n), rng.normal(9.0, 1.5, n))
        m = [x for x in m if lo < x < hi]
        g, out, start = [1] * len(m), [], len(m)
        while len(m) > start * (1 - depletion):
            i, j = rng.integers(len(m), size=2)
            a, b = max(m[i], m[j]), min(m[i], m[j])
            if i == j or rng.random() > (4 * a * b / (a + b) ** 2) ** 2:
                continue
            out.append((a, b, max(g[i], g[j])))
            m[i], g[i] = 0.95 * (a + b), max(g[i], g[j]) + 1
            m[j], g[j] = m[-1], g[-1]
            m.pop(), g.pop()
        out = np.array(out)
        return summary(*out.T, np.ones(len(out)))

    solver = PairFlowSolver(
        log_natal_mass=log_natal, t_max=12.0, recoil="none",
        settings=CascadeSettings(eta_kernel=True),
    )
    theta = THETA | {"m_min": jnp.asarray(lo), "m_max": jnp.asarray(hi)}
    atoms = jax.jit(solver.solve)(theta, _env(np.full(64, 1.0), n_bh=float(n)), KEY)
    w, age, gen = np.exp(atoms.log_w), np.asarray(atoms.age), np.maximum(atoms.gen1, atoms.gen2)
    assert w.sum(1).min() > depletion * n
    flow = []
    for e in range(64):
        k = np.argsort(age[e])
        k = k[np.cumsum(w[e][k]) <= depletion * n]
        flow.append(summary(atoms.m1[e][k], atoms.m2[e][k], gen[e][k], w[e][k]))
    flow = np.array(flow)
    ref = np.array([direct(np.random.default_rng(s)) for s in range(100)])
    err = np.hypot(ref.std(0) / 10, flow.std(0) / 8)
    assert flow[:, 0].mean() < 0.002
    # 5% allows for the finite step.
    assert np.all(np.abs(flow.mean(0) - ref.mean(0)) < 4 * err + 0.05 * ref.mean(0))


def test_heavier_hole_comes_first_in_the_remnant_fits():
    """``chi_rem`` depends on the order of its inputs, so the solver has to sort them."""
    solver = PairFlowSolver(n_seed=128, n_steps=16, births=16)
    atoms = solver.solve(THETA | {"chi_scale": jnp.asarray(5.0)}, _env(1e3), KEY)
    used = np.isfinite(atoms.log_w)
    assert np.all(atoms.m1[used] >= atoms.m2[used])
    one = jnp.ones(1)
    spin = solver._remnant(40 * one, 10 * one, 0.9 * one, 0.1 * one, None, 1e3)[1]
    assert float(spin[0]) == pytest.approx(float(chi_rem(40.0, 10.0, 0.9, 0.1)), abs=1e-6)
    assert abs(float(spin[0]) - float(chi_rem(10.0, 40.0, 0.1, 0.9))) > 0.05
