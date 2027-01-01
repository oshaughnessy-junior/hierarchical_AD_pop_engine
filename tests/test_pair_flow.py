"""Batched cascade with a clock: exact limits, a direct simulation, gradients, batching."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from hierarchical_ad_pop_engine.cascade.pair_flow import (  # noqa: E402
    PairFlowSolver,
    powerlaw_natal,
)
from hierarchical_ad_pop_engine.cascade.settings import CascadeSettings  # noqa: E402
from hierarchical_ad_pop_engine.contracts import (  # noqa: E402
    EnvBatch,
    EnvironmentSolver,
    check_atoms,
)
from hierarchical_ad_pop_engine.remnants.spin import chi_rem  # noqa: E402
from hierarchical_ad_pop_engine.spin_orientation import Fisher, Isotropic  # noqa: E402

THETA = {
    k: jnp.asarray(v)
    for k, v in dict(
        mu=20.0, sigma=10.0, m_min=5.0, m_max=70.0, chi_loc=0.0, chi_scale=0.1,
        kernel_a=0.0, kernel_b=2.0,
    ).items()
}
ISO = Isotropic.default()
REF_HEAVY = np.array([[144.563, 36.384, 21.409, 5.886], [0.171, 0.104, 0.129, 0.079]])
KEY = jax.random.PRNGKey(0)


def _env(v_esc, n_bh=200.0, rate=1e-3):
    v = jnp.atleast_1d(jnp.asarray(v_esc, float))
    one = jnp.ones_like(v)
    return EnvBatch(v_esc=v, n_bh=n_bh * one, log_rate_const=jnp.log(rate) * one, log_q=0 * one)


@pytest.mark.parametrize("recoil, v_esc, lost", [("none", 1.0, 1.0), ("published", 1e-9, 2.0)])
def test_flat_kernel_matches_smoluchowski(recoil, v_esc, lost):
    """``dn/dt = -lost/2 * Gamma n^2`` with every remnant kept (1) or ejected (2)."""
    theta = THETA | {"kernel_b": jnp.asarray(0.0)}
    solver = PairFlowSolver(t_max=10.0, recoil=recoil)
    env = _env(np.full(32, v_esc))
    atoms, report = jax.jit(solver.solve_with_report)(theta, env, KEY)
    check_atoms(atoms, env)
    assert float(report.max_capped.max()) < 0.01
    exact = 200.0 / (1 + lost * 200 * 1e-3 * 10 / 2)
    assert float(report.n_left.mean()) == pytest.approx(exact, rel=0.005)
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
    solver = PairFlowSolver(
        t_max=5.0, n_seed=128, births=8, n_steps=24, orientation=ISO, follow_flow=False
    )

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


def test_kernel_that_favors_heavy_holes():
    """A kernel ``M q^2`` with remnants kept, where runaway growth is hard to follow.

    The reference is the exact stochastic solver of the light-cone layer, with 250 black
    holes in each of 1000 environments: mergers, then those of generation 2, of
    generation 3 or later, and above 60 solar masses.
    """
    ref, ref_err = REF_HEAVY
    theta = dict(
        alpha=2.3, m_min=5.0, m_max=45.0, chi_loc=0.0, chi_scale=1e3, kernel_a=1.0, kernel_b=2.0
    )
    solver = PairFlowSolver(
        log_natal_mass=powerlaw_natal, t_max=10.0, orientation=ISO, radiated_mass="legacy"
    )
    env = _env(np.full(384, 1e3), n_bh=250.0, rate=2e-4)
    atoms = jax.jit(solver.solve)(theta, env, KEY)
    w, gen = np.exp(atoms.log_w), np.maximum(atoms.gen1, atoms.gen2)
    parts = np.stack([(w * c).sum(1) for c in (gen > 0, gen == 2, gen >= 3, atoms.m1 > 60)], 1)
    err = np.hypot(parts.std(0) / np.sqrt(384), ref_err)
    assert np.all(np.abs(parts.mean(0) - ref) < 3.5 * err)


def test_gradient_of_weighted_draws_is_right_on_average():
    """Both ways of drawing pairs estimate the same gradient."""

    def grads(follow_flow):
        solver = PairFlowSolver(
            t_max=5.0, n_seed=256, n_steps=32, orientation=ISO, follow_flow=follow_flow
        )

        def f(x, key):
            theta = THETA | {"mu": x[0], "kernel_b": x[1], "kernel_a": x[2]}
            a = solver.solve(theta, _env(400.0), key)
            return jnp.sum(jnp.exp(a.log_w) * jax.nn.sigmoid((a.m1 - 30.0) / 5) * a.gen1)

        x = jnp.asarray([20.0, 2.0, 0.1])
        g = jax.jit(jax.vmap(jax.grad(f), (None, 0)))(x, jax.random.split(KEY, 256))
        return g.mean(0), g.std(0) / 16

    (a, da), (b, db) = grads(True), grads(False)
    assert np.all(np.abs(a) > 10 * da)
    assert np.all(np.abs(a - b) < 4 * np.hypot(da, db))


# Fractions of mergers above 60 solar masses, of generation 2, 3 and 4 or later, and with
# q < 0.5, from an independent simulation that merges whole black holes (16 to 20 runs of
# 8000), with the superkick fit of arXiv:1201.1923.
EXACT = {
    (1e3, 0.45): [[0.0014, 0.2583, 0.0532, 0.0085, 0.1635], [1e-4, 9e-4, 7e-4, 2e-4, 1.2e-3]],
    (1e3, 0.95): [[0.0633, 0.2775, 0.1382, 0.1447, 0.2536], [6e-4, 7e-4, 5e-4, 8e-4, 1.1e-3]],
    (None, 0.45): [[0.002, 0.2559, 0.0778, 0.019, 0.1797], [2e-4, 8e-4, 9e-4, 6e-4, 2.2e-3]],
    (None, 0.95): [[0.1345, 0.2289, 0.1439, 0.2461, 0.282], [5e-4, 4e-4, 4e-4, 6e-4, 1.2e-3]],
}


@pytest.mark.parametrize("v_esc", [1e3, None])
def test_depletion_target_matches_independent_simulation(v_esc):
    """One run to 0.95 gives every shallower depletion. Uses a user-supplied pairing law."""

    def log_natal(theta, m):
        low = jnp.log(0.95 / 1.5) - 0.5 * ((m - 9.0) / 1.5) ** 2
        return jnp.logaddexp(low, jnp.log(0.05 / 4.0) - 0.5 * ((m - 33.0) / 4.0) ** 2)

    solver = PairFlowSolver(
        log_natal_mass=log_natal, depletion=0.95, orientation=ISO,
        recoil="published" if v_esc else "none",
        pairing=lambda theta, big, small: (4 * big * small / (big + small) ** 2) ** 2,
    )
    theta = dict(m_min=5.0, m_max=45.0, chi_loc=0.0, chi_scale=0.15)
    env = _env(np.full(64, v_esc or 1.0))
    a, report = jax.jit(solver.solve_with_report)(theta, env, KEY)
    np.testing.assert_allclose(report.n_left, 0.05 * 200, rtol=2e-3)
    gen = np.maximum(a.gen1, a.gen2)
    for depth in (0.45, 0.95):
        w = np.exp(a.log_w) * (report.depletion <= depth)
        cuts = (a.m1 > 60, gen == 2, gen == 3, gen >= 4, a.m2 < 0.5 * a.m1)
        parts = np.stack([(w * c).sum(1) / w.sum(1) for c in cuts], 1)
        want, err = np.array(EXACT[v_esc, depth])
        err = np.hypot(err, parts.std(0) / 8)
        assert np.all(np.abs(parts.mean(0) - want) < 4 * err + 0.02 * want)


def test_pairing_function_and_kernel_settings():
    solver = PairFlowSolver(n_seed=128, n_steps=16, t_max=5.0)
    step = dataclasses.replace(solver, pairing=lambda theta, big, small: 1.0 * (big < 20.0))
    atoms = step.solve(THETA, _env(1e3), KEY)
    used = np.isfinite(atoms.log_w)
    assert used.any() and np.all(atoms.m1[used] < 20.0)
    # The g(eta) kernel of the settings, written out as a pairing function.
    lor = CascadeSettings(kernel_geta_on=True, kernel_geta_form="lor", kernel_geta_eta0=0.23)

    def same(theta, big, small):
        return 1 / (1 + ((big * small / (big + small) ** 2 - 0.23) / 0.03) ** 2)

    a = dataclasses.replace(solver, settings=lor).solve(THETA, _env(1e3), KEY)
    b = dataclasses.replace(solver, pairing=same).solve(THETA, _env(1e3), KEY)
    np.testing.assert_allclose(a.log_w, b.log_w, rtol=1e-9)


def test_fisher_tilts():
    solver = PairFlowSolver(n_seed=128, orientation=Fisher.default(3.0))
    atoms = solver.solve(THETA, _env(np.full(8, 1e3)), KEY)
    expected = 1 / np.tanh(3.0) - 1 / 3.0
    assert float(atoms.cos_tilt1.mean()) == pytest.approx(expected, abs=0.02)
    assert float(atoms.cos_tilt2.mean()) == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("depletion", [None, 0.5])
def test_dormant_environment(depletion):
    solver = PairFlowSolver(n_seed=32, n_steps=4, births=4, depletion=depletion)
    env = _env(100., rate=0.)
    a, report = solver.solve_with_report(THETA | {"m_min": 5}, env, KEY)
    check_atoms(a, env)
    assert np.all(np.isneginf(a.log_w))
    np.testing.assert_allclose(report.n_left, env.n_bh)
    assert not report.max_capped.any()
    assert np.any(np.asarray(a.m1) % 1 != 0)


def _with(env, **extras):
    return dataclasses.replace(env, extras={k: v * jnp.ones(env.size) for k, v in extras.items()})


def test_unmerged_losses_at_a_fixed_event_rate():
    """With every remnant kept each encounter removes one black hole, so N decays as exp(-rt)."""
    env = _with(_env(np.full(32, 1e3)), loss_per_merger=3.0, event_rate=0.4)
    solver = PairFlowSolver(t_max=8.0, recoil="none")
    atoms, report = solver.solve_with_report(THETA, env, KEY)
    w = np.exp(atoms.log_w)
    for t in (1.0, 3.0, 8.0):
        merged = np.where(atoms.age < t, w, 0.0).sum(1).mean()
        assert merged == pytest.approx(50 * (1 - np.exp(-0.4 * t)), rel=0.01)
    left = np.exp(-0.4 * 8)
    assert float(report.n_left.mean()) == pytest.approx(200 * left, rel=0.02)
    assert float(report.depletion.max()) == pytest.approx(1 - left, abs=2e-3)


def test_mergers_outside_leave_no_remnants():
    env = _env(np.full(4, 1e3))
    atoms = PairFlowSolver(recoil="none").solve(THETA, _with(env, inside=0.0), KEY)
    used = np.isfinite(atoms.log_w)
    assert used.any() and np.all(atoms.gen1[used] == 1) and np.all(atoms.gen2[used] == 1)
    # Values that mean "no losses" change nothing.
    plain = PairFlowSolver().solve(THETA, env, KEY)
    off = _with(env, loss_per_merger=0.0, inside=1.0)
    same = PairFlowSolver().solve(THETA, off, KEY)
    np.testing.assert_allclose(same.log_w, plain.log_w, rtol=1e-9)
    with pytest.raises(NotImplementedError, match="inside"):
        PairFlowSolver(depletion=0.5).solve(THETA, _with(env, inside=0.5), KEY)


def test_star_cluster_with_steep_pairing_matches_exact_solver():
    """Losses fitted to cluster models at 100 km/s, with the pairing ``(m1 + m2)^7 q^2``.

    The reference is the clocked solver of the light-cone layer, 600 runs with 1000
    particles: mergers, of generation 2, and above 60 solar masses, per 1000 black holes.
    """
    theta = dict(
        alpha=0.6, m_min=5.0, m_max=40.5, chi_loc=0.0, chi_scale=1e3, kernel_a=7.0, kernel_b=2.0
    )
    env = _with(
        _env(np.full(128, 100.01320), n_bh=1287.170), t_expand=1.3275227,
        inside=0.4952671, loss_per_merger=6.1124758, event_rate=0.8335270,
    )
    solver = PairFlowSolver(log_natal_mass=powerlaw_natal, orientation=ISO, mass_bins=16)
    a, report = jax.jit(solver.solve_with_report)(theta, env, KEY)
    assert float(report.max_capped.max()) < 0.05
    w, gen = np.exp(a.log_w) / 1.287170, np.maximum(a.gen1, a.gen2)
    parts = np.stack([(w * c).sum(1) for c in (gen > 0, gen == 2, a.m1 > 60)], 1)
    want, err = np.array([[117.65, 1.545, 0.698], [0.353, 0.048, 0.034]])
    err = np.hypot(err, parts.std(0) / np.sqrt(128))
    assert np.all(np.abs(parts.mean(0) - want) < 4 * err)


def test_partners_by_mass_bin_change_no_average():
    """A kernel with a hard edge, which the bin centres get wrong, still gives the same flow."""

    def pairing(theta, big, small):
        return jnp.where(big > 25.0, 1.0, 0.05) * (small / big) ** 2

    env, parts = _env(np.full(256, 1e3), rate=3e-3), []
    for bins in (0, 16):
        solver = PairFlowSolver(t_max=5.0, pairing=pairing, orientation=ISO, mass_bins=bins)
        a = jax.jit(solver.solve)(THETA, env, KEY)
        w, gen = np.exp(a.log_w), np.maximum(a.gen1, a.gen2)
        parts.append(np.stack([(w * c).sum(1) for c in (gen > 0, gen >= 2, a.m1 > 60)], 1))
    a, b = parts
    err = np.hypot(a.std(0), b.std(0)) / 16
    assert np.all(np.abs(a.mean(0) - b.mean(0)) < 4 * err + 0.01 * a.mean(0))


def test_fixed_event_rate_without_eligible_pairs():
    env = _with(_env(100.), event_rate=0.4)
    solver = PairFlowSolver(n_seed=32, n_steps=4, births=4, mass_bins=4,
                            pairing=lambda theta, big, small: jnp.zeros_like(big))
    atoms, report = solver.solve_with_report(THETA, env, KEY)
    check_atoms(atoms, env)
    np.testing.assert_allclose(report.n_left, env.n_bh)
    assert np.all(np.isneginf(atoms.log_w))
