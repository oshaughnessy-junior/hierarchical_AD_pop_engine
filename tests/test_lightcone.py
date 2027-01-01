"""Light-cone layer: limits with known answers, gradients, and existing-engine parity."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from hierarchical_ad_pop_engine.cascade.pair_flow import PairFlowSolver, powerlaw_natal
from hierarchical_ad_pop_engine.contracts import EnvBatch, MergerAtoms, check_atoms, flatten
from hierarchical_ad_pop_engine.kernels import log_pairing_kernel
from hierarchical_ad_pop_engine.lightcone import (
    CMC_PAIRING,
    ClockedCoagulation,
    EnvironmentPopulation,
    FlatLCDM,
    LightCone,
    LogNormal,
    LogNormalPeakRate,
    MadauRate,
    PowerLaw,
    cmc_cluster_batch,
    draw_catalog,
    grid_log_q,
    star_cluster_batch,
)
from hierarchical_ad_pop_engine.lightcone.clocked import _limit_encounters
from hierarchical_ad_pop_engine.spin_orientation import Isotropic
from tests.reference import exact_cascade


@pytest.fixture(autouse=True)
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def make_atoms(age, log_w, env_index=None, has_clock=True, m1=None):
    age = jnp.asarray(age, float)
    one = jnp.ones_like(age)
    return MergerAtoms(
        m1=30.0 * one if m1 is None else jnp.asarray(m1, float), m2=20.0 * one,
        chi1=0.1 * one, chi2=0.1 * one, gen1=one, gen2=one, age=age,
        log_w=jnp.asarray(log_w, float),
        env_index=jnp.zeros(age.shape, int) if env_index is None else jnp.asarray(env_index),
        has_clock=has_clock,
    )


def make_env(v_esc, log_q=None, **extras):
    v_esc = jnp.asarray(v_esc, float)
    zero = jnp.zeros_like(v_esc)
    return EnvBatch(v_esc=v_esc, n_bh=zero + 100.0, log_rate_const=zero,
                    log_q=zero if log_q is None else log_q, extras=extras)


class ConstantRate(eqx.Module):
    log_r: jax.Array

    def log_rate(self, z):
        return self.log_r + 0.0 * z


def test_cosmology_against_direct_quadrature():
    c = FlatLCDM()
    hubble_time = 977.7922216807892 / 67.74

    def e(z):
        return np.sqrt(0.3075 * (1 + z) ** 3 + 0.6925)

    for z in (0.01, 1.0, 6.0, 19.0):
        lookback = hubble_time * quad(lambda x: 1 / ((1 + x) * e(x)), 0, z)[0]
        assert float(c.age(0.0) - c.age(z)) == pytest.approx(lookback, rel=1e-8)
        distance = 299792.458 / 67.74 * quad(lambda x: 1 / e(x), 0, z)[0]
        assert float(c.comoving_distance(z)) == pytest.approx(distance, rel=1e-8)
        assert float(c.z_at_age(c.age(z))) == pytest.approx(z, rel=1e-9)


def test_constant_formation_gives_constant_merger_rate():
    # A steady formation rate has a steady merger rate, whatever the delays, until the
    # oldest environments are too young.
    cone = LightCone(ConstantRate(jnp.log(2.0)))
    atoms = make_atoms([0.0, 0.5, 3.0], jnp.log(jnp.array([1.0, 2.0, 4.0])))
    rate = cone.merger_rate(atoms, make_env([100.0]), jnp.array([0.0, 0.5, 3.5]))
    # The universe is 1.8 Gyr old at z = 3.5, so the 3 Gyr delay is not possible yet.
    np.testing.assert_allclose(rate, [14.0, 14.0, 6.0], rtol=1e-12)


def test_delay_shifts_formation_by_exactly_the_age():
    c = FlatLCDM()
    history = MadauRate(log_r0=jnp.log(5.0))
    z = 0.4
    z_form = float(c.z_at_age(c.age(z) - 2.5))
    rate = LightCone(history).merger_rate(
        make_atoms([2.5], [0.0]), make_env([100.0]), jnp.array([z]))
    assert float(rate[0]) == pytest.approx(float(jnp.exp(history.log_rate(z_form))), rel=1e-10)


def test_clockless_atoms_are_refused_unless_delays_are_off():
    atoms = make_atoms([0.0], [0.0], has_clock=False)
    env, history = make_env([100.0]), MadauRate(log_r0=0.0)
    with pytest.raises(ValueError, match="no physical clock"):
        LightCone(history).expected_count(atoms, env)
    assert float(LightCone(history, delays=False).expected_count(atoms, env)) > 0


def test_environment_distribution_may_evolve():
    # Two grids of environments: the expected v_esc of mergers must follow the median
    # at the formation redshift, not at the merger redshift.
    ln_v = jnp.linspace(jnp.log(5.0), jnp.log(5000.0), 400)
    log_q = grid_log_q(jnp.full(400, ln_v[1] - ln_v[0]))
    env = make_env(jnp.exp(ln_v), log_q)
    pop = EnvironmentPopulation((LogNormal("v_esc", jnp.log(100.0), 0.4, slope=0.8),))
    cone = LightCone(ConstantRate(0.0), pop)
    atoms = make_atoms(jnp.full(400, 4.0), jnp.zeros(400), jnp.arange(400))
    z = jnp.array([0.3])
    mean = cone.merger_rate(atoms, env, z, select=ln_v)[0]
    z_form = cone.cosmology.z_at_age(cone.cosmology.age(0.3) - 4.0)
    expected = jnp.log(100.0) + 0.8 * jnp.log1p(z_form)
    assert float(mean) == pytest.approx(float(expected), rel=1e-6)
    assert float(cone.merger_rate(atoms, env, z)[0]) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("factor", [
    LogNormal("v_esc", 5.0, 0.5, slope=0.3),
    PowerLaw("v_esc", -2.0, 10.0, 1000.0, slope=0.2),
    PowerLaw("v_esc", -1.0, 10.0, 1000.0),
])
def test_factors_are_normalised_and_sample_themselves(factor):
    z = 1.5
    ln_x = jnp.linspace(jnp.log(1.0), jnp.log(1e5), 400001)
    p = jnp.exp(factor.log_prob(jnp.exp(ln_x), z))
    assert float(jnp.trapezoid(p, ln_x)) == pytest.approx(1.0, abs=1e-3)
    draws = factor.sample(jax.random.PRNGKey(0), jnp.full(40000, z))
    mean = float(jnp.trapezoid(p * ln_x, ln_x))
    err = float(jnp.std(jnp.log(draws))) / 200
    assert abs(float(jnp.mean(jnp.log(draws))) - mean) < 5 * err


def test_reweighting_a_bank_matches_drawing_from_the_target():
    wide = EnvironmentPopulation((LogNormal("v_esc", jnp.log(200.0), 1.0),))
    target = EnvironmentPopulation((LogNormal("v_esc", jnp.log(300.0), 0.5),))
    n = 20000
    values, log_q = wide.sample(jax.random.PRNGKey(1), jnp.zeros(n))
    env = make_env(values["v_esc"], log_q)
    atoms = make_atoms(jnp.zeros(n), jnp.zeros(n), jnp.arange(n))
    cone = LightCone(ConstantRate(0.0), target)
    fast = cone.merger_rate(atoms, env, jnp.array([0.1]), select=env.v_esc > 500.0)[0]
    from scipy.stats import norm
    assert float(fast) == pytest.approx(norm.sf(np.log(5 / 3) / 0.5), rel=0.05)
    ess, mean = cone.proposal_check(env, jnp.array([0.0, 2.0]))
    np.testing.assert_allclose(mean, 1.0, atol=0.03)
    assert np.all(ess > 0.3 * n) and np.all(ess < n)


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(3)
    n = 300
    env = make_env(np.exp(rng.normal(5.3, 0.8, n)), log_q=None)
    env = eqx.tree_at(lambda e: e.log_q, env, LogNormal("v_esc", 5.3, 0.8).log_prob(env.v_esc, 0.0))
    atoms = make_atoms(10 ** rng.uniform(-2, 1, 2 * n), np.zeros(2 * n), np.arange(2 * n) % n)
    # Include padding, which must not poison the gradient.
    atoms = eqx.tree_at(lambda a: a.log_w, atoms, atoms.log_w.at[::7].set(-jnp.inf))

    def count(x):
        cone = LightCone(
            MadauRate(log_r0=x[0], kappa=x[1], gamma=5.6, z_peak=x[2]),
            EnvironmentPopulation((LogNormal("v_esc", x[3], x[4], slope=x[5]),)),
            FlatLCDM(h0=x[6], omega_m=x[7]), n_z=24, z_max=2.0)
        def pdet(a, z):
            return jnp.exp(-2.0 * z)
        def like(a, z):
            return -0.5 * ((z - jnp.array([0.3, 0.9])[:, None]) / 0.2) ** 2 + 0 * a.m1
        return cone.log_likelihood(atoms, env, like, pdet, t_obs=0.1)

    x = jnp.array([1.0, 2.7, 1.9, 5.5, 0.6, 0.2, 67.74, 0.3075])
    grad = jax.grad(count)(x)
    for i in range(len(x)):
        h = 1e-5 * float(x[i])
        numeric = (count(x.at[i].add(h)) - count(x.at[i].add(-h))) / (2 * h)
        assert float(grad[i]) == pytest.approx(float(numeric), rel=1e-4), i


def test_catalog_matches_expected_counts():
    rng = np.random.default_rng(5)
    n = 500
    atoms = make_atoms(10 ** rng.uniform(-2, 1, n), rng.normal(size=n), m1=rng.uniform(20, 90, n))
    env = make_env([100.0])
    cone = LightCone(MadauRate(log_r0=jnp.log(0.05)), z_max=2.0, n_z=96)
    def pdet(a, z):
        return jnp.exp(-z * 30.0 / a.m1)
    mu = float(cone.expected_count(atoms, env, pdet, t_obs=3.0))
    mu_heavy = float(cone.expected_count(
        atoms, env, lambda a, z: pdet(a, z) * (a.m1 > 60), t_obs=3.0))
    cat = draw_catalog(cone, atoms, env, seed=0, t_obs=3.0, pdet=pdet)
    assert mu > 1000
    assert abs(len(cat["z"]) - mu) < 4 * np.sqrt(mu)
    assert abs(np.sum(cat["m1"] > 60) - mu_heavy) < 4 * np.sqrt(mu_heavy)
    np.testing.assert_array_equal(cat["m1"], np.asarray(atoms.m1)[cat["atom"]])


# --- Parity with the existing universe.py -------------------------------------


@pytest.mark.parametrize("kind", ["delta", "lognormal"])
def test_zero_delay_reproduces_synthetic_universe(kind):
    pytest.importorskip("gwkokab")
    from hierarchical_ad_pop_engine.formation import DeltaFormation, LogNormalFormation
    from hierarchical_ad_pop_engine.grids import BinaryGrid, EnvGrid, RedshiftGrid
    from hierarchical_ad_pop_engine.natal.redshift import MadauDickinsonRedshift
    from hierarchical_ad_pop_engine.response.coagulation import build_gaussian_coagulation
    from hierarchical_ad_pop_engine.universe import SyntheticUniverse, _logtrapezoid_weights

    response = build_gaussian_coagulation(
        mu=10.0, sigma=2.0, grid=BinaryGrid.default(n_m=24, n_chi=8), k_max=3,
        solver="perturbative")
    shape = dict(kappa=2.7, gamma=5.6, z_peak=1.9)
    redshift = MadauDickinsonRedshift(z_max=3.0, **shape)
    log_r0, mu, sigma = jnp.asarray(0.7), jnp.log(300.0), jnp.asarray(0.5)
    v_esc = EnvGrid.default(n_ve=12).v_esc if kind == "lognormal" else jnp.array([300.0])
    if kind == "delta":
        formation = DeltaFormation({"v_esc": v_esc[0]}, log_r0, redshift)
        population, env = EnvironmentPopulation(), make_env(v_esc)
    else:
        formation = LogNormalFormation(log_r0, mu, sigma, redshift)
        population = EnvironmentPopulation((LogNormal("v_esc", mu, sigma),))
        # Same trapezoid rule in v_esc as universe.py, as widths in ln v_esc.
        env = make_env(v_esc, grid_log_q(jnp.exp(_logtrapezoid_weights(v_esc)) / v_esc))
    universe = SyntheticUniverse(response, formation, EnvGrid(v_esc), RedshiftGrid.default())
    cone = LightCone(MadauRate(log_r0=log_r0, **shape), population, delays=False)

    for point in ([12.0, 9.0, 0.1, 0.1], [25.0, 11.0, 0.6, 0.1]):
        m1, m2, c1, c2 = map(jnp.asarray, point)
        log_w = jnp.stack(
            [response.log_rate_density(m1, m2, c1, c2, {"v_esc": v}) for v in v_esc])
        atoms = make_atoms(jnp.zeros(len(v_esc)), log_w, jnp.arange(len(v_esc)), has_clock=False)
        for z in (0.2, 1.3):
            mine = jax.nn.logsumexp(cone.log_detector_density(atoms, env, jnp.asarray(z)))
            theirs = universe.log_rate_density(m1, m2, c1, c2, jnp.asarray(z))
            # gwkokab interpolates distances on a 1e-3 grid, so agreement is not exact.
            assert float(mine) == pytest.approx(float(theirs), abs=2e-5)


# --- Reference solver ----------------------------------------------------------

THETA = dict(m_min=5.0, m_max=40.0, alpha=2.3, chi_max=0.2, kernel_a=0.0, kernel_b=0.0)


def cluster_env(n_env, v_esc, n_bh, rate, **extras):
    full = jnp.ones(n_env)
    return EnvBatch(v_esc=v_esc * full, n_bh=n_bh * full, log_rate_const=jnp.log(rate) * full,
                    log_q=0.0 * full, extras={k: v * full for k, v in extras.items()})


@pytest.mark.parametrize("n_max", [200, 50])
def test_clock_matches_smoluchowski(n_max):
    # Constant kernel and full retention: mergers by t are N0 x/(1+x), x = rate N0 t/2.
    # With n_max = 50 each particle stands for four black holes.
    env = cluster_env(200, 1e9, 200.0, 0.002)
    atoms = ClockedCoagulation(n_max=n_max).solve(THETA, env, jax.random.PRNGKey(0))
    check_atoms(atoms, env)
    for t in (1.0, 5.0, 13.0):
        per_env = np.sum(np.where(atoms.age < t, np.exp(atoms.log_w), 0.0), axis=1)
        x = 0.5 * 0.002 * 200 * t
        err = per_env.std() / np.sqrt(len(per_env))
        # N(N-1) in place of N^2 shifts the mean by order 1/n_max.
        assert abs(per_env.mean() - 200 * x / (1 + x)) < 4 * err + 200 / n_max


def test_expansion_slows_the_clock():
    # rate ~ 1/tau gives x = rate N0 t_exp ln(1 + t/t_exp) / 2.
    env = cluster_env(200, 1e9, 200.0, 0.01, t_expand=0.5)
    atoms = ClockedCoagulation(n_max=200).solve(THETA, env, jax.random.PRNGKey(0))
    for t in (0.3, 10.0):
        per_env = np.sum(np.where(atoms.age < t, np.exp(atoms.log_w), 0.0), axis=1)
        x = 0.5 * 0.01 * 200 * 0.5 * np.log1p(t / 0.5)
        err = per_env.std() / np.sqrt(len(per_env))
        assert abs(per_env.mean() - 200 * x / (1 + x)) < 4 * err + 1.0


def test_no_retention_leaves_only_first_generation():
    env = cluster_env(20, 1e-6, 100.0, 1.0)
    for isotropic in (True, False):
        atoms = flatten(ClockedCoagulation(n_max=100, isotropic=isotropic).solve(
            THETA, env, jax.random.PRNGKey(0)))
        check_atoms(atoms, env)
        live = np.isfinite(atoms.log_w)
        assert live.sum() > 500
        assert np.all(atoms.gen1[live] == 1) and np.all(atoms.gen2[live] == 1)


def test_pair_selection_follows_the_kernel():
    # Few mergers from a large pool: the mass-ratio distribution is the natal pair
    # distribution weighted by the kernel, computed here by direct summation.
    theta = dict(THETA, kernel_a=1.5, kernel_b=3.0)
    env = cluster_env(300, 1e9, 200.0, 2e-6, )
    atoms = flatten(ClockedCoagulation(n_max=200).solve(theta, env, jax.random.PRNGKey(2)))
    live = np.isfinite(atoms.log_w)
    first = live & (np.asarray(atoms.gen1) == 1) & (np.asarray(atoms.gen2) == 1)
    q = np.asarray(atoms.m2 / atoms.m1)[first]
    p = 1 - THETA["alpha"]
    u = np.random.default_rng(0).uniform(size=(2, 400000))
    m = (5.0**p + u * (40.0**p - 5.0**p)) ** (1 / p)
    ratio = m.min(0) / m.max(0)
    w = m.sum(0) ** 1.5 * ratio**3
    expected = np.sum(w * ratio) / np.sum(w)
    assert len(q) > 300
    assert abs(q.mean() - expected) < 4 * q.std() / np.sqrt(len(q)) + 0.01


@pytest.mark.parametrize("v_esc", [None, 300.0])
def test_merger_sequence_matches_independent_cascade(v_esc):
    # tests/reference/exact_cascade.py shares no code with the engine. Its clock is the
    # merger order, so compare the first half of the mergers that deplete the pool.
    n, depth = 80, 0.6
    theta = dict(THETA, kernel_b=2.0)
    solver = ClockedCoagulation(n_max=n, t_max=0.5, ejection=v_esc is not None)
    env = cluster_env(400, v_esc or 1.0, float(n), 1.0)
    atoms = solver.solve(theta, env, jax.random.PRNGKey(4))
    gen = np.maximum(atoms.gen1, atoms.gen2)
    mine, ref = [], []
    first = int(depth * n / 2)  # reached by every run, whether or not remnants are ejected
    assert np.all(np.isfinite(atoms.log_w[:, :first]))
    p = 1 - THETA["alpha"]
    for k in range(400):
        rng = np.random.default_rng(k)
        m = (5.0**p + rng.uniform(size=n) * (40.0**p - 5.0**p)) ** (1 / p)
        rows = exact_cascade.simulate(
            m, 0.2 * rng.uniform(size=n), lambda a, b: (min(a, b) / max(a, b)) ** 2, 1.0,
            depth, rng, v_esc=v_esc, width=1e-3)[:first]
        g = np.maximum(rows[:, exact_cascade.G1], rows[:, exact_cascade.G2])
        ref.append([np.mean(g > 1), np.mean(rows[:, exact_cascade.M1] > 30)])
        mine.append([np.mean(gen[k, :first] > 1), np.mean(atoms.m1[k, :first] > 30)])
    mine, ref = np.array(mine), np.array(ref)
    error = np.sqrt((mine.var(0) + ref.var(0)) / 400)
    assert np.all(ref.mean(0) > 0.01)
    assert np.all(np.abs(mine.mean(0) - ref.mean(0)) < 4 * error)


def test_star_cluster_batch_scalings():
    mass, r = jnp.array([1e5, 1e6]), jnp.array([1.0, 1.0])
    env = star_cluster_batch(mass, r, jnp.zeros(2), n_relax=10.0)
    # v_esc ~ (M/r)^(1/2); half the black holes are gone after n_relax relaxation times.
    assert float(env.v_esc[1] / env.v_esc[0]) == pytest.approx(10**0.5, rel=1e-10)
    half = 2.0 / (jnp.exp(env.log_rate_const) * env.n_bh)
    np.testing.assert_allclose(half, 10.0 * env.extras["t_rh"], rtol=1e-10)


def test_peak_rate_has_its_maximum_at_z_peak():
    rate = LogNormalPeakRate(log_peak=1.0, z_peak=3.2, width=1.0)
    z = jnp.linspace(0.0, 8.0, 801)
    assert float(z[jnp.argmax(rate.log_rate(z))]) == pytest.approx(3.2, abs=0.01)


def test_loss_and_event_rate_match_the_mean_field():
    # Every remnant kept: each encounter removes one black hole, so N decays at the event
    # rate for any kernel, and mergers are (N0 - N) / (1 + loss).
    theta = dict(THETA, kernel_a=6.0, kernel_b=2.0)
    env = cluster_env(300, 1e9, 200.0, 1.0, loss_per_merger=3.0, event_rate=0.2)
    atoms = ClockedCoagulation(n_max=200).solve(theta, env, jax.random.PRNGKey(0))
    check_atoms(atoms, env)
    for t in (1.0, 5.0, 13.0):
        per_env = np.sum(np.where(atoms.age < t, np.exp(atoms.log_w), 0.0), axis=1)
        expected = 200 * (1 - np.exp(-0.2 * t)) / 4
        err = per_env.std() / np.sqrt(len(per_env))
        assert abs(per_env.mean() - expected) < 4 * err + 0.3


def test_mergers_outside_leave_no_remnants():
    solver = ClockedCoagulation(n_max=100)
    env = cluster_env(50, 1e9, 100.0, 1.0, inside=0.0)
    atoms = flatten(solver.solve(THETA, env, jax.random.PRNGKey(0)))
    live = np.isfinite(atoms.log_w)
    assert live.sum() > 50 * 45 and np.all(atoms.gen1[live] == 1)


def test_cmc_cluster_batch_counts():
    # Mergers are close to (black holes removed) / (lost per merger).
    env = cmc_cluster_batch(jnp.full(100, 4.85e5), jnp.full(100, 0.81), jnp.zeros(100))
    atoms = ClockedCoagulation(n_max=1024).solve(
        dict(THETA, **CMC_PAIRING), env, jax.random.PRNGKey(0))
    t_exp, t_rh = float(env.extras["t_expand"][0]), float(env.extras["t_rh"][0])
    left = np.exp(-0.151 * t_exp * np.log1p(13.8 / t_exp) / t_rh)
    lost = float(env.extras["removed_per_merger"][0])
    expected = float(env.n_bh[0]) * (1 - left) / lost
    assert np.exp(atoms.log_w).sum(1).mean() == pytest.approx(expected, rel=0.1)


def test_cmc_pairing_reproduces_the_remnant_share():
    # CMC models with 1.6e6 stars, 1 pc, Z <= 0.002 (doi:10.5281/zenodo.20739155): 17.0%
    # of mergers have a remnant parent. Natal spins are zero there.
    theta = dict(THETA, alpha=0.6, m_max=40.5, chi_max=0.0, **CMC_PAIRING)
    full = jnp.ones(12)
    env = cmc_cluster_batch(0.603 * 1.6e6 * full, 0.82 * full, 0 * full, metallicity=6e-4)
    atoms = ClockedCoagulation(n_max=768).solve(theta, env, jax.random.PRNGKey(0))
    w = np.exp(atoms.log_w)
    share = np.sum(w * (np.maximum(atoms.gen1, atoms.gen2) > 1)) / np.sum(w)
    assert share == pytest.approx(0.17, rel=0.25)


def test_cmc_merger_totals():
    # Mean number of mergers in public CMC models (doi:10.5281/zenodo.20739155) with
    # Z <= 0.002, from the mean-field solution of the fitted model.
    stars = jnp.array([8e5, 1.6e6, 3.2e6])
    env = cmc_cluster_batch(0.603 * stars, jnp.full(3, 0.82), jnp.zeros(3), metallicity=6e-4)
    t_exp = env.extras["t_expand"]
    left = jnp.exp(-0.151 * t_exp * jnp.log1p(13.8 / t_exp) / env.extras["t_rh"])
    total = env.n_bh * (1 - left) / env.extras["removed_per_merger"]
    np.testing.assert_allclose(total, [107, 284, 723], rtol=0.2)


def test_production_solver_matches_the_clocked_solver_on_cmc_clusters():
    # Small clusters, where the mean field is valid: 8e5 stars, 1 pc, 85 km/s.
    theta = dict(THETA, alpha=0.6, m_max=40.5, chi_max=0.0, chi_loc=0.0, chi_scale=1e-3,
                 **CMC_PAIRING)

    def run(solver, n_env):
        full = jnp.ones(n_env)
        env = cmc_cluster_batch(0.603 * 8e5 * full, 0.82 * full, 0 * full, metallicity=6e-4)
        atoms = solver.solve(theta, env, jax.random.PRNGKey(0))
        w = np.exp(atoms.log_w)
        later = np.sum(w * (np.maximum(atoms.gen1, atoms.gen2) > 1), axis=1)
        rows = np.stack([w.sum(1), later], axis=1)
        return rows.mean(0), rows.std(0) / np.sqrt(n_env)

    flow, flow_err = run(PairFlowSolver(log_natal_mass=powerlaw_natal, t_max=13.8,
                                        orientation=Isotropic.default(), mass_bins=16), 16)
    exact, exact_err = run(ClockedCoagulation(n_max=1024), 48)
    assert np.all(np.abs(flow - exact) < 4 * np.hypot(flow_err, exact_err) + 0.01 * exact)


def test_unsupported_nodes_do_not_poison_likelihood_gradient():
    env = make_env([100.])
    atoms = make_atoms([0.], [0.])

    def likelihood(x):
        def like(a, z):
            return jnp.where(z < 1, x, -jnp.inf) * jnp.ones((1, 1))

        return LightCone(ConstantRate(0.)).log_likelihood(atoms, env, like)

    assert float(jax.grad(likelihood)(0.)) == pytest.approx(1.)


def test_no_delay_respects_formation_start_and_empty_catalog():
    cone = LightCone(ConstantRate(0.), delays=False, z_start=1.)
    env = make_env([100.])
    assert jnp.isneginf(cone.log_rate(make_atoms([0.], [0.]), env, 2.)).all()
    catalog = draw_catalog(cone, make_atoms([], []), env, seed=0)
    assert all(len(x) == 0 for x in catalog.values())


def test_cmc_metallicity_and_reserved_inputs():
    args = (jnp.full(2, 6.03e6), jnp.full(2, 1.64), jnp.zeros(2))
    z = jnp.array([0.0002, 0.025])
    extra = {"metallicity": z}
    env = cmc_cluster_batch(*args, extras=extra)
    direct = cmc_cluster_batch(*args, metallicity=z)
    np.testing.assert_array_equal(env.extras["metallicity"], z)
    d = env.extras["removed_per_merger"]
    np.testing.assert_allclose(d, direct.extras["removed_per_merger"])
    assert d[0] < d[1]
    with pytest.raises(ValueError, match="only once"):
        cmc_cluster_batch(*args, extras=extra, metallicity=z)
    with pytest.raises(ValueError, match="event_rate"):
        cmc_cluster_batch(*args, extras={"event_rate": z})


def test_total_removal_budget_at_both_retention_extremes():
    # At D=2 every other proposal merges. The rest remove a single hole if
    # remnants stay and are null proposals if both parents are lost.
    inside = jnp.repeat(jnp.array([0., 1.]), 80)
    env = cluster_env(160, 1e9, 200., 1., inside=inside,
                      removed_per_merger=2., removal_rate=0.3)
    theta = dict(THETA, mu=20., sigma=4., chi_loc=0., chi_scale=0.1)
    key = jax.random.PRNGKey(3)
    expected = 100 * (1 - np.exp(-0.3 * 4))
    for solver in (ClockedCoagulation(n_max=200, t_max=4.),
                   PairFlowSolver(n_seed=128, births=16, n_steps=48, t_max=4.)):
        if isinstance(solver, PairFlowSolver):
            atoms, report = solver.solve_with_report(theta, env, key)
            np.testing.assert_allclose(report.n_left.mean(), 200 - 2 * expected, rtol=0.02)
        else:
            atoms = solver.solve(theta, env, key)
        check_atoms(atoms, env)
        counts = np.exp(atoms.log_w).sum(1).reshape(2, -1)
        np.testing.assert_allclose(counts.mean(1), expected, rtol=0.05)


def _one_heavy(theta, extras, key, n):
    return jnp.full(n, 10.0).at[0].set(300.0), jnp.zeros(n)


@pytest.mark.parametrize("ratio", [None, 1e9, 5.0, 1.0])
def test_encounter_limit_on_one_heavy_black_hole(ratio):
    # One black hole of 300 Msun among 199 of 10 Msun takes nearly every encounter. With
    # the limit, its share of them is ratio times 2/n, the share of an average one.
    n, n_env = 200, 4000
    env = cluster_env(n_env, 1e9, float(n), 1.0, event_rate=0.02)
    theta = dict(THETA, kernel_a=7.0, kernel_b=0.0)
    if ratio is not None:
        theta["max_encounter_ratio"] = ratio
    solver = ClockedCoagulation(n_max=n, natal=_one_heavy, t_max=1.0)
    atoms = solver.solve(theta, env, jax.random.PRNGKey(3))
    first = np.isfinite(atoms.log_w[:, 0])
    share = np.mean(np.asarray(atoms.m1)[first, 0] > 100)
    assert first.sum() > 3500
    if ratio is None or ratio > 100:
        assert share > 0.99
    else:
        expected = ratio * 2 / n
        assert abs(share - expected) < 4 * np.sqrt(expected / first.sum())
    # The number of encounters does not depend on who meets.
    assert np.isfinite(atoms.log_w).sum() / n_env == pytest.approx(n * (1 - np.exp(-0.02)), rel=0.02)


def test_encounter_limit_holds_in_every_mass_bin():
    mass = jnp.geomspace(5.0, 5000.0, 30)
    log_k = log_pairing_kernel(mass[:, None], mass, 7.0, 2.0)
    count = jnp.where(mass < 50, 100.0, 0.0).at[jnp.array([18, 25, 29])].set(1.0)

    def rates(log_r):
        k = jnp.exp(log_k + log_r[:, None] + log_r)
        rate = jnp.sum(k * jnp.maximum(count - jnp.eye(30), 0.0), axis=1)
        return rate / (jnp.sum(count * rate) / count.sum())

    free = jnp.zeros(30)
    assert rates(free)[count > 0].max() > 100
    log_r = _limit_encounters(free, log_k, count, 10.0, steps=200)
    assert rates(log_r)[count > 0].max() == pytest.approx(10.0, rel=1e-3)
    assert np.all(log_r <= 0)
    np.testing.assert_array_equal(_limit_encounters(free, log_k, count, 1e9), free)


def test_encounter_limit_is_refused_where_it_is_not_supported():
    env = cluster_env(1, 100.0, 50.0, 1e-3)
    with pytest.raises(ValueError, match="max_encounter_ratio"):
        PairFlowSolver().solve(dict(THETA, max_encounter_ratio=10.0), env, jax.random.PRNGKey(0))


@pytest.mark.slow
def test_cmc_high_escape_speed_resolution():
    # Compare merger-weighted fractions, with independent clusters as sampling units.
    theta = dict(THETA, alpha=0.6, m_max=40.5, chi_max=0., **CMC_PAIRING)
    full = jnp.ones(64)
    env = cmc_cluster_batch(6.03e6 * full, 1.64 * full, 0 * full, metallicity=6e-4)

    def estimate(n, seed):
        a = ClockedCoagulation(n_max=n).solve(theta, env, jax.random.PRNGKey(seed))
        w = np.exp(a.log_w)
        total = w.sum(1)
        counts = np.stack([(w * mask).sum(1) for mask in (
            np.maximum(a.gen1, a.gen2) > 1, a.m1 > 60)])
        p = counts.sum(1) / total.sum()
        residual = counts - p[:, None] * total
        return p, residual.std(1, ddof=1) / (np.sqrt(env.size) * total.mean())

    low, se_low = estimate(1024, 87)
    high, se_high = estimate(2048, 88)
    assert np.all(np.abs(low - high) < 4 * np.hypot(se_low, se_high))
    np.testing.assert_allclose(high, [0.33, 0.13], atol=0.02)
