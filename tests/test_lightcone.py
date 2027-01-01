"""Light-cone layer: limits with known answers, gradients, and existing-engine parity."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from hierarchical_ad_pop_engine.contracts import EnvBatch, MergerAtoms, check_atoms, flatten
from hierarchical_ad_pop_engine.lightcone import (
    ClockedCoagulation,
    EnvironmentPopulation,
    FlatLCDM,
    LightCone,
    LogNormal,
    LogNormalPeakRate,
    MadauRate,
    PowerLaw,
    draw_catalog,
    grid_log_q,
    star_cluster_batch,
)
from hierarchical_ad_pop_engine.lightcone.recoil import recoil_speed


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


def test_merger_sequence_matches_enumerating_every_pair():
    # The same cascade with each pair drawn from the full table of K_ij: no rejection,
    # no pool bookkeeping. Compares the share of mergers with a remnant parent.
    n, n_merge = 60, 42
    theta = dict(THETA, kernel_b=2.0, chi_max=0.0)
    env = cluster_env(600, 1e9, float(n), 1e3)
    atoms = ClockedCoagulation(n_max=n, t_max=1e6).solve(theta, env, jax.random.PRNGKey(4))
    gen = np.maximum(atoms.gen1, atoms.gen2)[:, :n_merge]
    p = 1 - THETA["alpha"]
    share = []
    for seed in range(600):
        rng = np.random.default_rng(seed)
        m = (5.0**p + rng.uniform(size=n) * (40.0**p - 5.0**p)) ** (1 / p)
        g, seen = np.ones(n), []
        for _ in range(n_merge):
            i, j = np.triu_indices(len(m), 1)
            cumulative = np.cumsum((np.minimum(m[i], m[j]) / np.maximum(m[i], m[j])) ** 2)
            k = np.searchsorted(cumulative, rng.uniform() * cumulative[-1])
            i, j = i[k], j[k]
            seen.append(max(g[i], g[j]))
            eta = m[i] * m[j] / (m[i] + m[j]) ** 2
            # Zero natal spin; the spin dependence of the radiated energy is small here.
            m_new = (m[i] + m[j]) * (1 - _radiated(eta))
            m = np.append(np.delete(m, [i, j]), m_new)
            g = np.append(np.delete(g, [i, j]), max(g[i], g[j]) + 1)
        share.append([np.mean(np.array(seen) > k) for k in (1, 2)])
    share = np.array(share)
    for k in (1, 2):
        mine, ref = (gen > k).mean(1), share[:, k - 1]
        err = np.sqrt(mine.var() / 600 + ref.var() / 600)
        assert abs(mine.mean() - ref.mean()) < 4 * err


def _radiated(eta):
    from hierarchical_ad_pop_engine.remnants.mass import _P0
    return _P0 * eta**2


def test_recoil_against_known_values():
    def v(q, s1, s2, phase=0.0):
        return float(recoil_speed(1.0, q, jnp.array(s1, float), jnp.array(s2, float), phase))

    zero = [0, 0, 0]
    # Non-spinning binaries peak near 175 km/s at q = 0.36 (Gonzalez et al. 2007).
    speeds = [v(q, zero, zero) for q in np.linspace(0.1, 1, 91)]
    assert max(speeds) == pytest.approx(175, abs=3)
    assert np.linspace(0.1, 1, 91)[np.argmax(speeds)] == pytest.approx(0.36, abs=0.03)
    # Equal masses with opposite aligned spins: H chi / 16.
    assert v(1.0, [0, 0, 0.8], [0, 0, -0.8]) == pytest.approx(6.9e3 * 0.8 / 16, rel=1e-6)
    # Opposite in-plane spins: the superkick is V11 chi, at the best phase.
    assert v(1.0, [0.9, 0, 0], [-0.9, 0, 0]) == pytest.approx(3677.76 * 0.9, rel=1e-6)
    # Opposing in-plane spins weigh as |s_heavy - q s_light|, so the same spin counts
    # 1/q times more on the heavier black hole.
    mass_only = v(0.2, zero, zero)
    heavy = np.sqrt(v(0.2, [0.9, 0, 0], zero) ** 2 - mass_only**2)
    light = np.sqrt(v(0.2, zero, [0.9, 0, 0]) ** 2 - mass_only**2)
    assert heavy / light == pytest.approx(5.0, rel=1e-6)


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
