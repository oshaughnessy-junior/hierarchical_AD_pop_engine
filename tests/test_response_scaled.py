"""Scale-invariant grid solver against the original implicit solver."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from hierarchical_ad_pop_engine.grids import BinaryGrid  # noqa: E402
from hierarchical_ad_pop_engine.kernels import log_pairing_kernel_grid  # noqa: E402
from hierarchical_ad_pop_engine.response import implicit, scaled  # noqa: E402
from hierarchical_ad_pop_engine.response.coagulation import build_gaussian_coagulation  # noqa: E402
from hierarchical_ad_pop_engine.spin_orientation import Aligned, Fisher, Isotropic  # noqa: E402

LEGACY = {"recoil": "legacy", "radiated_mass": "legacy"}
GRID = BinaryGrid.default(m_min=5.0, m_max=200.0, n_m=24, n_chi=8)


def _response(orientation=None, retention_kind="sigmoid", mu=12.0, b=2.0, grid=GRID):
    r = build_gaussian_coagulation(
        mu=mu, sigma=3.0, m_min=5.0, m_max=200.0, natal_spin_loc=0.0, natal_spin_scale=0.2,
        kernel_b=b, grid=grid, solver="implicit",
    )
    return dataclasses.replace(
        r, orientation=orientation or Aligned(), retention_kind=retention_kind
    )


@pytest.mark.parametrize(
    "orientation, kind",
    [
        (Aligned(), "sigmoid"),
        (Isotropic.default(), "sigmoid"),
        (Isotropic.default(), "heaviside"),
        (Fisher.default(kappa=jnp.asarray(3.0)), "sigmoid"),
    ],
)
def test_gain_and_loss_match_the_pair_scan(orientation, kind):
    r = _response(orientation, kind)
    # Random density, empty above node 12 so that every remnant stays on the grid.
    N = jnp.asarray(np.random.default_rng(0).random((24, 8))).at[12:].set(0.0)
    tables = scaled.build_pair_tables(GRID, 300.0, orientation, retention_kind=kind, **LEGACY)
    p = scaled.make_problem(r, 1.0, tables, legacy_edges=True)
    gain = implicit.gain_density(N, log_pairing_kernel_grid(GRID.m, **r.kernel_params), r, 300.0)
    loss = implicit.loss_density(N, r, jnp.asarray(300.0))
    np.testing.assert_allclose(scaled._gain(N, p), gain, atol=1e-11 * float(gain.max()))
    np.testing.assert_allclose(N * scaled._loss_rate(N, p), loss, atol=1e-11 * float(loss.max()))
    # One measure for gain and loss: each retained merger turns two objects into one.
    p = scaled.make_problem(r, 1.0, tables)
    born = float(jnp.sum(scaled._gain(N, p) * p.w_loss))
    consumed = float(jnp.sum(N * scaled._loss_rate(N, p) * p.w_loss))
    assert born == pytest.approx(0.5 * consumed, rel=1e-10)


def test_fixed_point_matches_picard_with_legacy_edges():
    r = _response()
    old = implicit.solve_implicit_fixed_point(r, jnp.asarray(1e3), epsilon=1.0, tol=1e-11)
    new = scaled.solve_scaled_fixed_point(
        r, 1e3, epsilon=1.0, tol=1e-12, legacy_edges=True, **LEGACY
    )
    np.testing.assert_allclose(new.N[:-1], old.N[:-1], atol=1e-8 * float(old.N.max()))


@pytest.mark.parametrize("epsilon", [1.0, 100.0, 1e4])
def test_solves_the_equation_at_any_coupling(epsilon):
    r = _response()
    tables = scaled.build_pair_tables(GRID, 1e3)
    s = scaled.solve_scaled_fixed_point(r, 1e3, epsilon=epsilon, tables=tables)
    assert float(s.final_diff) < 1e-8
    assert bool(jnp.all(s.N >= 0))
    p = scaled.make_problem(r, epsilon, tables)
    source = p.natal + epsilon * scaled._gain(s.N, p)
    sink = s.N * (1.0 + epsilon * scaled._loss_rate(s.N, p))
    assert float(jnp.sum(jnp.abs(source - sink)) / jnp.sum(sink)) < 1e-7


def test_gradients_match_finite_differences():
    iso = Isotropic.default()
    shift = scaled.remnant_shift_range(GRID, iso)

    def f(x):
        t = scaled.build_pair_tables(GRID, x[3], iso, shift_range=shift)
        r = _response(iso, mu=x[0], b=x[1])
        s = scaled.solve_scaled_fixed_point(
            r, x[3], epsilon=x[2], tables=t, tol=1e-13, adjoint_tol=1e-12
        )
        return jnp.sum(jnp.where(GRID.m > 18, 1.0, 0.0)[:, None] * s.N)

    f = jax.jit(f)
    x = jnp.asarray([12.0, 2.0, 3.0, 300.0])
    # Retention averaged over the phase has square-root edges in v_esc, so its step is small.
    step = jnp.asarray([1e-4, 1e-4, 1e-4, 1e-4])
    fd = [(f(x.at[i].add(h)) - f(x.at[i].add(-h))) / (2 * h) for i, h in enumerate(step)]
    np.testing.assert_allclose(jax.jit(jax.grad(f))(x), jnp.asarray(fd), rtol=1e-5)


def test_natal_density_is_continuous_at_the_grid_edge():
    """The first mass node used to drop out of the support depending on rounding."""
    assert float(GRID.m[0]) == 5.0 and float(GRID.m[-1]) == 200.0
    edge = jax.jit(lambda mu: _response(mu=mu)._natal_log_density()[0, 0])
    assert np.all([float(edge(mu)) > -50 for mu in np.linspace(10, 14, 23)])


def test_rejects_a_grid_that_is_not_log_uniform():
    m = jnp.linspace(5.0, 200.0, 24)
    with pytest.raises(ValueError, match="log m"):
        scaled.build_pair_tables(BinaryGrid(m=m, chi=GRID.chi, log_m=jnp.log(m)), 300.0)


def test_no_ejection_ignores_the_escape_speed():
    iso = Isotropic.default()
    a, b = (scaled.build_pair_tables(GRID, v, iso, recoil="none") for v in (1.0, 1e3))
    np.testing.assert_allclose(a.retain, 1.0, rtol=1e-12)
    np.testing.assert_array_equal(a.remnant, b.remnant)
