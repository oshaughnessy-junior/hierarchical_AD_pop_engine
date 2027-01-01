"""Published recoil and radiated-mass fits against known values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hierarchical_ad_pop_engine.remnants.published import (
    radiated_fraction,
    recoil_components,
    recoil_speed,
    retention_probability,
)


def _aligned(q, heavy, light):
    return recoil_components(q, (0.0, 0.0, heavy), (0.0, 0.0, light))


def test_radiated_mass():
    # Barausse et al. 2012: 4.83% for equal nonspinning holes. In the test-particle limit the
    # energy lost is the binding energy at the innermost stable orbit.
    assert float(radiated_fraction(1.0, 0.0, 0.0)) == pytest.approx(0.04827, abs=1e-5)
    q = 1e-4
    assert float(radiated_fraction(q, 0.0, 0.0)) / q == pytest.approx(1 - np.sqrt(8 / 9), rel=1e-2)
    # Spins along the orbit radiate more, and the slope stays finite at zero spin.
    assert radiated_fraction(1.0, 0.7, 0.7) > radiated_fraction(1.0, -0.7, -0.7)
    assert np.isfinite(float(jax.grad(radiated_fraction, 1)(0.8, 0.0, 0.0)))


def test_recoil_of_nonspinning_holes():
    # The mass-asymmetry kick peaks near 175 km/s at q = 0.36 (Gonzalez et al. 2007).
    q = jnp.linspace(0.05, 1.0, 400)
    v = jnp.sqrt(_aligned(q, 0.0, 0.0)[0])
    assert float(jnp.max(v)) == pytest.approx(175, abs=11)
    assert float(q[jnp.argmax(v)]) == pytest.approx(0.36, abs=0.04)
    assert float(v[-1]) == 0.0


def test_recoil_multiplies_the_lighter_spin_by_q():
    # The spin term vanishes when chi_heavy = q * chi_light.
    q = 0.5
    np.testing.assert_allclose(_aligned(q, 0.3, 0.6)[0], _aligned(q, 0.0, 0.0)[0], rtol=1e-5)
    # Equal masses, spins +chi and -chi: 6900 / 16 * chi km/s.
    assert float(jnp.sqrt(_aligned(1.0, 0.5, -0.5)[0])) == pytest.approx(6900 / 16 * 0.5, rel=1e-5)


def test_retention_is_the_phase_average_of_a_step():
    parts = recoil_components(0.8, (0.5, 0.0, 0.3), (-0.2, 0.3, 0.1))
    phase = (np.arange(200_000) + 0.5) * np.pi / 200_000
    speed = np.asarray(recoil_speed(*parts, phase))
    for v_esc in (50.0, 300.0, 800.0, 5000.0):
        expected = np.mean(speed < v_esc)
        assert float(retention_probability(*parts, v_esc)) == pytest.approx(expected, abs=1e-3)
    assert float(jax.grad(lambda v: retention_probability(*parts, v))(800.0)) > 0


def test_unequal_mass_spin_derivative_at_zero():
    def energy(x):
        return radiated_fraction(0.2, x, 0.0)

    h = 0.01
    slope = (energy(h) - energy(-h)) / (2 * h)
    assert float(jax.grad(energy)(0.0)) == pytest.approx(float(slope), rel=0.002)
