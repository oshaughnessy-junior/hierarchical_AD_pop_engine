"""Recoil speed from the published Lousto-Zlochower fit, arXiv:1201.1923.

Used by the reference solver in place of ``remnants.kick`` and ``remnants.kick_vector``,
which use a coefficient of 6.0e4 km/s for the aligned-spin term instead of the published
6.9e3 km/s, and weight the spins of the lighter and heavier black hole the other way round.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

_A, _B, _H = 1.2e4, -0.93, 6.9e3  # km/s, dimensionless, km/s
_XI = jnp.deg2rad(145.0)
_V11, _VA, _VB, _VC = 3677.76, 2481.21, 1792.45, 1506.52  # km/s


def recoil_speed(m1: Array, m2: Array, s1: Array, s2: Array, phase: Array) -> Array:
    """Recoil in km/s. ``m1 >= m2``, and ``s1`` and ``s2`` are spin vectors with the
    orbital angular momentum along z. ``phase`` is the phase of the superkick, which
    depends on the merger phase and is uniform for an unselected population."""
    q = m2 / m1
    eta2 = (q / (1.0 + q) ** 2) ** 2
    v_mass = _A * eta2 * (1.0 - q) / (1.0 + q) * (1.0 + _B * q / (1.0 + q) ** 2)
    delta = (s1 - q * s2) / (1.0 + q)
    v_perp = _H * eta2 * delta[2]
    s = 2.0 * (s1[2] + q**2 * s2[2]) / (1.0 + q) ** 2
    poly = _V11 + s * (_VA + s * (_VB + s * _VC))
    v_par = 16.0 * eta2 * poly * jnp.hypot(delta[0], delta[1]) * jnp.cos(phase)
    return jnp.sqrt(v_mass**2 + v_perp**2 + 2.0 * v_mass * v_perp * jnp.cos(_XI) + v_par**2)
