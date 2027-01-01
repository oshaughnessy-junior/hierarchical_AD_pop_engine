"""Recoil from the published fit.

`.kick` and `.kick_vector` are kept for earlier results, but they differ from the fit
they cite. The aligned-spin recoil there uses 6.0e4 km/s, the coefficient of the superkick
term, in place of 6.9e3 km/s, and multiplies the heavier spin by ``q``, not the
lighter one. Its two in-plane components are added at a right angle, not at 145
degrees.

Recoil: Lousto et al. 2012, arXiv:1201.1923, as in ``clusterbh_jax``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["recoil_components", "recoil_speed", "retention_probability"]


def recoil_components(
    q: Array, heavy: tuple[Array, Array, Array], light: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """In-plane speed squared and out-of-plane amplitude, in km/s.

    ``heavy`` and ``light`` are spin components ``(x, y, z)`` with ``z`` along the orbital
    angular momentum. The recoil speed is ``sqrt(in_plane + (amplitude * cos(phase))**2)``
    for a merger phase that is uniform in the population.
    """
    eta = q / (1 + q) ** 2
    v_mass = 1.2e4 * eta**2 * (1 - q) / (1 + q) * (1 - 0.93 * eta)
    v_spin = 6.9e3 * eta**2 * (heavy[2] - q * light[2]) / (1 + q)
    in_plane = v_mass**2 + v_spin**2 + 2 * v_mass * v_spin * jnp.cos(jnp.deg2rad(145.0))
    s = 2 * (heavy[2] + q**2 * light[2]) / (1 + q) ** 2
    poly = 3677.76 + s * (2481.21 + s * (1792.45 + s * 1506.52))
    dx, dy = heavy[0] - q * light[0], heavy[1] - q * light[1]
    return in_plane, 16 * eta**2 / (1 + q) * poly * jnp.sqrt(dx**2 + dy**2 + 1e-24)


def recoil_speed(in_plane: Array, amplitude: Array, phase: Array) -> Array:
    """Recoil speed in km/s at a given merger phase, from :func:`recoil_components`."""
    return jnp.sqrt(in_plane + (amplitude * jnp.cos(phase)) ** 2 + 1e-12)


def retention_probability(in_plane: Array, amplitude: Array, v_esc: Array) -> Array:
    """Probability that the recoil stays below ``v_esc``, averaged over the phase.

    Exact for a uniform phase. It is smooth in ``v_esc`` when the spins are tilted and a
    step when they are aligned.
    """
    room = v_esc**2 - in_plane
    safe = jnp.where(room > 0, room, 1.0)
    x = jnp.sqrt(safe) / jnp.maximum(amplitude, 1e-12)
    inside = x < 1
    p = jnp.where(inside, 2 / jnp.pi * jnp.arcsin(jnp.where(inside, x, 0.5)), 1.0)
    return jnp.where(room > 0, p, 0.0)
