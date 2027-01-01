"""Flat LCDM times and volumes, differentiable in ``h0`` and ``omega_m``.

Ages use the closed form for matter plus a cosmological constant, so the map from
merger redshift and delay to formation redshift needs no table. Radiation is
neglected, which makes ages too large by about 3 Myr at high redshift.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

_C_KM_S = 299792.458
_GYR_KM_S_MPC = 977.7922216807892  # 1 / (1 km/s/Mpc) in Gyr

# Gauss-Legendre nodes on [0, 1] for the comoving distance.
_X, _W = np.polynomial.legendre.leggauss(32)
_X, _W = 0.5 * (_X + 1.0), 0.5 * _W


class FlatLCDM(eqx.Module):
    """Defaults match ``gwkokab``'s default cosmology (Planck 2015)."""

    h0: Array = eqx.field(default=67.74, converter=jnp.asarray)
    omega_m: Array = eqx.field(default=0.3075, converter=jnp.asarray)

    def efunc(self, z: Array) -> Array:
        return jnp.sqrt(self.omega_m * (1.0 + z) ** 3 + 1.0 - self.omega_m)

    def _age_scale(self) -> tuple[Array, Array]:
        omega_l = 1.0 - self.omega_m
        scale = 2.0 * _GYR_KM_S_MPC / (3.0 * self.h0 * jnp.sqrt(omega_l))
        return scale, jnp.sqrt(omega_l / self.omega_m)

    def age(self, z: Array) -> Array:
        """Age of the universe at ``z``, in Gyr."""
        scale, ratio = self._age_scale()
        return scale * jnp.arcsinh(ratio * (1.0 + z) ** -1.5)

    def z_at_age(self, t: Array) -> Array:
        """Inverse of :meth:`age`. ``t`` must be positive."""
        scale, ratio = self._age_scale()
        return (ratio / jnp.sinh(t / scale)) ** (2.0 / 3.0) - 1.0

    def comoving_distance(self, z: Array) -> Array:
        """Mpc. Quadrature in ``ln(1+z)``, accurate to about 1e-10 for ``z < 30``."""
        z = jnp.asarray(z)
        log1pz = jnp.log1p(z)[..., None]
        zp = jnp.expm1(log1pz * _X)
        integrand = (1.0 + zp) / self.efunc(zp)
        return _C_KM_S / self.h0 * jnp.sum(integrand * _W, axis=-1) * log1pz[..., 0]

    def dvc_dz(self, z: Array) -> Array:
        """Full-sky comoving volume per unit redshift, in Gpc^3."""
        dc = self.comoving_distance(z)
        return 4.0 * jnp.pi * dc**2 * _C_KM_S / (self.h0 * self.efunc(z)) * 1e-9
