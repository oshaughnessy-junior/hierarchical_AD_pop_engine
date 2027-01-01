"""Comoving formation rate of environments, in Gpc^-3 yr^-1 of source-frame time.

Any Equinox module with ``log_rate(z)`` works. Return ``-inf`` where nothing forms.
"""

from __future__ import annotations

from typing import Protocol

import equinox as eqx
import jax.numpy as jnp
from jax import Array


class FormationHistory(Protocol):
    def log_rate(self, z: Array) -> Array: ...


class MadauRate(eqx.Module):
    """Double power law in ``1+z``, equal to ``exp(log_r0)`` at ``z = 0``.

    Same shape function as ``gwkokab``'s ``MadauDickinsonRedshiftModel``, without the
    volume and time-dilation factors.
    """

    log_r0: Array
    kappa: Array = 2.7
    gamma: Array = 5.6
    z_peak: Array = 1.9

    def log_rate(self, z: Array) -> Array:
        log_zp1 = jnp.log1p(z)
        turn = self.gamma * jnp.log1p(self.z_peak)
        return (
            self.log_r0
            + self.kappa * log_zp1
            + jnp.logaddexp(0.0, turn)
            - jnp.logaddexp(turn, self.gamma * log_zp1)
        )


class LogNormalPeakRate(eqx.Module):
    """Single peak, log-normal in ``1+z``, as used for globular clusters.

    ``log_peak`` is the log rate at ``z_peak``. ``width`` is the width in redshift
    near the peak.
    """

    log_peak: Array
    z_peak: Array = 3.2
    width: Array = 1.0

    def log_rate(self, z: Array) -> Array:
        s = self.width / (1.0 + self.z_peak)
        return self.log_peak - 0.5 * ((jnp.log1p(z) - jnp.log1p(self.z_peak)) / s) ** 2
