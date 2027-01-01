"""Place solver mergers on the past light cone.

For atom ``a`` from environment ``e(a)``, the comoving merger rate at redshift ``z`` is

    R_a(z) = w_a * psi(z_f) * p(env | z_f) / (E * q(env)),   t(z_f) = t(z) - age_a,

and zero when the environment would have formed before ``z_start``. The detector sees

    dN_a / (dt_det dz) = R_a(z) * dVc/dz / (1 + z).

There is no extra Jacobian: both rates are per unit source time, and a fixed delay
maps an interval of formation time onto an equal interval of merger time.
"""

from __future__ import annotations

from typing import Callable, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..contracts import EnvBatch, MergerAtoms
from .cosmology import FlatLCDM
from .environments import EnvironmentPopulation
from .formation import FormationHistory


def grid_log_q(cell_widths: Array) -> Array:
    """``log_q`` for a quadrature grid, so that the batch mean equals the integral.

    ``cell_widths`` are the weights in ``ln`` of each gridded property, multiplied
    together for a product grid.
    """
    return -jnp.log(cell_widths) - jnp.log(cell_widths.shape[0])


class LightCone(eqx.Module):
    """Cosmic history in front of a fixed bank of solver output.

    All numeric fields are differentiable, and none requires a new solver run.
    ``atoms`` must be flat, with one atom axis; see ``contracts.flatten``.
    """

    formation: FormationHistory
    population: EnvironmentPopulation = EnvironmentPopulation()
    cosmology: FlatLCDM = eqx.field(default_factory=FlatLCDM)
    z_max: float = eqx.field(static=True, default=4.0)
    z_start: float = eqx.field(static=True, default=20.0)
    n_z: int = eqx.field(static=True, default=48)
    #: False ignores the clock and lets every merger happen at formation.
    delays: bool = eqx.field(static=True, default=True)

    def nodes(self) -> tuple[Array, Array]:
        """Gauss-Legendre redshift nodes and weights on ``[0, z_max]``."""
        x, w = np.polynomial.legendre.leggauss(self.n_z)
        return jnp.asarray(0.5 * self.z_max * (x + 1.0)), jnp.asarray(0.5 * self.z_max * w)

    def _check(self, atoms: MergerAtoms) -> None:
        if atoms.m1.ndim != 1:
            raise ValueError("flatten the atoms first; expected one atom axis")
        if self.delays and not atoms.has_clock:
            raise ValueError(
                "these atoms carry no physical clock, so merger delays are undefined. "
                "Use a solver with a clock, or LightCone(delays=False)."
            )

    def formation_redshift(self, atoms: MergerAtoms, z: Array) -> tuple[Array, Array]:
        """Formation redshift of each atom if it merges at ``z``, and whether allowed.

        ``z`` is a scalar or one value per atom. Forbidden entries return ``z``.
        """
        z = jnp.broadcast_to(z, atoms.age.shape)
        if not self.delays:
            return z, z <= self.z_start
        t_form = self.cosmology.age(z) - atoms.age
        ok = t_form >= self.cosmology.age(jnp.asarray(self.z_start))
        z_form = self.cosmology.z_at_age(jnp.where(ok, t_form, 1.0))
        # Exact at zero age, where the round trip would leave rounding error.
        return jnp.where(ok & (atoms.age > 0), z_form, z), ok

    def log_rate(self, atoms: MergerAtoms, env: EnvBatch, z: Array) -> Array:
        """``ln R_a(z)``: comoving merger rate each atom stands for, Gpc^-3 yr^-1."""
        self._check(atoms)
        z_form, ok = self.formation_redshift(atoms, z)
        out = atoms.log_w + self.formation.log_rate(z_form) - jnp.log(env.size)
        if self.population.factors:
            out = out + self.population.log_prob(env, atoms.env_index, z_form)
            out = out - env.log_q[atoms.env_index]
        return jnp.where(ok, out, -jnp.inf)

    def log_detector_density(self, atoms: MergerAtoms, env: EnvBatch, z: Array) -> Array:
        """``ln dN_a/(dt_det dz)``: full-sky mergers per detector year per unit redshift."""
        return (
            self.log_rate(atoms, env, z)
            + jnp.log(self.cosmology.dvc_dz(jnp.asarray(z)))
            - jnp.log1p(z)
        )

    def merger_rate(
        self, atoms: MergerAtoms, env: EnvBatch, z: Array, select: Optional[Array] = None
    ) -> Array:
        """Comoving merger rate density at each redshift in the 1D array ``z``.

        ``select`` multiplies each atom: a mask, a histogram bin or a smooth cut.
        """
        keep = jnp.ones(atoms.m1.shape) if select is None else select
        return jax.lax.map(lambda zi: jnp.sum(keep * jnp.exp(self.log_rate(atoms, env, zi))), z)

    def expected_count(
        self,
        atoms: MergerAtoms,
        env: EnvBatch,
        pdet: Optional[Callable[[MergerAtoms, Array], Array]] = None,
        t_obs: float = 1.0,
    ) -> Array:
        """Mergers expected in ``t_obs`` detector years out to ``z_max``.

        ``pdet(atoms, z)`` returns a detection probability per atom at scalar ``z``.
        """

        @jax.checkpoint
        def at(node):
            z, w = node
            rate = jnp.exp(self.log_detector_density(atoms, env, z))
            return w * jnp.sum(rate if pdet is None else rate * pdet(atoms, z))

        return t_obs * jnp.sum(jax.lax.map(at, self.nodes()))

    def log_likelihood(
        self,
        atoms: MergerAtoms,
        env: EnvBatch,
        event_log_like: Callable[[MergerAtoms, Array], Array],
        pdet: Optional[Callable[[MergerAtoms, Array], Array]] = None,
        t_obs: float = 1.0,
    ) -> Array:
        """Inhomogeneous Poisson log likelihood of a catalog.

        ``event_log_like(atoms, z)`` returns ``(n_events, n_atoms)``: the likelihood
        of each event's data given source parameters, including redshift, without a
        detection probability. Events must be resolved by ``n_z`` redshift nodes.
        """

        @jax.checkpoint
        def at(node):
            z, w = node
            log_n = self.log_detector_density(atoms, env, z) + jnp.log(w * t_obs)
            n = jnp.exp(log_n)
            mu = jnp.sum(n if pdet is None else n * pdet(atoms, z))
            # An event can have no support at a node even when its integral
            # is positive. Avoid differentiating logsumexp of all -inf.
            terms = event_log_like(atoms, z) + log_n
            empty = jnp.all(jnp.isneginf(terms), axis=-1)
            safe = jnp.where(empty[..., None], 0.0, terms)
            return mu, jnp.where(empty, -jnp.inf, jax.nn.logsumexp(safe, axis=-1))

        mu, log_i = jax.lax.map(at, self.nodes())
        return jnp.sum(jax.nn.logsumexp(log_i, axis=0)) - jnp.sum(mu)

    # --- Is the bank still good enough? ---------------------------------------

    def proposal_check(self, env: EnvBatch, z_form: Array) -> tuple[Array, Array]:
        """Coverage of the population by the bank at each formation redshift.

        Returns the effective number of environments under ``p/q`` and the mean of
        ``p/q``, which should be 1. A low first number or a second far from 1 means
        that the bank must be rebuilt for this population.
        """
        index = jnp.arange(env.size)

        def at(z):
            z = jnp.broadcast_to(z, index.shape)
            if not self.population.factors:
                return jnp.asarray(float(env.size)), jnp.asarray(1.0)
            ratio = jnp.exp(self.population.log_prob(env, index, z) - env.log_q)
            return _ess(ratio), jnp.mean(ratio)

        return jax.lax.map(at, z_form)

    def rate_ess(
        self, atoms: MergerAtoms, env: EnvBatch, z: Array, select: Optional[Array] = None
    ) -> Array:
        """Effective number of environments behind :meth:`merger_rate` at each ``z``.

        Mergers in one environment are correlated, so this counts environments and
        not atoms. Evaluate it with ``select`` on the tail of interest.
        """
        keep = jnp.ones(atoms.m1.shape) if select is None else select

        def at(zi):
            w = keep * jnp.exp(self.log_rate(atoms, env, zi))
            return _ess(jax.ops.segment_sum(w, atoms.env_index, env.size))

        return jax.lax.map(at, z)


def _ess(w: Array) -> Array:
    return jnp.sum(w) ** 2 / jnp.maximum(jnp.sum(w**2), jnp.finfo(w.dtype).tiny)
