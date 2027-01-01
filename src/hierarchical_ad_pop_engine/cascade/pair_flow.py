r"""Differentiable merger cascade with a clock, batched over environments.

The pool is a fixed number of slots. Slot ``i`` holds ``o_i * n_bh / n_seed`` black holes,
with ``o_i = 1`` for the first generation, and the mean-field equations are

.. math::  \dot o_i = -\sum_j k_{ij}\, o_i o_j, \qquad
           k_{ij} = \Gamma\, K(m_i, m_j)\, n_{\rm bh}/n_{\rm seed} .

Each step is a random-batch step: the slots in use are paired at random, and every pair
reacts alone for the step with its rate multiplied by ``N - 1``, so that the expected
flow is the full sum. The two-body reaction is solved exactly, which keeps occupancies
positive at any step size.

Two errors set the defaults. Late generations come out too rare if ``births * n_steps`` is
below about three times ``n_seed``, or if the steps are long: with 60% of the pool merged,
generation 3 or later agrees with a direct simulation within its 1.5% error. The pool
empties slightly too slowly in proportion to ``births / n_seed``, because more slots hold
little: up to 1.3% too many black holes are left at the defaults. To converge, raise
``n_steps`` at fixed ``births``, or ``n_seed`` and ``n_steps`` together.

Following the remnant of every pair would fill the memory with small occupancies. A
uniformly random subset of ``births`` pairs is kept in each step, with weights scaled up
to compensate, which leaves the expected flow of the step unchanged. The same subset
becomes the merger atoms.

The random numbers do not depend on ``theta`` or the environment, so for a fixed key the
atoms are continuous functions of both. Gradients are the derivatives of that function.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.stats import norm

from ..contracts import EnvBatch, MergerAtoms
from ..remnants.kick_vector import v_kick_vec
from ..remnants.mass import M_rem
from ..remnants.published import radiated_fraction, recoil_components, retention_probability
from ..remnants.spin_vector import chi_rem_vec
from .settings import CascadeSettings, kernel_K

__all__ = ["CascadeReport", "PairFlowSolver", "gaussian_natal", "powerlaw_natal"]


def gaussian_natal(theta: dict, m: Array) -> Array:
    """Log of an unnormalised natal mass density, Gaussian in ``m``."""
    return norm.logpdf(m, theta["mu"], theta["sigma"])


def powerlaw_natal(theta: dict, m: Array) -> Array:
    """Log of an unnormalised natal mass density ``m ** -alpha``."""
    return -theta["alpha"] * jnp.log(m)


class CascadeReport(NamedTuple):
    """Per-environment diagnostics."""

    #: Black holes left at ``t_max``.
    n_left: Array
    #: Largest fraction of the pool consumed in one step. Raise ``n_steps`` if large.
    max_step: Array


def _draw(log_pdf: Array, grid: Array, u: Array) -> Array:
    """Inverse-CDF draws from a piecewise-linear density; smooth in the density."""
    p = jnp.exp(log_pdf - jnp.max(log_pdf))
    cdf = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (p[1:] + p[:-1]) * jnp.diff(grid))])
    cdf = cdf / cdf[-1]
    i = jnp.clip(jnp.searchsorted(cdf, u, side="right") - 1, 0, grid.size - 2)
    width = cdf[i + 1] - cdf[i]
    frac = jnp.where(width > 0, (u - cdf[i]) / jnp.where(width > 0, width, 1.0), 0.0)
    return grid[i] + (grid[i + 1] - grid[i]) * frac


def _react(o1: Array, o2: Array, c: Array) -> Array:
    """Amount consumed when ``o1' = o2' = -o1 o2`` runs from the given start for time ``c``."""
    big, small = jnp.maximum(o1, o2), jnp.minimum(o1, o2)
    x = (big - small) * c
    safe = jnp.where(x > 1e-8, x, 1.0)
    cf = c * jnp.where(x > 1e-8, -jnp.expm1(-safe) / safe, 1.0)
    return big * small * cf / (1 + small * cf)


class PairFlowSolver(eqx.Module):
    """An :class:`~hierarchical_ad_pop_engine.contracts.EnvironmentSolver`.

    ``theta`` needs ``m_min``, ``m_max``, ``chi_loc``, ``chi_scale``, ``kernel_a``, ``kernel_b``
    and whatever ``log_natal_mass`` reads. Natal spins are a Gaussian truncated to
    ``[0, 1]``.

    Two optional entries of ``env.extras`` are used, as in the clocked reference solver:
    ``m_max`` [solar masses] replaces ``theta["m_max"]``, and ``t_expand`` [Gyr] makes the
    environment expand with ``tau = 1 + t / t_expand``, so that the escape speed falls as
    ``tau ** (-1/3)`` and the merger rate as ``1 / tau``.
    """

    log_natal_mass: Callable = eqx.field(static=True, default=gaussian_natal)
    #: Integration time in Gyr after the environment forms.
    t_max: float = 13.0
    n_seed: int = eqx.field(static=True, default=1024)
    n_steps: int = eqx.field(static=True, default=128)
    #: Remnants and atoms kept per step; there are ``n_steps * births`` atoms. Keep that
    #: product at least three times ``n_seed``, or late generations come out too rare.
    births: int = eqx.field(static=True, default=32)
    #: Spin-orientation model, or None for aligned spins.
    orientation: Optional[eqx.Module] = None
    #: "published" or "legacy" (see :mod:`..remnants.published`), or "none" to keep every
    #: remnant whatever ``v_esc`` is.
    recoil: str = eqx.field(static=True, default="published")
    radiated_mass: str = eqx.field(static=True, default="published")
    #: Only the single-kernel options are supported.
    settings: CascadeSettings = CascadeSettings()
    #: Use the same random numbers in every environment. Results are then smooth
    #: across environments, but their sampling errors do not average out.
    common_draws: bool = eqx.field(static=True, default=False)
    #: Environments solved at once. Peak memory grows with this, not with their number.
    batch: int = eqx.field(static=True, default=32)

    def __check_init__(self):
        if self.recoil not in ("published", "legacy", "none"):
            raise ValueError("recoil must be 'published', 'legacy' or 'none'")
        if self.radiated_mass not in ("published", "legacy"):
            raise ValueError("radiated_mass must be 'published' or 'legacy'")
        s = self.settings
        if s.exchange_mode or s.sumk_on or s.driven_mode or s.kernel_2g_on or s.segregation_n:
            raise NotImplementedError(
                "PairFlowSolver supports one pairwise kernel: no exchange, second kernel, "
                "driven pool, second-generation boost or segregated draws"
            )
        if 2 * self.births > self.n_seed:
            raise ValueError("births must be at most n_seed / 2")

    # -- contract ---------------------------------------------------------------

    def solve(self, theta: dict, env: EnvBatch, key: Array) -> MergerAtoms:
        return self.solve_with_report(theta, env, key)[0]

    def solve_with_report(self, theta, env: EnvBatch, key) -> tuple[MergerAtoms, CascadeReport]:
        row = (env.v_esc, env.n_bh, env.log_rate_const, env.extras)
        if self.common_draws:
            shared, xs = self._randoms(key), (row, None)
        else:
            shared, xs = None, (row, jax.random.split(key, env.size))

        def one(x):
            row, k = x
            return self._one(theta, row, shared if k is None else self._randoms(k))

        if env.size <= self.batch:
            out = jax.vmap(one)(xs)
        else:
            # Recomputing each group in the backward pass keeps only its inputs in memory.
            out = jax.lax.map(jax.checkpoint(one), xs, batch_size=self.batch)
        atoms, report = out
        index = jnp.broadcast_to(jnp.arange(env.size)[:, None], atoms["m1"].shape)
        return MergerAtoms(env_index=index, has_clock=True, **atoms), report

    # -- internals --------------------------------------------------------------

    def _randoms(self, key):
        k_mass, k_spin, k_shuffle, k_pair, k_age, k_tilt = jax.random.split(key, 6)
        n, b, t = self.n_seed, self.births, self.n_steps
        # Stratified in mass and in spin, with the spin strata shuffled.
        u_mass = (jnp.arange(n) + jax.random.uniform(k_mass, (n,))) / n
        u_spin = (jnp.arange(n) + jax.random.uniform(k_spin, (n,))) / n
        u_spin = jax.random.permutation(k_shuffle, u_spin)
        slots = n + t * b

        def order(k):
            # Random order of the slots in use, with the unused slots last.
            r = jax.random.uniform(jax.random.fold_in(k_pair, k), (slots,))
            return jnp.argsort(jnp.where(jnp.arange(slots) < n + k * b, r, 2.0))

        u_age = jax.random.uniform(k_age, (t, b))
        tilts = None
        if self.orientation is not None:
            t1, p1, t2, p2 = self.orientation.sample(k_tilt, t * b)
            tilts = jnp.stack([jnp.cos(t1), jnp.cos(t2), p2 - p1]).reshape(3, t, b)
            tilts = jnp.moveaxis(tilts, 1, 0)
        return u_mass, u_spin, jax.lax.map(order, jnp.arange(t)), u_age, tilts

    def _remnant(self, m1, m2, c1, c2, tilt, v_esc):
        """Remnant mass, spin magnitude and retained fraction; ``m1 >= m2``."""
        q = m2 / m1
        zero = jnp.zeros_like(m1)
        if tilt is None:
            s1, s2 = (zero, zero, c1), (zero, zero, c2)
        else:
            sin1, sin2 = (jnp.sqrt(jnp.maximum(1 - x**2, 1e-12)) for x in tilt[:2])
            s1 = (c1 * sin1, zero, c1 * tilt[0])
            s2 = (c2 * sin2 * jnp.cos(tilt[2]), c2 * sin2 * jnp.sin(tilt[2]), c2 * tilt[1])
        v1, v2 = jnp.stack(s1, -1), jnp.stack(s2, -1)
        spin = jnp.sqrt(jnp.sum(chi_rem_vec(m1, m2, v1, v2) ** 2, -1) + 1e-24)
        if self.radiated_mass == "published":
            mass = (m1 + m2) * (1 - radiated_fraction(q, s1[2], s2[2]))
        else:
            mass = M_rem(m1, m2, s1[2], s2[2])
        if self.recoil == "none":
            keep = jnp.ones_like(mass)
        elif self.recoil == "published":
            keep = retention_probability(*recoil_components(q, s1, s2), v_esc)
        else:
            kick = v_kick_vec(m1, m2, v1, v2)
            if tilt is not None or self.settings.retain_soft:
                keep = jax.nn.sigmoid((v_esc - kick) / self.settings.retain_tau)
            else:
                keep = jnp.where(kick < v_esc, 1.0, 0.0)
        return mass, spin, keep

    def _one(self, theta, row, randoms):
        v_esc, n_bh, log_gamma, extras = row
        u_mass, u_spin, order, u_age, tilts = randoms
        n, b, t = self.n_seed, self.births, self.n_steps
        slots = n + t * b
        half = slots // 2
        a, kb, lo = theta["kernel_a"], theta["kernel_b"], theta["m_min"]
        hi = extras.get("m_max", theta["m_max"])
        m_grid = jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), 2048))
        chi_grid = jnp.linspace(0.0, 1.0, 1024)
        m0 = _draw(self.log_natal_mass(theta, m_grid), m_grid, u_mass)
        chi0 = _draw(norm.logpdf(chi_grid, theta["chi_loc"], theta["chi_scale"]), chi_grid, u_spin)
        # Unused slots hold nothing; their filler mass keeps the kernel finite.
        m = jnp.full(slots, lo).at[:n].set(m0)
        chi = jnp.zeros(slots).at[:n].set(chi0)
        occ = jnp.zeros(slots).at[:n].set(1.0)
        gen = jnp.ones(slots)
        scale = n_bh / n
        rate = jnp.exp(log_gamma) * scale

        # Steps of equal fractional depletion for a pool that decays as 1 / (1 + t / tau).
        partner = jax.random.permutation(jax.random.PRNGKey(0), m0)
        mean_k = jnp.mean(kernel_K(m0, partner, a, kb, self.settings))
        tau = 2.0 / (rate * n * mean_k)
        # With expansion, integrate in the time s with ds = dt / (1 + t / t_expand).
        t_exp = extras.get("t_expand")
        s_max = self.t_max if t_exp is None else t_exp * jnp.log1p(self.t_max / t_exp)
        edges = tau * jnp.expm1(jnp.linspace(0.0, 1.0, t + 1) * jnp.log1p(s_max / tau))

        def step(carry, x):
            m, chi, occ, gen = carry
            k, t0, dt, order, u_age, tilt = x
            in_use = n + k * b
            i, j = order[: 2 * half : 2], order[1 : 2 * half : 2]
            swap = m[i] < m[j]
            i, j = jnp.where(swap, j, i), jnp.where(swap, i, j)
            o1, o2 = occ[i], occ[j]
            kernel = kernel_K(m[i], m[j], a, kb, self.settings)
            delta = _react(o1, o2, rate * kernel * (in_use - 1) * dt)
            # Pairs come in random order, so the first ``b`` are a uniform subset.
            i, j = i[:b], j[:b]
            m1, m2, c1, c2, g1, g2 = m[i], m[j], chi[i], chi[j], gen[i], gen[j]
            flow = delta[:b] * (in_use // 2) / b
            age, v_now = t0 + u_age * dt, v_esc
            if t_exp is not None:
                v_now = v_esc * jnp.exp(-age / (3 * t_exp))
                age = t_exp * jnp.expm1(age / t_exp)
            mass, spin, keep = self._remnant(m1, m2, c1, c2, tilt, v_now)
            born = keep * flow
            new = in_use + jnp.arange(b)
            atom = dict(
                m1=m1, m2=m2, chi1=c1, chi2=c2, gen1=g1, gen2=g2, age=age,
                log_w=jnp.where(
                    flow > 0, jnp.log(jnp.where(flow > 0, flow, 1.0) * scale), -jnp.inf
                ),
            )
            if tilt is not None:
                atom["cos_tilt1"], atom["cos_tilt2"] = tilt[0], tilt[1]
            first, second = order[: 2 * half : 2], order[1 : 2 * half : 2]
            left = occ.at[first].add(-delta).at[second].add(-delta)
            used = jnp.sum(delta) / jnp.maximum(jnp.sum(occ), 1e-30)
            carry = (
                m.at[new].set(jnp.where(born > 0, mass, lo)),
                chi.at[new].set(spin),
                left.at[new].set(born),
                gen.at[new].set(jnp.maximum(g1, g2) + 1),
            )
            return carry, (atom, used)

        xs = (jnp.arange(t), edges[:-1], jnp.diff(edges), order, u_age, tilts)
        # Recomputing a step costs less than storing it: the gradient is faster and smaller.
        (_, _, occ, _), (atoms, used) = jax.lax.scan(jax.checkpoint(step), (m, chi, occ, gen), xs)
        atoms = {name: x.reshape(-1) for name, x in atoms.items()}
        return atoms, CascadeReport(n_left=jnp.sum(occ) * scale, max_step=jnp.max(used))
