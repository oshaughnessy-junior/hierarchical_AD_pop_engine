r"""Differentiable merger cascade with a clock, batched over environments.

The pool is a fixed number of slots. Slot ``i`` holds ``o_i * n_bh / n_seed`` black holes,
with ``o_i = 1`` for the first generation, and the mean-field equations are

.. math::  \dot o_i = -\sum_j k_{ij}\, o_i o_j, \qquad
           k_{ij} = \Gamma\, K(m_i, m_j)\, n_{\rm bh}/n_{\rm seed} .

In each step every slot meets a few random partners, and each pair tried moves ``k_ij o_i
o_j`` divided by its chance of being tried, so the expected flow is the full sum. Solving
each pair exactly instead would bias the flow low: the exact solution saturates, most of
all for heavy holes with large rates. Flows are cut only where a slot would go negative;
:class:`CascadeReport` gives the fraction lost. Two corrections make the step second order:
the pool shrinks while the step runs, and remnants react for the half step they missed.

Following the remnant of every pair would fill the memory with small occupancies, so
``births`` pairs are kept in each step, with weights that leave the expected flow
unchanged. The same pairs become the merger atoms.

By default partners are drawn by occupancy and births by flow. For a fixed key the atoms
then jump slightly as ``theta`` changes, and the gradient is right on average, not for one
key. ``follow_flow=False`` draws both uniformly. The random numbers then do not depend on
``theta`` or the environment, and the gradient is the derivative of the function computed,
but the scatter is up to five times larger and the cascade fails beyond a depletion of
about 0.85 without ejection, where few slots still hold anything.

The equations describe the average environment. They fail when rare heavy holes, present in
few environments, would take most encounters of the average one. With the pairing ``(m1 +
m2)^7 q^2``, a fixed ``event_rate`` and ``mass_bins=16``, averages agree with an exact
simulation for escape speeds of 60 to 120 km/s. Single environments run away in 0 of 768
runs at 100 km/s, 1 of 960 at 120 and 1 of 64 at 140, and results are wrong above 180. The
``max_capped`` of such an environment is close to 1. Use an exact solver there.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.stats import norm

from ..contracts import EnvBatch, MergerAtoms, check_removal_fields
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
    #: Largest fraction of a step's mergers dropped to keep occupancies positive. Raise
    #: ``n_steps`` or ``partners`` if it is not small.
    max_capped: Array
    #: For every atom, the fraction of the pool used up when it merges: one black hole per
    #: kept remnant, two per ejected one, and any unmerged losses. One run to a large
    #: depletion therefore also gives every shallower one.
    depletion: Array


def _draw(log_pdf: Array, grid: Array, u: Array) -> Array:
    """Inverse-CDF draws from a piecewise-linear density; smooth in the density."""
    p = jnp.exp(log_pdf - jnp.max(log_pdf))
    cdf = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (p[1:] + p[:-1]) * jnp.diff(grid))])
    cdf = cdf / cdf[-1]
    i = jnp.clip(jnp.searchsorted(cdf, u, side="right") - 1, 0, grid.size - 2)
    width = cdf[i + 1] - cdf[i]
    frac = jnp.where(width > 0, (u - cdf[i]) / jnp.where(width > 0, width, 1.0), 0.0)
    return grid[i] + (grid[i + 1] - grid[i]) * frac


class PairFlowSolver(eqx.Module):
    """An :class:`~hierarchical_ad_pop_engine.contracts.EnvironmentSolver`.

    ``theta`` needs ``m_min``, ``m_max``, ``chi_loc``, ``chi_scale``, whatever
    ``log_natal_mass`` reads, and ``kernel_a`` and ``kernel_b`` or whatever ``pairing``
    reads. Natal spins are a Gaussian truncated to ``[0, 1]``.

    Two optional entries of ``env.extras`` are used, as in the clocked reference solver:
    ``m_max`` [solar masses] replaces ``theta["m_max"]``, and ``t_expand`` [Gyr] makes the
    environment expand with ``tau = 1 + t / t_expand``, so that the escape speed falls as
    ``tau ** (-1/3)`` and the merger rate as ``1 / tau``.

    Three more describe black holes that leave without merging, and need ``t_max``:
    ``loss_per_merger`` is the mean number ejected unmerged per merger, each the lighter
    member of a pair; ``event_rate`` is the number of encounters, mergers and ejections
    together, per Gyr and black hole present, and replaces ``log_rate_const``, so the
    pairing only decides who meets; ``inside`` is the probability that a merger happens in
    the environment, since the others leave no remnant. Unmerged losses count in
    ``CascadeReport.depletion``. CMC instead supplies ``removal_rate`` and
    ``removed_per_merger`` including both merged and unmerged losses.
    """

    log_natal_mass: Callable = eqx.field(static=True, default=gaussian_natal)
    #: Integration time in Gyr after the environment forms.
    t_max: float = 13.0
    n_seed: int = eqx.field(static=True, default=512)
    n_steps: int = eqx.field(static=True, default=96)
    #: Remnants and atoms kept per step; there are ``n_steps * births`` atoms. With 32
    #: births, 96 steps follow the cascade to a depletion of 0.95. Raise ``n_steps`` if
    #: the report's ``max_capped`` exceeds about 0.01: with a pairing law that steps up
    #: 20-fold in mass, mergers above 60 solar masses are 4 to 12% too many at 96 steps but
    #: right at 192.
    births: int = eqx.field(static=True, default=32)
    #: Stop at this fraction of black holes used up, in place of ``t_max``. Ages are still
    #: in Gyr.
    depletion: Optional[float] = None
    #: ``pairing(theta, m_heavy, m_light)``, in place of the kernels of ``settings``. It needs
    #: no upper bound.
    pairing: Optional[Callable] = eqx.field(static=True, default=None)
    #: Draw partners by occupancy and births by flow, not uniformly; see the module text.
    follow_flow: bool = eqx.field(static=True, default=True)
    #: If positive, draw partners by occupancy times the pairing rate, with slots grouped in
    #: this many mass bins. Steep pairing laws need it; about 16 bins are enough.
    mass_bins: int = eqx.field(static=True, default=0)
    #: Partners tried by each slot per step, each a cheap array operation.
    partners: int = eqx.field(static=True, default=1)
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
        if s.orient_g1_kappa is not None or s.retain_all:
            raise NotImplementedError("use orientation, and recoil='none' to keep every remnant")
        if self.births > self.n_seed:
            raise ValueError("births must be at most n_seed")

    # -- contract ---------------------------------------------------------------

    def solve(self, theta: dict, env: EnvBatch, key: Array) -> MergerAtoms:
        return self.solve_with_report(theta, env, key)[0]

    def solve_with_report(self, theta, env: EnvBatch, key) -> tuple[MergerAtoms, CascadeReport]:
        check_removal_fields(env.extras)
        if "max_encounter_ratio" in theta:
            raise ValueError("max_encounter_ratio needs ClockedCoagulation")
        row = (env.v_esc, env.n_bh, env.log_rate_const, env.extras)
        if self.depletion is not None and "t_expand" in env.extras:
            raise NotImplementedError("t_expand needs the clock, not a depletion target")
        losses = {"loss_per_merger", "event_rate", "inside", "removal_rate"} & set(env.extras)
        if self.depletion is not None and losses:
            raise NotImplementedError(f"{sorted(losses)} need the clock, not a depletion target")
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
        # Stratified in mass and in spin, in unrelated random orders.
        k1, k2 = jax.random.split(k_shuffle)
        u_mass = (jnp.arange(n) + jax.random.uniform(k_mass, (n,))) / n
        u_spin = (jnp.arange(n) + jax.random.uniform(k_spin, (n,))) / n
        u_mass, u_spin = jax.random.permutation(k1, u_mass), jax.random.permutation(k2, u_spin)
        k1, k2, k3, k4 = jax.random.split(k_pair, 4)
        u_table = jax.random.uniform(k4, (t,))
        u_shift = jax.random.uniform(k1, (t, self.partners))
        u_birth = (jnp.arange(b) + jax.random.uniform(k2, (t, b))) / b
        round_ = jax.random.randint(k3, (t, b), 0, self.partners)
        u_age = jax.random.uniform(k_age, (t, b))
        tilts = None
        if self.orientation is not None:
            t1, p1, t2, p2 = self.orientation.sample(k_tilt, t * b)
            tilts = jnp.stack([jnp.cos(t1), jnp.cos(t2), p2 - p1]).reshape(3, t, b)
            tilts = jnp.moveaxis(tilts, 1, 0)
        return u_mass, u_spin, (u_shift, u_table, u_birth, round_), u_age, tilts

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
        u_mass, u_spin, pairing, u_age, tilts = randoms
        n, b, t = self.n_seed, self.births, self.n_steps
        slots = n + t * b
        lo = theta["m_min"]
        hi = extras.get("m_max", theta["m_max"])
        m_grid = jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), 2048))
        chi_grid = jnp.linspace(0.0, 1.0, 1024)
        m0 = _draw(self.log_natal_mass(theta, m_grid), m_grid, u_mass)
        chi0 = _draw(norm.logpdf(chi_grid, theta["chi_loc"], theta["chi_scale"]), chi_grid, u_spin)
        # Unused slots hold nothing; their filler mass keeps the kernel finite.
        m = jnp.full(slots, lo, dtype=m0.dtype).at[:n].set(m0)
        chi = jnp.zeros(slots).at[:n].set(chi0)
        occ = jnp.zeros(slots).at[:n].set(1.0)
        gen = jnp.ones(slots)
        scale = n_bh / n
        rate = jnp.exp(log_gamma) * scale

        def pair_rate(heavy, light):
            if self.pairing is not None:
                return self.pairing(theta, heavy, light)
            return kernel_K(heavy, light, theta["kernel_a"], theta["kernel_b"], self.settings)

        loss, event_rate = extras.get("loss_per_merger"), extras.get("event_rate")
        removed = extras.get("removed_per_merger")
        if removed is not None:
            event_rate = extras["removal_rate"]
        # Steps of equal fractional depletion for a pool that decays as 1 / (1 + t / tau).
        partner = jax.random.permutation(jax.random.PRNGKey(0), m0)
        mean_k = jnp.mean(pair_rate(jnp.maximum(m0, partner), jnp.minimum(m0, partner)))
        # A dormant environment still needs a finite integration grid for padding.
        frequency = rate * n * mean_k
        tau = 2.0 / jnp.where(frequency > 0, frequency, 1.0)
        if loss is not None:
            tau = tau / (1 + loss)
        # With expansion, integrate in the time s with ds = dt / (1 + t / t_expand).
        t_exp = extras.get("t_expand")
        s_max = self.t_max if t_exp is None else t_exp * jnp.log1p(self.t_max / t_exp)
        edges = tau * jnp.expm1(jnp.linspace(0.0, 1.0, t + 1) * jnp.log1p(s_max / tau))
        if event_rate is not None:
            # The pool then decays exponentially.
            edges = jnp.linspace(0.0, 1.0, t + 1) * s_max
        width = jnp.diff(edges)
        # Length of the previous step over this one.
        previous = jnp.concatenate([jnp.zeros(1), width[:-1]]) / jnp.where(width > 0, width, 1.0)
        if self.depletion is not None:
            # The pool shrinks by a fixed factor per step, and each step finds its length.
            factor = (1 - self.depletion) ** (1 / t)
            goal = n * factor ** jnp.arange(1, t + 1)
            previous = jnp.full(t, factor)
        else:
            goal = jnp.zeros(t)

        def step(carry, x):
            m, chi, occ, gen, t0 = carry
            k, dt, previous, goal, (u_shift, u_table, u_birth, round_), u_age, tilt = x
            in_use = n + k * b
            slot = jnp.arange(slots)
            # The uniform offset makes each partner uniform over the slots in use. The
            # irrational stride spreads neighbours out: later generations sit together.
            stride = (jnp.arange(1, self.partners + 1) * 0.6180339887498949) % 1.0
            place = (slot * stride[:, None] + u_shift[:, None]) % 1.0
            if self.follow_flow and self.mass_bins:
                # As below, with one table per bin of the slot's own mass.
                held, mass = jax.lax.stop_gradient((occ, m))
                x = jnp.log(mass / lo) / jnp.log(1.001 * jnp.max(mass) / lo) * self.mass_bins
                row = jnp.clip(jnp.floor(x).astype(int), 0, self.mass_bins - 1)
                x = (jnp.arange(self.mass_bins) + 0.5) / self.mass_bins
                centre = (lo * (1.001 * jnp.max(mass) / lo) ** x)[:, None]
                weight = pair_rate(jnp.maximum(centre, mass), jnp.minimum(centre, mass))
                weight = jax.lax.stop_gradient(jnp.broadcast_to(weight, (self.mass_bins, slots)))
                mean = jnp.sum(held * weight, 1, keepdims=True) / jnp.sum(held)
                # The constant part covers partners that the bin centre would never meet.
                weight = held * (weight / jnp.where(mean > 0, mean, 1.0) + 0.1)
                cdf = jnp.cumsum(weight, 1)
                end = jnp.ceil(cdf / cdf[:, -1:] * slots - u_table).astype(int)
                rows = jnp.arange(self.mass_bins)[:, None]
                table = jnp.zeros((self.mass_bins, slots + 1), int).at[rows, end].add(1)
                table = jnp.minimum(jnp.cumsum(table, 1)[:, :slots], in_use - 1)
                at = jnp.minimum(jnp.floor(place * slots).astype(int), slots - 1)
                partner = table[row, at]
                chance = weight[row, partner] / cdf[row, -1]
            elif self.follow_flow:
                held = jax.lax.stop_gradient(occ)
                cdf = jnp.cumsum(held)
                # A table that lists each slot in proportion to what it holds.
                end = jnp.ceil(cdf / cdf[-1] * slots - u_table).astype(int)
                table = jnp.cumsum(jnp.zeros(slots + 1, int).at[end].add(1))[:slots]
                table = jnp.minimum(table, in_use - 1)
                partner = table[jnp.minimum(jnp.floor(place * slots).astype(int), slots - 1)]
                chance = held[partner] / cdf[-1]
            else:
                partner = jnp.minimum(jnp.floor(place * in_use).astype(int), in_use - 1)
                partner = jnp.where(slot < in_use, partner, slot)
                chance = 1 / in_use
            kernel = pair_rate(jnp.maximum(m, m[partner]), jnp.minimum(m, m[partner]))
            # Remnants of the last step missed half of it on average: make up for that now.
            present = occ * jnp.where(slot >= jnp.maximum(in_use - b, n), 1 + previous / 2, 1.0)
            chance = jnp.where(chance > 0, chance, 1.0)
            # Every pair is tried from both ends, ``partners`` times.
            delta = kernel * present * present[partner] / chance / (2 * self.partners)
            delta = jnp.where((slot < in_use) & (partner != slot), delta, 0.0)

            unmerged = loss

            def consumed(delta):
                own = other = delta
                if unmerged is not None:
                    # Unmerged ejections take the lighter member of the pair.
                    lighter = m < m[partner]
                    if removed is not None and self.follow_flow:
                        # Each slot pays only for its own draws. Normalize the
                        # lighter share so the sample spends the removal budget.
                        weight = lighter + 0.5 * (m == m[partner])
                        total = jnp.sum(delta * weight)
                        fraction = weight * jnp.sum(delta) / jnp.where(total > 0, total, 1.)
                        fraction = jnp.where(total > 0, fraction, 1.)
                        return jnp.sum(delta * (2 + unmerged * fraction), 0)
                    own = delta * (1 + unmerged * lighter)
                    other = delta * (1 + unmerged * ~lighter)
                if self.follow_flow:
                    # Each slot pays for its own draws twice and nothing as a partner. That
                    # is the same on average, and a slot that holds little is never asked
                    # for more than it has.
                    return 2 * jnp.sum(own, 0)
                return jnp.sum(own, 0) + jnp.zeros(slots).at[partner].add(other)

            # A stratified uniform subset of the pairs tried.
            if self.follow_flow:
                per_slot = jax.lax.stop_gradient(delta).T.reshape(-1)
                cdf = jnp.cumsum(per_slot)
                index = jnp.searchsorted(cdf, u_birth * cdf[-1], side="right")
                index = jnp.minimum(index, per_slot.size - 1)
                picked = (index % self.partners, index // self.partners)
                odds = b * per_slot[index] / jnp.where(cdf[-1] > 0, cdf[-1], 1.0)
            else:
                picked = (round_, jnp.floor(u_birth * in_use).astype(int))
                odds = b / (in_use * self.partners)
            odds = jnp.where(odds > 0, odds, 1.0)
            i, j = picked[1], partner[picked]
            i, j = jnp.where(m[i] >= m[j], i, j), jnp.where(m[i] >= m[j], j, i)
            m1, m2, c1, c2, g1, g2 = m[i], m[j], chi[i], chi[j], gen[i], gen[j]
            v_now = v_esc
            if t_exp is not None:
                v_now = v_esc * jnp.exp(-(t0 + u_age * dt) / (3 * t_exp))
            mass, spin, keep = self._remnant(m1, m2, c1, c2, tilt, v_now)
            if "inside" in extras:
                keep = keep * extras["inside"]
            before, speed = jnp.sum(occ), jnp.sum(delta)
            if self.depletion is not None:
                share_kept = delta[picked] / odds
                share_kept = share_kept / jnp.maximum(jnp.sum(share_kept), 1e-30)
                active = (speed > 0) & (rate > 0)
                net_loss = speed * (2 - jnp.sum(keep * share_kept))
                amount = jnp.where(active, before - goal, 0.0) / jnp.where(active, net_loss, 1.0)
                dt = amount * (1 + 2 * amount * speed / before) / jnp.where(active, rate, 1.0)
            else:
                # The holes present react with fewer and fewer: make dn/dt = -2 c n^2 exact.
                gone = 2 if loss is None else 2 + loss  # black holes used per merger
                amount = rate * dt / (1 + gone * rate * dt * speed / before)
                if event_rate is not None:
                    share_kept = delta[picked] / odds
                    kept = jnp.sum(keep * share_kept) / jnp.maximum(jnp.sum(share_kept), 1e-30)
                    if removed is None:
                        mergers = event_rate * dt / (gone - 1)
                        fall = (gone - kept) * mergers
                    else:
                        # Each merger consumes 2 - kept. Allocate the remaining
                        # removal budget to unmerged lighter partners.
                        unmerged = removed - 2 + kept
                        fall = event_rate * dt
                        mergers = fall / removed
                    fall = jnp.maximum(fall, 1e-12)
                    amount = mergers * before / jnp.where(speed > 0, speed, 1.0)
                    amount = amount * -jnp.expm1(-fall) / fall
            delta = amount * delta
            asked = jnp.sum(delta)
            want = consumed(delta)
            over = want > occ
            fit = jnp.where(over, occ / jnp.where(over, want, 1.0), 1.0)
            delta = delta * (fit if self.follow_flow else jnp.minimum(fit, fit[partner]))
            if unmerged is None:
                asked = jnp.sum(want) / 2
            capped = (asked - jnp.sum(delta)) / jnp.where(asked > 0, asked, 1.0)
            flow = delta[picked] / odds
            age = t0 + u_age * dt
            if t_exp is not None:
                age = t_exp * jnp.expm1(age / t_exp)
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
            left = jnp.maximum(occ - consumed(delta), 0.0)
            carry = (
                m.at[new].set(jnp.where(born > 0, mass, lo)),
                chi.at[new].set(spin),
                left.at[new].set(born),
                gen.at[new].set(jnp.maximum(g1, g2) + 1),
                t0 + dt,
            )
            after = jnp.sum(carry[2])
            used = 1 - (before + u_age * (after - before)) / n
            return carry, (atom, used, capped)

        xs = (jnp.arange(t), width, previous, goal, pairing, u_age, tilts)
        # Recomputing a step costs less than storing it: the gradient is faster and smaller.
        start = (m, chi, occ, gen, jnp.zeros(()))
        (_, _, occ, _, _), out = jax.lax.scan(jax.checkpoint(step), start, xs)
        atoms, used, capped = out
        atoms = {name: x.reshape(-1) for name, x in atoms.items()}
        return atoms, CascadeReport(
            n_left=jnp.sum(occ) * scale, max_capped=jnp.max(capped), depletion=used.reshape(-1)
        )
