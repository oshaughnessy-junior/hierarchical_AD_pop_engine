"""Exact stochastic coagulation with a physical clock, one run per environment.

This is the reference solver for the light cone and for checking faster solvers. Each
environment is a Gillespie simulation of pairwise mergers at rate
``exp(log_rate_const) * K(m1, m2)`` per pair, with ``K = (m1+m2)^a q^b``. There is no
depletion target: an environment evolves until ``t_max`` or until one black hole is left.

If ``extras["t_expand"]`` is present the environment expands while it evolves, with
``tau = 1 + t/t_expand``: the escape speed falls as ``tau^(-1/3)`` and the encounter
rate as ``tau^(-1)``. Remnants stay when their recoil is below the current escape speed.

Three optional entries of ``extras`` describe black holes that leave without merging:

* ``loss_per_merger``: mean number of black holes ejected unmerged for each merger. An
  encounter then ends in the ejection of its lighter member, as in binary-single
  encounters, with probability ``loss / (1 + loss)``. The merger rate at a given pool is unchanged.
* ``event_rate``: encounters per Gyr per black hole still present, in place of the
  two-body rate. The kernel then decides only which pair meets, and ``log_rate_const`` is
  ignored. This is what a cluster core that supplies a fixed heat flux does.
* ``inside``: probability that a merger happens in the cluster. A binary that merges after
  it was ejected leaves no remnant behind. Its merger is dated at the ejection.

CMC supplies ``removal_rate`` per black hole and ``removed_per_merger`` instead
of ``event_rate`` and ``loss_per_merger``. These specify total losses including mergers.

Under a steep kernel one heavy black hole can take most of the encounters of a fast
cluster and grow to thousands of solar masses. ``theta["max_encounter_ratio"]`` (1 or more)
limits that: no black hole meets others more than this many times as often as the average
black hole of its cluster at that moment. Pair weights become ``K r_i r_j``, with one ``r <= 1``
per mass bin, so the limit holds for the mean of a bin (see ``N_BINS``). Left out, there is
no limit. With ``event_rate`` or ``removal_rate`` it changes only who meets. In the two-body
mode it also lowers the total rate.

The output is a fixed bank. It is not differentiable in ``theta``; gradients reach the
environment distribution, formation history and cosmology through the light cone.
"""

from __future__ import annotations

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..contracts import EnvBatch, MergerAtoms, check_removal_fields
from ..kernels import log_pairing_kernel
from ..remnants.published import radiated_fraction, recoil_components, recoil_speed
from ..remnants.spin_vector import chi_rem_vec


def power_law_natal(theta: dict, extras: dict, key: Array, n: int) -> tuple[Array, Array]:
    """Masses from ``m^-alpha`` on ``[m_min, m_max]``, spins uniform on ``[0, chi_max]``.

    ``extras["m_max"]`` overrides ``theta["m_max"]``, for example for a
    metallicity-dependent cutoff. ``m_max`` must exceed ``m_min``.
    """
    k_m, k_chi = jax.random.split(key)
    lo = jnp.asarray(theta["m_min"])
    hi = jnp.asarray(extras.get("m_max", theta["m_max"]))
    p = 1.0 - jnp.asarray(theta["alpha"])
    p = jnp.where(jnp.abs(p) < 1e-4, 1e-4, p)
    u = jax.random.uniform(k_m, (n,))
    m = lo * jnp.exp(jnp.log1p(u * jnp.expm1(p * jnp.log(hi / lo))) / p)
    return m, theta["chi_max"] * jax.random.uniform(k_chi, (n,))


#: Mass bins of the table that proposes pairs.
N_BINS = 64
#: Particles per block in the search for a member of a mass bin.
BLOCK = 128


def _limit_encounters(log_r: Array, log_kernel: Array, count: Array, ratio: Array,
                      steps: int = 4) -> Array:
    """Log reduction factor per mass bin that keeps encounter rates below ``ratio`` x mean.

    Fixed-point steps from ``log_r``. Few are needed from the factors before the last
    event, which changes the pool little, and many from scratch.
    """
    partners = jnp.maximum(count[None, :] - jnp.eye(count.size), 0.0)
    log_partners = jnp.where(partners > 0, jnp.log(jnp.maximum(partners, 1.0)), -jnp.inf)
    total = jnp.sum(count)

    def step(_, log_r):
        log_rate = jax.nn.logsumexp(log_kernel + log_partners + log_r, axis=1)
        log_mean = jax.nn.logsumexp(log_rate + log_r, b=count) - jnp.log(total)
        return jnp.minimum(jnp.log(ratio) + log_mean - log_rate, 0.0)

    return jax.lax.fori_loop(0, steps, step, log_r)


class ClockedCoagulation(eqx.Module):
    """``EnvironmentSolver`` with at most ``n_max`` simulated black holes each.

    An environment with more than ``n_max`` is represented by ``n_max`` particles that
    each stand for several black holes, with the rates scaled to match.
    """

    n_max: int = eqx.field(static=True, default=256)
    t_max: float = eqx.field(static=True, default=13.8)
    #: True draws isotropic spin directions per merger; False aligns all spins.
    isotropic: bool = eqx.field(static=True, default=True)
    natal: Callable = eqx.field(static=True, default=power_law_natal)
    #: False keeps every remnant, whatever the escape speed.
    ejection: bool = eqx.field(static=True, default=True)

    def solve(self, theta: dict, env: EnvBatch, key: Array) -> MergerAtoms:
        if self.n_max < 2:
            raise ValueError("n_max must be at least 2")
        keys = jax.random.split(key, env.size)
        check_removal_fields(env.extras)
        rows = (env.v_esc, env.n_bh, env.log_rate_const, env.extras)
        atoms = jax.vmap(lambda k, row: self._solve_one(theta, k, *row))(keys, rows)
        index = jnp.broadcast_to(jnp.arange(env.size)[:, None], atoms.m1.shape)
        atoms = eqx.tree_at(lambda a: a.env_index, atoms, index)
        if not self.isotropic:  # the contract's marker for signed aligned spins
            atoms = eqx.tree_at(lambda a: (a.cos_tilt1, a.cos_tilt2), atoms, (None, None))
        return atoms

    def _spins(self, key: Array, chi: Array) -> Array:
        if not self.isotropic:
            return jnp.stack([jnp.zeros(2), jnp.zeros(2), chi], axis=-1)
        k1, k2 = jax.random.split(key)
        cos = jax.random.uniform(k1, (2,), minval=-1.0, maxval=1.0)
        sin = jnp.sqrt(1.0 - cos**2)
        phi = 2.0 * jnp.pi * jax.random.uniform(k2, (2,))
        unit = jnp.stack([sin * jnp.cos(phi), sin * jnp.sin(phi), cos], axis=-1)
        return chi[:, None] * unit

    def _solve_one(self, theta, key, v_esc, n_bh, log_rate_const, extras) -> MergerAtoms:
        size = self.n_max
        a, b = theta.get("kernel_a", 0.0), theta.get("kernel_b", 0.0)
        ratio = theta.get("max_encounter_ratio")
        k_natal, k_run = jax.random.split(key)
        m, chi = self.natal(theta, extras, k_natal, size)
        n0 = jnp.clip(jnp.round(n_bh), 0, size).astype(int)
        # Real black holes per particle. Pair rates scale with it, since the total
        # rate per real black hole must not depend on the number of particles.
        scale = n_bh / jnp.maximum(n0, 1)
        rate_const = jnp.exp(log_rate_const) * scale
        # Work in the operational time s with ds = dt/tau, where the rate is constant.
        t_exp = extras.get("t_expand")
        loss = jnp.asarray(extras.get("loss_per_merger", 0.0))
        removed = extras.get("removed_per_merger")
        event_rate = extras.get("removal_rate", extras.get("event_rate"))
        inside = jnp.asarray(extras.get("inside", 1.0))
        s_max = self.t_max if t_exp is None else t_exp * jnp.log1p(self.t_max / t_exp)
        active = jnp.arange(size) < n0
        m_lo = jnp.min(jnp.where(active, m, jnp.inf))

        blank = MergerAtoms(
            **{f: jnp.zeros(size - 1) for f in ("chi1", "chi2", "gen1", "gen2", "age")},
            m1=jnp.ones(size - 1), m2=jnp.ones(size - 1),
            log_w=jnp.full(size - 1, -jnp.inf),
            env_index=jnp.zeros(size - 1, int),
            cos_tilt1=jnp.zeros(size - 1), cos_tilt2=jnp.zeros(size - 1),
        )

        # Pairs are drawn from a table of mass bins that bounds the kernel, then accepted
        # in proportion to it. The bound is tight, so steep kernels stay cheap.
        total_mass = jnp.sum(jnp.where(active, m, 0.0))
        bin_width = jnp.log(1.001 * total_mass / m_lo) / N_BINS
        low = m_lo * jnp.exp(bin_width * jnp.arange(N_BINS)) * (1.0 - 1e-4)
        high = low * jnp.exp(bin_width) * (1.0 + 2e-4)
        edge = jnp.where(a < 0, low, high)
        light = jnp.minimum(jnp.arange(N_BINS)[:, None], jnp.arange(N_BINS))
        heavy = jnp.maximum(jnp.arange(N_BINS)[:, None], jnp.arange(N_BINS))
        q_bound = jnp.where(b < 0, low[light] / high[heavy],
                            jnp.minimum(high[light] / low[heavy], 1.0))
        log_table = a * jnp.log(edge[:, None] + edge) + b * jnp.log(q_bound)
        middle = jnp.sqrt(low * high)
        log_middle = log_pairing_kernel(middle[:, None], middle, a, b)

        def mass_bin(m):
            index = jnp.floor(jnp.log(m / m_lo) / bin_width)
            return jnp.clip(index, 0, N_BINS - 1).astype(int)

        def padded_blocks(bins):
            return jnp.pad(bins, (0, -size % BLOCK), constant_values=N_BINS).reshape(-1, BLOCK)

        bins = jnp.where(active, mass_bin(m), N_BINS)
        count = jnp.zeros(N_BINS + 1).at[bins].add(1.0)[:N_BINS]
        log_r = jnp.zeros(N_BINS)
        if ratio is not None:
            log_r = _limit_encounters(log_r, log_middle, count, ratio, steps=200)

        def running(state):
            return (state["n"] >= 2) & (state["s"] < s_max)

        def attempt(state):
            keys = jax.random.split(state["key"], 8)
            key, k_s, k_i, k_u, k_spin, k_phase, k_loss, k_in = keys
            n, m, chi, gen = state["n"], state["m"], state["chi"], state["gen"]
            bins, count = state["bin"], state["count"]  # free slots are in bin N_BINS
            # Ordered pairs of different black holes in each pair of bins.
            pairs = count[:, None] * (count - jnp.eye(N_BINS))
            log_weight = log_table + jnp.log(pairs)
            log_r = state["log_r"]
            if ratio is not None:
                log_r = _limit_encounters(log_r, log_middle, count, ratio)
                log_weight = log_weight + log_r[:, None] + log_r
            log_top = jnp.max(log_weight)
            summed = jnp.cumsum(jnp.exp(log_weight - log_top).ravel())
            k_cell, k_first, k_second = jax.random.split(k_i, 3)
            cell = jnp.searchsorted(summed, jax.random.uniform(k_cell) * summed[-1],
                                    side="right")
            first, second = jnp.divmod(jnp.minimum(cell, N_BINS**2 - 1), N_BINS)

            def place(which, rank):
                # Slot of the rank-th particle in a bin: first its block, then the slot.
                hits = (padded_blocks(bins) == which).astype(int)
                before = jnp.cumsum(jnp.sum(hits, axis=1))
                block = jnp.minimum(jnp.searchsorted(before, rank), before.size - 1)
                rank = rank - jnp.where(block > 0, before[block - 1], 0)
                slot = BLOCK * block + jnp.searchsorted(jnp.cumsum(hits[block]), rank)
                return jnp.minimum(slot, n - 1)

            # Ranks within each bin. In a shared bin the second skips the first.
            most = jnp.maximum(count[jnp.stack([first, second])].astype(int), 1)
            rank1 = jax.random.randint(k_first, (), 1, most[0] + 1)
            same = first == second
            rank2 = jax.random.randint(k_second, (), 1, jnp.maximum(most[1] - same, 1) + 1)
            rank2 = rank2 + (same & (rank2 >= rank1))
            i, j = place(first, rank1), place(second, rank2)
            log_k = log_pairing_kernel(m[i], m[j], a, b) - log_table[first, second]
            accept = jnp.log(jax.random.uniform(k_u)) < log_k
            if event_rate is None:
                total = 0.5 * rate_const * jnp.exp(log_top) * summed[-1] * (1.0 + loss)
                s = state["s"] + jax.random.exponential(k_s) / total
            else:
                wait = jax.random.exponential(k_s) / (event_rate * n)
                s = state["s"] + jnp.where(accept, wait, 0.0)
            hit = accept & (s < s_max)

            # Heavier black hole first, as the remnant fits require.
            big, small = jnp.where(m[i] >= m[j], i, j), jnp.where(m[i] >= m[j], j, i)
            pair = jnp.stack([big, small])
            spins = self._spins(k_spin, chi[pair])
            t = s if t_exp is None else t_exp * jnp.expm1(s / t_exp)
            v_now = v_esc if t_exp is None else v_esc * (1.0 + t / t_exp) ** (-1 / 3)
            q = m[small] / m[big]
            phase = jnp.pi * jax.random.uniform(k_phase)
            kick = recoil_speed(*recoil_components(q, spins[0], spins[1]), phase)
            kept = (kick < v_now) | (not self.ejection)
            kept = kept & (jax.random.uniform(k_in) < inside)
            u = jax.random.uniform(k_loss)
            if removed is None:
                merged = hit & (u * (1.0 + loss) < 1.0)
            else:
                # A proposal merges with probability 1/D. When its hypothetical
                # remnant escapes, skip another 1/D of proposals. This offsets
                # the second parent lost and leaves one mean removal per proposal.
                draw = u * removed
                merged = hit & (draw < 1.0)
                hit = hit & (merged | kept | (draw >= 2.0))
            radiated = radiated_fraction(q, spins[0, 2], spins[1, 2])
            m_new = (m[big] + m[small]) * (1.0 - radiated)
            remnant_spin = chi_rem_vec(m[big], m[small], spins[0], spins[1])
            # Aligned runs carry the signed component; isotropic runs the magnitude.
            chi_new = jnp.linalg.norm(remnant_spin) if self.isotropic else remnant_spin[2]
            gen_new = jnp.maximum(gen[big], gen[small]) + 1.0

            # Live particles fill slots [0, n). A merger puts the remnant in the lower freed
            # slot if it is kept, and particles from the end close the gaps. Writing only
            # the slots that change keeps each step cheap.
            lo, hi = jnp.minimum(i, j), jnp.maximum(i, j)
            gap = jnp.where(merged, hi, small)

            def advance(x, new):
                last = x[n - 1]
                at_lo = jnp.where(kept, new, jnp.where(hi == n - 2, last, x[n - 2]))
                x = x.at[gap].set(jnp.where(hit, last, x[gap]))
                return x.at[lo].set(jnp.where(merged, at_lo, x[lo]))

            n_new = jnp.where(merged, n - 2 + kept, n - hit)
            bin_new = mass_bin(m_new)
            count_new = count.at[bins[small]].add(-1.0 * hit)
            count_new = count_new.at[bins[big]].add(-1.0 * merged)
            count_new = count_new.at[bin_new].add(1.0 * (merged & kept))
            # Mark the slots behind the last particle as free.
            bins_new = advance(bins, bin_new)
            for k in (n - 1, n - 2):
                bins_new = bins_new.at[k].set(jnp.where(k >= n_new, N_BINS, bins_new[k]))

            e = state["events"]
            record = dict(
                m1=m[big], m2=m[small],
                chi1=chi[big], chi2=chi[small], gen1=gen[big], gen2=gen[small],
                cos_tilt1=spins[0, 2] / jnp.maximum(jnp.abs(chi[big]), 1e-12),
                cos_tilt2=spins[1, 2] / jnp.maximum(jnp.abs(chi[small]), 1e-12),
                age=t, log_w=jnp.log(scale), env_index=0,
            )
            out = state["out"]
            out = MergerAtoms(**{
                f: getattr(out, f).at[e].set(jnp.where(merged, v, getattr(out, f)[e]))
                for f, v in record.items()
            })
            return dict(
                key=key, s=s, out=out,
                n=n_new,
                m=advance(m, m_new),
                chi=advance(chi, chi_new),
                gen=advance(gen, gen_new),
                bin=bins_new,
                count=count_new,
                events=e + merged,
                log_r=log_r,
            )

        state = dict(key=k_run, s=jnp.asarray(0.0), n=n0, m=m, chi=chi,
                     gen=jnp.ones(size), bin=bins, count=count,
                     events=jnp.asarray(0), out=blank,
                     log_r=log_r)
        return jax.lax.while_loop(running, attempt, state)["out"]
