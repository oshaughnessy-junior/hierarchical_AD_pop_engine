"""Shrink a bank of mergers without biasing any rate.

Each atom is kept with a probability ``pi`` and survivors are weighted by ``1/pi``, so every
rate, count and event integral keeps its expected value for any cosmic history. ``pi``
follows the largest share an atom takes of the merger rate in a set of reference
populations. Rare mergers that carry the science are always kept. For concrete arrays.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..contracts import EnvBatch, MergerAtoms
from .cone import LightCone


class ThinnedBank(eqx.Module):
    """Survivors, with what is needed to judge and repeat the choice."""

    atoms: MergerAtoms
    #: Position of each survivor in the full flat bank.
    index: Array
    #: Probability with which each survivor was kept. A constant in gradients.
    inclusion: Array
    #: The populations the bank was thinned for. Others are unbiased but noisier.
    references: tuple

    def apply(self, full: MergerAtoms) -> MergerAtoms:
        """Make the same selection from a full bank, for example one being differentiated."""
        out = jax.tree_util.tree_map(lambda x: x[self.index], full)
        return eqx.tree_at(lambda a: a.log_w, out, out.log_w - jnp.log(self.inclusion))


class ThinCheck(NamedTuple):
    """One entry per merger class and redshift, classes in the order of :data:`CLASSES`."""

    ratio: np.ndarray  # thinned rate over full rate
    error: np.ndarray  # independent-sampling estimate, ignores systematic sampling covariance
    ess_ratio: np.ndarray  # effective environments, thinned over full


CLASSES = ("all", "remnant parent", "m1 > 60")


# Compiled once per shape, not once per call.
@eqx.filter_jit
def _rate(cone: LightCone, atoms: MergerAtoms, env: EnvBatch, z: Array) -> Array:
    return jnp.exp(cone.log_rate(atoms, env, z))


def _inclusion(v: np.ndarray, target: float, floor: float) -> np.ndarray:
    """``clip(c v, floor, 1)`` with ``c`` chosen so that the sum is ``target``."""
    if target >= v.size:
        return np.ones(v.size)
    if target <= floor * v.size:
        return np.full(v.size, floor)
    positive = v[v > 0]
    if positive.size == 0:
        return np.full(v.size, target / v.size)
    # Distribute spare budget over zero-reference atoms once all positive
    # entries are certain. They can matter for other histories.
    if target >= positive.size + floor * (v.size - positive.size):
        return np.where(v > 0, 1.0, (target - positive.size) / (v.size - positive.size))
    log_v = np.full(v.shape, -np.inf)
    np.log(v, out=log_v, where=v > 0)
    low, high = np.log(floor) - np.log(v.max()) - 1.0, -np.log(positive.min()) + 1.0

    def probabilities(log_scale):
        return np.exp(np.clip(log_scale + log_v, np.log(floor), 0.0))

    for _ in range(80):
        mid = 0.5 * (low + high)
        if np.sum(probabilities(mid)) < target:
            low = mid
        else:
            high = mid
    return probabilities(high)


def _shares(sizes: np.ndarray, total: float) -> np.ndarray:
    """Equal targets per bin, passing on what small bins cannot use."""
    share, open_ = np.zeros(sizes.size), sizes > 0
    while open_.any() and total > 0:
        each = total / open_.sum()
        full = open_ & (sizes <= each)
        if not full.any():
            share[open_] = each
            break
        share[full] = sizes[full]
        total -= sizes[full].sum()
        open_ &= ~full
    return share


def thin(
    atoms: MergerAtoms,
    env: EnvBatch,
    references: Sequence[LightCone],
    n_keep: int,
    seed: int,
    *,
    z: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    m_certain: float = 60.0,
    gen_certain: Optional[int] = 3,
    n_bins: int = 10,
    floor: float = 0.01,
) -> ThinnedBank:
    """Keep about ``n_keep`` atoms, plus every one that is always kept.

    Always kept: ``m1 > m_certain``, and a parent of generation ``gen_certain`` or higher
    (None turns this off, for banks where such mergers are common). The others are split
    into ``n_bins`` bins of ``ln m1``, apart for first-generation pairs and remnant
    parents, with equal targets. ``floor`` limits the growth of any weight to ``1/floor``.

    Choose ``references`` to span the populations you will compare. ``env`` must be kept
    whole, including environments left without mergers, since it normalises the rates.
    """
    if n_bins < 1 or n_keep < 0:
        raise ValueError("n_bins must be positive and n_keep nonnegative")
    if not references:
        raise ValueError("give at least one reference population")
    if not 0.0 < floor <= 1.0:
        raise ValueError("floor must be in (0, 1]")
    v = np.zeros(atoms.m1.shape[0])
    for cone in references:
        for zi in z:
            r = np.asarray(_rate(cone, atoms, env, jnp.asarray(float(zi))), float)
            if r.sum() > 0:
                v = np.maximum(v, r / r.sum())

    m1 = np.asarray(atoms.m1)
    gen = np.maximum(np.asarray(atoms.gen1), np.asarray(atoms.gen2))
    live = np.asarray(atoms.log_w) > -np.inf
    certain = m1 > m_certain
    if gen_certain is not None:
        certain = certain | (gen >= gen_certain)
    pi = np.where(live & certain, 1.0, 0.0)
    rest = np.flatnonzero(live & ~certain)
    if rest.size:
        log_m = np.log(m1[rest])
        edges = np.linspace(log_m.min(), log_m.max(), n_bins + 1)[1:-1]
        group = np.digitize(log_m, edges) + n_bins * (gen[rest] > 1)
        target = _shares(np.bincount(group, minlength=2 * n_bins), n_keep)
        for g in range(2 * n_bins):
            members = rest[group == g]
            if members.size:
                pi[members] = _inclusion(v[members], target[g], floor)

    # Systematic sampling in order of environment and age spreads the survivors evenly.
    order = np.lexsort((np.asarray(atoms.age), np.asarray(atoms.env_index)))
    sure = pi[order] >= 1.0
    partial = np.where(sure, 0.0, pi[order])
    ticks = np.floor(np.cumsum(partial) + np.random.default_rng(seed).uniform())
    hit = np.diff(ticks, prepend=0.0) > 0
    index = np.sort(order[sure | hit])
    bank = ThinnedBank(
        atoms, jnp.asarray(index), jnp.asarray(pi[index], atoms.log_w.dtype), tuple(references))
    return eqx.tree_at(lambda b: b.atoms, bank, bank.apply(atoms))


def check_thinning(
    full: MergerAtoms, bank: ThinnedBank, env: EnvBatch, cone: LightCone, z: Array
) -> ThinCheck:
    """Compare the thinned bank with the full one for a population.

    Use a population that is not among ``bank.references``: agreement on those is no test.
    """

    args = (bank.atoms, bank.inclusion, env, cone, jnp.asarray(z))
    rate, _, ess = _summaries(full, jnp.ones(full.m1.shape), *args[2:])
    kept_rate, variance, kept_ess = _summaries(*args)
    return ThinCheck(kept_rate / rate, np.sqrt(variance) / rate, kept_ess / ess)


@eqx.filter_jit
def _class_summaries(atoms, inclusion, env, cone, z):
    classes = (None, 1.0 * (jnp.maximum(atoms.gen1, atoms.gen2) > 1), 1.0 * (atoms.m1 > 60.0))

    def variance(zi, keep):
        w = jnp.exp(cone.log_rate(atoms, env, zi)) * (1.0 if keep is None else keep)
        return jnp.sum(w**2 * (1.0 - inclusion))

    return tuple(jnp.stack(x) for x in zip(*(
        (
            cone.merger_rate(atoms, env, z, c),
            jax.lax.map(lambda zi, c=c: variance(zi, c), z),
            cone.rate_ess(atoms, env, z, c),
        )
        for c in classes
    )))


def _summaries(*args):
    return tuple(np.asarray(x) for x in _class_summaries(*args))
