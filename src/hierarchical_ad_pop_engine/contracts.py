"""Shared arrays passed between the environment, solver and light-cone layers.

The flow is ``EnvBatch -> solver -> MergerAtoms -> light cone -> likelihood``.
A solver never sees redshift, cosmology or selection. The light-cone layer never
sees kernels, kicks or remnant fits. See ``docs/PLAN_next_engine.md``.

Conventions
-----------
* Masses are source frame, in Msun, with ``m1 >= m2``.
* ``chi1`` and ``chi2`` are spin magnitudes, or signed aligned components when
  ``cos_tilt1`` and ``cos_tilt2`` are None.
* ``age`` is source-frame Gyr between the formation of the environment and the
  merger.
* ``exp(log_w)`` is the expected number of mergers that one environment produces
  and the atom stands for. It carries no cosmology and no environment abundance.
* Shapes are fixed, so everything jits and vmaps. Padding atoms have
  ``log_w = -inf`` and finite values everywhere else, which keeps gradients finite.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import equinox as eqx
import jax
import numpy as np
from jax import Array

__all__ = ["EnvBatch", "MergerAtoms", "EnvironmentSolver", "check_atoms", "flatten"]


class EnvBatch(eqx.Module):
    """Properties of ``E`` environments. Every array has leading axis ``E``."""

    #: Escape speed in km/s.
    v_esc: Array
    #: Number of first-generation black holes.
    n_bh: Array
    #: Log of the encounter rate constant, per Gyr per pair, multiplying ``K(m1, m2)``.
    log_rate_const: Array
    #: Log density the properties were drawn from, per unit natural log of each varied
    #: property. For a deterministic grid use ``-log(E * cell)``, where ``cell`` is the
    #: grid cell size in those logs, so that averaging over ``E`` integrates the target.
    log_q: Array
    #: Further named properties, such as metallicity, that only some solvers read.
    extras: dict[str, Array] = eqx.field(default_factory=dict)

    @property
    def size(self) -> int:
        return self.v_esc.shape[0]


class MergerAtoms(eqx.Module):
    """Weighted mergers. Arrays are ``(E, S)``, or ``(A,)`` after :func:`flatten`."""

    m1: Array
    m2: Array
    chi1: Array
    chi2: Array
    gen1: Array
    gen2: Array
    age: Array
    log_w: Array
    env_index: Array
    cos_tilt1: Optional[Array] = None
    cos_tilt2: Optional[Array] = None
    #: False when the solver has no physical clock. ``age`` is then zero and the
    #: atoms cannot be used with a delay between formation and merger.
    has_clock: bool = eqx.field(static=True, default=True)


@runtime_checkable
class EnvironmentSolver(Protocol):
    """Turns environments and population parameters into mergers.

    Settings that change the physics (exchange mode, mass-ratio kernel, retention
    width, spin orientation) are fields of the solver object, never module globals,
    so two configurations can run in one process. ``theta`` holds the
    differentiable natal and kernel parameters. The same ``key`` must give the same
    atoms, which keeps the objective deterministic.
    """

    def solve(self, theta: dict, env: EnvBatch, key: Array) -> MergerAtoms: ...


def flatten(atoms: MergerAtoms) -> MergerAtoms:
    """Collapse the ``(E, S)`` axes into one atom axis."""
    return jax.tree_util.tree_map(lambda x: x.reshape(-1), atoms)


def check_atoms(atoms: MergerAtoms, env: EnvBatch) -> None:
    """Raise ``ValueError`` if concrete atoms break the contract. For tests, not for jit."""
    shape = atoms.m1.shape
    if len(shape) not in (1, 2) or (len(shape) == 2 and shape[0] != env.size):
        raise ValueError("expected (E, S) or flat (A,) atom arrays")
    values = {
        f: np.asarray(getattr(atoms, f))
        for f in ("m1", "m2", "chi1", "chi2", "gen1", "gen2", "age", "log_w",
                  "env_index", "cos_tilt1", "cos_tilt2")
        if getattr(atoms, f) is not None
    }
    for name, x in values.items():
        if x.shape != shape:
            raise ValueError(f"{name} has shape {x.shape}, expected {shape}")
        if name != "log_w" and not np.all(np.isfinite(x)):
            raise ValueError(f"{name} has non-finite values; padding must stay finite")
    log_w = values["log_w"]
    if np.any(np.isnan(log_w)) or np.any(log_w == np.inf):
        raise ValueError("log_w must be finite or -inf")
    live = log_w > -np.inf
    if np.any(values["m1"][live] < values["m2"][live]):
        raise ValueError("m1 must be at least m2")
    if np.any(values["age"][live] < 0):
        raise ValueError("age must be non-negative")
    if not atoms.has_clock and np.any(values["age"] != 0):
        raise ValueError("age must be zero when has_clock is False")
    index = values["env_index"]
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError("env_index must contain integer indices")
    if np.any(index < 0) or np.any(index >= env.size):
        raise ValueError("env_index is outside the environment batch")
    if (atoms.cos_tilt1 is None) != (atoms.cos_tilt2 is None):
        raise ValueError("give both tilts or neither")


def check_removal_fields(extras: dict) -> None:
    """Reject incomplete or ambiguous clock conventions before tracing a solver."""
    fields = {"removal_rate", "removed_per_merger"}
    if fields & extras.keys():
        if not fields <= extras.keys():
            raise ValueError("removal_rate and removed_per_merger must be supplied together")
        if {"event_rate", "loss_per_merger"} & extras.keys():
            raise ValueError("cannot combine total removal and encounter rates")
