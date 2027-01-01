"""Draw a synthetic catalog from the light cone. Concrete arrays only, not for jit."""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..contracts import EnvBatch, MergerAtoms
from .cone import LightCone


def draw_catalog(
    cone: LightCone,
    atoms: MergerAtoms,
    env: EnvBatch,
    seed: int,
    t_obs: float = 1.0,
    pdet: Optional[Callable[[MergerAtoms, Array], Array]] = None,
    n_shells: int = 400,
) -> dict[str, np.ndarray]:
    """One Poisson realisation of the mergers seen in ``t_obs`` detector years.

    Redshift is split into ``n_shells`` equal shells. Within a shell, rates are
    evaluated at the middle and redshift is uniform. ``pdet`` thins the catalog to
    detections. Returned columns include ``atom``, the index of the source merger, and
    ``env_index``, so any environment property can be looked up afterwards.
    """
    rng = np.random.default_rng(seed)
    dz = cone.z_max / n_shells

    @jax.jit
    def shell(z):
        rate = jnp.exp(cone.log_detector_density(atoms, env, z))
        return jnp.cumsum(rate if pdet is None else rate * pdet(atoms, z))

    picks, redshifts = [], []
    for i in range(n_shells if atoms.m1.size else 0):
        cumulative = np.asarray(shell(jnp.asarray((i + 0.5) * dz)), dtype=float)
        n = rng.poisson(cumulative[-1] * dz * t_obs)
        if n:
            u = rng.uniform(0.0, cumulative[-1], n)
            picks.append(np.searchsorted(cumulative, u, side="right"))
            redshifts.append((i + rng.uniform(size=n)) * dz)
    atom = np.concatenate(picks) if picks else np.zeros(0, int)
    z = np.concatenate(redshifts) if redshifts else np.zeros(0)
    names = ("m1", "m2", "chi1", "chi2", "gen1", "gen2", "age", "env_index",
             "cos_tilt1", "cos_tilt2")
    out = {n: np.asarray(getattr(atoms, n))[atom] for n in names
           if getattr(atoms, n) is not None}
    return {"z": z, "atom": atom, **out}
