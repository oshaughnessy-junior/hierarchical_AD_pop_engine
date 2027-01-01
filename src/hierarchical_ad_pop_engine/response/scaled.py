r"""Scale-invariant implicit coagulation solver for many environments.

Solves the same steady-state equation as :mod:`response.implicit`,

.. math::  N = N_{\rm natal} + \epsilon\,(G[N, N] - N\,A[N]),

but uses the fact that every remnant fit depends on the progenitor masses only
through ``q`` (``M_rem / m1``, ``chi_rem``, ``v_kick`` and hence retention).  On a
grid uniform in ``log m`` a pair is labelled by the heavier index ``i1`` and the
index offset ``d = i1 - i2``; the remnant map depends on ``(d, chi1, chi2)`` only
and shifts rigidly with ``i1``.  The remnant tables therefore have
``N_m N_chi^2`` classes instead of ``(N_m N_chi)^2`` pairs, they are built once
per ``(v_esc, orientation)`` instead of once per iteration, and the
orientation average is done exactly in the table, including the spread in
``M_rem`` that the F2 surrogate replaces by its mean.

Differences from ``solve_implicit_fixed_point``:

* **Iteration.**  The loss is treated implicitly,
  ``N <- (N_natal + eps G[N,N]) / (1 + eps A[N])``, which stays positive.  The
  damped Picard loop stops converging at large ``eps``.
* **Edge cells.**  One trapezoid measure is used for the gain, the loss and the
  output cell, so number is conserved exactly (``int G = 1/2 int N A``) up to
  remnants leaving the grid.  The legacy gain uses full-width edge cells and the
  loss half-width ones.  ``legacy_edges=True`` reproduces the legacy measure.
* **Remnant fits.**  The published recoil and radiated-mass fits are the default; see
  :mod:`..remnants.published`.  ``recoil="legacy", radiated_mass="legacy"`` gives the
  fits of the other grid solvers.
* **Convergence** is relative: ``int |dN| / int N < tol``; check ``final_diff``.

Gradients use the implicit function theorem and flow to the natal, kernel and
``epsilon`` parameters, and to ``v_esc`` and the orientation concentration
wherever retention is smooth.  With tilted spins and published kicks the ``v_esc``
gradient is exact for the discretised equation but uneven: retention averaged over the
phase has square-root edges, and the orientation quadrature samples them at a few points.
Average over nearby escape speeds before using it in a sampler.
"""

from __future__ import annotations

import functools
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..kernels import log_pairing_kernel
from ..remnants.kick import v_kick_aligned
from ..remnants.marginal import chi_rem_at_orientation, v_kick_at_orientation
from ..remnants.mass import M_rem
from ..remnants.published import radiated_fraction, recoil_components, retention_probability
from ..remnants.spin import chi_rem
from ..spin_orientation import Aligned
from .implicit import ImplicitSolveResult, _dchi_weights, _dm_log_weights


class PairTables(eqx.Module):
    """Remnant and retention tables for one ``(grid, v_esc, orientation)``.

    ``retain[d, j1, j2]`` is the orientation-averaged retention probability and
    ``remnant[d, j1*N_chi + j2, s*N_chi + j]`` the retained weight landing on
    output node ``(i1 + base[d] + s, j)``; ``j1`` is the heavier progenitor.
    """

    retain: Array
    remnant: Array
    base: Array


def _class_maps(grid, orientation, recoil, radiated_mass):
    """Remnant maps of every pair class at one orientation, and the orientations.

    The maps return ``log(M_rem / m1)`` in grid steps, the remnant spin and a function of
    ``v_esc`` giving the retained fraction.
    """
    for name, value, allowed in (
        ("recoil", recoil, ("published", "legacy", "none")),
        ("radiated_mass", radiated_mass, ("published", "legacy")),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    N, Nc = grid.m.size, grid.chi.size
    dl = (grid.log_m[-1] - grid.log_m[0]) / (N - 1)
    shape = (N, Nc, Nc)
    m2 = jnp.broadcast_to(jnp.exp(-dl * jnp.arange(N))[:, None, None], shape)
    m1 = jnp.ones(shape)
    c1 = jnp.broadcast_to(grid.chi[None, :, None], shape)
    c2 = jnp.broadcast_to(grid.chi[None, None, :], shape)
    aligned = orientation is None or isinstance(orientation, Aligned)
    quad = jnp.asarray([[1.0, 1.0, 0.0, 1.0]]) if aligned else orientation.quadrature_3d()

    def maps(pt, retention_kind="sigmoid", w_over_v_esc=1.0):
        z1, z2 = (c1, c2) if aligned else (c1 * pt[0], c2 * pt[1])
        if radiated_mass == "published":
            mass = (m1 + m2) * (1 - radiated_fraction(m2, z1, z2))
        else:
            mass = M_rem(m1, m2, z1, z2)
        if aligned:
            spin = chi_rem(m1, m2, c1, c2)
        else:
            spin = chi_rem_at_orientation(m1, m2, c1, c2, pt[0], pt[1], pt[2])

        def retained(v_esc):
            if recoil == "none":
                return jnp.ones(shape)
            if recoil == "published":
                zero = jnp.zeros(shape)
                x1, x2 = (
                    (zero, zero)
                    if aligned
                    else (c * jnp.sqrt(jnp.maximum(1 - u**2, 0.0)) for c, u in zip((c1, c2), pt))
                )
                heavy = (x1, zero, z1)
                light = (x2 * jnp.cos(pt[2]), x2 * jnp.sin(pt[2]), z2)
                return retention_probability(*recoil_components(m2, heavy, light), v_esc)
            if aligned:
                return jnp.where(v_kick_aligned(m1, m2, c1, c2) < v_esc, 1.0, 0.0)
            kick = v_kick_at_orientation(m1, m2, c1, c2, pt[0], pt[1], pt[2])
            if retention_kind == "heaviside":
                return jnp.where(kick < v_esc, 1.0, 0.0)
            return jax.nn.sigmoid((v_esc - kick) / (w_over_v_esc * v_esc))

        return jnp.log(mass) / dl, spin, retained

    return maps, quad


def remnant_shift_range(
    grid, orientation=None, radiated_mass="published"
) -> tuple[np.ndarray, int]:
    """Concrete ``(base[d], n_shift)`` covering every remnant-mass shift.

    Must be called with a concrete grid (outside ``jit``).  The result does not
    depend on ``v_esc`` or on any population parameter.
    """
    log_m = np.asarray(grid.log_m)
    step = np.diff(log_m)
    if not np.allclose(step, step.mean(), rtol=1e-3):
        raise ValueError("the scale-invariant solver needs a grid uniform in log m")
    maps, quad = _class_maps(grid, orientation, "none", radiated_mass)
    growth = jax.jit(lambda pt: (lambda g: (g.min((1, 2)), g.max((1, 2))))(maps(pt)[0]))
    # M_rem sees only the polar angles, so skip repeats over the azimuth.
    polar = np.unique(np.asarray(quad)[:, :2], axis=0)
    ends = [growth(jnp.asarray([c1, c2, 0.0, 1.0])) for c1, c2 in polar]
    lo = np.min([np.asarray(e[0]) for e in ends], axis=0)
    hi = np.max([np.asarray(e[1]) for e in ends], axis=0)
    # The margin absorbs rounding differences when the maps are re-evaluated.
    base = np.floor(lo - 1e-3).astype(int)
    return base, int(np.max(np.floor(hi + 1e-3).astype(int) + 2 - base))


def build_pair_tables(
    grid,
    v_esc: Array,
    orientation=None,
    *,
    retention_kind: str = "sigmoid",
    w_over_v_esc: float = 1.0,
    shift_range: Optional[tuple[np.ndarray, int]] = None,
    recoil: str = "published",
    radiated_mass: str = "published",
) -> PairTables:
    """Build :class:`PairTables`; traceable in ``v_esc`` and the orientation.

    Inside ``jit`` pass ``shift_range=remnant_shift_range(grid, orientation)``
    computed beforehand.

    ``recoil`` is "published", "legacy" (the kicks of :mod:`response.implicit`) or "none"
    (keep every remnant).  ``retention_kind`` and ``w_over_v_esc`` apply only to legacy kicks
    of tilted spins; published kicks are averaged over the merger phase instead.
    ``radiated_mass`` is "published" or "legacy".
    """
    if retention_kind not in ("heaviside", "sigmoid"):
        raise ValueError(f"Unknown retention_kind {retention_kind!r}")
    base, n_shift = shift_range or remnant_shift_range(grid, orientation, radiated_mass)
    base = jnp.asarray(base)
    N, Nc = grid.m.size, grid.chi.size
    maps, quad = _class_maps(grid, orientation, recoil, radiated_mass)
    v_esc = jnp.asarray(v_esc)
    d, j1, j2 = jnp.meshgrid(jnp.arange(N), jnp.arange(Nc), jnp.arange(Nc), indexing="ij")
    pair = j1 * Nc + j2
    nodes = jnp.arange(Nc, dtype=grid.chi.dtype)

    def add(carry, pt):
        retain, remnant = carry
        growth, spin, retained = maps(pt, retention_kind, w_over_v_esc)
        p = retained(v_esc)
        p = p * pt[3]
        x = growth - base[:, None, None]
        s = jnp.clip(jnp.floor(x).astype(int), 0, n_shift - 2)
        fs = x - s
        y = jnp.interp(spin, grid.chi, nodes)
        j = jnp.clip(jnp.floor(y).astype(int), 0, Nc - 2)
        fj = y - j
        w = jnp.where((spin >= grid.chi[0]) & (spin <= grid.chi[-1]), p, 0.0)
        for ds, ws in ((0, 1 - fs), (1, fs)):
            for dj, wj in ((0, 1 - fj), (1, fj)):
                remnant = remnant.at[d, pair, (s + ds) * Nc + j + dj].add(w * ws * wj)
        return (retain + p, remnant), None

    init = (jnp.zeros((N, Nc, Nc)), jnp.zeros((N, Nc * Nc, n_shift * Nc)))
    (retain, remnant), _ = jax.lax.scan(add, init, quad)
    return PairTables(retain=retain, remnant=remnant, base=base)


class _Problem(eqx.Module):
    """Everything the fixed point depends on, as plain arrays."""

    natal: Array  # (N_m, N_chi)
    kernel: Array  # K(m[i], m[i-d]) as (d, i); zero where i < d
    epsilon: Array
    tables: PairTables
    w_loss: Array  # integration measure of the loss, (N_m, N_chi)
    w_gain: Array  # progenitor measure of the gain
    w_out: Array  # output cell


def _lagged(N: Array) -> Array:
    """``N[i - d]`` as ``(d, i, chi)``, zero where ``i < d``."""
    n = N.shape[0]
    idx = jnp.arange(n)[None, :] - jnp.arange(n)[:, None]
    return jnp.where((idx >= 0)[..., None], N[jnp.maximum(idx, 0)], 0.0)


def _gain(N: Array, p: _Problem) -> Array:
    n, nc = N.shape
    x = N * p.w_gain
    # Unordered pairs: d > 0 counted once, d = 0 with the 1/2 for identical bins.
    k = p.kernel * jnp.where(jnp.arange(n) == 0, 0.5, 1.0)[:, None]
    pairs = (x[None, :, :, None] * (k[..., None] * _lagged(x))[:, :, None, :]).reshape(n, n, -1)
    landed = jnp.matmul(pairs, p.tables.remnant).reshape(n, n, -1, nc)  # (d, i1, s, chi)
    target = (
        jnp.arange(n)[None, :, None]
        + p.tables.base[:, None, None]
        + jnp.arange(landed.shape[2])[None, None, :]
    )
    ok = (target >= 0) & (target < n)
    out = jnp.zeros_like(N).at[jnp.where(ok, target, 0)].add(
        jnp.where(ok[..., None], landed, 0.0)
    )
    return out / p.w_out


def _loss_rate(N: Array, p: _Problem) -> Array:
    """``A[N](m, chi) = int K P_retain N``."""
    n = N.shape[0]
    x = N * p.w_loss
    lighter = p.kernel[..., None] * _lagged(x)  # partner lighter or equal
    a = jnp.einsum("dij,dkj->ik", lighter, p.tables.retain)
    # Partner heavier (d > 0): this object sits at i2 = i1 - d.
    k_up = p.kernel.at[0].set(0.0)
    heavy = jnp.einsum("di,ij,djk->dik", k_up, x, p.tables.retain)
    idx = jnp.arange(n)[None, :] - jnp.arange(n)[:, None]
    return a.at[jnp.maximum(idx, 0)].add(jnp.where((idx >= 0)[..., None], heavy, 0.0))


def _update(N: Array, p: _Problem) -> Array:
    return (p.natal + p.epsilon * _gain(N, p)) / (1.0 + p.epsilon * _loss_rate(N, p))


@functools.lru_cache(maxsize=16)
def _make_solver(max_iter: int, tol: float, adjoint_tol: float):
    @jax.custom_vjp
    def solve(p: _Problem):
        def body(c):
            N, it, _ = c
            new = _update(N, p)
            diff = jnp.sum(jnp.abs(new - N) * p.w_loss) / jnp.sum(new * p.w_loss)
            return new, it + 1, diff

        N, it, diff = jax.lax.while_loop(
            lambda c: (c[2] > tol) & (c[1] < max_iter),
            body,
            (p.natal, 0, jnp.asarray(jnp.inf, p.natal.dtype)),
        )
        return N, jnp.asarray(it, N.dtype), diff

    def fwd(p):
        out = solve(p)
        return out, (out[0], p)

    def bwd(res, ct):
        N, p = res
        # (I - dU/dN)^T v = ct, one linearisation shared by all matvecs.  Solve in
        # measure-weighted variables so the residual norm is not set by grid cells.
        _, pull = jax.vjp(lambda n: _update(n, p), N)
        w = jnp.sqrt(p.w_loss / jnp.maximum(N, 1e-30 * jnp.max(N)))
        v, _ = jax.scipy.sparse.linalg.gmres(
            lambda y: y - pull(y * w)[0] / w, ct[0] / w, tol=adjoint_tol, restart=30, maxiter=10
        )
        return jax.vjp(lambda q: _update(N, q), p)[1](v * w)

    solve.defvjp(fwd, bwd)
    return solve


def make_problem(response, epsilon, tables: PairTables, *, legacy_edges: bool = False):
    """Collect the arrays defining the fixed point of ``response``."""
    grid = response.grid
    n = grid.m.size
    w = _dm_log_weights(grid.m, grid.log_m)[:, None] * _dchi_weights(grid.chi)[None, :]
    w_gain = w
    if legacy_edges:
        ends = jnp.asarray([0, -1])
        w_gain = w.at[ends].multiply(2.0).at[:, ends].multiply(2.0)
    idx = jnp.arange(n)[None, :] - jnp.arange(n)[:, None]
    kernel = jnp.exp(
        log_pairing_kernel(grid.m[None, :], grid.m[jnp.maximum(idx, 0)], **response.kernel_params)
    )
    return _Problem(
        natal=jnp.exp(response._natal_log_density()),
        kernel=jnp.where(idx >= 0, kernel, 0.0),
        epsilon=jnp.asarray(epsilon, dtype=grid.m.dtype),
        tables=tables,
        w_loss=w,
        w_gain=w_gain,
        w_out=w,
    )


def solve_scaled_fixed_point(
    response,
    v_esc: Array,
    *,
    epsilon: Array | float = 1.0,
    tables: Optional[PairTables] = None,
    max_iter: int = 500,
    tol: float = 1e-8,
    adjoint_tol: float = 1e-8,
    legacy_edges: bool = False,
    recoil: str = "published",
    radiated_mass: str = "published",
) -> ImplicitSolveResult:
    """Counterpart of :func:`response.implicit.solve_implicit_fixed_point`.

    Pass ``tables`` to reuse them between environments with the same ``v_esc``
    or between likelihood calls; they hold no natal, kernel or ``epsilon``
    dependence.  In single precision use ``tol >= 1e-6``.
    """
    if tables is None:
        tables = build_pair_tables(
            response.grid,
            v_esc,
            response.orientation,
            retention_kind=response.retention_kind,
            w_over_v_esc=response.w_over_v_esc,
            recoil=recoil,
            radiated_mass=radiated_mass,
        )
    p = make_problem(response, epsilon, tables, legacy_edges=legacy_edges)
    N, n_iter, diff = _make_solver(max_iter, tol, adjoint_tol)(p)
    natal_integral = jnp.sum(p.natal * p.w_loss)
    return ImplicitSolveResult(
        N=N,
        log_N=jnp.log(jnp.maximum(N, 1e-30)),
        epsilon=p.epsilon,
        n_iter=n_iter,
        final_diff=diff,
        loss_integral=jnp.sum(N * _loss_rate(N, p) * p.w_loss),
        natal_integral=natal_integral,
        f_natal_depleted=jnp.clip(1.0 - jnp.sum(N * p.w_loss) / natal_integral, 0.0, 1.0),
    )


__all__ = [
    "PairTables",
    "build_pair_tables",
    "make_problem",
    "remnant_shift_range",
    "solve_scaled_fixed_point",
]
