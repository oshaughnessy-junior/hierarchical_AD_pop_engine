"""Cascade options as an explicit object, and the encounter kernel they select."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np


def _static(default):
    return eqx.field(static=True, default=default)


class CascadeSettings(eqx.Module):
    """Physics options of the merger cascade. The defaults switch every option off.

    Each field carries the name of the former module global in
    ``red_team/backup_particle_mc.py``, in lower case; the comments there give the
    derivations. Static fields choose which code is traced, so they must be concrete.
    The others may be traced and differentiated.
    """

    #: ``b(M) = b + kernel_b1 * max(log(M / kernel_mstar), 0)``.
    kernel_b1: Any = 0.0
    kernel_mstar: Any = 30.0
    #: Use ``2 eta`` in place of ``q`` in the mass-ratio factor.
    eta_kernel: bool = _static(False)

    #: Rational mass-ratio factor: "sat" (Hill step) or "lor" (Lorentzian bump).
    kernel_geta_on: bool = _static(False)
    kernel_geta_form: str = _static("sat")
    kernel_geta_eta0: float = _static(0.1875)
    kernel_geta_p: float = _static(4.0)
    kernel_geta_w: float = _static(0.03)
    kernel_geta_floor: float = _static(0.0)

    #: Binary-single exchange: 0 off, 1 smooth, 2 prompt, 3 weighted ejection.
    exchange_mode: int = _static(0)
    exchange_c: Any = 1.0
    exchange_intruder_n: float = _static(1.0)
    #: Pass gradients through the exchange decision with a straight-through estimator.
    exchange_ste: bool = _static(True)

    #: Mass segregation of the pair draw, and as a factor in ``K``.
    segregation_n: float = _static(0.0)
    segregation_mref: float = _static(50.0)
    kernel_seg_n: float = _static(0.0)
    kernel_seg_mref: float = _static(50.0)

    #: Sigmoid retention of width ``retain_tau`` km/s for aligned spins.
    retain_soft: bool = _static(False)
    retain_tau: Any = 50.0
    #: Keep every remnant, whatever its kick and ``v_esc``.
    retain_all: bool = _static(False)
    #: Concentration of first-generation tilts on the misaligned path.
    orient_g1_kappa: Any = None

    #: Second, plain-merger kernel running in the same cluster.
    sumk_on: int = _static(0)
    sumk_a2: Any = 0.0
    sumk_b2: Any = 0.0
    sumk_c1: Any = 1.0
    sumk_c2: Any = 1.0
    sumk_mode2: int = _static(0)

    #: Boost for pairs holding a second- or later-generation body.
    kernel_2g_on: bool = _static(False)
    kernel_2g_sigq: Any = float("inf")
    kernel_2g_gamma: Any = 0.0
    kernel_2g_b: Any = 0.0
    kernel_2g_mstar: Any = 40.0

    #: Refill the natal pool at every step.
    driven_mode: int = _static(0)
    driven_seed_rate: Any = 1.0


def geta_g(eta, settings):
    """g(eta) for the opt-in rational kernel; works on numpy or jnp arrays."""
    if settings.kernel_geta_form == "sat":
        r = (eta / settings.kernel_geta_eta0) ** settings.kernel_geta_p
        g = r / (1.0 + r)
    elif settings.kernel_geta_form == "lor":
        g = 1.0 / (1.0 + ((eta - settings.kernel_geta_eta0) / settings.kernel_geta_w) ** 2)
    else:
        raise ValueError(f"unknown kernel_geta_form {settings.kernel_geta_form!r}")
    return settings.kernel_geta_floor + g


def geta_sup(settings):
    """Concrete sup of floor+g over the physical eta range (0, 1/4].

    Used by the acceptance-rejection upper bounds.  Evaluated on a dense grid
    (form-agnostic; these settings are concrete floats at trace time)."""
    ee = np.linspace(1e-6, 0.25, 4001)
    return float(np.max(geta_g(ee, settings)))


def kernel_K(m1, m2, a, b, settings):
    """Encounter kernel ``K(m1, m2)`` with its optional factors."""
    m_big = jnp.maximum(m1, m2)
    m_sml = jnp.minimum(m1, m2)
    q = m_sml / m_big
    M = m1 + m2
    if settings.kernel_geta_on:                       # rational g(eta) kernel (note 61)
        K = M ** a * geta_g(m_sml * m_big / (M ** 2), settings)
    else:
        b_eff = b + settings.kernel_b1 * jnp.maximum(jnp.log(M / settings.kernel_mstar), 0.0)
        ratio = (2.0 * m_sml * m_big / (M ** 2)) if settings.eta_kernel else q  # 2*eta or q
        K = M ** a * ratio ** b_eff
    # Opt-in multiplicative mass segregation in K (Thrust 2.5).  Python-level
    # guard so kernel_seg_n == 0.0 leaves the traced graph bit-for-bit
    # unchanged; applied identically in the gate and (via this same function)
    # the K_max upper bound, so K_ij / K_max <= 1 is preserved.
    if settings.kernel_seg_n != 0.0:
        K = K * (m_big * m_sml / (settings.kernel_seg_mref ** 2)) ** (settings.kernel_seg_n / 2.0)
    return K


def kernel_upper_bound(m_min_active, m_max_active, a, b, settings):
    """Upper bound of ``K`` over pairs with masses in ``[m_min_active, m_max_active]``."""
    cand_hi = kernel_K(2 * m_max_active, 2 * m_max_active, a, b, settings)
    cand_lo = kernel_K(2 * m_min_active, 2 * m_min_active, a, b, settings)
    cand_mi = kernel_K(
        m_max_active + m_min_active, m_max_active + m_min_active, a, b, settings,
    )
    # NEGATIVE-b support (note 60 family C: the 1g pairing exponent b1 < 0 =
    # unequal-preferring).  q^b for b<0 is MAXIMIZED at the smallest q, i.e. the
    # MOST-UNEQUAL active pair (m_min_active with m_max_active), NOT the q=1
    # corners above — so those three candidates UNDER-bound a b<0 kernel and the
    # gate w_event = K/K_max could exceed 1 (negative occupancy).  Add the most-
    # unequal pair.  For a,b >= 0 this candidate is <= cand_mi (q<=1 and M<=the
    # mid total mass), so jnp.maximum leaves the bound BIT-FOR-BIT unchanged; it
    # only raises the bound when b<0 makes the unequal corner dominate.
    cand_uneq = kernel_K(m_min_active, m_max_active, a, b, settings)
    m = jnp.maximum(jnp.maximum(cand_hi, cand_lo), cand_mi)
    m = jnp.maximum(m, cand_uneq)
    # RATIONAL g(eta) support (note 61): a "lor" bump peaks at an INTERIOR
    # eta0 < 1/4 that none of the equal-mass / most-unequal corner candidates
    # need realize, so bound K <= max_M(M^a) * sup_eta(floor+g) directly
    # (sup on a dense concrete grid; M^a max at an endpoint for either sign
    # of a).  Python-level guard: OFF -> traced graph bit-for-bit unchanged.
    if settings.kernel_geta_on:
        Ma = jnp.maximum((2.0 * m_max_active) ** a, (2.0 * m_min_active) ** a)
        cand_g = Ma * geta_sup(settings)
        if settings.kernel_seg_n != 0.0:
            mref, half_n = settings.kernel_seg_mref, settings.kernel_seg_n / 2.0
            cand_g = cand_g * jnp.maximum(
                (m_max_active ** 2 / mref ** 2) ** half_n,
                (m_min_active ** 2 / mref ** 2) ** half_n)
        m = jnp.maximum(m, cand_g)
    return m * 1.05


def vmf_cos(u, kappa):
    """cos(tilt) of a von Mises-Fisher(kappa) direction about z from a uniform u in (0, 1)."""
    return 1.0 + jnp.log(u + (1.0 - u) * jnp.exp(-2.0 * kappa)) / kappa
