"""Occupancy-flow merger cascade behind the published population fits.

Moved from ``red_team/backup_particle_mc.py``. Every option that used to be a module
global there is a field of :class:`CascadeSettings`, and outputs are bit-for-bit the
same. ``red_team.backup_particle_mc.particle_mc_jax_soft`` still draws the natal pool
and, when no settings are passed, builds them from its globals.

The gate moves ``K / K_max * min(o_i, o_j)`` after drawing pairs in proportion to
occupancy. That merges low-occupancy remnants too rarely, so late generations are
under-produced. New work should use :mod:`.pair_flow`.
"""

from __future__ import annotations

import warnings
from typing import Optional

import jax
import jax.numpy as jnp

from ..remnants.kick import retention_aligned, v_kick_aligned
from ..remnants.marginal import chi_rem_at_orientation, v_kick_at_orientation
from ..remnants.mass import M_rem
from ..remnants.spin import chi_rem
from ..spin_orientation import Aligned
from .settings import CascadeSettings, kernel_K, kernel_upper_bound, vmf_cos


def run_soft_gate(
    natals,
    key_loop: jax.Array,
    *,
    settings: CascadeSettings,
    kernel_a,
    kernel_b,
    v_esc,
    depletion_fraction,
    orientation=None,
    orientation_key_seed: int = 0,
    n_steps: Optional[int] = None,
    n_steps_mult: float = 3.0,
    occ_tol: float = 1e-9,
    trace: bool = False,
    budget_scale: float = 1.0,
) -> dict:
    """Run the cascade on ``natals = (m, chi, weight)``.

    Arguments and the returned dictionary are described in
    ``red_team.backup_particle_mc.particle_mc_jax_soft``.
    """
    # J2b — the soft-gate path now supports non-Aligned per-event vector
    # physics (Isotropic / Fisher-κ).  Aligned keeps the bit-for-bit
    # scalar block; any other model routes the remnant triple through the
    # ``*_at_orientation`` primitives with a soft-sigmoid retention so
    # κ / v_esc gradients flow.  See demo/PLAN_j2b_vector_mc.md.
    aligned_path = orientation is None or isinstance(orientation, Aligned)
    # Per-step orientation RNG, independent of the selection RNG (which is
    # ``key_loop`` below).  Keeps the Aligned path bit-for-bit — the
    # orientation stream is never split off ``key`` when Aligned.
    orientation_key = jax.random.PRNGKey(int(orientation_key_seed))
    # Retention softness scale (km/s).  Mirrors the implicit path's
    # ``retention_kind="sigmoid"`` convention.  ``settings.retain_tau``
    # (default 50.0 = the committed constant, bit-for-bit).
    retain_tau = settings.retain_tau

    m0, chi0, w0 = natals
    n_init = int(m0.shape[0])

    if n_steps is None:
        n_steps = max(
            1, int(depletion_fraction * n_init * float(n_steps_mult))
        )
    S = n_init + n_steps

    # Pre-allocated slot arrays: parents [0:n_init] + remnant tail.
    m_arr0 = jnp.zeros(S, dtype=m0.dtype).at[:n_init].set(m0)
    chi_arr0 = jnp.zeros(S, dtype=chi0.dtype).at[:n_init].set(chi0)
    w_arr0 = jnp.zeros(S, dtype=w0.dtype).at[:n_init].set(w0)
    occ0 = jnp.zeros(S, dtype=m0.dtype).at[:n_init].set(1.0)
    gen0 = jnp.zeros(S, dtype=jnp.int32).at[:n_init].set(1)

    a_k = jnp.asarray(kernel_a)
    b_k = jnp.asarray(kernel_b)
    v_esc = jnp.asarray(v_esc)
    R_target = jnp.asarray(depletion_fraction) * n_init
    if budget_scale != 1.0:
        R_target = R_target * float(budget_scale)
    # ---- opt-in STEADILY-SEEDED / DRIVEN cascade (Prototype 6; Python-level
    # gate — with DRIVEN_MODE == 0 nothing below is traced and the graph, PRNG
    # stream and every output are bit-for-bit the committed engine).  In driven
    # mode the one-time depletion-budget halt is lifted (R_target -> effectively
    # unbounded) so the continuously-reseeded cascade runs the full scan length;
    # `natal_mask` selects the reservoir slots [0:n_init] the source refills.
    if settings.driven_mode:
        # Large finite cap: total net removal is bounded by mult(<=3)*n_steps, so
        # R_target = 4 * S can never bind -> budget_left stays > occ_tol every
        # step (step_active_now / delta_cap keep their gradient-safe form, the
        # cap just never triggers).  Not inf, to keep delta_cap = budget/mult
        # finite-valued in the backward pass.
        R_target = jnp.asarray(4.0 * S, dtype=m0.dtype)
    natal_mask = (jnp.arange(S) < n_init).astype(m0.dtype)
    driven_rate = jnp.asarray(settings.driven_seed_rate, dtype=m0.dtype)

    carry0 = (m_arr0, chi_arr0, w_arr0, occ0, gen0,
              jnp.asarray(0.0, dtype=m0.dtype), key_loop)

    def step_fn(carry, k):
        m_arr, chi_arr, w_arr, occ, gen, net_removed, key = carry

        occ_active = occ > occ_tol
        n_active = jnp.sum(occ_active)
        budget_left = R_target - net_removed
        step_active_now = (n_active >= 2) & (budget_left > occ_tol)

        # K_max from current occupied pool (NaN-safe via inf padding).
        m_for_min = jnp.where(occ_active, m_arr, jnp.inf)
        m_for_max = jnp.where(occ_active, m_arr, -jnp.inf)
        m_min_active = jnp.min(m_for_min)
        m_max_active = jnp.max(m_for_max)
        K_max = kernel_upper_bound(m_min_active, m_max_active, a_k, b_k, settings)
        K_max = jnp.where(step_active_now, K_max, 1.0)

        # Occupancy-weighted pair draw (soft analog of numpy's uniform-
        # over-active draw): P(slot) ∝ o.  Two splits, j != i.
        # Opt-in mass segregation (SEGREGATION_N != 0, Python-level gate so
        # the default path is bit-for-bit): P(slot) ∝ o · (m/M_ref)^n.
        key, k_i, k_j = jax.random.split(key, 3)
        if settings.segregation_n != 0.0:
            seg_w = jnp.power(
                jnp.maximum(m_arr, 0.0) / settings.segregation_mref, settings.segregation_n
            )
            p_occ = jnp.where(occ_active, occ * seg_w, 0.0)
        else:
            p_occ = jnp.where(occ_active, occ, 0.0)
        denom_i = jnp.maximum(p_occ.sum(), occ_tol)
        p_i = p_occ / denom_i
        i = jax.random.choice(k_i, S, p=p_i)
        p_j_unnorm = jnp.where(jnp.arange(S) == i, 0.0, p_occ)
        denom_j = jnp.maximum(p_j_unnorm.sum(), occ_tol)
        p_j = p_j_unnorm / denom_j
        j = jax.random.choice(k_j, S, p=p_j)

        m_i = m_arr[i]; m_j = m_arr[j]
        chi_i = chi_arr[i]; chi_j = chi_arr[j]
        w_i = w_arr[i]; w_j = w_arr[j]
        g_i = gen[i]; g_j = gen[j]
        o_i = occ[i]; o_j = occ[j]

        # Soft K-gate: deterministic occupancy flow.  δ = (K_ij/K_max) ·
        # min(o_i, o_j) — smooth in the kernel params, bounded by the
        # smaller partner's occupancy so neither slot can go negative.
        K_ij = kernel_K(m_i, m_j, a_k, b_k, settings)
        w_event = K_ij / K_max
        delta_raw = w_event * jnp.minimum(o_i, o_j)

        # ---- opt-in GENERATION-GATED DEGENERATE KERNEL (Prototype 5; Python-
        # level guard — with KERNEL_2G_ON False nothing below is traced, the
        # PRNG stream is untouched, and the graph is bit-for-bit committed).
        # Boost the accept-gate flow for pairings involving a >=2g (remnant)
        # body: B = q^b2 * exp[-(1-q)^2/(2 sigq^2)] * (M/M*)^gamma, matching the
        # shooter's K2 (57 §1).  NO PRNG here (deterministic), so even ON the
        # exchange PRNG sequence is unchanged.  Applied to w_event so the
        # exchange-step delta_exch (which reuses w_event) inherits it.
        if settings.kernel_2g_on:
            m_big_p = jnp.maximum(m_i, m_j)
            m_sml_p = jnp.minimum(m_i, m_j)
            q_p = m_sml_p / jnp.maximum(m_big_p, 1e-30)
            M_p = m_i + m_j
            is_2g = jnp.maximum(g_i, g_j) >= 1.5   # >=2nd generation body
            sigq = jnp.asarray(settings.kernel_2g_sigq, dtype=m_arr.dtype)
            gamma = jnp.asarray(settings.kernel_2g_gamma, dtype=m_arr.dtype)
            b2g = jnp.asarray(settings.kernel_2g_b, dtype=m_arr.dtype)
            mstar = jnp.asarray(settings.kernel_2g_mstar, dtype=m_arr.dtype)
            # B = q^b2 * exp[-(1-q)^2/(2 sigq^2)] * (M/M*)^gamma.  At the off
            # defaults (sigq -> inf, gamma 0, b2 0) every factor is 1 => B == 1
            # (identity).  1/(2 sigq^2) -> 0 for sigq -> inf (no NaN).
            inv_2s2 = 1.0 / (2.0 * sigq * sigq)
            fq = q_p ** b2g * jnp.exp(-((1.0 - q_p) ** 2) * inv_2s2)
            fM = (M_p / mstar) ** gamma
            boost = jnp.where(is_2g, fq * fM, 1.0)
            # MULTIPLICATIVE boost capped at 1 (no global-max throttle; 1g pairs
            # keep B=1 so the rate-setting low-mass flow is untouched).
            w_event = jnp.minimum(w_event * boost, 1.0)
            delta_raw = w_event * jnp.minimum(o_i, o_j)

        # ---- opt-in TRUE in-cluster SUM OF KERNELS (Prototype 4; Python-level
        # gate — with SUMK_ON == 0 nothing below is traced and the PRNG stream
        # is untouched).  Add a second PLAIN-MERGER kernel channel K2 in the
        # SAME cascade: the gate flow δ is driven by K_tot = C1 K1 + C2 K2, and
        # the step is assigned to channel 1 (exchange, below) w.p. C1 K1 / K_tot
        # else channel 2 (plain merger).  K_max_tot = C1 UB(K1) + C2 UB(K2)
        # bounds K_tot (tight at the heaviest equal-mass pair for a,b>=0).
        chan1 = True
        if settings.sumk_on:
            key, k_c = jax.random.split(key)
            a2_k = jnp.asarray(settings.sumk_a2)
            b2_k = jnp.asarray(settings.sumk_b2)
            C1 = jnp.asarray(settings.sumk_c1, dtype=m_arr.dtype)
            C2 = jnp.asarray(settings.sumk_c2, dtype=m_arr.dtype)
            K1_ij = K_ij
            K2_ij = kernel_K(m_i, m_j, a2_k, b2_k, settings)
            K_tot = C1 * K1_ij + C2 * K2_ij
            # Upper bound of channel 2 over the current pool; K_max is the
            # channel-1 bound already computed above.  Sum bounds K_tot.
            K2_max = kernel_upper_bound(
                m_min_active, m_max_active, a2_k, b2_k, settings
            )
            K2_max = jnp.where(step_active_now, K2_max, 1.0)
            K_max_tot = C1 * K_max + C2 * K2_max
            # Re-drive the gate flow with K_tot (delta_exch below reuses
            # w_event, so it inherits the K_tot normalization consistently).
            w_event = K_tot / K_max_tot
            delta_raw = w_event * jnp.minimum(o_i, o_j)
            # Channel assignment: p1 = C1 K1 / K_tot (fraction of the encounter
            # rate carried by the exchange channel on THIS pair).
            p1 = (C1 * K1_ij) / jnp.maximum(K_tot, 1e-30)
            u_c = jax.random.uniform(k_c)
            chan1 = u_c < p1

        # ---- opt-in binary-single EXCHANGE (Prototype 2; Python-level
        # gate — with EXCHANGE_MODE == 0 nothing below is traced and the
        # PRNG stream is untouched).  Draw an intruder k, decide exchange,
        # and on exchange REPLACE the merging pair by the two heaviest of
        # {i, j, k} (the lightest is ejected — occupancy removed below,
        # no remnant).  The kernel gate above stays on the DRAWN pair
        # (encounter rate); the remnant physics below then sees the
        # effective merging pair.
        if settings.exchange_mode:
            key, k_k, k_x = jax.random.split(key, 3)
            if settings.exchange_intruder_n != 0.0:
                intr_w = jnp.power(
                    jnp.maximum(m_arr, 0.0) / settings.segregation_mref,
                    settings.exchange_intruder_n,
                )
                p_k_unnorm = jnp.where(occ_active, occ * intr_w, 0.0)
            else:
                p_k_unnorm = jnp.where(occ_active, occ, 0.0)
            slot_ids = jnp.arange(S)
            p_k_unnorm = jnp.where(
                (slot_ids == i) | (slot_ids == j), 0.0, p_k_unnorm
            )
            sum_k = p_k_unnorm.sum()
            has_third = sum_k > occ_tol
            p_k = jnp.where(
                has_third, p_k_unnorm / jnp.maximum(sum_k, occ_tol),
                jnp.ones(S) / S,
            )
            kk = jax.random.choice(k_k, S, p=p_k)
            m_kk = m_arr[kk]; chi_kk = chi_arr[kk]
            w_kk = w_arr[kk]; g_kk = gen[kk]; o_kk = occ[kk]

            m_light_bin = jnp.minimum(m_i, m_j)
            if settings.exchange_mode == 2:
                # RAPSTER prompt rule: exchange iff intruder heavier than
                # the lighter binary member.
                p_exch = jnp.where(
                    m_kk > m_light_bin,
                    jnp.minimum(jnp.asarray(settings.exchange_c), 1.0), 0.0,
                )
            else:
                # HHM96-scaled smooth probability in r = m3/min(m1,m2):
                # p = C r^{7/2} / (1 + C r^{7/2}).  Shared by MODE 1 and MODE 3
                # (mode 3 changes only WHICH body is ejected, not the gate).
                r72 = settings.exchange_c * (
                    m_kk / jnp.maximum(m_light_bin, 1e-30)
                ) ** 3.5
                p_exch = r72 / (1.0 + r72)
            u_x = jax.random.uniform(k_x)
            is_exch = (u_x < p_exch) & step_active_now & has_third
            if settings.sumk_on:
                # In-cluster sum: this step is an exchange only if it was
                # assigned to channel 1; channel-2 steps fall through to a
                # plain merger of the drawn pair (is_exch = False).
                is_exch = is_exch & chan1

            # ---- straight-through estimator (STE) on the hard decision.
            # ``gate`` FORWARD-equals ``is_exch`` bit-for-bit (p_gate −
            # stop_gradient(p_gate) == 0), but its BACKWARD pass carries
            # d(p_exch), so gradients flow into EXCHANGE_C and the natal
            # masses that set p_exch.  ``ste`` is 0 in the forward pass.
            gate_hard = is_exch.astype(m_arr.dtype)
            if settings.exchange_ste:
                p_gate = p_exch * (
                    step_active_now & has_third
                ).astype(m_arr.dtype)
                gate = gate_hard + (p_gate - jax.lax.stop_gradient(p_gate))
            else:
                gate = gate_hard
            ste = gate - jax.lax.stop_gradient(gate)

            def _ste_sel(A, B):
                # forward == where(is_exch, A, B) exactly; backward adds the
                # decision gradient ste·(A − B) on top of the value gradient
                # that ``where`` already routes to whichever branch was taken.
                return jnp.where(is_exch, A, B) + ste * jax.lax.stop_gradient(
                    A - B
                )

            # Stack the triple; choose which body is EJECTED, so the two
            # SURVIVORS (hvy = heavier, lgt = lighter) become the merging
            # pair.  hvy → i / lgt → j keeps the heavier-in-i convention the
            # remnant physics below assumes (and matches modes 1/2 exactly).
            ms3 = jnp.stack([m_i, m_j, m_kk])
            cs3 = jnp.stack([chi_i, chi_j, chi_kk])
            ws3 = jnp.stack([w_i, w_j, w_kk])
            gs3 = jnp.stack([g_i, g_j, g_kk])
            order3 = jnp.argsort(ms3)          # ascending
            if settings.exchange_mode == 3:
                # ---- GP2021 eq-36 weighted ejection (arXiv:2011.00010 eq.36
                # = Pouliasis+2026 eq.26).  p(eject body c) ∝ W(surviving
                # pair), W(m_i,m_j) = m_i^4 m_j^4 / (m_i+m_j)^{5/2}.  Drawn as
                # a categorical over the three candidate-ejected bodies with
                # logits = log W(survivors), computed in LOG-SPACE (4·log m
                # terms) so m~100^4 never overflows float32.  The extra
                # key-split lives ONLY in this branch, so the traced graph and
                # PRNG stream of every other mode are bit-for-bit unchanged.
                key, k_ej = jax.random.split(key)
                logm3 = jnp.log(jnp.maximum(ms3, 1e-30))
                # logit_e = logW of the pair that SURVIVES when body e leaves:
                #   e=0 → survivors (1,2);  e=1 → (0,2);  e=2 → (0,1)
                logits_ej = jnp.stack([
                    4.0 * logm3[1] + 4.0 * logm3[2]
                    - 2.5 * jnp.log(ms3[1] + ms3[2]),
                    4.0 * logm3[0] + 4.0 * logm3[2]
                    - 2.5 * jnp.log(ms3[0] + ms3[2]),
                    4.0 * logm3[0] + 4.0 * logm3[1]
                    - 2.5 * jnp.log(ms3[0] + ms3[1]),
                ])
                ej = jax.random.categorical(k_ej, logits_ej)   # 0/1/2
                # survivors = the two triple-indices != ej (order-preserving),
                # then sorted heavier-first.
                idx3 = jnp.arange(3)
                surv = jnp.where(idx3 < ej, idx3, idx3 + 1)[:2]
                sa, sb = surv[0], surv[1]
                a_ge_b = ms3[sa] >= ms3[sb]
                hvy = jnp.where(a_ge_b, sa, sb)
                lgt = jnp.where(a_ge_b, sb, sa)
            else:
                # modes 1/2 modal branch: eject the LIGHTEST (order3[0]),
                # merge the two heaviest — bit-for-bit the committed rule.
                hvy = order3[2]
                lgt = order3[1]
            m_i = _ste_sel(ms3[hvy], m_i)
            m_j = _ste_sel(ms3[lgt], m_j)
            chi_i = _ste_sel(cs3[hvy], chi_i)
            chi_j = _ste_sel(cs3[lgt], chi_j)
            w_i = _ste_sel(ws3[hvy], w_i)
            w_j = _ste_sel(ws3[lgt], w_j)
            # generation labels are discrete counters (no occupancy/mass
            # flow) — keep the hard select, no STE.
            g_i = jnp.where(is_exch, gs3[hvy], g_i)
            g_j = jnp.where(is_exch, gs3[lgt], g_j)
            # δ additionally bounded by the intruder's occupancy when the
            # step consumes all three bodies.
            delta_exch = w_event * jnp.minimum(jnp.minimum(o_i, o_j), o_kk)
            delta_raw = _ste_sel(delta_exch, delta_raw)

        # Remnant physics — pair-selection order (matches numpy / B.1
        # bit-for-bit; heavier-first is applied only to the record).
        if aligned_path:
            # v1 scalar Aligned path — bit-for-bit unchanged.  Heavy slot
            # stores SIGNED χ.  Hard Heaviside retention.
            m_new = M_rem(m_i, m_j, chi_i, chi_j)
            chi_new = chi_rem(m_i, m_j, chi_i, chi_j)
            v_kick_evt = v_kick_aligned(m_i, m_j, chi_i, chi_j)
            if settings.retain_soft:
                # opt-in smooth retention so d(logL)/d(v_esc) flows (same
                # sigmoid form / retain_tau as the non-Aligned path below).
                retain = jax.nn.sigmoid((v_esc - v_kick_evt) / retain_tau)
                retain_bool = retain > 0.5
            else:
                retain_bool = (
                    retention_aligned(m_i, m_j, chi_i, chi_j, v_esc) > 0.5
                )
                # ``retain`` is the continuous quantity the occupancy flow
                # uses; under Aligned it is the hard bool cast to float
                # (bit-for-bit committed behaviour).
                retain = retain_bool.astype(m_arr.dtype)
        else:
            # J2b non-Aligned vector path.  Sample ONE orientation for this
            # step's pair (φ_1 = 0, φ_2 = Δφ; azimuthal-symmetry collapse).
            # ``key_o`` is folded off the independent orientation stream so
            # the selection RNG (and hence the Aligned numerics) is untouched.
            key_o = jax.random.fold_in(orientation_key, k)
            if settings.orient_g1_kappa is None:
                th1, ph1, th2, ph2 = orientation.sample(key_o, 1)
                ct1 = jnp.cos(th1[0])
                ct2 = jnp.cos(th2[0])
            else:
                uo = jax.random.uniform(key_o, (4,), minval=1e-12, maxval=1.0)
                ct1 = jnp.where(g_i <= 1, vmf_cos(uo[0], settings.orient_g1_kappa), 2.0 * uo[0] - 1.0)
                ct2 = jnp.where(g_j <= 1, vmf_cos(uo[1], settings.orient_g1_kappa), 2.0 * uo[1] - 1.0)
                ph1 = (2.0 * jnp.pi * uo[2])[None]
                ph2 = (2.0 * jnp.pi * uo[3])[None]
            dphi = ph2[0] - ph1[0]
            # Parallel projection χ_z = χ·cos θ feeds M_rem's chi_eff.
            chi_z_i = chi_i * ct1
            chi_z_j = chi_j * ct2
            m_new = M_rem(m_i, m_j, chi_z_i, chi_z_j)
            # Heavy slot stores |χ_rem| (orientation carries the tilt).
            chi_new = chi_rem_at_orientation(
                m_i, m_j, chi_i, chi_j, ct1, ct2, dphi
            )
            v_kick_evt = v_kick_at_orientation(
                m_i, m_j, chi_i, chi_j, ct1, ct2, dphi
            )
            # Soft-sigmoid retention so κ / v_esc gradients flow.  Division-
            # free argument (no v_kick/clip ratio) → finite budget-clip
            # BACKWARD (NaN-in-backward guard).
            retain = jax.nn.sigmoid((v_esc - v_kick_evt) / retain_tau)
            retain_bool = retain > 0.5

        if settings.retain_all:
            retain_bool = jnp.ones_like(retain_bool)
            retain = jnp.ones_like(retain)

        # Net occupancy removed by a FULL-δ step is ``mult · δ`` with
        # ``mult = 1`` if retained (2 consumed − 1 born) else ``2``.  Under
        # the soft path ``retain`` is continuous ⇒ ``mult = 2 − retain``.
        # An exchange step also ejects the lightest body: 3 consumed −
        # retain born ⇒ ``mult = 3 − retain``.
        mult = 2.0 - retain
        if settings.exchange_mode:
            # exchange ejects the lightest body: +1 net consumed (3 − retain
            # vs 2 − retain).  ``gate`` forward-equals is_exch (bit-identical
            # to the hard ``where``) and carries the STE decision gradient.
            mult = mult + gate

        # Depletion-budget cap — division-free, gradient-SAFE.  Cap δ so
        # this step's net removal cannot overshoot the remaining budget:
        #   δ_cap = max(budget_left, 0) / mult     (mult ∈ {1, 2})
        #   δ     = min(δ_raw, δ_cap)
        # This pins cumulative net removal to R_target exactly (when
        # δ_raw > δ_cap the step contributes mult·δ_cap = budget_left) and
        # — crucially — has a BOUNDED gradient.  The earlier form
        # ``clip_scale = budget_left / max(net_full, occ_tol)`` divided by
        # the step's own removal, whose derivative −budget_left/net_full²
        # blows up to inf/NaN as net_full → 0 (e.g. SVI pushing kernel_b
        # into a regime where most pairs have tiny K).  That NaN poisoned
        # the whole SVI run under gate="soft" (M4 ELBO → nan) while the
        # forward pass stayed finite — a backward-only hazard.  ``mult`` is
        # 1 or 2, so ``budget_left / mult`` has no small-denominator
        # explosion, and ``minimum`` is gradient-safe.  Once the budget is
        # spent, δ_cap = 0 ⇒ δ = 0 (cheap no-op steps).
        delta_cap = jnp.maximum(budget_left, 0.0) / mult
        delta = jnp.minimum(delta_raw, delta_cap)
        delta = jnp.where(step_active_now, delta, 0.0)
        net_this = mult * delta

        # Occupancy updates on the two parents.
        new_occ = occ.at[i].add(-delta)
        new_occ = new_occ.at[j].add(-delta)
        if settings.exchange_mode:
            # Exchange step: the third body is consumed too (either it is
            # in the merging pair — with one of i/j ejected — or it was
            # the lightest and got ejected itself).  All three slots lose
            # δ; the remnant is born from the effective pair below.
            new_occ = new_occ.at[kk].add(-delta * gate)

        # Remnant born into tail slot (n_init + k) — the scan counter is
        # the static write index, so no write-pointer.  Occupancy δ if
        # retained, else 0 (the slot stays empty and contributes nothing).
        tail = n_init + k
        # Continuous retention: the born remnant carries ``retain·δ`` of
        # occupancy (Aligned: retain ∈ {0,1} ⇒ bit-for-bit the old bool).
        tail_occ = retain * delta
        new_m_arr = m_arr.at[tail].set(m_new)
        new_chi_arr = chi_arr.at[tail].set(chi_new)
        new_w_arr = w_arr.at[tail].set(0.5 * (w_i + w_j))
        new_occ = new_occ.at[tail].set(tail_occ)
        new_gen = gen.at[tail].set(
            (jnp.maximum(g_i, g_j) + 1).astype(jnp.int32)
        )

        # ---- opt-in DRIVEN natal source r(x;t) != 0 (Prototype 6).  Replenish
        # the natal reservoir toward its initial occupancy AFTER the coagulation
        # occupancy flow: occ[:n_init] += rate * (occ0 - occ)_+.  occ0 is 1 on
        # the reservoir and 0 on the remnant tail, so (occ0 - occ)_+ is the
        # unfilled reservoir fraction on [0:n_init] and 0 elsewhere (the
        # natal_mask makes the tail-slot no-op explicit).  Deterministic + smooth
        # (no PRNG), so the DRIVEN_MODE == 0 path is bit-for-bit committed and the
        # ON path keeps occupancy in [0,1] (top-up only) with live natal/kernel/
        # v_esc gradients.  Placed here so the just-born tail remnant (occ0 = 0
        # there) is never touched and the drawn parents i/j are refilled if they
        # are reservoir slots.
        if settings.driven_mode:
            refill = driven_rate * jnp.maximum(occ0 - new_occ, 0.0) * natal_mask
            new_occ = new_occ + refill

        new_net_removed = net_removed + net_this

        # Per-step records (heavier-first; NaN/0 on non-events).
        is_event = (delta > occ_tol)
        heavier_is_i = m_i >= m_j
        m1_rec = jnp.where(heavier_is_i, m_i, m_j)
        m2_rec = jnp.where(heavier_is_i, m_j, m_i)
        chi1_rec = jnp.where(heavier_is_i, chi_i, chi_j)
        chi2_rec = jnp.where(heavier_is_i, chi_j, chi_i)
        g1_rec = jnp.where(heavier_is_i, g_i, g_j).astype(m_arr.dtype)
        g2_rec = jnp.where(heavier_is_i, g_j, g_i).astype(m_arr.dtype)
        # Under Aligned ``retain`` is {0,1} ⇒ this column is bit-for-bit.
        # Under the soft path it is the continuous retention probability.
        retain_rec = retain.astype(m_arr.dtype)
        m_rem_rec = jnp.where(retain_bool, m_new, jnp.nan)
        rec_event = jnp.stack(
            [m1_rec, m2_rec, chi1_rec, chi2_rec, g1_rec, g2_rec,
             retain_rec, m_rem_rec]
        )
        nan_row = jnp.full_like(rec_event, jnp.nan)
        rec = jnp.where(is_event, rec_event, nan_row)
        if not aligned_path:
            # native9d: the orientation this step's remnant physics used, heavier-first
            # (cos t1, cos t2, phi1, phi2) in the L frame, appended as record columns 8-11.
            o_rec = jnp.stack([jnp.where(heavier_is_i, ct1, ct2), jnp.where(heavier_is_i, ct2, ct1),
                               jnp.where(heavier_is_i, ph1[0], ph2[0]),
                               jnp.where(heavier_is_i, ph2[0], ph1[0])]).astype(rec.dtype)
            rec = jnp.concatenate([rec, jnp.where(is_event, o_rec, jnp.nan)])
        v_kick_out = jnp.where(is_event, v_kick_evt, jnp.nan)
        # Occupancy-scaled descendant weight (smooth in kernel params via
        # δ — no straight-through needed, the B.2 AD headline).
        w_out = 0.5 * (w_i + w_j) * delta
        step_flag = is_event.astype(jnp.int32)
        if trace:
            # opt-in per-step trace for the path-weighted cascade (no PRNG,
            # no effect on the carry; Python guard keeps the default graph).
            tr = dict(i=i, j=j, a=i, b=j, o_i=o_i, o_j=o_j, delta=delta,
                      mult=mult, retain=retain_rec, heavier_is_a=heavier_is_i,
                      m_new=m_new, is_event=is_event, active=step_active_now,
                      zq=denom_i)
            if settings.exchange_mode:
                idx3 = jnp.stack([i, j, kk])
                tr.update(kk=kk, o_kk=o_kk, is_exch=is_exch,
                          a=jnp.where(is_exch, idx3[hvy], i),
                          b=jnp.where(is_exch, idx3[lgt], j),
                          m_light=m_light_bin, sum_k=sum_k)

        new_carry = (new_m_arr, new_chi_arr, new_w_arr, new_occ, new_gen,
                     new_net_removed, key)
        if trace:
            return new_carry, (rec, v_kick_out, w_out, step_flag, tr)
        return new_carry, (rec, v_kick_out, w_out, step_flag)

    final_carry, outputs = jax.lax.scan(
        step_fn, carry0, jnp.arange(n_steps)
    )
    (m_f, chi_f, w_f, occ_f, gen_f, net_removed_f, _key_f) = final_carry
    if trace:
        (mergers_arr, v_kicks_arr, w_mergers_arr, step_flags, tr_arr) = outputs
    else:
        (mergers_arr, v_kicks_arr, w_mergers_arr, step_flags) = outputs

    if not settings.driven_mode and not isinstance(net_removed_f, jax.core.Tracer):
        reached, asked = float(net_removed_f) / n_init, float(R_target) / n_init
        if reached < 0.99 * asked:
            warnings.warn(
                f"cascade stopped at depletion {reached:.3f}, short of the requested "
                f"{asked:.3f}; raise n_steps or n_steps_mult",
                stacklevel=2,
            )

    W_total = jnp.sum(occ_f * w_f)
    out_dict = dict(
        m_active=m_f,
        chi_active=chi_f,
        w_active=w_f,
        gen_active=gen_f,
        occupancy=occ_f,
        active_mask=occ_f > occ_tol,
        mergers=mergers_arr,
        v_kicks=v_kicks_arr,
        w_mergers=w_mergers_arr,
        step_active=step_flags.astype(bool),
        stats=dict(
            n_init=n_init,
            n_steps=int(n_steps),
            n_slots=int(S),
            W_total=W_total,
            net_removed=net_removed_f,
            depletion=net_removed_f / max(n_init, 1),
            sum_w_mergers=jnp.sum(w_mergers_arr),
            orientation=(
                "Aligned" if aligned_path
                else type(orientation).__name__
            ),
        ),
    )
    if trace:
        out_dict["trace"] = tr_arr
    return out_dict
