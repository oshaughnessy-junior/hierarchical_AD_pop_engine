"""Population samplers that emit L-frame Cartesian spins (native9d path, 2026-12-06).

Every channel returns rows

    [m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, d1, d2]

with source-frame masses (m1 >= m2), dimensionless spin vectors in the L frame at the
event fits' reference frequency (assigned there directly; no precession evolution) and
direction-law codes d_k used by the 9D injection selection:

    0  isotropic tilt, uniform azimuth
    1  field law p(cos t | beta_B) = (1 + beta_B cos t)/2, uniform azimuth
    2  von Mises-Fisher(AS_G1_KAPPA) tilt about L, uniform azimuth (B_b first generation)

Draw positions depend only on frozen keys and on the proposal reference set at build
time (the cascade proposal PL_PROP_REF and the field reference B9_REF). The
hyperparameters enter through the importance weights. A build can therefore integrate
each event over redshift once and reuse it (native9d_population.precompute_log_I).

Spin laws (user choice 2026-12-06; CIT run_population9 parameterisation 2026-12-07):
  field B, Bmix   magnitude a on [0, AMAX = 0.99] with p(a) ~ exp(slope_B a)
                  (slope_B in (-18, 12); mean magnitude derived); cos t ~ (1 + dipole_B c)/2
                  (dipole_B in (-0.999, 0.999)); azimuth uniform; both components share.
                  Masses: truncated normal (mu_B, sig_B) on [FIELD_MLO, FIELD_MHI].
  channel C       same magnitude law at a fixed slope C9_SLOPE[kind]; isotropic tilts.
  natal A,        natal magnitude from the committed truncnorm(0, spin_chi); every
  remnants        merger draws isotropic tilts and uniform azimuths, and the remnant
                  spin and kick come from the vector path of particle_mc_jax_soft.
  B_b seeds       as remnants, but first-generation bodies take vMF(AS_G1_KAPPA) tilts.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp, ndtri
from jax.scipy.stats import norm as _jn

from hierarchical_ad_pop_engine.spin_orientation import Isotropic

ORIENT_SEED = 9001                      # orientation stream of the cascades (frozen)
FIELD9_KEY = jax.random.PRNGKey(20261206)
C9_KEY = jax.random.PRNGKey(20261207)
AS_G1_KAPPA = 50.0                      # B_b first-generation tilt concentration
# channel-C magnitude scales chosen so the isotropic chi_eff sd equals C_CHI_SIG
# (0.2 for B_c, 0.1 for B_d); set by calibrate_c9_lam() and recorded in DESIGN9.md.
C9_LAM = {"pl": None, "gauss": None}      # superseded by C9_SLOPE (kept for the v2 notes)
C9_SLOPE = {"pl": None, "gauss": None}
AMAX = 0.99
FIELD_MLO, FIELD_MHI = 5.05, 69.3       # = the committed clip range M_MIN*1.01, M_MAX*0.99
BENIGN = np.array([10.0, 8.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])   # + generations g1, g2


# ---- spin laws ------------------------------------------------------------------
def _slope_safe(s):
    small = jnp.abs(s) < 1e-4
    return small, jnp.where(small, 1e-4, s)


def log_p_mag_slope(a, s):
    """p(a) ~ exp(s a) on [0, AMAX]; -inf outside."""
    small, ss = _slope_safe(s)
    x = s * AMAX
    logZ = jnp.where(small, math.log(AMAX) + jnp.log1p(x / 2 + x * x / 6),
                     jnp.log(jnp.abs(jnp.expm1(ss * AMAX))) - jnp.log(jnp.abs(ss)))
    return jnp.where((a >= 0) & (a <= AMAX), s * a - logZ, -jnp.inf)


def draw_mag_slope(u, s):
    small, ss = _slope_safe(s)
    return jnp.where(small, u * AMAX * (1 + s * AMAX * (1 - u) / 2), jnp.log1p(u * jnp.expm1(ss * AMAX)) / ss)


def mean_mag_slope(s):
    """E[a] for slope s (numpy)."""
    a = np.linspace(0, AMAX, 20001); p = np.exp(s * a - max(s * AMAX, 0)); p /= np.trapezoid(p, a)
    return float(np.trapezoid(a * p, a))


def mag_moments_slope(s):
    a = np.linspace(0, AMAX, 20001); p = np.exp(s * a - max(s * AMAX, 0)); p /= np.trapezoid(p, a)
    return float(np.trapezoid(a * p, a)), float(np.trapezoid(a * a * p, a))


def calibrate_c9_slope(chi_sig, qa, qb, n=400000, seed=0):
    """slope with isotropic-tilt chi_eff sd = chi_sig for q ~ Beta(qa, qb)."""
    from scipy.optimize import brentq
    q = np.random.default_rng(seed).beta(qa, qb, n)
    k = float(np.mean((1 + q * q) / (1 + q) ** 2))
    return brentq(lambda s: math.sqrt(mag_moments_slope(s)[1] / 3 * k) - chi_sig, -60.0, 12.0)


def log_p_mag(a, lam):
    """bounded exponential on [0, 1], scale lam."""
    return -a / lam - jnp.log(lam) - jnp.log(-jnp.expm1(-1.0 / lam))


def draw_mag(u, lam):
    return -lam * jnp.log1p(u * jnp.expm1(-1.0 / lam))


def log_p_cos(c, beta):
    return jnp.log1p(beta * c) - math.log(2.0)


def draw_cos(u, beta):
    """inverse CDF of (1 + beta c)/2 on [-1, 1]; stable at beta = 0."""
    return -(2.0 - beta - 4.0 * u) / (1.0 + jnp.sqrt((1.0 - beta) ** 2 + 4.0 * beta * u))


def vec(a, c, phi):
    s = jnp.sqrt(jnp.clip(1.0 - c * c, 0.0, 1.0))
    return jnp.stack([a * s * jnp.cos(phi), a * s * jnp.sin(phi), a * c], -1)


def mag_moments(lam):
    """E[a], E[a^2] of the bounded exponential (numpy)."""
    a = np.linspace(0, 1, 20001); p = np.exp(-a / lam); p /= np.trapezoid(p, a)
    return float(np.trapezoid(a * p, a)), float(np.trapezoid(a * a * p, a))


def calibrate_c9_lam(chi_sig, qa, qb, n=400000, seed=0):
    """lam with isotropic-tilt chi_eff sd = chi_sig for q ~ Beta(qa, qb):
    Var chi_eff = E[a^2]/3 * E[(1 + q^2)/(1 + q)^2]."""
    from scipy.optimize import brentq
    q = np.random.default_rng(seed).beta(qa, qb, n)
    k = float(np.mean((1 + q * q) / (1 + q) ** 2))
    f = lambda lam: math.sqrt(mag_moments(lam)[1] / 3 * k) - chi_sig
    return brentq(f, 1e-3, 50.0)


def _rows(m1, m2, s1, s2, d1, d2, g1=0.0, g2=0.0):
    """[m1, m2, s1(3), s2(3), d1, d2, g1, g2]; g = generation (0 for the analytic channels)."""
    col = lambda v: jnp.broadcast_to(jnp.asarray(v, s1.dtype), m1.shape)[:, None]
    out = jnp.concatenate([m1[:, None], m2[:, None], s1, s2, col(d1), col(d2), col(g1), col(g2)], 1)
    return jnp.where(jnp.isfinite(out), out, jnp.asarray(BENIGN)[None, :])


def _sorted_pair(m_a, m_b, s_a, s_b):
    first = m_a >= m_b
    m1 = jnp.where(first, m_a, m_b); m2 = jnp.where(first, m_b, m_a)
    s1 = jnp.where(first[:, None], s_a, s_b); s2 = jnp.where(first[:, None], s_b, s_a)
    return m1, m2, s1, s2


def _cascade_rows(out, codes_from_gen=None):
    """mergers (N, 12) of the vector path -> spin rows. Columns: m1, m2, a1, a2, g1, g2,
    retain, m_rem, cos t1, cos t2, phi1, phi2 (heavier-first)."""
    mg = out["mergers"]
    s1 = vec(mg[:, 2], mg[:, 8], mg[:, 10]); s2 = vec(mg[:, 3], mg[:, 9], mg[:, 11])
    if codes_from_gen is None:
        d1 = d2 = 0.0
    else:
        d1 = jnp.where(mg[:, 4] <= 1, codes_from_gen, 0.0); d2 = jnp.where(mg[:, 5] <= 1, codes_from_gen, 0.0)
    return _rows(mg[:, 0], mg[:, 1], s1, s2, d1, d2, mg[:, 4], mg[:, 5])


# ---- channel A: power-law natal + vector-path cascade --------------------------
def make_sampler_A_9d(pl, n_seed, pool_index=0):
    """pool_index > 0 gives an independent realisation: natal proposal draws and cascade key
    are folded with the index (pooled estimators, make_combined_9d(pool=P))."""
    M = pl.M
    skey = M.SAMPLER_KEY if pool_index == 0 else jax.random.fold_in(M.SAMPLER_KEY, 104729 + pool_index)
    old_pk = pl.PL_PROP_KEY
    if pool_index:
        pl.PL_PROP_KEY = jax.random.fold_in(old_pk, 104729 + pool_index)
    try:
        if pl.PL_PROP_REF is None:
            m_prop, chi_prop, log_q = M.make_proposal(n_seed)
        else:
            m_prop, chi_prop, log_q = pl._pl_ref_proposal(n_seed)
    finally:
        pl.PL_PROP_KEY = old_pk

    def _cfg(weight_array, kernel_a=M.KERNEL_A, kernel_b=M.KERNEL_B, v_esc=M.V_ESC):
        return M.MCConfig(
            m_min=jnp.asarray(M.M_MIN), m_max=jnp.asarray(pl.M_MAX_PROP),
            natal_spin_loc=jnp.asarray(M.CFG_SPIN_LOC0), natal_spin_scale=jnp.asarray(M.CFG_SPIN_SCALE0),
            kernel_a=jnp.asarray(kernel_a), kernel_b=jnp.asarray(kernel_b),
            v_esc=jnp.asarray(v_esc), n_seed=int(n_seed), depletion_fraction=float(M.F_DEP),
            mu_natal=jnp.asarray(M.CFG_MU0), sigma_natal=jnp.asarray(M.CFG_SIGMA0),
            proposal=lambda _k: (m_prop, chi_prop, log_q), weight_array=weight_array,
            orientation=Isotropic.default(), orientation_key_seed=ORIENT_SEED)

    log_p_cfg = M._natal_log_pdf_jax(m_prop, chi_prop, _cfg(None))

    def sampler_A(alpha, m_max, spin_scale, kernel_a, kernel_b, log_rate, v_esc):
        log_p_target = pl._log_p_mass_pl_cutoff(m_prop, alpha, m_max) + M.log_p_spin(chi_prop, spin_scale)
        out = M.particle_mc_jax_soft(_cfg(jnp.exp(log_p_target - log_p_cfg), kernel_a, kernel_b, v_esc), skey)
        rows = _cascade_rows(out)
        log_w = jnp.log(jnp.maximum(out["w_mergers"] * out["step_active"], 1e-300))
        return rows, log_w - logsumexp(log_w) + log_rate
    return sampler_A


# ---- channel C of B_b: aligned-seed cascade, vMF first generation -------------
def make_sampler_alignedseed_9d(pl, n_seed, exact=None):
    import red_team.backup_particle_mc as bpm
    M = pl.M
    if exact is None:
        m_prop, chi_prop, log_q = M.make_proposal(n_seed)
    else:
        _mu, _sg, _cm, _cs = (float(x) for x in exact)
        k1, k2 = jax.random.split(pl.AS_C_PROP_KEY)
        m_prop = pl._tn_draw(jax.random.uniform(k1, (n_seed,)), _mu, _sg, pl.AS_SEED_LO, pl.AS_SEED_HI)
        chi_prop = pl._tn_draw(jax.random.uniform(k2, (n_seed,)), _cm, _cs, 0.0, 1.0)
        log_q = (pl._tn_logpdf_trunc(m_prop, _mu, _sg, pl.AS_SEED_LO, pl.AS_SEED_HI)
                 + pl._tn_logpdf_trunc(chi_prop, _cm, _cs, 0.0, 1.0))

    def _cfg(weight_array, v_esc=M.V_ESC):
        return M.MCConfig(
            m_min=jnp.asarray(M.M_MIN), m_max=jnp.asarray(pl.M_MAX_PROP),
            natal_spin_loc=jnp.asarray(M.CFG_SPIN_LOC0), natal_spin_scale=jnp.asarray(M.CFG_SPIN_SCALE0),
            kernel_a=jnp.asarray(M.KERNEL_A), kernel_b=jnp.asarray(M.KERNEL_B),
            v_esc=jnp.asarray(v_esc), n_seed=int(n_seed), depletion_fraction=float(pl.AS_F_DEP),
            mu_natal=jnp.asarray(M.CFG_MU0), sigma_natal=jnp.asarray(M.CFG_SIGMA0),
            proposal=lambda _k: (m_prop, chi_prop, log_q), weight_array=weight_array,
            orientation=Isotropic.default(), orientation_key_seed=ORIENT_SEED + 1)

    log_p_cfg = M._natal_log_pdf_jax(m_prop, chi_prop, _cfg(None))

    def sampler(seed_mu, seed_sig, chi_mu, chi_sig, log_R, v_esc=M.V_ESC):
        log_p_target = (pl._tn_logpdf_trunc(m_prop, seed_mu, seed_sig, pl.AS_SEED_LO, pl.AS_SEED_HI)
                        + pl._tn_logpdf_trunc(chi_prop, chi_mu, chi_sig, 0.0, 1.0))
        old = bpm.ORIENT_G1_KAPPA
        bpm.ORIENT_G1_KAPPA = AS_G1_KAPPA          # read at trace time
        try:
            out = M.particle_mc_jax_soft(_cfg(jnp.exp(log_p_target - log_p_cfg), v_esc), M.SAMPLER_KEY)
        finally:
            bpm.ORIENT_G1_KAPPA = old
        rows = _cascade_rows(out, codes_from_gen=2.0)
        log_w = jnp.log(jnp.maximum(out["w_mergers"] * out["step_active"], 1e-300))
        return rows, log_w - logsumexp(log_w) + log_R
    return sampler


# ---- field B: Gaussian masses, component spins (importance weighted) -----------
def _field_spin_draws(key, n, ref):
    k = [jax.random.fold_in(key, i) for i in range(3)]
    a = draw_mag_slope(jax.random.uniform(k[0], (n, 2), minval=1e-12, maxval=1.0), ref["slope_B"])
    c = draw_cos(jax.random.uniform(k[1], (n, 2)), ref["dipole_B"])
    phi = 2 * math.pi * jax.random.uniform(k[2], (n, 2))
    log_q = jnp.sum(log_p_mag_slope(a, ref["slope_B"]) + log_p_cos(c, ref["dipole_B"]), 1)
    return a, c, phi, log_q


def make_channelB_9d(pl, n_b, ref):
    """masses: truncated normal on [FIELD_MLO, FIELD_MHI] drawn at ref, importance weighted to
    (mu_B, sig_B); spins drawn at ref and weighted to (slope_B, dipole_B). These draws feed the
    selection only; the event terms of this channel use event-targeted draws (native9d_targeted)."""
    u_m = jax.random.uniform(jax.random.fold_in(FIELD9_KEY, 0), (n_b, 2))
    m = pl._tn_draw(u_m, ref["mu_B"], ref["sig_B"], FIELD_MLO, FIELD_MHI)
    log_qm = jnp.sum(pl._tn_logpdf_trunc(m, ref["mu_B"], ref["sig_B"], FIELD_MLO, FIELD_MHI), 1)
    a, c, phi, log_qs = _field_spin_draws(jax.random.fold_in(FIELD9_KEY, 1), n_b, ref)
    s_a, s_b = vec(a[:, 0], c[:, 0], phi[:, 0]), vec(a[:, 1], c[:, 1], phi[:, 1])
    m1, m2, s1, s2 = _sorted_pair(m[:, 0], m[:, 1], s_a, s_b)
    rows = _rows(m1, m2, s1, s2, 1.0, 1.0)

    def sampler_B(mu_B, sig_B, slope_B, dipole_B, log_R_B):
        lp = (jnp.sum(pl._tn_logpdf_trunc(m, mu_B, sig_B, FIELD_MLO, FIELD_MHI), 1)
              + jnp.sum(log_p_mag_slope(a, slope_B) + log_p_cos(c, dipole_B), 1))
        lw = lp - log_qm - log_qs
        return rows, lw - logsumexp(lw) + log_R_B
    return sampler_B


def make_channelB_mix_9d(pl, n_b, ref):
    """Bmix: the committed frozen mass proposal and mixture law, plus field spins at ref."""
    import math as _m
    k = pl.BMIX_KEY
    u_m = jax.random.uniform(k, (n_b, 2))
    u_sel = jax.random.uniform(jax.random.fold_in(k, 2), (n_b, 2))
    u_pk = jax.random.uniform(jax.random.fold_in(k, 3), (n_b, 2))
    lo, hi, pmu, psg, pf = pl.BMIX_MLO, pl.BMIX_MHI, pl.BMIX_PROP_MU, pl.BMIX_PROP_SIG, pl.BMIX_PROP_FRAC
    m_lu = lo * (hi / lo) ** u_m
    clo = _jn.cdf((lo - pmu) / psg); chi_ = _jn.cdf((hi - pmu) / psg)
    m_gs = pmu + psg * ndtri(clo + u_pk * (chi_ - clo))
    m_prop = jnp.where(u_sel < pf, m_gs, m_lu)
    q_lu = 1.0 / (m_prop * _m.log(hi / lo))
    q_gs = jnp.exp(_jn.logpdf((m_prop - pmu) / psg)) / psg / (chi_ - clo)
    log_q_m = jnp.log((1.0 - pf) * q_lu + pf * q_gs)
    grid = jnp.linspace(lo, hi, 2001); dg = grid[1] - grid[0]
    a, c, phi, log_qs = _field_spin_draws(jax.random.fold_in(FIELD9_KEY, 2), n_b, ref)
    s_a, s_b = vec(a[:, 0], c[:, 0], phi[:, 0]), vec(a[:, 1], c[:, 1], phi[:, 1])
    m1, m2, s1, s2 = _sorted_pair(m_prop[:, 0], m_prop[:, 1], s_a, s_b)
    rows = _rows(m1, m2, s1, s2, 1.0, 1.0)

    def log_p_mix(m, f_peak, mu, sig, alpha):
        norm_pl = jnp.sum(grid ** (-alpha)) * dg
        log_pl = -alpha * jnp.log(m) - jnp.log(norm_pl)
        log_pk = pl._tn_logpdf_trunc(m, mu, sig, lo, hi)
        return jnp.logaddexp(jnp.log1p(-f_peak) + log_pl, jnp.log(f_peak) + log_pk)

    def sampler(mu_B, sig_B, slope_B, dipole_B, log_R_B, f_peakB, alpha_B):
        lw = (jnp.sum(log_p_mix(m_prop, f_peakB, mu_B, sig_B, alpha_B) - log_q_m, 1)
              + jnp.sum(log_p_mag_slope(a, slope_B) + log_p_cos(c, dipole_B), 1) - log_qs)
        return rows, lw - logsumexp(lw) + log_R_B
    return sampler


# ---- channel C (B_c pl, B_d gauss): fixed magnitude scale, isotropic tilts -----
def c_mass_bounds(pl):
    return (pl.M.M_MIN * 1.2, pl.M_MAX_PROP * 0.99)


def make_channelC_9d(pl, n_c):
    """pl: m1 ~ m^-C_ALPHA on [C_MLO, C_MHI]; gauss: m1 ~ truncnorm(mu_C, sig_C) on c_mass_bounds
    (inverse CDF of frozen uniforms, so positions move smoothly with mu_C, sig_C); m2 = q m1 with
    q ~ Beta(C_QA, C_QB), no clip. Spins: slope C9_SLOPE[kind], isotropic tilts. Feeds the
    selection; event terms use native9d_targeted."""
    s_c = C9_SLOPE[pl.CHANNEL_C]
    if s_c is None:
        raise ValueError("C9_SLOPE not set for channel C kind " + pl.CHANNEL_C)
    u_m = jax.random.uniform(pl.C_KEY, (n_c,))
    q_c = jax.random.beta(jax.random.fold_in(pl.C_KEY, 2), pl.C_QA, pl.C_QB, (n_c,))
    k = [jax.random.fold_in(C9_KEY, i) for i in range(3)]
    a = draw_mag_slope(jax.random.uniform(k[0], (n_c, 2), minval=1e-12, maxval=1.0), s_c)
    c = 2.0 * jax.random.uniform(k[1], (n_c, 2)) - 1.0
    phi = 2 * math.pi * jax.random.uniform(k[2], (n_c, 2))
    s1, s2 = vec(a[:, 0], c[:, 0], phi[:, 0]), vec(a[:, 1], c[:, 1], phi[:, 1])
    lo, hi = c_mass_bounds(pl)

    def sampler_C(mu_C, sig_C, log_R_C):
        if pl.CHANNEL_C == "pl":
            a1 = 1.0 - pl.C_ALPHA
            m1 = (pl.C_MLO ** a1 + u_m * (pl.C_MHI ** a1 - pl.C_MLO ** a1)) ** (1.0 / a1)
        else:
            m1 = pl._tn_draw(u_m, mu_C, sig_C, lo, hi)
        m2 = q_c * m1
        return _rows(m1, m2, s1, s2, 0.0, 0.0), jnp.full((n_c,), log_R_C - math.log(n_c))
    return sampler_C


# ---- combined -------------------------------------------------------------------
def make_combined_9d(pl, n_seed_A, n_b, pool=1):
    """Same keyword interface as two_channel_pl_demo.make_combined_pl, with the field
    spin hyperparameters (lam_B, beta_B) in place of (mu_chiB, sig_chiB)."""
    M = pl.M
    ref = pl.B9_REF
    if ref is None:
        raise ValueError("SPIN9D needs B9_REF (field-B proposal reference)")
    samp_As = [make_sampler_A_9d(pl, n_seed_A, p) for p in range(int(pool))]

    def samp_A(*a):
        """pooled channel A: P independent realisations, each weighted 1/P"""
        outs = [f(*a) for f in samp_As]
        if len(outs) == 1:
            return outs[0]
        return (jnp.concatenate([o[0] for o in outs], 0),
                jnp.concatenate([o[1] for o in outs], 0) - math.log(len(outs)))
    samp_B = make_channelB_mix_9d(pl, n_b, ref) if pl.CHANNEL_B_MIX else make_channelB_9d(pl, n_b, ref)
    samp_C = None
    if pl.CHANNEL_C in ("pl", "gauss"):
        samp_C = make_channelC_9d(pl, pl.N_C)
    elif pl.CHANNEL_C == "alignedseed":
        samp_C = make_sampler_alignedseed_9d(
            pl, pl.N_C, exact=(pl.AS_MU_C, pl.AS_SIG_C, pl.AS_CHIMU_C, pl.AS_CHISIG_C) if pl.AS_C_PROP_EXACT else None)

    def combined(*, alpha_A, m_max_A, spin_chi, mu_B, sig_B, slope_B, dipole_B, log_R_A, log_R_B, v_esc,
                 log_R_C=None, mu_C=None, sig_C=None, f_peakB=None, alpha_B=None):
        sA, lwA = samp_A(alpha_A, m_max_A, spin_chi, M.KERNEL_A, M.KERNEL_B, log_R_A, v_esc)
        if pl.CHANNEL_B_MIX:
            sB, lwB = samp_B(mu_B, sig_B, slope_B, dipole_B, log_R_B, f_peakB, alpha_B)
        else:
            sB, lwB = samp_B(mu_B, sig_B, slope_B, dipole_B, log_R_B)
        S, L = [sA, sB], [lwA, lwB]
        if pl.CHANNEL_C in ("pl", "gauss"):
            sC, lwC = samp_C(mu_C, sig_C, log_R_C); S.append(sC); L.append(lwC)
        elif pl.CHANNEL_C == "alignedseed":
            sC, lwC = samp_C(pl.AS_MU_C, pl.AS_SIG_C, pl.AS_CHIMU_C, pl.AS_CHISIG_C, log_R_C, v_esc)
            S.append(sC); L.append(lwC)
        return jnp.concatenate(S, 0), jnp.concatenate(L, 0)
    sA0, _ = samp_A(2.0, 50.0, 0.1, M.KERNEL_A, M.KERNEL_B, 0.0, M.V_ESC)
    nA = int(sA0.shape[0])
    combined.layout = dict(nA=nA, nB=int(n_b), nC=int(pl.N_C) if samp_C is not None else 0,
                           cascade_C=pl.CHANNEL_C == "alignedseed")
    return combined, nA


def chieff(rows):
    m1, m2 = rows[:, 0], rows[:, 1]
    return (m1 * rows[:, 4] + m2 * rows[:, 7]) / (m1 + m2)


def field_chieff_moments(slope, beta, q):
    """Analytic mean and sd of chi_eff for the field law at mass ratios q (array):
    chi_eff = (a1 c1 + q a2 c2)/(1 + q), components iid."""
    Ea, Ea2 = mag_moments_slope(slope)
    Ec, Ec2 = beta / 3.0, 1.0 / 3.0
    m1x = Ea * Ec; m2x = Ea2 * Ec2
    mean = m1x                                  # (1 + q) m1x / (1 + q)
    w1, w2 = 1 / (1 + q), q / (1 + q)
    second = np.mean((w1 ** 2 + w2 ** 2) * m2x + 2 * w1 * w2 * m1x ** 2)
    return mean, math.sqrt(max(second - mean ** 2, 0.0))


def map_chi_gaussian(mu_chi, sig_chi, mu_B, sig_B, n=200000, seed=0):
    """(lam_B, beta_B) whose field chi_eff mean and sd best match a 4D chi_eff Gaussian
    (mu_chi, sig_chi), for field masses drawn as sorted pairs from N(mu_B, sig_B)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    m = np.clip(mu_B + sig_B * rng.standard_normal((n, 2)), 5.05, 69.3)
    q = m.min(1) / m.max(1)

    def loss(p):
        slope, beta = 15.0 * math.tanh(p[0]) - 3.0, 0.999 * math.tanh(p[1])
        mean, sd = field_chieff_moments(slope, beta, q)
        return (mean - mu_chi) ** 2 + (sd - sig_chi) ** 2
    best = min((minimize(loss, [s0, b0], method="Nelder-Mead",
                         options=dict(xatol=1e-8, fatol=1e-14, maxiter=4000))
                for s0 in (-0.5, 0.0, 0.5) for b0 in (-1.0, 0.0, 1.0)), key=lambda r: r.fun)
    return float(15.0 * math.tanh(best.x[0]) - 3.0), float(0.999 * math.tanh(best.x[1]))
