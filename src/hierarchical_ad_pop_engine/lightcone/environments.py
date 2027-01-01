"""Distribution of environment properties, conditional on formation redshift.

A population is a product of one-dimensional factors, each naming a property of the
:class:`~hierarchical_ad_pop_engine.contracts.EnvBatch`: ``v_esc``, ``n_bh`` or an
entry of ``extras``. All densities are per unit **natural log** of the property, so
``EnvBatch.log_q`` must be a density in the same logs, over the same properties.
Properties derived from the others, such as an escape speed computed from mass and
radius, need no factor.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..contracts import EnvBatch


def get_property(env: EnvBatch, name: str) -> Array:
    if name in ("v_esc", "n_bh"):
        return getattr(env, name)
    if name not in env.extras:
        raise KeyError(f"environment has no property {name!r}; extras: {sorted(env.extras)}")
    return env.extras[name]


class LogNormal(eqx.Module):
    """Normal in ``ln x``, with median ``exp(mu + slope * ln(1 + z_form))``."""

    name: str = eqx.field(static=True)
    mu: Array
    sigma: Array
    slope: Array = 0.0

    def log_prob(self, x: Array, z_form: Array) -> Array:
        u = (jnp.log(x) - self.mu - self.slope * jnp.log1p(z_form)) / self.sigma
        return -0.5 * u**2 - jnp.log(self.sigma) - 0.5 * jnp.log(2.0 * jnp.pi)

    def sample(self, key: Array, z_form: Array) -> Array:
        noise = jax.random.normal(key, jnp.shape(z_form))
        return jnp.exp(self.mu + self.slope * jnp.log1p(z_form) + self.sigma * noise)


class PowerLaw(eqx.Module):
    """``dN/dx`` proportional to ``x**index`` on ``[low, high]``.

    The index may drift as ``index + slope * ln(1 + z_form)``.
    """

    name: str = eqx.field(static=True)
    index: Array
    low: Array
    high: Array
    slope: Array = 0.0

    def _exponent(self, z_form: Array) -> Array:
        # Power of x in the density per ln x, kept off the removable singularity at 0.
        p = self.index + 1.0 + self.slope * jnp.log1p(z_form)
        return jnp.where(jnp.abs(p) < 1e-4, 1e-4, p)

    def log_prob(self, x: Array, z_form: Array) -> Array:
        p = self._exponent(z_form)
        span = jnp.log(self.high / self.low)
        log_norm = jnp.log(jnp.expm1(p * span) / p)
        inside = (x >= self.low) & (x <= self.high)
        return jnp.where(inside, p * jnp.log(x / self.low) - log_norm, -jnp.inf)

    def sample(self, key: Array, z_form: Array) -> Array:
        p = self._exponent(z_form)
        u = jax.random.uniform(key, jnp.shape(z_form))
        return self.low * jnp.exp(
            jnp.log1p(u * jnp.expm1(p * jnp.log(self.high / self.low))) / p
        )


class EnvironmentPopulation(eqx.Module):
    """Product of independent factors. With no factors, every environment in the
    batch is equally common and ``log_q`` is ignored."""

    factors: tuple = ()

    def log_prob(self, env: EnvBatch, env_index: Array, z_form: Array) -> Array:
        """``ln p(env[env_index] | z_form)``, shape of ``z_form``."""
        total = jnp.zeros(jnp.shape(z_form))
        for f in self.factors:
            total = total + f.log_prob(get_property(env, f.name)[env_index], z_form)
        return total

    def sample(self, key: Array, z_form: Array) -> tuple[dict[str, Array], Array]:
        """Draw one value per entry of ``z_form``. Returns properties and ``log_q``.

        To use the draws as a proposal, pass a fixed reference ``z_form`` and wide
        factors, so that the bank covers every population you will compare.
        """
        keys = jax.random.split(key, max(len(self.factors), 1))
        values = {f.name: f.sample(k, z_form) for f, k in zip(self.factors, keys)}
        log_q = sum(
            (f.log_prob(values[f.name], z_form) for f in self.factors),
            jnp.zeros(jnp.shape(z_form)),
        )
        return values, log_q


def star_cluster_batch(
    mass: Array,
    r_half: Array,
    log_q: Array,
    *,
    bh_per_msun: float = 2e-3,
    n_relax: float = 10.0,
    mean_mass: float = 0.6,
    zeta: float = 0.1,
    extras: dict[str, Array] | None = None,
) -> EnvBatch:
    """Environments from cluster mass (Msun) and half-mass radius (pc).

    This is a scaling-relation closure, not a cluster evolution code:

    * ``v_esc = 50 km/s (M/1e5)^(1/3) (rho_h/1e5)^(1/6)`` with ``rho_h`` in Msun/pc^3
      (Antonini & Gieles 2020).
    * The cluster holds ``bh_per_msun * M`` black holes. For a mass-independent
      kernel, half of them have merged away after ``n_relax`` half-mass relaxation
      times. ``n_relax`` is a free calibration, to be fixed against cluster models.
    * ``extras["t_expand"]`` is the time scale in Gyr of Henon expansion,
      ``r_h ~ (1 + t/t_expand)^(2/3)``, with ``t_expand = 2 t_rh / (3 zeta)``.
    """
    rho = 3.0 * mass / (8.0 * jnp.pi * r_half**3)
    v_esc = 50.0 * (mass / 1e5) ** (1 / 3) * (rho / 1e5) ** (1 / 6)
    n_star = mass / mean_mass
    g_newton = 4498.64  # pc^3 / (Msun Gyr^2)
    t_rh = (
        0.138
        * jnp.sqrt(mass * r_half**3 / g_newton)
        / (mean_mass * jnp.log(0.11 * n_star))
    )
    n_bh = bh_per_msun * mass
    return EnvBatch(
        v_esc=v_esc,
        n_bh=n_bh,
        # N(t) = N0 / (1 + rate N0 t / 2) halves at t = 2 / (rate N0).
        log_rate_const=jnp.log(2.0 / (n_bh * n_relax * t_rh)),
        log_q=log_q,
        extras={
            "mass": mass,
            "r_half": r_half,
            "t_rh": t_rh,
            "t_expand": 2.0 * t_rh / (3.0 * zeta),
            **(extras or {}),
        },
    )


#: Kernel exponents that reproduce the remnant shares of CMC clusters, for ``theta``.
CMC_PAIRING = {"kernel_a": 7.0, "kernel_b": 2.0}


def cmc_cluster_batch(
    mass: Array,
    r_half: Array,
    log_q: Array,
    *,
    metallicity: Array | float | None = None,
    bh_per_msun: float = 1.98e-3,
    removal: float = 0.151,
    lost_per_merger: float = 7.12,
    lost_slope: float = -1.02,
    lost_metallicity: float = 0.061,
    inside: float = 0.493,
    inside_speed: float = 200.0,
    inside_power: float = 7.8,
    zeta: float = 0.085,
    extras: dict[str, Array] | None = None,
) -> EnvBatch:
    """Star clusters that also eject black holes unmerged, fitted to CMC clusters.

    The number of black holes falls as ``dN/dt = -removal * N / t_rh(t)``, and one merger
    happens for every ``lost_per_merger * (v_esc / 100 km/s)^lost_slope *
    (metallicity / 2e-4)^lost_metallicity`` black holes removed. A merger happens inside
    the cluster with probability ``1 - (1 - inside) / (1 + (v_esc / inside_speed)^
    inside_power)``.

    The defaults are fitted to public CMC merger lists (doi:10.5281/zenodo.20739155) and
    cover metallicities 0.0002 to 0.025, 2e5 to 1e7 initial stars and escape speeds 21 to
    213 km/s. **Only two models lie above 171 km/s**, and the fit gives 1.5 times too many
    mergers there. Anything faster is an extrapolation: treat these constants as free
    parameters with wide priors. See ``docs/LIGHTCONE.md``.

    Encounter rates do not depend on the pairing kernel, which decides only who meets. Use
    :data:`CMC_PAIRING` to match the remnant shares of CMC. The solver must read
    ``removal_rate``, ``removed_per_merger`` and ``inside``. Supply metallicity either
    directly or in extras (default 0.002). The removal budget is floored at two
    to allow both parents to leave even when no remnants are retained.
    """
    extras = dict(extras or {})
    if "metallicity" in extras:
        if metallicity is not None:
            raise ValueError("supply metallicity only once")
        metallicity = extras.pop("metallicity")
    reserved = {"event_rate", "loss_per_merger", "inside", "removed_per_merger",
                "removal_rate", "mass", "r_half", "t_rh", "t_expand"} & extras.keys()
    if reserved:
        raise ValueError(f"CMC computes these extras internally: {sorted(reserved)}")
    env = star_cluster_batch(
        mass, r_half, log_q, bh_per_msun=bh_per_msun, zeta=zeta, extras=extras
    )
    metallicity = jnp.broadcast_to(
        2e-3 if metallicity is None else metallicity, env.v_esc.shape
    )
    lost = lost_per_merger * (env.v_esc / 100.0) ** lost_slope
    lost = jnp.maximum(lost * (metallicity / 2e-4) ** lost_metallicity, 2.0)
    outside = (1.0 - inside) / (1.0 + (env.v_esc / inside_speed) ** inside_power)
    return EnvBatch(
        v_esc=env.v_esc, n_bh=env.n_bh, log_rate_const=env.log_rate_const, log_q=log_q,
        extras={**env.extras, "metallicity": metallicity, "removed_per_merger": lost,
                "removal_rate": removal / env.extras["t_rh"], "inside": 1.0 - outside},
    )
