"""DM-electron elastic scattering, `NCE_electron` (stock src/DMscattering.cpp and src/Electron_Scatter.cpp).

Elementwise in jax.numpy; expressions keep the stock operation order so float64 results can be compared at the
1e-12 level (V0). Energies are total electron energies. The scatter-energy window comes from the card's
`min_scatter_energy`/`max_scatter_energy` as total energies: BdNMCSession calls `set_energy_limits`, which
overwrites the `+Me` the Electron_Scatter constructor adds.
"""
from dataclasses import dataclass, fields
import math

import jax
import jax.numpy as jnp

from . import dfloat
from .constants import MASS_ELECTRON as Me, alphaEM, convGeV2cm2, convmcm, pi

COS_HALF_PI = math.cos(pi / 2.0)  # EeTMin uses cos(Pi/2.0) = 6.1e-17, not 0


@dataclass(frozen=True)
class ElectronScatter:
    m_dm: float
    m_v: float
    kappa: float
    alpha_d: float
    e_min: float  # total electron energy window
    e_max: float
    min_angle: float = 0.0
    max_angle: float = 2.1 * pi


# Every field is a traced leaf under jit, so a new mass or coupling does not recompile (goal P2).
jax.tree_util.register_dataclass(ElectronScatter, data_fields=[f.name for f in fields(ElectronScatter)],
                                 meta_fields=[])


def ee_theta(E, cos_t, m):
    """EeTheta: electron energy for scattering angle theta (passed as cos theta). In float32 the denominator (E +
    Me)^2 - (E^2 - m^2) cos^2 is written as (E + Me)^2 sin^2 + (2 E Me + Me^2 + m^2) cos^2: stock's form cancels at
    cos ~ 1 (EeTMax), up to ~1e-3 off in float32 (precision_v0.py)."""
    c2 = cos_t * cos_t
    num = Me * ((E + Me) * (E + Me) + (E * E - m * m) * c2)
    if getattr(E, "dtype", None) == jnp.float32:
        return num / ((E + Me) * (E + Me) * (1 - c2) + (2 * E * Me + Me * Me + m * m) * c2)
    den = (E + Me) * (E + Me) - (E * E - m * m) * c2
    return num / den


def ee_tmax(E, m):
    return ee_theta(E, 1.0, m)


def ee_tmin(E, m):
    return ee_theta(E, COS_HALF_PI, m)


def theta_ee(Ee, E, m):
    """ThetaEe: electron lab angle for recoil energy Ee, acos of cos theta = sqrt((Ee - Me) / (Ee + Me)) (E + Me) /
    sqrt(E^2 - m^2). float64 is stock's acos, not clipped: an argument above 1 (Ee above EeTMax by rounding) is rare
    there, stock writes NaN, and the pipeline fails on it. In float32 that acos of a number near 1 loses the small
    angles of energetic electrons (2 % off, precision_v0.py) and rounding takes the argument above 1 often enough to
    fail most runs, so the angle is atan2(sin, cos) with sin^2 = (2 E Me + Me^2 + m^2) (EeTMax - Ee) / ((Ee + Me)
    (E^2 - m^2)) (the same algebra, no cancellation); Ee above EeTMax by rounding gives the endpoint angle 0."""
    x = jnp.sqrt((Ee - Me) / (Ee + Me)) * (E + Me) / jnp.sqrt(E * E - m * m)
    if x.dtype == jnp.float32:
        s2 = (2 * E * Me + Me * Me + m * m) * (ee_tmax(E, m) - Ee) / ((Ee + Me) * (E - m) * (E + m))
        return jnp.arctan2(jnp.sqrt(jnp.maximum(s2, 0.0)), x)
    return jnp.arccos(x)


def F2(Ee, E, m, mv):
    return -((4 * E * E * Me * Me + 2 * E * Me * mv * mv + mv * mv * m * m) / (2 * Me * (Ee - Me) + mv * mv)
             + (2 * E * Me + m * m) * jnp.log(2 * Me * (Ee - Me) + mv * mv)) / (Me * Me * (E - m) * (E + m))


def sigma2(E, m, mv, kappa, alpha_d, emax, emin):
    if jnp.result_type(E, emax, emin) == jnp.float32:
        diff = _F2_difference(emax, emin, E, m, mv)
    else:
        diff = F2(emax, E, m, mv) - F2(emin, E, m, mv)
    s = pi * kappa * kappa * alphaEM * alpha_d * diff
    return jnp.where(emax < emin, 0.0, s)


def _r_minus_log1p(r):
    """r - log1p(r) without the cancellation at small |r| (series below |r| = 0.5, to ~1e-9)."""
    acc = 0.0
    for k in range(22, -1, -1):
        acc = (-1) ** k / (k + 2) + r * acc
    return jnp.where(jnp.abs(r) < 0.5, r * r * acc, r - jnp.log1p(r))


def _F2_difference(hi, lo, E, m, mv):
    """F2(hi) - F2(lo) for float32. Stock's is a (1/x_lo - 1/x_hi) - B log(x_hi / x_lo) with x = 2 Me (Ee - Me) +
    mv^2, a = 4 E^2 Me^2 + 2 E Me mv^2 + mv^2 m^2, B = A = 2 E Me + m^2, over Me^2 (E^2 - m^2): subtracting the two
    large F2 values cancels at narrow windows, and the two terms cancel when dsigma's numerator is small across the
    window (heavy DM at low E: 9e-5 off at m = 45 MeV, E = 0.5 GeV). With r = (x_hi - x_lo) / x_lo and a / A = X0,
    the x of dsigma's zero, it is A [r (X0 - x_hi) / x_hi + (r - log1p r)], two terms of one sign (that of r), and
    A (X0 - x_hi) = 2 Me num(hi), dsigma's numerator at hi in double-float (_numerator_df)."""
    x_hi, x_lo = 2 * Me * (hi - Me) + mv * mv, 2 * Me * (lo - Me) + mv * mv
    r = 2 * Me * (hi - lo) / x_lo
    A = 2 * E * Me + m * m
    return (2 * Me * _numerator_df(hi, E, m) * r / x_hi + A * _r_minus_log1p(r)) / (Me * Me * (E - m) * (E + m))


def _numerator_df(Ee, E, m):
    """2 E Me (E - Ee + Me) + m^2 (Me - Ee) in double-float (dfloat) for float32 runs. Near the window top its two
    terms, each ~E m^2, cancel to ~E Me^2, so float32's rounding of them is amplified by ~m^2 / Me^2 (1e-3 at
    m = 45 MeV; stock's order already takes E - Ee exactly, and no rewrite avoids it). Me is carried as a pair; E,
    Ee and m are the float32 values the run has."""
    zero = jnp.zeros_like(Ee)
    me = tuple(c.astype(Ee.dtype) for c in dfloat.const(Me))
    t1 = dfloat.mul(dfloat.mul((2 * E + zero, zero), me), dfloat.add(dfloat.two_sum(E + zero, -Ee), me))
    t2 = dfloat.mul(dfloat.two_prod(m + zero, m + zero), dfloat.add(me, (-Ee, zero)))
    return dfloat.value(dfloat.add(t1, t2))


def dsigma_dEe(Ee, E, m, mv, kappa, alpha_d):
    d = 2 * Me * (Ee - Me) + mv * mv
    if getattr(Ee, "dtype", None) == jnp.float32:
        num = _numerator_df(Ee, E, m)
    else:
        num = 2 * E * Me * (-Ee + E + Me) + m * m * (Me - Ee)
    return (4 * pi * kappa * kappa * alphaEM * alpha_d * num
            / (E - m) / (E + m) / (d * d))


def scat_max(sc, E):
    return jnp.minimum(sc.e_max, ee_tmax(E, sc.m_dm))


def scat_min(sc, E):
    return jnp.maximum(sc.e_min, ee_tmin(E, sc.m_dm))


def scatter_probability(sc, E, L, e_density):
    """Electron_Scatter::probscatter `prob`: sigma2 x ENtot x Ldet[cm] x convGeV2cm2; non-finite or < 0 -> 0."""
    lx = L * convmcm
    prob = sigma2(E, sc.m_dm, sc.m_v, sc.kappa, sc.alpha_d, scat_max(sc, E), scat_min(sc, E)) * e_density * lx \
        * convGeV2cm2
    return jnp.where(jnp.isfinite(prob) & (prob >= 0), prob, 0.0)
