"""The `Pseudoscalar_Mediator` model (stock src/Pseudoscalar.cpp): a pseudoscalar a coupled to quarks (g_quark), to
electrons (g_pseudoscalar_electron) and to DM (g_chi), made by proton bremsstrahlung and decaying to chi chi; the
DM scatter elastically off electrons (`signal_channel NCE_electron`).

Stock, and what the port keeps:
- **Production** `Proton_Bremsstrahlung` (stock's `Drell_Yan` is commented out) through the generic `Proton_Brem`:
  d2N(z, pt2) = sigma_pp(s') / sigma_pp(2 m_p E) x brem_split_pseudoscalar(z, pt2, m_a, g_quark) (the proton form
  factor is 1), called with pT in the pT^2 slot by the rate (SimpsonCubature over [zmin, zmax] x [ptmin, ptmax], 100
  x 100) and by the sampler, as stock's Dark_Photon brem. Vnum = rate x POT (the decay's branching is 1).
- **sigma_pp's scale** sppM = (2 m_p + 2.2127)^2. In stock bf45d75 `Proton_Brem` sets it only in
  `set_fit_parameters`, which nothing calls: it is uninitialized, the rate comes out NaN and the burn-in never ends.
  The port uses the value `set_fit_parameters` sets, and is validated against a stock build with that one-line fix
  (branch `stock-sppm-fix`).
- **Decay** a -> chi chi isotropic (TwoBodyDecay); both DM are tested against the detector independently
  (`Two_Body_Decay_Gen`, unlike the Dark_Photon brem's short-circuit). m_a < 2 m_chi (stock: a -> two neutrinos
  with a lifetime, the neutrinos then scattering with the DM's cross section) is refused.
- **Signal** `Elastic_Scatter` on electrons: probability L (cm) x 3.89e-28 x sigma_tot(E) x n_e, sigma_tot the
  integral of dsigma/dE_f over [max(E_min, E2fMin), min(E_max, E2fMax)] (the card's min/max_scatter_energy on the
  electron's total energy); the recoil energy by rejection under max(dsigma(E_f max), dsigma(E_f min)) (dsigma rises
  with E_f, so the bar is its maximum and nothing is clipped); the electron's angle from Theta_from_E2f; the card's
  angle limits on the electron.
"""
from dataclasses import dataclass, fields
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import brem
from .constants import MASS_ELECTRON as me, convGeV2cm2, convmcm, pi

COS_HALF_PI = math.cos(math.pi / 2.0)  # E2fMin is E2f_from_Theta(M_PI / 2): cos 6.1e-17, not 0


def split(z, pt2, ma, g):
    """branchingratios.cpp brem_split_pseudoscalar (mp is MASS_PROTON there)."""
    mp = brem.mp
    H = pt2 + (1 - z) * ma * ma + (z * mp) ** 2
    return g ** 2 * z * (H * H + 2 * H * ma * ma * (z - 1) - 2 * ma * ma * (z - 1) * ((mp * z) ** 2 - ma * ma * (z - 1))) \
        / (16 * (pi * H) ** 2)


def d2N(z, pt2, E, ma, g):
    """Proton_Brem::d2N_proton_brem_to_out with stock's sigma_pp (and the fixed sppM)."""
    return brem.sigmapp(brem._sprime(z, pt2, E, ma)) / brem.sigmapp(2 * brem.mp * E) * split(z, pt2, ma, g)


@dataclass(frozen=True)
class PseudoscalarBrem(brem.ProtonBrem):
    """The card's beam and window with the pseudoscalar's splitting function; m_a is passed at sampling time."""
    g_quark: float = 0.0

    def v_prod_rate(self, kappa_unused, ma):
        if self.zmin > self.zmax:
            return 0.0
        return brem.simpson_cubature(lambda z, pt: np.asarray(d2N(np.asarray(z, float), np.asarray(pt, float),
                                                                  self.beam_energy, ma, self.g_quark)),
                                     self.zmin, self.zmax, 100, self.ptmin, self.ptmax, 100)

    def shape(self, z, pt, ma):
        """d2N without its constant factors (1 / sigma_pp(2 m_p E), g^2), pT in the pT^2 slot as stock."""
        return brem.sigmapp(brem._sprime(z, pt, self.beam_energy, ma)) * split(z, pt, ma, 1.0)


# --- the electron signal (Elastic_Scatter with Pseudoscalar's cross sections) ------------------------------------

@dataclass(frozen=True)
class PseudoscalarElectron:
    m_dm: float
    m_a: float
    g_chi: float
    g_e: float
    e_min: float  # the card's min/max_scatter_energy: the electron's total energy window
    e_max: float
    min_angle: float = 0.0
    max_angle: float = 2.1 * pi


jax.tree_util.register_dataclass(PseudoscalarElectron, data_fields=[f.name for f in fields(PseudoscalarElectron)],
                                 meta_fields=[])


def _is_f32(x):
    return getattr(x, "dtype", None) == jnp.float32


def e2f_from_theta(cos_t, E1, m1, m2):
    """Kinematics.cpp E2f_from_Theta (passed as cos theta): the target's total energy at recoil angle theta. In
    float32 the denominator (E1 + m2)^2 - (E1^2 - m1^2) cos^2 is written as (E1 + m2)^2 sin^2 + (2 E1 m2 + m2^2 +
    m1^2) cos^2: stock's form cancels at cos ~ 1 (E2fMax), ~1 % off at E1 ~ 100 GeV in float32."""
    c2 = cos_t * cos_t
    num = m2 * ((E1 - m1) * (E1 + m1) * c2 + (E1 + m2) ** 2)
    if _is_f32(E1):
        return num / ((E1 + m2) ** 2 * (1 - c2) + (2 * E1 * m2 + m2 * m2 + m1 * m1) * c2)
    return num / ((E1 + m2) ** 2 + (-E1 * E1 + m1 * m1) * c2)


def e2f_max(E1, m1, m2):
    return e2f_from_theta(1.0, E1, m1, m2)


def e2f_min(E1, m1, m2):
    return e2f_from_theta(COS_HALF_PI, E1, m1, m2)


def theta_from_e2f(E2f, E1, m1, m2):
    """Theta_from_E2f: the target's lab angle, acos of cos theta = sqrt((E2f - m2) / (E2f + m2)) (E1 + m2) /
    sqrt(E1^2 - m1^2). In float32 that acos of a number near 1 loses the small angles of energetic electrons (100 %
    off near the window top), so the angle is atan2(sin, cos) with sin^2 = (2 E1 m2 + m2^2 + m1^2) (E2fMax - E2f) /
    ((E2f + m2) (E1^2 - m1^2)) (the same algebra, no cancellation; E2f above E2fMax by rounding gives 0)."""
    m = math if isinstance(E2f, float) else jnp
    x = m.sqrt((E2f - m2) / (E2f + m2)) * (E1 + m2) / m.sqrt(E1 * E1 - m1 * m1)
    if m is jnp and x.dtype == jnp.float32:
        s2 = (2 * E1 * m2 + m2 * m2 + m1 * m1) * (e2f_max(E1, m1, m2) - E2f) / ((E2f + m2) * (E1 - m1) * (E1 + m1))
        return jnp.arctan2(jnp.sqrt(jnp.maximum(s2, 0.0)), x)
    return m.acos(x) if m is math else jnp.arccos(x)


def dsigma(Ei, Ef, mchi, ma, g_chi, g_e):
    """Pseudoscalar::dsigma_dEf_electron."""
    return 1.0 / 8.0 / pi * (g_chi * g_e) ** 2 / (Ei * Ei - mchi * mchi) * me * (Ef - me) ** 2 \
        / (2 * me * me - 2 * me * Ef - ma * ma) ** 2


def sigma_Ef(Ei, Ef, mchi, ma, g_chi, g_e):
    """Pseudoscalar::sigma_Ef_electron: the antiderivative of dsigma in E_f."""
    m = math if isinstance(Ef, float) else jnp
    x = ma ** 2 + 2 * (Ef - me) * me
    return -((g_chi * g_e) ** 2 * (-2 * Ef * me + 2 * me ** 2 + ma ** 4 / x + 2 * ma ** 2 * m.log(x))) \
        / (64. * (Ei ** 2 - mchi ** 2) * me ** 2 * pi)


def _sinh_minus_x(u):
    """sinh(u) - u without the cancellation at small u (series below |u| = 2, to ~1e-10)."""
    u2 = u * u
    series = u * u2 / 6
    acc = 1.0
    for k in (8, 7, 6, 5, 4, 3, 2):
        acc = 1.0 + u2 / ((2 * k) * (2 * k + 1)) * acc
    return jnp.where(jnp.abs(u) < 2, series * acc, jnp.sinh(u) - u)


def _sigma_difference(Ei, hi, lo, mchi, ma, g_chi, g_e):
    """sigma_Ef(hi) - sigma_Ef(lo) for float32. With y = 2 m_e (E_f - m_e) and a = m_a^2 it is (g_chi g_e)^2 / (64
    (Ei^2 - m_chi^2) m_e^2 pi) x the integral of (y / (y + a))^2 dy, which stock's antiderivative gives as a sum of
    terms that cancel to third order when y << a (a heavy mediator: 7 % off in float32) and to first order for narrow
    windows. With t = log1p(y / a) the integrand is 2 a (cosh t - 1) dt, and with m, delta the mean and difference of
    the endpoints' t the integral is 2 a [4 sinh^2(m / 2) sinh(delta / 2) + 2 (sinh(delta / 2) - delta / 2)]: two
    terms of one sign (that of delta; an empty window gives a negative value, as stock's)."""
    a = ma * ma
    y_hi, y_lo = 2 * me * (hi - me), 2 * me * (lo - me)
    t_hi, t_lo = jnp.log1p(y_hi / a), jnp.log1p(y_lo / a)
    delta = jnp.log1p((y_hi - y_lo) / (y_lo + a))
    half = 0.5 * (t_hi + t_lo)
    integral = 2 * a * (4 * jnp.sinh(0.5 * half) ** 2 * jnp.sinh(0.5 * delta) + 2 * _sinh_minus_x(0.5 * delta))
    return (g_chi * g_e) ** 2 * integral / (64. * (Ei ** 2 - mchi ** 2) * me ** 2 * pi)


def scat_max(sc, E):
    return jnp.minimum(sc.e_max, e2f_max(E, sc.m_dm, me))


def scat_min(sc, E):
    return jnp.maximum(sc.e_min, e2f_min(E, sc.m_dm, me))


def sigma_tot(sc, E):
    """Pseudoscalar::sigma_tot_electron (negative when the window is empty: such a DM never scatters)."""
    hi, lo = scat_max(sc, E), scat_min(sc, E)
    if E.dtype == jnp.float32:
        return _sigma_difference(E, hi, lo, sc.m_dm, sc.m_a, sc.g_chi, sc.g_e)
    return sigma_Ef(E, hi, sc.m_dm, sc.m_a, sc.g_chi, sc.g_e) - sigma_Ef(E, lo, sc.m_dm, sc.m_a, sc.g_chi, sc.g_e)


def scatter_probability(sc, E, L, e_density):
    """Elastic_Scatter::probscatter's total: L (m) x 100 x 3.89e-28 x sigma_tot x n_e; stock accepts it only when
    above pMax x u >= 0, so a negative or non-finite value is 0."""
    prob = convmcm * L * convGeV2cm2 * sigma_tot(sc, E) * e_density
    return jnp.where(jnp.isfinite(prob) & (prob > 0), prob, 0.0)


def recoil(sc, key, key_phi, dm, live, max_rounds=10_000):
    """Elastic_Scatter::probscatter(det, DM, recoil) after its accept and scatterevent: (electron, Recoil_DM,
    scattered (live, the window not empty and the angle cuts), done). E_f uniform on [E_f min, E_f max], accepted
    with dsigma / max(dsigma(E_f max), dsigma(E_f min)) > u."""
    from . import rng
    from .kinematics import phi, rotate_y, rotate_z, theta
    E = dm[:, 0]
    k = dm.shape[0]
    hi, lo = scat_max(sc, E), scat_min(sc, E)
    scattered = live & ~(hi < lo)

    def dsig(x):
        return dsigma(E, x, sc.m_dm, sc.m_a, sc.g_chi, sc.g_e)
    bar = jnp.maximum(dsig(hi), dsig(lo))

    def cond(st):
        _, done, r = st
        return jnp.any(~done) & (r < max_rounds)

    def body(st):
        xe, done, r = st
        u = jax.random.uniform(jax.random.fold_in(key, r), (k, 2), dtype=rng.FLOAT)
        x = u[:, 0] * (hi - lo) + lo
        acc = ~done & (dsig(x) / bar > u[:, 1])
        return jnp.where(acc, x, xe), done | acc, r + 1

    xe, done, _ = jax.lax.while_loop(cond, body, (jnp.where(scattered, lo, hi), ~scattered, 0))
    th = theta_from_e2f(xe, E, sc.m_dm, me)
    ph = jax.random.uniform(key_phi, (k,), dtype=rng.FLOAT) * 2 * pi
    pe = jnp.sqrt(xe * xe - me ** 2)
    px, py, pz = pe * jnp.sin(th) * jnp.cos(ph), pe * jnp.sin(th) * jnp.sin(ph), jnp.cos(th) * pe
    e4 = jnp.stack([jnp.sqrt(me * me + px * px + py * py + pz * pz), px, py, pz], axis=-1)
    e4 = rotate_z(rotate_y(e4, theta(dm)), phi(dm))
    e4 = jnp.where(scattered[:, None], e4, 0.0)
    rp = dm[:, 1:] - e4[:, 1:]
    r4 = jnp.concatenate([jnp.sqrt(sc.m_dm ** 2 + rp[:, 0] ** 2 + rp[:, 1] ** 2 + rp[:, 2] ** 2)[:, None], rp], axis=-1)
    ang = theta(e4)
    ok = ((sc.min_angle <= 0) | (ang > sc.min_angle)) & ((sc.max_angle > 2 * pi) | (ang < sc.max_angle))
    return e4, r4, scattered & ok, done


# --- the card ------------------------------------------------------------------------------------------------------

KEYS = ("g_chi", "dark_matter_mass", "dark_mediator_mass", "g_quark", "g_pseudoscalar_electron")


def params(card):
    """Pseudoscalar::Set_Model_Parameters: g_chi, dark_matter_mass, dark_mediator_mass, g_quark,
    g_pseudoscalar_electron required (g_neutrino optional; it matters only for the refused neutrino branch)."""
    missing = [k for k in KEYS if k not in card.keymap]
    if missing:
        raise ValueError(f"Model Pseudoscalar_Mediator is missing required model parameters: {missing}")
    g = {k: card.get(k) for k in KEYS}
    return g["dark_matter_mass"], g["dark_mediator_mass"], g["g_chi"], g["g_quark"], g["g_pseudoscalar_electron"]
