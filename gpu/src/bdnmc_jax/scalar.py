"""The `Dark_Scalar` model (stock src/Scalar_Mediator.cpp; widths in src/branchingratios.cpp, namespace Dark_Scalar):
a scalar S with couplings epsilon_q (quarks), epsilon_l (leptons) and epsilon_W (the W, default epsilon_q), made by
proton bremsstrahlung and seen through its decay to a lepton pair inside the detector (`signal_channel
Scalar_Signal_Decay`). No dark matter: the scalar is the particle that reaches the detector.

Stock, and what the port keeps:
- **Production** `production_channel proton_brem` (any production_distribution Model.cpp makes a BeamDistribution
  for: proton_beam, proton_brem, proton_brem_baryonic) through `Generic_Bremsstrahlung`, with
  d2N/dz dpT = (g_SNN epsilon_q)^2 / (8 pi^2) x 2 pT z ((m_p (2 - z))^2 + pT^2) / ((m_p z)^2 + m_S^2 (1 - z) +
  pT^2)^2 x sigma_pp(s'), s' = 2 m_p (E_beam - E_S + m_p), E_S = sqrt(pT^2 + (P_beam z)^2 + m_S^2), and stock's own
  sigma_pp fit (Z + B log^2(s / s0) + C1 (s1 / s)^eta1 - C2 (s1 / s)^eta2, not the Dark_Photon brem's). The rate is
  `SimpsonCubature_adapt` over [zmin, zmax] x [ptmin, ptmax] (100 x 100 half-steps, doubled until two estimates
  agree to 1 %), Vnum = rate / sigma_pp(2 m_p (E_beam + 2 m_p)) x POT (E_beam + 2 m_p, as stock). The scalar takes
  pz = P_beam z, the sampled pT and a uniform phi, rotated to the beam proton (along z: no rotation), and starts at
  (0, 0, 0, 0).
- **Widths** Gamma(S -> l l) for e, mu, tau and Gamma(S -> gamma gamma) (W, lepton and quark loops), lifetime
  hbar / Gamma.
- **Signal** `SignalDecay_2`: a scalar that crosses the detector with total energy E >= min_scatter_energy decays
  inside it with probability |exp(-t2 / (tau gamma)) - exp(-t1 / (tau gamma))| (t1, t2 the entry and exit times,
  gamma = E / m_S), times br_total, the sum of the decay channels' branching ratios. The decay time is drawn from
  the exponential truncated to [t1, t2], the channel with probability BR / br_total, and the decay is isotropic
  (Two_Body_Decay_Gen, no further lifetime). The daughters are written when their path in the detector is > 0
  (they start inside it, so always but for rounding); whether they are is not part of the signal count. The card's
  angle limits and max_scatter_energy are not used.
- **mu mu branching ratio** stock gives the mu+ mu- channel (m_S > 2 m_mu) the branching ratio of e+ e-,
  `S_to_2lepton_width(MASS_ELECTRON) / S_width()` (Scalar_Mediator.cpp:155): kept, so above the dimuon threshold
  br_total = 2 BR(ee) and half the decays are mu mu. `branching(..., stock=False)` gives the widths' own ratios.
Not kept: Generic_Bremsstrahlung's sampler bar starts at d2N(zmin, ptmin) (0 for ptmin = 0) and rises with each
accepted value; the port uses a fixed bar from a grid search x a margin (brem.ProtonBrem.find_fmax), as for the
Dark_Photon brem. In float32 the decay probability and time are formed with expm1 / log1p (stock's difference of
exponentials is all rounding for a long lifetime); float64 keeps stock's probability. The decay time is drawn by
the inverse of the truncated exponential in that stable form in both precisions, clipped to [t1, t2] (stock
redraws a time that rounding puts outside (t1, t2)).
"""
import cmath
from dataclasses import dataclass, fields
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import brem
from .constants import (MASS_BOTTOM, MASS_CHARM, MASS_DOWN, MASS_ELECTRON as me, MASS_MUON as mmu, MASS_PROTON as mp,
                        MASS_STRANGE, MASS_TAU, MASS_TOP, MASS_UP, MASS_W, Vacuum_Expectation_Value as VEV, alphaEM,
                        hbar, pi, speed_of_light)

# Scalar_Mediator.cpp file-scope constants: the sigma_pp fit and the scalar-nucleon coupling
_Z, _B, _C1, _C2 = 35.45, 0.308, 42.53, 33.34
_s0, _s1, _eta1, _eta2 = 5.38 ** 2, 1.0, 0.458, 0.545
g_SNN = 1.2e-3

KEYS = ("dark_scalar_mass", "epsilon_l", "epsilon_q")  # required; epsilon_W defaults to epsilon_q
SIGNAL_CHANNEL = "Scalar_Signal_Decay"
# decay channels in stock's order: (daughter names, daughter mass)
CHANNELS = (("Decay_Electron", "Decay_Positron", me), ("Decay_Muon", "Decay_Antimuon", mmu))
_N_MAX = int(1e9)  # Integrator.cpp


def params(card):
    """Scalar_Mediator::Set_Model_Parameters: (m_S, epsilon_l, epsilon_q, epsilon_W)."""
    missing = [k for k in KEYS if k not in card.keymap]
    if missing:
        raise ValueError(f"Model Dark_Scalar is missing required model parameters: {missing}")
    eq = card.get("epsilon_q")
    return card.get("dark_scalar_mass"), card.get("epsilon_l"), eq, card.get("epsilon_W", eq)


# --- widths (host, float64) ---------------------------------------------------------------------------------------

def betha(m_s, m):
    return math.sqrt(1 - (2 * m / m_s) ** 2)


def s_to_2leptons(eps, m_s, m_l):
    if m_s <= 2 * m_l:
        return 0.0
    return m_s * eps ** 2 * betha(m_s, m_l) ** 3 / (8 * pi) * (m_l / VEV) ** 2


def form_factor(x):
    if x <= 1:
        return complex(math.asin(math.sqrt(x)) ** 2)
    r = math.sqrt(1.0 - 1.0 / x)
    return -1.0 / 4.0 * (math.log((1 + r) / (1 - r)) - 1j * pi) ** 2


def s_to_2photon(eps_l, eps_q, eps_w, m_s):
    x_w = (m_s / (2 * MASS_W)) ** 2
    A_W = -(2 * x_w * x_w + 3 * x_w + 3 * (2 * x_w - 1) * form_factor(x_w)) / x_w ** 2
    A_l = A_q = 0j
    for m in (me, mmu, MASS_TAU):
        x = (m_s / (2 * m)) ** 2
        A_l += 2.0 * (x + (x - 1) * form_factor(x)) / x ** 2
    for m in (MASS_UP, MASS_CHARM, MASS_TOP):
        x = (m_s / (2 * m)) ** 2
        A_q += 3.0 * (2.0 / 3.0) ** 2 * (2.0 * (x + (x - 1.0) * form_factor(x)) / x ** 2)
    for m in (MASS_DOWN, MASS_STRANGE, MASS_BOTTOM):
        x = (m_s / (2.0 * m)) ** 2
        A_q += 3.0 * (1.0 / 3.0) ** 2 * (2.0 * (x + (x - 1) * form_factor(x)) / x ** 2)
    ff = eps_q * A_q + eps_l * A_l + eps_w * A_W
    return m_s ** 3 * (alphaEM / (4.0 * pi)) ** 2 / (16 * pi * VEV * VEV) * abs(ff) ** 2


def s_width(m_s, eps_l, eps_q, eps_w):
    """Scalar_Mediator::S_width."""
    return (s_to_2leptons(eps_l, m_s, me) + s_to_2leptons(eps_l, m_s, mmu) + s_to_2leptons(eps_l, m_s, MASS_TAU)
            + s_to_2photon(eps_l, eps_q, eps_w, m_s))


def branching(m_s, eps_l, eps_q, eps_w, stock=True):
    """The decay channels' branching ratios (ee, mu mu; 0 where closed). stock: the mu mu channel gets ee's
    (Scalar_Mediator.cpp:155)."""
    w = s_width(m_s, eps_l, eps_q, eps_w)
    br_ee = s_to_2leptons(eps_l, m_s, me) / w if m_s > 2 * me else 0.0
    br_mm = 0.0
    if m_s > 2 * mmu:
        br_mm = br_ee if stock else s_to_2leptons(eps_l, m_s, mmu) / w
    return br_ee, br_mm


# --- production (Generic_Bremsstrahlung with Scalar_Mediator::sigma_brem_differential) ----------------------------

def sigma_pp(s):
    m = np if isinstance(s, (float, np.ndarray)) else jnp
    return _Z + _B * m.log(s / _s0) ** 2 + _C1 * (_s1 / s) ** _eta1 - _C2 * (_s1 / s) ** _eta2


def split(z, pt, m_s, eps_q):
    """Scalar_Mediator::differential_splitting_probability (pT itself, not pT^2: its 2 pT is the Jacobian)."""
    num = z * ((mp * (2 - z)) ** 2 + pt * pt)
    den = ((mp * z) ** 2 + m_s * m_s * (1 - z) + pt * pt) ** 2
    return (g_SNN * eps_q) ** 2 / (8 * pi * pi) * (2 * pt) * num / den


def _sprime(z, pt, E, m_s):
    m = np if isinstance(z, (float, np.ndarray)) else jnp
    P = math.sqrt(E * E - mp * mp)
    E_s = m.sqrt(pt * pt + (P * z) ** 2 + m_s * m_s)
    return 2 * mp * (E - E_s + mp)


def d2N(z, pt, E, m_s, eps_q):
    """Scalar_Mediator::sigma_brem_differential (the rate's integrand, before the division by sig_tot)."""
    return split(z, pt, m_s, eps_q) * sigma_pp(_sprime(z, pt, E, m_s))


def sig_tot(E):
    return sigma_pp(2 * mp * (E + 2 * mp))


def simpson_cubature_adapt(f, xmin, xmax, xsteps, ymin, ymax, ysteps, r_accuracy_goal):
    """Integrator.cpp SimpsonCubature_adapt: double both step counts until two estimates agree to the goal."""
    est = brem.simpson_cubature(f, xmin, xmax, xsteps, ymin, ymax, ysteps)
    est2 = est
    while xsteps < _N_MAX and ysteps < _N_MAX:
        xsteps *= 2
        ysteps *= 2
        est2 = brem.simpson_cubature(f, xmin, xmax, xsteps, ymin, ymax, ysteps)
        if abs(est - est2) / (0.5 * (est + est2)) < r_accuracy_goal:
            return est2
        est = est2
    return est2


@dataclass(frozen=True)
class ScalarBrem(brem.ProtonBrem):
    """The card's beam and (z, pT) window with the scalar's splitting; m_S is passed at sampling time. The sampler
    (brem.sample_block) makes the scalar as Generic_Bremsstrahlung::sample_particle does: pz = P_beam z, pT, phi."""
    eps_q: float = 0.0

    def check(self):
        # Scalar_Mediator.cpp:97-100 throws on these
        if self.ptmax < self.ptmin or self.zmax < 0 or self.zmax < self.zmin:
            raise ValueError(f"invalid proton_brem window z [{self.zmin}, {self.zmax}], pT [{self.ptmin}, {self.ptmax}]")

    def v_prod_rate(self, kappa_unused, m_s):
        """Generic_Bremsstrahlung::Prod_Rate / sig_tot: scalars per proton on target."""
        if self.zmin > self.zmax:
            return 0.0
        rate = simpson_cubature_adapt(
            lambda z, pt: d2N(np.asarray(z, float), np.asarray(pt, float), self.beam_energy, m_s, self.eps_q),
            self.zmin, self.zmax, 100, self.ptmin, self.ptmax, 100, 0.01)
        return rate / sig_tot(self.beam_energy)

    def shape(self, z, pt, m_s):
        """d2N without its constant factor (g_SNN epsilon_q)^2 / (8 pi^2)."""
        return split(z, pt, m_s, 1.0) * sigma_pp(_sprime(z, pt, self.beam_energy, m_s))


# --- the signal (SignalDecay_2 with Two_Body_Decay_Gen channels) ----------------------------------------------------

@dataclass(frozen=True)
class ScalarDecay:
    m_s: float
    lifetime: float  # s, hbar / Gamma
    br_ee: float
    br_total: float
    e_min: float  # the card's min_scatter_energy, on the scalar's total energy


jax.tree_util.register_dataclass(ScalarDecay, data_fields=[f.name for f in fields(ScalarDecay)], meta_fields=[])


def build(card):
    m_s, eps_l, eps_q, eps_w = params(card)
    if m_s <= 2 * me:
        raise ValueError("Dark_Scalar with m_S <= 2 m_e: stock has no decay channel (SignalDecay_2 with none)")
    w = s_width(m_s, eps_l, eps_q, eps_w)
    br_ee, br_mm = branching(m_s, eps_l, eps_q, eps_w)
    return ScalarDecay(m_s, hbar / w, br_ee, br_ee + br_mm, card.min_scatter_energy)


def decay_probability(t1, t2, lifetime):
    """SignalDecay.cpp decay_probability: |exp(-t2 / tau) - exp(-t1 / tau)| (tau already boosted). In float32,
    exp(-t1 / tau) (-expm1(-(t2 - t1) / tau)), the same number without the cancellation (t1 <= t2)."""
    if getattr(t1, "dtype", None) == jnp.float32:
        return jnp.exp(-t1 / lifetime) * -jnp.expm1(-(t2 - t1) / lifetime)
    return jnp.abs(jnp.exp(-t2 / lifetime) - jnp.exp(-t1 / lifetime))


def decay_time(t1, t2, lifetime, u):
    """generate_decay_time, -tau log(exp(-t1 / tau) - u (exp(-t1 / tau) - exp(-t2 / tau))), written as
    t1 - tau log1p(u expm1(-(t2 - t1) / tau)) and clipped to [t1, t2]."""
    t = t1 - lifetime * jnp.log1p(u * jnp.expm1(-(t2 - t1) / lifetime))
    return jnp.clip(t, t1, t2)


def times(sc, dm, t_in, t_out):
    """probscatter's (t1, t2, boosted lifetime) of each scalar: |p| x crossing / speed / c, sorted, and tau E / m."""
    E = dm[:, 0]
    a, b = E * t_in / speed_of_light, E * t_out / speed_of_light
    return jnp.minimum(a, b), jnp.maximum(a, b), sc.lifetime * (E / sc.m_s)


def probability(sc, dm, hit, t_in, t_out):
    """The candidate's probability as stock counts it: br_total x the decay probability (SignalDecay_2::get_pMax is
    br_total x pMax), 0 below min_scatter_energy or off the detector."""
    t1, t2, tau = times(sc, dm, t_in, t_out)
    p = sc.br_total * decay_probability(t1, t2, tau)
    return jnp.where(hit & (dm[:, 0] >= sc.e_min) & jnp.isfinite(p), p, 0.0)


def decay(sc, dm, t_in, t_out, u_time, u_chan, u_theta, u_phi):
    """For each scalar: the decay vertex (x, y, z, t; origin (0, 0, 0, 0)), the channel (0 ee, 1 mu mu) and the two
    leptons (Decay_Electron / Decay_Muon first)."""
    from . import decay as decaymod
    t1, t2, tau = times(sc, dm, t_in, t_out)
    t = decay_time(t1, t2, tau, u_time)
    pos = (t * speed_of_light / dm[:, 0])[:, None] * dm[:, 1:]  # speed c x p / |p| = c p / E
    vtx = jnp.concatenate([pos, t[:, None]], axis=-1)
    chan = jnp.where(u_chan * sc.br_total < sc.br_ee, 0, 1).astype(jnp.int32)
    m_l = jnp.where(chan == 0, me, mmu).astype(dm.dtype)
    l1, l2 = decaymod.two_body(dm, sc.m_s, m_l, m_l, u_theta, u_phi)
    return vtx, chan, l1, l2
