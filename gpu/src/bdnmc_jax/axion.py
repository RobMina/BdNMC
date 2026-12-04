"""Axion_Dark_Photon (stock src/Axion_Dark_Photon.cpp): an axion a (m_a) and a dark photon A' (m_A) coupled through
the a gamma A' vertex (`gagpg`, g below); A' -> gamma a is its only width (A_width ignores A' -> e e a).

Production (Prepare_Production_Channel), each with stock's generators:
- **pi0_decay, eta_decay:** meson -> gamma a A' (Three_Body_Decay_Gen with meson_decay_amplitude2, no lifetime; the
  photon is not tested, `d1 = false`). Its branching ratio is stock's 100 x 100 left Riemann sum of the double
  differential width over (m12, cos) divided by the meson width (deterministic, reproduced exactly); Vnum = it x POT
  x meson_per_pi0 x pi0_per_POT. A closed channel (m_a + m_A > the meson mass) has Vnum 0;
- **brem_dp, brem_axion:** the card's parent distribution (here `bmpt`) with the A' (or axion) mass, the particle
  itself the candidate; Vnum = POT x num_per_pot;
- **Reactor_Production:** the same with the A' (DP decay signals only); Vnum = POT.
With Electron_Scatter and A_width > 0 the produced A' decays in flight to gamma a (Two_Body_Decay_Gen, lifetime
hbar / A_width, record_parent false): its detector path ends at the decay point, and the decay's axion is a candidate
too. From a meson the photon is not tested (`d1 = false`) and stock inserts the A' into the event a second time when
the decay's axion reaches the detector (Three_Body_Decay_Gen's unstable-daughter branch: a second A' candidate,
stock behaviour, kept); from brem_dp the photon is written when it hits and the A' is not a candidate.

Signals (Prepare_Signal_Channel):
- **Electron_Scatter:** a e -> A' e (dsigma_a_to_DP, with stock's massless-axion s and flux) and A' e -> a e
  (dsigma_DP_to_a), Two_to_Two_Scatter (idm.TwoToTwo kind "ax"); a scattered A' (Recoil_Dark_Photon) decays to
  gamma a after its lifetime, written when the products reach the detector;
- **DP_gamma_a_Decay, DP_e_ep_a_Decay:** the A' decaying inside the detector (SignalDecay_2, lifetime hbar /
  A_width) to gamma a or, with stock's branching ratio Gamma(e e a) (Riemann sum) / A_width, to e+ e- a.

What the port does differently from stock: fixed sampler bars where stock keeps running maxima (the three-body decays
start at 0 with 1000 burn-in draws). Refused (stock gives zero signal or fails there): brem_dp with a DP decay signal
(stock decays the A' in production, so no A' is left to decay), brem_axion with a DP decay signal, Reactor_Production
with Electron_Scatter, DP_Signal_Decay (no signal channel in stock), a card without gagpg (stock reads it
uninitialised), DP_e_ep_a_Decay below m_a + 2 m_e.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import idm, rng
from .constants import G_ELEC, MASS_ELECTRON as Me, MASS_ETA, MASS_PION_NEUTRAL, alphaEM, hbar, pi, speed_of_light

PION_DECAY_CONSTANT = idm.PION_DECAY_CONSTANT
ELECTRON = "Electron_Scatter"
GAMMA_A = "DP_gamma_a_Decay"
EEA = "DP_e_ep_a_Decay"
DP_DECAYS = (GAMMA_A, EEA)
SIGNALS = (ELECTRON,) + DP_DECAYS
MESONS = {"pi0_decay": ("Pi0", MASS_PION_NEUTRAL, idm.WIDTH_PION_NEUTRAL),
          "eta_decay": ("eta", MASS_ETA, idm.WIDTH_ETA)}
MESON_DISTS = {"pi0_decay": ("pi0_sanfordwang", "bmpt"), "eta_decay": ("k0_sanfordwang", "bpmt_k0")}
BREM = ("brem_dp", "brem_axion")
REACTOR = "Reactor_Production"
RIEMANN_N = 100  # Three_Body_Decay_Gen's branching-ratio grid (n x n)


# --- the card ----------------------------------------------------------------------------------------------------

def params(card):
    """Set_Model_Parameters: (m_a, m_A, epsilon, gagpg, gagg, gagpgp). Stock takes the model when axion_mass is
    given; gagpg is required here (stock reads it uninitialised otherwise); gagg and gagpgp are only printed (0 when
    absent: stock prints them uninitialised)."""
    k = card.keymap
    for key in ("axion_mass", "dark_photon_mass", "gagpg"):
        if key not in k:
            raise ValueError(f"Axion_Dark_Photon requires {key} to be defined")
    return (card.get("axion_mass"), card.get("dark_photon_mass"), card.epsilon, card.get("gagpg"),
            card.get("gagg", 0.0), card.get("gagpgp", 0.0))


# --- widths and amplitudes -----------------------------------------------------------------------------------------

def gamma_a_gamma(ma, mA, g):
    """A_to_a_gamma_width = A_width."""
    if mA < ma:
        return 0.0
    return g ** 2 * (mA * mA - ma * ma) ** 3 / (96 * pi * mA ** 3)


def meson_amp2(m12s, m23s, mmeson, m1, m2, m3, g):
    """meson_decay_amplitude2: meson -> gamma (p1) a (p2, m2) A' (p3, m3); m1 (the photon) unused."""
    return ((g ** 2 * (2 * m12s ** 2 * m23s ** 2 - 2 * m2 ** 2 * (m23s - m3 * mmeson) * (m23s + m3 * mmeson)
                       * (m23s - mmeson ** 2) + (m23s - m3 ** 2) ** 2 * (m23s - mmeson ** 2) ** 2
                       + m2 ** 4 * (m23s ** 2 + mmeson ** 4)
                       + 2 * m12s * m23s * ((m23s - m3 ** 2) * (m23s - mmeson ** 2) - m2 ** 2 * (m23s + mmeson ** 2)))
             * alphaEM ** 2) / (8.0 * PION_DECAY_CONSTANT ** 2 * m23s ** 2 * pi ** 2))


def eea_amp2(m12s, m23s, mA, me, ma, g):
    """A_to_a_elec_pos_amplitude: A' -> e- (p1) e+ (p2) a (p3). Stock's 0 below m_a + 2 m_e is applied by the
    caller (a closed channel)."""
    return ((G_ELEC ** 2 * g ** 2 * (m12s * (m12s ** 2 + 2 * m12s * m23s + 2 * m23s ** 2 - 2 * m12s * ma ** 2
                                             - 2 * m23s * ma ** 2 + ma ** 4 - 2 * (m12s + m23s) * mA ** 2 + mA ** 4)
                                     - 2 * (-(ma ** 2 - mA ** 2) ** 2 + m12s * (2 * m23s + ma ** 2 + mA ** 2)) * me ** 2
                                     + 2 * m12s * me ** 4)) / m12s ** 2)


def riemann_width(amp, m0, m1, m2, m3, n=RIEMANN_N):
    """Three_Body_Decay_Gen's partial width: 8 pi^2 resx resy x the sum of d_decay_width_2 over the left grid m12 =
    m1 + m2 + i resx, cos = -1 + j resy (i, j < n); deterministic, so stock's value to rounding. 0 when closed."""
    if m0 < m1 + m2 + m3:
        return 0.0
    resx = ((m0 - m3) - (m1 + m2)) / n
    resy = 2.0 / n
    m12 = (m1 + m2) + np.arange(n) * resx
    c = -1 + np.arange(n) * resy
    vals = idm.d_width(amp, m12[:, None], c[None, :], m0, m1, m2, m3)
    return float(np.nan_to_num(vals).sum()) * resx * resy * 8 * pi * pi


def axion_dp_amp(s, t, mA, mR, g):
    """Axion_DP_electron_Amp (photon exchange: 1 / t^2)."""
    return -(g * G_ELEC) ** 2 * (mA ** 4 * (2 * mR * mR + t) - 2 * mA * mA * t * (mR * mR + s + t)
                                 + t * (2 * (mR * mR - s) ** 2 + 2 * s * t + t * t)) / 2.0 / t / t


def dsigma_a_to_dp(E1, E4, mA, g):
    """dsigma_a_to_DP: a e -> A' e in the electron's total energy E4, with stock's s = s_lab(E1, 0, m_e) and flux
    1 / (m_e E1)^2 (a massless axion, kept for any m_a)."""
    return dsigma_a_to_dp_t(E1, idm.t_lab(E4, Me, Me), mA, g)


def dsigma_a_to_dp_t(E1, t, mA, g):
    xp = idm._xp(E1)
    mR = Me
    s = idm.s_lab(E1, 0.0, mR)
    val = 2 * Me * 1.0 / 64.0 / pi / (mR * E1) ** 2 * axion_dp_amp(s, t, mA, mR, g)
    if xp is not math:
        return xp.where(s < (mA + mR) ** 2, 0.0, val)
    return 0.0 if s < (mA + mR) ** 2 else val


def dsigma_dp_to_a(E1, E4, mA, g):
    """dsigma_DP_to_a: A' e -> a e (A' spins averaged), s = s_lab(E1, m_A, m_e)."""
    return dsigma_dp_to_a_t(E1, idm.t_lab(E4, Me, Me), mA, g)


def dsigma_dp_to_a_t(E1, t, mA, g):
    xp = idm._xp(E1)
    mR = Me
    s = idm.s_lab(E1, mA, mR)
    val = 2 * mR * 1.0 / 3.0 / 64.0 / pi / s / (E1 * E1 - mA * mA) * axion_dp_amp(s, t, mA, mR, g)
    if xp is not math:
        return xp.where(s < mR * mR, 0.0, val)
    return 0.0 if s < mR * mR else val


def stock_hang_gap(ma, mA, e_min, e_max, kinetic=True, n=2001):
    """The axion energies at which stock's a e -> A' e can hang, as (E1 lo, E1 hi), or None.
    Stock tabulates sigma(E1) from E1 = m_a on a grid and interpolates it linearly, but dsigma_a_to_DP uses a
    massless axion's s: between the massive threshold ((m_A + m_e)^2 - m_e^2 - m_a^2) / 2 m_e and the massless one
    (no m_a^2 term) the recoil window is open while dsigma is 0 everywhere in it. In the grid cell holding the massless
    threshold the interpolated sigma is > 0, so a scatter is accepted and scatterevent's accept loop never ends. It
    cannot happen where the window, cut by min/max_scatter_energy (+ m_e: stock's cut acts on the kinetic energy,
    STOCK_KINETIC_CUT), is closed.
    The port draws nothing there (dsigma 0: the bound is 0 and the row is not accepted). None when m_a is 0 or the
    cut window is closed at every energy of the gap (scanned on n points)."""
    if ma <= 0:
        return None
    e_thr = ((mA + Me) ** 2 - Me ** 2) / (2 * Me)
    e_lo = max(((mA + Me) ** 2 - Me ** 2 - ma ** 2) / (2 * Me), ma)
    off = Me if kinetic else 0.0
    hit = []
    for j in range(n):
        E1 = e_lo + (e_thr - e_lo) * j / (n - 1)
        if E1 >= e_thr or E1 <= ma:
            continue
        lo, hi = idm.e4_window(E1, ma, Me, mA, Me)
        if min(e_max + off, hi) > max(e_min + off, lo):
            hit.append(E1)
    return (min(hit), max(hit)) if hit else None


def dsigma_ax(E1, x, direction, mA, g, in_t=False):
    """Both "ax" channels per row: direction 0 (a -> A') or 1 (A' -> a), x = E4 (in_t False) or t."""
    if in_t:
        a, b = dsigma_a_to_dp_t(E1, x, mA, g), dsigma_dp_to_a_t(E1, x, mA, g)
    else:
        a, b = dsigma_a_to_dp(E1, x, mA, g), dsigma_dp_to_a(E1, x, mA, g)
    if isinstance(direction, (int, np.integer)):
        return a if direction == 0 else b
    return jnp.where(direction == 0, a, b)


# --- the model -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Model:
    ma: float
    mA: float
    eps: float
    g: float
    gagg: float
    gagpgp: float
    width: float  # A_width = Gamma(A' -> gamma a)

    @property
    def tauA(self):
        return hbar / self.width if self.width > 0 else 0.0

    def report(self):
        """Model::Report: m_a m_A epsilon gagg gagpg gagpgp A_width."""
        return (self.ma, self.mA, self.eps, self.gagg, self.g, self.gagpgp, self.width)


def model(ma, mA, eps, g, gagg=0.0, gagpgp=0.0):
    return Model(ma, mA, eps, g, gagg, gagpgp, gamma_a_gamma(ma, mA, g))


def from_card(card):
    return model(*params(card))


def meson_amp(md, m_meson):
    """meson -> gamma a A' |M|^2 as amp(m12s, m23s) (daughters photon, axion, A')."""
    return lambda s12, s23: meson_amp2(s12, s23, m_meson, 0.0, md.ma, md.mA, md.g)


def eea_amp(md):
    return lambda s12, s23: eea_amp2(s12, s23, md.mA, Me, md.ma, md.g)


def meson_br(md, production_channel):
    """Three_Body_Decay_Gen's branching ratio of meson -> gamma a A' (0 when m_a + m_A > the meson mass: stock's
    Vnum 0)."""
    _, m_meson, width = MESONS[production_channel]
    if m_meson < md.ma + md.mA:
        return 0.0
    return riemann_width(meson_amp(md, m_meson), m_meson, 0.0, md.ma, md.mA) / width


def eea_br(md):
    """DP_e_ep_a_Decay's branching ratio: Gamma(A' -> e e a) (Riemann sum) / A_width (stock's 0 below m_a + 2 m_e)."""
    if md.mA < md.ma + 2 * Me or md.width <= 0:
        return 0.0
    return riemann_width(eea_amp(md), md.mA, Me, Me, md.ma) / md.width


# --- production on device ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Production:
    """One production channel's static configuration (pipeline Channel.model): kind "meson", "brem_dp",
    "brem_axion" or "reactor"; masses, coupling, the A' lifetime; whether the A' decays in flight (`chain`), whether
    the decay's photon is tested (brem_dp) and which primary particles are candidates; the meson sampler's bar."""
    kind: str
    m_meson: float
    ma: float
    mA: float
    g: float
    tauA: float
    chain: bool
    photon_tested: bool
    axion_candidate: bool
    dp_candidate: bool
    bar_meson: float


def pr_meson_amp(pr):
    return lambda s12, s23: meson_amp2(s12, s23, pr.m_meson, 0.0, pr.ma, pr.mA, pr.g)


# candidates per trial in stock's list order: the chain's axion, the A' entry the chain's unstable-daughter insert
# adds, the primary axion, the A'
SLOTS = ("chain_axion", "dp_copy", "axion", "dp")
N_SLOTS = len(SLOTS)
assert N_SLOTS == idm.N_SLOTS  # pipeline._batch_accept orders rows by idm.N_SLOTS slots per trial
AXION, DP = 2, 3
STATES = (1, 2, 1, 2)  # 1 axion, 2 A'


def _crossing(L, a, b):
    return jnp.stack([jnp.where(L > 0, a, 0.0), jnp.where(L > 0, b, 0.0)], axis=-1)


def produce(pr, key, par, det):
    """The production chain's GenDM for n parents `par` (the meson, or the brem / reactor particle), all from
    (0, 0, 0, 0). Returns (per-trial particles, sampler info, candidates): N_SLOTS x n candidate rows (slot k x n +
    trial) with the particle, its state (1 axion, 2 A'), origin, detector path and crossings; a slot that is not a
    candidate has path 0."""
    from .decay import two_body
    from .detector import ldet, ldet_decaying
    n = par.shape[0]
    z4 = jnp.zeros((n, 4), par.dtype)
    z3 = jnp.zeros((n, 3), par.dtype)
    zero = jnp.zeros(n, par.dtype)
    info = {}
    if pr.kind == "meson":
        _, ax, dp, inf = idm.three_body(jax.random.fold_in(key, rng.IDM_MESON), par, pr.m_meson, 0.0, pr.ma, pr.mA,
                                        pr_meson_amp(pr), pr.bar_meson)
        info |= {f"meson_{k}": v for k, v in inf.items()}
    elif pr.kind == "brem_axion":
        ax, dp = par, z4
    else:
        ax, dp = z4, par
    La, aa, ba = ldet(det, z3, ax[:, 1:])
    out = {"adp_axion": ax, "adp_axion_crossing": _crossing(La, aa, ba)}
    if pr.chain:
        u = rng.uniform(key, rng.IDM_TIMES, (n, 3))
        dp_end, dec = idm.decay_after(dp, pr.mA, z4, pr.tauA, u[:, 0])
        cg, ca = two_body(dp, pr.mA, 0.0, pr.ma, u[:, 1], u[:, 2])
        Ld, ad, bd = ldet_decaying(det, z3, dp[:, 1:], dec)
        L3, a3, b3 = ldet(det, dp_end[:, :3], ca[:, 1:])
        if pr.photon_tested:
            Lg, ag, bg = ldet(det, dp_end[:, :3], cg[:, 1:])
            out |= {"adp_photon": cg, "adp_photon_crossing": _crossing(Lg, ag, bg)}
        else:
            out |= {"adp_photon": z4, "adp_photon_crossing": jnp.zeros((n, 2), par.dtype)}
        copy = (L3 > 0) & (pr.kind == "meson")
        out["adp_dp_end"] = dp_end
        dm, origin = [ca, dp, ax, dp], [dp_end, z4, z4, z4]
        Ls = [L3, jnp.where(copy, Ld, 0.0), La, Ld]
        cr = [(a3, b3), (ad, bd), (aa, ba), (ad, bd)]
    else:
        Ld, ad, bd = ldet(det, z3, dp[:, 1:])
        out |= {"adp_photon": z4, "adp_photon_crossing": jnp.zeros((n, 2), par.dtype), "adp_dp_end": z4}
        dm, origin = [z4, dp, ax, dp], [z4, z4, z4, z4]
        Ls, cr = [zero, zero, La, Ld], [(zero, zero), (zero, zero), (aa, ba), (ad, bd)]
    if not pr.axion_candidate:
        Ls[AXION] = jnp.zeros_like(La)
    if not pr.dp_candidate:
        Ls[DP] = jnp.zeros_like(Ld)
    cand = {"dm": jnp.concatenate(dm), "origin": jnp.concatenate(origin), "L": jnp.concatenate(Ls),
            "t_in": jnp.concatenate([c[0] for c in cr]), "t_out": jnp.concatenate([c[1] for c in cr]),
            "state": jnp.concatenate([jnp.full(n, s, jnp.int32) for s in STATES])}
    return out, info, cand


# Per-trial fields of an Axion_Dark_Photon candidate row (pipeline._adp_block), for the output: the primary axion
# and its detector crossing (written when it hits under a DP decay signal), the A' decay's photon and its crossing
# (brem_dp: written when it hits), the A' decay point. The candidate's state and origin, and the decay products
# (recoil_*: a scattered A''s gamma a, or the signal decay's products) use idm.IDM_KEYS' fields.
ADP_KEYS = ("adp_axion", "adp_axion_crossing", "adp_photon", "adp_photon_crossing", "adp_dp_end")
# recoil_channel: 0 gamma a (recoil_l1 the photon, recoil_l2 the axion), 1 e e a (l1 e-, l2 e+, recoil_chi1 the
# axion), 2 none
CHANNEL_GAMMA_A, CHANNEL_EEA, CHANNEL_NONE = 0, 1, 2


def output_info(pr, signal):
    """What the event output needs of a channel's production (pipeline._result's channel record)."""
    meson = next((m[0] for m in MESONS.values() if m[1] == pr.m_meson), "") if pr.kind == "meson" else ""
    return {"mode": pr.kind, "meson": meson, "m_meson": pr.m_meson, "ma": pr.ma, "mA": pr.mA,
            "axion_written": "candidate" if pr.axion_candidate else ("hit" if pr.kind == "meson" else "none"),
            "photon_written": bool(pr.chain and pr.photon_tested)}


# --- signals -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Signal:
    """The model's signal for the pipeline: kind "nce" (Electron_Scatter: idm.TwoToTwo tables `tt`, row lengths
    `lens`) or "decay" (DP_gamma_a_Decay, DP_e_ep_a_Decay: SignalDecay_2 with `lifetime`, `br_total` and the e e a
    bar). `tauA` decays a scattered A'."""
    kind: str
    tt: object
    lens: tuple
    name: str
    ma: float
    mA: float
    g: float
    tauA: float
    lifetime: float
    br_total: float
    e_min: float
    bar_eea: float


jax.tree_util.register_dataclass(
    Signal, data_fields=["tt"],
    meta_fields=["kind", "lens", "name", "ma", "mA", "g", "tauA", "lifetime", "br_total", "e_min", "bar_eea"])


# Axion_Dark_Photon's Prepare_Signal_Channel never calls set_kinetic_energy_cut, so its Two_to_Two_Scatter reads an
# uninitialised bool; in the stock build of the references it acts as true in every run (the electron's total energy
# never below min_scatter_energy + m_e, at all 11 points): the energy cuts act on the electron's kinetic energy
# whatever kinetic_energy_cut says. Kept.
STOCK_KINETIC_CUT = True


def build_two_to_two(card, md, ENtot):
    """Prepare_Signal_Channel for Electron_Scatter: a e -> A' e, then A' e -> a e (stock's channel order), each with
    Prepare_Cross_Section's tables (idm._table)."""
    chans = [(1, md.ma, Me, md.mA, ENtot, ("ax", 0)), (2, md.mA, Me, md.ma, ENtot, ("ax", 1))]
    e_max = card.get("max_dm_energy", card.beam_energy)
    res = card.get("dm_energy_resolution", 0.1)
    base = dict(in_state=tuple(c[0] for c in chans), m_in=tuple(c[1] for c in chans),
                m_target=tuple(c[2] for c in chans), m_out=tuple(c[3] for c in chans),
                density=tuple(c[4] for c in chans), kinds=tuple(c[5] for c in chans), e_max=e_max,
                e_lo=card.min_scatter_energy, e_hi=card.max_scatter_energy,
                kinetic_cut=STOCK_KINETIC_CUT, min_angle=card.min_scatter_angle,
                max_angle=card.max_scatter_angle, mA=0.0, alpha_d=0.0, eps=0.0, ax=(md.mA, md.g))
    tt = idm.TwoToTwo(sigma=None, maxima=None, **base)
    tabs = [idm._table(tt, k, res) for k in range(len(chans))]
    n = max(len(t[0]) for t in tabs)
    sigma = np.zeros((len(chans), n + 1))
    maxima = np.zeros((len(chans), n + 1))
    lens = []
    for k, (s, m) in enumerate(tabs):
        sigma[k, :len(s)], maxima[k, :len(m)] = s, m
        lens.append(len(s))
    return idm.TwoToTwo(sigma=jnp.asarray(sigma), maxima=jnp.asarray(maxima), **base), tuple(lens)


def build_signal(card, md):
    """Prepare_Signal_Channel for Electron_Scatter, DP_gamma_a_Decay and DP_e_ep_a_Decay."""
    sig = card.signal_channel
    common = dict(name=sig, ma=md.ma, mA=md.mA, g=md.g, tauA=md.tauA, e_min=card.min_scatter_energy)
    if sig == ELECTRON:
        ENtot = sum(m.electron_number * m.number_density for m in card.materials)
        tt, lens = build_two_to_two(card, md, ENtot)
        return Signal("nce", tt, lens, lifetime=0.0, br_total=0.0, bar_eea=0.0, **common)
    if sig not in DP_DECAYS:
        raise NotImplementedError(f"Axion_Dark_Photon with signal channel {sig}")
    if md.width <= 0:
        raise ValueError("A' -> gamma a is closed (m_A <= m_a): the DP decay signals have no lifetime")
    if sig == GAMMA_A:
        return Signal("decay", None, (), lifetime=hbar / md.width, br_total=1.0, bar_eea=0.0, **common)
    br = eea_br(md)
    if br <= 0:
        raise NotImplementedError("DP_e_ep_a_Decay with m_A < m_a + 2 m_e: stock's Three_Body_Decay_Gen throws")
    bar = idm.find_bar(eea_amp(md), md.mA, Me, Me, md.ma)
    return Signal("decay", None, (), lifetime=hbar / md.width, br_total=br, bar_eea=bar, **common)


def dp_times(sc, dm, t_in, t_out):
    E = dm[:, 0]
    a, b = E * t_in / speed_of_light, E * t_out / speed_of_light
    return jnp.minimum(a, b), jnp.maximum(a, b), sc.lifetime * (E / sc.mA)


def dp_probability(sc, dm, hit, t_in, t_out):
    """SignalDecay_2's probability x br_total (its get_pMax), 0 below min_scatter_energy (total energy)."""
    from .scalar import decay_probability
    t1, t2, tau = dp_times(sc, dm, t_in, t_out)
    p = sc.br_total * decay_probability(t1, t2, tau)
    return jnp.where(hit & (dm[:, 0] >= sc.e_min) & jnp.isfinite(p), p, 0.0)


def dp_decay(sc, key, dm, origin, t_in, t_out, u_time):
    """SignalDecay_2 after the accept: the decay time in [t1, t2] (truncated exponential), the vertex on the A''s
    line from its origin, and the products (tau 0): gamma a (DP_gamma_a_Decay) or e- e+ a (DP_e_ep_a_Decay).
    Returns (vertex, channel, (p1, p2, p3), sampler info); p3 is zero for gamma a."""
    from .decay import two_body
    from .scalar import decay_time
    t1, t2, tau = dp_times(sc, dm, t_in, t_out)
    t = decay_time(t1, t2, tau, u_time)
    pos = origin[:, :3] + (t * speed_of_light / dm[:, 0])[:, None] * dm[:, 1:]
    vtx = jnp.concatenate([pos, (origin[:, 3] + t)[:, None]], axis=-1)
    n = dm.shape[0]
    if sc.name == GAMMA_A:
        u = rng.uniform(key, 0, (n, 2))
        g, a = two_body(dm, sc.mA, 0.0, sc.ma, u[:, 0], u[:, 1])
        return vtx, jnp.full(n, CHANNEL_GAMMA_A, jnp.int32), (g, a, jnp.zeros_like(dm)), {}
    amp = lambda s12, s23: eea_amp2(s12, s23, sc.mA, Me, sc.ma, sc.g)  # noqa: E731
    d = idm.three_body(jax.random.fold_in(key, 1), dm, sc.mA, Me, Me, sc.ma, amp, sc.bar_eea)
    return vtx, jnp.full(n, CHANNEL_EEA, jnp.int32), d[:3], {f"eea_{k}": v for k, v in d[3].items()}


def recoil_decay(sc, key, rec2, vtx, to_dp):
    """A scattered axion's Recoil_Dark_Photon decays to gamma a (Two_to_Two_Scatter's add_decay, record_parent
    false) after its lifetime from the scatter point; output only. Returns (vertex, channel, products)."""
    from .decay import two_body
    n = rec2.shape[0]
    u = rng.uniform(key, 0, (n, 3))
    v, _ = idm.decay_after(rec2, sc.mA, vtx, sc.tauA, u[:, 0])
    g, a = two_body(rec2, sc.mA, 0.0, sc.ma, u[:, 1], u[:, 2])
    return v, jnp.where(to_dp, CHANNEL_GAMMA_A, CHANNEL_NONE).astype(jnp.int32), (g, a, jnp.zeros_like(rec2))


def hits(det, vtx, prods, chan):
    """Each decay product's detector path from the vertex (the third only for e e a): (hit (n, 3), crossings (n, 6))."""
    from .detector import ldet
    hs = [ldet(det, vtx[:, :3], d[:, 1:]) for d in prods]
    live = (chan != CHANNEL_NONE, chan != CHANNEL_NONE, chan == CHANNEL_EEA)
    hit = jnp.stack([(h[0] > 0) & ok for h, ok in zip(hs, live)], axis=-1)
    cross = jnp.stack([jnp.where(hit[:, i], hs[i][k], 0.0) for i in range(3) for k in (1, 2)], axis=-1)
    return hit, cross
