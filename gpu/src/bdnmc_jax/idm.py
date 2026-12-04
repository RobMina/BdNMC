"""Inelastic_Dark_Matter (stock src/Inelastic_Dark_Matter.cpp): two DM states chi_1 (m1) and the heavier chi_2 (m2)
coupled to a dark photon A' (m_A, kinetic mixing epsilon, alpha_D), A' -> chi_1 chi_2 only.

Production (Prepare_Production_Channel), each with stock's generators:
- **pi0_decay, eta_decay, on-shell:** meson -> gamma A' (Two_Body_Decay_Gen, the meson's lifetime hbar / width),
  A' -> chi_1 chi_2 (its lifetime hbar / Gamma_A); both DM tested against the detector, the photon not;
- **pi0_decay, eta_decay, off-shell:** meson -> chi_1 chi_2 gamma (Three_Body_Decay_Gen with meson_decay_amplitude2,
  no lifetime); chi_1 is not tested (`d1 = false`, stock behaviour, kept), chi_2 and the photon are. Stock chooses
  off-shell when the three-body branching ratio exceeds 1.8 x the on-shell one, BR(meson -> gamma A') x BR(A' ->
  chi_1 chi_2); Vnum = the three-body branching ratio x POT x meson_per_pi0 x pi0_per_POT in both modes;
- **V_decay with proton_brem:** the Dark_Photon brem (alpha_D unused), Vnum = rate x POT (no BR(A' -> chi chi)),
  A' -> chi_1 chi_2 with its lifetime.
With an NCE signal and Gamma(chi_2) > 0 the produced chi_2 decays in flight (a General_Decay_Generator of chi_2 ->
l+ l- chi_1, e and mu, chosen by partial width, with its lifetime): its detector path ends at the decay point, and
the chi_1 it makes is a candidate too (it is named Dark_Matter_1). When a decay product reaches the detector, stock
also inserts chi_2 into the event a second time (Three_Body/Two_Body_Decay_Gen's unstable-daughter branch), so a
chi_2 that reaches the detector and whose products do too is two candidates (stock behaviour, kept).

Signals (Prepare_Signal_Channel), all through stock's Two_to_Two_Scatter or SignalDecay_2:
- **NCE_electron / Electron_Scatter:** chi_1 e -> chi_2 e and chi_2 e -> chi_1 e;
- **NCE_nucleon / Nucleon_Scatter:** off protons and neutrons (incoherent) or each material's nucleus (`coherent
  true`), both directions;
- **DM2_Signal_Decay:** chi_2 decaying inside the detector to l+ l- chi_1 (SignalDecay_2).
After an NCE scatter that makes chi_2 (Recoil_Dark_Matter_2), stock decays it (always: its branching ratios sum to
1); its products are written when they reach the detector and change nothing else.

What the port does differently from stock, as for the other models: the samplers use fixed bars where stock keeps
running maxima (the three-body decays start at 0 with 1000 burn-in draws, so their first draws are clipped), and the
three-body widths (Gamma(chi_2 -> l l chi_1), Gamma(meson -> chi_1 chi_2 gamma)) are integrated deterministically
where stock uses plain Monte Carlo (RandomIntegrate2_adapt, stopped when two estimates agree within 1 %: its widths
differ from run to run by 0.1-1 %, around the port's).
"""
from dataclasses import dataclass
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import rng
from .branching import DDMAX, _ddabscissa, _ddweight, _res_int, double_exponential_adapt
from .constants import (G_ELEC, MASS_ELECTRON as Me, MASS_ETA, MASS_MUON as Mmu, MASS_NEUTRON as MN,
                        MASS_PION_NEUTRAL, MASS_PROTON as MP, alphaEM, bretato2gamma, brpi0to2gamma, convGeV2cm2,
                        hbar, pi, speed_of_light)
from .kinematics import lorentz, lorentz_to, phi as phi_of, rotate_y, rotate_z, theta as theta_of
from .nucleon import F1N, F1P, F2N, F2P, coherent_form_factor, coherent_form_factor_f32, golden, mnbrak

WIDTH_PION_NEUTRAL = 7.4692633e-9  # constants.h (GeV)
WIDTH_ETA = 1.31e-6
PION_DECAY_CONSTANT = 0.093
OFF_SHELL_RATIO = 1.8  # Inelastic_Dark_Matter.cpp off_shell_ratio
RRATIO_FILE = Path(__file__).resolve().parents[3] / "data" / "rratio.dat"
NCE_ELECTRON = ("NCE_electron", "Electron_Scatter")
NCE_NUCLEON = ("NCE_nucleon", "Nucleon_Scatter")
DM2_DECAY = "DM2_Signal_Decay"
SIGNALS = NCE_ELECTRON + NCE_NUCLEON + (DM2_DECAY,)
LEPTONS = (Me, Mmu)


def _xp(x):
    """math for Python scalars, numpy for host arrays (the vectorised tables), jax.numpy otherwise."""
    if isinstance(x, (float, int)):
        return math
    return np if isinstance(x, (np.ndarray, np.floating)) else jnp


# --- the card ----------------------------------------------------------------------------------------------------

def params(card):
    """Set_Model_Parameters: (m_A, epsilon, m1, m2, alpha_D), m2 >= m1 (stock swaps them otherwise). Stock requires
    dark_photon_mass, epsilon, alpha_D, and dark_matter_mass or both dark_matter_1_mass and dark_matter_2_mass."""
    k = card.keymap
    for key in ("dark_photon_mass", "epsilon", "alpha_D"):
        if key not in k:
            raise ValueError(f"Inelastic_Dark_Matter requires {key} to be defined")
    if "dark_matter_mass" in k:
        m1 = m2 = card.get("dark_matter_mass")
    elif "dark_matter_1_mass" in k and "dark_matter_2_mass" in k:
        m1, m2 = card.get("dark_matter_1_mass"), card.get("dark_matter_2_mass")
    else:
        raise ValueError("Inelastic_Dark_Matter requires dark_matter_mass or dark_matter_1_mass and "
                         "dark_matter_2_mass to be defined")
    if m2 < m1:
        m1, m2 = m2, m1
    return card.get("dark_photon_mass"), card.get("epsilon"), m1, m2, card.get("alpha_D")


# --- widths (branchingratios.cpp) ----------------------------------------------------------------------------------

def triangle(M, a, b):
    """Kinematics.cpp TriangleFunc (host)."""
    return 1 / (2 * M) * math.sqrt(M ** 4 + a ** 4 + b ** 4 - 2 * (M * a) ** 2 - 2 * (M * b) ** 2 - 2 * (a * b) ** 2)


def gamma_a_to_dm1_dm2(mA, m1, m2, alpha_d):
    """Inelastic_DM::Gamma_A_to_dm1_dm2."""
    if mA < m1 + m2:
        return 0.0
    return (-alpha_d * triangle(mA, m1, m2) / (3 * mA ** 4) * (m1 - m2 - mA) * (m1 - m2 + mA)
            * ((m1 + m2) ** 2 + 2 * mA ** 2))


def gamma_v_to_leptons(mA, eps, ml):
    if mA < 2 * ml:
        return 0.0
    return (eps * G_ELEC) ** 2 * math.sqrt(mA ** 2 - 4 * ml * ml) * (mA * mA + 2 * ml * ml) / (12 * pi * mA * mA)


_RRATIO = None


def rratio(mv):
    """RRATIO: Load_2D_Interpolation of data/rratio.dat (first x, every value, last x; evenly spaced), 0 outside."""
    global _RRATIO
    if _RRATIO is None:
        if not RRATIO_FILE.exists():
            raise FileNotFoundError(f"Inelastic_Dark_Matter needs {RRATIO_FILE} (stock: data/rratio.dat)")
        rows = np.loadtxt(RRATIO_FILE)
        _RRATIO = (float(rows[0, 0]), float(rows[-1, 0]), rows[:, 1].astype(np.float64))
    return interp_host(mv, *_RRATIO)


def interp_host(x, x_min, x_max, y):
    """Linear_Interpolation::Interpolate: n values evenly over [x_min, x_max]; 0 outside."""
    if x < x_min or x > x_max:
        return 0.0
    res = (x_max - x_min) / (len(y) - 1)
    i = (x - x_min) / res
    lo = int(math.floor(i))
    hi_v = y[lo + 1] if lo + 1 < len(y) else 0.0  # stock pushes a trailing 0
    return (lo + 1 - i) * y[lo] + (i - lo) * hi_v


def gamma_v_to_visible(mv, eps):
    """Gamma_V_to_visible: e e + mu mu + hadrons (Gamma_ll(mu) x R, for m_V > m_mu)."""
    had = gamma_v_to_leptons(mv, eps, Mmu) * rratio(mv) if mv > Mmu else 0.0
    return gamma_v_to_leptons(mv, eps, Me) + gamma_v_to_leptons(mv, eps, Mmu) + had


def br_meson_to_v_gamma(m_meson, br2gamma, mv, eps):
    """brpi0toVgamma / bretatoVgamma (m_chi and alpha_D unused)."""
    if mv > m_meson:
        return 0.0
    return 2 * eps ** 2 * (1 - mv * mv / m_meson ** 2) ** 3 * br2gamma


# --- amplitudes (|M|^2, spin-averaged) -----------------------------------------------------------------------------

def meson_amp2(m12s, m23s, m0, m1, m2, m3, mA, wA, alpha_d, eps):
    """meson_decay_amplitude2: meson -> chi_1 (p1) chi_2 (p2) gamma (p3)."""
    return ((4 * (m12s * (m12s ** 2 - m12s * (m2 ** 2 - 2 * m23s) + 2 * m23s * (-m2 ** 2 + m23s))
                  - 2 * (m12s + m2 ** 2) * (m12s - m2 ** 2 + m23s) * m0 ** 2
                  + (m12s + m2 ** 2) * m0 ** 4 + 2 * m1 * m2 * (m12s - m0 ** 2) ** 2
                  - m1 ** 2 * (m12s - m0 ** 2) * (m12s - 2 * m2 ** 2 + 2 * m23s - m0 ** 2)) * alpha_d
             * alphaEM ** 2 * eps ** 2)
            / (PION_DECAY_CONSTANT ** 2 * pi * ((m12s - mA ** 2) ** 2 + mA ** 2 * wA ** 2)))


def dm2_amp2(m12s, m23s, m0, m1, m2, m3, mA, wA, alpha_d, eps):
    """Amplitude2_dm2_to_lepton_lepton_dm1: chi_2 -> l (p1) l (p2) chi_1 (p3), m1 = m2."""
    return ((-64 * (m12s ** 2 + m12s * (2 * m23s - m3 ** 2) + m0 ** 2 * (-m12s - 2 * m23s + 2 * m3 ** 2)
                    + 2 * m0 * m3 * (m12s + 2 * m1 ** 2)
                    + 2 * (m23s ** 2 + m1 ** 4 - m23s * (m3 ** 2 + 2 * m1 ** 2))) * pi ** 2 * alpha_d * alphaEM
             * eps ** 2) / ((m12s - mA ** 2) ** 2 + mA ** 2 * wA ** 2))


# --- three-body phase space (decay.cpp Three_Body_Decay_Space) -----------------------------------------------------

def _e2star(m12s, m1, m2, xp):
    return (m12s - m1 * m1 + m2 * m2) / (2 * xp.sqrt(m12s))


def _e3star(m12s, m0, m3, xp):
    return (m0 * m0 - m12s - m3 * m3) / (2 * xp.sqrt(m12s))


def _sqrt0(x, xp):
    if xp is math:
        return math.sqrt(x) if x >= 0 else math.nan
    if xp is np:
        with np.errstate(invalid="ignore"):
            return np.sqrt(x)
    return xp.sqrt(x)


def cos_to_m23s(m12s, c, m0, m1, m2, m3, xp=np):
    """Cos_Theta_to_m23s: m2^2 + m3^2 + 2 (E2* E3* - p2* p3* cos) in the 12 rest frame. p2*, p3* clamped at 0 (m12
    a rounding above m1 + m2 can put E2* below m2)."""
    e2, e3 = _e2star(m12s, m1, m2, xp), _e3star(m12s, m0, m3, xp)
    p2, p3 = xp.sqrt(xp.maximum(e2 * e2 - m2 * m2, 0.0)), xp.sqrt(xp.maximum(e3 * e3 - m3 * m3, 0.0))
    return m2 * m2 + m3 * m3 + 2 * (e2 * e3 - p2 * p3 * c)


def p1star(m12, m1, m2, xp=np):
    return xp.sqrt((m12 * m12 - (m1 + m2) ** 2) * (m12 * m12 - (m1 - m2) ** 2)) / (2 * m12)


def p3rest(m12, m0, m3, xp=np):
    return xp.sqrt((m0 * m0 - (m12 + m3) ** 2) * (m0 * m0 - (m12 - m3) ** 2)) / (2 * m0)


def d_width(amp, m12, c, m0, m1, m2, m3, xp=np):
    """d_decay_width_2 (PDG 47.20 in m12 and cos): |M|^2 / ((2 pi)^5 16 m0^2) p1* p3, 0 for m12 <= m1 + m2. `amp(m12s,
    m23s)`. Host (numpy) or device (jax.numpy) arrays."""
    above = m12 > m1 + m2
    m = xp.where(above, m12, m1 + m2 + 1.0)  # no sqrt of a negative in the branch that is dropped
    m12s = m * m
    val = amp(m12s, cos_to_m23s(m12s, c, m0, m1, m2, m3, xp)) / ((2 * pi) ** 5 * 16 * m0 * m0) \
        * p1star(m, m1, m2, xp) * p3rest(m, m0, m3, xp)
    return xp.where(above, val, 0.0)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)  # in cos: |M|^2 is a quadratic in m23s, i.e. in cos
_GK = None


def _gk_nodes():
    """Gauss-Kronrod 7-15 nodes and weights on [-1, 1] (Kronrod weights, and the Gauss weights at the odd nodes)."""
    global _GK
    if _GK is None:
        xk = np.array([0.991455371120812639, 0.949107912342758525, 0.864864423359769073, 0.741531185599394440,
                       0.586087235467691130, 0.405845151377397167, 0.207784955007898468, 0.0])
        wk = np.array([0.022935322010529225, 0.063092092629978553, 0.104790010322250184, 0.140653259715525919,
                       0.169004726639267903, 0.190350578064785410, 0.204432940075298892, 0.209482141084727828])
        wg = np.array([0.129484966168869693, 0.279705391489276668, 0.381830050505118945, 0.417959183673469388])
        x = np.concatenate([-xk[:-1], xk[::-1]])
        w = np.concatenate([wk[:-1], wk[::-1]])
        g = np.zeros(15)
        g[[1, 3, 5, 7, 9, 11, 13]] = [wg[0], wg[1], wg[2], wg[3], wg[2], wg[1], wg[0]]
        _GK = (x, w, g)
    return _GK


def adaptive_quad(f, a, b, rtol=1e-10, breaks=(), max_intervals=20000):
    """Adaptive Gauss-Kronrod (7-15) of a vectorised f over [a, b], split first at `breaks` inside (a, b): the
    deterministic integrals the port uses in place of stock's Monte Carlo widths."""
    x, w, g = _gk_nodes()
    pts = sorted({a, b, *[p for p in breaks if a < p < b]})
    todo = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    done = 0.0
    while todo:
        lo = np.array([t[0] for t in todo])
        hi = np.array([t[1] for t in todo])
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        fx = f((mid[:, None] + half[:, None] * x[None, :]).ravel()).reshape(len(todo), 15)
        k = half * (fx @ w)
        gs = half * (fx @ g)
        err = np.abs(k - gs)
        total = done + k.sum()
        ok = err <= rtol * abs(total) / max(len(todo), 1) + 1e-300
        done += k[ok].sum()
        todo = [s for i, t in enumerate(todo) if not ok[i]
                for s in ((t[0], (t[0] + t[1]) / 2), ((t[0] + t[1]) / 2, t[1]))]
        if len(todo) > max_intervals:
            raise RuntimeError("adaptive_quad: too many intervals")
    return float(done)


def integrate_width(amp, m0, m1, m2, m3, breaks=()):
    """integrate_decay_width: 8 pi^2 x the integral of d_width over m12 in [m1 + m2, m0 - m3] and cos in [-1, 1]
    (stock: Monte Carlo to a nominal 1 %; here Gauss-Legendre in cos, exact for |M|^2 quadratic in cos, and adaptive
    Gauss-Kronrod in m12, split at `breaks`, e.g. a resonance)."""
    if m0 < m1 + m2 + m3:
        return 0.0

    def fm(m12):
        vals = d_width(amp, m12[:, None], _GL_X[None, :], m0, m1, m2, m3)
        return np.nan_to_num(vals) @ _GL_W
    return 8 * pi * pi * adaptive_quad(fm, m1 + m2, m0 - m3, breaks=breaks)


def _peak_breaks(mA, wA):
    return tuple(mA + k * wA for k in (-20, -5, -1, 0, 1, 5, 20))


def find_bar(amp, m0, m1, m2, m3, breaks=(), margin=1.02, n12=2001, nc=101):
    """A fixed bar for the (m12, cos) rejection sampler: the grid maximum of d_width x margin (stock: a running
    maximum). The grid includes `breaks` (a resonance's peak); the device sampler counts proposals over the bar."""
    lo, hi = m1 + m2, m0 - m3
    m12 = np.unique(np.concatenate([np.linspace(lo, hi, n12), [b for b in breaks if lo < b < hi]]))
    c = np.linspace(-1, 1, nc)
    vals = np.nan_to_num(d_width(amp, m12[:, None], c[None, :], m0, m1, m2, m3))
    i, j = np.unravel_index(np.argmax(vals), vals.shape)
    # refine around the grid maximum
    m_f = np.linspace(m12[max(i - 1, 0)], m12[min(i + 1, len(m12) - 1)], 201)
    c_f = np.linspace(c[max(j - 1, 0)], c[min(j + 1, nc - 1)], 41)
    best = max(vals.max(), np.nan_to_num(d_width(amp, m_f[:, None], c_f[None, :], m0, m1, m2, m3)).max())
    return float(best * margin)


# --- the model -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Model:
    mA: float
    eps: float
    m1: float
    m2: float
    alpha_d: float
    wA: float  # A_width: Gamma(A' -> chi_1 chi_2) + Gamma_visible
    w_a_dm: float  # Gamma(A' -> chi_1 chi_2)
    w_ll: tuple  # Gamma(chi_2 -> e e chi_1), Gamma(chi_2 -> mu mu chi_1)
    dm2_width: float

    def amp_dm2(self, ml):
        m0, m3 = self.m2, self.m1
        return lambda s12, s23: dm2_amp2(s12, s23, m0, ml, ml, m3, self.mA, self.wA, self.alpha_d, self.eps)


def model(mA, eps, m1, m2, alpha_d):
    """Set_Model_Parameters + Evaluate_Widths."""
    w_a_dm = gamma_a_to_dm1_dm2(mA, m1, m2, alpha_d)
    wA = w_a_dm + gamma_v_to_visible(mA, eps)
    base = Model(mA, eps, m1, m2, alpha_d, wA, w_a_dm, (0.0, 0.0), 0.0)
    w_ll = tuple(integrate_width(base.amp_dm2(ml), m2, ml, ml, m1, breaks=_peak_breaks(mA, wA)) for ml in LEPTONS)
    return Model(mA, eps, m1, m2, alpha_d, wA, w_a_dm, w_ll, w_ll[0] + w_ll[1])


def from_card(card):
    return model(*params(card))


MESONS = {"pi0_decay": ("Pi0", MASS_PION_NEUTRAL, WIDTH_PION_NEUTRAL, brpi0to2gamma),
          "eta_decay": ("eta", MASS_ETA, WIDTH_ETA, bretato2gamma)}


def meson_amp(md, m_meson):
    """meson -> chi_1 chi_2 gamma |M|^2 as amp(m12s, m23s)."""
    return lambda s12, s23: meson_amp2(s12, s23, m_meson, md.m1, md.m2, 0.0, md.mA, md.wA, md.alpha_d, md.eps)


def meson_channel(md, production_channel):
    """(three-body branching ratio Gamma_3 / Gamma_meson, on-shell reference BR, off-shell?) for pi0_decay or
    eta_decay; (0, 0, False) when m1 + m2 >= m_meson (stock: Vnum 0, Do_Nothing_Gen)."""
    _, m_meson, width, br2g = MESONS[production_channel]
    if m_meson < md.m1 + md.m2:
        return 0.0, 0.0, False
    g3 = integrate_width(meson_amp(md, m_meson), m_meson, md.m1, md.m2, 0.0, breaks=_peak_breaks(md.mA, md.wA))
    br3 = g3 / width
    on_shell = br_meson_to_v_gamma(m_meson, br2g, md.mA, md.eps) * md.w_a_dm / md.wA
    return br3, on_shell, br3 > OFF_SHELL_RATIO * on_shell


# --- two-to-two scattering (Kinematics.cpp two_to_two_scattering, Two_to_Two_Scatter) ---------------------------

def s_lab(E1, m1, m2):
    return m2 * m2 + m1 * m1 + 2 * E1 * m2


def t_lab(E4, m2, m4):
    return m2 * m2 + m4 * m4 - 2 * E4 * m2


def _t_ends(E1, m1, m2, m3, m4, xp):
    s = s_lab(E1, m1, m2)
    rs = xp.sqrt(s)
    p1 = xp.sqrt(E1 * E1 - m1 * m1) * m2 / rs
    e3 = (s + m3 * m3 - m4 * m4) / (2 * rs)
    p3 = _sqrt0(e3 * e3 - m3 * m3, xp)
    a = ((m1 * m1 - m3 * m3 - m2 * m2 + m4 * m4) / (2 * rs)) ** 2
    below = s < (m3 + m4) ** 2
    t0 = a - (p1 - p3) ** 2
    t1 = a - (p1 + p3) ** 2
    if xp is not math:
        return xp.where(below, 0.0, t0), xp.where(below, 0.0, t1), e3
    return (0.0, 0.0, e3) if below else (t0, t1, e3)


def e4_from_t(m2, m4, t):
    return (m2 * m2 + m4 * m4 - t) / (2 * m2)


def e4_window(E1, m1, m2, m3, m4, xp=math):
    """(E4min, E4max): E4_from_t(t0), and E4_from_t(t1), or 0 when E3cm < m3."""
    t0, t1, e3 = _t_ends(E1, m1, m2, m3, m4, xp)
    lo = e4_from_t(m2, m4, t0)
    hi = e4_from_t(m2, m4, t1)
    if xp is not math:
        return lo, xp.where(e3 < m3, 0.0, hi)
    return lo, (0.0 if e3 < m3 else hi)


def theta_from_e4(E1, E4, m1, m2, m3, m4):
    """Theta_from_E4 (device): the target recoil's angle to the incoming DM, acos of cos theta = N / (2 |p1| |p4|),
    N = -s - t + m2^2 + m3^2 + 2 E1 E4; 0 when |p1| |p4| = 0. float64 is stock's acos. In float32 that acos of a
    number near 1 puts the forward recoils' angles on a ~0.3 mrad grid, so the angle is atan2(sin, cos) with
    sin^2 = (4 p1^2 p4^2 - N^2) / (4 p1^2 p4^2) = s (r_hi - E4) (E4 - r_lo) / (p1^2 p4^2): 4 p1^2 p4^2 - N^2 is a
    quadratic in E4 with leading coefficient -4 s, r_hi its root at the window's top (t1, the recoil along the DM)
    and r_lo = (4 p1^2 m4^2 + K^2) / (4 s r_hi) the other (the product of the roots), K = m3^2 - m1^2 - m2^2 - m4^2
    - 2 E1 m2 (the same algebra, no cancellation; E4 above r_hi by rounding gives the endpoint angle 0)."""
    # (E - m)(E + m) clamped at 0: E4 = m4 (a target at rest) gives |p4| = 0, not the NaN of a rounded-negative
    # E^2 - m^2 (FMA)
    p1s = jnp.maximum((E1 - m1) * (E1 + m1), 0.0)
    p4s = jnp.maximum((E4 - m4) * (E4 + m4), 0.0)
    bot = 2 * jnp.sqrt(p1s) * jnp.sqrt(p4s)
    safe = jnp.where(bot == 0, 1.0, bot)
    s = s_lab(E1, m1, m2)
    c = (-s - t_lab(E4, m2, m4) + m2 * m2 + m3 * m3 + 2 * E1 * E4) / safe
    if c.dtype == jnp.float32:
        _, t1, _ = _t_ends(E1, m1, m2, m3, m4, jnp)
        r_hi = e4_from_t(m2, m4, t1)
        K = m3 * m3 - m1 * m1 - m2 * m2 - m4 * m4 - 2 * E1 * m2
        r_lo = (4 * p1s * m4 * m4 + K * K) / (4 * s * jnp.where(r_hi > 0, r_hi, 1.0))
        s2 = s * (r_hi - E4) * (E4 - r_lo) / jnp.where(bot == 0, 1.0, p1s * p4s)
        return jnp.where(bot == 0, 0.0, jnp.arctan2(jnp.sqrt(jnp.maximum(s2, 0.0)), c))
    return jnp.where(bot == 0, 0.0, jnp.arccos(c))


def dsigma_e(E1, E4, m_in, m_out, mA, alpha_d, eps):
    """dsigma_dm_e_to_dm_e: chi (m_in) e -> chi (m_out) e, dsigma / dE4 (E4 the electron's total energy)."""
    return dsigma_e_t(E1, t_lab(E4, Me, Me), m_in, m_out, mA, alpha_d, eps)


def dsigma_e_t(E1, t, m_in, m_out, mA, alpha_d, eps):
    """dsigma_e at momentum transfer t (float32: t = -2 m_e T from the electron's kinetic energy T)."""
    mR = Me
    xp = _xp(E1)
    s = s_lab(E1, m_in, mR)
    amp = (1 / (mA ** 2 - t) ** 2 * 32 * pi * pi * alpha_d * alphaEM * eps ** 2
           * (2 * ((m_in * m_out + mR ** 2) ** 2 - (m_in ** 2 + m_out ** 2 + 2 * mR ** 2) * s + s ** 2)
              - ((m_in - m_out) ** 2 - 2 * s) * t + t ** 2))
    val = 2 * mR * 1 / 64.0 / pi / mR ** 2 / (E1 ** 2 - m_in ** 2) * amp
    if xp is not math:
        return xp.where(s < (mR + m_out) ** 2, 0.0, val)
    return 0.0 if s < (mR + m_out) ** 2 else val


def _amp_n(s, t, m_in, m_out, mR, F1, F2, mA, alpha_d, eps):
    """dm_N_to_dm_N_amp."""
    return ((pi ** 2 * (16 * F1 * F2 * mR ** 2 * ((m_in - m_out) ** 2 - t) * ((m_in + m_out) ** 2 + 2 * t)
                        + 32 * F1 ** 2 * mR ** 2 * (2 * ((m_in * m_out + mR ** 2) ** 2
                                                         - (m_in ** 2 + m_out ** 2 + 2 * mR ** 2) * s + s ** 2)
                                                    - ((m_in - m_out) ** 2 - 2 * s) * t + t ** 2)
                        + F2 ** 2 * (-4 * (m_in ** 2 - m_out ** 2) ** 2 * mR ** 2
                                     - (m_in ** 4 - 16 * m_in * m_out * mR ** 2
                                        + 2 * m_in ** 2 * (m_out ** 2 + 2 * mR ** 2 - 2 * s)
                                        + (m_out ** 2 + 2 * mR ** 2 - 2 * s) ** 2) * t
                                     + ((m_in + m_out) ** 2 + 8 * mR ** 2 - 4 * s) * t ** 2))
             * alpha_d * alphaEM * eps ** 2) / (mR ** 2 * (mA ** 2 - t) ** 2))


def dsigma_n(E1, E4, m_in, m_out, mR, neutron, mA, alpha_d, eps):
    """dsigma_dm_N_to_dm_N: off a proton (neutron False) or a neutron, E4 the nucleon's total energy."""
    return dsigma_n_t(E1, t_lab(E4, mR, mR), m_in, m_out, mR, neutron, mA, alpha_d, eps)


def dsigma_n_t(E1, t, m_in, m_out, mR, neutron, mA, alpha_d, eps):
    """dsigma_n at momentum transfer t (float32: t = -2 mR T)."""
    xp = _xp(E1)
    s = s_lab(E1, m_in, mR)
    if isinstance(neutron, (bool, np.bool_)):
        F1, F2 = (F1N(-t), F2N(-t)) if neutron else (F1P(-t), F2P(-t))
    else:  # per row (device): both, selected
        F1, F2 = xp.where(neutron, F1N(-t), F1P(-t)), xp.where(neutron, F2N(-t), F2P(-t))
    val = 2 * mR * 1 / 64.0 / pi / mR ** 2 / (E1 ** 2 - m_in ** 2) * _amp_n(s, t, m_in, m_out, mR, F1, F2, mA,
                                                                             alpha_d, eps)
    if xp is not math:
        return xp.where(s < (mR + m_out) ** 2, 0.0, val)
    return 0.0 if s < (mR + m_out) ** 2 else val


def dsigma_coherent(E1, E4, m_in, m_out, A, Z, mass, mA, alpha_d, eps):
    """coherent_dsigma_dm_p_to_dm_p: Z^2 F_Helm(sqrt(-t_atom))^2 x the proton cross section at the proton energy m_p
    + T (T the atom's kinetic energy E4 - mass): stock applies the nucleon form factors as well (kept)."""
    xp = _xp(E1)
    t_full = t_lab(E4, mass, mass)
    E3 = mass + E1 - E4
    E4p = MP + E1 - E3
    q = _sqrt0(-t_full, xp)
    return Z ** 2 * coherent_form_factor(q, A) ** 2 * dsigma_n(E1, E4p, m_in, m_out, MP, False, mA, alpha_d, eps)


def dsigma_coherent_T(E1, T, m_in, m_out, A, Z, mass, mA, alpha_d, eps):
    """dsigma_coherent in the atom's kinetic energy T (device, float32): t_atom = -2 mass T, and the proton's
    t = -2 m_p T (its energy m_p + T)."""
    q = jnp.sqrt(jnp.maximum(2 * mass * T, 0.0))
    return Z ** 2 * coherent_form_factor_f32(q, A) ** 2 * dsigma_n_t(E1, -2 * MP * T, m_in, m_out, MP, False, mA,
                                                                 alpha_d, eps)


def theta_from_t4(E1, T, m1, M, m3, T_hi):
    """theta_from_e4's float32 form in the target's kinetic energy T (target and recoil mass M; no E4 - M anywhere):
    N = m3^2 - m1^2 + 2 T (E1 + M), |p4|^2 = T (T + 2 M), and sin^2 = s (T_hi - T) (T - T') / (p1^2 p4^2), T_hi the
    kinematic top (the recoil along the DM) and T' = (m3^2 - m1^2)^2 / (4 s T_hi) the quadratic's other root."""
    p1s = jnp.maximum((E1 - m1) * (E1 + m1), 0.0)
    p4s = jnp.maximum(T * (T + 2 * M), 0.0)
    bot = 2 * jnp.sqrt(p1s) * jnp.sqrt(p4s)
    safe = jnp.where(bot == 0, 1.0, bot)
    D = m3 * m3 - m1 * m1
    c = (D + 2 * T * (E1 + M)) / safe
    s = s_lab(E1, m1, M)
    Tp = D * D / (4 * s * jnp.where(T_hi > 0, T_hi, 1.0))
    s2 = s * (T_hi - T) * (T - Tp) / jnp.where(bot == 0, 1.0, p1s * p4s)
    return jnp.where(bot == 0, 0.0, jnp.arctan2(jnp.sqrt(jnp.maximum(s2, 0.0)), c))


@dataclass(frozen=True)
class TwoToTwo:
    """Two_to_Two_Scatter's channels, built with Build_Channel. Per channel k: the incoming state (1 or 2), the masses
    (m_in, target m2 = recoil m4, outgoing DM m3), the number density, the dsigma kind (static) and its tables:
    sigma_tot and the dsigma maximum at E = m_in + (j + 1) res, j = 0, 1, ... while <= E_max, which Linear_Interpolation
    spreads evenly over [m_in, E_max] (stock's stretch, kept). Energy limits act on the target recoil's total
    energy, or its kinetic energy with kinetic_energy_cut."""
    in_state: tuple
    m_in: tuple
    m_target: tuple
    m_out: tuple
    density: tuple
    kinds: tuple  # ("e",), ("p",), ("n",), ("coh", A, Z)
    e_max: float
    sigma: object  # (K, n) device array
    maxima: object
    e_lo: float
    e_hi: float
    kinetic_cut: bool
    min_angle: float
    max_angle: float
    mA: float
    alpha_d: float
    eps: float
    # Axion_Dark_Photon's Electron_Scatter (kinds ("ax", 0) a -> A', ("ax", 1) A' -> a): (m_A', gagpg); mA is then 0
    # (photon exchange: the scatter sampler's propagator 1 / t^2)
    ax: tuple = ()

    def window(self, k, E, xp=math):
        """scatmin, scatmax of channel k at incoming energy E."""
        m4 = self.m_target[k]
        lo, hi = e4_window(E, self.m_in[k], self.m_target[k], self.m_out[k], m4, xp)
        add = m4 if self.kinetic_cut else 0.0
        if xp is not math:
            return xp.maximum(self.e_lo + add, lo), xp.minimum(self.e_hi + add, hi)
        return max(self.e_lo + add, lo), min(self.e_hi + add, hi)

    def dsigma_rows(self, chan, E1, E4):
        """dsigma of each row's channel `chan` (device): one evaluation with the rows' gathered masses (and A, Z,
        neutron) when the channels share a dsigma family (they do for every signal channel), else per channel."""
        fams = {k[0] if k[0] in ("e", "coh", "ax") else "n" for k in self.kinds}
        a = (self.mA, self.alpha_d, self.eps)
        if len(fams) != 1:
            ds = jnp.zeros_like(E1)
            for k in range(len(self.kinds)):
                ds = jnp.where(chan == k, self.dsigma(k, E1, E4), ds)
            return ds
        sel = lambda vals: jnp.asarray(vals, E1.dtype)[chan]  # noqa: E731
        m_in, m_out, mt = sel(self.m_in), sel(self.m_out), sel(self.m_target)
        fam = fams.pop()
        if fam == "ax":
            from .axion import dsigma_ax
            return dsigma_ax(E1, E4, jnp.asarray([k[1] for k in self.kinds])[chan], *self.ax)
        if fam == "e":
            return dsigma_e(E1, E4, m_in, m_out, *a)
        if fam == "n":
            neutron = jnp.asarray([k[0] == "n" for k in self.kinds])[chan]
            return dsigma_n(E1, E4, m_in, m_out, mt, neutron, *a)
        return dsigma_coherent(E1, E4, m_in, m_out, sel([k[1] for k in self.kinds]), sel([k[2] for k in self.kinds]),
                               mt, *a)

    def window_T(self, k, E):
        """window in the target's kinetic energy T (device, float32): T = -t / (2 m4) at the t ends, the energy cuts
        on T (kinetic_energy_cut) or on m4 + T; also the kinematic top (theta_from_t4's T_hi). (lo, hi, T_hi)."""
        m4 = self.m_target[k]
        t0, t1, e3 = _t_ends(E, self.m_in[k], m4, self.m_out[k], m4, jnp)
        top = jnp.where(e3 < self.m_out[k], -1.0, -t1 / (2 * m4))  # closed: below any lo, as e4_window's 0
        lo = -t0 / (2 * m4)
        add = 0.0 if self.kinetic_cut else -m4
        return jnp.maximum(self.e_lo + add, lo), jnp.minimum(self.e_hi + add, top), top

    def dsigma_rows_T(self, chan, E1, T):
        """dsigma_rows in the target's kinetic energy T (device, float32): t = -2 m4 T."""
        fams = {k[0] if k[0] in ("e", "coh", "ax") else "n" for k in self.kinds}
        a = (self.mA, self.alpha_d, self.eps)
        sel = lambda vals: jnp.asarray(vals, E1.dtype)[chan]  # noqa: E731
        m_in, m_out, mt = sel(self.m_in), sel(self.m_out), sel(self.m_target)
        if len(fams) != 1:
            raise NotImplementedError("channels of several dsigma families")
        fam = fams.pop()
        if fam == "ax":
            from .axion import dsigma_ax
            return dsigma_ax(E1, -2 * mt * T, jnp.asarray([k[1] for k in self.kinds])[chan], *self.ax, in_t=True)
        if fam == "e":
            return dsigma_e_t(E1, -2 * mt * T, m_in, m_out, *a)
        if fam == "n":
            neutron = jnp.asarray([k[0] == "n" for k in self.kinds])[chan]
            return dsigma_n_t(E1, -2 * mt * T, m_in, m_out, mt, neutron, *a)
        return dsigma_coherent_T(E1, T, m_in, m_out, sel([k[1] for k in self.kinds]), sel([k[2] for k in self.kinds]),
                                 mt, *a)

    def dsigma(self, k, E1, E4):
        kind = self.kinds[k]
        a = (self.mA, self.alpha_d, self.eps)
        if kind[0] == "ax":
            from .axion import dsigma_ax
            return dsigma_ax(E1, E4, kind[1], *self.ax)
        if kind[0] == "e":
            return dsigma_e(E1, E4, self.m_in[k], self.m_out[k], *a)
        if kind[0] in ("p", "n"):
            return dsigma_n(E1, E4, self.m_in[k], self.m_out[k], self.m_target[k], kind[0] == "n", *a)
        return dsigma_coherent(E1, E4, self.m_in[k], self.m_out[k], kind[1], kind[2], self.m_target[k], *a)


jax.tree_util.register_dataclass(
    TwoToTwo, data_fields=["sigma", "maxima"],
    meta_fields=["in_state", "m_in", "m_target", "m_out", "density", "kinds", "e_max", "e_lo", "e_hi", "kinetic_cut",
                 "min_angle", "max_angle", "mA", "alpha_d", "eps", "ax"])


def _grid(m_in, e_max, res):
    """Prepare_Cross_Section's loop: iter = m_in + res, then iter += res while iter <= e_max."""
    out, x = [], m_in + res
    while x <= e_max:
        out.append(x)
        x += res
    return out


def _de_vec(f, lo, hi, N, h, k0=0, step=1):
    """branching._de for many integrals at once: `f(x)` maps an (n, K) array of abscissas to values, row i on
    [lo_i, hi_i]; the nodes and weights are the scalar code's, summed in its order (node by node)."""
    ks = []
    for k in range(k0, int(N) + 1 if step == 1 else int(N), step):
        a = _ddabscissa(k, h)
        if a >= 1:
            break
        ks.append((a, _ddweight(k, h)))
    if not ks:
        return np.zeros(len(lo))
    a = np.array([x[0] for x in ks])
    w = np.array([x[1] for x in ks])
    lo_, hi_ = lo[:, None], hi[:, None]
    with np.errstate(all="ignore"):
        v = f(_res_int(-a[None, :], lo_, hi_)) + 0.0
        v2 = f(_res_int(a[None, :], lo_, hi_)) + 0.0
    v, v2 = np.where(np.isnan(v), 0.0, v), np.where(np.isnan(v2), 0.0, v2)  # func_check
    total = np.zeros(len(lo))
    for j in range(len(ks)):
        total = total + w[j] * (v[:, j] + v2[:, j])
    return total / (2.0 / (hi - lo))


def double_exponential_adapt_vec(f, lo, hi, N, h, precision):
    """branching.double_exponential_adapt for many integrals (rows of `lo`, `hi`; `f(rows, x)` the integrand of
    those rows at an (len(rows), K) array): each row takes the scalar code's steps (Nout, hdub, stop)."""
    n = len(lo)
    out = np.zeros(n)
    act = np.flatnonzero(lo < hi)
    if not len(act):
        return out
    dd0 = _de_vec(lambda x: f(act, x), lo[act], hi[act], N, h)
    Ns, hs = np.full(len(act), float(N)), np.full(len(act), float(h))
    todo = np.ones(len(act), bool)
    for _ in range(DDMAX):
        if not todo.any():
            break
        for Nv, hv in sorted({(a, b) for a, b in zip(Ns[todo], hs[todo])}):
            g = np.flatnonzero(todo & (Ns == Nv) & (hs == hv))
            rows = act[g]
            dd1 = dd0[g] + _de_vec(lambda x: f(rows, x), lo[rows], hi[rows], Nv * 2.0, hv, k0=int(Nv) + 1)
            c1 = np.abs(dd0[g] - dd1) > np.abs(dd0[g] * precision)
            dd0[g[c1]] = dd1[c1]
            Ns[g[c1]] *= 2.0
            g2 = g[~c1]
            if len(g2):
                rows2 = act[g2]
                dd2 = 0.5 * dd0[g2] + _de_vec(lambda x: f(rows2, x), lo[rows2], hi[rows2], 2 * Nv, hv / 2.0, k0=1,
                                              step=2)
                c2 = np.abs(dd0[g2] - dd2) > np.abs(dd0[g2] * precision)
                dd0[g2[c2]] = dd2[c2]
                hs[g2[c2]] *= 0.5
                Ns[g2[c2]] *= 2.0
                todo[g2[~c2]] = False
    if todo.any():
        raise RuntimeError("double_exponential_adapt reached DDMAX without converging (stock only warns)")
    out[act] = dd0
    return out


def _table(tt, k, res):
    """Prepare_Cross_Section for channel k: sigma_tot (DoubleExponential_adapt 200, 0.1, 1e-4, all grid energies
    at once) and the maximum of dsigma (mnbrak from (E_r_min, midpoint), then golden 1e-10, 1e-20, on -dsigma
    limited to the window)."""
    grid = _grid(tt.m_in[k], tt.e_max, res)
    if len(grid) < 2:
        raise ValueError(f"Two_to_Two_Scatter: fewer than two DM energies up to {tt.e_max:g} at resolution {res:g}")
    E = np.array(grid)
    win = np.array([tt.window(k, x) for x in grid]).reshape(len(grid), 2)
    lo, hi = win[:, 0], win[:, 1]
    open_ = lo < hi
    sig = double_exponential_adapt_vec(lambda rows, x: tt.dsigma(k, E[rows][:, None], x),
                                       np.where(open_, lo, 0.0), np.where(open_, hi, 0.0), 200, 0.1, 1e-4)
    mx = np.zeros(len(grid))
    for j in np.flatnonzero(open_):
        Ej, a0, b0 = grid[j], lo[j], hi[j]

        def flim(x, Ej=Ej, a0=a0, b0=b0):
            return 0.0 if (x < a0 or x > b0) else -1.0 * tt.dsigma(k, Ej, x)
        a, b, c = mnbrak(a0, (a0 + b0) / 2.0, flim)
        mx[j] = -1.0 * golden(a, b, c, flim, 1e-10, 1e-20)
    return sig, mx


def _table_scalar(tt, k, res):
    """_table one energy at a time with the scalar integrator (the reference of the vectorised one, for tests)."""
    grid = _grid(tt.m_in[k], tt.e_max, res)
    sig = np.zeros(len(grid))
    for j, E in enumerate(grid):
        lo, hi = tt.window(k, E)
        if lo < hi:
            sig[j] = double_exponential_adapt(lambda x, E=E: tt.dsigma(k, E, x), lo, hi, 200, 0.1, 1e-4)
    return sig


def build_two_to_two(card, md, det_densities):
    """Prepare_Signal_Channel for NCE_electron / NCE_nucleon: the channels in stock's order and their tables.
    `det_densities`: dict with ENtot, PNtot, NNtot and the coherent per-material (mass, A, Z, density) list."""
    sig = card.signal_channel
    m1, m2 = md.m1, md.m2
    if sig in NCE_ELECTRON:
        chans = [(1, m1, Me, m2, det_densities["ENtot"], ("e",)), (2, m2, Me, m1, det_densities["ENtot"], ("e",))]
    elif card.keymap.get("coherent") == "true":
        chans = []
        for mass, A, Z, dens in det_densities["materials"]:
            chans += [(1, m1, mass, m2, dens, ("coh", A, Z)), (2, m2, mass, m1, dens, ("coh", A, Z))]
    else:
        P, N = det_densities["PNtot"], det_densities["NNtot"]
        chans = [(1, m1, MP, m2, P, ("p",)), (2, m2, MP, m1, P, ("p",)), (1, m1, MN, m2, N, ("n",)),
                 (2, m2, MN, m1, N, ("n",))]
    e_max = card.get("max_dm_energy", card.beam_energy)
    res = card.get("dm_energy_resolution", 0.1)
    tt = TwoToTwo(tuple(c[0] for c in chans), tuple(c[1] for c in chans), tuple(c[2] for c in chans),
                  tuple(c[3] for c in chans), tuple(c[4] for c in chans), tuple(c[5] for c in chans), e_max, None,
                  None, card.min_scatter_energy, card.max_scatter_energy,
                  card.keymap.get("kinetic_energy_cut") == "true",
                  card.min_scatter_angle, card.max_scatter_angle, md.mA, md.alpha_d, md.eps)
    tabs = [_table(tt, k, res) for k in range(len(chans))]
    n = max(len(t[0]) for t in tabs)
    sigma = np.zeros((len(chans), n + 1))
    maxima = np.zeros((len(chans), n + 1))
    lens = []
    for k, (s, m) in enumerate(tabs):
        sigma[k, :len(s)], maxima[k, :len(m)] = s, m
        lens.append(len(s))
    return TwoToTwo(tt.in_state, tt.m_in, tt.m_target, tt.m_out, tt.density, tt.kinds, e_max, jnp.asarray(sigma),
                    jnp.asarray(maxima), tt.e_lo, tt.e_hi, tt.kinetic_cut, tt.min_angle, tt.max_angle, tt.mA,
                    tt.alpha_d, tt.eps), tuple(lens)


def interp_dev(table, n, x_min, x_max, x):
    """Linear_Interpolation::Interpolate on device: `n` values evenly over [x_min, x_max] (row padded with zeros);
    0 outside."""
    res = (x_max - x_min) / (n - 1)
    i = (x - x_min) / res
    lo = jnp.clip(jnp.floor(i).astype(jnp.int32), 0, n - 1)
    y0 = table[lo]
    y1 = table[jnp.minimum(lo + 1, table.shape[0] - 1)]
    val = (lo + 1 - i) * y0 + (i - lo) * y1
    return jnp.where((x < x_min) | (x > x_max), 0.0, val)


def scatter_channels(tt, lens, state, E, L):
    """Per channel, the probability 100 L 3.89e-28 sigma_k(E) n_k of a DM in `state` (1, 2), 0 for the other
    channels: (K, ...)."""
    out = []
    for k in range(len(tt.in_state)):
        s = interp_dev(tt.sigma[k], lens[k], tt.m_in[k], tt.e_max, E)
        # the constants folded first (100 3.89e-28 n_k ~ 1e-3 cm^-1 GeV^2): L 3.89e-28 sigma alone is ~1e-34, near
        # float32's smallest normal for weak couplings
        out.append(jnp.where(state == tt.in_state[k], L * s * (100.0 * convGeV2cm2 * float(tt.density[k])), 0.0))
    return jnp.stack(out)


SCATTER_GRID = 49  # points across the window, uniform in log(c - t), for the bound of the scatter sampler's weight
SCATTER_MARGIN = 1.05


def scatter(tt, lens, key, dm, state, L, live, max_rounds=10_000):
    """Two_to_Two_Scatter::probscatter after the accept: the channel (Flat against the cumulative probabilities),
    stock's `scatmax <= scatmin` refusal, the target recoil's energy E4 in the window with stock's law, its angle
    Theta_from_E4 and Flat azimuth about the DM, rotated by the DM's angles (Rotate_y(theta), Rotate_z(phi)); the
    outgoing DM takes p_DM - p_4 with its mass; then the angle cut on the recoil.
    Stock draws E4 uniform and accepts with dsigma / (the dsigma-maximum table at E), uncapped: E4's law is
    min(dsigma / bar, 1) (1 where dsigma > 0 when the table reads 0). dsigma falls as the propagator 1 / (m_A^2 - t)^2
    over |t| ~ m_A^2, so a uniform E4 over a window of tens of GeV (a nucleon target) is accepted ~1e-4 of the time.
    Here the same law is sampled through t: proposals with density 1 / (c - t)^2 (c = m_A^2, or 2 t_max when the
    window reaches t > m_A^2 / 2), accepted with min(dsigma / bar, 1) (c - t)^2 / H, H the largest of
    dsigma (c - t)^2 / bar (an upper bound of that weight, smooth in t) on a SCATTER_GRID grid across the window times
    SCATTER_MARGIN. The grid is uniform in log(c - t): off a nucleon the window spans |t| up to ~100 GeV^2 while the
    weight peaks at |t| ~ 0.1-1 GeV^2 (form factors), which a grid uniform in E4 steps over. A proposal above H is
    counted (over_bar) and fails the block; info also has the largest weight / H of the proposals (max_ratio).
    float32 samples the target's kinetic energy T in place of E4 (window_T, dsigma_rows_T, theta_from_t4).
    Returns (channel, recoil (target), recoil2 (DM), ok, done, info)."""
    E = dm[:, 0]
    K = len(tt.in_state)
    probs = scatter_channels(tt, lens, state, E, L)
    total = probs.sum(0)
    k1, k2, k3 = jax.random.split(key, 3)
    u = jax.random.uniform(k1, E.shape, dtype=E.dtype)
    cum = jnp.cumsum(probs, axis=0) / jnp.where(total > 0, total, 1.0)
    chan = jnp.minimum(jnp.sum(cum <= u[None, :], axis=0), K - 1)
    sel = lambda vals: jnp.asarray(vals, E.dtype)[chan]  # noqa: E731
    m_in, m2, m3 = sel(tt.m_in), sel(tt.m_target), sel(tt.m_out)
    # float32: the target's kinetic energy T is the variable (x below), as nucleon.recoil: a float32 E4 = m4 + T keeps
    # only ~1e-6 GeV of T off a nucleus (T ~ 1e-5..1e-2 GeV on ~11 GeV), and t = 2 m4^2 - 2 m4 E4 cancels; float64
    # keeps stock's E4 forms
    in_t = E.dtype == jnp.float32
    lo = jnp.zeros_like(E)
    hi = jnp.zeros_like(E)
    top = jnp.zeros_like(E)
    for k in range(K):
        a, b, tp = tt.window_T(k, E) if in_t else tt.window(k, E, jnp) + (None,)
        lo, hi = jnp.where(chan == k, a, lo), jnp.where(chan == k, b, hi)
        top = jnp.where(chan == k, tp, top) if in_t else top
    open_ = hi > lo
    dmax = jnp.zeros_like(E)
    for k in range(K):
        dmax = jnp.where(chan == k, interp_dev(tt.maxima[k], lens[k], tt.m_in[k], tt.e_max, E), dmax)
    need = live & open_
    rest = 0.0 if in_t else m2  # a target at rest
    lo_s, hi_s = jnp.where(need, lo, rest), jnp.where(need, hi, rest + 1.0)  # a dropped row: any finite window

    def t_of(x):
        return -2 * m2 * x if in_t else t_lab(x, m2, m2)

    def x_of(w):  # the target's E4 (T in float32) at c - t = w
        return (w - c) / (2 * m2) if in_t else (2 * m2 * m2 - (c - w)) / (2 * m2)

    mA2 = tt.mA * tt.mA
    if tt.ax:  # photon exchange (Axion_Dark_Photon): proposals ~ 1 / t^2, c a hair above 0 (t(lo) < 0; a dropped
        # row's t(lo) = 0 keeps c > 0)
        c = jnp.maximum(-1e-6 * t_of(lo_s), 1e-30)
    else:
        c = jnp.maximum(mA2, 2.0 * t_of(lo_s))  # t is largest at E4 = lo

    def dsig(x):
        return tt.dsigma_rows_T(chan, E, x) if in_t else tt.dsigma_rows(chan, E, x)

    def weight(x):
        ds = dsig(x)
        f = jnp.where(dmax > 0, jnp.minimum(ds / jnp.where(dmax > 0, dmax, 1.0), 1.0), (ds > 0).astype(E.dtype))
        return f * (c - t_of(x)) ** 2

    # the bound: min(dsigma / bar, 1) (c - t)^2 <= dsigma (c - t)^2 / bar, which is smooth (the propagator removed),
    # so its largest grid value with a margin bounds it; a table reading 0: (c - t)^2, largest at E4 = hi
    w_lo, w_hi = c - t_of(lo_s), c - t_of(hi_s)  # c - t at the window's ends, 0 < w_lo <= w_hi
    ws = [w_lo * (w_hi / w_lo) ** (j / (SCATTER_GRID - 1)) for j in range(SCATTER_GRID)]
    xs = [jnp.clip(x_of(w), lo_s, hi_s) for w in ws]
    smooth = jnp.max(jnp.stack([dsig(x) * (c - t_of(x)) ** 2 for x in xs]), axis=0)
    H = SCATTER_MARGIN * jnp.where(dmax > 0, smooth / jnp.where(dmax > 0, dmax, 1.0), (c - t_of(hi_s)) ** 2)
    need = need & (H > 0)
    y_lo, y_hi = 1.0 / (c - t_of(lo_s)), 1.0 / (c - t_of(hi_s))  # y = 1 / (c - t), uniform: t ~ 1 / (c - t)^2

    def cond(st):
        _, todo, _, _, r = st
        return jnp.any(todo) & (r < max_rounds)

    def body(st):
        x, todo, over, ratio, r = st
        kr = jax.random.fold_in(k2, r)
        ua, ub = jax.random.uniform(kr, (2,) + E.shape, dtype=E.dtype)
        y = y_hi + (y_lo - y_hi) * ua
        xe = jnp.clip(x_of(1.0 / y), lo_s, hi_s)
        g = weight(xe)
        acc = todo & (g > ub * H)
        over = over + jnp.sum(todo & (g > H)).astype(rng.INT)
        ratio = jnp.maximum(ratio, jnp.max(jnp.where(todo, g / jnp.where(H > 0, H, 1.0), 0.0)))
        return jnp.where(acc, xe, x), todo & ~acc, over, ratio, r + 1

    x, todo, over, ratio, _ = jax.lax.while_loop(
        cond, body, (jnp.zeros_like(E), need, jnp.asarray(0, rng.INT), jnp.asarray(0.0, E.dtype),
                     jnp.asarray(0, rng.INT)))
    x = jnp.where(need & ~todo, x, rest)  # a refused or unfinished row: a target at rest (finite; never accepted)
    ph = 2 * pi * jax.random.uniform(k3, E.shape, dtype=E.dtype)
    if in_t:
        th = theta_from_t4(E, x, m_in, m2, m3, top)
        p4 = jnp.sqrt(jnp.maximum(x * (x + 2 * m2), 0.0))
        e4 = m2 + x  # stored as the energy (output and compare_v rebuild it from the momentum)
    else:
        th = theta_from_e4(E, x, m_in, m2, m3, m2)
        p4 = jnp.sqrt(jnp.maximum((x - m2) * (x + m2), 0.0))  # x = m2 (a refused row): 0, also with FMA
        e4 = x
    rec = jnp.stack([e4, p4 * jnp.sin(th) * jnp.cos(ph), p4 * jnp.sin(th) * jnp.sin(ph), jnp.cos(th) * p4], axis=-1)
    rec = rotate_z(rotate_y(rec, theta_of(dm)), phi_of(dm))
    p3 = dm[:, 1:] - rec[:, 1:]
    rec2 = jnp.concatenate([jnp.sqrt(m3 * m3 + jnp.sum(p3 * p3, -1))[:, None], p3], axis=-1)
    tr = theta_of(rec)
    ang = ((tt.min_angle <= 0) | (tr > tt.min_angle)) & ((tt.max_angle > 2 * pi) | (tr < tt.max_angle))
    return chan, rec, rec2, open_ & ang & need, ~todo, {"scatter_over_bar": over, "scatter_max_ratio": ratio}


# --- three-body decays on device (decay.cpp Three_Body_Decay) -----------------------------------------------------

def three_body_propose(amp, m0, m1, m2, m3):
    """Proposals (m12 uniform on [m1 + m2, m0 - m3], cos uniform on [-1, 1]) and d_width at them."""
    def propose(key, pool):
        u = jax.random.uniform(key, (pool, 2), dtype=rng.FLOAT)
        m12 = (m1 + m2) + (m0 - m3 - m1 - m2) * u[:, 0]
        c = -1 + 2 * u[:, 1]
        return jnp.stack([m12, c], axis=-1), d_width(amp, m12, c, m0, m1, m2, m3, jnp)
    return propose


def _polar(m, p, t, ph):
    px, py, pz = p * jnp.sin(t) * jnp.cos(ph), p * jnp.sin(t) * jnp.sin(ph), p * jnp.cos(t)
    return jnp.stack([jnp.sqrt(m * m + px * px + py * py + pz * pz), px, py, pz], axis=-1)


def three_body_momenta(parent, m0, m1, m2, m3, m12, c, u_phi1, u_phi3, u_cos3):
    """Three_Body_Decay after the (m12, cos) draw: d1, d2 back to back in the 12 frame (d1 at acos(cos), azimuth
    phi_1), d3 along +z; boosted by -beta z (beta = p3* / sqrt(p3*^2 + m0^2)) to the parent frame; d1, d2 turned by
    Rotate_y(t3), Rotate_z(phi_3) (t3 = acos(Flat(-1, 1))), d3 replaced by p3rest along (t3, phi_3); all boosted
    to the lab with the parent."""
    phi1, phi3 = 2 * pi * u_phi1, 2 * pi * u_phi3
    t1 = jnp.arccos(c)
    m12s = m12 * m12
    e3 = _e3star(m12s, m0, m3, jnp)
    p3s = jnp.sqrt(e3 * e3 - m3 * m3)
    bet = p3s / jnp.sqrt(p3s * p3s + m0 * m0)
    q = 1 / (2 * m12) * jnp.sqrt(m12 ** 4 + m1 ** 4 + m2 ** 4 - 2 * (m12 * m1) ** 2 - 2 * (m12 * m2) ** 2
                                 - 2 * (m1 * m2) ** 2)
    d1 = _polar(m1, q, t1, phi1)
    d2 = _polar(m2, q, t1 + pi, phi1)
    zero = jnp.zeros_like(bet)
    d1 = lorentz(d1, bet, zero, zero, -bet)
    d2 = lorentz(d2, bet, zero, zero, -bet)
    t3 = jnp.arccos(-1 + 2 * u_cos3)
    d1 = rotate_z(rotate_y(d1, t3), phi3)
    d2 = rotate_z(rotate_y(d2, t3), phi3)
    d3 = _polar(m3, p3rest(m12, m0, m3, jnp), t3, phi3)
    return lorentz_to(d1, parent, m0), lorentz_to(d2, parent, m0), lorentz_to(d3, parent, m0)


def three_body(key, parent, m0, m1, m2, m3, amp, bar, max_rounds=10_000):
    """Three-body decays of `parent` (n, 4) against a fixed bar: (d1, d2, d3, info) with info's filled / proposed /
    over-bar counts (stock: a running maximum; the port fails on a proposal over its bar)."""
    n = parent.shape[0]
    x, filled, nprop, nover = rng.rejection(jax.random.fold_in(key, 0), three_body_propose(amp, m0, m1, m2, m3),
                                            bar, n, n, max_rounds)
    u = jax.random.uniform(jax.random.fold_in(key, 1), (n, 3), dtype=parent.dtype)
    d = three_body_momenta(parent, m0, m1, m2, m3, x[:, 0], x[:, 1], u[:, 0], u[:, 1], u[:, 2])
    return d + ({"filled": filled, "proposed": nprop, "over_bar": nover},)


# --- lifetimes ------------------------------------------------------------------------------------------------------

def decay_after(p4, m, origin, tau, u):
    """GenDM's `dt = tau log(1 / (1 - Flat()))`, Increment_Time(dt E / m): the lab decay point (x, y, z, t) on the
    particle's line from `origin`, and dec_time = t c / E (stock's Set_Time with the absolute time t, kept). tau = 0:
    at the origin."""
    # float32: -log1p(-u), exact for the small u that decide whether a long-lived chi_2 decays before the detector
    # (log(1 / (1 - u)) rounds 1 / (1 - u) to 6e-8, ~1e-4 of log at u ~ 6e-4)
    lg = jnp.log(1 / (1 - u)) if u.dtype == jnp.float64 else -jnp.log1p(-u)
    dt = tau * lg * p4[:, 0] / m
    t = origin[:, 3] + dt
    pos = origin[:, :3] + (dt * speed_of_light / p4[:, 0])[:, None] * p4[:, 1:]
    return jnp.concatenate([pos, t[:, None]], axis=-1), t * speed_of_light / p4[:, 0]


# --- production and signal on device --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Production:
    """One production channel's static configuration (pipeline Channel.model): the kind ("onshell", "offshell",
    "brem"), masses, couplings, lifetimes (s), the chi_2 decay chain and the sampler bars. Static under jit: a new
    mass point recompiles (the other models trace their masses)."""
    kind: str
    m_meson: float
    tau_meson: float
    mA: float
    wA: float
    tauA: float
    m1: float
    m2: float
    alpha_d: float
    eps: float
    chain: bool  # chi_2 decays in flight (NCE signals, Gamma(chi_2) > 0)
    tau2: float
    w_ll: tuple  # Gamma(chi_2 -> e e chi_1), Gamma(chi_2 -> mu mu chi_1)
    chi1_candidate: bool  # the primary chi_1 is tested and is a signal candidate
    bar_meson: float  # the off-shell three-body bar
    bars_ll: tuple  # chi_2 -> l l chi_1 bars (e e, mu mu); 0 for a closed channel


def amp_ll(pr, ml):
    return lambda s12, s23: dm2_amp2(s12, s23, pr.m2, ml, ml, pr.m1, pr.mA, pr.wA, pr.alpha_d, pr.eps)


def amp_meson_pr(pr):
    return lambda s12, s23: meson_amp2(s12, s23, pr.m_meson, pr.m1, pr.m2, 0.0, pr.mA, pr.wA, pr.alpha_d, pr.eps)


def ll_bars(md):
    """Bars of the chi_2 -> l l chi_1 samplers (0 for a closed channel)."""
    return tuple(find_bar(md.amp_dm2(ml), md.m2, ml, ml, md.m1, breaks=_peak_breaks(md.mA, md.wA))
                 if md.m2 > md.m1 + 2 * ml else 0.0 for ml in LEPTONS)


def by_width(w):
    """A channel from one uniform against partial widths `w` normalised by their sum (General_Decay_Generator,
    SignalDecay_2's Flat(0, br_total)) or not (`w` branching ratios summing to <= 1: Two_to_Two_Scatter's recoil
    decays): 0 e e, 1 mu mu, 2 none."""
    def choose(u, total=None):
        x = u * (sum(w) if total is None else total)
        return jnp.where(x < w[0], 0, jnp.where(x - w[0] < w[1], 1, 2)).astype(jnp.int32)
    return choose


def chi2_decay(pr, key, chi2, origin, tau, chan_u, normalised=True):
    """chi_2 -> l- l+ chi_1 (Three_Body_Decay_Gen, record_parent false), after its lifetime `tau` from `origin`
    (tau 0: at the origin). The channel from one uniform: by partial width (normalised) or by branching ratio.
    Returns (vertex (x, y, z, t), dec_time, channel, (l-, l+, chi_1), sampler info)."""
    n = chi2.shape[0]
    u = rng.uniform(key, 0, (n,))
    if tau > 0:
        vtx, dec = decay_after(chi2, pr.m2, origin, tau, u)
    else:
        vtx, dec = origin, jnp.zeros(n, chi2.dtype)
    w = pr.w_ll if normalised else tuple(x / (pr.w_ll[0] + pr.w_ll[1]) for x in pr.w_ll)
    chan = by_width(w)(chan_u, None if normalised else 1.0)
    prods = [jnp.zeros((n, 4), chi2.dtype)] * 3
    info = {}
    for c, ml in enumerate(LEPTONS):
        if pr.bars_ll[c] <= 0:
            continue
        d = three_body(jax.random.fold_in(key, 1 + c), chi2, pr.m2, ml, ml, pr.m1, amp_ll(pr, ml), pr.bars_ll[c])
        prods = [jnp.where((chan == c)[:, None], d[i], prods[i]) for i in range(3)]
        info |= {f"ll{c}_{k}": v for k, v in d[3].items()}
    return vtx, dec, chan, tuple(prods), info


def _hits(det, vtx, prods, chan):
    """Each product's detector path from the decay vertex: (hit (n, 3), crossings (n, 6))."""
    from .detector import ldet
    hs = [ldet(det, vtx[:, :3], d[:, 1:]) for d in prods]
    hit = jnp.stack([(h[0] > 0) & (chan < 2) for h in hs], axis=-1)
    cross = jnp.stack([jnp.where(hit[:, i], hs[i][k], 0.0) for i in range(3) for k in (1, 2)], axis=-1)
    return hit, cross, hs


# candidates per trial in stock's list order (the order they are written and tried): the chain's chi_1, the chi_2
# entry the chain's unstable-daughter insert adds, chi_1, chi_2
SLOTS = ("chain_chi1", "chi2_copy", "chi1", "chi2")
N_SLOTS = len(SLOTS)
CHI1, CHI2 = 2, 3


def produce(pr, key, par, det):
    """The production chain's GenDM for n parents `par` (the meson, or brem's A'), all from (0, 0, 0, 0). Returns
    (per-trial particles and decay points, sampler info, candidates): N_SLOTS x n candidate rows (slot k x n +
    trial) with the DM, its state (1, 2), origin, detector path and crossings; a slot that is not a candidate has
    path 0."""
    from .decay import two_body
    from .detector import ldet, ldet_decaying
    n = par.shape[0]
    z4 = jnp.zeros((n, 4), par.dtype)
    u = rng.uniform(key, rng.IDM_TIMES, (n, 6))
    info = {}
    if pr.kind == "offshell":
        chi1, chi2, gam, inf = three_body(jax.random.fold_in(key, rng.IDM_MESON), par, pr.m_meson, pr.m1, pr.m2, 0.0,
                                          amp_meson_pr(pr), pr.bar_meson)
        info |= {f"meson_{k}": v for k, v in inf.items()}
        m_end, ap, a_end, o12 = z4, z4, z4, z4  # tau 0: the decay at the meson's end coordinates, its origin
    else:
        if pr.kind == "onshell":
            m_end, _ = decay_after(par, pr.m_meson, z4, pr.tau_meson, u[:, 0])
            gam, ap = two_body(par, pr.m_meson, 0.0, pr.mA, u[:, 1], u[:, 2])
        else:
            m_end, gam, ap = z4, z4, par
        a_end, _ = decay_after(ap, pr.mA, m_end, pr.tauA, u[:, 3])
        chi1, chi2 = two_body(ap, pr.mA, pr.m1, pr.m2, u[:, 4], u[:, 5])
        o12 = a_end
    out = {"meson_end": m_end, "photon": gam, "aprime": ap, "aprime_end": a_end, "chi1": chi1, "chi2": chi2,
           "chi_origin": o12}
    zero = jnp.zeros(n, par.dtype)
    if pr.kind == "offshell":
        Lg, ag, bg = ldet(det, o12[:, :3], gam[:, 1:])  # the off-shell photon is tested (d3) and written if it hits
        out["photon_crossing"] = jnp.stack([ag, bg], axis=-1)
        out["photon_hit"] = Lg > 0
    else:
        out["photon_crossing"] = jnp.zeros((n, 2), par.dtype)
        out["photon_hit"] = jnp.zeros(n, bool)
    L1, a1, b1 = ldet(det, o12[:, :3], chi1[:, 1:])
    if pr.chain:
        uc = rng.uniform(key, rng.IDM_CHAIN, (n,))
        v2, dec2, ch2, prods, inf = chi2_decay(pr, jax.random.fold_in(jax.random.fold_in(key, rng.IDM_CHAIN), 1),
                                               chi2, o12, pr.tau2, uc)
        info |= inf
        L2, a2, b2 = ldet_decaying(det, o12[:, :3], chi2[:, 1:], dec2)
        hit, cross, hs = _hits(det, v2, prods, ch2)
        any_hit = hit.any(axis=-1)
        L3, a3, b3 = [jnp.where(ch2 < 2, x, 0.0) for x in hs[2]]
        out |= {"chi2_end": v2, "chain_channel": ch2, "chain_l1": prods[0], "chain_l2": prods[1],
                "chain_chi1": prods[2], "chain_hit": hit, "chain_crossing": cross, "chi2_copy": any_hit}
        dm, origin = [prods[2], chi2, chi1, chi2], [v2, o12, o12, o12]
        Ls = [L3, jnp.where(any_hit, L2, 0.0), L1, L2]
        cr = [(a3, b3), (a2, b2), (a1, b1), (a2, b2)]
    else:
        L2, a2, b2 = ldet(det, o12[:, :3], chi2[:, 1:])
        out |= {"chi2_end": z4, "chain_channel": jnp.full(n, 2, jnp.int32), "chain_l1": z4, "chain_l2": z4,
                "chain_chi1": z4, "chain_hit": jnp.zeros((n, 3), bool), "chain_crossing": jnp.zeros((n, 6), par.dtype),
                "chi2_copy": jnp.zeros(n, bool)}
        dm, origin = [chi1, chi2, chi1, chi2], [o12, o12, o12, o12]
        Ls, cr = [zero, zero, L1, L2], [(zero, zero), (zero, zero), (a1, b1), (a2, b2)]
    # (entry, exit) of chi_1 and chi_2 ((0, 0) for a miss): DM2_Signal_Decay writes a chi_1 that is not a candidate
    out["chi_crossing"] = jnp.stack([jnp.where(L1 > 0, a1, 0.0), jnp.where(L1 > 0, b1, 0.0), a2, b2], axis=-1)
    if not pr.chi1_candidate:
        Ls[CHI1] = jnp.zeros_like(L1)
    cand = {"dm": jnp.concatenate(dm), "origin": jnp.concatenate(origin), "L": jnp.concatenate(Ls),
            "t_in": jnp.concatenate([c[0] for c in cr]), "t_out": jnp.concatenate([c[1] for c in cr]),
            "state": jnp.concatenate([jnp.full(n, s, jnp.int32) for s in (1, 2, 1, 2)])}  # chi_1 or chi_2
    return out, info, cand


# Per-candidate and per-trial fields of an Inelastic_Dark_Matter candidate row (pipeline._idm_block), for the output:
# the candidate's state and origin; the trial's photon (off-shell: its detector crossing and hit), A' decay point,
# chi_1, chi_2 and their origin and crossings; the production chi_2's decay (chain_*: channel 0 e e, 1 mu mu, 2 none,
# products l-, l+, chi_1, which hit, their crossings; chi2_copy: the second chi_2 entry exists); a scattered chi_2's
# decay, or DM2_Signal_Decay's products (recoil_*: channel, vertex, products, hits, crossings)
IDM_KEYS = ("dm_state", "dm_origin", "meson_end", "photon", "photon_crossing", "photon_hit", "aprime_end", "chi1",
            "chi2", "chi_origin", "chi2_end", "chi_crossing", "chain_channel", "chain_l1", "chain_l2", "chain_chi1",
            "chain_hit", "chain_crossing", "chi2_copy", "recoil_channel", "recoil_end", "recoil_l1", "recoil_l2",
            "recoil_chi1", "recoil_hit", "recoil_crossing")


def output_info(pr, signal):
    """What the event output needs of a channel's production (pipeline._result's channel record): the mode
    (onshell, offshell, brem), the meson, the masses, and how stock writes the primary chi_1: "candidate" (written
    when it scatters), "hit" (DM2_Signal_Decay from a meson: d1 true but not a candidate, written when it hits) or
    "none" (off-shell d1 false; brem with DM2_Signal_Decay)."""
    d1 = pr.kind == "onshell" or (pr.kind == "brem" and signal != DM2_DECAY)
    meson = next((m[0] for m in MESONS.values() if m[1] == pr.m_meson), "") if pr.kind != "brem" else ""
    return {"mode": pr.kind, "meson": meson, "m_meson": pr.m_meson, "mA": pr.mA, "m1": pr.m1, "m2": pr.m2,
            "chi1": "candidate" if pr.chi1_candidate else ("hit" if d1 else "none")}


def interaction_point(dm, origin, t_in, t_out, u):
    """Particle::Generate_Position: lambda uniform in [crossing0, crossing1], position origin + lambda p, time
    origin_t + lambda |p| / (v c) = origin_t + lambda E / c."""
    lam_ = t_in + (t_out - t_in) * u
    pos = origin[:, :3] + lam_[:, None] * dm[:, 1:]
    return jnp.concatenate([pos, (origin[:, 3] + lam_ * dm[:, 0] / speed_of_light)[:, None]], axis=-1)


@dataclass(frozen=True)
class DM2Decay:
    """DM2_Signal_Decay: SignalDecay_2 with chi_2's lifetime hbar / Gamma(chi_2) and its l l chi_1 channels."""
    lifetime: float
    br: tuple  # Gamma(e e) / Gamma, Gamma(mu mu) / Gamma
    br_total: float
    e_min: float


def dm2_times(sd, pr, dm, t_in, t_out):
    E = dm[:, 0]
    a, b = E * t_in / speed_of_light, E * t_out / speed_of_light
    return jnp.minimum(a, b), jnp.maximum(a, b), sd.lifetime * (E / pr.m2)


def dm2_probability(sd, pr, dm, hit, t_in, t_out):
    """SignalDecay_2's probability x br_total (its get_pMax), 0 below min_scatter_energy (total energy)."""
    from .scalar import decay_probability
    t1, t2, tau = dm2_times(sd, pr, dm, t_in, t_out)
    p = sd.br_total * decay_probability(t1, t2, tau)
    return jnp.where(hit & (dm[:, 0] >= sd.e_min) & jnp.isfinite(p), p, 0.0)


def dm2_decay(sd, pr, key, dm, origin, t_in, t_out, u_time, u_chan):
    """SignalDecay_2 after the accept: the decay time in [t1, t2] (truncated exponential), the vertex on the chi_2's
    line from its origin, the channel (Flat(0, br_total) against the branching ratios) and the products (tau 0)."""
    from .scalar import decay_time
    t1, t2, tau = dm2_times(sd, pr, dm, t_in, t_out)
    t = decay_time(t1, t2, tau, u_time)
    pos = origin[:, :3] + (t * speed_of_light / dm[:, 0])[:, None] * dm[:, 1:]
    vtx = jnp.concatenate([pos, (origin[:, 3] + t)[:, None]], axis=-1)
    chan = by_width(sd.br)(u_chan, sd.br_total)
    prods = [jnp.zeros_like(dm)] * 3
    info = {}
    for c, ml in enumerate(LEPTONS):
        if pr.bars_ll[c] <= 0:
            continue
        d = three_body(jax.random.fold_in(key, 1 + c), dm, pr.m2, ml, ml, pr.m1, amp_ll(pr, ml), pr.bars_ll[c])
        prods = [jnp.where((chan == c)[:, None], d[i], prods[i]) for i in range(3)]
        info |= {f"sig{c}_{k}": v for k, v in d[3].items()}
    return vtx, chan, tuple(prods), info


@dataclass(frozen=True)
class Signal:
    """The model's signal for the pipeline: kind "nce" (Two_to_Two_Scatter tables `tt`, row lengths `lens`) or "dm2"
    (`sd`); `pr` carries the masses, couplings, chi_2 lifetime and the l l chi_1 bars (the decay of a scattered
    chi_2, and DM2_Signal_Decay's products)."""
    kind: str
    tt: object
    lens: tuple
    sd: object
    pr: Production
    name: str


jax.tree_util.register_dataclass(Signal, data_fields=["tt"], meta_fields=["kind", "lens", "sd", "pr", "name"])


def densities(card):
    """detector ENtot, PNtot, NNtot and, per material, (mass, A, Z, number density) for coherent scattering."""
    mats = card.materials
    return {"ENtot": sum(m.electron_number * m.number_density for m in mats),
            "PNtot": sum(m.proton_number * m.number_density for m in mats),
            "NNtot": sum(m.neutron_number * m.number_density for m in mats),
            "materials": [(m.mass, m.proton_number + m.neutron_number, m.proton_number, m.number_density)
                          for m in mats]}


def base_production(md, bars):
    """The model part of a Production (no channel): for the signal's decays."""
    tau2 = hbar / md.dm2_width if md.dm2_width > 0 else 0.0
    return Production("", 0.0, 0.0, md.mA, md.wA, hbar / md.wA, md.m1, md.m2, md.alpha_d, md.eps,
                      False, tau2, md.w_ll, False, 0.0, bars)


def build_signal(card, md, bars):
    """Prepare_Signal_Channel for NCE_electron, NCE_nucleon (incoherent, coherent) and DM2_Signal_Decay."""
    sig = card.signal_channel
    pr = base_production(md, bars)
    if sig == DM2_DECAY:
        if md.dm2_width <= 0:
            raise ValueError("No valid decay channels for DM2 (m2 <= m1 + 2 m_e): stock's Prepare_Signal_Channel fails")
        br = tuple(w / md.dm2_width for w in md.w_ll)
        return Signal("dm2", None, (), DM2Decay(hbar / md.dm2_width, br, br[0] + br[1], card.min_scatter_energy), pr,
                      sig)
    if card.keymap.get("coherent") == "true" and not card.materials:
        raise ValueError("coherent NCE_nucleon needs at least one material")
    tt, lens = build_two_to_two(card, md, densities(card))
    return Signal("nce", tt, lens, None, pr, sig)


def recoil_decay(pr, key, rec2, vtx, to_chi2):
    """A scattered chi_2 (Recoil_Dark_Matter_2) decays (Two_to_Two_Scatter's add_decay: one Flat against the
    branching ratios, which sum to 1), after its lifetime from the scatter point; output only."""
    n = rec2.shape[0]
    uc = rng.uniform(key, 0, (n,))
    v, _, ch, prods, info = chi2_decay(pr, jax.random.fold_in(key, 1), rec2, vtx, pr.tau2, uc, normalised=False)
    return v, jnp.where(to_chi2, ch, 2), prods, info


def sampler_ok(infos, sizes):
    """Every three-body sampler of a block filled its rows and stayed under its bar: (ok, proposals over the bar)."""
    ok, over = jnp.asarray(True), jnp.asarray(0, rng.INT)
    for info, size in zip(infos, sizes):
        for k in info:
            if k.endswith("_filled"):
                ok = ok & (info[k] == size)
            if k.endswith("_over_bar"):
                over = over + info[k]
    return ok & (over == 0), over
