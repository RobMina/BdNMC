"""DM-nucleon elastic scattering, `NCE_nucleon` and `NCE_nucleon_baryonic` (stock src/Nucleon_Scatter.cpp, with the
cross sections of BdNMC_LANL src/DMNscattering.cpp and src/DMNscattering_Baryonic.cpp).

The cross-section functions below are a translation of BdNMC_LANL's DMNscattering.cpp and DMNscattering_Baryonic.cpp,
which carry this notice:

    BSD 3-Clause License
    Copyright (c) 2021, Los Alamos National Laboratory
    All rights reserved.

    Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
    following conditions are met:
    1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
       following disclaimer.
    2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
       following disclaimer in the documentation and/or other materials provided with the distribution.
    3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
       products derived from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
    WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
    PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
    DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
    PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
    OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
    DAMAGE.

The functions are written once for both host scalars (Python floats, for the setup-time tables) and device arrays
(jax.numpy, for sampling): only arithmetic and `_sel`. Energies are total DM energies; the card's
`min_scatter_energy`/`max_scatter_energy` bound the nucleon's kinetic energy E - E_f.

What stock does, and the port reproduces:
- **Tables:** at setup, for E on the grid E_min, E_min + dE, ... while <= E_max (E_min = m_chi + dE / 100,
  E_max = `max_dm_energy`, default the beam energy; dE = `dm_energy_resolution`, default 0.1 GeV; the grid by
  repeated addition), the integrated cross section (double-exponential rule, precision 1e-3) and the maximum of
  dsigma/dE_f (bracketing and golden-section search) for proton and neutron.
- **Interpolation:** `Linear_Interpolation` spaces its table evenly over [E_min, E_max], (E_max - E_min) / (n - 1),
  although the points were computed every dE: when E_max - E_min is not a multiple of dE the table is stretched
  (stock's behaviour, kept). Zero outside [E_min, E_max].
- **Probability:** L (cm) x 3.89e-28 x (sigma_p(E) n_p + sigma_n(E) n_n), n_p and n_n the detector's proton and
  neutron number densities.
- **Recoil:** proton with probability sigma_p n_p / (sigma_p n_p + sigma_n n_n), else neutron; if that nucleon's
  E_f window is empty the DM is dropped (probscatter returns false after its accept). E_f by rejection on
  [E_f min, E_f max] against max(dsigma(E_f max), interpolated maximum); values above that bar are accepted with
  probability 1 (stock's clipping, kept).
"""
from dataclasses import dataclass, field, fields
import math

import jax
import jax.numpy as jnp
import numpy as np

from .branching import double_exponential_adapt
from .constants import MASS_NEUTRON as MN, MASS_PROTON as MP, alphaEM, convGeV2cm2, convmcm, pi

# Form-factor fit parameters (hep-ex/0308005), DMNscattering.cpp.
aEN, bEN, mup, mun, MV2 = 0.942, 4.61, 2.793, -1.913, 0.71
aEP = (1, 3.253, 1.422, 0.08582, 0.3318, -0.09371, 0.01076)
aMP = (1, 3.104, 1.428, 0.1112, -0.006981, 0.0003705, -0.7063 * 10 ** -5)
aMN = (1, 3.043, 0.8548, 0.6806, -0.1287, 0.008912, 0)
GEP0, GMP0, GMN0 = 1, mup, mun


def _sel(c, a, b):
    """a where c else b: Python's conditional for host scalars, np.where for numpy arrays (host, float64),
    jnp.where for device arrays."""
    if isinstance(c, (bool, np.bool_)):
        return a if c else b
    if isinstance(c, np.ndarray):
        return np.where(c, a, b)
    return jnp.where(c, a, b)


def _poly(a, q2):
    return 1 + a[1] * q2 + a[2] * q2 ** 2 + a[3] * q2 ** 3 + a[4] * q2 ** 4 + a[5] * q2 ** 5 + a[6] * q2 ** 6


def GEPact(q2):
    return GEP0 / _poly(aEP, q2)


def GMP03(q2):
    return GMP0 / _poly(aMP, q2)


def GEP03(q2):
    # the fit changes at q^2 = 6 GeV^2
    return _sel(q2 < 6, GEPact(q2), GMP03(q2) * GEPact(6) / GMP03(6))


def GEN03(q2):
    return -mun * aEN * q2 / (4 * MN * MN) / (1 + bEN * q2 / (4 * MN * MN)) / (1 + q2 / MV2) ** 2


def GMN03(q2):
    return GMN0 / _poly(aMN, q2)


def F1P(q2):
    return _sel(q2 > 10, 0.0, (GEP03(q2) + q2 / (4 * MP ** 2) * GMP03(q2)) / (1 + q2 / (4 * MP ** 2)))


def F2P(q2):
    return _sel(q2 > 10, 0.0, (GMP03(q2) - GEP03(q2)) / (1 + q2 / (4 * MP ** 2)))


def F1N(q2):
    return _sel(q2 > 10, 0.0, (GEN03(q2) + q2 / (4 * MN ** 2) * GMN03(q2)) / (1 + q2 / (4 * MN ** 2)))


def F2N(q2):
    return _sel(q2 > 10, 0.0, (GMN03(q2) - GEN03(q2)) / (1 + q2 / (4 * MN ** 2)))


def _A(E, Edm, mdm, mN):
    return 2 * mN * E * Edm - mdm ** 2 * (E - Edm)


def _B(E, Edm, mdm, mN):
    return (Edm - E) * ((Edm + E) ** 2 + 2 * mN * (Edm - E) - 4 * mdm ** 2)


def _C(E, Edm, mdm, mN):
    return (Edm - E) * (mN * (E - Edm) + 2 * mdm ** 2)


def _dsigma(F1, F2, mN, E, Edm, mdm, mV, alphaprime, kappa):
    q2 = 2 * mN * (E - Edm)
    f1, f2 = F1(q2), F2(q2)
    return (alphaprime * alphaEM * kappa ** 2 * 4 * pi
            * (f1 ** 2 * _A(E, Edm, mdm, mN) + f1 * f2 * _C(E, Edm, mdm, mN) - 1.0 / 4.0 * f2 ** 2 * _B(E, Edm, mdm, mN))
            / ((mV ** 2 + 2 * mN * (E - Edm)) ** 2 * (E * E - mdm ** 2)))


def dsigma_p(E, Edm, mdm, mV, alphaprime, kappa):
    """dsigmadEdmP: dsigma / dE_f on a proton, E and E_f the initial and final DM energies (GeV^-3)."""
    return _dsigma(F1P, F2P, MP, E, Edm, mdm, mV, alphaprime, kappa)


def dsigma_n(E, Edm, mdm, mV, alphaprime, kappa):
    """dsigmadEdmN: on a neutron."""
    return _dsigma(F1N, F2N, MN, E, Edm, mdm, mV, alphaprime, kappa)


def efmin(Edm, mdm, mN):
    """Efmin: the lowest final DM energy (backward scattering)."""
    return (2 * mN * mdm * mdm + Edm * (mN * mN + mdm * mdm)) / (2 * Edm * mN + mN * mN + mdm * mdm)


def ef_to_n_theta(En, Ef, mdm, m):
    """Ef_to_N_Theta: the nucleon's angle to the incoming DM."""
    x = (En * (En + m - Ef) - m * Ef) / jnp.sqrt(En * En - mdm * mdm) / jnp.sqrt((En + m - Ef) ** 2 - m * m)
    if x.dtype == jnp.float32:
        x = jnp.clip(x, -1.0, 1.0)  # float32 rounding at the window's ends; float64 is left as stock
    return jnp.arccos(x)


# --- coherent scattering on a nucleus (DMNscattering.cpp dsigmadEdmP_coherent) ----------------------------------

R_A, R_S, SUPPRESSION = 0.52, 0.9, 0.9


def _xp(x):
    if isinstance(x, (float, int)):
        return math
    return np if isinstance(x, (np.ndarray, np.floating)) else jnp


def radius(A):
    """RadiusFunction: the nucleus's effective charge radius (GeV^-1) for A nucleons."""
    m = _xp(A)
    return m.sqrt((1.23 * A ** (1.0 / 3.0) - 0.6) ** 2 + 7.0 / 3.0 * (pi * R_A) ** 2 - 5 * R_S ** 2) / 0.197


def coherent_form_factor(q, A):
    """CoherentFormFactor: 3 j1(q R) / (q R) x exp(-(0.9 q / 0.197)^2 / 2), 1 at q = 0."""
    m = _xp(q)
    x = q * radius(A)
    xs = _sel(q == 0, 1.0, x)  # no 0/0 in the branch q == 0 drops
    j1 = (m.sin(xs) / xs - m.cos(xs)) / xs
    return _sel(q == 0, 1.0, 3.0 / xs * j1 * m.exp(-(SUPPRESSION * q / 0.197) ** 2 / 2))


def coherent_form_factor_f32(q, A):
    """coherent_form_factor for float32 (device): 3 j1(x) / x = 3 (sin x / x - cos x) / x^2 cancels for small
    x = q R (~20 % off at x = 1e-3 in float32), so below x = 0.3 its series 1 - x^2/10 + x^4/280 - x^6/15120
    + x^8/1330560 (the next term < 1e-10 there). Used by the float32 recoil samplers in T (dsigma_coherent_T, and
    Inelastic_Dark_Matter's, whose proposals gather at small |t|): with T_lo = 0 (stock's default
    min_scatter_energy) the j1 form gives F up to 3 at the window's low end
    (validation/diagnose_coherent_ff_f32.py). float64 keeps coherent_form_factor."""
    x = q * radius(A)
    small = x < 0.3
    xs = jnp.where(small, 1.0, x)
    full = 3.0 / xs * (jnp.sin(xs) / xs - jnp.cos(xs)) / xs
    x2 = x * x
    series = 1 - x2 / 10 * (1 - x2 / 28 * (1 - x2 / 54 * (1 - x2 / 88)))
    return jnp.where(small, series, full) * jnp.exp(-(SUPPRESSION * q / 0.197) ** 2 / 2)


def dsigma_atom(E, Edm, mdm, mV, alphaprime, kappa, mass):
    """dsigmadEdmAtom: a point nucleus of `mass`."""
    return (alphaprime * alphaEM * kappa ** 2 * pi * (4 * E * mass - 2 * (E - Edm) * mass) ** 2
            / (2 * mass * (mV ** 2 + 2 * mass * (E - Edm)) ** 2 * (E * E - mdm ** 2)))


def dsigma_coherent(E, Edm, mdm, mV, alphaprime, kappa, A, Z):
    """dsigmadEdmP_coherent: Z^2 F(q)^2 x the point-nucleus cross section, with the nucleus mass (A - Z) m_n + Z m_p
    (not the card's material mass, which stock uses for the kinematics)."""
    mass = (A - Z) * MN + Z * MP
    q2 = 2 * mass * (E - Edm)
    # stock's sqrt of a q^2 rounded below 0 (E_f a hair above E) is NaN; math.sqrt would raise
    q = (math.sqrt(q2) if q2 >= 0 else math.nan) if isinstance(q2, (float, int)) else jnp.sqrt(q2)
    return Z ** 2 * coherent_form_factor(q, A) ** 2 * dsigma_atom(E, Edm, mdm, mV, alphaprime, kappa, mass)


# --- baryonic couplings (BdNMC_LANL DMNscattering_Baryonic.cpp; NCE_nucleon_baryonic) -------------------------
# The V couples to quarks with g_u, g_d; the nucleon form factors are the BBA-03 isovector and isoscalar combinations
# (the strange FS1 = FS2 = 0, as stock). The prefactor is alpha_D alone, and the coherent nucleus scatters as A^2.

def _sqrt(x):
    return _xp(x).sqrt(x)


def gu(alD, kappa):
    return _sqrt(4 * pi * alD) / 3 - 2 * kappa * _sqrt(4 * pi * alphaEM) / 3


def gd(alD, kappa):
    return _sqrt(4 * pi * alD) / 3 + kappa * _sqrt(4 * pi * alphaEM) / 3


def _bary(sign, Fa, Fb, q2, alD, kappa):
    """0.5 (gu - gd) Fv + 1.5 (gu + gd) Fs + (gu + 2 gd) FS, with Fv = F_p - F_n, Fs = F_p + F_n, FS = 0; `sign`
    -1 for the neutron's isovector term."""
    u, d = gu(alD, kappa), gd(alD, kappa)
    return sign * 0.5 * (u - d) * (Fa(q2) - Fb(q2)) + 1.5 * (u + d) * (Fa(q2) + Fb(q2)) + (u + 2 * d) * 0.0


def F1Pb(q2, alD, kappa):
    return _bary(1, F1P, F1N, q2, alD, kappa)


def F2Pb(q2, alD, kappa):
    return _bary(1, F2P, F2N, q2, alD, kappa)


def F1Nb(q2, alD, kappa):
    return _bary(-1, F1P, F1N, q2, alD, kappa)


def F2Nb(q2, alD, kappa):
    return _bary(-1, F2P, F2N, q2, alD, kappa)


def _dsigma_b(F1, F2, mN, E, Edm, mdm, mV, alD, kappa):
    q2 = 2 * mN * (E - Edm)
    f1, f2 = F1(q2, alD, kappa), F2(q2, alD, kappa)
    return (alD * (f1 ** 2 * _A(E, Edm, mdm, mN) + f1 * f2 * _C(E, Edm, mdm, mN) - 1.0 / 4.0 * f2 ** 2 * _B(E, Edm, mdm, mN))
            / ((mV ** 2 + 2 * mN * (E - Edm)) ** 2 * (E * E - mdm ** 2)))


def dsigma_p_baryonic(E, Edm, mdm, mV, alD, kappa):
    """DMNscattering_Baryonic::dsigmadEdmP."""
    return _dsigma_b(F1Pb, F2Pb, MP, E, Edm, mdm, mV, alD, kappa)


def dsigma_n_baryonic(E, Edm, mdm, mV, alD, kappa):
    """DMNscattering_Baryonic::dsigmadEdmN."""
    return _dsigma_b(F1Nb, F2Nb, MN, E, Edm, mdm, mV, alD, kappa)


def dsigma_atom_baryonic(E, Edm, mdm, mV, alD, kappa, mass):
    """DMNscattering_Baryonic::dsigmadEdmAtom: alpha_D^2 pi (...), no kappa."""
    return (alD ** 2 * pi * (4 * E * mass - 2 * (E - Edm) * mass) ** 2
            / (2 * mass * (mV ** 2 + 2 * mass * (E - Edm)) ** 2 * (E * E - mdm ** 2)))


def dsigma_coherent_baryonic(E, Edm, mdm, mV, alD, kappa, A, Z):
    """DMNscattering_Baryonic::dsigmadEdmP_coherent: A^2 F(q)^2 x the point-nucleus cross section."""
    mass = (A - Z) * MN + Z * MP
    q2 = 2 * mass * (E - Edm)
    q = (math.sqrt(q2) if q2 >= 0 else math.nan) if isinstance(q2, (float, int)) else jnp.sqrt(q2)
    return A ** 2 * coherent_form_factor(q, A) ** 2 * dsigma_atom_baryonic(E, Edm, mdm, mV, alD, kappa, mass)


# --- the setup-time tables (Nucleon_Scatter::generate_cross_sections, cross_gen_handler) ------------------------

GOLD, GLIMIT, TINY = 1.618034, 100, 1e-20
R_GOLD = 0.61803399
C_GOLD = 1.0 - R_GOLD


def mnbrak(ax, bx, func):
    """minimization.cpp mnbrak (stock's adaptation of Numerical Recipes' bracketing), step for step. Returns
    (ax, bx, cx): stock passes ax and bx by reference and changes them."""
    fa = func(ax) + 0.0
    fb = func(bx) + 0.0
    if fb > fa:
        ax, bx, fa, fb = bx, ax, fb, fa
    cx = bx + GOLD * (bx - ax)
    fc = func(cx) + 0.0
    if fb == 0 and fc == 0:
        return ax, bx, cx
    while fb >= fc:
        r = (bx - ax) * (fb - fc)
        q = (bx - cx) * (fb - fa)
        u = bx - ((bx - cx) * q - (bx - ax) * r) / (2.0 * math.copysign(max(abs(q - r), TINY), q - r))
        ulim = bx + GLIMIT * (cx - bx)
        if (bx - u) * (u - cx) > 0:
            fu = func(u)
            if fu < fc:
                ax, fa, bx, fb = bx, fb, u, fu
                return ax, bx, cx
            elif fu > fb:
                cx, fc = u, fu
                return ax, bx, cx
            u = cx + GOLD * (cx - bx)
            fu = func(u)
        elif (cx - u) * (u - ulim) > 0:
            fu = func(u)
            if fu < fc:
                bx, cx = cx, u
                u = cx + GOLD * (cx - bx)
                fb, fc = fc, fu
                fu = func(u)
        elif (u - ulim) * (ulim - cx) >= 0:
            u = ulim
            fu = func(u)
        else:
            u = cx + GOLD * (cx - bx)
            fu = func(u)
        ax, bx, cx, fa, fb, fc = bx, cx, u, fb, fc, fu
    return ax, bx, cx


def golden(ax, bx, cx, f, frac_tol, abs_tol):
    """minimization.cpp golden, step for step; returns the minimum value."""
    x0, x3 = ax, cx
    if abs(cx - bx) > abs(bx - ax):
        x1, x2 = bx, bx + C_GOLD * (cx - bx)
    else:
        x2, x1 = bx, bx - C_GOLD * (bx - ax)
    f1, f2 = f(x1), f(x2)
    while abs(x3 - x0) > frac_tol * (abs(x1) + abs(x2)) and abs(x3 - x0) > abs_tol:
        if f2 < f1:
            x0, x1 = x1, x2
            x2 = R_GOLD * x1 + C_GOLD * x3
            f1, f2 = f2, f(x2)
        else:
            x3, x2 = x2, x1
            x1 = R_GOLD * x2 + C_GOLD * x0
            f2, f1 = f1, f(x1)
    return f1 if f1 < f2 else f2


def scat_max(E, t_min):
    """Nucleon_Scatter::scatmax: the highest final DM energy, min(E, E - T_min)."""
    return min(E, E - t_min) if isinstance(E, float) else jnp.minimum(E, E - t_min)


def scat_min(E, mdm, mN, t_max):
    """Nucleon_Scatter::scatmin: max(Efmin, E - T_max)."""
    lo = efmin(E, mdm, mN)
    return max(lo, E - t_max) if isinstance(E, float) else jnp.maximum(lo, E - t_max)


def _table_point(dsig, E, mdm, mN, mV, alD, kap, t_min, t_max):
    """cross_gen_handler at one grid energy: (integrated cross section, maximum of dsigma/dE_f). `dsig(E, E_f, mdm,
    mV, alD, kap)`; mN is the target mass of the kinematic window (the nucleon, or the card's material mass)."""
    def f(x):
        return dsig(E, x, mdm, mV, alD, kap)
    lo, hi = scat_min(E, mdm, mN, t_max), scat_max(E, t_min)
    total = double_exponential_adapt(f, lo, hi, 100, 0.1, 1e-3)
    if total == 0:
        return 0.0, 0.0

    def flim(x):  # lim_func_wrapper: 0 outside [lo, hi], -f inside
        return 0.0 if (x < lo or x > hi) else -1.0 * f(x)
    a, b, c = mnbrak(lo, hi, flim)
    return total, -1.0 * golden(a, b, c, flim, 1e-10, 1e-20)


def energy_grid(e_min, e_max, e_res):
    """`for(double iter=Edmmin; iter<=Edmmax; iter+=Edmres)`: the points by repeated addition."""
    out, x = [], e_min
    while x <= e_max:
        out.append(x)
        x += e_res
    return out


def _coherent_dsig(A, Z, baryonic=False):
    f = dsigma_coherent_baryonic if baryonic else dsigma_coherent
    return lambda E, x, mdm, mV, alD, kap: f(E, x, mdm, mV, alD, kap, A, Z)


def tables(mdm, mV, alD, kap, t_min, t_max, e_min, e_max, e_res, targets=None, baryonic=False):
    """generate_cross_sections (targets None: proton then neutron) or generate_coherent_cross_sections (targets: a
    list of (mass, A, Z), one per material): (grid, sigma (K, n), maxima (K, n)) as float64 arrays."""
    grid = energy_grid(e_min, e_max, e_res)
    if len(grid) < 2:
        raise ValueError(f"NCE_nucleon: fewer than two DM energies in [{e_min:g}, {e_max:g}] at resolution "
                         f"{e_res:g} (stock's interpolation divides by zero)")
    if targets is None:
        specs = ([(dsigma_p_baryonic, MP), (dsigma_n_baryonic, MN)] if baryonic else [(dsigma_p, MP), (dsigma_n, MN)])
    else:
        specs = [(_coherent_dsig(A, Z, baryonic), mass) for mass, A, Z in targets]
    sig = np.zeros((len(specs), len(grid)))
    mx = np.zeros((len(specs), len(grid)))
    for j, E in enumerate(grid):  # stock: energy outer, proton then neutron (or each material in turn)
        for i, (dsig, mN) in enumerate(specs):
            sig[i, j], mx[i, j] = _table_point(dsig, E, mdm, mN, mV, alD, kap, t_min, t_max)
    return np.array(grid), sig, mx


@dataclass(frozen=True)
class NucleonScatter:
    """K targets: incoherent, proton (0) and neutron (1) with the detector's proton and neutron number densities;
    coherent, the card's materials in order, each with its number density, its card mass (kinematics) and A, Z
    (cross section)."""
    m_dm: float
    m_v: float
    kappa: float
    alpha_d: float
    t_min: float  # the target's kinetic-energy window (the card's min/max_scatter_energy)
    t_max: float
    x_min: float  # Linear_Interpolation: xmin, xmax and its spacing (xmax - xmin) / (n - 1)
    x_max: float
    x_res: float
    sig: object  # (K, n + 1) integrated cross sections, padded with stock's trailing 0
    mx: object  # (K, n + 1) maxima of dsigma/dE_f
    dens: object  # (K,) number densities (per cm^3)
    mass: object  # (K,) target masses
    A: object  # (K,) coherent only
    Z: object
    min_angle: float = 0.0
    max_angle: float = 2.1 * pi
    coherent: bool = False
    baryonic: bool = False  # NCE_nucleon_baryonic: DMNscattering_Baryonic's cross sections


jax.tree_util.register_dataclass(NucleonScatter, data_fields=[f.name for f in fields(NucleonScatter)
                                                              if f.name not in ("coherent", "baryonic")],
                                 meta_fields=["coherent", "baryonic"])


def build(card, dtype=None):
    """The NCE_nucleon (`Kinetic_V` cross sections) or NCE_nucleon_baryonic (`Baryonic_V`) signal
    (Kinetic_Mixing::Prepare_Signal_Channel), incoherent or, with `coherent true`, coherent on each material."""
    baryonic = card.signal_channel == "NCE_nucleon_baryonic"
    e_res = card.get("dm_energy_resolution", 0.1)
    e_max = card.get("max_dm_energy", card.beam_energy)
    e_min = max(card.mass_dm + e_res / 100.0, card.mass_dm)
    t_min, t_max = card.min_scatter_energy, card.max_scatter_energy
    coherent = card.keymap.get("coherent") == "true"  # Parameter::Set_Bool: exactly "true"
    if coherent:
        if not card.materials:
            raise ValueError("coherent NCE_nucleon needs at least one material")
        targets = [(m.mass, m.proton_number + m.neutron_number, m.proton_number) for m in card.materials]
        dens = [m.number_density for m in card.materials]
    else:
        targets = None
        dens = [sum(m.proton_number * m.number_density for m in card.materials),
                sum(m.neutron_number * m.number_density for m in card.materials)]
    grid, sig, mx = tables(card.mass_dm, card.mass_v, card.alpha_d, card.epsilon, t_min, t_max, e_min, e_max, e_res,
                           targets, baryonic)
    pad = lambda v: jnp.asarray(np.concatenate([v, np.zeros((len(v), 1))], axis=1), dtype=dtype)  # noqa: E731
    masses = [MP, MN] if targets is None else [t[0] for t in targets]
    A = [1.0, 1.0] if targets is None else [float(t[1]) for t in targets]
    Z = [1.0, 0.0] if targets is None else [float(t[2]) for t in targets]
    arr = lambda v: jnp.asarray(np.array(v, dtype=np.float64), dtype=dtype)  # noqa: E731
    return NucleonScatter(card.mass_dm, card.mass_v, card.epsilon, card.alpha_d, t_min, t_max, e_min, e_max,
                          (e_max - e_min) / (len(grid) - 1), pad(sig), pad(mx), arr(dens), arr(masses), arr(A), arr(Z),
                          card.min_scatter_angle, card.max_scatter_angle, coherent, baryonic)


def interpolate(ns, table, x, row=None):
    """Linear_Interpolation::Interpolate, elementwise; `table` (n + 1,), or (K, n + 1) with `row` each x's table."""
    index = (x - ns.x_min) / ns.x_res
    n = table.shape[-1] - 1  # the table without its trailing 0
    lo = jnp.clip(jnp.floor(index).astype(jnp.int32), 0, n - 1)
    lo_f = jnp.floor(index)
    y0, y1 = (table[lo], table[lo + 1]) if row is None else (table[row, lo], table[row, lo + 1])
    val = (lo_f + 1 - index) * y0 + (index - lo_f) * y1
    return jnp.where((x < ns.x_min) | (x > ns.x_max), 0.0, val)


def xdm(ns, E):
    """[sigma_i(E) n_i for each target i]: incoherent (proton, neutron), coherent each material."""
    return [interpolate(ns, ns.sig[i], E) * ns.dens[i] for i in range(ns.sig.shape[0])]


def scatter_probability(ns, E, L):
    """Nucleon_Scatter::probscatter's prob: L (m) x 100 x 3.89e-28 x XDM, XDM summed over the targets in stock's
    order (sigma_p n_p + sigma_n n_n, or the materials in turn)."""
    parts = xdm(ns, E)
    total = parts[0]
    for x in parts[1:]:
        total = total + x
    return convmcm * L * convGeV2cm2 * total


def choose_target(ns, E, u):
    """The scattering target: incoherent, proton when sigma_p n_p / (sigma_p n_p + sigma_n n_n) >= u; coherent, the
    first material i with u < XDM_i / XDM after subtracting the earlier ones' shares (stock's loop; if rounding lets
    u pass every material stock reads past its vector, the port takes the last)."""
    parts = xdm(ns, E)
    if not ns.coherent:
        return jnp.where(parts[0] / (parts[1] + parts[0]) >= u, 0, 1).astype(jnp.int32)
    total = parts[0]
    for x in parts[1:]:
        total = total + x
    chosen = jnp.full(E.shape, -1, jnp.int32)
    rem = u
    for i, x in enumerate(parts):
        frac = x / total
        chosen = jnp.where((chosen < 0) & (rem < frac), i, chosen)
        rem = rem - frac
    return jnp.where(chosen < 0, len(parts) - 1, chosen)


def dsigma_target(ns, idx, E, x):
    """dsigma/dE_f on each row's target."""
    if ns.coherent:
        f = dsigma_coherent_baryonic if ns.baryonic else dsigma_coherent
        return f(E, x, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa, ns.A[idx], ns.Z[idx])
    fp, fn = (dsigma_p_baryonic, dsigma_n_baryonic) if ns.baryonic else (dsigma_p, dsigma_n)
    return jnp.where(idx == 0, fp(E, x, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa),
                     fn(E, x, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa))


# --- float32: the recoil in the target's kinetic energy T = E - E_f ----------------------------------------------
# In float32, E_f next to E keeps only ~1e-6 GeV of T at E ~ 10 GeV, and sqrt((E + M - E_f)^2 - M^2) cancels for a
# nucleus (coherent: T 1e-5..1e-2 GeV on M 1..40 GeV); NaN when it rounds below 0. The same expressions with T as
# the variable (no E - E_f anywhere): the cross sections, the window, the angle and the momentum. float64 keeps
# stock's E_f forms.

def _p2(E, m):
    return (E - m) * (E + m)  # E^2 - m^2 without cancellation near E = m


def _dsigma_T(F1, F2, mN, E, T, mdm, mV, alphaprime, kappa):
    q2 = 2 * mN * T
    f1, f2 = F1(q2), F2(q2)
    a = 2 * mN * E * (E - T) - mdm ** 2 * T
    b = -T * ((2 * E - T) ** 2 - 2 * mN * T - 4 * mdm ** 2)
    c = -T * (mN * T + 2 * mdm ** 2)
    return (alphaprime * alphaEM * kappa ** 2 * 4 * pi * (f1 ** 2 * a + f1 * f2 * c - 1.0 / 4.0 * f2 ** 2 * b)
            / ((mV ** 2 + q2) ** 2 * _p2(E, mdm)))


def _dsigma_T_b(F1, F2, mN, E, T, mdm, mV, alD, kappa):
    q2 = 2 * mN * T
    f1, f2 = F1(q2, alD, kappa), F2(q2, alD, kappa)
    a = 2 * mN * E * (E - T) - mdm ** 2 * T
    b = -T * ((2 * E - T) ** 2 - 2 * mN * T - 4 * mdm ** 2)
    c = -T * (mN * T + 2 * mdm ** 2)
    return alD * (f1 ** 2 * a + f1 * f2 * c - 1.0 / 4.0 * f2 ** 2 * b) / ((mV ** 2 + q2) ** 2 * _p2(E, mdm))


def dsigma_coherent_T(E, T, mdm, mV, alphaprime, kappa, A, Z, baryonic=False):
    mass = (A - Z) * MN + Z * MP
    q2 = 2 * mass * T
    pref, charge = (alphaprime ** 2 * pi, A) if baryonic else (alphaprime * alphaEM * kappa ** 2 * pi, Z)
    atom = pref * (4 * E * mass - 2 * T * mass) ** 2 / (2 * mass * (mV ** 2 + q2) ** 2 * _p2(E, mdm))
    return charge ** 2 * coherent_form_factor_f32(jnp.sqrt(q2), A) ** 2 * atom  # float32's path: the series form


def dsigma_target_T(ns, idx, E, T):
    """dsigma/dE_f on each row's target, as a function of T."""
    if ns.coherent:
        return dsigma_coherent_T(E, T, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa, ns.A[idx], ns.Z[idx], ns.baryonic)
    if ns.baryonic:
        return jnp.where(idx == 0, _dsigma_T_b(F1Pb, F2Pb, MP, E, T, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa),
                         _dsigma_T_b(F1Nb, F2Nb, MN, E, T, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa))
    return jnp.where(idx == 0, _dsigma_T(F1P, F2P, MP, E, T, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa),
                     _dsigma_T(F1N, F2N, MN, E, T, ns.m_dm, ns.m_v, ns.alpha_d, ns.kappa))


def t_window(E, mdm, mN, t_min, t_max):
    """[T_lo, T_hi] = [E - scatmax, E - scatmin]: T_lo = max(T_min, 0), T_hi = min(T_max, E - Efmin) with
    E - Efmin = 2 mN (E^2 - mdm^2) / (2 E mN + mN^2 + mdm^2) (the maximum recoil)."""
    t_kin = 2 * mN * _p2(E, mdm) / (2 * E * mN + mN * mN + mdm * mdm)
    return jnp.maximum(t_min, 0.0) + 0.0 * E, jnp.minimum(t_kin, t_max)


def recoil_angle_T(E, T, mdm, mN):
    """Ef_to_N_Theta in T: cos = (E + mN) sqrt(T) / (p sqrt(T + 2 mN))."""
    c = (E + mN) * jnp.sqrt(T) / (jnp.sqrt(_p2(E, mdm)) * jnp.sqrt(T + 2 * mN))
    return jnp.arccos(jnp.clip(c, -1.0, 1.0))


def recoil(ns, key, key_choice, key_phi, dm, live, max_rounds=10_000):
    """Nucleon_Scatter::probscatter(det, DM, Nucleon) after its accept, and scatterevent, for each candidate DM.

    Returns (target four-momentum, Recoil_DM four-momentum, target index (incoherent 0 proton, 1 neutron; coherent
    the material), scattered, done): a DM whose chosen target has an empty E_f window is not scattered (stock's
    probscatter returns false there), and `done` is False only for a row whose rejection loop ran out of rounds.
    Only `live` rows (prob > 0) are sampled. Random numbers: the target choice, then (E_f, accept) pairs, then phi,
    from their own keys."""
    from . import rng
    from .kinematics import phi, rotate_y, rotate_z, theta
    E = dm[:, 0]
    k = dm.shape[0]
    idx = choose_target(ns, E, jax.random.uniform(key_choice, (k,), dtype=rng.FLOAT))
    mN = ns.mass[idx]
    in_t = dm.dtype == jnp.float32
    if in_t:
        # x is T; the window's ends swap: E_f max is T_lo. Same uniform draw, the same law in E_f.
        lo, hi = t_window(E, ns.m_dm, mN, ns.t_min, ns.t_max)

        def dsig(x):
            return dsigma_target_T(ns, idx, E, x)
        top = lo
    else:
        hi = scat_max(E, ns.t_min)
        lo = scat_min(E, ns.m_dm, mN, ns.t_max)

        def dsig(x):
            return dsigma_target(ns, idx, E, x)
        top = hi
    scattered = live & ~(hi < lo)
    bar = jnp.maximum(dsig(top), interpolate(ns, ns.mx, E, idx))

    def cond(st):
        xe, done, r = st
        return jnp.any(~done) & (r < max_rounds)

    def body(st):
        xe, done, r = st
        u = jax.random.uniform(jax.random.fold_in(key, r), (k, 2), dtype=rng.FLOAT)
        x = u[:, 0] * (hi - lo) + lo
        acc = ~done & (dsig(x) / bar > u[:, 1])
        return jnp.where(acc, x, xe), done | acc, r + 1

    xe, done, _ = jax.lax.while_loop(cond, body, (jnp.where(scattered, 0.0, hi), ~scattered, 0))
    ph = jax.random.uniform(key_phi, (k,), dtype=rng.FLOAT) * 2 * pi
    if in_t:
        th = recoil_angle_T(E, xe, ns.m_dm, mN)
        pN = jnp.sqrt(xe * (xe + 2 * mN))
    else:
        th = ef_to_n_theta(E, xe, ns.m_dm, mN)
        pN = jnp.sqrt((E + mN - xe) ** 2 - mN ** 2)
    px, py, pz = pN * jnp.sin(th) * jnp.cos(ph), pN * jnp.sin(th) * jnp.sin(ph), jnp.cos(th) * pN
    n4 = jnp.stack([jnp.sqrt(mN * mN + px * px + py * py + pz * pz), px, py, pz], axis=-1)
    n4 = rotate_z(rotate_y(n4, theta(dm)), phi(dm))
    # a DM that does not scatter (prob 0, or an empty E_f window) has no target: zero, so that the pipeline's
    # finiteness check sees only sampled rows
    n4 = jnp.where(scattered[:, None], n4, 0.0)
    rp = dm[:, 1:] - n4[:, 1:]
    r4 = jnp.concatenate([jnp.sqrt(ns.m_dm ** 2 + rp[:, 0] ** 2 + rp[:, 1] ** 2 + rp[:, 2] ** 2)[:, None], rp], axis=-1)
    ang = theta(n4)
    ang_ok = ((ns.min_angle <= 0) | (ang > ns.min_angle)) & ((ns.max_angle > 2 * pi) | (ang < ns.max_angle))
    return n4, r4, idx, scattered & ang_ok, done
