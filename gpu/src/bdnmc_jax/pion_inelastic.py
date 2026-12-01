"""Delta production off nucleons, chi N -> chi Delta, Delta -> N pi: `Pion_Inelastic`, `Pion_Inelastic_Charged` and
`Inelastic_Delta_to_Gamma` (stock src/Pion_Inelastic.cpp).

The functions are written once for host scalars (Python floats, for the setup-time tables) and device arrays
(jax.numpy, for sampling). Energies are total energies; ER is the Delta's lab energy.

What stock does, and the port reproduces:
- **Variants** (Kinetic_Mixing::Prepare_Signal_Channel): `Pion_Inelastic` (final_state 0) is Delta -> N pi0 with
  branching 2/3; `Pion_Inelastic_Charged` (2) is Delta -> N pi with branching 2/3 + 1/3, the pion a pi0 with
  probability 2/3 (`Flat() > 1/3`) and otherwise charged: a struck proton gives n pi+, a struck neutron p pi-.
  `Inelastic_Delta_to_Gamma` (1) sets the photon final state and is then overwritten by the constructor's
  `if (final_state == 2) ... else` (pi0, 2/3): it is the same signal as `Pion_Inelastic` (kept).
- **Cross section** dsigma/dER on proton and neutron (`dsigma_dER_N`), with the magnetic-dipole form factor
  G_M(Q^2) from data/delta_production_form_factor.dat (a `Linear_Interpolation` from the file's first to its last
  Q^2; 0 above that and below the first) and the final-state branching.
- **Tables:** at setup, for E on the grid E_min + dE, E_min + 2 dE, ... while <= E_max (E_min = max(m_chi + dE / 100,
  the Delta thresholds on n and p), E_max = `max_dm_energy`, dE = `dm_energy_resolution`; the grid by repeated
  addition), the integrated cross section over [ER_min, ER_max] (double-exponential rule, precision 1e-4) and the
  maximum of dsigma/dER (bracketing from (ER_min, (ER_min + ER_max) / 2), golden section). `Linear_Interpolation`
  spreads the table evenly over [E_min, E_max]: the first value, computed at E_min + dE, sits at E_min, so the table
  is shifted by one step and stretched over the last (stock's behaviour, kept).
- **Probability:** 0 below E_min; else L (cm) x 3.89e-28 x (sigma_p n_p + sigma_n n_n).
- **Event:** proton when sigma_p n_p / (sigma_p n_p + sigma_n n_n) >= u, else neutron; ER uniform on
  [ER_min, ER_max] accepted against max(dsigma(ER_min), interpolated maximum); the Delta's angle from `Er_to_theta`,
  which uses the neutron mass in two places whatever the nucleon (kept); |p_Delta| = sqrt(ER^2 - M_Delta^2), rotated
  to the DM's direction; Delta -> N pi isotropic in the Delta frame (TwoBodyDecay); Recoil_DM = DM - Delta.
- **Cuts,** after the accept (probscatter returns false, so the DM does not count): the pion's angle within
  `min_scatter_angle`/`max_scatter_angle` and its kinetic energy strictly between `min_scatter_energy` and
  `max_scatter_energy`.
"""
from dataclasses import dataclass, fields
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .branching import double_exponential_adapt
from .constants import (MASS_NEUTRON as MN, MASS_PION_CHARGED, MASS_PION_NEUTRAL as MPI0, MASS_PROTON as MP, alphaEM,
                        convGeV2cm2, convmcm, pi)
from .nucleon import energy_grid, golden, mnbrak

MDELTA = 1.232  # constants.h MASS_DELTA
DELTA_TO_PI0, DELTA_TO_PION_CHARGED = 2.0 / 3.0, 1.0 / 3.0
# signal channel -> (charged pions, final-state branching)
VARIANTS = {"Pion_Inelastic": (False, DELTA_TO_PI0), "Inelastic_Delta_to_Gamma": (False, DELTA_TO_PI0),
            "Pion_Inelastic_Charged": (True, DELTA_TO_PI0 + DELTA_TO_PION_CHARGED)}
FF_FILE = Path(__file__).resolve().parents[3] / "data" / "delta_production_form_factor.dat"
# the `species` field: (nucleon name, nucleon mass, PDG, pion name, pion mass, PDG). 0 and 1: a struck proton or
# neutron with a pi0; 2: a struck proton giving n pi+; 3: a struck neutron giving p pi-
SPECIES = (("Proton", MP, 2212, "pi0", MPI0, 111), ("Neutron", MN, 2112, "pi0", MPI0, 111),
           ("Neutron", MN, 2112, "pi+", MASS_PION_CHARGED, 211), ("Proton", MP, 2212, "pi-", MASS_PION_CHARGED, -211))


def _xp(x):
    return math if isinstance(x, (float, int)) else jnp


# --- the form factor (Pion_Inelastic::load_form_factor, GM) ----------------------------------------------------

def load_form_factor(path=FF_FILE):
    """(q2_min, q2_max, values): the first Q^2, the last Q^2 (stock reads every line and keeps the last) and every
    value; Linear_Interpolation spaces the values evenly between the two."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Pion_Inelastic needs {path} (stock: data/delta_production_form_factor.dat)")
    rows = np.loadtxt(path)
    return float(rows[0, 0]), float(rows[-1, 0]), rows[:, 1].astype(np.float64)


def _interp_host(x, x_min, x_max, x_res, y):
    """Linear_Interpolation::Interpolate on a host scalar; `y` with stock's trailing 0."""
    if x < x_min or x > x_max:
        return 0.0
    index = (x - x_min) / x_res
    lo = int(math.floor(index))
    return (lo + 1 - index) * y[lo] + (index - lo) * y[lo + 1]


def _interp_dev(x, x_min, x_max, x_res, y):
    index = (x - x_min) / x_res
    n = y.shape[-1] - 1
    lo_f = jnp.floor(index)
    lo = jnp.clip(lo_f.astype(jnp.int32), 0, n - 1)
    val = (lo_f + 1 - index) * y[lo] + (index - lo_f) * y[lo + 1]
    return jnp.where((x < x_min) | (x > x_max), 0.0, val)


def GM(q2, ff):
    """G_M(Q^2): 0 above the file's last Q^2 (stock warns once), else the interpolation (0 below the first)."""
    if isinstance(q2, (float, int)):
        return 0.0 if q2 > ff.q2_max else _interp_host(q2, ff.q2_min, ff.q2_max, ff.q2_res, ff.values)
    return jnp.where(q2 > ff.q2_max, 0.0, _interp_dev(q2, ff.q2_min, ff.q2_max, ff.q2_res, ff.values))


@dataclass(frozen=True)
class FormFactor:
    q2_min: float
    q2_max: float
    q2_res: float
    values: object  # (n + 1,) with the trailing 0: Python floats (host tables) or a device array


jax.tree_util.register_dataclass(FormFactor, data_fields=["q2_min", "q2_max", "q2_res", "values"], meta_fields=[])


def form_factor(path=FF_FILE, dtype=None, host=False):
    """The form factor as stock's Linear_Interpolation: host (a list of Python floats) or device."""
    q2_min, q2_max, vals = load_form_factor(path)
    padded = np.r_[vals, 0.0]
    values = [float(v) for v in padded] if host else jnp.asarray(padded, dtype=dtype)
    return FormFactor(q2_min, q2_max, (q2_max - q2_min) / (len(vals) - 1), values)


# --- kinematics and cross section (Pion_Inelastic.cpp) ----------------------------------------------------------

def _er_parts(E, mx, MNuc):
    m = _xp(E)
    w = 2 * E * MNuc + MNuc ** 2
    s = w + mx ** 2
    a = (E + MNuc) * m.sqrt((MDELTA ** 2 + 2 * E * MNuc + MNuc ** 2) ** 2 / s) * m.sqrt(s ** 2)
    b = m.sqrt((E - mx) * (E + mx)) * m.sqrt(s * (w + MDELTA * (-MDELTA + 2 * mx)) * (w - MDELTA * (MDELTA + 2 * mx)))
    c = 2.0 * (E + MNuc) * m.sqrt(s / (E + MNuc) ** 2) * m.sqrt(s ** 2)
    return a, b, c


def er_max(E, mx, MNuc):
    """Ermax: the Delta's highest lab energy (stock's expression term for term)."""
    a, b, c = _er_parts(E, mx, MNuc)
    return (a + b) / c


def er_min(E, mx, MNuc):
    a, b, c = _er_parts(E, mx, MNuc)
    return (a - b) / c


def er_to_cos(Ex, ED, mx, MNuc):
    """Er_to_theta's acos argument. Stock writes the neutron mass `mn` in two of the terms whatever the nucleon
    (kept): on a neutron the window's ends are at cos 1 (the Delta forward), on a proton slightly below."""
    m = _xp(Ex)
    return ((2 * ED * MNuc + 2 * ED * Ex - 2 * Ex * MN - MDELTA * MDELTA - MN * MN)
            / (2 * m.sqrt(ED * ED - MDELTA * MDELTA) * m.sqrt(Ex * Ex - mx * mx)))


def er_to_theta(Ex, ED, mx, MNuc):
    """Er_to_theta: the Delta's angle to the DM, NaN where the argument rounds beyond [-1, 1] (as stock's acos) on
    the host and in float64; float32 clips."""
    x = er_to_cos(Ex, ED, mx, MNuc)
    if isinstance(x, float):
        return math.acos(x) if -1.0 <= x <= 1.0 else math.nan
    if x.dtype == jnp.float32:
        x = jnp.clip(x, -1.0, 1.0)  # float32 rounding at the window's ends; float64 is left as stock
    return jnp.arccos(x)


def _triangle2(m1, m2, m3):
    return m1 ** 4 + m2 ** 4 + m3 ** 4 - 2 * (m1 * m2) ** 2 - 2 * (m1 * m3) ** 2 - 2 * (m2 * m3) ** 2


def dsigma(En, ER, mx, mA, alphaprime, kappa, mN, ff, branch):
    """dsigma_dER_N: dsigma/dER on a nucleon of mass mN, times the final-state branching."""
    m = _xp(En)
    D2, N2, x2 = MDELTA ** 2, mN ** 2, mx ** 2
    t = D2 - 2 * ER * mN + N2  # -Q^2
    u = -D2 + 2 * ER * mN - N2 + 4 * x2
    num = (2 * D2 * t * (t - 4 * x2) + D2 ** 2 * u + mN ** 4 * u - 2 * N2 * (2 * D2 - 2 * ER * mN + N2) * u
           + t * (t * u + (-2 * ER * mN - 2 * x2 + 2 * (2 * En * mN + N2 + x2)) ** 2))
    q2 = -D2 + 2 * ER * mN - N2
    g = GM(q2, ff)
    den = (2.0 * mN * (mA ** 2 - D2 + 2 * ER * mN - N2) ** 2 * (q2 + (MDELTA + mN) ** 2)
           * _triangle2(m.sqrt(2 * En * mN + N2 + x2), mx, mN))
    return -(alphaEM * alphaprime * (MDELTA + mN) ** 2 * num * pi * kappa ** 2 * g ** 2) / den * branch


def edm_kinetic_min(mx, mN):
    """Edm_kinetic_min: the lowest DM energy (total) that makes a Delta on a nucleon of mass mN."""
    return (MDELTA ** 2 + 2 * MDELTA * mx - mN * mN) / (2 * mN)


# --- tables (generate_cross_sections) ----------------------------------------------------------------------------

def _table_point(E, mdm, mV, alD, kap, mN, ff, branch):
    lo, hi = er_min(E, mdm, mN), er_max(E, mdm, mN)
    if hi <= lo:
        return 0.0, 0.0

    def f(x):
        return dsigma(E, x, mdm, mV, alD, kap, mN, ff, branch)

    def flim(x):  # lim_func_wrapper: 0 outside [lo, hi], -f inside
        return 0.0 if (x < lo or x > hi) else -1.0 * f(x)
    total = double_exponential_adapt(f, lo, hi, 100, 0.1, 1e-4)
    a, b, c = mnbrak(lo, (hi + lo) / 2, flim)  # prep_ab: a = ER_min, b = the window's middle
    return total, -1.0 * golden(a, b, c, flim, 1e-10, 1e-20)


def tables(mdm, mV, alD, kap, e_min, e_max, e_res, ff, branch):
    """(grid, sigma (2, n), maxima (2, n)), proton row 0 and neutron row 1, as float64 arrays."""
    grid = energy_grid(e_min + e_res, e_max, e_res)
    if len(grid) < 2:
        raise ValueError(f"Pion_Inelastic: fewer than two DM energies in ({e_min:g}, {e_max:g}] at resolution "
                         f"{e_res:g} (stock's interpolation divides by zero or reads past its table)")
    sig = np.zeros((2, len(grid)))
    mx = np.zeros((2, len(grid)))
    for j, E in enumerate(grid):  # stock: proton then neutron at each energy
        for i, mN in enumerate((MP, MN)):
            sig[i, j], mx[i, j] = _table_point(E, mdm, mV, alD, kap, mN, ff, branch)
    return np.array(grid), sig, mx


@dataclass(frozen=True)
class PionInelastic:
    m_dm: float
    m_v: float
    kappa: float
    alpha_d: float
    branch: float
    e_min: float  # Edmmin: the table's xmin and the probability's threshold
    x_max: float
    x_res: float
    t_min: float  # the pion's kinetic-energy cut (strict)
    t_max: float
    sig: object  # (2, n + 1), with stock's trailing 0
    mx: object
    dens: object  # (2,) proton and neutron number densities (per cm^3)
    ff: FormFactor
    min_angle: float = 0.0
    max_angle: float = 2.1 * pi
    charged: bool = False


jax.tree_util.register_dataclass(PionInelastic, data_fields=[f.name for f in fields(PionInelastic)
                                                             if f.name != "charged"], meta_fields=["charged"])


def build(card, dtype=None):
    charged, branch = VARIANTS[card.signal_channel]
    e_res = card.get("dm_energy_resolution", 0.1)
    e_max = card.get("max_dm_energy", card.beam_energy)
    e_min = max(card.mass_dm + e_res / 100.0, max(edm_kinetic_min(card.mass_dm, MN), edm_kinetic_min(card.mass_dm, MP)))
    ff = form_factor(dtype=dtype)
    _, sig, mx = tables(card.mass_dm, card.mass_v, card.alpha_d, card.epsilon, e_min, e_max, e_res,
                        form_factor(host=True), branch)
    dens = [sum(m.proton_number * m.number_density for m in card.materials),
            sum(m.neutron_number * m.number_density for m in card.materials)]
    pad = lambda v: jnp.asarray(np.concatenate([v, np.zeros((len(v), 1))], axis=1), dtype=dtype)  # noqa: E731
    return PionInelastic(card.mass_dm, card.mass_v, card.epsilon, card.alpha_d, branch, e_min, e_max,
                         (e_max - e_min) / (sig.shape[1] - 1), card.min_scatter_energy, card.max_scatter_energy,
                         pad(sig), pad(mx), jnp.asarray(np.array(dens, np.float64), dtype=dtype), ff,
                         card.min_scatter_angle, card.max_scatter_angle, charged)


# --- device side -------------------------------------------------------------------------------------------------

def interpolate(sc, table, x, row=None):
    """Linear_Interpolation::Interpolate on the signal's tables: `table` (n + 1,), or (2, n + 1) with `row`."""
    if row is None:
        return _interp_dev(x, sc.e_min, sc.x_max, sc.x_res, table)
    index = (x - sc.e_min) / sc.x_res
    n = table.shape[-1] - 1
    lo_f = jnp.floor(index)
    lo = jnp.clip(lo_f.astype(jnp.int32), 0, n - 1)
    val = (lo_f + 1 - index) * table[row, lo] + (index - lo_f) * table[row, lo + 1]
    return jnp.where((x < sc.e_min) | (x > sc.x_max), 0.0, val)


def xdm(sc, E):
    return [interpolate(sc, sc.sig[i], E) * sc.dens[i] for i in range(2)]


def scatter_probability(sc, E, L):
    """probscatter's prob: 0 below Edmmin, else L (m) x 100 x 3.89e-28 x (sigma_p n_p + sigma_n n_n)."""
    xp, xn = xdm(sc, E)
    return jnp.where(E < sc.e_min, 0.0, convmcm * L * convGeV2cm2 * (xp + xn))


def _p2(E, m):
    return (E - m) * (E + m)


# the rejection loop's second stage: rows still waiting after max_rounds (at most STAGE2_ROWS per block), with
# STAGE2_PROPOSALS proposals per round for up to STAGE2_MAX_ROUNDS rounds (4e7 proposals per row); its keys are
# fold_in(key, STAGE2_KEY + round), apart from the first stage's rounds
STAGE2_ROWS, STAGE2_PROPOSALS, STAGE2_MAX_ROUNDS, STAGE2_KEY = 64, 4096, 10_000, 1 << 24
PROPOSALS = 8  # the first stage's proposals per row and round


def er_support_max(mN, ff):
    """The highest ER where dsigma can be nonzero: G_M is 0 above the file's last Q^2, Q^2 = 2 m_N ER - m_N^2 -
    M_Delta^2; with a 1e-12 margin, so that rounding at the edge cannot cut the support."""
    return (ff.q2_max + mN * mN + MDELTA ** 2) / (2 * mN) * (1 + 1e-12)


def recoil(sc, key, key_choice, key_phi, key_charge, key_decay, dm, live, max_rounds=10_000):
    """probscatter(det, DM, pion, Delta, Nucleon) after its accept, scatterevent and the Delta's decay, for each
    candidate DM. Returns (pion, Recoil_DM, Delta, nucleon four-momenta, species (SPECIES), passes the cuts,
    done). Only `live` rows (prob > 0) are sampled; `done` is False only for a row whose rejection loop ran out of
    rounds and the second stage's (STAGE2_*). Random numbers: the nucleon choice, (ER, accept) pairs, phi, the
    pion charge, the decay angles, each from its own key.

    Stock draws ER uniform on [ER_min, ER_max] and accepts with dsigma / bar until one is accepted (no limit). The
    port draws on [ER_min, min(ER_max, er_support_max)] (above it dsigma is exactly 0, so stock never accepts there:
    the same law) and PROPOSALS per row and round, taking the first accepted (the same independent proposals and
    test); at 120 GeV this lifts the acceptance per proposal from ~4e-4 to a few 1e-3."""
    from . import decay, rng
    from .kinematics import phi, rotate_y, rotate_z, theta
    E = dm[:, 0]
    k = dm.shape[0]
    xp, xn = xdm(sc, E)
    struck = jnp.where(xp / (xn + xp) >= jax.random.uniform(key_choice, (k,), dtype=rng.FLOAT), 0, 1)
    mN = jnp.where(struck == 0, MP, MN).astype(dm.dtype)
    lo, hi = er_min(E, sc.m_dm, mN), er_max(E, sc.m_dm, mN)
    scattered = live & ~(lo >= hi)

    def dsig(x):
        return dsigma(E, x, sc.m_dm, sc.m_v, sc.alpha_d, sc.kappa, mN, sc.ff, sc.branch)
    bar = jnp.maximum(dsig(lo), interpolate(sc, sc.mx, E, struck))

    def cond(st):
        _, done, r = st
        return jnp.any(~done) & (r < max_rounds)

    top = jnp.minimum(hi, er_support_max(mN, sc.ff))

    def propose(r, rows, P, lo_, top_, E_, mN_, bar_):
        u = jax.random.uniform(jax.random.fold_in(key, r), (rows, P, 2), dtype=rng.FLOAT)
        x = lo_[:, None] + (top_ - lo_)[:, None] * u[..., 0]
        f = dsigma(E_[:, None], x, sc.m_dm, sc.m_v, sc.alpha_d, sc.kappa, mN_[:, None], sc.ff, sc.branch)
        acc = f / bar_[:, None] > u[..., 1]
        return jnp.take_along_axis(x, jnp.argmax(acc, axis=1)[:, None], 1)[:, 0], acc.any(axis=1)

    def body(st):
        xe, done, r = st
        x, any_acc = propose(r, k, PROPOSALS, lo, top, E, mN, bar)
        acc = ~done & any_acc
        return jnp.where(acc, x, xe), done | acc, r + 1

    xe, done, _ = jax.lax.while_loop(cond, body, (jnp.where(scattered, lo, MDELTA + 1.0), ~scattered, 0))
    # the few rows still waiting (a DM just above the proton's threshold, where the window and dsigma go to 0 but
    # the shifted table's bar does not: acceptance down to ~1e-7) continue with many proposals per round, each row
    # taking its first accepted one: the same independent uniform proposals and test, so the same law as stock's
    # loop, at a cost that does not scale with the block's other rows
    slots = jnp.nonzero(~done, size=STAGE2_ROWS, fill_value=k)[0]
    sv = jnp.minimum(slots, k - 1)
    s_lo, s_top, s_E, s_mN, s_bar = lo[sv], top[sv], E[sv], mN[sv], bar[sv]

    def cond2(st):
        _, d2, r = st
        return jnp.any(~d2) & (r < STAGE2_MAX_ROUNDS)

    def body2(st):
        x2, d2, r = st
        x, any_acc = propose(STAGE2_KEY + r, STAGE2_ROWS, STAGE2_PROPOSALS, s_lo, s_top, s_E, s_mN, s_bar)
        hit = ~d2 & any_acc
        return jnp.where(hit, x, x2), d2 | hit, r + 1

    live2 = slots < k
    x2, d2, _ = jax.lax.while_loop(cond2, body2, (xe[sv], ~live2 | done[sv], 0))
    xe = xe.at[slots].set(x2, mode="drop")
    done = done.at[slots].set(d2, mode="drop")
    th = er_to_theta(E, xe, sc.m_dm, mN)
    ph = jax.random.uniform(key_phi, (k,), dtype=rng.FLOAT) * 2 * pi
    pD = jnp.sqrt(_p2(xe, MDELTA) if dm.dtype == jnp.float32 else xe * xe - MDELTA ** 2)
    px, py, pz = pD * jnp.sin(th) * jnp.cos(ph), pD * jnp.sin(th) * jnp.sin(ph), jnp.cos(th) * pD
    d4 = jnp.stack([jnp.sqrt(MDELTA ** 2 + px * px + py * py + pz * pz), px, py, pz], axis=-1)
    d4 = rotate_z(rotate_y(d4, theta(dm)), phi(dm))
    if sc.charged:  # Flat() > 1/3: pi0; else a charged pion and the other nucleon
        charge = ~(jax.random.uniform(key_charge, (k,), dtype=rng.FLOAT) > 1.0 / 3.0)
    else:
        charge = jnp.zeros(k, bool)
    species = (struck + 2 * charge).astype(jnp.int32)
    m_nuc = jnp.where((species == 0) | (species == 3), MP, MN).astype(dm.dtype)
    m_pi = jnp.where(charge, MASS_PION_CHARGED, MPI0).astype(dm.dtype)
    u = jax.random.uniform(key_decay, (k, 2), dtype=rng.FLOAT)
    n4, pi4 = decay.two_body(d4, MDELTA, m_nuc, m_pi, u[:, 0], u[:, 1])
    keep = scattered[:, None]
    d4, n4, pi4 = (jnp.where(keep, v, 0.0) for v in (d4, n4, pi4))
    rp = dm[:, 1:] - d4[:, 1:]
    r4 = jnp.concatenate([jnp.sqrt(sc.m_dm ** 2 + rp[:, 0] ** 2 + rp[:, 1] ** 2 + rp[:, 2] ** 2)[:, None], rp], axis=-1)
    ang = theta(pi4)
    ke = pi4[:, 0] - m_pi
    ok = (((sc.min_angle <= 0) | (ang > sc.min_angle)) & ((sc.max_angle > 2 * pi) | (ang < sc.max_angle))
          & (ke > sc.t_min) & (ke < sc.t_max))
    return pi4, r4, d4, n4, species, scattered & ok, done
