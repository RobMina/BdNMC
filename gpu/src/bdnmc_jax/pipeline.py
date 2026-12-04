"""The pipeline: parent -> decay -> detector -> scatter probability -> recoil electron, per production channel.

Option A of the plan (D3): stock's physics and samplers, batched. Three deviations from stock's event loop, all
needed for batching and all removing an order dependence or a source of noise:
- unweighting is done in two passes, against the maximum scatter probability of the whole run, not a running
  maximum (so the unweighted `se` here is unbiased; stock's is biased high, see gpu-bdnmc-plan.md);
- the trial count is fixed (stock stops at `samplesize` events or `max_trials`);
- a card with several production channels splits its trials among them in proportion to their Vnum (stratified;
  `allocate`), where stock picks a channel at random for each trial with the same probabilities
  (BdNMC_Session.cpp, run loop). The expectation is the same, without the multinomial noise. Each channel is then
  scaled by Vnum_i / n_i and accepted against the one maximum of the whole run, as stock shares one signal
  generator and pMax across channels; the events are in channel order, then block and trial order.

Pass 1 (`block`, jitted) handles BLOCK trials and keeps only the DM that reach the detector ("candidates"), with
their recoil electron, interaction point and acceptance uniform already drawn. Pass 2 (`run`) takes the global
maximum and accepts. Weighted mode is the same pass 1 with every candidate kept, weight = its probability.
"""
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import (axion, branching, brem, card as cardmod, decay, detector, electron, idm, nucleon, offshell, output, parents,
               particle_list, inelastic_nucleon, pion_inelastic, pseudoscalar, rng, scalar)
from . import PRECISION
from .constants import MASS_ELECTRON as Me, MASS_PION_NEUTRAL, MASS_ETA, momega, mphi, mrho, pi, speed_of_light
from .kinematics import momentum, phi, rotate_y, rotate_z, theta


@dataclass(frozen=True)
class Channel:
    name: str
    m_meson: float
    dist: object
    fmax: float
    vnum: float
    m_v: float
    m_dm: float
    # "meson": meson -> gamma V(-> chi chi); "list": the same with parents from a particle_list file;
    # "brem": proton bremsstrahlung V -> chi chi; "scalar": Dark_Scalar's bremsstrahlung scalar, itself the
    # candidate (it decays in the detector)
    kind: str = "meson"
    rows: object = None  # particle_list rows (N, 7), kind "list" only
    offshell: object = None  # offshell.OffShell when the meson decays through V* (meson and list kinds)
    decay_fmax: float = 0.0  # its bar
    mv_gamma: float = 0.0  # m_V Gamma_V in its propagator
    # vector mesons (rho, omega, phi; meson and list kinds): the meson turns into V by mixing, V takes its momentum
    # with mass m_V and decays to chi chi; no photon
    mixing: bool = False
    # dist_mod position_offset (Position_Offset, after the parent distribution): (x, y, z, t) added to the parent's
    # origin, or None
    offset: tuple = None
    # the card's timing_cut (s), 0 for none: each accepted DM counts with min(t_delay / timing_cut, 1)
    timing_cut: float = 0.0
    # brem: test both DM against the detector independently (Two_Body_Decay_Gen, Pseudoscalar_Mediator); False is
    # the Dark_Photon brem's short-circuit (the second DM only when the first misses)
    both_dm: bool = False
    # Inelastic_Dark_Matter (kind "idm"): the channel's idm.Production; Axion_Dark_Photon (kind "adp"):
    # axion.Production (static)
    model: object = None


# Masses, the sampler bars, Vnum, m_V Gamma_V and the list rows are traced leaves under jit (no recompile per mass,
# goal P2); the name, the parent distribution (beam, target and the brem window; a list's path and length), the kind
# and whether the decay is off-shell or by mixing are static.
jax.tree_util.register_dataclass(
    Channel, data_fields=["m_meson", "fmax", "vnum", "m_v", "m_dm", "rows", "decay_fmax", "mv_gamma"],
    meta_fields=["name", "dist", "kind", "offshell", "mixing", "offset", "timing_cut", "both_dm", "model"])


@lru_cache(maxsize=None)
def _envelope(dist):
    return parents.make_envelope(dist)


PARENT_SAMPLERS = ("stock", "envelope")
# Meson channels (Kinetic_Mixing.cpp:133-155): meson mass, Evaluate_Branching_Ratio, the ported distributions.
# Stock also accepts bmpt for eta and the K0 distributions for pi0; those pairs are not validated, so refused.
MESONS = {"pi0_decay": (MASS_PION_NEUTRAL, branching.pi0_channel, ("pi0_sanfordwang", "bmpt")),
          "eta_decay": (MASS_ETA, branching.eta_channel, ("k0_sanfordwang", "bpmt_k0"))}
# Vector mesons (Kinetic_Mixing.cpp:155-175; decay_gen_kinetic_mixing.cpp rho/omega/phi_decay_gen): the parent
# distribution with the vector meson's mass (Dist->set_mass), then meson -> V by mixing. Stock accepts every
# distribution; the port takes the ones validated with them.
VECTORS = {"rho_decay": (mrho, branching.vector_channel(branching.brrho_to_V)),
           "omega_decay": (momega, branching.vector_channel(branching.bromega_to_V)),
           "phi_decay": (mphi, branching.vector_channel(branching.brphi_to_V))}
MESONS |= {name: (m, br, ("pi0_sanfordwang", "bmpt")) for name, (m, br) in VECTORS.items()}


class ClosedChannel(NotImplementedError):
    """A production channel whose branching ratio is 0 at the card's masses (eta_decay with 2 m_chi > m_eta: stock's
    eta_decay_gen sets it to 0 and goes on). A closed pi0_decay is a ValueError instead: stock's pion_decay_gen
    throws and the run stops. A brem channel with 2 m_chi >= m_V is refused (NotImplementedError): stock keeps its
    Vnum and cannot decay the V."""


def setup(card, parent_sampler="stock", closed=None):
    """Build the detector, signal model and channels from a card; refuse what is not ported. `parent_sampler`:
    "stock" (stock's proposal against one bar) or "envelope" (the same law, piecewise bound; parents.Envelope).
    In a card with several channels, a closed one (ClosedChannel) has Vnum 0 and is left out (stock never selects
    it); its production_channel name is appended to `closed` if given. A card whose only channel is closed is
    refused."""
    det_sc = _detector_and_signal(card, parent_sampler)
    multi = len(card.channels) > 1
    chans = []
    for ch in card.channels:
        try:
            chans.append(_channel(card, ch, parent_sampler))
        except ClosedChannel:
            if not multi:
                raise
            if closed is not None:
                closed.append(ch.production_channel)
    if not chans:
        raise ClosedChannel("every production channel is closed at these masses")
    return det_sc + (chans,)


def _detector_and_signal(card, parent_sampler):
    if parent_sampler not in PARENT_SAMPLERS:
        raise ValueError(f"parent_sampler {parent_sampler!r} not in {PARENT_SAMPLERS}")
    if card.model not in ("Dark_Photon", "Dark_Photon_DM", "Pseudoscalar_Mediator", "Dark_Scalar",
                          "Inelastic_Dark_Matter", "Axion_Dark_Photon"):
        raise NotImplementedError(f"model {card.model}")
    if card.model == "Axion_Dark_Photon":
        if card.signal_channel not in axion.SIGNALS:
            raise NotImplementedError(f"Axion_Dark_Photon with signal channel {card.signal_channel}")
        return detector.from_card(card), _adp_signal(card, _adp_model(card))
    if card.model == "Inelastic_Dark_Matter":
        if card.signal_channel not in idm.SIGNALS:
            raise NotImplementedError(f"Inelastic_Dark_Matter with signal channel {card.signal_channel}")
        md, bars = _idm_model(card)
        return detector.from_card(card), _idm_signal(card, md, bars)
    if card.model == "Dark_Scalar":
        if card.signal_channel != scalar.SIGNAL_CHANNEL:  # Scalar_Mediator::Prepare_Signal_Channel knows only this one
            raise NotImplementedError(f"Dark_Scalar with signal channel {card.signal_channel}")
        return detector.from_card(card), scalar.build(card)
    if card.model == "Pseudoscalar_Mediator":
        if card.signal_channel != "NCE_electron":  # Pseudoscalar::Prepare_Signal_Channel knows only this one
            raise NotImplementedError(f"Pseudoscalar_Mediator with signal channel {card.signal_channel}")
        mchi, ma, gchi, gq, ge = pseudoscalar.params(card)
        return detector.from_card(card), pseudoscalar.PseudoscalarElectron(
            mchi, ma, gchi, ge, card.min_scatter_energy, card.max_scatter_energy, card.min_scatter_angle,
            card.max_scatter_angle)
    if card.signal_channel not in ("NCE_electron", "NCE_nucleon", "NCE_nucleon_baryonic", *pion_inelastic.VARIANTS,
                                   *inelastic_nucleon.CHANNELS):
        raise NotImplementedError(f"signal channel {card.signal_channel}")
    det = detector.from_card(card)
    if card.signal_channel in ("NCE_nucleon", "NCE_nucleon_baryonic"):
        return det, _nucleon_signal(card)
    if card.signal_channel in pion_inelastic.VARIANTS:
        return det, _nucleon_signal(card, pion_inelastic.build)
    if card.signal_channel in inelastic_nucleon.CHANNELS:
        return det, _nucleon_signal(card, inelastic_nucleon.build)
    sc = electron.ElectronScatter(card.mass_dm, card.mass_v, card.epsilon, card.alpha_d,
                                  card.min_scatter_energy, card.max_scatter_energy,
                                  card.min_scatter_angle, card.max_scatter_angle)
    return det, sc


_NUCLEON_CACHE = {}


def _nucleon_signal(card, build=nucleon.build):
    """nucleon.build (or pion_inelastic.build), cached on everything its tables depend on (they take seconds to build
    on the host)."""
    key = (card.mass_dm, card.mass_v, card.epsilon, card.alpha_d, card.min_scatter_energy, card.max_scatter_energy,
           card.min_scatter_angle, card.max_scatter_angle, card.get("dm_energy_resolution", 0.1),
           card.get("max_dm_energy", card.beam_energy),
           tuple((m.proton_number, m.neutron_number, m.number_density, m.mass) for m in card.materials),
           card.keymap.get("coherent") == "true", card.signal_channel, card.keymap.get("scatter_dist_filename"),
           PRECISION)
    if key not in _NUCLEON_CACHE:
        _NUCLEON_CACHE[key] = build(card)
    return _NUCLEON_CACHE[key]


def _channel(card, ch, parent_sampler):
    """One production-channel block of the card as a Channel, with its position offset and the card's timing cut;
    refuses what is not ported."""
    chan = _channel_body(card, ch, parent_sampler)
    off = _offset(ch)
    if off is not None or card.timing_cut > 0:
        chan = dataclasses.replace(chan, offset=off, timing_cut=float(max(card.timing_cut, 0.0)))
    return chan


def _offset(ch):
    """Model.cpp: each `dist_mod position_offset` block adds a Position_Offset to the parent distribution, which
    adds its (x, y, z, t) to the parent's origin after sampling; other dist_mod names are ignored, as in stock. The
    offsets are read with stoi (Parameter.cpp), so 1.7 is 1 and -0.5 is 0 (card.py). None when there is none."""
    mods = [o for name, o in ch.dist_mods if name == "position_offset"]
    if not mods:
        return None
    return tuple(float(sum(o.get(k, 0) for o in mods)) for k in ("x-offset", "y-offset", "z-offset", "t-offset"))


def _channel_body(card, ch, parent_sampler):
    if card.model == "Inelastic_Dark_Matter":
        return _idm_channel(card, ch, parent_sampler)
    if card.model == "Axion_Dark_Photon":
        return _adp_channel(card, ch, parent_sampler)
    if card.model == "Pseudoscalar_Mediator":
        return _pseudoscalar_channel(card, ch, parent_sampler)
    if card.model == "Dark_Scalar":
        return _scalar_channel(card, ch, parent_sampler)
    if ch.production_channel in ("V_decay", "Brem_V") and ch.production_distribution == "proton_brem":
        return _brem_channel(card, ch, parent_sampler)
    if ch.production_channel not in MESONS:
        raise NotImplementedError(f"channel {ch.production_channel} with {ch.production_distribution}")
    m_meson, channel_br, dists = MESONS[ch.production_channel]
    if ch.production_distribution not in dists + ("particle_list",):
        raise NotImplementedError(f"{ch.production_channel} with {ch.production_distribution}")
    br, off = channel_br(card.mass_v, card.mass_dm, card.epsilon, card.alpha_d)
    if br <= 0:  # eta with 2 m_chi > m_eta; a vector meson outside its m_V window or with m_V <= 2 m_chi
        raise ClosedChannel(f"{ch.production_channel} has branching ratio 0 at m_V {card.mass_v:g}, "
                            f"m_chi {card.mass_dm:g}")
    dec = {}
    if ch.production_channel in VECTORS:
        if parent_sampler != "stock":
            raise NotImplementedError("parent_sampler 'envelope' is not validated for the vector mesons")
        dec = {"mixing": True}
    elif not branching.uses_on_shell_decay(off, card.mass_v, card.mass_dm, m_meson):
        osh = offshell.OffShell("pi0" if ch.production_channel == "pi0_decay" else "eta")
        mvg = offshell.mv_gamma(card.mass_v, card.mass_dm, card.epsilon, card.alpha_d)
        dec = {"offshell": osh, "decay_fmax": osh.find_fmax(card.mass_v, card.mass_dm, mvg), "mv_gamma": mvg}
    vnum = br * card.pot * ch.meson_per_pi0 * card.pi0_per_pot  # Kinetic_Mixing.cpp:141
    if ch.production_distribution == "particle_list":
        return _list_channel(ch, parent_sampler, m_meson, vnum, card, dec)
    dist, fmax = _meson_dist(card, ch)
    if parent_sampler == "envelope":
        dist, fmax = _envelope(dist), 1.0
    return Channel(ch.production_channel, m_meson, dist, float(fmax), vnum, card.mass_v, card.mass_dm, **dec)


def _meson_dist(card, ch):
    """The analytic parent distribution of a meson channel and its bar: Sanford-Wang (with any parameter files) or
    BMPT (with max_meson_momentum)."""
    if ch.production_distribution in ("pi0_sanfordwang", "k0_sanfordwang"):
        kind = "pi0" if ch.production_distribution == "pi0_sanfordwang" else "k0"
        if ch.param_files:
            params = {}
            for path in ch.param_files:
                cardmod.parse_parameter_file(path, params)
            dist = parents.SanfordWang.from_params(kind, params)
        else:
            dist = parents.SanfordWang() if kind == "pi0" else parents.SanfordWang.k0()
        fmax = dist.fmax
    elif ch.production_distribution in ("bmpt", "bpmt_k0"):
        # stock reads a parameter file for every distribution but only Sanford-Wang uses it (ignored here too)
        dist = parents.BMPT(card.beam_energy, card.target_mass_number,
                            choice="pi0" if ch.production_distribution == "bmpt" else "k0",
                            p_cap=ch.max_meson_momentum if ch.max_meson_momentum > 0 else -1.0)
        if dist.p_cap > 0 and dist.p_cap > dataclasses.replace(dist, p_cap=-1.0).p_max:
            raise NotImplementedError(f"max_meson_momentum {dist.p_cap:g} above BMPT's kinematic limit "
                                      f"{dataclasses.replace(dist, p_cap=-1.0).p_max:g} GeV (stock's theta loop "
                                      "never ends there)")
        fmax = dist.find_fmax()
    else:
        raise NotImplementedError(f"distribution {ch.production_distribution}")
    return dist, fmax


def allocate(n_trials, vnums):
    """Trials per channel in proportion to Vnum, summing to n_trials (largest remainder; ties to the earlier
    channel). One channel gets every trial."""
    total = sum(vnums)
    if len(vnums) == 1:
        return [n_trials]
    if total <= 0:
        raise ValueError("no channel has a positive Vnum")
    exact = [n_trials * v / total for v in vnums]
    n = [int(e) for e in exact]
    for i in sorted(range(len(n)), key=lambda i: (n[i] - exact[i], i))[:n_trials - sum(n)]:
        n[i] += 1
    return n


def _list_channel(ch, parent_sampler, m_meson, vnum, card, dec):
    """Meson decay with parents from `particle_list_file` (Model.cpp:131-146; particle_list.py)."""
    if parent_sampler != "stock":
        raise NotImplementedError("parent_sampler applies to the analytic distributions, not to particle_list")
    if "particle_list_file" not in ch.raw:
        raise ValueError("particle_list_file undefined for production_distribution particle_list")
    position = ch.raw.get("particle_list_position", "").lower() == "true"  # Parameter.cpp:239
    dist, rows = particle_list.load(ch.raw["particle_list_file"], position)
    return Channel(ch.production_channel, m_meson, dist, 0.0, vnum, card.mass_v, card.mass_dm, kind="list",
                   rows=jnp.asarray(rows), **dec)


def _brem_channel(card, ch, parent_sampler):
    """V_decay with production_distribution proton_brem (Kinetic_Mixing.cpp:186-198): Vnum = V_prod_rate x POT.
    With parent_sampler "envelope" the dist is a brem.BremEnvelope and `fmax` holds its per-mass tables (traced
    arrays of a fixed shape, so a new m_V does not recompile)."""
    if 2 * card.mass_dm >= card.mass_v:
        raise NotImplementedError("V -> chi chi is closed (2 m_chi >= m_V)")
    dist = brem.ProtonBrem(card.beam_energy, ch.zmin, ch.zmax, ch.ptmin, ch.ptmax)
    dist.check()
    vnum = dist.v_prod_rate(card.epsilon, card.mass_v) * card.pot
    if parent_sampler == "envelope":
        env = brem.BremEnvelope(dist)
        dist, fmax = env, env.tables(card.mass_v)
    else:
        fmax = float(dist.find_fmax(card.mass_v))
    return Channel("Dark_Bremsstrahlung", card.mass_v, dist, fmax, vnum, card.mass_v, card.mass_dm, kind="brem")


def _pseudoscalar_channel(card, ch, parent_sampler):
    """Pseudoscalar::Prepare_Production_Channel: Proton_Bremsstrahlung only (Drell_Yan is commented out in stock),
    with any production_distribution Model.cpp makes a BeamDistribution for; Vnum = rate x POT."""
    if ch.production_channel != "Proton_Bremsstrahlung":
        raise NotImplementedError(f"Pseudoscalar_Mediator with production channel {ch.production_channel}")
    if ch.production_distribution not in ("proton_beam", "proton_brem", "proton_brem_baryonic"):
        raise ValueError(f"production_distribution {ch.production_distribution!r}: stock's Model.cpp throws "
                         "(Proton_Bremsstrahlung needs a beam distribution, e.g. proton_beam)")
    if parent_sampler != "stock":
        raise NotImplementedError("parent_sampler 'envelope' is not validated for Pseudoscalar_Mediator")
    mchi, ma, _, gq, _ = pseudoscalar.params(card)
    if ma < 2 * mchi:
        raise NotImplementedError("Pseudoscalar_Mediator with m_a < 2 m_chi (stock: a -> two neutrinos with a lifetime)")
    dist = pseudoscalar.PseudoscalarBrem(card.beam_energy, ch.zmin, ch.zmax, ch.ptmin, ch.ptmax, g_quark=gq)
    dist.check()
    vnum = dist.v_prod_rate(None, ma) * card.pot
    fmax = float(dist.find_fmax(ma))
    return Channel("Proton_Bremsstrahlung_Pseudoscalar", ma, dist, fmax, vnum, ma, mchi, kind="brem", both_dm=True)


def _scalar_channel(card, ch, parent_sampler):
    """Scalar_Mediator::Prepare_Production_Channel: proton_brem only, with a BeamDistribution parent; Vnum =
    Generic_Bremsstrahlung's rate / sigma_pp(2 m_p (E + 2 m_p)) x POT. Refused (not validated): a position offset
    (stock's Generic_Bremsstrahlung would not carry it to the scalar, which starts at the origin), a timing cut, the
    envelope sampler."""
    if ch.production_channel != "proton_brem":
        raise NotImplementedError(f"Dark_Scalar with production channel {ch.production_channel}")
    if ch.production_distribution not in ("proton_beam", "proton_brem", "proton_brem_baryonic"):
        raise ValueError(f"production_distribution {ch.production_distribution!r}: stock's Model.cpp throws "
                         "(proton_brem needs a beam distribution, e.g. proton_beam)")
    if parent_sampler != "stock":
        raise NotImplementedError("parent_sampler 'envelope' is not validated for Dark_Scalar")
    if _offset(ch) is not None or card.timing_cut > 0:
        raise NotImplementedError("Dark_Scalar with a position_offset or a timing_cut is not validated")
    m_s, _, eps_q, _ = scalar.params(card)
    dist = scalar.ScalarBrem(card.beam_energy, ch.zmin, ch.zmax, ch.ptmin, ch.ptmax, eps_q=eps_q)
    dist.check()
    vnum = dist.v_prod_rate(None, m_s) * card.pot
    fmax = float(dist.find_fmax(m_s))
    return Channel("Dark_Bremsstrahlung_Scalar", m_s, dist, fmax, vnum, m_s, m_s, kind="scalar")


_IDM_CACHE = {}


def _idm_model(card):
    """idm.model and the chi_2 -> l l chi_1 bars, cached on the model parameters (the widths are integrals)."""
    key = idm.params(card)
    if key not in _IDM_CACHE:
        md = idm.model(*key)
        _IDM_CACHE[key] = (md, idm.ll_bars(md))
    return _IDM_CACHE[key]


def _idm_signal(card, md, bars):
    """idm.build_signal, cached on everything its tables depend on."""
    key = ("signal", idm.params(card), card.signal_channel, card.keymap.get("coherent"),
           card.keymap.get("kinetic_energy_cut"), card.min_scatter_energy, card.max_scatter_energy,
           card.min_scatter_angle, card.max_scatter_angle, card.get("dm_energy_resolution", 0.1),
           card.get("max_dm_energy", card.beam_energy),
           tuple((m.proton_number, m.neutron_number, m.electron_number, m.number_density, m.mass)
                 for m in card.materials), PRECISION)
    if key not in _IDM_CACHE:
        _IDM_CACHE[key] = idm.build_signal(card, md, bars)
    return _IDM_CACHE[key]


IDM_DISTS = {"pi0_decay": ("pi0_sanfordwang", "bmpt"), "eta_decay": ("k0_sanfordwang", "bpmt_k0")}


def _idm_channel(card, ch, parent_sampler):
    """Inelastic_Dark_Matter::Prepare_Production_Channel: pi0_decay and eta_decay (on- or off-shell, Vnum = the
    three-body branching ratio x POT x meson_per_pi0 x pi0_per_POT), V_decay with proton_brem (Vnum = rate x POT).
    Refused (not validated): particle_list and the other parent distributions, V_decay without proton_brem
    (num_per_pot), position offsets, timing cuts, the envelope sampler."""
    md, bars = _idm_model(card)
    nce = card.signal_channel != idm.DM2_DECAY
    if parent_sampler != "stock":
        raise NotImplementedError("parent_sampler 'envelope' is not validated for Inelastic_Dark_Matter")
    if _offset(ch) is not None or card.timing_cut > 0:
        raise NotImplementedError("Inelastic_Dark_Matter with a position_offset or a timing_cut is not validated")
    common = {"mA": md.mA, "wA": md.wA, "tauA": idm.hbar / md.wA, "m1": md.m1, "m2": md.m2, "alpha_d": md.alpha_d,
              "eps": md.eps, "chain": nce and md.dm2_width > 0,
              "tau2": idm.hbar / md.dm2_width if md.dm2_width > 0 else 0.0, "w_ll": md.w_ll, "bars_ll": bars}
    if ch.production_channel in idm.MESONS:
        if ch.production_distribution not in IDM_DISTS[ch.production_channel]:
            raise NotImplementedError(f"Inelastic_Dark_Matter {ch.production_channel} with "
                                      f"{ch.production_distribution}")
        key = ("meson", idm.params(card), ch.production_channel)
        if key not in _IDM_CACHE:
            _IDM_CACHE[key] = idm.meson_channel(md, ch.production_channel)
        br3, _, off = _IDM_CACHE[key]
        if br3 <= 0:  # m1 + m2 > m_meson: stock sets Vnum 0 (Do_Nothing_Gen)
            raise ClosedChannel(f"{ch.production_channel} is closed (m1 + m2 > the meson mass)")
        _, m_meson, width, _ = idm.MESONS[ch.production_channel]
        bar = 0.0
        if off:
            bkey = ("meson_bar", idm.params(card), ch.production_channel)
            if bkey not in _IDM_CACHE:
                _IDM_CACHE[bkey] = idm.find_bar(idm.meson_amp(md, m_meson), m_meson, md.m1, md.m2, 0.0,
                                                breaks=idm._peak_breaks(md.mA, md.wA))
            bar = _IDM_CACHE[bkey]
        pr = idm.Production("offshell" if off else "onshell", m_meson, idm.hbar / width,
                            chi1_candidate=nce and not off, bar_meson=bar, **common)
        dist, fmax = _meson_dist(card, ch)
        vnum = br3 * card.pot * ch.meson_per_pi0 * card.pi0_per_pot  # Inelastic_Dark_Matter.cpp:415
        return Channel(ch.production_channel, m_meson, dist, float(fmax), vnum, md.mA, md.m1, kind="idm", model=pr)
    if ch.production_channel == "V_decay" and ch.production_distribution == "proton_brem":
        if md.mA < md.m1 + md.m2:
            raise NotImplementedError("A' -> chi_1 chi_2 is closed (m_A < m1 + m2): stock's Two_Body_Decay_Gen throws")
        dist = brem.ProtonBrem(card.beam_energy, ch.zmin, ch.zmax, ch.ptmin, ch.ptmax)
        dist.check()
        vnum = dist.v_prod_rate(card.epsilon, md.mA) * card.pot  # Inelastic_Dark_Matter.cpp:449, no BR(A' -> chi chi)
        pr = idm.Production("brem", 0.0, 0.0, chi1_candidate=nce, bar_meson=0.0, **common)
        return Channel("Dark_Bremsstrahlung", md.mA, dist, float(dist.find_fmax(md.mA)), vnum, md.mA, md.m1,
                       kind="idm", model=pr)
    raise NotImplementedError(f"Inelastic_Dark_Matter with {ch.production_channel} and {ch.production_distribution}")


_ADP_CACHE = {}


def _adp_model(card):
    key = axion.params(card)
    if key not in _ADP_CACHE:
        _ADP_CACHE[key] = axion.model(*key)
    return _ADP_CACHE[key]


def _adp_signal(card, md):
    """axion.build_signal, cached on everything its tables depend on."""
    key = ("signal", axion.params(card), card.signal_channel, card.keymap.get("kinetic_energy_cut"),
           card.min_scatter_energy, card.max_scatter_energy, card.min_scatter_angle, card.max_scatter_angle,
           card.get("dm_energy_resolution", 0.1), card.get("max_dm_energy", card.beam_energy),
           tuple((m.electron_number, m.number_density) for m in card.materials), PRECISION)
    if key not in _ADP_CACHE:
        _ADP_CACHE[key] = axion.build_signal(card, md)
    return _ADP_CACHE[key]


def _adp_channel(card, ch, parent_sampler):
    """Axion_Dark_Photon::Prepare_Production_Channel: pi0_decay and eta_decay (meson -> gamma a A', Vnum = the
    Riemann-sum branching ratio x POT x meson_per_pi0 x pi0_per_POT), brem_dp and brem_axion (the card's parent
    distribution with the particle's mass, Vnum = POT x num_per_pot) and Reactor_Production (DP decay signals, Vnum =
    POT). Refused: what gives stock zero signal (brem_dp or brem_axion with a DP decay signal) or fails
    (Reactor_Production with Electron_Scatter), brem and reactor distributions other than bmpt (not validated),
    position offsets, timing cuts, the envelope sampler."""
    md = _adp_model(card)
    nce = card.signal_channel == axion.ELECTRON
    pc = ch.production_channel
    if parent_sampler != "stock":
        raise NotImplementedError("parent_sampler 'envelope' is not validated for Axion_Dark_Photon")
    if _offset(ch) is not None or card.timing_cut > 0:
        raise NotImplementedError("Axion_Dark_Photon with a position_offset or a timing_cut is not validated")
    common = {"ma": md.ma, "mA": md.mA, "g": md.g, "tauA": md.tauA}
    if pc in axion.MESONS:
        if ch.production_distribution not in axion.MESON_DISTS[pc]:
            raise NotImplementedError(f"Axion_Dark_Photon {pc} with {ch.production_distribution}")
        key = ("meson", axion.params(card), pc)
        if key not in _ADP_CACHE:
            m_meson = axion.MESONS[pc][1]
            br = axion.meson_br(md, pc)
            bar = idm.find_bar(axion.meson_amp(md, m_meson), m_meson, 0.0, md.ma, md.mA) if br > 0 else 0.0
            _ADP_CACHE[key] = (br, bar)
        br, bar = _ADP_CACHE[key]
        if br <= 0:  # m_a + m_A > m_meson: stock sets Vnum 0 (Do_Nothing_Gen)
            raise ClosedChannel(f"{pc} is closed (m_a + m_A > the meson mass)")
        m_meson = axion.MESONS[pc][1]
        pr = axion.Production("meson", m_meson, chain=nce and md.width > 0, photon_tested=False,
                              axion_candidate=nce, dp_candidate=True, bar_meson=bar, **common)
        dist, fmax = _meson_dist(card, ch)
        vnum = br * card.pot * ch.meson_per_pi0 * card.pi0_per_pot  # Axion_Dark_Photon.cpp:232
        return Channel(pc, m_meson, dist, float(fmax), vnum, md.mA, md.ma, kind="adp", model=pr)
    if pc in axion.BREM or pc == axion.REACTOR:
        if ch.production_distribution != "bmpt":
            raise NotImplementedError(f"Axion_Dark_Photon {pc} with {ch.production_distribution} (validated: bmpt)")
        if pc == axion.REACTOR:
            if nce:
                raise NotImplementedError("Reactor_Production with Electron_Scatter: stock's "
                                          "Prepare_Production_Channel fails")
            pr = axion.Production("reactor", 0.0, chain=False, photon_tested=False, axion_candidate=False,
                                  dp_candidate=True, bar_meson=0.0, **common)
            m_part, vnum = md.mA, card.pot
        else:
            if not nce:
                raise NotImplementedError(f"{pc} with {card.signal_channel}: stock decays (brem_dp) or never makes "
                                          "(brem_axion) the A', so its signal is 0")
            if pc == "brem_dp":
                chain = md.width > 0
                pr = axion.Production("brem_dp", 0.0, chain=chain, photon_tested=True, axion_candidate=False,
                                      dp_candidate=not chain, bar_meson=0.0, **common)
                m_part = md.mA
            else:
                pr = axion.Production("brem_axion", 0.0, chain=False, photon_tested=False, axion_candidate=True,
                                      dp_candidate=False, bar_meson=0.0, **common)
                m_part = md.ma
            vnum = card.pot * cardmod.stod(ch.raw.get("num_per_pot", "0"))
            if vnum <= 0:
                raise ValueError(f"{pc} with num_per_pot 0: stock's Vnum is 0 (no DM production expected)")
        dist, fmax = _meson_dist(card, ch)
        return Channel(pc, m_part, dist, float(fmax), vnum, md.mA, md.ma, kind="adp", model=pr)
    raise NotImplementedError(f"Axion_Dark_Photon with {pc}")


def _adp_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap):
    """Pass 1 for one Axion_Dark_Photon block, as _idm_block: the parents (meson, or the brem / reactor particle
    with its mass), the production chain (axion.produce), its candidates (axion.N_SLOTS per trial in stock's list
    order axion.SLOTS) and their signal probabilities; for those that reach the detector, the scatter
    (Electron_Scatter: channel, recoils, interaction point; a scattered axion's Recoil_Dark_Photon decay for the
    output) or the A''s decay (DP_gamma_a_Decay, DP_e_ep_a_Decay: vertex, products), drawn ahead of the accept.
    `electron` is the recoil electron or the first decay product (`lepton2` the second, `recoil_dm` the third, the
    axion of e e a); `recoil_dm` the outgoing particle after a scatter."""
    pr = ch.model
    n, K = rng.BLOCK, axion.N_SLOTS
    key = rng.block_key(seed, chan_index, block_index)
    par, pinfo = parents.sample_block(ch.dist, key, n, ch.fmax, ch.m_meson)
    ev, dinfo, cand = axion.produce(pr, key, par, det)
    valid = jnp.tile(jnp.arange(n) < n_valid, K)
    L, state = cand["L"], cand["state"]
    hit = (L > 0) & valid
    if sc.kind == "nce":
        prob = jnp.where(hit, idm.scatter_channels(sc.tt, sc.lens, state, cand["dm"][:, 0], L).sum(0), 0.0)
    else:
        prob = axion.dp_probability(sc, cand["dm"], hit, cand["t_in"], cand["t_out"])
    idx = jnp.nonzero(hit, size=cap, fill_value=K * n)[0]
    count = jnp.sum(hit)
    safe = jnp.minimum(idx, K * n - 1)
    trial = safe % n
    cdm, corig, ct_in, ct_out, cst, cL = (cand[k][safe] for k in ("dm", "origin", "t_in", "t_out", "state", "L"))
    u_acc = rng.uniform(key, rng.ACCEPT, (K * n,))[safe]
    u_pos = rng.uniform(key, rng.POSITION, (K * n,))[safe]
    live = prob[safe] > 0
    z4 = jnp.zeros((cap, 4), cdm.dtype)
    infos, sizes = [dinfo], [n]
    if sc.kind == "nce":
        target, e4, r4, ok, done, sinf = idm.scatter(sc.tt, sc.lens, jax.random.fold_in(key, rng.RECOIL), cdm, cst,
                                                     cL, live & (jnp.arange(cap) < count))
        infos.append(sinf)
        sizes.append(cap)
        vtx = idm.interaction_point(cdm, corig, ct_in, ct_out, u_pos)
        ang_ok, recoil_done, lepton2 = live & ok, done | ~live, z4
        if sc.tauA > 0:
            rv, rch, rprods = axion.recoil_decay(sc, jax.random.fold_in(key, rng.IDM_RECOIL_DECAY), r4, vtx,
                                                 cst == 1)
        else:
            rv, rch, rprods = z4, jnp.full(cap, axion.CHANNEL_NONE, jnp.int32), (z4, z4, z4)
        dchan = rch
        e_finite = jnp.isfinite(e4).all(axis=-1) & jnp.isfinite(r4).all(axis=-1)
    else:
        u = rng.uniform(key, rng.SIGNAL_DECAY, (K * n,))[safe]
        rv, rch, rprods, sinf = axion.dp_decay(sc, jax.random.fold_in(key, rng.SIGNAL_DECAY), cdm, corig, ct_in,
                                               ct_out, u)
        infos.append(sinf)
        sizes.append(cap)
        vtx, dchan, e4, lepton2, r4 = rv, rch, rprods[0], rprods[1], rprods[2]
        target, ang_ok, recoil_done = jnp.zeros(cap, jnp.int32), live, jnp.ones(cap, bool)
        e_finite = jnp.isfinite(e4).all(axis=-1) & jnp.isfinite(lepton2).all(axis=-1) & jnp.isfinite(vtx).all(-1)
    rhit, rcross = axion.hits(det, rv, rprods, rch)
    decays_ok, _ = idm.sampler_ok(infos, sizes)
    row = jnp.arange(cap) < count
    at = lambda k: ev[k][trial]  # noqa: E731
    return {
        "count": count, "prob_sum": jnp.sum(prob), "parent_info": pinfo, "decays_ok": decays_ok,
        "sampler_info": {f"{i}_{k}": v for i, info in enumerate(infos) for k, v in info.items()},  # diagnostics
        "slot": idx, "trial": trial, "prob": prob[safe], "u_acc": u_acc, "ang_ok": ang_ok,
        "recoil_done": recoil_done, "e_finite": e_finite,
        "recoil_ok": jnp.all(~row | recoil_done), "e_ok": jnp.all(~(row & live) | e_finite),
        "ldet_ok": jnp.all(~valid | ~jnp.isnan(L)),
        "dm": cdm, "electron": e4, "recoil_dm": r4, "vertex": vtx, "parent": par[trial], "mediator": at("adp_axion"),
        "L": cL, "crossing": jnp.stack([ct_in, ct_out], axis=-1), "target": target, "lepton2": lepton2,
        "decay_channel": dchan, "dm_state": cst, "dm_origin": corig,
        "recoil_channel": rch, "recoil_end": rv, "recoil_l1": rprods[0], "recoil_l2": rprods[1],
        "recoil_chi1": rprods[2], "recoil_hit": rhit, "recoil_crossing": rcross,
    } | {k: at(k) for k in axion.ADP_KEYS}


def _idm_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap):
    """Pass 1 for one Inelastic_Dark_Matter block: the parents (meson or brem A'), the production chain
    (idm.produce), its candidates (idm.N_SLOTS per trial, slot = k x BLOCK + trial, k in stock's list order
    idm.SLOTS: the chain's chi_1, the second chi_2 entry, chi_1, chi_2) and for each its signal probability; for those
    that reach the detector, the scatter (Two_to_Two_Scatter: channel, recoils, interaction point; a scattered
    chi_2's decay for the output) or chi_2's decay (DM2_Signal_Decay: vertex, channel, products), drawn ahead of the
    accept. `electron` is the target recoil
    (electron, nucleon or nucleus; `target` its channel) or the first decay lepton (then `lepton2` the second and
    `recoil_dm` the decay's chi_1); `recoil_dm` the outgoing DM. The trial's other particles (IDM_KEYS) are copied to
    each of its rows for the output."""
    pr = ch.model
    n, K = rng.BLOCK, idm.N_SLOTS
    key = rng.block_key(seed, chan_index, block_index)
    if pr.kind == "brem":
        par, pinfo = brem.sample_block(ch.dist, key, n, ch.fmax, ch.m_v)
    else:
        par, pinfo = parents.sample_block(ch.dist, key, n, ch.fmax, ch.m_meson)
    ev, dinfo, cand = idm.produce(pr, key, par, det)
    valid = jnp.tile(jnp.arange(n) < n_valid, K)
    L, state = cand["L"], cand["state"]
    hit = (L > 0) & valid
    if sc.kind == "nce":
        prob = jnp.where(hit, idm.scatter_channels(sc.tt, sc.lens, state, cand["dm"][:, 0], L).sum(0), 0.0)
    else:
        prob = idm.dm2_probability(sc.sd, sc.pr, cand["dm"], hit, cand["t_in"], cand["t_out"])
    idx = jnp.nonzero(hit, size=cap, fill_value=K * n)[0]
    count = jnp.sum(hit)
    safe = jnp.minimum(idx, K * n - 1)
    trial = safe % n
    cdm, corig, ct_in, ct_out, cst, cL = (cand[k][safe] for k in ("dm", "origin", "t_in", "t_out", "state", "L"))
    u_acc = rng.uniform(key, rng.ACCEPT, (K * n,))[safe]
    u_pos = rng.uniform(key, rng.POSITION, (K * n,))[safe]
    live = prob[safe] > 0
    z4 = jnp.zeros((cap, 4), cdm.dtype)
    infos, sizes = [dinfo], [n]
    if sc.kind == "nce":
        target, e4, r4, ok, done, sinf = idm.scatter(sc.tt, sc.lens, jax.random.fold_in(key, rng.RECOIL), cdm, cst,
                                                     cL, live & (jnp.arange(cap) < count))
        infos.append(sinf)
        sizes.append(cap)
        vtx = idm.interaction_point(cdm, corig, ct_in, ct_out, u_pos)
        ang_ok, recoil_done, lepton2, dchan = live & ok, done | ~live, z4, jnp.zeros(cap, jnp.int32)
        if sc.pr.tau2 > 0 and any(b > 0 for b in sc.pr.bars_ll):
            rv, rch, rprods, rinf = idm.recoil_decay(sc.pr, jax.random.fold_in(key, rng.IDM_RECOIL_DECAY), r4, vtx,
                                                     cst == 1)
            infos.append(rinf)
            sizes.append(cap)
        else:
            rv, rch, rprods = z4, jnp.full(cap, 2, jnp.int32), (z4, z4, z4)
        e_finite = jnp.isfinite(e4).all(axis=-1) & jnp.isfinite(r4).all(axis=-1)
    else:
        u = rng.uniform(key, rng.SIGNAL_DECAY, (K * n, 2))[safe]
        rv, rch, rprods, sinf = idm.dm2_decay(sc.sd, sc.pr, jax.random.fold_in(key, rng.SIGNAL_DECAY), cdm, corig,
                                              ct_in, ct_out, u[:, 0], u[:, 1])
        infos.append(sinf)
        sizes.append(cap)
        vtx, dchan, e4, lepton2, r4 = rv, rch, rprods[0], rprods[1], rprods[2]
        target, ang_ok, recoil_done = jnp.zeros(cap, jnp.int32), live, jnp.ones(cap, bool)
        e_finite = jnp.isfinite(e4).all(axis=-1) & jnp.isfinite(lepton2).all(axis=-1) & jnp.isfinite(vtx).all(-1)
    rhit, rcross, _ = idm._hits(det, rv, rprods, rch)
    decays_ok, _ = idm.sampler_ok(infos, sizes)
    row = jnp.arange(cap) < count
    at = lambda k: ev[k][trial]  # noqa: E731
    out = {
        "count": count, "prob_sum": jnp.sum(prob), "parent_info": pinfo, "decays_ok": decays_ok,
        "sampler_info": {f"{i}_{k}": v for i, info in enumerate(infos) for k, v in info.items()},  # diagnostics
        "slot": idx, "trial": trial, "prob": prob[safe], "u_acc": u_acc, "ang_ok": ang_ok,
        "recoil_done": recoil_done, "e_finite": e_finite,
        "recoil_ok": jnp.all(~row | recoil_done), "e_ok": jnp.all(~(row & live) | e_finite),
        "ldet_ok": jnp.all(~valid | ~jnp.isnan(L)),
        "dm": cdm, "electron": e4, "recoil_dm": r4, "vertex": vtx, "parent": par[trial], "mediator": at("aprime"),
        "L": cL, "crossing": jnp.stack([ct_in, ct_out], axis=-1), "target": target, "lepton2": lepton2,
        "decay_channel": dchan,
        "dm_state": cst, "dm_origin": corig, "meson_end": at("meson_end"), "photon": at("photon"),
        "photon_crossing": at("photon_crossing"), "photon_hit": at("photon_hit"), "aprime_end": at("aprime_end"),
        "chi1": at("chi1"), "chi2": at("chi2"), "chi_origin": at("chi_origin"), "chi2_end": at("chi2_end"),
        "chi_crossing": at("chi_crossing"), "chain_channel": at("chain_channel"), "chain_l1": at("chain_l1"),
        "chain_l2": at("chain_l2"), "chain_chi1": at("chain_chi1"), "chain_hit": at("chain_hit"),
        "chain_crossing": at("chain_crossing"), "chi2_copy": at("chi2_copy"),
        "recoil_channel": rch, "recoil_end": rv, "recoil_l1": rprods[0], "recoil_l2": rprods[1],
        "recoil_chi1": rprods[2], "recoil_hit": rhit, "recoil_crossing": rcross,
    }
    return out


def _scalar_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap):
    """Pass 1 for one Dark_Scalar block: the scalars (Generic_Bremsstrahlung), those crossing the detector
    (Generic_Bremsstrahlung::GenDM's det_int > 0) as candidates with SignalDecay_2's probability, and for each its
    decay vertex, channel and leptons, drawn ahead of the accept like a scatter's recoil. One candidate slot per
    trial (slot = trial). Fields as _block's: `dm`, `parent` and `mediator` are the scalar, `electron` the first
    lepton (Decay_Electron or Decay_Muon), `lepton2` the second, `decay_channel` 0 (ee) or 1 (mu mu),
    `lepton_crossing` each lepton's detector entry and exit, (0, 0) when its path is 0 (stock writes a lepton when
    its path is > 0)."""
    n = rng.BLOCK
    key = rng.block_key(seed, chan_index, block_index)
    med, pinfo = brem.sample_block(ch.dist, key, n, ch.fmax, ch.m_v)
    valid = jnp.arange(n) < n_valid
    L, t_in, t_out = detector.ldet(det, jnp.zeros((n, 3)), med[:, 1:])
    hit = (L > 0) & valid
    prob = scalar.probability(sc, med, hit, t_in, t_out)
    idx = jnp.nonzero(hit, size=cap, fill_value=n)[0]
    count = jnp.sum(hit)
    safe = jnp.minimum(idx, n - 1)
    cdm, ct_in, ct_out = med[safe], t_in[safe], t_out[safe]
    u_acc = rng.uniform(key, rng.ACCEPT, (n,))[safe]
    u_time = rng.uniform(key, rng.POSITION, (n,))[safe]
    u_dec = rng.uniform(key, rng.SIGNAL_DECAY, (n, 3))[safe]
    live = prob[safe] > 0
    vtx, chan, l1, l2 = scalar.decay(sc, cdm, ct_in, ct_out, u_time, u_dec[:, 0], u_dec[:, 1], u_dec[:, 2])
    L1, a1, b1 = detector.ldet(det, vtx[:, :3], l1[:, 1:])
    L2, a2, b2 = detector.ldet(det, vtx[:, :3], l2[:, 1:])
    a1, b1 = jnp.where(L1 > 0, a1, 0.0), jnp.where(L1 > 0, b1, 0.0)  # (0, 0): no path, the lepton is not written
    a2, b2 = jnp.where(L2 > 0, a2, 0.0), jnp.where(L2 > 0, b2, 0.0)
    e_finite = jnp.isfinite(l1).all(axis=-1) & jnp.isfinite(l2).all(axis=-1) & jnp.isfinite(vtx).all(axis=-1)
    row = jnp.arange(cap) < count
    return {
        "count": count, "prob_sum": jnp.sum(prob), "parent_info": pinfo,
        "slot": idx, "trial": safe, "prob": prob[safe], "u_acc": u_acc, "ang_ok": live,
        "recoil_done": jnp.ones(cap, bool), "e_finite": e_finite,
        "recoil_ok": jnp.asarray(True), "e_ok": jnp.all(~(row & live) | e_finite),
        "ldet_ok": jnp.all(~valid | ~jnp.isnan(L)),
        "dm": cdm, "electron": l1, "recoil_dm": jnp.zeros_like(cdm), "vertex": vtx,
        "parent": cdm, "mediator": cdm, "L": L[safe], "crossing": jnp.stack([ct_in, ct_out], axis=-1),
        "lepton2": l2, "decay_channel": chan, "lepton_crossing": jnp.stack([a1, b1, a2, b2], axis=-1),
    }


def _recoil(sc, key, key_phi, dm, live, u_pos, t_in, t_out, origin=None, max_rounds=10_000):
    """Electron_Scatter::scatterevent + the bookkeeping of probscatter(partlist): recoil electron, Recoil_DM and
    the interaction point, for each candidate DM (rows of dm (k, 4); `origin` (k, 4) x, y, z, t, default zero).
    Only `live` rows (prob > 0) are sampled: stock never calls scatterevent for a zero-probability DM, whose energy
    window may be empty (then the recoil would be outside the kinematic range and ThetaEe NaN)."""
    E = dm[:, 0]
    lo, hi = electron.scat_min(sc, E), electron.scat_max(sc, E)
    dmax = electron.dsigma_dEe(lo, E, sc.m_dm, sc.m_v, sc.kappa, sc.alpha_d)
    k = dm.shape[0]

    def cond(st):
        xe, done, r = st
        return jnp.any(~done) & (r < max_rounds)

    def body(st):
        xe, done, r = st
        u = jax.random.uniform(jax.random.fold_in(key, r), (k, 2), dtype=rng.FLOAT)
        x = u[:, 0] * (hi - lo) + lo
        acc = ~done & (electron.dsigma_dEe(x, E, sc.m_dm, sc.m_v, sc.kappa, sc.alpha_d) > dmax * u[:, 1])
        return jnp.where(acc, x, xe), done | acc, r + 1

    xe, done, _ = jax.lax.while_loop(cond, body, (jnp.where(live, 0.0, lo), ~live, 0))
    th_e = electron.theta_ee(xe, E, sc.m_dm)
    ph_e = jax.random.uniform(key_phi, (k,), dtype=rng.FLOAT) * 2 * pi
    pe = jnp.sqrt(xe * xe - Me ** 2)
    px, py, pz = pe * jnp.sin(th_e) * jnp.cos(ph_e), pe * jnp.sin(th_e) * jnp.sin(ph_e), pe * jnp.cos(th_e)
    e4 = jnp.stack([jnp.sqrt(Me * Me + px * px + py * py + pz * pz), px, py, pz], axis=-1)
    e4 = rotate_z(rotate_y(e4, theta(dm)), phi(dm))
    rp = dm[:, 1:] - e4[:, 1:]
    r4 = jnp.concatenate([jnp.sqrt(sc.m_dm ** 2 + rp[:, 0] ** 2 + rp[:, 1] ** 2 + rp[:, 2] ** 2)[:, None], rp], axis=-1)
    ang_ok = ((sc.min_angle <= 0) | (theta(e4) > sc.min_angle)) & ((sc.max_angle > 2 * pi) | (theta(e4) < sc.max_angle))
    return e4, r4, _vertex(dm, u_pos, t_in, t_out, origin), ang_ok & live, done


def _vertex(dm, u_pos, t_in, t_out, origin=None):
    """Particle::Generate_Position: the interaction point (x, y, z, t), u in [crossing0, crossing1], then Set_Time."""
    t = t_in + (t_out - t_in) * u_pos
    mom = momentum(dm)
    speed = mom / dm[:, 0]
    time = mom * t / speed / speed_of_light
    if origin is None:  # DM origin (0,0,0,0)
        pos = (time * speed * speed_of_light)[:, None] * dm[:, 1:] / mom[:, None]
    else:
        time = time + origin[:, 3]
        pos = ((time - origin[:, 3]) * speed * speed_of_light)[:, None] * dm[:, 1:] / mom[:, None] + origin[:, :3]
    return jnp.concatenate([pos, time[:, None]], axis=-1)


def _meson_decay(ch, key, par, n, pinfo):
    """meson -> gamma V(*) -> gamma chi chi for n parents: on-shell DecayDM, or the (s, theta) sampler and
    DecayDM_Off_Shell (offshell.py); for a vector meson, mixing (rho/omega/phi_decay_gen::GenDM: V takes the meson's
    three-momentum with mass m_V, then TwoBodyDecay). Returns (V, dm1, dm2, V mass or None); the off-shell sampler's
    diagnostics go into `pinfo`."""
    if ch.mixing:
        p3 = par[:, 1:]
        med = jnp.concatenate([jnp.sqrt(ch.m_v ** 2 + jnp.sum(p3 * p3, axis=-1))[:, None], p3], axis=-1)
        u = rng.uniform(key, rng.DECAY, (n, 2))
        d1, d2 = decay.two_body(med, ch.m_v, ch.m_dm, ch.m_dm, u[:, 0], u[:, 1])
        return med, d1, d2, None
    if ch.offshell is None:
        u = rng.uniform(key, rng.DECAY, (n, 4))
        return (*decay.decay_dm(par, ch.m_meson, ch.m_v, ch.m_dm, u[:, 0], u[:, 1], u[:, 2], u[:, 3]), None)
    x, filled, nprop, nover = rng.rejection(jax.random.fold_in(key, rng.OFFSHELL), ch.offshell.propose,
                                            ch.decay_fmax, n, n, params=(ch.m_meson, ch.m_v, ch.m_dm, ch.mv_gamma))
    pinfo |= {"decay_filled": filled, "decay_proposed": nprop, "decay_over_bar": nover}
    u = rng.uniform(key, rng.DECAY, (n, 3))
    return offshell.decay(par, ch.m_meson, ch.m_dm, x[:, 0], x[:, 1], u[:, 0], u[:, 1], u[:, 2])


def _block(det, sc, ch, e_density, seed, chan_index, block_index, n_valid, cap):
    """Pass 1 for one block. Returns per-block sums and up to `cap` candidates (fixed shape, `count` valid)."""
    if ch.kind == "scalar":
        return _scalar_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap)
    if ch.kind == "idm":
        return _idm_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap)
    if ch.kind == "adp":
        return _adp_block(det, sc, ch, seed, chan_index, block_index, n_valid, cap)
    n = rng.BLOCK
    key = rng.block_key(seed, chan_index, block_index)
    origin, m_med = None, None
    if ch.kind == "list":
        par, origin = particle_list.block(ch.rows, block_index, n, ch.m_meson)
        pinfo = {"filled": jnp.asarray(n), "proposed": jnp.asarray(n), "over_bar": jnp.asarray(0)}
        med, d1, d2, m_med = _meson_decay(ch, key, par, n, pinfo)
    elif ch.kind == "brem":
        med, pinfo = brem.sample_block(ch.dist, key, n, ch.fmax, ch.m_v)
        par = med  # no meson: the V is the parent of the event
        u = rng.uniform(key, rng.DECAY, (n, 2))
        d1, d2 = decay.two_body(med, ch.m_v, ch.m_dm, ch.m_dm, u[:, 0], u[:, 1])
    else:
        par, pinfo = parents.sample_block(ch.dist, key, n, ch.fmax, ch.m_meson)
        med, d1, d2, m_med = _meson_decay(ch, key, par, n, pinfo)
    if ch.offset is not None:
        # Position_Offset after the parent distribution: zero origin (analytic parents, brem) or the list's
        origin = (jnp.zeros((n, 4), med.dtype) if origin is None else origin) + jnp.asarray(ch.offset, med.dtype)
    valid = jnp.arange(n) < n_valid
    dm = jnp.concatenate([d1, d2])  # candidate slot = dm index * n + trial index
    # The DM start at the parent's origin, except for the vector mesons: their GenDM makes the V as a new Particle
    # at (0, 0, 0, 0) and never links it to the meson, so TwoBodyDecay's Link_Particles puts the DM at the V's (zero)
    # position, also with particle_list_position (stock behaviour, kept; the meson line keeps the list position).
    dm_origin = None if ch.mixing else origin
    origin2 = None if dm_origin is None else jnp.concatenate([dm_origin, dm_origin])
    L, t_in, t_out = detector.ldet(det, jnp.zeros((2 * n, 3)) if dm_origin is None else origin2[:, :3], dm[:, 1:])
    hit = (L > 0) & jnp.concatenate([valid, valid])
    if ch.kind == "brem" and not ch.both_dm:
        # V_decay_gen::GenDM tests `det_int(dm1) > 0 || det_int(dm2) > 0`: the second DM is kept only when the
        # first misses, so a brem event never has two DM.
        hit = hit & jnp.concatenate([jnp.ones(n, bool), ~(L[:n] > 0)])
    is_nucleon = isinstance(sc, nucleon.NucleonScatter)
    is_pion = isinstance(sc, pion_inelastic.PionInelastic)
    is_inel = isinstance(sc, inelastic_nucleon.InelasticNucleon)
    is_ps = isinstance(sc, pseudoscalar.PseudoscalarElectron)
    if is_ps:
        prob = jnp.where(hit, pseudoscalar.scatter_probability(sc, dm[:, 0], L, e_density), 0.0)
    elif is_inel:
        prob = jnp.where(hit, inelastic_nucleon.scatter_probability(sc, dm[:, 0], L), 0.0)
    elif is_nucleon:
        prob = jnp.where(hit, nucleon.scatter_probability(sc, dm[:, 0], L), 0.0)
    elif is_pion:
        prob = jnp.where(hit, pion_inelastic.scatter_probability(sc, dm[:, 0], L), 0.0)
    else:
        prob = jnp.where(hit, electron.scatter_probability(sc, dm[:, 0], L, e_density), 0.0)
    idx = jnp.nonzero(hit, size=cap, fill_value=2 * n)[0]
    count = jnp.sum(hit)
    safe = jnp.minimum(idx, 2 * n - 1)
    cdm, ct_in, ct_out = dm[safe], t_in[safe], t_out[safe]
    u_acc = rng.uniform(key, rng.ACCEPT, (2 * n,))[safe]
    u_pos = rng.uniform(key, rng.POSITION, (2 * n,))[safe]
    live = prob[safe] > 0
    corigin = None if dm_origin is None else origin2[safe]
    target = pion_rows = None
    if is_ps:
        e4, r4, ang_ok, recoil_done = pseudoscalar.recoil(sc, jax.random.fold_in(key, rng.RECOIL),
                                                          jax.random.fold_in(key, rng.RECOIL_PHI), cdm, live)
        vtx = _vertex(cdm, u_pos, ct_in, ct_out, corigin)
    elif is_inel:
        # no final state (stock inserts an empty nucleon and allows summary output only): every DM with prob > 0
        # scatters; `electron` and `recoil_dm` are zero
        e4 = r4 = jnp.zeros_like(cdm)
        ang_ok, recoil_done = live, jnp.ones(live.shape, bool)
        vtx = _vertex(cdm, u_pos, ct_in, ct_out, corigin)
    elif is_pion:
        # the pion (the particle the cuts act on) goes in the `electron` field; the Delta, the nucleon and the
        # species (pion_inelastic.SPECIES) in their own fields
        e4, r4, d4, n4, species, ang_ok, recoil_done = pion_inelastic.recoil(
            sc, jax.random.fold_in(key, rng.RECOIL), jax.random.fold_in(key, rng.TARGET),
            jax.random.fold_in(key, rng.RECOIL_PHI), jax.random.fold_in(key, rng.PION_CHARGE),
            jax.random.fold_in(key, rng.DELTA_DECAY), cdm, live)
        pion_rows = {"delta": d4, "nucleon": n4, "species": species}
        vtx = _vertex(cdm, u_pos, ct_in, ct_out, corigin)
    elif is_nucleon:
        # the recoiling nucleon or nucleus goes in the `electron` field (the target particle of the scatter), its
        # index in `target`; probscatter returns false for an empty E_f window, which `ang_ok` carries
        e4, r4, target, ang_ok, recoil_done = nucleon.recoil(
            sc, jax.random.fold_in(key, rng.RECOIL), jax.random.fold_in(key, rng.TARGET),
            jax.random.fold_in(key, rng.RECOIL_PHI), cdm, live)
        vtx = _vertex(cdm, u_pos, ct_in, ct_out, corigin)
    else:
        e4, r4, vtx, ang_ok, recoil_done = _recoil(sc, jax.random.fold_in(key, rng.RECOIL),
                                                   jax.random.fold_in(key, rng.RECOIL_PHI), cdm, live, u_pos, ct_in,
                                                   ct_out, corigin)
    trial = safe % n
    e_finite = jnp.isfinite(e4).all(axis=-1)
    row = jnp.arange(cap) < count
    out = {
        "count": count, "prob_sum": jnp.sum(prob), "parent_info": pinfo,
        "slot": idx, "trial": trial, "prob": prob[safe], "u_acc": u_acc, "ang_ok": ang_ok,
        "recoil_done": recoil_done, "e_finite": e_finite,
        # the checks of _check_batch, per block, so the host needs no per-row copy for them
        "recoil_ok": jnp.all(~row | recoil_done), "e_ok": jnp.all(~(row & (prob[safe] > 0)) | e_finite),
        "ldet_ok": jnp.all(~jnp.concatenate([valid, valid]) | ~jnp.isnan(L)),
        "dm": cdm, "electron": e4, "recoil_dm": r4, "vertex": vtx,
        "parent": par[trial], "mediator": med[trial], "L": L[safe],
        "crossing": jnp.stack([ct_in, ct_out], axis=-1),  # stock's Particle::crossing (entry, exit); p x t is metres
    }
    if origin is not None:
        out["origin"] = origin[trial]  # parent origin = V origin = DM origin (x, y, z, t); vector mesons: parent only
    if m_med is not None:
        out["med_mass"] = m_med[trial]  # off-shell: the V* mass sqrt(s)
    if ch.timing_cut > 0:
        out["timing"] = jnp.where(live, timing_factor(ch.timing_cut, vtx, cdm, ch.m_dm), 1.0)
    if target is not None:
        out["target"] = target
    if pion_rows is not None:
        out |= pion_rows
    return out


def timing_factor(tcut, vertex, dm, m_dm):
    """main.cpp t_delay_fraction for each accepted DM: t_delay = |x| / (beta c) - |x| / c, with x the interaction
    point measured from (0, 0, 0) (not from the DM's start) and beta the DM's speed; the DM counts 1 when t_delay >
    tcut and 1 - (tcut - t_delay) / tcut otherwise. In float32 t_delay is formed as |x| / c x m^2 / (p (E + p)),
    since 1/beta - 1 is ~1e-7 for a GeV DM and the stock difference would be all rounding, and the factor as
    t_delay / tcut (the same number; 1 - (tcut - t_delay) / tcut cancels for small factors)."""
    pos = jnp.sqrt(vertex[:, 0] ** 2 + vertex[:, 1] ** 2 + vertex[:, 2] ** 2)
    mom = momentum(dm)
    if dm.dtype == jnp.float32:
        tdelay = pos / speed_of_light * (m_dm * m_dm / (mom * (dm[:, 0] + mom)))
        return jnp.where(tdelay > tcut, 1.0, tdelay / tcut)
    speed = mom / dm[:, 0]
    tdelay = pos / speed / speed_of_light - pos / speed_of_light
    return jnp.where(tdelay > tcut, 1.0, 1 - (tcut - tdelay) / tcut)


@partial(jax.jit, static_argnames=("det", "cap"))
def blocks_batch(det, sc, ch, e_density, seed, chan_index, block_indices, n_valid, cap):
    """Pass 1 for a batch of blocks in one device call (leading axis = block). Each block's random numbers depend
    only on (seed, channel, block), so the batch size does not change the results (goal P3). Compiled once per
    detector, parent distribution, cap and batch size; `sc` and `ch` values (masses, couplings) are traced."""
    return jax.vmap(lambda b, nv: _block(det, sc, ch, e_density, seed, chan_index, b, nv, cap))(block_indices, n_valid)


# Inelastic_Dark_Matter's rows (idm._block's): the candidate's state and the event's other particles (see _idm_block)
IDM_KEYS = idm.IDM_KEYS
CANDIDATE_KEYS = ("block", "trial", "slot", "prob", "u_acc", "ang_ok", "dm", "electron", "recoil_dm", "vertex",
                  "parent", "mediator", "L", "crossing", "origin", "med_mass", "channel", "timing", "target", "delta",
                  "nucleon", "species", "lepton2", "decay_channel", "lepton_crossing") + IDM_KEYS + axion.ADP_KEYS
# origin: particle_list channels and position offsets; med_mass: off-shell decays; channel: cards with several
# channels, where every channel's rows carry all of these keys (_uniform); timing: cards with a timing_cut;
# target: NCE_nucleon (0 proton, 1 neutron; coherent, the material's index; `electron` then holds that target);
# delta, nucleon, species: Pion_Inelastic (`electron` then holds the pion; species indexes pion_inelastic.SPECIES);
# lepton2, decay_channel, lepton_crossing: Dark_Scalar (`electron` then holds the first lepton, `dm` the scalar)


PRODUCTION_CHANNEL = {"Proton_Bremsstrahlung_Pseudoscalar": "Proton_Bremsstrahlung",
                      "Dark_Bremsstrahlung_Scalar": "proton_brem"}  # the card's name, by Channel.name

# per block; copied to the host every batch
CHECK_KEYS = ("count", "parent_info", "prob_sum", "recoil_ok", "e_ok", "ldet_ok", "decays_ok")


def _plan(n_trials, chans):
    """The run's blocks, channel after channel: (channel index, the channel's own block index, valid trials). A
    block's random numbers depend on (seed, channel, its own block index), so a one-channel run is unchanged."""
    plan = []
    for c, n in enumerate(allocate(n_trials, [ch.vnum for ch in chans])):
        plan += [(c, b, min(rng.BLOCK, n - b * rng.BLOCK)) for b in range(-(-n // rng.BLOCK))]
    return plan


def n_blocks(card_path, n_trials, parent_sampler="stock"):
    """The number of global blocks of a run (the range `candidates` shards over). One channel: ceil(n / BLOCK);
    several: each channel's trials round up to whole blocks on their own, so there can be a few more."""
    return len(_plan(n_trials, setup(cardmod.parse_card(card_path), parent_sampler)[2]))


def _uniform(dev, ch, c, m_v):
    """A multi-channel batch's device rows with the keys every channel has: its channel index, the parent origin
    (zero unless a particle_list gives it) and the V mass (m_V unless the decay is off-shell)."""
    prob = dev["prob"]
    out = dict(dev) | {"channel": jnp.full(prob.shape, c, jnp.int32)}
    if "origin" not in out:
        out["origin"] = jnp.zeros(prob.shape + (4,), prob.dtype)
    if "med_mass" not in out:
        out["med_mass"] = jnp.full(prob.shape, m_v, prob.dtype)
    if ch.timing_cut > 0 and "timing" not in out:
        out["timing"] = jnp.ones(prob.shape, prob.dtype)
    return out


def _pass1(card_path, n_trials, seed, blocks, batch, cap, parent_sampler, host_keys, stats):
    """Pass 1 batch by batch (each batch one channel's blocks), the next batch dispatched before the current one is
    copied and checked. `blocks` is a range of the run's global blocks (`_plan`). Returns (run, generator): run
    holds card, seed, chans, plan, blocks and closed (channels left out); the generator yields (chunk of global
    blocks, cap used, host dict, valid-row mask, device dict, channel index) per batch and adds prob_sum, n_hits,
    over_bar and cap to `stats`, also per channel. The host dict holds the check fields and `host_keys` (None:
    every key) for the batch's real blocks."""
    card = cardmod.parse_card(card_path)
    seed = card.seed if seed is None else seed
    closed = []
    det, sc, chans = setup(card, parent_sampler, closed)
    plan = _plan(n_trials, chans)
    blocks = range(len(plan)) if blocks is None else blocks
    if blocks.start < 0 or blocks.stop > len(plan):
        raise ValueError(f"blocks {blocks} outside 0..{len(plan)}")
    multi = len(chans) > 1
    chunks = []
    for c in range(len(chans)):
        mine = [g for g in blocks if plan[g][0] == c]
        chunks += [mine[i:i + batch] for i in range(0, len(mine), batch)]
    stats |= {"prob_sum": 0.0, "n_hits": 0, "over_bar": 0, "cap": cap,
              "channels": [{"prob_sum": 0.0, "n_hits": 0, "over_bar": 0} for _ in chans]}
    run = {"card": card, "seed": seed, "chans": chans, "plan": plan, "blocks": blocks, "closed": closed}

    def launch(chunk, cap):
        # Pad a short last batch with n_valid = 0 blocks (no hits) so the batch shape, and the compile, stay fixed.
        c = plan[chunk[0]][0]
        bi = [plan[g][1] for g in chunk]
        nv = [plan[g][2] for g in chunk]
        bi, nv = bi + [bi[-1]] * (batch - len(chunk)), nv + [0] * (batch - len(chunk))
        dev = blocks_batch(det, sc, chans[c], card.e_density, seed, c, jnp.asarray(bi), jnp.asarray(nv), cap)
        return _uniform(dev, chans[c], c, card.mass_v) if multi else dev

    def gen():
        # The next batch is dispatched from a worker thread: the samplers' data-dependent loops make a dispatch wait
        # for much of the batch's device time, which then overlaps the host's copy and checks of the current batch.
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            yield from batches(pool)
        finally:
            pool.shutdown(wait=True)

    def batches(pool):
        cap = stats["cap"]
        pending = pool.submit(launch, chunks[0], cap) if chunks else None
        for i, chunk in enumerate(chunks):
            dev, used_cap = pending.result(), cap
            if i + 1 < len(chunks):
                pending = pool.submit(launch, chunks[i + 1], cap)
            while np.asarray(dev["count"])[: len(chunk)].max() > used_cap:
                used_cap *= 2
                dev = launch(chunk, used_cap)
            if used_cap > cap:
                cap = stats["cap"] = used_cap
                if i + 1 < len(chunks):
                    pending.result()
                    pending = pool.submit(launch, chunks[i + 1], cap)
            keys = CHECK_KEYS + (CANDIDATE_KEYS if host_keys is None else host_keys)
            nb = len(chunk)
            c = plan[chunk[0]][0]
            out = jax.tree.map(lambda x: x[:nb], jax.device_get({k: dev[k] for k in keys if k in dev}))
            rows = _check_batch(chans[c], chunk, out, used_cap)
            per = stats["channels"][c]
            for s in out["prob_sum"]:
                stats["prob_sum"] += float(s)  # block by block in block order, so the sum does not depend on the batch
                per["prob_sum"] += float(s)
            hits, over = int(out["count"].sum()), int(out["parent_info"]["over_bar"].sum())
            stats["n_hits"] += hits
            stats["over_bar"] += over
            per["n_hits"] += hits
            per["over_bar"] += over
            yield chunk, used_cap, out, rows, dev, c
    return run, gen()


def _check_batch(ch, chunk, out, cap):
    """Fail on a block whose parent or decay sampler did not fill it or exceeded its bar, with an undefined detector
    path length, whose recoil sampler ran out of rounds, or with a non-finite recoil electron. Returns the valid-row mask (block, row)."""
    pi_, counts = out["parent_info"], out["count"]
    rows = np.arange(cap) < counts[:, None]

    def first(bad):
        return chunk[int(np.argmax(bad))]
    if (pi_["filled"] != rng.BLOCK).any():
        raise RuntimeError(f"block {first(pi_['filled'] != rng.BLOCK)}: parent sampler ran out of rounds")
    if pi_["over_bar"].any() and not (isinstance(ch.dist, parents.SanfordWang) and ch.dist.clip):
        raise RuntimeError(f"block {first(pi_['over_bar'] > 0)}: parent proposals above the bar")
    if "decay_filled" in pi_ and ((pi_["decay_filled"] != rng.BLOCK) | (pi_["decay_over_bar"] > 0)).any():
        raise RuntimeError(f"block {first((pi_['decay_filled'] != rng.BLOCK) | (pi_['decay_over_bar'] > 0))}: "
                           "off-shell (s, theta) sampler did not fill the block or exceeded its bar")
    if "decays_ok" in out and not out["decays_ok"].all():
        raise RuntimeError(f"block {first(~out['decays_ok'])}: a three-body decay sampler did not fill its rows or "
                           "exceeded its bar, or the scatter sampler exceeded its bar")
    if not out["ldet_ok"].all():
        # detector_cylinder::Ldet found more than two crossings (a ray on the rim within rounding): stock throws there
        raise RuntimeError(f"block {first(~out['ldet_ok'])}: detector path length undefined (more than two crossings)")
    if not out["recoil_ok"].all():
        raise RuntimeError(f"block {first(~out['recoil_ok'])}: recoil sampler ran out of rounds")
    # ThetaEe's acos argument can round above 1 at the recoil endpoint (stock shares this and writes NaN).
    if not out["e_ok"].all():
        raise RuntimeError(f"block {first(~out['e_ok'])}: non-finite recoil electron")
    return rows


def _is_brem(ch):
    return ch.kind == "brem" or (ch.kind == "idm" and ch.model.kind == "brem")


def _result(card_path, run, n_trials, batch, parent_sampler, stats, cat):
    """The run record. `vnum` is the sum over channels (stock's Vnumtot), `trials` the trials of the run's (or the
    shard's) blocks; `channels` holds each channel's Vnum, trials and pass-1 sums, the normalisation of its rows."""
    card, chans, plan = run["card"], run["chans"], run["plan"]
    trials_c = [0] * len(chans)
    for g in run["blocks"]:
        trials_c[plan[g][0]] += plan[g][2]
    channels = [{"production_channel": PRODUCTION_CHANNEL.get(ch.name, "V_decay" if _is_brem(ch) else ch.name),
                 "name": ch.name,
                 "kind": ch.kind, "mixing": ch.mixing, "vnum": ch.vnum, "trials": t, "n_hits": s["n_hits"],
                 "prob_sum": s["prob_sum"], "parent_over_bar": s["over_bar"]}
                | ({"idm": idm.output_info(ch.model, card.signal_channel)} if ch.kind == "idm" else {})
                | ({"adp": axion.output_info(ch.model, card.signal_channel)} if ch.kind == "adp" else {})
                for ch, t, s in zip(chans, trials_c, stats["channels"])]
    return {"card": str(card_path), "seed": run["seed"], "n_trials": n_trials,
            "blocks": [run["blocks"].start, run["blocks"].stop], "trials": sum(trials_c), "n_hits": stats["n_hits"],
            "prob_sum": stats["prob_sum"], "parent_over_bar": stats["over_bar"], "vnum": sum(ch.vnum for ch in chans),
            "efficiency": card.efficiency, "batch": batch, "cap": stats["cap"], "parent_sampler": parent_sampler,
            "precision": PRECISION, "channels": channels, "closed_channels": run["closed"], "candidates": cat}


def _multi(res):
    return len(res.get("channels", ())) > 1


def candidates(card_path, n_trials, seed=None, blocks=None, batch=8, cap=1024, parent_sampler="stock"):
    """Pass 1 over blocks `blocks` (a range of the run's global blocks, `_plan`; default all of them), `batch` blocks
    per device call. Shards over disjoint block ranges combine exactly into the full run, because each block's
    random numbers depend only on (seed, channel, the channel's block). `cap` is the starting number of candidate
    rows kept per block: a batch with a block above it is rerun with the cap doubled (one recompile), which changes
    only the padding. `block` in the candidates is the global block."""
    stats = {}
    run, batches = _pass1(card_path, n_trials, seed, blocks, batch, cap, parent_sampler, None, stats)
    parts = []
    for chunk, _, out, rows, _, _ in batches:
        parts.append({key: out[key][rows] for key in CANDIDATE_KEYS if key != "block" and key in out}
                     | {"block": np.repeat(np.asarray(chunk), out["count"])})
    cat = {key: np.concatenate([p[key] for p in parts]) for key in CANDIDATE_KEYS if parts and key in parts[0]}
    return _result(card_path, run, n_trials, batch, parent_sampler, stats, cat)


def _live(count, nb, cap):
    """(batch, cap) mask of a device batch's candidate rows: row < count, in the batch's nb real blocks."""
    return (jnp.arange(cap)[None, :] < count[:, None]) & (jnp.arange(count.shape[0])[:, None] < nb)


@jax.jit
def _batch_max(prob, ang_ok, count, nb):
    """Pass 2's inputs from one device batch: the largest probability and the number of rows passing the angle cuts."""
    live = _live(count, nb, prob.shape[1])
    return jnp.max(jnp.where(live, prob, 0.0)), jnp.sum(live & ang_ok)


@partial(jax.jit, static_argnames=("size",))
def _angle_weights(prob, ang_ok, count, nb, size):
    """prob of the rows passing the angle cuts, in row order (finish()'s weight sum, done on the host), padded."""
    idx = jnp.nonzero((_live(count, nb, prob.shape[1]) & ang_ok).ravel(), size=size, fill_value=0)[0]
    return prob.ravel()[idx]


@partial(jax.jit, static_argnames=("weighted",))
def _batch_accept(prob, u_acc, ang_ok, count, trial, slot, nb, pmax, weighted):
    """Pass 2 of one device batch: accept (finish()'s test), then sort each block's accepted rows into output order
    (trial, then DM slot; output.accepted_events) ahead of the rest. Returns (sorted flat row index, accepted flag in
    that order, new-event flag in that order, accepted count, event count)."""
    cap = prob.shape[1]
    acc = _live(count, nb, cap) & ang_ok
    if not weighted:
        acc = acc & (prob > u_acc * pmax)
    key = jnp.where(acc, trial * idm.N_SLOTS + slot // rng.BLOCK, idm.N_SLOTS * rng.BLOCK + 1)
    order = jnp.argsort(key, axis=1, stable=True)
    acc_s = jnp.take_along_axis(acc, order, axis=1)
    if weighted:  # weighted output: one event per DM
        new = acc_s
    else:
        trial_s = jnp.take_along_axis(trial, order, axis=1)
        new = acc_s & ((jnp.arange(cap)[None, :] == 0) | (trial_s != jnp.roll(trial_s, 1, axis=1)))
    flat = (jnp.arange(prob.shape[0])[:, None] * cap + order).ravel()
    return flat, acc_s.ravel(), new.ravel(), jnp.sum(acc), jnp.sum(new)


@partial(jax.jit, static_argnames=("size",))
def _gather_accepted(fields, flat, acc_s, new, block_index, event0, size):
    """The accepted rows of one device batch in output order, padded to `size`: every field, `block`, and `event`
    (numbered from event0 + 1)."""
    pos = jnp.nonzero(acc_s, size=size, fill_value=0)[0]
    rows = flat[pos]
    out = {k: v.reshape((-1,) + v.shape[2:])[rows] for k, v in fields.items()}
    cap = next(iter(fields.values())).shape[1]
    return out | {"block": block_index[rows // cap], "event": event0 + jnp.cumsum(new[pos])}


def _padded(n):
    return -(-n // rng.BLOCK) * rng.BLOCK  # few distinct array lengths, so few compilations


def events(card_path, n_trials, seed=None, weighted=False, batch=8, cap=1024, parent_sampler="stock",
           max_device_bytes=None, stream=False):
    """Pass 1 and pass 2 for event output: the same result and accepted events as `finish(candidates(...))`, but
    pass 2 runs on the device: the candidates stay there, the accept, the output order and the event numbering are
    done there, and only the accepted rows (and the angle-cut rows' probabilities, for the weighted sum) are copied
    to the host. `candidates` in the result holds the accepted rows in output order (`output_order` True, event
    numbers in `event`). If the device-resident batches would exceed `max_device_bytes` (default: half the device
    memory, or 8 GB when the backend does not report it), the run is redone through `candidates` instead, with the
    same result. With `stream`, the rows are returned per batch as device arrays whose copies to the host have started
    (`device_rows`: a list of (dict, rows), `event` among the keys), for `output.write_hdf5` to write each batch as it
    arrives; `output.collect` joins them on the host."""
    if max_device_bytes is None:
        limit = (jax.devices()[0].memory_stats() or {}).get("bytes_limit")
        max_device_bytes = limit // 2 if limit else 8 << 30
    if cardmod.parse_card(card_path).timing_cut > 0:
        # the device pass 2 sums plain probabilities and counts; a timing cut weights them, so use the host path
        res = finish(candidates(card_path, n_trials, seed, batch=batch, cap=cap, parent_sampler=parent_sampler),
                     weighted)
        return res | {"events_path": "host"}
    stats = {}
    run, batches = _pass1(card_path, n_trials, seed, None, batch, cap, parent_sampler, (), stats)
    chans = run["chans"]
    # a one-channel brem run's parent is its V (Dark_Scalar: the scalar), so `parent` repeats `mediator` and is not
    # copied
    brem_only = len(chans) == 1 and chans[0].kind in ("brem", "scalar")
    keys = [k for k in CANDIDATE_KEYS if k != "block" and not (k == "parent" and brem_only)]
    kept, resident = [], 0
    for chunk, used_cap, out, rows, dev, c in batches:
        fields = {k: dev[k] for k in keys if k in dev}
        resident += sum(v.nbytes for v in fields.values())
        if resident > max_device_bytes:
            del kept
            res = finish(candidates(card_path, n_trials, seed, batch=batch, cap=cap, parent_sampler=parent_sampler),
                         weighted)
            return res | {"events_path": "host"}
        nb = len(chunk)
        kept.append((fields, dev["count"], nb, jnp.asarray(chunk + [chunk[-1]] * (batch - nb)),
                     _batch_max(dev["prob"], dev["ang_ok"], dev["count"], nb), c))
    maxes = jax.device_get([k[4] for k in kept])
    pmax = float(max((m for m, _ in maxes), default=0.0))
    # finish()'s weight sum, over the same rows in the same order, so se_weighted is the host path's to the bit
    wts = [_angle_weights(f["prob"], f["ang_ok"], cnt, nb, _padded(int(n))) for (f, cnt, nb, _, _, _), (_, n) in
           zip(kept, maxes)]
    for w in wts:
        w.copy_to_host_async()
    accs = [_batch_accept(f["prob"], f["u_acc"], f["ang_ok"], cnt, f["trial"], f["slot"], nb,
                          jnp.asarray(pmax, f["prob"].dtype), weighted) for f, cnt, nb, _, _, _ in kept]
    counts = jax.device_get([(a[3], a[4]) for a in accs])
    pending, event0, acc_c = [], 0, [0] * len(chans)
    for (f, _, _, bi, _, c), (flat, acc_s, new, _, _), (n_acc, n_ev) in zip(kept, accs, counts):
        rows_dev = _gather_accepted(f, flat, acc_s, new, bi, event0, _padded(int(n_acc)))
        for v in rows_dev.values():
            v.copy_to_host_async()  # every copy queued before the first is needed
        pending.append((rows_dev, int(n_acc)))
        acc_c[c] += int(n_acc)
        event0 += int(n_ev)
    batch_chan = [k[5] for k in kept]
    del kept, accs
    w = [np.asarray(x)[:int(n)] for x, (_, n) in zip(wts, maxes)]
    weight_c = [float(np.concatenate([x for x, b in zip(w, batch_chan) if b == c] or [np.zeros(0)])
                      .sum(dtype=np.float64)) for c in range(len(chans))]
    accepted = sum(int(n) for _, n in pending)
    res = _result(card_path, run, n_trials, batch, parent_sampler, stats, {})
    se, se_w = _se(res, acc_c, weight_c, pmax, weighted)
    res |= {"pmax": pmax, "se": se, "se_weighted": se_w, "accepted": accepted,
            "accepted_mask": np.ones(accepted, bool), "weighted": weighted, "output_order": True,
            "events_path": "device", "device_rows": pending, "parent_is_mediator": brem_only}
    return res if stream else output.collect(res)


def _se(res, accepted_c, weight_c, pmax, weighted):
    """(se, se_weighted) from each channel's accepted count and weight sum: channel i contributes its count (or
    weight) / its trials x its Vnum (x pMax unweighted) x efficiency. One channel: the run's expressions as before,
    operation for operation. Also sets each channel's own `se` and `se_weighted` in res["channels"]."""
    eff, chs = res["efficiency"], res.get("channels")  # shards saved before channels existed have none
    if not _multi(res):
        n = res["trials"]
        se_w = weight_c[0] / n * res["vnum"] * eff
        se = se_w if weighted else accepted_c[0] / n * res["vnum"] * pmax * eff
        if chs:
            chs[0] |= {"se": float(se), "se_weighted": float(se_w)}
        return se, se_w
    for a, w, ch in zip(accepted_c, weight_c, chs):
        n = ch["trials"]
        sw = w / n * ch["vnum"] * eff if n else 0.0
        ch |= {"se_weighted": sw, "se": sw if weighted else (a / n * ch["vnum"] * pmax * eff if n else 0.0)}
    return sum(ch["se"] for ch in chs), sum(ch["se_weighted"] for ch in chs)


def merge(shards):
    """Combine pass-1 shards of one run (disjoint block ranges, same card, seed and n_trials)."""
    first = shards[0]
    run_id = lambda s: (s["card"], s["seed"], s["n_trials"], s.get("parent_sampler", "stock"),  # noqa: E731
                        s.get("precision", "float64"))  # shards from before the switch are float64
    for s in shards:
        if run_id(s) != run_id(first):
            raise ValueError("shards from different runs")
    blocks = sorted(b for s in shards for b in range(*s["blocks"]))
    if len(blocks) != len(set(blocks)):
        raise ValueError("overlapping shards")
    order = sorted(range(len(shards)), key=lambda i: shards[i]["blocks"][0])
    keys = [k for k in CANDIDATE_KEYS if all(k in s["candidates"] for s in shards)]  # older shards lack some
    cat = {k: np.concatenate([shards[i]["candidates"][k] for i in order]) for k in keys}
    out = first | {"blocks": blocks, "trials": sum(s["trials"] for s in shards),
                   "n_hits": sum(s["n_hits"] for s in shards), "prob_sum": sum(s["prob_sum"] for s in shards),
                   "parent_over_bar": sum(s["parent_over_bar"] for s in shards), "candidates": cat}
    if all("channels" in s for s in shards):  # older shards have no per-channel record
        out["channels"] = [ch | {k: sum(s["channels"][i][k] for s in shards)
                                 for k in ("trials", "n_hits", "prob_sum", "parent_over_bar")}
                           for i, ch in enumerate(first["channels"])]
    return out


def channel_scale(res, rows=None):
    """Each candidate row's normalisation, Vnum / trials x efficiency of its channel (`rows`: indices into the
    candidates; default all). A one-channel run gives one number for every row."""
    if not _multi(res):
        return res["vnum"] / res["trials"] * res["efficiency"]
    chs = res["channels"]
    per = np.array([ch["vnum"] / ch["trials"] * res["efficiency"] if ch["trials"] else 0.0 for ch in chs])
    ch_idx = res["candidates"]["channel"]
    return per[ch_idx if rows is None else ch_idx[rows]]


def finish(res, weighted=False):
    """Pass 2: accept against the run's maximum probability (over every channel) and compute se (unweighted and
    weighted)."""
    cat = res["candidates"]
    if "channels" in res:
        res = res | {"channels": [dict(ch) for ch in res["channels"]]}  # _se fills in their se; keep the input as is
    pmax = float(cat["prob"].max()) if len(cat["prob"]) else 0.0
    accepted = cat["ang_ok"] if weighted else (cat["prob"] > cat["u_acc"] * pmax) & cat["ang_ok"]
    # timing_cut: stock adds the DM's timing factor (weighted: pMax x factor) instead of 1 (main.cpp scat_list)
    tf = cat.get("timing")
    wprob = cat["prob"] if tf is None else cat["prob"].astype(np.float64) * tf
    if _multi(res):
        sel = [cat["channel"] == c for c in range(len(res["channels"]))]
        weight_c = [float(wprob[cat["ang_ok"] & s].sum(dtype=np.float64)) for s in sel]
        acc_c = [int((accepted & s).sum()) if tf is None else float(tf[accepted & s].sum(dtype=np.float64))
                 for s in sel]
    else:
        weight_c = [float(wprob[cat["ang_ok"]].sum(dtype=np.float64))]  # float64 sum also of a float32 run
        acc_c = [accepted.sum() if tf is None else float(tf[accepted].sum(dtype=np.float64))]
    se, se_w = _se(res, acc_c, weight_c, pmax, weighted)
    return res | {"pmax": pmax, "se": se, "se_weighted": se_w, "accepted": int(accepted.sum()),
                  "accepted_mask": accepted, "weighted": weighted}


def run(card_path, n_trials, seed=None, weighted=False, **kw):
    """Run n_trials trials of the card (all its channels; pass 1 and pass 2 in one process); `kw` go to
    `candidates` (batch, cap)."""
    return finish(candidates(card_path, n_trials, seed, **kw), weighted)
