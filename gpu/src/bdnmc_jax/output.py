"""Event output: stock BdNMC's comprehensive text format and summary line, and HDF5.

Input is a pass-2 result (`pipeline.finish(candidates, weighted)`, or `pipeline.events`, which returns the same
events with only the accepted rows copied from the device). Accepted DM are put in stock's event order:
trials in order, and within a trial the DM in slot order (stock's particle list holds the two DM in decay order and
inserts each accepted DM's Recoil_DM and electron after it).

Text (`write_text`) follows main.cpp and Particle::report:
- `Run <name>`;
- `event N` (weighted: `event N <weight>`);
- one line per particle: name E px py pz m x0 y0 z0 t0 x1 y1 z1 t1 KE p*crossing0 p*crossing1, at 10 significant
  digits;
- `endevent N` and a blank line;
- at the end, ` Summary <se> <m_V> <m_chi> <epsilon> <alpha_D> <signal> <POT> <efficiency> <events> `.

Particle fields as stock fills them:
- parent `pion` and `V`: origin and end zero, or both the list row's position for `particle_list` with
  `particle_list_position true`;
- `DM`: origin the same as the parent's, end = interaction point; the last two fields are the distances to the
  detector entry and exit;
- `Recoil_DM` and `electron`: origin = interaction point, end zero;
- Pion_Inelastic: `Recoil_DM`, `Delta` (origin and end the interaction point), the nucleon (`Proton` or `Neutron`)
  and the pion (`pi0`, `pi+`, `pi-`), the last two with origin the interaction point and end zero.

Two deliberate differences, both documented in docs/install-and-quickstart.md:
- `<events>` in the Summary line is the number of events written, not the card's samplesize (the port runs a
  fixed number of trials);
- weighted output writes one event per DM, because stock's single event weight (the last DM's) cannot represent an
  event with two DM of different weights.

HDF5 (`write_hdf5`) holds the same accepted rows as arrays, with a `weight` per row whose sum is the predicted
number of signal events in both modes, and the run's card and settings as attributes.

HEPEVT text (`write_hepevt`) is the input of detector simulations' text generators: the recoil electron (nucleon
or nucleus; Pion_Inelastic: the nucleon and the pion) and recoil DM of every accepted DM, in a detector frame the caller gives (experiment integrations supply their own frames).
"""
import json
from pathlib import Path
import time

import numpy as np

from . import card as cardmod, rng
from .constants import MASS_ELECTRON, MASS_ETA, MASS_NEUTRON, MASS_PION_NEUTRAL, MASS_PROTON, momega, mphi, mrho
from .pion_inelastic import MDELTA, SPECIES

# Parent line per production channel as stock writes it (name, mass); None: no parent line (proton brem events
# start with the V). Channel name in the summary file: DMGenerator::Channel_Name.
PARENT = {"pi0_decay": ("pion", MASS_PION_NEUTRAL), "eta_decay": ("eta", MASS_ETA), "rho_decay": ("rho", mrho),
          "omega_decay": ("omega", momega), "phi_decay": ("phi", mphi), "V_decay": None, "Brem_V": None,
          "Proton_Bremsstrahlung": ("", 0.0), "proton_brem": None}
# Pseudoscalar_Mediator's parent line is the BeamDistribution proton as stock writes it: no name, mass 0, momentum
# sqrt(E_beam^2 - m_p^2) along z (Proton_Brem::GenDM pushes it unrotated); its DMGenerator's Channel_Name is empty
CHANNEL_NAME = {"V_decay": "Dark_Bremsstrahlung", "Brem_V": "Dark_Bremsstrahlung", "Proton_Bremsstrahlung": "",
                "proton_brem": "Dark_Bremsstrahlung"}  # proton_brem: Dark_Scalar's Generic_Bremsstrahlung
# Dark_Scalar's decay leptons by decay channel (scalar.CHANNELS): (name, PDG code) of the first and second
SCALAR_LEPTONS = ((("Decay_Electron", 11), ("Decay_Positron", -11)), (("Decay_Muon", 13), ("Decay_Antimuon", -13)))
FORMAT = "bdnmc-jax-events/1"
# the recoiling target particle (candidate field `electron`): NCE_electron's electron, or NCE_nucleon's nucleon or
# nucleus by the `target` field: (name, mass, PDG code). Nucleon_Scatter names a nucleon "proton" or "neutron" and,
# coherent, a nucleus by its material with the card's material mass.
ELECTRON = ("electron", MASS_ELECTRON, 11)
NUCLEONS = (("proton", MASS_PROTON, 2212), ("neutron", MASS_NEUTRON, 2112))


def _nucleus_pdg(Z, A):
    if A == 1:
        return 2212 if Z == 1 else 2112
    return 1000000000 + 10000 * int(round(Z)) + 10 * int(round(A))


def _targets(res):
    """The run's target table, indexed by the `target` field."""
    card = cardmod.parse_card(res["card"])
    if card.keymap.get("coherent") != "true":
        return NUCLEONS
    return tuple((m.name, m.mass, _nucleus_pdg(m.proton_number, m.proton_number + m.neutron_number))
                 for m in card.materials)


def _target(c, r, table):
    return table[int(c["target"][r])] if "target" in c else ELECTRON


def recoil_energy(p3, mass):
    """The target's total energy from its momentum, in float64: mass + T with T = p^2 / (sqrt(mass^2 + p^2) + mass).
    A float32 run stores a nucleus's energy as mass + T, where T (1e-5 GeV on 11 GeV for a coherent recoil) is below
    float32's resolution, but its momentum keeps T; float64 gives the stored energy back to rounding."""
    p3 = np.asarray(p3, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    p2 = (p3 * p3).sum(-1)
    return mass + p2 / (np.sqrt(mass * mass + p2) + mass)


def target_masses(res, rows=None):
    """Each candidate row's target mass (nucleon signals only: None for NCE_electron)."""
    c = res["candidates"]
    if "target" not in c:
        return None
    table = np.array([t[1] for t in _targets(res)])
    idx = np.asarray(c["target"]) if rows is None else np.asarray(c["target"])[rows]
    return table[idx]
HDF5_KEYS = ("block", "trial", "slot", "prob", "L", "dm", "electron", "recoil_dm", "vertex", "mediator", "parent",
             "crossing", "origin", "med_mass", "channel", "timing", "target", "delta", "nucleon",
             "species", "lepton2", "decay_channel", "lepton_crossing")  # per accepted DM, after event and weight;
# channel: index into the run's channels (attribute `channels`), cards with several production channels only


def _channels(res):
    """The run's channels (pipeline._result); a result from before they were recorded is the card's one channel."""
    if res.get("channels"):
        return res["channels"]
    ch = cardmod.parse_card(res["card"]).channels[0]
    return [{"production_channel": ch.production_channel, "vnum": res["vnum"], "trials": res["trials"],
             "se": res.get("se", 0.0)}]


def _channel_scale(res):
    """Per channel: Vnum / trials x efficiency (pipeline.channel_scale, without the import cycle)."""
    return np.array([ch["vnum"] / ch["trials"] * res["efficiency"] if ch["trials"] else 0.0
                     for ch in _channels(res)])


def collect(res):
    """A `pipeline.events(..., stream=True)` result with its per-batch device rows copied to the host and joined into
    `candidates`; other results unchanged."""
    if "device_rows" not in res:
        return res
    c = dict(res["candidates"])
    chunks = res["device_rows"]
    for k in (chunks[0][0] if chunks else ()):
        c[k] = np.concatenate([np.asarray(d[k])[:n] for d, n in chunks])
    if chunks and res.get("parent_is_mediator"):
        c["parent"] = c["mediator"]  # a brem event's parent is its V
    event = c.pop("event", np.zeros(0, np.int64)).astype(np.int64)
    return {k: v for k, v in res.items() if k != "device_rows"} | {"candidates": c, "event": event}


def accepted_events(res):
    """(row indices into res["candidates"] in output order, event number per row, starting at 1). A result of
    `pipeline.events` already holds only the accepted rows, in output order."""
    if res.get("output_order"):
        return np.arange(len(res["event"])), res["event"]
    c = res["candidates"]
    idx = np.nonzero(res["accepted_mask"])[0]
    # (block, trial, slot) order as one key; rows come in block order, two trial-sorted runs per block (DM 1, DM 2)
    key = (c["block"][idx].astype(np.int64) * rng.BLOCK + c["trial"][idx]) * 2 + (c["slot"][idx] >= rng.BLOCK)
    order = idx[np.argsort(key, kind="stable")]
    if res.get("weighted"):
        return order, np.arange(1, len(order) + 1)
    trial_id = c["block"][order].astype(np.int64) * rng.BLOCK + c["trial"][order]
    return order, np.cumsum(np.r_[True, trial_id[1:] != trial_id[:-1]]) if len(order) else np.zeros(0, int)


def row_weights(res, rows):
    """Weight per accepted DM; the weights sum to the run's predicted signal events (res["se"])."""
    c = res["candidates"]
    chan = np.asarray(c["channel"])[rows] if "channel" in c else None
    timing = np.asarray(c["timing"])[rows] if "timing" in c else None
    return _weights(res, np.asarray(c["prob"])[rows] if res.get("weighted") else None, len(rows), len(rows), chan,
                    timing)


def _weights(res, prob, n, total, chan=None, timing=None):
    """n weights. One channel: weighted, prob / trials x Vnum x efficiency; unweighted, each is se / total (total:
    the accepted rows of the whole run). Several channels (`chan`, each row's channel index): the row's channel
    scale, x prob weighted or x pMax unweighted. With a timing cut (`timing`, each row's factor) every weight is
    multiplied by its factor (unweighted: Vnum / trials x efficiency x pMax x factor), so they still sum to se."""
    if timing is not None:
        if res.get("weighted") or (chan is not None and len(_channels(res)) > 1):
            return _weights(res, prob, n, total, chan) * timing
        return res["vnum"] / res["trials"] * res["efficiency"] * res["pmax"] * np.asarray(timing, np.float64)
    if chan is not None and len(_channels(res)) > 1:
        scale = _channel_scale(res)[chan]
        return prob * scale if res.get("weighted") else scale * res["pmax"]
    if res.get("weighted"):
        return prob / res["trials"] * res["vnum"] * res["efficiency"]
    return np.full(n, res["se"] / max(total, 1))


def _g10(x):
    return "%.10g" % x


def _particle(name, p4, m, origin, end, cross=(0.0, 0.0)):
    mom = float(np.sqrt(p4[1] ** 2 + p4[2] ** 2 + p4[3] ** 2))
    vals = (p4[0], p4[1], p4[2], p4[3], m, *origin, *end, p4[0] - m, mom * cross[0], mom * cross[1])
    return name + " " + " ".join(_g10(v) for v in vals) + "\n"


def _model_report(card, fmt):
    """Model::Report: Kinetic_Mixing's m_V m_chi epsilon alpha_D, Pseudoscalar's m_a m_chi g_chi g_quark g_e,
    Scalar_Mediator's m_S epsilon_q epsilon_l epsilon_W Gamma_S."""
    if card.model == "Dark_Scalar":
        from . import scalar
        m_s, eps_l, eps_q, eps_w = scalar.params(card)
        vals = (m_s, eps_q, eps_l, eps_w, scalar.s_width(m_s, eps_l, eps_q, eps_w))
    elif card.model == "Pseudoscalar_Mediator":
        vals = [card.get(k) for k in ("dark_mediator_mass", "dark_matter_mass", "g_chi", "g_quark",
                                      "g_pseudoscalar_electron")]
    else:
        vals = (card.mass_v, card.mass_dm, card.epsilon, card.alpha_d)
    return " ".join(fmt % v for v in vals)


def _mediator(card):
    """The mediator line's name and mass: V and m_V, or Pseudoscalar and m_a."""
    if card.model == "Pseudoscalar_Mediator":
        return "Pseudoscalar", card.get("dark_mediator_mass")
    return "V", card.mass_v


NO_EVENTS = ("Inelastic_Nucleon_Scattering", "Inelastic_Nucleon_Scattering_Baryonic")  # no final state simulated


def _refuse_events(card):
    if card.signal_channel in NO_EVENTS:
        raise ValueError(f"{card.signal_channel} simulates no final state: stock allows summary output only (use "
                         "write_hdf5 for the accepted DM, their weights and vertices)")


def write_text(res, path, summary_path=None, run=None):
    """Write the accepted events in stock's comprehensive format to `path`; append stock's summary lines to
    `summary_path` if given. Returns the number of events written."""
    res = collect(res)
    card = cardmod.parse_card(res["card"])
    _refuse_events(card)
    run = run or card.keymap.get("run") or str(int(time.time()))
    chans = _channels(res)
    parents = [PARENT[ch["production_channel"]] for ch in chans]
    c = res["candidates"]
    rows, event = accepted_events(res)
    targets = _targets(res) if "target" in c else None
    zero4 = (0.0, 0.0, 0.0, 0.0)
    n_events = int(event[-1]) if len(event) else 0
    with open(path, "w") as f:
        f.write(f"Run {run}\n")
        i = 0
        while i < len(rows):
            j = i
            while j < len(rows) and event[j] == event[i]:
                j += 1
            r0 = rows[i]
            # weighted: stock prints the event's scatter probability (pMax, reset per DM) after the event number
            head = f"event {event[i]}" + (f" {_g10(c['prob'][r0])}" if res.get("weighted") else "")
            lines = [head + "\n"]
            if card.model == "Dark_Scalar":
                lines += _scalar_lines(c, rows[i:j], card)
                lines.append(f"endevent {event[i]}\n\n")
                f.write("".join(lines))
                i = j
                continue
            o = tuple(c["origin"][r0]) if "origin" in c else zero4
            ci = int(c["channel"][r0]) if "channel" in c else 0
            parent = parents[ci]
            if parent is not None:
                if chans[ci]["production_channel"] == "Proton_Bremsstrahlung":  # the beam proton, as stock writes it
                    pb = float(np.sqrt(card.beam_energy ** 2 - MASS_PROTON ** 2))
                    lines.append(_particle("", (pb, 0.0, 0.0, pb), 0.0, o, o))
                else:
                    lines.append(_particle(parent[0], c["parent"][r0], parent[1], o, o))
            # vector mesons: the V and its DM start at (0, 0, 0, 0) whatever the meson's position (pipeline._block)
            od = zero4 if chans[ci].get("mixing") else o
            v_name, m_v = _mediator(card)
            m_v = c["med_mass"][r0] if "med_mass" in c else m_v  # off-shell: Set_Mass(sqrt(s))
            lines.append(_particle(v_name, c["mediator"][r0], m_v, od, od))
            for r in rows[i:j]:
                v = tuple(c["vertex"][r])
                lines.append(_particle("DM", c["dm"][r], card.mass_dm, od, v, tuple(c["crossing"][r])))
                lines.append(_particle("Recoil_DM", c["recoil_dm"][r], card.mass_dm, v, zero4))
                if "species" in c:  # Pion_Inelastic: the Delta, then its nucleon and pion
                    n_name, n_mass, _, p_name, p_mass, _ = SPECIES[int(c["species"][r])]
                    lines.append(_particle("Delta", c["delta"][r], MDELTA, v, v))
                    lines.append(_particle(n_name, c["nucleon"][r], n_mass, v, zero4))
                    lines.append(_particle(p_name, c["electron"][r], p_mass, v, zero4))
                    continue
                name, mass, _ = _target(c, r, targets)
                if card.model == "Pseudoscalar_Mediator":
                    name = "Electron"  # Pseudoscalar::Prepare_Signal_Channel names its recoil Electron
                p4 = np.asarray(c["electron"][r], dtype=np.float64)
                if targets is not None:  # the energy from the momentum (float32 cannot hold a nucleus's T)
                    p4 = np.r_[recoil_energy(p4[1:], mass), p4[1:]]
                lines.append(_particle(name, p4, mass, v, zero4))
            lines.append(f"endevent {event[i]}\n\n")
            f.write("".join(lines))
            i = j
        f.write(f"\n Summary {_g10(res['se'])} {_model_report(card, '%.10g')} {card.signal_channel} "
                f"{_g10(card.pot)} {_g10(card.efficiency)} {n_events} \n")
    if summary_path is not None:
        # stock: one line per channel (its se, its Vnum, the total Vnum), then the total (BdNMC_Session.cpp)
        rep = _model_report(card, "%g")
        with open(summary_path, "a") as f:
            f.write(f"Run {run}\n")
            for ch in chans:
                name = CHANNEL_NAME.get(ch["production_channel"], ch["production_channel"])
                se_ch = ch.get("se", res["se"]) if len(chans) > 1 else res["se"]
                f.write(f"{name} {rep} {se_ch:g} {card.signal_channel} {card.pot:g} "
                        f"{card.efficiency:g} {n_events} {ch['vnum']:g} {res['vnum']:g}\n")
            f.write(f"Total {rep} {res['se']:g} {card.signal_channel} {card.pot:g} {card.efficiency:g} {n_events} \n")
    return n_events


def _scalar_lines(c, rows, card):
    """A Dark_Scalar event as stock writes it (Generic_Bremsstrahlung pushes the scalar, Two_Body_Decay_Gen its
    leptons, record_parent false): `Dark_Scalar` from (0, 0, 0, 0) to the decay vertex with its detector entry and
    exit, then each lepton whose path in the detector is > 0, from the vertex, end zero, with its own entry and exit
    (Ldet from inside: entry 0)."""
    from . import scalar
    m_s = scalar.params(card)[0]
    zero4 = (0.0, 0.0, 0.0, 0.0)
    out = []
    for r in rows:
        v = tuple(c["vertex"][r])
        out.append(_particle("Dark_Scalar", c["dm"][r], m_s, zero4, v, tuple(c["crossing"][r])))
        ch = int(c["decay_channel"][r])
        m_l = scalar.CHANNELS[ch][2]
        lc = c["lepton_crossing"][r]
        for (name, _), p4, cr in zip(SCALAR_LEPTONS[ch], (c["electron"][r], c["lepton2"][r]), (lc[:2], lc[2:])):
            if cr[1] > cr[0]:
                out.append(_particle(name, p4, m_l, v, zero4, tuple(cr)))
    return out


def write_hdf5(res, path, extra_attrs=None):
    """Write the accepted DM rows to an HDF5 file (group `accepted`, one row per DM) with the run's settings as
    attributes. Needs h5py (`pip install h5py`). Returns the number of rows written. A streamed `pipeline.events`
    result is written batch by batch as each batch's copy from the device arrives."""
    import h5py
    c = res["candidates"]
    stream = "device_rows" in res
    rows, event = (None, None) if stream else accepted_events(res)
    card_text = Path(res["card"]).read_text()
    with h5py.File(path, "w") as f:
        attrs = {"format": FORMAT, "card": card_text, "card_path": str(res["card"]), "seed": res["seed"],
                 "n_trials": res["n_trials"], "trials": res["trials"], "vnum": res["vnum"],
                 "efficiency": res["efficiency"], "se": res["se"], "se_weighted": res["se_weighted"],
                 "pmax": res["pmax"], "weighted": bool(res.get("weighted", False)),
                 "parent_sampler": res.get("parent_sampler", "stock"), "precision": res.get("precision", "float64"),
                 "n_hits": res["n_hits"], "channels": json.dumps(_channels(res))}
        for k, v in (attrs | (extra_attrs or {})).items():
            f.attrs[k] = v
        g = f.create_group("accepted")
        if stream:
            return _write_streamed(g, res)
        g["event"] = event
        g["weight"] = row_weights(res, rows)
        for k in HDF5_KEYS:
            if k == "parent" and res.get("parent_is_mediator") and "mediator" in g:
                g["parent"] = g["mediator"]  # brem from pipeline.events: the parent is the V; a hard link
            elif k in c:
                g[k] = np.asarray(c[k]) if res.get("output_order") else np.asarray(c[k])[rows]
    return len(rows)


def _write_streamed(g, res):
    """write_hdf5's rows for a streamed `pipeline.events` result, batch by batch as each batch's copy arrives."""
    chunks, n_rows = res["device_rows"], res["accepted"]
    keys = [k for k in HDF5_KEYS if chunks and k in chunks[0][0]]
    ds, a = {}, 0
    for d, n in chunks:
        part = {k: np.asarray(d[k])[:n] for k in keys}  # waits for these arrays' copies only
        part = {"event": np.asarray(d["event"])[:n].astype(np.int64),
                "weight": _weights(res, part["prob"], n, n_rows, part.get("channel"), part.get("timing"))} | part
        for k, v in part.items():
            if k not in ds:
                ds[k] = g.create_dataset(k, (n_rows,) + v.shape[1:], v.dtype)
            ds[k][a:a + n] = v
        a += n
    if res.get("parent_is_mediator") and "mediator" in g:
        g["parent"] = g["mediator"]  # a brem event's parent is its V; a hard link
    return n_rows


LENGTH_UNITS = {"m": 1.0, "cm": 100.0, "mm": 1000.0}  # per metre
TIME_UNITS = {"s": 1.0, "ns": 1e9}  # per second


def write_hepevt(res, path, origin=(0.0, 0.0, 0.0), rotation=None, length_unit="cm", time_unit="ns", dm_pdg=18,
                 dm_status=2, links="0 0 0 0", per_interaction=False):
    """The accepted events as HEPEVT-style text, the input of detector simulations' text generators (LArSoft's
    TextFileGen, edep-sim's HEPEVT kinematics): per event a line `<event index> <number of particles>`, then one line
    per particle `status pdg mother1 mother2 daughter1 daughter2 px py pz E m x y z t`, momenta and masses in GeV.
    Each accepted DM contributes its recoil electron (status 1, PDG 11: tracked; for NCE_nucleon its proton 2212 or
    neutron 2112, or, coherent, the nucleus 100ZZZAAA0; for Pion_Inelastic its nucleon and its pion, 111 or +-211,
    both status 1, without the Delta) and its recoil DM (status
    `dm_status`, PDG `dm_pdg`; 2 and 18 by default, so a simulation does not track it), both at the interaction point;
    `links` fills the mother1 mother2 daughter1 daughter2 fields (no links; a reader may want e.g. "0 -1 -1 -1").
    An event holds every interaction of one BdNMC event (each particle line carries its own vertex); with
    `per_interaction` each interaction is its own event instead, for readers that place all of an event's particles at
    one vertex (edep-sim). HEPEVT event i is then accepted row i, whose BdNMC event is `accepted_events(res)[1][i]`.
    The detector frame: position_det = rotation @ (position - origin) and momentum_det = rotation @ momentum, with
    `origin` (m) in BdNMC's beam frame and `rotation` a 3 x 3 matrix (identity by default); the experiment supplies
    both. Vertices are written in `length_unit` (m, cm or mm) and times in `time_unit` (s or ns). Unweighted results
    only: HEPEVT carries no event weight. Returns the number of events written."""
    if res.get("weighted"):
        raise ValueError("write_hepevt writes unweighted events: HEPEVT carries no event weight")
    res = collect(res)
    card = cardmod.parse_card(res["card"])
    _refuse_events(card)
    c = res["candidates"]
    rows, event = accepted_events(res)
    if card.model == "Dark_Scalar":
        return _scalar_hepevt(res, c, rows, event, path, origin, rotation, length_unit, time_unit, links,
                              per_interaction)
    targets = _targets(res) if "target" in c else None
    rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    vtx = np.asarray(c["vertex"], dtype=float)[rows]
    pos = (vtx[:, :3] - np.asarray(origin, dtype=float)) @ rot.T * LENGTH_UNITS[length_unit]
    t = vtx[:, 3] * TIME_UNITS[time_unit]
    e4, d4 = (np.asarray(c[k], dtype=float)[rows] for k in ("electron", "recoil_dm"))
    if targets is not None:  # nucleon signals: the target's energy from its momentum, as in write_text
        e4[:, 0] = recoil_energy(e4[:, 1:], target_masses(res, rows))
    pe, pd = e4[:, 1:] @ rot.T, d4[:, 1:] @ rot.T
    pion = "species" in c
    if pion:  # Pion_Inelastic: the nucleon and the pion are tracked (the Delta is not written)
        n4 = np.asarray(c["nucleon"], dtype=float)[rows]
        pn, sp = n4[:, 1:] @ rot.T, np.asarray(c["species"])[rows]
    per_row = 3 if pion else 2
    if per_interaction:
        starts = np.arange(len(event))
    else:
        starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]]) if len(event) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(event)]
    g = "{:.10g}".format
    with open(path, "w") as f:
        for i, (a, b) in enumerate(zip(starts, ends)):
            lines = [f"{i} {per_row * (b - a)}\n"]
            for r in range(a, b):
                x = " ".join(g(v) for v in (*pos[r], t[r]))
                if pion:
                    _, n_mass, n_pdg, _, mass, pdg = SPECIES[int(sp[r])]
                    lines.append(f"1 {n_pdg} {links} {g(pn[r, 0])} {g(pn[r, 1])} {g(pn[r, 2])} {g(n4[r, 0])} "
                                 f"{g(n_mass)} {x}\n")
                else:
                    _, mass, pdg = _target(c, rows[r], targets)
                lines.append(f"1 {pdg} {links} {g(pe[r, 0])} {g(pe[r, 1])} {g(pe[r, 2])} {g(e4[r, 0])} "
                             f"{g(mass)} {x}\n")
                lines.append(f"{dm_status} {dm_pdg} {links} {g(pd[r, 0])} {g(pd[r, 1])} {g(pd[r, 2])} {g(d4[r, 0])} "
                             f"{g(card.mass_dm)} {x}\n")
            f.write("".join(lines))
    return len(starts)


def _scalar_hepevt(res, c, rows, event, path, origin, rotation, length_unit, time_unit, links, per_interaction):
    """write_hepevt for Dark_Scalar: each accepted decay contributes its two leptons (status 1; PDG 11 and -11, or
    13 and -13) at the decay vertex; no dark-sector line."""
    from . import scalar
    rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    vtx = np.asarray(c["vertex"], dtype=float)[rows]
    pos = (vtx[:, :3] - np.asarray(origin, dtype=float)) @ rot.T * LENGTH_UNITS[length_unit]
    t = vtx[:, 3] * TIME_UNITS[time_unit]
    l1, l2 = (np.asarray(c[k], dtype=float)[rows] for k in ("electron", "lepton2"))
    p1, p2 = l1[:, 1:] @ rot.T, l2[:, 1:] @ rot.T
    ch = np.asarray(c["decay_channel"])[rows]
    if per_interaction:
        starts = np.arange(len(event))
    else:
        starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]]) if len(event) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(event)]
    g = "{:.10g}".format
    with open(path, "w") as f:
        for i, (a, b) in enumerate(zip(starts, ends)):
            lines = [f"{i} {2 * (b - a)}\n"]
            for r in range(a, b):
                x = " ".join(g(v) for v in (*pos[r], t[r]))
                m_l = scalar.CHANNELS[int(ch[r])][2]
                for (_, pdg), p, e in zip(SCALAR_LEPTONS[int(ch[r])], (p1[r], p2[r]), (l1[r, 0], l2[r, 0])):
                    lines.append(f"1 {pdg} {links} {g(p[0])} {g(p[1])} {g(p[2])} {g(e)} {g(m_l)} {x}\n")
            f.write("".join(lines))
    return len(starts)
