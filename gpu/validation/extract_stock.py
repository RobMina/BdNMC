"""Extract the V2 variables from a stock comprehensive event file into a .npz.

Stock writes, per accepted DM, the lines `DM`, `Recoil_DM`, `electron` (probscatter inserts the electron and then
the recoil right after the DM, so the electron's DM is the last `DM` line before it); for NCE_nucleon the recoil
line is `proton`, `neutron` or (coherent) the material instead (kept in the same `electron` array); the parent is the event's
`pion`, `eta`, `rho`, `omega` or `phi` line, or its `V` line when there is no meson (proton bremsstrahlung).
Pion_Inelastic writes `DM`, `Recoil_DM`, `Delta`, the nucleon (`Proton`, `Neutron`) and the pion (`pi0`, `pi+`,
`pi-`): the pion goes in the `electron` array (the particle its cuts act on), the Delta and the nucleon in their own
arrays, the pion's name in `pion_name`.
Pseudoscalar_Mediator writes an unnamed beam-proton line (skipped), `Pseudoscalar` (its parent) and `Electron`.
Dark_Scalar writes `Dark_Scalar` (kept as both the DM and the parent) and its decay leptons, `Decay_Electron` and
`Decay_Positron` or `Decay_Muon` and `Decay_Antimuon`, each when its path in the detector is > 0: the first in the
`electron` array, the second in `lepton2`, the first's name in `lepton_name`; the vertex is the leptons' origin
(the decay point). A scalar whose two leptons are not both written is an error.
Inelastic_Dark_Matter (lines `Dark_Matter_1`/`Dark_Matter_2`; extract_idm): NCE writes each scattered DM followed by
its `Recoil_Dark_Matter_<1|2>` and target (`Electron`, `Proton`, `Neutron` or the material); the parent is the event's
`Pi0` or `eta` line, or its first `Dark_Photon` line (brem). DM2_Signal_Decay writes the decayed `Dark_Matter_2`
(end: its decay point) and, at the end of the event, its products that hit (`Decay_Electron` `Decay_Positron`
`Decay_Dark_Matter_1`, or the muons); a `Dark_Matter_1` without a recoil after it is not a candidate (skipped).
Axion_Dark_Photon (extract_adp): Electron_Scatter writes each scattered `Axion` or `Dark_Photon` followed by its
`Recoil_Dark_Photon` or `Recoil_Axion` and the `Electron`; the parent is the event's `Pi0` or `eta` line, or the
candidate itself (brem_axion, Reactor_Production), or none (brem_dp with a decaying A': NaN). DP_gamma_a_Decay and
DP_e_ep_a_Decay write the decayed `Dark_Photon` (end: its decay point) and, at the end of the event, its products
(`Decay_Photon` `Decay_Axion`, or `Decay_Electron` `Decay_Positron` `Decay_Axion`); a meson's `Axion` that hits is
not a candidate there (skipped).
Particle line: name E px py pz m x0 y0 z0 t0 x1 y1 z1 t1 KE p*c0 p*c1 (Particle::report).
Usage: extract_stock.py <events.dat> <out.npz>
"""
import argparse
from pathlib import Path

import numpy as np


PARENTS = ("pion", "eta", "rho", "omega", "phi")
MEDIATORS = ("V", "Pseudoscalar")  # the event's parent when there is no meson (brem)
PIONS = ("pi0", "pi+", "pi-")
NUCLEONS = ("Proton", "Neutron")  # Pion_Inelastic's names (Nucleon_Scatter writes proton, neutron)
LEPTONS1, LEPTONS2 = ("Decay_Electron", "Decay_Muon"), ("Decay_Positron", "Decay_Antimuon")  # Dark_Scalar


def extract(path):
    """The recoil target line: `electron`, `proton` or `neutron` wherever it is, or (coherent NCE_nucleon, named by
    its material) the line right after `Recoil_DM` (probscatter inserts the target, then the recoil DM, right after
    the DM). Its name is kept in `target_name` when it is not an electron."""
    e, dm, par, vtx, names = [], [], [], [], []
    delta, nucleon = [], []
    l2, l2_after = [], []  # Dark_Scalar: second lepton, and the number of first leptons before it
    last_dm = last_pion = None
    prev = None
    with open(path) as f:
        for line in f:
            if line.startswith(("Run ", "event ", "endevent", "\n")) or not line.strip():
                if line.startswith("event "):
                    last_dm = last_pion = None
                prev = None
                continue
            if line.startswith(" "):  # a particle without a name (Pseudoscalar_Mediator's beam proton)
                prev = None
                continue
            tok = line.split()
            name = tok[0]
            if name == "Dark_Scalar":
                last_dm = last_pion = [float(x) for x in tok[1:5]]
            elif name in LEPTONS2:
                l2.append([float(x) for x in tok[1:5]])
                l2_after.append(len(e))
            elif name in PARENTS or (name in MEDIATORS and last_pion is None):
                last_pion = [float(x) for x in tok[1:5]]
            elif name == "DM":
                last_dm = [float(x) for x in tok[1:5]]
            elif name == "Delta":
                delta.append([float(x) for x in tok[1:5]])
            elif name in NUCLEONS:
                nucleon.append([float(x) for x in tok[1:5]])
            elif name in ("electron", "Electron", "proton", "neutron") + PIONS + LEPTONS1 or (
                    prev == "Recoil_DM" and name not in MEDIATORS + ("Recoil_DM",)):
                if last_dm is None or last_pion is None:
                    raise ValueError(f"{name} without DM/pion: {line!r}")
                names.append(name)
                e.append([float(x) for x in tok[1:5]])
                vtx.append([float(x) for x in tok[6:10]])
                dm.append(last_dm)
                par.append(last_pion)
            prev = name
    out = {"electron": np.array(e), "dm": np.array(dm), "parent": np.array(par), "vertex": np.array(vtx)}
    if any(n in LEPTONS1 for n in names) or l2:  # Dark_Scalar: one lepton pair per accepted scalar
        if len(l2) != len(e) or l2_after != list(range(1, len(e) + 1)):
            raise ValueError(f"{path}: {len(e)} first and {len(l2)} second decay leptons, not in pairs")
        return out | {"lepton2": np.array(l2), "lepton_name": np.array(names)}
    if delta:  # Pion_Inelastic: one Delta, nucleon and pion per accepted DM
        if not (len(delta) == len(nucleon) == len(e)):
            raise ValueError(f"{path}: {len(delta)} Delta, {len(nucleon)} nucleon and {len(e)} pion lines")
        out |= {"delta": np.array(delta), "nucleon": np.array(nucleon), "pion_name": np.array(names)}
    elif any(n not in ("electron", "Electron") for n in names):
        out["target_name"] = np.array(names)
    return out


IDM_DECAY = {"Decay_Electron": 0, "Decay_Muon": 0, "Decay_Positron": 1, "Decay_Antimuon": 1,
             "Decay_Dark_Matter_1": 2}


def _p4(tok):
    return [float(x) for x in tok[1:5]]


def extract_idm(path):
    """Inelastic_Dark_Matter events. NCE: per scattered DM its four-momentum (`dm`), state (`dm_state` 1 or 2),
    origin (`dm_origin`), interaction point (`vertex`, the DM's end), target recoil (`electron`, its name in
    `target_name`), outgoing DM (`recoil_dm`) and the event's parent. DM2_Signal_Decay: per decayed chi_2 the same
    `dm`, `dm_origin`, `vertex` (its decay point) and parent, and its products (`electron` l-, `lepton2` l+,
    `recoil_dm` chi_1; NaN when not written, `product_hit` which were) with the lepton's name in `lepton_name`
    (empty when neither lepton hit)."""
    events, cur = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("event "):
                cur = []
                events.append(cur)
            elif line.startswith(("Run ", "endevent", " Summary")) or not line.strip() or cur is None:
                continue
            else:
                cur.append(line.split())
    rows = {k: [] for k in ("dm", "dm_state", "dm_origin", "vertex", "parent", "electron", "recoil_dm", "lepton2",
                            "target_name", "product_hit", "lepton_name")}
    nan4 = [np.nan] * 4
    for ev in events:
        names = [t[0] for t in ev]
        parent = next((_p4(t) for t in ev if t[0] in ("Pi0", "eta", "Dark_Photon")), None)
        if parent is None:
            raise ValueError(f"{path}: an event without a Pi0, eta or Dark_Photon line")
        decays = [t for t in ev if t[0] in IDM_DECAY]
        nce = any(n.startswith("Recoil_Dark_Matter_") for n in names)
        n_dm2 = 0
        for i, t in enumerate(ev):
            if not t[0].startswith("Dark_Matter_"):
                continue
            state = int(t[0][-1])
            scattered = i + 1 < len(ev) and ev[i + 1][0] == f"Recoil_Dark_Matter_{3 - state}"
            if nce and not scattered:
                raise ValueError(f"{path}: {t[0]} without its recoil in an NCE event")
            if not nce and state == 1:
                continue  # DM2_Signal_Decay's chi_1 that hits: not a candidate
            rows["dm"].append(_p4(t))
            rows["dm_state"].append(state)
            rows["dm_origin"].append([float(x) for x in t[6:10]])
            rows["vertex"].append([float(x) for x in t[10:14]])
            rows["parent"].append(parent)
            if nce:
                rows["recoil_dm"].append(_p4(ev[i + 1]))
                rows["electron"].append(_p4(ev[i + 2]))
                rows["target_name"].append(ev[i + 2][0])
                continue
            n_dm2 += 1
            prods, hit = [nan4, nan4, nan4], [False] * 3
            for d in decays:
                prods[IDM_DECAY[d[0]]], hit[IDM_DECAY[d[0]]] = _p4(d), True
            rows["electron"].append(prods[0])
            rows["lepton2"].append(prods[1])
            rows["recoil_dm"].append(prods[2])
            rows["product_hit"].append(hit)
            rows["lepton_name"].append(next((d[0] for d in decays if IDM_DECAY[d[0]] == 0), ""))
        if not nce and n_dm2 != 1:
            raise ValueError(f"{path}: a DM2_Signal_Decay event with {n_dm2} decayed Dark_Matter_2 lines")
    return {k: np.array(v) for k, v in rows.items() if v}


ADP_DECAY = {"Decay_Photon": 0, "Decay_Electron": 0, "Decay_Positron": 1}  # Decay_Axion: 1 (gamma a), 2 (e e a)


def _events(path):
    events, cur = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("event "):
                cur = []
                events.append(cur)
            elif line.startswith(("Run ", "endevent", " Summary")) or not line.strip() or cur is None:
                continue
            else:
                cur.append(line.split())
    return events


def extract_adp(path):
    """Axion_Dark_Photon events. Electron_Scatter: per scattered axion or A' its four-momentum (`dm`), state
    (`dm_state` 1 axion, 2 A'), origin (`dm_origin`), interaction point (`vertex`), recoil electron (`electron`),
    outgoing particle (`recoil_dm`) and the event's parent. DP decays: per decayed A' the same `dm`, `dm_origin`,
    `vertex` (its decay point) and parent, and its products (`electron` the photon or e-, `lepton2` the axion or e+,
    `recoil_dm` the e e a axion; NaN when not written, `product_hit` which were)."""
    rows = {k: [] for k in ("dm", "dm_state", "dm_origin", "vertex", "parent", "electron", "recoil_dm", "lepton2",
                            "product_hit")}
    nan4 = [np.nan] * 4
    for ev in _events(path):
        names = [t[0] for t in ev]
        nce = any(n in ("Recoil_Dark_Photon", "Recoil_Axion") for n in names)
        meson = next((_p4(t) for t in ev if t[0] in ("Pi0", "eta")), None)
        n_dp = 0
        for i, t in enumerate(ev):
            if t[0] not in ("Axion", "Dark_Photon"):
                continue
            state = 1 if t[0] == "Axion" else 2
            scattered = i + 1 < len(ev) and ev[i + 1][0] == ("Recoil_Dark_Photon", "Recoil_Axion")[state - 1]
            if nce and not scattered:
                raise ValueError(f"{path}: {t[0]} without its recoil in an Electron_Scatter event")
            if not nce and state == 1:
                continue  # a DP decay signal's axion that hits: not a candidate
            parent = meson
            if parent is None:  # brem_axion, Reactor_Production: the candidate (from the origin); brem_dp's
                # decaying A': not written (its axion starts at the A' decay point)
                parent = _p4(t) if all(float(x) == 0 for x in t[6:10]) else nan4
            rows["dm"].append(_p4(t))
            rows["dm_state"].append(state)
            rows["dm_origin"].append([float(x) for x in t[6:10]])
            rows["vertex"].append([float(x) for x in t[10:14]])
            rows["parent"].append(parent)
            if nce:
                rows["recoil_dm"].append(_p4(ev[i + 1]))
                rows["electron"].append(_p4(ev[i + 2]))
                continue
            n_dp += 1
            prods, hit = [nan4, nan4, nan4], [False] * 3
            eea = "Decay_Electron" in names or "Decay_Positron" in names
            for d in ev:
                if d[0] in ADP_DECAY or d[0] == "Decay_Axion":
                    k = ADP_DECAY.get(d[0], 2 if eea else 1)
                    prods[k], hit[k] = _p4(d), True
            rows["electron"].append(prods[0])
            rows["lepton2"].append(prods[1])
            rows["recoil_dm"].append(prods[2])
            rows["product_hit"].append(hit)
        if not nce and n_dp != 1:
            raise ValueError(f"{path}: a DP decay event with {n_dp} decayed Dark_Photon lines")
    return {k: np.array(v) for k, v in rows.items() if v}


def is_adp(path):
    with open(path) as f:
        return any(line.startswith(("Recoil_Axion ", "Recoil_Dark_Photon ", "Decay_Axion ")) for line in f)


def is_idm(path):
    with open(path) as f:
        return any(line.startswith("Dark_Matter_") for line in f)


def extract_any(path):
    """extract_idm for an Inelastic_Dark_Matter event file, extract_adp for an Axion_Dark_Photon one, else
    extract."""
    if is_adp(path):
        return extract_adp(path)
    return extract_idm(path) if is_idm(path) else extract(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    d = extract_any(args.events)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **d)
    print(f"{args.out}: {len(d['electron'])} rows")


if __name__ == "__main__":
    main()
