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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    d = extract(args.events)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **d)
    print(f"{args.out}: {len(d['electron'])} electrons")


if __name__ == "__main__":
    main()
