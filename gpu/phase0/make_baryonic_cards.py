"""Write the NCE_nucleon_baryonic cards (DM-nucleon scattering with DMNscattering_Baryonic's cross sections, kinetic
mixing production) and their stock reference cards.

Each base card is a validated NCE_electron card with `signal_channel NCE_nucleon_baryonic`, so production and
detector are validated and the comparison tests the baryonic cross sections (quark couplings, form-factor
combinations, coherent A^2) through the nucleon machinery validated with NCE_nucleon.
- mb_pi0_baryonic (m_chi 5 and 20 MeV): 8.9 GeV, sphere, incoherent, T in [0.035, 0.9] GeV;
- he_pi0_baryonic_cuboid, he_brem_baryonic_cuboid: 120 GeV, cuboid, incoherent, T in [0.035, 2] GeV;
- mb_pi0_baryonic_coherent: coherent on carbon + hydrogen, T in [1e-5, 0.01] GeV;
- he_pi0_baryonic_coherent_argon_cuboid: coherent on argon, T in [1e-5, 0.01] GeV.
All at alpha_D 1e-3: the base cards' 0.1 would give scattering probabilities above 1 (the baryonic cross sections
go as alpha_D^2, with no kappa^2), and the first freeze's 1e-6 (v_config_baryonic.json, superseded before any
comparison) narrows the V so much that the pi0 -> gamma chi chi branching integral does not converge (stock warns and
goes on with a value 0.7 % high at m_chi 5 MeV and 10 % low at 20 MeV, the port refuses;
validation/branching_convergence.py).
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_baryonic_ad1e3.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so freeze only
after the stock runs are sized.
Usage: make_baryonic_cards.py [--dry-run] [--freeze]
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
# alpha_D 1e-3: the baryonic cross sections go as alpha_D^2 with no kappa^2, so at the base cards' 0.1 a DM's
# scattering probability is 0.14 (incoherent) to 54 (coherent argon) per detector crossing, at 1e-3 1.4e-5 to 5.4e-3;
# the branching integral converges for alpha_D >= 1e-5 (in about a second at 1e-3), not at 1e-6
B = {"signal_channel": "NCE_nucleon_baryonic", "alpha_D": 1e-3}
BHE = B | {"max_scatter_energy": 2.0}
BCOH = B | {"coherent": "true", "min_scatter_energy": 1e-5, "max_scatter_energy": 0.01}
ARGON = ["material Argon", "number_density 2.11e22", "proton_number 18", "neutron_number 22", "electron_number 18",
         "mass 37.2155"]
# point -> (source card, keys set or added, materials replacing the card's, or None)
POINTS = {
    "mb_pi0_baryonic_m005": ("mb_pi0_m005", B, None),
    "mb_pi0_baryonic_m020": ("mb_pi0_m020", B, None),
    "he_pi0_baryonic_cuboid_m005": ("he_pi0_cuboid_m005", BHE, None),
    "he_brem_baryonic_cuboid_m005": ("he_brem_cuboid_m005", BHE, None),
    "mb_pi0_baryonic_coherent_m005": ("mb_pi0_m005", BCOH, None),
    "he_pi0_baryonic_coherent_argon_cuboid_m005": ("he_pi0_cuboid_m005", BCOH, ARGON),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards at alpha_D 0.1, 2026-12-01; the acceptance per trial depends on
# the probability's shape, not its scale: he_brem 0.158, he_pi0 coherent argon 0.026, he_pi0 0.025, mb_pi0 coherent
# 1.4e-3, mb_pi0 1.2-1.3e-3) and stock's 5 (mb) and 26 (he) us per trial on a UVA core: 5e5 events per point,
# max_trials about 3x the need, parts of at most ~5 min
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "mb_pi0_baryonic_m005": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
    "mb_pi0_baryonic_m020": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
    "he_pi0_baryonic_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "he_brem_baryonic_cuboid_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": HE_W},
    "mb_pi0_baryonic_coherent_m005": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
    "he_pi0_baryonic_coherent_argon_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
}
PORT_TRIALS = {p: 2_000_000_000 if p.startswith("mb_pi0") else 80_000_000 for p in POINTS}
SEED0 = 2026121900  # above the first (alpha_D 1e-6) baryonic freeze's cards (2026121801-890), never reused
V_CONFIG = HERE.parent / "validation" / "v_config_baryonic_ad1e3.json"
MANIFEST = CARDS / "MANIFEST_baryonic_ad1e3.json"


def source(stem):
    path = CARDS / f"{stem}.dat"
    return path if path.exists() else CARDS / "ref" / f"{stem}.dat"


def point_card(stem, keys, materials=None):
    lines = source(stem).read_text().splitlines()
    if materials is not None:  # replace every material block
        i = next(j for j, ln in enumerate(lines) if ln.split()[:1] == ["material"])
        lines = lines[:i] + list(materials)
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:  # a new top-level key, before the detector block
            i = next(j for j, ln in enumerate(lines) if ln.split()[:1] == ["detector"])
            lines = lines[:i] + [f"{k} {v}"] + lines[i:]
    lines[0] = f"# NCE_nucleon_baryonic card, make_baryonic_cards.py from {stem}.dat (+ {'; '.join(f'{k} {v}' for k, v in keys.items())})."
    return [ln for ln in lines if not (ln.startswith("#") and ln is not lines[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for NCE_nucleon_baryonic (DMNscattering_Baryonic's cross sections; kinetic-mixing "
                       "production) at alpha_D 1e-3 on validated production cards: pi0 Sanford-Wang and bmpt, proton brem, two "
                       "masses, incoherent and coherent (carbon + hydrogen, argon). The recoil variables are the "
                       "nucleon's or nucleus's. Thresholds, binning and variables copied unchanged from v_config.json "
                       f"(sha256 {sha[:8]}...); only the points and stock runs differ. Stock references on UVA "
                       "standard nodes with the container build, unweighted split into parts "
                       "(make_baryonic_cards.py), 8 weighted replicas per point. Frozen before the first "
                       "NCE_nucleon_baryonic port-against-stock comparison. Supersedes v_config_baryonic.json (alpha_D 1e-6, "
                       "where the pi0 -> gamma chi chi branching integral does not converge), which was never "
                       "compared. compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": "2026-12-01",
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva",
                          "unweighted_parts": {stem[p]: SIZES[p]["unweighted"][2] for p in POINTS},
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva", "weighted_replicas": 8},
           "points": list(POINTS),
           "port_trials": {stem[p]: PORT_TRIALS[p] for p in POINTS},
           "V1": cfg["V1"], "V2": cfg["V2"]}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_baryonic_ad1e3.json (once)")
    args = ap.parse_args()
    me = Path(__file__).name
    taken = {s: p for s, p in used_seeds(CARDS, None).items() if me not in p.read_text(errors="replace")}
    out, manifest, seed = {}, [], SEED0

    def next_seed():
        nonlocal seed
        seed += 1
        if seed in taken:
            raise ValueError(f"seed {seed} already used by {taken[seed]}")
        return seed

    for point, (src, keys, mats) in POINTS.items():
        lines = point_card(src, keys, mats)
        samplesize, max_trials, parts = SIZES[point]["unweighted"]
        card = set_key(set_key(set_key(lines, "seed", next_seed()), "samplesize", samplesize), "max_trials", max_trials)
        out[CARDS / "ref" / f"{point}.dat"] = card
        manifest.append({"stem": f"ref/{point}", "point": point, "seed": seed, "samplesize": samplesize,
                         "max_trials": max_trials})
        for k in range(parts):
            c = set_key(set_key(set_key(lines, "seed", next_seed()), "samplesize", samplesize // parts),
                        "max_trials", max_trials // parts)
            out[CARDS / "ref_s" / f"{point}_p{k:02d}.dat"] = c
            manifest.append({"stem": f"ref_s/{point}_p{k:02d}", "point": point, "part": k, "n_parts": parts,
                             "seed": seed, "samplesize": samplesize // parts, "max_trials": max_trials // parts})
        total, reps = SIZES[point]["weighted"]
        for k in range(reps):
            c = set_key(set_key(set_key(lines, "seed", next_seed()), "samplesize", 1_000_000_000),
                        "max_trials", total // reps)
            c = set_key(c, "output_mode", "summary") + ["weighted true"]
            out[CARDS / "ref_w" / f"{point}_r{k}.dat"] = c
            manifest.append({"stem": f"ref_w/{point}_r{k}", "point": point, "replica": k, "seed": seed,
                             "max_trials": total // reps})
    if not args.dry_run:
        for path, card in out.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(card) + "\n")
        MANIFEST.write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
