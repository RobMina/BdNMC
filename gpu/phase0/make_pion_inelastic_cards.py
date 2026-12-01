"""Write the Pion_Inelastic cards (Delta production, Delta -> N pi, kinetic mixing) and their stock reference cards.

Each base card is a validated NCE_electron card with the signal channel changed, so production and detector are
validated and the comparison tests the Delta cross section, its tables, the Delta kinematics and decay, and the
pion cuts (the card's min/max_scatter_energy act on the pion's kinetic energy):
- mb_pi0_pioninel (m_chi 5 and 20 MeV): 8.9 GeV, Sanford-Wang, sphere; pion T in (0.035, 0.9) GeV (the upper cut
  matters);
- he_pi0_pioninel_cuboid, he_brem_pioninel_cuboid: 120 GeV, bmpt and proton brem, cuboid; pion T above 0.035 GeV;
- mb_pi0_pioninel_charged, he_pi0_pioninel_charged_cuboid: `Pion_Inelastic_Charged` (pi0 or a charged pion);
- mb_pi0_deltagamma: `Inelastic_Delta_to_Gamma`, which stock's constructor turns into Pion_Inelastic.
alpha_D, epsilon and the masses are the base cards' (probabilities far below 1: the cross section goes as
alpha alpha_D epsilon^2).
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_pioninel.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so freeze only
after the stock runs are sized.
Usage: make_pion_inelastic_cards.py [--dry-run] [--freeze]
"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
P = {"signal_channel": "Pion_Inelastic"}
PC = {"signal_channel": "Pion_Inelastic_Charged"}
PG = {"signal_channel": "Inelastic_Delta_to_Gamma"}
# point -> (source card, keys set or added, materials replacing the card's, or None)
POINTS = {
    "mb_pi0_pioninel_m005": ("mb_pi0_m005", P, None),
    "mb_pi0_pioninel_m020": ("mb_pi0_m020", P, None),
    "he_pi0_pioninel_cuboid_m005": ("he_pi0_cuboid_m005", P, None),
    "he_brem_pioninel_cuboid_m005": ("he_brem_cuboid_m005", P, None),
    "mb_pi0_pioninel_charged_m005": ("mb_pi0_m005", PC, None),
    "he_pi0_pioninel_charged_cuboid_m005": ("he_pi0_cuboid_m005", PC, None),
    "mb_pi0_deltagamma_m005": ("mb_pi0_m005", PG, None),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-12-01, accepted per trial: he_brem 0.154, he_pi0 (both
# variants) 0.0243, mb_pi0 8.0e-4 (m_chi 5 MeV, all three variants) and 8.3e-4 (20 MeV)) and stock's 5 (mb) and 26
# (he) us per trial on a UVA core: 5e5 events per point, max_trials about 3x the need, parts of ~10 min. Stock samples
# the Delta energy for every hit in weighted mode (~2500 proposals each at 120 GeV), so its jobs get a 2 h limit.
SIZED = True
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "mb_pi0_pioninel_m005": {"unweighted": (500_000, 2_000_000_000, 16), "weighted": MB_W},
    "mb_pi0_pioninel_m020": {"unweighted": (500_000, 2_000_000_000, 16), "weighted": MB_W},
    "he_pi0_pioninel_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "he_brem_pioninel_cuboid_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": HE_W},
    "mb_pi0_pioninel_charged_m005": {"unweighted": (500_000, 2_000_000_000, 16), "weighted": MB_W},
    "he_pi0_pioninel_charged_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "mb_pi0_deltagamma_m005": {"unweighted": (500_000, 2_000_000_000, 16), "weighted": MB_W},
}
PORT_TRIALS = {p: 2_000_000_000 if p.startswith("mb_pi0") else 80_000_000 for p in POINTS}
SEED0 = 2026122000  # above the baryonic alpha_D 1e-3 cards (last 2026121990)
V_CONFIG = HERE.parent / "validation" / "v_config_pioninel.json"
MANIFEST = CARDS / "MANIFEST_pioninel.json"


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
    lines[0] = f"# Pion_Inelastic card, make_pion_inelastic_cards.py from {stem}.dat (+ {'; '.join(f'{k} {v}' for k, v in keys.items())})."
    return [ln for ln in lines if not (ln.startswith("#") and ln is not lines[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for Pion_Inelastic (Delta production off nucleons, Delta -> N pi; kinetic mixing), its "
                       "charged-pion variant and Inelastic_Delta_to_Gamma, on validated production cards: pi0 "
                       "Sanford-Wang and bmpt, proton brem, two masses. The recoil variables are the pion's (the "
                       "particle the cuts act on). Thresholds, binning and variables copied unchanged from "
                       f"v_config.json (sha256 {sha[:8]}...); only the points and stock runs differ. Stock "
                       "references on UVA standard nodes with the container build, unweighted split into parts "
                       "(make_pion_inelastic_cards.py), 8 weighted replicas per point. Frozen before the first "
                       "Pion_Inelastic port-against-stock comparison. compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": date.today().isoformat(),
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
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_pioninel.json (once)")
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
            if not SIZED:
                raise SystemExit("--freeze before the stock runs are sized (set SIZES from the port's rates)")
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
