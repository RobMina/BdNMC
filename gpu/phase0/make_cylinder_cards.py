"""Write the cylinder-detector cards and their stock reference cards.

Each base card is a validated card with only its detector block replaced by a `detector cylinder`, so the
production, parent law and signal are ones the port has validated, and the comparison tests the cylinder alone:
- mb_pi0_cyl: mb_pi0_m005 (pi0_sanfordwang, 8.9 GeV) with a cylinder along the beam in place of the sphere (in
  through the front face, out through the back face or the side);
- he_pi0_cyl_tilted: he_pi0_cuboid_m005 (bmpt, 120 GeV) with a cylinder tilted from the beam (det-theta 0.3,
  det-phi 0.5);
- he_brem_cyl_across: he_brem_cuboid_m005 (proton brem) with a cylinder across the beam (det-theta pi/2: in and
  out through the side, the faces parallel to most rays);
- mb_brem_cyl: mb_brem_m005 with the along-beam cylinder of mb_pi0_cyl;
- he_list_cyl: he_list_cuboid_m005 (particle list with particle_list_position, so the DM start away from the
  origin) with a cylinder along the beam.
Per point: cards/ref/<point>.dat (the whole unweighted reference, the card the port's V set runs),
cards/ref_s/<point>_p<kk>.dat (its split parts) and cards/ref_w/<point>_r<k>.dat (weighted replicas). Seeds from
SEED0, unique over cards/. With --freeze it also writes validation/v_config_cylinder.json (v_config.json's V1/V2
unchanged), once: it is never overwritten, so freeze only after the stock runs are sized.
Usage: make_cylinder_cards.py [--dry-run] [--freeze]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
ALONG_MB = {"x-position": 0.0, "y-position": -1.9, "z-position": 491.0, "length": 10.0, "radius": 5.0,
            "det-theta": 0.0, "det-phi": 0.0}
ALONG_HE = {"x-position": 0.0, "y-position": -2.0, "z-position": 500.0, "length": 10.0, "radius": 3.0,
            "det-theta": 0.0, "det-phi": 0.0}
TILTED = {"x-position": 0.5, "y-position": -2.0, "z-position": 500.0, "length": 8.0, "radius": 2.5,
          "det-theta": 0.3, "det-phi": 0.5}
ACROSS = {"x-position": 0.0, "y-position": -1.0, "z-position": 500.0, "length": 6.0, "radius": 2.0,
          "det-theta": math.pi / 2, "det-phi": 0.0}
# point -> (source card, cylinder)
POINTS = {
    "mb_pi0_cyl_m005": ("mb_pi0_m005", ALONG_MB),
    "he_pi0_cyl_tilted_m005": ("he_pi0_cuboid_m005", TILTED),
    "he_brem_cyl_across_m005": ("he_brem_cuboid_m005", ACROSS),
    "mb_brem_cyl_m005": ("mb_brem_m005", ALONG_MB),
    "he_list_cyl_m005": ("he_list_cuboid_m005", ALONG_HE),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-11-30, accepted per trial: he_brem_cyl_across 0.174,
# mb_brem_cyl 0.130, he_list_cyl 0.037, he_pi0_cyl_tilted 0.024, mb_pi0_cyl 1.1e-3) and stock's 5 (mb) and 26 (he)
# us per trial on a UVA core: 5e5 events per point, max_trials about 3x the expected need, parts of at most ~5 min
SIZES = {
    "mb_pi0_cyl_m005": {"unweighted": (500_000, 1_500_000_000, 8), "weighted": (480_000_000, 8)},
    "he_pi0_cyl_tilted_m005": {"unweighted": (500_000, 70_000_000, 4), "weighted": (80_000_000, 8)},
    "he_brem_cyl_across_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": (80_000_000, 8)},
    "mb_brem_cyl_m005": {"unweighted": (500_000, 15_000_000, 4), "weighted": (80_000_000, 8)},
    "he_list_cyl_m005": {"unweighted": (500_000, 50_000_000, 4), "weighted": (80_000_000, 8)},
}
PORT_TRIALS = {p: 2_000_000_000 if p == "mb_pi0_cyl_m005" else 80_000_000 for p in POINTS}
SEED0 = 2026121000  # above the vector cards (last 2026120759); the multi-channel cards use 20261130xx
V_CONFIG = HERE.parent / "validation" / "v_config_cylinder.json"
DETECTOR_KEYS = {"detector", "x-position", "y-position", "z-position", "radius", "width", "height", "length",
                 "det-phi", "det-theta", "det-psi"}


def point_card(source, cyl):
    lines = (CARDS / f"{source}.dat").read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.split()[:1] == ["detector"])
    j = i
    while j < len(lines) and lines[j].split()[:1] and lines[j].split()[0] in DETECTOR_KEYS:
        j += 1
    body = ["detector cylinder"] + [f"{k} {v!r}" for k, v in cyl.items()]
    card = lines[:i] + body + lines[j:]
    card[0] = f"# Cylinder-detector card, make_cylinder_cards.py from {source}.dat (detector block replaced)."
    return [ln for ln in card if not (ln.startswith("#") and ln is not card[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for the cylinder detector (detector_cylinder::Ldet): along, tilted from and across the "
                       "beam, with pi0_sanfordwang, bmpt, proton-brem and particle-list production taken unchanged "
                       "from validated cards. Thresholds, binning and variables copied unchanged from v_config.json "
                       f"(sha256 {sha[:8]}...); only the points and stock runs differ. Stock references on UVA "
                       "standard nodes with the container build, unweighted split into parts "
                       "(make_cylinder_cards.py), 8 weighted replicas per point. Frozen before the first cylinder "
                       "port-against-stock comparison. compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": "2026-11-30",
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
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_cylinder.json (once)")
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

    for point, (source, cyl) in POINTS.items():
        lines = point_card(source, cyl)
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
        (CARDS / "MANIFEST_cylinder.json").write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
