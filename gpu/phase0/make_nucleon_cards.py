"""Write the NCE_nucleon cards (incoherent DM-nucleon scattering, kinetic mixing) and their stock reference cards.

Each base card is a validated NCE_electron card with `signal_channel NCE_nucleon`, so production and detector are
validated and the comparison tests the nucleon signal: the cross-section tables, the proton/neutron split, the
kinetic-energy window (the card's min/max_scatter_energy bound the nucleon's T) and the recoil kinematics.
- mb_pi0_nucleon (m_chi 5 and 20 MeV), mb_brem_nucleon: 8.9 GeV, sphere, T in [0.035, 0.9] GeV;
- he_pi0_nucleon_cuboid (5 and 45 MeV), he_brem_nucleon_cuboid, he_list_nucleon_cuboid: 120 GeV, cuboid, T in
  [0.035, 2] GeV, max_dm_energy 120 (the table up to the beam energy, 1200 points);
- mb_pi0_nucleon_coarse: dm_energy_resolution 0.3 and max_dm_energy 6, where stock's table is stretched by 5.1 %
  (20 points spaced (6 - 0.008) / 19 = 0.315 apart, computed 0.3 apart); the default 0.1 GeV grid is stretched by
  1.07 % at 8.9 GeV and 0.08 % at 120 GeV (m_chi 5 MeV).
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_nucleon.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so freeze only
after the stock runs are sized.
Usage: make_nucleon_cards.py [--dry-run] [--freeze]
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
HE = {"signal_channel": "NCE_nucleon", "max_scatter_energy": 2.0}
MB = {"signal_channel": "NCE_nucleon"}
# point -> (source card, keys set or added)
POINTS = {
    "mb_pi0_nucleon_m005": ("mb_pi0_m005", MB),
    "mb_pi0_nucleon_m020": ("mb_pi0_m020", MB),
    "mb_brem_nucleon_m005": ("mb_brem_m005", MB),
    "he_pi0_nucleon_cuboid_m005": ("he_pi0_cuboid_m005", HE),
    "he_pi0_nucleon_cuboid_m045": ("he_pi0_cuboid_m045", HE),
    "he_brem_nucleon_cuboid_m005": ("he_brem_cuboid_m005", HE),
    "he_list_nucleon_cuboid_m005": ("he_list_cuboid_m005", HE),
    "mb_pi0_nucleon_coarse_m005": ("mb_pi0_m005", MB | {"dm_energy_resolution": 0.3, "max_dm_energy": 6}),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-11-30, accepted per trial: he_brem 0.157, mb_brem 0.096,
# he_pi0 m045 0.030, he_list 0.028, he_pi0 m005 0.025, mb_pi0 1.1-1.2e-3) and stock's 5 (mb) and 26 (he) us per
# trial on a UVA core: 5e5 events per point, max_trials about 3x the need, parts of at most ~5 min
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "mb_pi0_nucleon_m005": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
    "mb_pi0_nucleon_m020": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
    "mb_brem_nucleon_m005": {"unweighted": (500_000, 16_000_000, 4), "weighted": HE_W},
    "he_pi0_nucleon_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "he_pi0_nucleon_cuboid_m045": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "he_brem_nucleon_cuboid_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": HE_W},
    "he_list_nucleon_cuboid_m005": {"unweighted": (500_000, 60_000_000, 4), "weighted": HE_W},
    "mb_pi0_nucleon_coarse_m005": {"unweighted": (500_000, 1_300_000_000, 8), "weighted": MB_W},
}
PORT_TRIALS = {p: 2_000_000_000 if p.startswith("mb_pi0") else 80_000_000 for p in POINTS}
SEED0 = 2026121400  # above the card-option cards (last 2026121317)
V_CONFIG = HERE.parent / "validation" / "v_config_nucleon.json"


def source(stem):
    path = CARDS / f"{stem}.dat"
    return path if path.exists() else CARDS / "ref" / f"{stem}.dat"


def point_card(stem, keys):
    lines = source(stem).read_text().splitlines()
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:  # a new top-level key, before the detector block
            i = next(j for j, ln in enumerate(lines) if ln.split()[:1] == ["detector"])
            lines = lines[:i] + [f"{k} {v}"] + lines[i:]
    lines[0] = f"# NCE_nucleon card, make_nucleon_cards.py from {stem}.dat (+ {'; '.join(f'{k} {v}' for k, v in keys.items())})."
    return [ln for ln in lines if not (ln.startswith("#") and ln is not lines[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for NCE_nucleon (incoherent DM-nucleon elastic scattering, kinetic mixing) on "
                       "validated production cards: pi0 Sanford-Wang and bmpt, proton brem, a particle list, two "
                       "masses each, and a coarse cross-section table. The recoil variables (E_e, theta_e, ...) are "
                       "the nucleon's. Thresholds, binning and variables copied unchanged from v_config.json (sha256 "
                       f"{sha[:8]}...); only the points and stock runs differ. Stock references on UVA standard nodes "
                       "with the container build, unweighted split into parts (make_nucleon_cards.py), 8 weighted "
                       "replicas per point. Frozen before the first NCE_nucleon port-against-stock comparison. "
                       "compare_v.py records this file's sha256.",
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
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_nucleon.json (once)")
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

    for point, (src, keys) in POINTS.items():
        lines = point_card(src, keys)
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
        (CARDS / "MANIFEST_nucleon.json").write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
