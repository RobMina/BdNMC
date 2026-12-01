"""Write the card-option cards (dist_mod position_offset, max_meson_momentum, Sanford-Wang parameter files,
timing_cut) and their stock reference cards.

Each base card is a validated card with one option added, so the comparison tests the option alone:
- he_pi0_offset_cuboid, he_brem_offset_cuboid, he_list_offset_cuboid: a `dist_mod position_offset` block (offsets
  with fractions, which stock reads with stoi: x-offset 1.6 is 1) on bmpt pi0, proton brem and a particle list
  with positions;
- he_pi0_pmax_cuboid, he_eta_pmax_cuboid: `max_meson_momentum 20` on bmpt pi0 and bpmt_k0 eta (BMPT's range is
  otherwise up to about 118 GeV);
- mb_pi0_swfile, mb_eta_swfile: a `sanfordwang_file` (cards/params/sw_pi0.dat, sw_k0.dat) on pi0_sanfordwang and
  k0_sanfordwang;
- mb_pi0_timing, he_pi0_timing_cuboid: a `timing_cut` on the m_chi 45 MeV pi0 cards, chosen so that the timing
  factors spread over (0, 1).
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_cardopts.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so freeze only
after the stock runs are sized.
Usage: make_cardopts_cards.py [--dry-run] [--freeze]
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
OFFSET_PI0 = ["dist_mod position_offset", "x-offset 1.6", "z-offset 100.9"]  # stoi: (1, 0, 100)
OFFSET_BREM = ["dist_mod position_offset", "y-offset -1", "z-offset 100"]
OFFSET_LIST = ["dist_mod position_offset", "x-offset 1", "z-offset 50.5"]  # stoi: z 50
# point -> (source card, lines added in the channel block, top-level lines added)
POINTS = {
    "he_pi0_offset_cuboid_m005": ("he_pi0_cuboid_m005", OFFSET_PI0, []),
    "he_brem_offset_cuboid_m005": ("he_brem_cuboid_m005", OFFSET_BREM, []),
    "he_list_offset_cuboid_m005": ("he_list_cuboid_m005", OFFSET_LIST, []),
    "he_pi0_pmax_cuboid_m005": ("he_pi0_cuboid_m005", ["max_meson_momentum 20"], []),
    "he_eta_pmax_cuboid_m005": ("he_eta_cuboid_m005", ["max_meson_momentum 20"], []),
    "mb_pi0_swfile_m005": ("mb_pi0_m005", ["sanfordwang_file phase0/cards/params/sw_pi0.dat"], []),
    "mb_eta_swfile_m005": ("mb_eta_m005", ["sanfordwang_file phase0/cards/params/sw_k0.dat"], []),
    "mb_pi0_timing_m045": ("mb_pi0_m045", [], ["timing_cut 1e-8"]),
    "he_pi0_timing_cuboid_m045": ("he_pi0_cuboid_m045", [], ["timing_cut 2e-11"]),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-11-30, accepted per trial: he_brem_offset 0.168,
# he_pi0_offset 0.0165, he_list_offset 0.0148, he_pi0_timing 0.0137, he_pi0_pmax 2.9e-3, he_eta_pmax 1.1e-3,
# mb_pi0_swfile 5.8e-4, mb_pi0_timing 4.9e-4, mb_eta_swfile 2.5e-4; timing factors: he median 0.51, mb 0.20) and
# stock's 5 (mb) and 26 (he) us per trial on a UVA core: 5e5 events per point, max_trials about 3x the need, parts of
# about 5 min
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "he_pi0_offset_cuboid_m005": {"unweighted": (500_000, 100_000_000, 4), "weighted": HE_W},
    "he_brem_offset_cuboid_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": HE_W},
    "he_list_offset_cuboid_m005": {"unweighted": (500_000, 110_000_000, 4), "weighted": HE_W},
    "he_pi0_pmax_cuboid_m005": {"unweighted": (500_000, 500_000_000, 16), "weighted": HE_W},
    "he_eta_pmax_cuboid_m005": {"unweighted": (500_000, 1_300_000_000, 40), "weighted": HE_W},
    "mb_pi0_swfile_m005": {"unweighted": (500_000, 2_600_000_000, 16), "weighted": MB_W},
    "mb_eta_swfile_m005": {"unweighted": (500_000, 6_000_000_000, 32), "weighted": MB_W},
    "mb_pi0_timing_m045": {"unweighted": (500_000, 3_000_000_000, 16), "weighted": MB_W},
    "he_pi0_timing_cuboid_m045": {"unweighted": (500_000, 110_000_000, 4), "weighted": HE_W},
}
PORT_TRIALS = {p: (2_000_000_000 if p.startswith("mb_") else 200_000_000 if "pmax" in p else 80_000_000)
               for p in POINTS}
SEED0 = 2026121100  # above the cylinder cards (last 2026121069)
V_CONFIG = HERE.parent / "validation" / "v_config_cardopts.json"


def source(stem):
    path = CARDS / f"{stem}.dat"
    return path if path.exists() else CARDS / "ref" / f"{stem}.dat"


def point_card(stem, channel_lines, top_lines):
    lines = source(stem).read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.split()[:1] == ["production_distribution"])
    # after the channel block's own keys that follow production_distribution (particle_list_file, ...)
    j = i + 1
    while j < len(lines) and lines[j].split()[:1] and lines[j].split()[0] in (
            "particle_list_file", "particle_list_position", "zmin", "zmax", "ptmax", "ptmin", "meson_per_pi0"):
        j += 1
    card = lines[:j] + list(channel_lines) + lines[j:] + list(top_lines)
    card[0] = (f"# Card-option card, make_cardopts_cards.py from {stem}.dat (+ "
               f"{'; '.join(channel_lines + top_lines)}).")
    return [ln for ln in card if not (ln.startswith("#") and ln is not card[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for the card options dist_mod position_offset (pi0, brem, particle list), "
                       "max_meson_momentum (bmpt pi0, bpmt_k0 eta), Sanford-Wang parameter files (pi0, K0) and "
                       "timing_cut (pi0 at 8.9 and 120 GeV), each added to a validated card. Thresholds, binning and "
                       f"variables copied unchanged from v_config.json (sha256 {sha[:8]}...); only the points and "
                       "stock runs differ. Stock references on UVA standard nodes with the container build, "
                       "unweighted split into parts (make_cardopts_cards.py), 8 weighted replicas per point. Frozen "
                       "before the first card-option port-against-stock comparison. compare_v.py records this file's "
                       "sha256.",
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
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_cardopts.json (once)")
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

    for point, (src, chan_lines, top_lines) in POINTS.items():
        lines = point_card(src, chan_lines, top_lines)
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
        (CARDS / "MANIFEST_cardopts.json").write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
