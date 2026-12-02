"""Write the Inelastic_Nucleon_Scattering cards (tabulated inelastic DM-nucleon cross sections, kinetic mixing) and
their stock reference cards.

Each base card is a validated NCE_electron card with the signal channel changed, `output_mode summary` (stock refuses
comprehensive output for these channels) and a `scatter_dist_filename` table from make_inelastic_tables.py (synthetic:
stock ships none). Stock writes no events for this signal, so the comparison is V1 and the secondary (rates) only:
- mb_pi0_inelnuc (m_chi 5 and 20 MeV): 8.9 GeV, Sanford-Wang, sphere, the even table;
- he_pi0_inelnuc_cuboid, he_brem_inelnuc_cuboid: 120 GeV, bmpt and proton brem, cuboid, the even table;
- he_pi0_inelnuc_baryonic_cuboid: `Inelastic_Nucleon_Scattering_Baryonic` (the (alpha_D / alpha_D_file)^2 scaling);
- mb_pi0_inelnuc_uneven: the log-spaced table (stock's Linear_Interpolation stretches it evenly).
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_inelnuc.json (v_config.json's V1, V2 null), once: it is never overwritten, so freeze only after
the stock runs are sized.
Usage: make_inelastic_nucleon_cards.py [--dry-run] [--freeze]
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
EVEN, UNEVEN = "phase0/cards/params/inelastic_nucleon_even.dat", "phase0/cards/params/inelastic_nucleon_uneven.dat"
I = {"signal_channel": "Inelastic_Nucleon_Scattering", "output_mode": "summary", "scatter_dist_filename": EVEN}
IB = I | {"signal_channel": "Inelastic_Nucleon_Scattering_Baryonic"}
IU = I | {"scatter_dist_filename": UNEVEN}
# point -> (source card, keys set or added, materials replacing the card's, or None)
POINTS = {
    "mb_pi0_inelnuc_m005": ("mb_pi0_m005", I, None),
    "mb_pi0_inelnuc_m020": ("mb_pi0_m020", I, None),
    "he_pi0_inelnuc_cuboid_m005": ("he_pi0_cuboid_m005", I, None),
    "he_brem_inelnuc_cuboid_m005": ("he_brem_cuboid_m005", I, None),
    "he_pi0_inelnuc_baryonic_cuboid_m005": ("he_pi0_cuboid_m005", IB, None),
    "mb_pi0_inelnuc_uneven_m005": ("mb_pi0_m005", IU, None),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-12-01, accepted per trial: he_brem 0.0825, he_pi0 (both
# channels) 0.0117, mb_pi0 2.4e-4 (5 and 20 MeV), mb_pi0 uneven 8.9e-5) and stock's 5 (mb) and 26 (he) us per trial
# on a UVA core. No V2, so 1e5 events per point (the secondary's statistics ~0.3 %, within its 1 % tolerance),
# max_trials about 3x the need, parts of ~10 min and each part's max_trials far below stock's int limit (2^31; the
# unsplit uneven reference card's 3.4e9 would wrap, and only its parts are run).
SIZED = True
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "mb_pi0_inelnuc_m005": {"unweighted": (100_000, 1_250_000_000, 8), "weighted": MB_W},
    "mb_pi0_inelnuc_m020": {"unweighted": (100_000, 1_250_000_000, 8), "weighted": MB_W},
    "he_pi0_inelnuc_cuboid_m005": {"unweighted": (100_000, 26_000_000, 4), "weighted": HE_W},
    "he_brem_inelnuc_cuboid_m005": {"unweighted": (100_000, 4_000_000, 4), "weighted": HE_W},
    "he_pi0_inelnuc_baryonic_cuboid_m005": {"unweighted": (100_000, 26_000_000, 4), "weighted": HE_W},
    "mb_pi0_inelnuc_uneven_m005": {"unweighted": (100_000, 3_400_000_000, 32), "weighted": MB_W},
}
PORT_TRIALS = {p: 2_000_000_000 if p.startswith("mb_pi0") else 80_000_000 for p in POINTS}
SEED0 = 2026122200  # above the Pion_Inelastic cards (last 2026122139)
V_CONFIG = HERE.parent / "validation" / "v_config_inelnuc.json"
MANIFEST = CARDS / "MANIFEST_inelnuc.json"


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
    lines[0] = f"# Inelastic_Nucleon_Scattering card, make_inelastic_nucleon_cards.py from {stem}.dat (+ {'; '.join(f'{k} {v}' for k, v in keys.items())})."
    return [ln for ln in lines if not (ln.startswith("#") and ln is not lines[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1 for Inelastic_Nucleon_Scattering and its baryonic version (tabulated cross sections from "
                       "scatter_dist_filename, synthetic tables from make_inelastic_tables.py; kinetic-mixing "
                       "production) on validated production cards: pi0 Sanford-Wang and bmpt, proton brem, two "
                       "masses, an even and a log-spaced table. V2 is null: stock simulates no final state and "
                       "writes no events for these channels (summary output only), so the rates (V1 and the "
                       f"secondary) are compared. V1 copied unchanged from v_config.json (sha256 {sha[:8]}...); only "
                       "the points and stock runs differ. Stock references on UVA standard nodes with the container "
                       "build, unweighted split into parts (make_inelastic_nucleon_cards.py), 8 weighted replicas per "
                       "point. Frozen before the first Inelastic_Nucleon_Scattering port-against-stock comparison. "
                       "compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": date.today().isoformat(),
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva",
                          "unweighted_parts": {stem[p]: SIZES[p]["unweighted"][2] for p in POINTS},
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva", "weighted_replicas": 8},
           "points": list(POINTS),
           "port_trials": {stem[p]: PORT_TRIALS[p] for p in POINTS},
           "V1": cfg["V1"], "V2": None}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_inelnuc.json (once)")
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
