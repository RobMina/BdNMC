"""Write the generic vector-meson cards (rho_decay, omega_decay, phi_decay) and their stock reference cards.

Each base card is a validated pi0 base card with its production block replaced, so the parent law is one the port
has validated (with the vector meson's mass, as stock's Dist->set_mass gives it), and m_chi = m_V / 3:
- he_<meson>_cuboid: bmpt parents, 120 GeV on carbon, cuboid (from he_pi0_cuboid_m005);
- mb_<meson>: pi0_sanfordwang parents, sphere (from mb_pi0_m005);
- he_vec_list_cuboid: rho, omega and phi from the he_list_cuboid particle list in one card (from
  he_list_cuboid_m005), at m_V 0.80 GeV, where phi is outside its window (stock: branching ratio 0, Vnum 0).
meson_per_pi0 is a normalisation placeholder (it scales Vnum and se only). Per point: cards/ref/<point>.dat (the
whole unweighted reference, the card the port's V set runs), cards/ref_s/<point>_p<kk>.dat (its split parts) and
cards/ref_w/<point>_r<k>.dat (weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it
also writes validation/v_config_vector.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so
freeze only after the stock runs are sized.
Usage: make_vector_cards.py [--dry-run] [--freeze]
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_multichannel_cards import channel_block
from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
MESON_PER_PI0 = {"rho": 0.1, "omega": 0.1, "phi": 0.01}
# point -> (source card, parent distribution, mesons, m_V GeV)
POINTS = {}
for mv in (0.45, 0.77, 1.10):  # not higher: stock evaluates rho at m_V 0.77, so rho is closed once 2 m_chi >= 0.77
    POINTS[f"he_rho_cuboid_mv{round(mv * 1000):04d}"] = ("he_pi0_cuboid_m005", "bmpt", ("rho",), mv)
for mv in (0.74, 0.82):
    POINTS[f"he_omega_cuboid_mv{round(mv * 1000):04d}"] = ("he_pi0_cuboid_m005", "bmpt", ("omega",), mv)
for mv in (0.95, 1.10):
    POINTS[f"he_phi_cuboid_mv{round(mv * 1000):04d}"] = ("he_pi0_cuboid_m005", "bmpt", ("phi",), mv)
for meson, mv in (("rho", 0.77), ("omega", 0.78), ("phi", 1.02)):
    POINTS[f"mb_{meson}_mv{round(mv * 1000):04d}"] = ("mb_pi0_m005", "pi0_sanfordwang", (meson,), mv)
POINTS["he_vec_list_cuboid_mv0800"] = ("he_list_cuboid_m005", "particle_list", ("rho", "omega", "phi"), 0.80)
# per source card: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas); sized from the
# port's rates (validation/channel_rates.py, 2026-11-30: he 1.1-3.7e-3 accepted per trial, mb 1.8-3.1e-5) and
# stock's 5 (mb) and 26 (he) us per trial on a UVA core: 5e5 events per he point in 40 parts of about 5 min, 1e5 per
# mb point in 80 parts of about 6 min (1e6 mb events would be about 46 core-hours per point), replicas about 5 min
SIZES = {
    "he_pi0_cuboid_m005": {"unweighted": (500_000, 1_000_000_000, 40), "weighted": (80_000_000, 8)},
    "mb_pi0_m005": {"unweighted": (100_000, 8_000_000_000, 80), "weighted": (480_000_000, 8)},
    "he_list_cuboid_m005": {"unweighted": (500_000, 1_000_000_000, 40), "weighted": (80_000_000, 8)},
}
PORT_TRIALS = {"he_pi0_cuboid_m005": 80_000_000, "mb_pi0_m005": 2_000_000_000, "he_list_cuboid_m005": 80_000_000}
SEED0 = 2026120100
V_CONFIG = HERE.parent / "validation" / "v_config_vector.json"


def point_card(source, dist, mesons, mv):
    lines = (CARDS / f"{source}.dat").read_text().splitlines()
    block = channel_block(lines)
    i = lines.index(block[0])
    extra = [ln for ln in block[2:]]  # particle_list_file and particle_list_position of a list card
    body = []
    for m in mesons:
        body += [f"production_channel {m}_decay", f"production_distribution {dist}", *extra,
                 f"meson_per_pi0 {MESON_PER_PI0[m]}"]
    card = lines[:i] + body + lines[i + len(block):]
    card = set_key(set_key(card, "dark_photon_mass", f"{mv:g}"), "dark_matter_mass", f"{mv / 3:.10g}")
    card[0] = (f"# Vector-meson generic card ({', '.join(m + '_decay' for m in mesons)}, {dist}), "
               f"make_vector_cards.py from {source}.dat.")
    return [ln for ln in card if not (ln.startswith("#") and ln is not card[0])]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    parts = {p.rsplit("_m", 1)[0]: SIZES[s]["unweighted"][2] for p, (s, *_) in POINTS.items()}
    out = {"_comment": "V1/V2 for the vector mesons rho, omega, phi (meson -> V by mixing, V -> chi chi), with bmpt, "
                       "pi0_sanfordwang and particle_list parents, and one particle-list card holding all three with "
                       "phi closed. Thresholds, binning and variables copied unchanged from v_config.json (sha256 "
                       f"{sha[:8]}...); only the points and stock runs differ. Stock references on UVA standard nodes "
                       "with the container build, unweighted split into parts (make_vector_cards.py), 8 weighted "
                       "replicas per point. Frozen before the first vector-meson port-against-stock comparison. "
                       "compare_v.py records this file's sha256.",
           # sic: frozen on 2026-11-30; the date stays as written in the frozen (hashed) file
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": "2026-12-01",
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva", "unweighted_parts": parts,
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva", "weighted_replicas": 8},
           "points": list(POINTS),
           "port_trials": {p.rsplit("_m", 1)[0]: PORT_TRIALS[s] for p, (s, *_) in POINTS.items()},
           "V1": cfg["V1"], "V2": cfg["V2"]}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_vector.json (once)")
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

    for point, (source, dist, mesons, mv) in POINTS.items():
        lines = point_card(source, dist, mesons, mv)
        samplesize, max_trials, parts = SIZES[source]["unweighted"]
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
        total, reps = SIZES[source]["weighted"]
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
        (CARDS / "MANIFEST_vector.json").write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
