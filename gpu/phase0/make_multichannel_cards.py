"""Write the generic multi-channel cards and their stock reference cards (several production channels in one card).

Base cards (cards/<base>.dat): the pi0 base card with the eta and proton-brem channel blocks of the eta and brem
base cards appended, so every channel keeps the parent distribution it was validated with alone:
- mb_multi_m005: pi0_sanfordwang pi0 + k0_sanfordwang eta + proton brem (zmin 0.3, zmax 0.7, ptmax 0.2), sphere;
- he_multi_cuboid_m005: bmpt pi0 + bpmt_k0 eta + proton brem (zmin 0.1, zmax 0.9, ptmax 1.0), cuboid.
Reference points: each base at m_chi 1, 5, 20, 45 MeV (m_V 0.1 GeV), and a "closed" point per base with the eta
and brem blocks only, at m_chi 0.3 GeV and m_V 0.9 GeV: eta -> gamma V is closed (2 m_chi > m_eta; stock's
eta_decay_gen gives it branching ratio 0, so Vnum 0, and goes on) and brem stays open. (A closed pi0 cannot be a
point: stock's pion_decay_gen throws for 2 m_chi > m_pi0 and the run stops.)
Per point: cards/ref_s/<point>_p<kk>.dat, the unweighted reference split into parts (samplesize and max_trials
split evenly; stock_array_uva.sh runs one per core), and cards/ref_w/<point>_r<k>.dat, weighted replicas
(output_mode summary). Seeds are numbered from SEED0 and must not repeat any seed under cards/.
Usage: make_multichannel_cards.py [--dry-run]
"""
import argparse
import json
from pathlib import Path

from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
BASES = {  # base -> (pi0 card, eta card, brem card)
    "mb_multi_m005": ("mb_pi0_m005", "mb_eta_m005", "mb_brem_m005"),
    "he_multi_cuboid_m005": ("he_pi0_cuboid_m005", "he_eta_cuboid_m005", "he_brem_cuboid_m005"),
}
# point -> (base, m_chi GeV, m_V GeV, with the pi0 block)
POINTS = {f"{b.rsplit('_m', 1)[0]}_m{mev:03d}": (b, mev / 1000, 0.1, True) for b in BASES for mev in (1, 5, 20, 45)}
POINTS |= {"mb_multi_closed_m300": ("mb_multi_m005", 0.3, 0.9, False),
           "he_multi_closed_cuboid_m300": ("he_multi_cuboid_m005", 0.3, 0.9, False)}
# per base: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas); sized from the port's
# accepted-per-trial rates (validation/channel_rates.py, 2026-11-30: mb 6-8e-4, he 0.012-0.013, closed 1.8e-3 and
# 0.015 per trial) and stock's 2.4-26 us per trial: about 3-4 min per mb part, 2 min per he part, 5 min per replica
# on one UVA standard core (container build)
SIZES = {
    "mb_multi_m005": {"unweighted": (1_000_000, 2_000_000_000, 40), "weighted": (480_000_000, 8)},
    "he_multi_cuboid_m005": {"unweighted": (1_000_000, 400_000_000, 20), "weighted": (80_000_000, 8)},
}
SEED0 = 2026112900
PORT_TRIALS = {"mb_multi": 500_000_000, "he_multi_cuboid": 80_000_000, "mb_multi_closed": 500_000_000,
               "he_multi_closed_cuboid": 80_000_000}
V_CONFIG = HERE.parent / "validation" / "v_config_multichannel.json"


def write_v_config():
    """validation/v_config_multichannel.json: v_config.json's V1/V2 unchanged, these points and stock runs. Written
    once, before the first comparison; never overwritten (a change after a comparison must be stated in the plan)."""
    import hashlib
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg = json.loads(base.read_text())
    sha = hashlib.sha256(base.read_bytes()).hexdigest()
    parts = {p.rsplit("_m", 1)[0]: SIZES[b]["unweighted"][2] for p, (b, *_) in POINTS.items()}
    out = {"_comment": "V1/V2 for cards with several production channels (pi0 + eta + proton brem in one card; the "
                       "closed points eta + brem with eta closed). Thresholds, binning and variables copied unchanged "
                       f"from v_config.json (sha256 {sha[:8]}...); only the points and stock runs differ. Stock "
                       "references on UVA standard nodes with the container build, unweighted split into parts "
                       "(make_multichannel_cards.py), 8 weighted replicas per point. The port splits trials among the "
                       "channels in proportion to Vnum (stratified), stock picks a channel per trial with the same "
                       "probabilities: the same expectation, so V1 and V2 compare them directly. Frozen before the "
                       "first multi-channel port-against-stock comparison. compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": "2026-11-30",
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva", "unweighted_parts": parts,
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva",
                          "weighted_replicas": SIZES["mb_multi_m005"]["weighted"][1]},
           "points": list(POINTS), "port_trials": PORT_TRIALS, "V1": cfg["V1"], "V2": cfg["V2"]}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def channel_block(lines):
    """The production_channel block of a one-channel card: from its production_channel line to the line before
    signal_channel."""
    i = next(k for k, ln in enumerate(lines) if ln.startswith("production_channel "))
    j = next(k for k, ln in enumerate(lines) if ln.startswith("signal_channel "))
    return lines[i:j]


def base_card(base):
    pi0, eta, brem = ((CARDS / f"{c}.dat").read_text().splitlines() for c in BASES[base])
    j = next(k for k, ln in enumerate(pi0) if ln.startswith("signal_channel "))
    head = [ln for ln in pi0[:j] if not ln.startswith("#")]
    body = channel_block(pi0) + channel_block(eta) + channel_block(brem)
    head = [ln for ln in head if ln not in channel_block(pi0)]
    return ([f"# Multi-channel generic card, generated by make_multichannel_cards.py from {', '.join(BASES[base])}: "
             "pi0, eta and proton-brem channel blocks as in those cards."] + head + body + pi0[j:])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    # seeds of every card except this script's own (so it can be rerun)
    taken = {s: p for s, p in used_seeds(CARDS, None).items() if Path(__file__).name not in p.read_text(errors="replace")}
    out = {}
    for base in BASES:
        out[CARDS / f"{base}.dat"] = base_card(base)
    manifest, seed = [], SEED0

    def next_seed():
        nonlocal seed
        seed += 1
        if seed in taken:
            raise ValueError(f"seed {seed} already used by {taken[seed]}")
        return seed

    for point, (base, m_chi, m_v, with_pi0) in POINTS.items():
        lines = set_key(set_key(out[CARDS / f"{base}.dat"], "dark_matter_mass", f"{m_chi:g}"),
                        "dark_photon_mass", f"{m_v:g}")
        if not with_pi0:
            pi0 = channel_block((CARDS / f"{BASES[base][0]}.dat").read_text().splitlines())
            i = lines.index(pi0[0])
            lines = lines[:i] + lines[i + len(pi0):]
        samplesize, max_trials, parts = SIZES[base]["unweighted"]
        for k in range(parts):
            card = set_key(lines, "seed", next_seed())
            card = set_key(card, "samplesize", samplesize // parts)
            card = set_key(card, "max_trials", max_trials // parts)
            card[0] = f"# Multi-channel split stock reference ({point}, part {k} of {parts}), make_multichannel_cards.py."
            stem = f"ref_s/{point}_p{k:02d}"
            manifest.append({"stem": stem, "point": point, "part": k, "n_parts": parts, "seed": seed,
                             "samplesize": samplesize // parts, "max_trials": max_trials // parts})
            out[CARDS / f"{stem}.dat"] = card
        total, reps = SIZES[base]["weighted"]
        for k in range(reps):
            card = set_key(lines, "seed", next_seed())
            card = set_key(card, "samplesize", 1_000_000_000)
            card = set_key(card, "max_trials", total // reps)
            card = set_key(card, "output_mode", "summary")
            card.append("weighted true")
            card[0] = f"# Multi-channel stock weighted reference ({point}, replica {k}), make_multichannel_cards.py."
            stem = f"ref_w/{point}_r{k}"
            manifest.append({"stem": stem, "point": point, "replica": k, "seed": seed, "max_trials": total // reps})
            out[CARDS / f"{stem}.dat"] = card
    # cards/ref/<point>.dat: the whole unweighted reference as one card, the card the port's V set runs
    # (run_v_set.sh); seeds after all the others, so adding these changed none of them
    for point, (base, m_chi, m_v, with_pi0) in POINTS.items():
        first = out[CARDS / "ref_s" / f"{point}_p00.dat"]
        samplesize, max_trials, _ = SIZES[base]["unweighted"]
        card = set_key(set_key(set_key(first, "seed", next_seed()), "samplesize", samplesize), "max_trials", max_trials)
        card[0] = f"# Multi-channel stock reference ({point}, whole), make_multichannel_cards.py."
        manifest.append({"stem": f"ref/{point}", "point": point, "seed": seed, "samplesize": samplesize,
                         "max_trials": max_trials})
        out[CARDS / "ref" / f"{point}.dat"] = card
    if not args.dry_run:
        for path, card in out.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(card) + "\n")
        (CARDS / "MANIFEST_multichannel.json").write_text(json.dumps(manifest, indent=1))
        write_v_config()
    print(f"{len(out)} cards ({len(BASES)} base), seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
