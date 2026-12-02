"""Write the Pseudoscalar_Mediator cards (proton brem of a pseudoscalar a -> chi chi, DM-electron scattering) and their
stock reference cards. Stock bf45d75 leaves Proton_Brem's sppM uninitialized (NaN rate, endless burn-in): the
references are run with the one-line fix (branch stock-sppm-fix, built as $B/stock-src-ctr-sppm), which a
Dark_Photon-free card shows changes nothing else.

Each point is a validated Dark_Photon card (detector, beam, materials) with the model block and channel replaced
(make_model_smoke_cards.card), production_distribution proton_beam:
- he_ps_brem_cuboid (m_chi 5 and 20 MeV, m_a 0.1 and 0.3 GeV): 120 GeV, cuboid, the brem window z (0.1, 0.9), pT
  up to 1 GeV;
- mb_ps_brem (m_chi 5 MeV): 8.9 GeV, sphere;
- he_ps_brem_window_cuboid: z (0.3, 0.7), pT (0.1, 0.5) GeV;
- he_ps_brem_cut_cuboid: the electron's total energy in (0.5, 5) GeV and its angle below 0.05 rad;
- he_ps_brem_heavy_cuboid: m_a 1 GeV, m_chi 0.1 GeV.
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_pseudoscalar.json (v_config.json's V1/V2 unchanged), once: it is never overwritten, so freeze
only after the stock runs are sized.
Usage: make_pseudoscalar_cards.py [--dry-run] [--freeze]
"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

from make_model_smoke_cards import BREM, card as model_card
from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"


def model(ma, mchi):
    return ["model Pseudoscalar_Mediator", f"dark_mediator_mass {ma}", f"dark_matter_mass {mchi}", "g_chi 1",
            "g_quark 1e-3", "g_pseudoscalar_electron 1e-3"]


CHAN = ["production_channel Proton_Bremsstrahlung", "production_distribution proton_beam"]
WINDOW = ["zmin 0.3", "zmax 0.7", "ptmin 0.1", "ptmax 0.5"]
# point -> (base card, model lines, channel lines, top-level keys set or added)
POINTS = {
    "he_ps_brem_cuboid_m005": ("he_brem_cuboid_m005", model(0.1, 0.005), CHAN + BREM, {}),
    "he_ps_brem_cuboid_m020": ("he_brem_cuboid_m005", model(0.3, 0.02), CHAN + BREM, {}),
    "mb_ps_brem_m005": ("mb_brem_m005", model(0.1, 0.005), CHAN + BREM, {}),
    "he_ps_brem_window_cuboid_m005": ("he_brem_cuboid_m005", model(0.1, 0.005), CHAN + WINDOW, {}),
    "he_ps_brem_cut_cuboid_m005": ("he_brem_cuboid_m005", model(0.1, 0.005), CHAN + BREM,
                                   {"min_scatter_energy": 0.5, "max_scatter_energy": 5, "max_scatter_angle": 0.05}),
    "he_ps_brem_heavy_cuboid_m100": ("he_brem_cuboid_m005", model(1.0, 0.1), CHAN + BREM, {}),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-12-02, accepted per trial: window 0.306, m005 0.185, m020
# 0.144, heavy 0.0488, cut 0.021, mb 0.00315) and stock's ~26 us per trial on a UVA core: 5e5 events per point,
# max_trials about 3x the need, parts of at most ~13 min
SIZED = True
HE_W, MB_W = (80_000_000, 8), (480_000_000, 8)
SIZES = {
    "he_ps_brem_cuboid_m005": {"unweighted": (500_000, 10_000_000, 4), "weighted": HE_W},
    "he_ps_brem_cuboid_m020": {"unweighted": (500_000, 11_000_000, 4), "weighted": HE_W},
    "mb_ps_brem_m005": {"unweighted": (500_000, 480_000_000, 16), "weighted": MB_W},
    "he_ps_brem_window_cuboid_m005": {"unweighted": (500_000, 5_000_000, 4), "weighted": HE_W},
    "he_ps_brem_cut_cuboid_m005": {"unweighted": (500_000, 70_000_000, 4), "weighted": HE_W},
    "he_ps_brem_heavy_cuboid_m100": {"unweighted": (500_000, 31_000_000, 4), "weighted": HE_W},
}
PORT_TRIALS = {p: 800_000_000 if p.startswith("mb_") else 80_000_000 for p in POINTS}
SEED0 = 2026122400  # above the Inelastic_Nucleon_Scattering cards (last 2026122314)
V_CONFIG = HERE.parent / "validation" / "v_config_pseudoscalar.json"
MANIFEST = CARDS / "MANIFEST_pseudoscalar.json"


def point_card(point):
    base, mod, chan, keys = POINTS[point]
    lines = model_card(base, mod, chan, "NCE_electron")
    for k, v in keys.items():
        lines = set_key(lines, k, v) if any(ln.split()[:1] == [k] for ln in lines) else lines + [f"{k} {v}"]
    lines = [ln for ln in lines if ln.split()[0] not in ("samplesize", "max_trials", "output_mode")]
    lines = set_key(lines + ["samplesize 1", "max_trials 1", "output_mode comprehensive"], "samplesize", 1)
    return [f"# Pseudoscalar_Mediator card, make_pseudoscalar_cards.py ({point})"] + lines


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    out = {"_comment": "V1/V2 for Pseudoscalar_Mediator (proton brem of a pseudoscalar through stock's generic "
                       "Proton_Brem, a -> chi chi with both DM tested, DM-electron scattering through Elastic_Scatter), "
                       "two masses at 120 GeV, 8.9 GeV, another brem window, an electron energy window and angle cut, "
                       "a 1 GeV mediator. Stock references from the stock-sppm-fix build (Proton_Brem's sppM "
                       "initialized; bf45d75 leaves it uninitialized). Thresholds, binning and variables copied "
                       f"unchanged from v_config.json (sha256 {sha[:8]}...); only the points and stock runs differ. "
                       "Stock references on UVA standard nodes with the container build, unweighted split into parts "
                       "(make_pseudoscalar_cards.py), 8 weighted replicas per point. Frozen before the first "
                       "Pseudoscalar_Mediator port-against-stock comparison. compare_v.py records this file's sha256.",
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
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_pseudoscalar.json (once)")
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

    for point in POINTS:
        lines = point_card(point)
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
