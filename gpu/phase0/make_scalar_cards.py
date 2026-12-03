"""Write the Dark_Scalar cards (proton bremsstrahlung of a scalar through stock's Generic_Bremsstrahlung, decaying to
e+e- or mu+mu- inside the detector, `signal_channel Scalar_Signal_Decay`) and their stock reference cards (stock
bf45d75 as built for the other V sets).

Each point is a validated Dark_Photon card (detector, beam, materials) with the model block and channel replaced
(make_model_smoke_cards.card), production_channel proton_brem with production_distribution proton_beam:
- he_scalar_brem_cuboid (m_S 0.3 GeV, epsilon_l = epsilon_q = 1e-4; above the dimuon threshold, where stock gives
  mu mu the ee branching ratio): 120 GeV, cuboid at 500 m, the brem window z (0.1, 0.9), pT up to 1 GeV;
- he_scalar_brem_cuboid m_S 0.15 GeV, epsilon_l 1e-3: e+e- only, a lifetime of ~10^-5 s (decays far beyond the
  detector: the float32 decay probability's long-lifetime form);
- he_scalar_brem_heavy_cuboid (m_S 1 GeV, epsilon_l 1e-4): a decay length of tens to hundreds of metres, so the
  survival to the detector weighs the energy spectrum;
- mb_scalar_brem (m_S 0.3 GeV): 8.9 GeV, sphere;
- he_scalar_brem_window_cuboid: z (0.3, 0.7), pT (0.1, 0.5) GeV;
- he_scalar_brem_cut_cuboid: min_scatter_energy 20 GeV (stock's cut on the scalar's total energy), with
  max_scatter_energy and max_scatter_angle set, which SignalDecay_2 does not use.
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_scalar.json (v_config.json's V1, its V2 with the scalar's variables), once: it is never
overwritten, so freeze only after the stock runs are sized.
Usage: make_scalar_cards.py [--dry-run] [--freeze]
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


def model(ms, eps_l=1e-4, eps_q=1e-4):
    return ["model Dark_Scalar", f"dark_scalar_mass {ms}", f"epsilon_l {eps_l}", f"epsilon_q {eps_q}"]


CHAN = ["production_channel proton_brem", "production_distribution proton_beam"]
WINDOW = ["zmin 0.3", "zmax 0.7", "ptmin 0.1", "ptmax 0.5"]
# point -> (base card, model lines, channel lines, top-level keys set or added)
POINTS = {
    "he_scalar_brem_cuboid_m030": ("he_brem_cuboid_m005", model(0.3), CHAN + BREM, {}),
    "he_scalar_brem_cuboid_m015": ("he_brem_cuboid_m005", model(0.15, eps_l=1e-3), CHAN + BREM, {}),
    "he_scalar_brem_heavy_cuboid_m100": ("he_brem_cuboid_m005", model(1.0), CHAN + BREM, {}),
    "mb_scalar_brem_m030": ("mb_brem_m005", model(0.3), CHAN + BREM, {}),
    "he_scalar_brem_window_cuboid_m030": ("he_brem_cuboid_m005", model(0.3), CHAN + WINDOW, {}),
    "he_scalar_brem_cut_cuboid_m030": ("he_brem_cuboid_m005", model(0.3), CHAN + BREM,
                                       {"min_scatter_energy": 20, "max_scatter_energy": 50, "max_scatter_angle": 0.001}),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on these cards, 2026-12-02, float64, accepted per trial: window 0.122, heavy
# 0.0641, cut 0.0417, m015 0.0345, m030 0.0332, mb 0.00367) and stock's ~0.6-0.8 us per trial on a UVA core
# (stock_rate_uva.sh): 5e5 events per point, max_trials about 3x the need; all parts run in minutes
SIZED = True
HE_W, MB_W = (400_000_000, 8), (800_000_000, 8)
SIZES = {
    "he_scalar_brem_cuboid_m030": {"unweighted": (500_000, 45_000_000, 4), "weighted": HE_W},
    "he_scalar_brem_cuboid_m015": {"unweighted": (500_000, 45_000_000, 4), "weighted": HE_W},
    "he_scalar_brem_heavy_cuboid_m100": {"unweighted": (500_000, 24_000_000, 4), "weighted": HE_W},
    "mb_scalar_brem_m030": {"unweighted": (500_000, 410_000_000, 8), "weighted": MB_W},
    "he_scalar_brem_window_cuboid_m030": {"unweighted": (500_000, 12_000_000, 4), "weighted": HE_W},
    "he_scalar_brem_cut_cuboid_m030": {"unweighted": (500_000, 36_000_000, 4), "weighted": HE_W},
}
PORT_TRIALS = {p: 800_000_000 if p.startswith("mb_") else 400_000_000 for p in POINTS}
SEED0 = 2026122500  # above the Pseudoscalar_Mediator cards (last 2026122490)
V_CONFIG = HERE.parent / "validation" / "v_config_scalar.json"
MANIFEST = CARDS / "MANIFEST_scalar.json"
# V2 for the scalar: `electron` is the first decay lepton (Decay_Electron or Decay_Muon), E_chi and theta_chi the
# scalar's; parent_p and parent_theta would repeat the scalar (it is its own parent) and are dropped; the second
# lepton's energy and the opening angle are added; the mu mu share is a pull like the tails
V2_VARIABLES = ["E_e", "theta_e", "E_e_theta_e2", "E_chi", "theta_chi", "vertex_x", "vertex_y", "vertex_z", "E_l2",
                "open_angle"]


def point_card(point):
    base, mod, chan, keys = POINTS[point]
    lines = model_card(base, mod, chan, "Scalar_Signal_Decay")
    for k, v in keys.items():
        lines = set_key(lines, k, v) if any(ln.split()[:1] == [k] for ln in lines) else lines + [f"{k} {v}"]
    lines = [ln for ln in lines if ln.split()[0] not in ("samplesize", "max_trials", "output_mode")]
    lines = set_key(lines + ["samplesize 1", "max_trials 1", "output_mode comprehensive"], "samplesize", 1)
    return [f"# Dark_Scalar card, make_scalar_cards.py ({point})"] + lines


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    stem = {p: p.rsplit("_m", 1)[0] for p in POINTS}
    v2 = cfg["V2"] | {"variables": V2_VARIABLES, "channel_fraction": {"max_abs_pull": cfg["V2"]["tails"]["max_abs_pull"]},
                      "stock_sample": "every accepted scalar in the stock unweighted event file (phase0/out/ref/<stem>/"
                                      "O2/events.dat): its first decay lepton (Decay_Electron or Decay_Muon) as the "
                                      "electron, the second lepton, the scalar and the decay vertex"}
    out = {"_comment": "V1/V2 for Dark_Scalar (proton brem of a scalar through stock's Generic_Bremsstrahlung, decay "
                       "to a lepton pair in the detector through SignalDecay_2): three masses at 120 GeV (both decay "
                       "channels with stock's mu mu branching ratio, e+e- only with a long lifetime, 1 GeV with a decay "
                       "length near the detector distance), 8.9 GeV, another brem window, a cut on the scalar's "
                       "energy. Stock references from bf45d75 on UVA standard nodes with the container build, "
                       "unweighted split into parts (make_scalar_cards.py), 8 weighted replicas per point. V1, the V2 "
                       f"thresholds and binning copied unchanged from v_config.json (sha256 {sha[:8]}...); the V2 "
                       "variables are the scalar's (make_scalar_cards.V2_VARIABLES) and the mu mu share is tested as a "
                       "pull. Frozen before the first Dark_Scalar port-against-stock comparison. compare_v.py records "
                       "this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": date.today().isoformat(),
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva",
                          "unweighted_parts": {stem[p]: SIZES[p]["unweighted"][2] for p in POINTS},
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva", "weighted_replicas": 8},
           "points": list(POINTS),
           "port_trials": {stem[p]: PORT_TRIALS[p] for p in POINTS},
           "V1": cfg["V1"], "V2": v2}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_scalar.json (once)")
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
