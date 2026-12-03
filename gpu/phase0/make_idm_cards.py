"""Write the Inelastic_Dark_Matter cards (A' -> chi_1 chi_2 from pi0 or eta decay or proton brem; chi_1 e -> chi_2 e and
chi_2 e -> chi_1 e scattering, NCE_nucleon off nucleons or nuclei, or chi_2 -> l l chi_1 decay in the detector) and
their stock reference cards (stock bf45d75 as built for the other V sets).

Each point is a validated Dark_Photon card (detector, beam, materials) with the model block and channel replaced
(make_model_smoke_cards.card); epsilon 1e-3, alpha_D 0.1, m_A' 0.1 GeV unless noted:
- he_idm_pi0_electron (m_1 5 MeV, m_2 8 MeV): on-shell pi0 -> gamma A', NCE_electron; chi_2 lives far beyond the
  detector, so chi_1 and chi_2 scatter as produced;
- he_idm_pi0_chain (m_2 30 MeV): chi_2's decay length is ~100 m at these energies, so chi_2 decays on the way
  (the chain's chi_1 is a candidate, a chi_2 whose products hit is written twice) and a scattered chi_2 decays after
  the scatter;
- he_idm_eta_offshell (m_A' 0.6 GeV, m_1 50 MeV, m_2 80 MeV): off-shell eta -> chi_1 chi_2 gamma through the
  three-body generator (only chi_2 is a candidate);
- he_idm_brem_nucleon: proton brem, NCE_nucleon off protons and neutrons (incoherent);
- he_idm_brem_coherent: proton brem, coherent NCE_nucleon off the carbon and hydrogen nuclei;
- he_idm_pi0_dm2decay (m_2 30 MeV): DM2_Signal_Decay, chi_2 -> e e chi_1 inside the detector;
- he_idm_brem_dm2decay (m_2 30 MeV): the same from proton brem (stock does not write chi_1);
- mb_idm_pi0_electron: 8.9 GeV (Sanford-Wang pi0), the sphere (stock's END_SET exit bug for a decaying chi_2);
- he_idm_pi0_cut: kinetic_energy_cut true with min and max scatter energy and the angle cuts on the target recoil.
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas). Seeds from SEED0, unique over cards/. With --freeze it also writes validation/v_config_idm.json
once (never overwritten), so freeze only after the stock runs are sized.
Usage: make_idm_cards.py [--dry-run] [--freeze]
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


def model(m1=0.005, m2=0.008, ma=0.1, eps=1e-3, alpha_d=0.1):
    return ["model Inelastic_Dark_Matter", f"dark_photon_mass {ma}", f"dark_matter_1_mass {m1}",
            f"dark_matter_2_mass {m2}", f"epsilon {eps}", f"alpha_D {alpha_d}"]


PI0 = ["production_channel pi0_decay", "production_distribution bmpt"]
PI0_SW = ["production_channel pi0_decay", "production_distribution pi0_sanfordwang"]  # 8.9 GeV, as mb_pi0_m005
ETA = ["production_channel eta_decay", "production_distribution bpmt_k0", "meson_per_pi0 0.0333333333333"]
BREM_V = ["production_channel V_decay", "production_distribution proton_brem"] + BREM
CUT = {"kinetic_energy_cut": "true", "min_scatter_energy": 0.1, "max_scatter_energy": 5, "min_scatter_angle": 0.001,
       "max_scatter_angle": 0.05}
# point -> (base card, model lines, channel lines, signal channel, top-level keys set or added)
POINTS = {
    "he_idm_pi0_electron": ("he_pi0_cuboid_m005", model(), PI0, "NCE_electron", {}),
    "he_idm_pi0_chain": ("he_pi0_cuboid_m005", model(m2=0.03), PI0, "NCE_electron", {}),
    "he_idm_eta_offshell": ("he_eta_cuboid_m005", model(m1=0.05, m2=0.08, ma=0.6), ETA, "NCE_electron", {}),
    "he_idm_brem_nucleon": ("he_brem_cuboid_m005", model(), BREM_V, "NCE_nucleon", {}),
    "he_idm_brem_coherent": ("he_brem_cuboid_m005", model(), BREM_V, "NCE_nucleon", {"coherent": "true"}),
    "he_idm_pi0_dm2decay": ("he_pi0_cuboid_m005", model(m2=0.03), PI0, "DM2_Signal_Decay", {}),
    "he_idm_brem_dm2decay": ("he_brem_cuboid_m005", model(m2=0.03), BREM_V, "DM2_Signal_Decay", {}),
    "mb_idm_pi0_electron": ("mb_pi0_m005", model(), PI0_SW, "NCE_electron", {}),
    "he_idm_pi0_cut": ("he_pi0_cuboid_m005", model(), PI0, "NCE_electron", CUT),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas). Sized from the port's
# rates (validation/channel_rates.py on cards/ref, 2026-12-03, float64, accepted per trial: brem_coherent 0.167,
# brem_nucleon 0.166, pi0_cut 0.0185, pi0_electron 0.0133, brem_dm2decay 0.0124, pi0_chain 0.00894, eta_offshell
# 0.00185, pi0_dm2decay 0.00137, mb 0.000891) and stock's CPU time on a UVA core (stock_rate_uva.sh, 1e6 and 5e6
# trials): ~28 us per trial + ~10 s setup for pi0, ~19 us + ~20 s for eta, ~7.5 us for mb, and per scatter ~1.1 ms
# off nucleons and ~8.6 ms off nuclei (stock's uniform E4 is accepted ~1e-4 of the time there): 187 and 1438 us per
# trial at the brem points. 5e5 events per point, max_trials about 3x the need, parts of at most ~20 min; weighted
# 4e8 trials (8e8 at 8.9 GeV) except the brem NCE points (4e7 nucleon, 1.6e7 coherent: ~1 h per replica, 3e6 and
# 3e5 hits per replica, against a probability nearly constant per hit).
SIZED = True
HE_W, MB_W = (400_000_000, 8), (800_000_000, 8)
SIZES = {
    "he_idm_pi0_electron": {"unweighted": (500_000, 120_000_000, 4), "weighted": HE_W},
    "he_idm_pi0_chain": {"unweighted": (500_000, 170_000_000, 4), "weighted": HE_W},
    "he_idm_eta_offshell": {"unweighted": (500_000, 800_000_000, 8), "weighted": HE_W},
    "he_idm_brem_nucleon": {"unweighted": (500_000, 9_000_000, 4), "weighted": (40_000_000, 8)},
    "he_idm_brem_coherent": {"unweighted": (500_000, 9_000_000, 8), "weighted": (16_000_000, 8)},
    "he_idm_pi0_dm2decay": {"unweighted": (500_000, 1_100_000_000, 8), "weighted": HE_W},
    "he_idm_brem_dm2decay": {"unweighted": (500_000, 120_000_000, 4), "weighted": HE_W},
    "mb_idm_pi0_electron": {"unweighted": (500_000, 1_700_000_000, 8), "weighted": MB_W},
    "he_idm_pi0_cut": {"unweighted": (500_000, 81_000_000, 4), "weighted": HE_W},
}
# the port's trials per point: at least stock's 5e5 unweighted events (5.5e5 to 1.7e7 accepted) and its weighted
# trials (except at the 8.9 GeV point: 8e8 each); on an A6000 in float64 ~1e3-2e3 s per point
PORT_TRIALS = {"he_idm_pi0_electron": 200_000_000, "he_idm_pi0_chain": 400_000_000,
               "he_idm_eta_offshell": 400_000_000, "he_idm_brem_nucleon": 100_000_000,
               "he_idm_brem_coherent": 100_000_000, "he_idm_pi0_dm2decay": 400_000_000,
               "he_idm_brem_dm2decay": 400_000_000, "mb_idm_pi0_electron": 800_000_000,
               "he_idm_pi0_cut": 400_000_000}
SEED0 = 2026122600  # above the Dark_Scalar cards (last 2026122582)
V_CONFIG = HERE.parent / "validation" / "v_config_idm.json"
MANIFEST = CARDS / "MANIFEST_idm.json"


def point_card(point):
    base, mod, chan, signal, keys = POINTS[point]
    lines = model_card(base, mod, chan, signal)
    for k, v in keys.items():
        lines = set_key(lines, k, v) if any(ln.split()[:1] == [k] for ln in lines) else lines + [f"{k} {v}"]
    lines = [ln for ln in lines if ln.split()[0] not in ("samplesize", "max_trials", "output_mode")]
    lines = set_key(lines + ["samplesize 1", "max_trials 1", "output_mode comprehensive"], "samplesize", 1)
    return [f"# Inelastic_Dark_Matter card, make_idm_cards.py ({point})"] + lines


# V2: the NCE points' variables are v_config.json's (the target recoil as the electron, the scattered DM, the parent:
# the meson, or brem's A'); DM2_Signal_Decay points take the first decay lepton as the electron, chi_2 as the DM and
# add the second lepton's energy and the opening angle. The chi_2 share of the scattered DM and the second target's
# share are pulls like the tails (compare_v.idm_fractions).
V2_VARIABLES_DM2 = ["E_e", "theta_e", "E_e_theta_e2", "E_chi", "theta_chi", "vertex_x", "vertex_y", "vertex_z",
                    "parent_p", "parent_theta", "E_l2", "open_angle"]


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    v1 = cfg["V1"] | {"normalise_by_vnum": True, "vnum_max_abs_pull": 3.0, "vnum_rtol": 1e-6,
                      "main_reference": "stock weighted se / its own Vnum x the port's Vnum (phase0/out/ref_w, 8 "
                                        "replicas, sigma from replica spread)",
                      "vnum_check": "port Vnum against the mean of every stock run's logged V_num (pull with "
                                    "stdev / sqrt(n); relative 1e-6 when the stock runs agree exactly, proton brem)"}
    v2 = cfg["V2"] | {"variables_dm2_decay": V2_VARIABLES_DM2,
                      "category_fractions": {"max_abs_pull": cfg["V2"]["tails"]["max_abs_pull"]},
                      "stock_sample": "NCE: every scattered Dark_Matter_1/2 in the stock unweighted event files "
                                      "(extract_stock.extract_idm) with its target recoil as the electron; "
                                      "DM2_Signal_Decay: every decayed Dark_Matter_2 with its Decay_Electron (or "
                                      "Decay_Muon) as the electron and the positron as the second lepton"}
    out = {"_comment": "V1/V2 for Inelastic_Dark_Matter (A' -> chi_1 chi_2 from on-shell pi0, off-shell eta or proton "
                       "brem; NCE_electron, NCE_nucleon incoherent and coherent, DM2_Signal_Decay; a decaying chi_2 "
                       "chain; the sphere; kinetic-energy and angle cuts). Stock references from bf45d75 on UVA "
                       "standard nodes with the container build, unweighted split into parts (make_idm_cards.py), 8 "
                       "weighted replicas per point. V1 compares se / Vnum, because stock's Vnum comes from a Monte "
                       "Carlo width integral that differs by up to ~1 % from run to run, and checks the port's Vnum "
                       "against the mean of the stock runs' Vnum separately. Thresholds and binning copied unchanged "
                       f"from v_config.json (sha256 {sha[:8]}...). Frozen before the first Inelastic_Dark_Matter "
                       "port-against-stock comparison. compare_v.py records this file's sha256.",
           "copied_from": f"v_config.json (sha256 {sha})", "frozen": date.today().isoformat(),
           "stock_runs": {"unweighted": "phase0/out/ref_s/{stem}_p*/O2_uva",
                          "unweighted_parts": {p: SIZES[p]["unweighted"][2] for p in POINTS},
                          "weighted": "phase0/out/ref_w/{stem}_r*/O2_uva", "weighted_replicas": 8},
           "points": list(POINTS),
           "port_trials": dict(PORT_TRIALS),
           "V1": v1, "V2": v2}
    V_CONFIG.write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_idm.json (once)")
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
