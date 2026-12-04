"""Write the Axion_Dark_Photon cards (an axion a and a dark photon A' with the a gamma A' coupling gagpg: meson ->
gamma a A', brem_dp, brem_axion, Reactor_Production; Electron_Scatter, DP_gamma_a_Decay, DP_e_ep_a_Decay) and their
stock reference cards (stock bf45d75 as built for the other V sets).

Each point is a validated Dark_Photon card (detector, beam, materials) with the model block and channel replaced
(make_model_smoke_cards.card); epsilon 1e-3 (printed only), m_A' 0.05 GeV unless noted:
- he_adp_pi0_electron_m0 (m_a 0, gagpg 1e-4): pi0 -> gamma a A', Electron_Scatter; the A' (c tau ~ 5 cm) decays to
  gamma a in flight, so the chain's axion is the main candidate (an A' copy when it hits), and a scattered axion's
  Recoil_Dark_Photon decays after the scatter;
- he_adp_pi0_electron_ma (m_a 1 MeV): the same with a massive axion (stock's massless s and flux in dsigma_a_to_DP);
- he_adp_pi0_stable (m_A' 5, m_a 6 MeV): A' lighter than the axion, so stable: the primary axion and the A' are
  both candidates;
- he_adp_eta_gamma_a (m_a 10 MeV, m_A' 0.3 GeV, gagpg 5e-7): eta -> gamma a A', the A' decaying in the detector to
  gamma a (DP_gamma_a_Decay);
- he_adp_pi0_gamma_a (m_a 10 MeV, gagpg 1.5e-5): pi0, DP_gamma_a_Decay;
- he_adp_pi0_eea: the same with DP_e_ep_a_Decay (stock's Riemann-sum branching ratio ~1.2 %);
- he_adp_reactor_gamma_a: Reactor_Production (bmpt with the A' mass, Vnum = POT), DP_gamma_a_Decay;
- he_adp_bremaxion_electron (m_a 1 MeV): brem_axion (bmpt with the axion mass, num_per_pot 1), Electron_Scatter;
- he_adp_bremdp_electron (m_a 0): brem_dp, the A' decaying in flight (its photon written when it hits, no parent
  line in stock), Electron_Scatter;
- mb_adp_pi0_gamma_a (gagpg 1e-5): 8.9 GeV (Sanford-Wang pi0), the sphere, DP_gamma_a_Decay;
- he_adp_pi0_cut: he_adp_pi0_electron_m0 with kinetic_energy_cut true, min and max scatter energy and the angle cuts.
Electron_Scatter points keep m_a 0 or small enough that stock cannot hang (axion.stock_hang_gap: stock's a e -> A' e
never ends its accept loop for an axion between the massive and massless thresholds; m_a 10 and 60 MeV at m_A' 50 MeV
hung in the probe runs); main() refuses a point that could.
Per point: cards/ref/<point>.dat, cards/ref_s/<point>_p<kk>.dat (split parts) and cards/ref_w/<point>_r<k>.dat
(weighted replicas); with --probe only cards/probe/<point>.dat and cards/probe_w/<point>.dat (short stock runs that
size the references; not kept, seeds from SEED0 + 500). Seeds from SEED0, unique over cards/. With --freeze it also writes
validation/v_config_axion.json once (never overwritten), so freeze only after the stock runs are sized.
Usage: make_axion_cards.py [--dry-run] [--probe] [--freeze]
"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

from make_model_smoke_cards import card as model_card
from make_ref_cards import set_key
from make_split_ref_cards import used_seeds

HERE = Path(__file__).parent
CARDS = HERE / "cards"
sys.path.insert(0, str(HERE.parent / "src"))
from bdnmc_jax.axion import stock_hang_gap  # noqa: E402


def model(ma=0.0, mA=0.05, g=1e-4):
    return ["model Axion_Dark_Photon", f"axion_mass {ma}", f"dark_photon_mass {mA}", "epsilon 1e-3", f"gagpg {g}",
            "gagg 0", "gagpgp 0", "gaee 0"]


PI0 = ["production_channel pi0_decay", "production_distribution bmpt"]
PI0_SW = ["production_channel pi0_decay", "production_distribution pi0_sanfordwang"]  # 8.9 GeV, as mb_pi0_m005
ETA = ["production_channel eta_decay", "production_distribution bpmt_k0", "meson_per_pi0 0.0333333333333"]
REACTOR = ["production_channel Reactor_Production", "production_distribution bmpt"]
BREM_A = ["production_channel brem_axion", "production_distribution bmpt", "num_per_pot 1"]
BREM_DP = ["production_channel brem_dp", "production_distribution bmpt", "num_per_pot 1"]
CUT = {"kinetic_energy_cut": "true", "min_scatter_energy": 0.1, "max_scatter_energy": 5, "min_scatter_angle": 0.001,
       "max_scatter_angle": 0.05}
HE = "he_pi0_cuboid_m005"
# point -> (base card, model lines, channel lines, signal channel, top-level keys set or added)
POINTS = {
    "he_adp_pi0_electron_m0": (HE, model(), PI0, "Electron_Scatter", {}),
    "he_adp_pi0_electron_ma": (HE, model(ma=0.001), PI0, "Electron_Scatter", {}),
    "he_adp_pi0_stable": (HE, model(ma=0.006, mA=0.005), PI0, "Electron_Scatter", {}),
    "he_adp_eta_gamma_a": ("he_eta_cuboid_m005", model(ma=0.01, mA=0.3, g=5e-7), ETA, "DP_gamma_a_Decay", {}),
    "he_adp_pi0_gamma_a": (HE, model(ma=0.01, g=1.5e-5), PI0, "DP_gamma_a_Decay", {}),
    "he_adp_pi0_eea": (HE, model(ma=0.01, g=1.5e-5), PI0, "DP_e_ep_a_Decay", {}),
    "he_adp_reactor_gamma_a": (HE, model(ma=0.01, g=1.5e-5), REACTOR, "DP_gamma_a_Decay", {}),
    "he_adp_bremaxion_electron": (HE, model(ma=0.001), BREM_A, "Electron_Scatter", {}),
    "he_adp_bremdp_electron": (HE, model(), BREM_DP, "Electron_Scatter", {}),
    "mb_adp_pi0_gamma_a": ("mb_pi0_m005", model(ma=0.01, g=1e-5), PI0_SW, "DP_gamma_a_Decay", {}),
    "he_adp_pi0_cut": (HE, model(), PI0, "Electron_Scatter", CUT),
}
# per point: unweighted (samplesize, max_trials, parts) and weighted (total trials, replicas), from the probe runs
# Probe runs (stock, UVA standard nodes): 2000 unweighted events took 1.7e5-2.3e5 trials (mb: 6.9e6) in 5-16 s
# (mb 44 s); 2e6 weighted trials took 38-70 s (mb 13 s). References: 5e5 unweighted events in 4 parts (mb: 8), max
# trials 1.5x the probe's trials per event, and 8 weighted replicas of 5e7 trials (mb 1e8): each run < ~30 min.
SIZED = True
HE_W, MB_W = (400_000_000, 8), (800_000_000, 8)
SIZES = {
    "he_adp_pi0_electron_m0": {"unweighted": (500_000, 65_000_000, 4), "weighted": HE_W},
    "he_adp_pi0_electron_ma": {"unweighted": (500_000, 65_000_000, 4), "weighted": HE_W},
    "he_adp_pi0_stable": {"unweighted": (500_000, 80_000_000, 4), "weighted": HE_W},
    "he_adp_eta_gamma_a": {"unweighted": (500_000, 70_000_000, 4), "weighted": HE_W},
    "he_adp_pi0_gamma_a": {"unweighted": (500_000, 65_000_000, 4), "weighted": HE_W},
    "he_adp_pi0_eea": {"unweighted": (500_000, 70_000_000, 4), "weighted": HE_W},
    "he_adp_reactor_gamma_a": {"unweighted": (500_000, 80_000_000, 4), "weighted": HE_W},
    "he_adp_bremaxion_electron": {"unweighted": (500_000, 65_000_000, 4), "weighted": HE_W},
    "he_adp_bremdp_electron": {"unweighted": (500_000, 90_000_000, 4), "weighted": HE_W},
    "mb_adp_pi0_gamma_a": {"unweighted": (500_000, 2_600_000_000, 8), "weighted": MB_W},
    "he_adp_pi0_cut": {"unweighted": (500_000, 75_000_000, 4), "weighted": HE_W},
}
# the port's trials per point: stock's weighted trials (4e8, mb 8e8), against 4.3e7-5.7e7 unweighted trials (mb 1.7e9)
PORT_TRIALS = {p: (800_000_000 if p.startswith("mb_") else 400_000_000) for p in SIZES}
PROBE = {"unweighted": (2000, 50_000_000), "weighted": 2_000_000}  # samplesize, max_trials; weighted trials
SEED0 = 2026123000  # above the Inelastic_Dark_Matter cards (last 2026122698)
V_CONFIG = HERE.parent / "validation" / "v_config_axion.json"
MANIFEST = CARDS / "MANIFEST_axion.json"


def point_card(point):
    base, mod, chan, signal, keys = POINTS[point]
    lines = model_card(base, mod, chan, signal)
    for k, v in keys.items():
        lines = set_key(lines, k, v) if any(ln.split()[:1] == [k] for ln in lines) else lines + [f"{k} {v}"]
    lines = [ln for ln in lines if ln.split()[0] not in ("samplesize", "max_trials", "output_mode")]
    lines = set_key(lines + ["samplesize 1", "max_trials 1", "output_mode comprehensive"], "samplesize", 1)
    return [f"# Axion_Dark_Photon card, make_axion_cards.py ({point})"] + lines


def check_no_stock_hang(point, lines):
    """Refuse an Electron_Scatter point whose axion can reach stock's endless accept loop (stock_hang_gap)."""
    kv = {ln.split()[0]: ln.split()[1] for ln in lines if len(ln.split()) >= 2 and not ln.startswith("#")}
    if kv.get("signal_channel") != "Electron_Scatter":
        return
    gap = stock_hang_gap(float(kv["axion_mass"]), float(kv["dark_photon_mass"]),
                         float(kv.get("min_scatter_energy", 0)), float(kv.get("max_scatter_energy", 1e30)),
                         True)  # stock's cut acts on the kinetic energy (axion.STOCK_KINETIC_CUT)
    if gap is not None:
        raise SystemExit(f"{point}: stock can hang for axion energies {gap[0]:.4g}-{gap[1]:.4g} GeV")


# V2: the Electron_Scatter points' variables are v_config.json's (the recoil electron, the scattered axion or A', the
# parent: the meson, or the brem / reactor particle itself); the DP decay points take the first product (photon or
# e-) as the electron, the A' as the DM and add the second product's energy and the opening angle. brem_dp's stock
# events have no parent line (the A' decays in flight, record_parent false), so that point leaves out the parent
# variables. The A' share of the scattered candidates is a pull like the tails (compare_v.idm_fractions).
V2_VARIABLES = ["E_e", "theta_e", "E_e_theta_e2", "E_chi", "theta_chi", "vertex_x", "vertex_y", "vertex_z",
                "parent_p", "parent_theta"]
V2_VARIABLES_DECAY = V2_VARIABLES + ["E_l2", "open_angle"]
NO_PARENT = ("he_adp_bremdp_electron",)


def write_v_config():
    if V_CONFIG.exists():
        return
    base = HERE.parent / "validation" / "v_config.json"
    cfg, sha = json.loads(base.read_text()), hashlib.sha256(base.read_bytes()).hexdigest()
    v1 = cfg["V1"] | {"main_reference": "stock weighted se (phase0/out/ref_w, 8 replicas, sigma from replica spread)"}
    v2 = cfg["V2"] | {"variables_dm2_decay": V2_VARIABLES_DECAY,
                      "variables_by_point": {p: [v for v in V2_VARIABLES if not v.startswith("parent")]
                                             for p in NO_PARENT},
                      "category_fractions": {"max_abs_pull": cfg["V2"]["tails"]["max_abs_pull"]},
                      "stock_sample": "Electron_Scatter: every scattered Axion / Dark_Photon in the stock unweighted "
                                      "event files (extract_stock.extract_adp) with its Electron; DP decays: every "
                                      "decayed Dark_Photon with its first product (Decay_Photon or Decay_Electron) as "
                                      "the electron and the second (Decay_Axion or Decay_Positron) as lepton2"}
    out = {"_comment": "V1/V2 for Axion_Dark_Photon (pi0 and eta -> gamma a A', brem_axion, brem_dp, "
                       "Reactor_Production; Electron_Scatter in both directions, DP_gamma_a_Decay, DP_e_ep_a_Decay; "
                       "the A' -> gamma a chain in flight; a stable A'; the sphere; kinetic-energy and angle cuts). "
                       "Stock references from bf45d75 on UVA standard nodes with the container build, unweighted "
                       "split into parts (make_axion_cards.py), 8 weighted replicas per point. Vnum is deterministic "
                       "in stock (a Riemann sum, or POT x num_per_pot), so V1 compares se directly. Thresholds and "
                       f"binning copied unchanged from v_config.json (sha256 {sha[:8]}...). Frozen before the first "
                       "Axion_Dark_Photon port-against-stock comparison. compare_v.py records this file's sha256.",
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
    ap.add_argument("--probe", action="store_true", help="only the probe cards (cards/probe, cards/probe_w)")
    ap.add_argument("--freeze", action="store_true", help="write validation/v_config_axion.json (once)")
    args = ap.parse_args()
    me = Path(__file__).name
    taken = {s: p for s, p in used_seeds(CARDS, None).items() if me not in p.read_text(errors="replace")}
    # probe cards (not kept: they only size the references) from SEED0 + 500, clear of the references' seeds; the
    # probe runs of 2026-12-03 used SEED0 + 1..22
    out, manifest, seed = {}, [], SEED0 + (500 if args.probe else 0)

    def next_seed():
        nonlocal seed
        seed += 1
        if seed in taken:
            raise ValueError(f"seed {seed} already used by {taken[seed]}")
        return seed

    for point in POINTS:
        lines = point_card(point)
        check_no_stock_hang(point, lines)
        if args.probe:
            n, mt = PROBE["unweighted"]
            out[CARDS / "probe" / f"{point}.dat"] = set_key(set_key(set_key(lines, "seed", next_seed()),
                                                                    "samplesize", n), "max_trials", mt)
            c = set_key(set_key(set_key(lines, "seed", next_seed()), "samplesize", 1_000_000_000), "max_trials",
                        PROBE["weighted"])
            out[CARDS / "probe_w" / f"{point}.dat"] = set_key(c, "output_mode", "summary") + ["weighted true"]
            continue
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
        if not args.probe:
            MANIFEST.write_text(json.dumps(manifest, indent=1))
        if args.freeze:
            if not SIZED:
                raise SystemExit("--freeze before the stock runs are sized (set SIZES from the probe runs)")
            write_v_config()
    print(f"{len(out)} cards, {len(POINTS)} points, seeds {SEED0 + 1}-{seed}")


if __name__ == "__main__":
    main()
