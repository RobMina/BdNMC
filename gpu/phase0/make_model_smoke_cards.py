"""Write small stock smoke cards for the models other than Dark_Photon (Pseudoscalar_Mediator, Dark_Scalar,
Inelastic_Dark_Matter, Axion_Dark_Photon): one card per model and main channel, to see which run in stock bf45d75
and what they write before any of them is ported. Each starts from a validated Dark_Photon card (detector, beam,
materials) with the model block and channels replaced (a production_distribution is required: stock throws on
the default); 1e3 events, at most 2e6 trials, comprehensive output.
Cards in cards/smoke/<name>.dat. The couplings are illustrative, not a physics point.
Usage: make_model_smoke_cards.py
"""
from pathlib import Path

HERE = Path(__file__).parent
CARDS = HERE / "cards"
MODEL_KEYS = ("model", "epsilon", "dark_matter_mass", "dark_photon_mass", "alpha_D")
CHANNEL_KEYS = ("production_channel", "production_distribution", "zmin", "zmax", "ptmax", "ptmin", "meson_per_pi0")
BREM = ["zmin 0.1", "zmax 0.9", "ptmax 1.0"]
# name -> (base card, model lines, channel lines, signal_channel)
SMOKE = {
    "ps_brem": ("he_brem_cuboid_m005", ["model Pseudoscalar_Mediator", "dark_mediator_mass 0.1",
                                         "dark_matter_mass 0.005", "g_chi 1", "g_quark 1e-3",
                                         "g_pseudoscalar_electron 1e-3"],
                ["production_channel Proton_Bremsstrahlung", "production_distribution proton_beam"] + BREM, "NCE_electron"),
    "scalar_brem": ("he_brem_cuboid_m005", ["model Dark_Scalar", "dark_scalar_mass 0.3", "epsilon_l 1e-4",
                                             "epsilon_q 1e-4"],
                    ["production_channel proton_brem", "production_distribution proton_beam"] + BREM, "Scalar_Signal_Decay"),
    "idm_pi0_electron": ("he_pi0_cuboid_m005", ["model Inelastic_Dark_Matter", "dark_photon_mass 0.1",
                                                 "dark_matter_1_mass 0.005", "dark_matter_2_mass 0.008",
                                                 "epsilon 1e-3", "alpha_D 0.1"],
                         ["production_channel pi0_decay", "production_distribution bmpt"], "NCE_electron"),
    "idm_brem_nucleon": ("he_brem_cuboid_m005", ["model Inelastic_Dark_Matter", "dark_photon_mass 0.1",
                                                  "dark_matter_1_mass 0.005", "dark_matter_2_mass 0.008",
                                                  "epsilon 1e-3", "alpha_D 0.1"],
                         ["production_channel V_decay", "production_distribution proton_brem"] + BREM, "NCE_nucleon"),
    "idm_pi0_dm2decay": ("he_pi0_cuboid_m005", ["model Inelastic_Dark_Matter", "dark_photon_mass 0.1",
                                                 "dark_matter_1_mass 0.005", "dark_matter_2_mass 0.03",
                                                 "epsilon 1e-3", "alpha_D 0.1"],
                         ["production_channel pi0_decay", "production_distribution bmpt"], "DM2_Signal_Decay"),
    "adp_pi0_electron": ("he_pi0_cuboid_m005", ["model Axion_Dark_Photon", "axion_mass 0.01", "dark_photon_mass 0.05",
                                                 "epsilon 1e-3", "gagpg 1e-4", "gagg 0", "gagpgp 0", "gaee 0"],
                         ["production_channel pi0_decay", "production_distribution bmpt"], "Electron_Scatter"),
    "adp_brem_dpdecay": ("he_brem_cuboid_m005", ["model Axion_Dark_Photon", "axion_mass 0.01",
                                                  "dark_photon_mass 0.05", "epsilon 1e-3", "gagpg 1e-4", "gagg 0",
                                                  "gagpgp 0", "gaee 0"],
                         ["production_channel brem_dp", "production_distribution proton_brem"] + BREM,
                         "DP_gamma_a_Decay"),
}


def card(base, model, channel, signal):
    src = CARDS / f"{base}.dat"
    src = src if src.exists() else CARDS / "ref" / f"{base}.dat"
    lines = [ln for ln in src.read_text().splitlines() if ln and not ln.startswith("#")]
    keep = [ln for ln in lines if ln.split()[0] not in MODEL_KEYS + CHANNEL_KEYS]
    keys = {"samplesize": "1000", "max_trials": "2000000", "output_mode": "comprehensive", "signal_channel": signal}
    keep = [f"{ln.split()[0]} {keys[ln.split()[0]]}" if ln.split()[0] in keys else ln for ln in keep]
    i = next(j for j, ln in enumerate(keep) if ln.split()[0] == "signal_channel")
    return model + keep[:i] + channel + keep[i:]


def main():
    out = CARDS / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    for name, (base, model, channel, signal) in SMOKE.items():
        (out / f"{name}.dat").write_text(f"# smoke card, make_model_smoke_cards.py ({name})\n"
                                         + "\n".join(card(base, model, channel, signal)) + "\n")
    print(f"{len(SMOKE)} cards in {out}")


if __name__ == "__main__":
    main()
