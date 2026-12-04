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


def _adp(ma=0.01, mA=0.05, g=1e-4):
    return ["model Axion_Dark_Photon", f"axion_mass {ma}", f"dark_photon_mass {mA}", "epsilon 1e-3", f"gagpg {g}",
            "gagg 0", "gagpgp 0", "gaee 0"]


# Axion_Dark_Photon, every production channel and signal (2026-12-03): the A' decays to gamma a; gagpg 1.5e-5 puts
# its decay length at a few hundred metres for the decay signals. brem_dp, brem_axion and Reactor_Production take
# the card's production_distribution with the particle's mass (bmpt here) and Vnum = POT x num_per_pot (POT).
PI0_BMPT = ["production_channel pi0_decay", "production_distribution bmpt"]
SMOKE |= {
    "adp_pi0_electron_m0": ("he_pi0_cuboid_m005", _adp(ma=0.0), PI0_BMPT, "Electron_Scatter"),
    "adp_eta_electron": ("he_eta_cuboid_m005", _adp(mA=0.3),
                         ["production_channel eta_decay", "production_distribution bpmt_k0",
                          "meson_per_pi0 0.0333333333333"], "Electron_Scatter"),
    "adp_bremdp_electron": ("he_pi0_cuboid_m005", _adp(),
                            ["production_channel brem_dp", "production_distribution bmpt", "num_per_pot 1"],
                            "Electron_Scatter"),
    "adp_bremaxion_electron": ("he_pi0_cuboid_m005", _adp(),
                               ["production_channel brem_axion", "production_distribution bmpt", "num_per_pot 1"],
                               "Electron_Scatter"),
    "adp_pi0_gamma_a": ("he_pi0_cuboid_m005", _adp(g=1.5e-5), PI0_BMPT, "DP_gamma_a_Decay"),
    "adp_pi0_eea": ("he_pi0_cuboid_m005", _adp(g=1.5e-5), PI0_BMPT, "DP_e_ep_a_Decay"),
    "adp_reactor_gamma_a": ("he_pi0_cuboid_m005", _adp(g=1.5e-5),
                            ["production_channel Reactor_Production", "production_distribution bmpt"],
                            "DP_gamma_a_Decay"),
    "adp_bremdp_gamma_a": ("he_pi0_cuboid_m005", _adp(g=1.5e-5),
                           ["production_channel brem_dp", "production_distribution bmpt", "num_per_pot 1"],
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
