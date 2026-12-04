#!/bin/bash
# Run the port's V1/V2 shards one after another (one XLA process at a time keeps the laptop under 4 cores).
# Each point: N trials in 4 block-range shards, seed = the stock reference card's seed (independent generator).
# Usage: [V_SET=pi0|brem] [V_OUT=dir] [PY=python] [PARENT_SAMPLER=stock|envelope] [SEED_OFFSET=n] run_v_set.sh
# (outputs in $V_OUT/<stem>/shard<k>.npz, default validation/out/v; existing shards are skipped). The backend is
# JAX's default (GPU when one is visible). SEED_OFFSET (default 0) is added to every card's seed, for an independent
# repeat. V_SET=brem runs the eight proton-brem points (v_config_brem.json), 2e7 trials each; V_SET=eta the eight
# eta points (v_config_eta.json), 5e8 (mb) and 2e8 (he) trials each; V_SET=list the eight particle_list points
# (v_config_list.json, lists from phase0/make_lists.py), 5e8 and 4e7; V_SET=offshell the eight off-shell pi0 points
# (v_config_offshell.json), 5e8 and 4e7; V_SET=multichannel the ten multi-channel points (v_config_multichannel.json),
# 5e8 (mb) and 8e7 (he) trials each; V_SET=vector the eleven vector-meson points (v_config_vector.json), 8e7 (he) and
# 2e9 (mb) trials each; V_SET=cylinder the five cylinder-detector points (v_config_cylinder.json), 2e9 (mb_pi0) and
# 8e7 (the others) trials each; V_SET=cardopts the nine card-option points (v_config_cardopts.json: position
# offsets, max_meson_momentum, Sanford-Wang parameter files, timing cuts), 2e9 (mb), 2e8 (the two max_meson_momentum
# points) and 8e7 (the other he points); V_SET=nucleon the eight NCE_nucleon points (v_config_nucleon.json), 2e9
# (mb pi0) and 8e7 (the others); V_SET=coherent the seven coherent NCE_nucleon points (v_config_coherent.json), 2e9
# (mb pi0) and 8e7 (the others).
# V_SET=baryonic_ad1e3 the six NCE_nucleon_baryonic points at alpha_D 1e-3 (v_config_baryonic_ad1e3.json), 2e9 (mb
# pi0) and 8e7 (the others); V_SET=baryonic (alpha_D 1e-6, v_config_baryonic.json) was superseded before any
# comparison: its pi0 branching integral does not converge, and its cards are replaced.
# V_SET=pioninel the seven Pion_Inelastic points (v_config_pioninel.json: Pion_Inelastic, Pion_Inelastic_Charged,
# Inelastic_Delta_to_Gamma), 2e9 (mb pi0) and 8e7 (the others).
# V_SET=pseudoscalar the six Pseudoscalar_Mediator points (v_config_pseudoscalar.json; stock from the stock-sppm-fix
# build), 8e8 (mb) and 8e7 (he).
# V_SET=scalar the six Dark_Scalar points (v_config_scalar.json), 8e8 (mb) and 4e8 (he).
# V_SET=idm the nine Inelastic_Dark_Matter points (v_config_idm.json), 1e8 (brem NCE), 2e8 (pi0 electron), 8e8 (mb)
# and 4e8 (the others) trials each (make_idm_cards.PORT_TRIALS).
# V_SET=axion the eleven Axion_Dark_Photon points (v_config_axion.json), 8e8 (mb) and 4e8 (he) trials each
# (make_axion_cards.PORT_TRIALS).
# V_SET=inelnuc the six Inelastic_Nucleon_Scattering points (v_config_inelnuc.json; V1 only: stock writes no events),
# 2e9 (mb pi0) and 8e7 (the others).
set -o pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out_dir=${V_OUT:-$root/validation/out/v}
py=${PY:-$root/.venv/bin/python}
sampler=${PARENT_SAMPLER:-stock}
seed_offset=${SEED_OFFSET:-0}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
block=65536
case ${V_SET:-pi0} in
    pi0) specs="mb_pi0_m001:500000000 mb_pi0_m005:500000000 mb_pi0_m020:500000000 mb_pi0_m045:500000000
                he_pi0_cuboid_m001:40000000 he_pi0_cuboid_m005:40000000 he_pi0_cuboid_m020:40000000
                he_pi0_cuboid_m045:40000000" ;;
    brem) specs="mb_brem_m001:20000000 mb_brem_m005:20000000 mb_brem_m020:20000000 mb_brem_m045:20000000
                 he_brem_cuboid_m001:20000000 he_brem_cuboid_m005:20000000 he_brem_cuboid_m020:20000000
                 he_brem_cuboid_m045:20000000" ;;
    eta) specs="mb_eta_m001:500000000 mb_eta_m005:500000000 mb_eta_m020:500000000 mb_eta_m045:500000000
                he_eta_cuboid_m001:200000000 he_eta_cuboid_m005:200000000 he_eta_cuboid_m020:200000000
                he_eta_cuboid_m045:200000000" ;;
    list) specs="mb_list_m001:500000000 mb_list_m005:500000000 mb_list_m020:500000000 mb_list_m045:500000000
                 he_list_cuboid_m001:40000000 he_list_cuboid_m005:40000000 he_list_cuboid_m020:40000000
                 he_list_cuboid_m045:40000000" ;;
    offshell) specs="mb_offshell_m001:500000000 mb_offshell_m005:500000000 mb_offshell_m020:500000000
                     mb_offshell_m045:500000000 he_offshell_cuboid_m001:40000000 he_offshell_cuboid_m005:40000000
                     he_offshell_cuboid_m020:40000000 he_offshell_cuboid_m045:40000000" ;;
    multichannel) specs="mb_multi_m001:500000000 mb_multi_m005:500000000 mb_multi_m020:500000000
                         mb_multi_m045:500000000 he_multi_cuboid_m001:80000000 he_multi_cuboid_m005:80000000
                         he_multi_cuboid_m020:80000000 he_multi_cuboid_m045:80000000
                         mb_multi_closed_m300:500000000 he_multi_closed_cuboid_m300:80000000" ;;
    vector) specs="he_rho_cuboid_mv0450:80000000 he_rho_cuboid_mv0770:80000000 he_rho_cuboid_mv1100:80000000
                   he_omega_cuboid_mv0740:80000000 he_omega_cuboid_mv0820:80000000 he_phi_cuboid_mv0950:80000000
                   he_phi_cuboid_mv1100:80000000 mb_rho_mv0770:2000000000 mb_omega_mv0780:2000000000
                   mb_phi_mv1020:2000000000 he_vec_list_cuboid_mv0800:80000000" ;;
    cylinder) specs="mb_pi0_cyl_m005:2000000000 he_pi0_cyl_tilted_m005:80000000 he_brem_cyl_across_m005:80000000
                     mb_brem_cyl_m005:80000000 he_list_cyl_m005:80000000" ;;
    cardopts) specs="he_pi0_offset_cuboid_m005:80000000 he_brem_offset_cuboid_m005:80000000
                     he_list_offset_cuboid_m005:80000000 he_pi0_pmax_cuboid_m005:200000000
                     he_eta_pmax_cuboid_m005:200000000 mb_pi0_swfile_m005:2000000000 mb_eta_swfile_m005:2000000000
                     mb_pi0_timing_m045:2000000000 he_pi0_timing_cuboid_m045:80000000" ;;
    nucleon) specs="mb_pi0_nucleon_m005:2000000000 mb_pi0_nucleon_m020:2000000000 mb_brem_nucleon_m005:80000000
                    he_pi0_nucleon_cuboid_m005:80000000 he_pi0_nucleon_cuboid_m045:80000000
                    he_brem_nucleon_cuboid_m005:80000000 he_list_nucleon_cuboid_m005:80000000
                    mb_pi0_nucleon_coarse_m005:2000000000" ;;
    coherent) specs="mb_pi0_coherent_m005:2000000000 mb_pi0_coherent_m020:2000000000 mb_brem_coherent_m005:80000000
                     he_pi0_coherent_cuboid_m005:80000000 he_brem_coherent_cuboid_m005:80000000
                     he_pi0_coherent_argon_cuboid_m005:80000000 mb_pi0_coherent_coarse_m005:2000000000" ;;
    baryonic) echo "V_SET=baryonic superseded by baryonic_ad1e3 (v_config_baryonic.json's cards are replaced)"; exit 2 ;;
    baryonic_ad1e3) specs="mb_pi0_baryonic_m005:2000000000 mb_pi0_baryonic_m020:2000000000
                     he_pi0_baryonic_cuboid_m005:80000000 he_brem_baryonic_cuboid_m005:80000000
                     mb_pi0_baryonic_coherent_m005:2000000000 he_pi0_baryonic_coherent_argon_cuboid_m005:80000000" ;;
    pioninel) specs="mb_pi0_pioninel_m005:2000000000 mb_pi0_pioninel_m020:2000000000
                     he_pi0_pioninel_cuboid_m005:80000000 he_brem_pioninel_cuboid_m005:80000000
                     mb_pi0_pioninel_charged_m005:2000000000 he_pi0_pioninel_charged_cuboid_m005:80000000
                     mb_pi0_deltagamma_m005:2000000000" ;;
    inelnuc) specs="mb_pi0_inelnuc_m005:2000000000 mb_pi0_inelnuc_m020:2000000000
                    he_pi0_inelnuc_cuboid_m005:80000000 he_brem_inelnuc_cuboid_m005:80000000
                    he_pi0_inelnuc_baryonic_cuboid_m005:80000000 mb_pi0_inelnuc_uneven_m005:2000000000" ;;
    pseudoscalar) specs="he_ps_brem_cuboid_m005:80000000 he_ps_brem_cuboid_m020:80000000 mb_ps_brem_m005:800000000
                         he_ps_brem_window_cuboid_m005:80000000 he_ps_brem_cut_cuboid_m005:80000000
                         he_ps_brem_heavy_cuboid_m100:80000000" ;;
    scalar) specs="he_scalar_brem_cuboid_m030:400000000 he_scalar_brem_cuboid_m015:400000000
                   he_scalar_brem_heavy_cuboid_m100:400000000 mb_scalar_brem_m030:800000000
                   he_scalar_brem_window_cuboid_m030:400000000 he_scalar_brem_cut_cuboid_m030:400000000" ;;
    idm) specs="he_idm_pi0_electron:200000000 he_idm_pi0_chain:400000000 he_idm_eta_offshell:400000000
                he_idm_brem_nucleon:100000000 he_idm_brem_coherent:100000000 he_idm_pi0_dm2decay:400000000
                he_idm_brem_dm2decay:400000000 mb_idm_pi0_electron:800000000 he_idm_pi0_cut:400000000" ;;
    axion) specs="he_adp_pi0_electron_m0:400000000 he_adp_pi0_electron_ma:400000000 he_adp_pi0_stable:400000000
                  he_adp_eta_gamma_a:400000000 he_adp_pi0_gamma_a:400000000 he_adp_pi0_eea:400000000
                  he_adp_reactor_gamma_a:400000000 he_adp_bremaxion_electron:400000000
                  he_adp_bremdp_electron:400000000 mb_adp_pi0_gamma_a:800000000 he_adp_pi0_cut:400000000" ;;
    *) echo "unknown V_SET ${V_SET}"; exit 2 ;;
esac
for spec in $specs; do
    stem=${spec%%:*}; n=${spec##*:}
    card=$root/phase0/cards/ref/$stem.dat
    [[ -e $card ]] || card=$root/phase0/cards/$stem.dat  # the 5 MeV brem references are the base cards' runs
    seed=$(( $(awk '$1 == "seed" {print $2}' "$card") + seed_offset ))
    # the run's global blocks: ceil(n / block) for one channel, a few more for a card with several channels
    nb=$("$py" "$root/validation/run_port.py" "$card" "$n" --n-blocks --parent-sampler "$sampler" 2>/dev/null | tail -1)
    [[ $nb =~ ^[0-9]+$ ]] || { echo "FAILED $stem: no block count"; continue; }
    (( nb == (n + block - 1) / block )) || echo "$stem: $nb blocks (several channels)"
    for k in 0 1 2 3; do
        b0=$(( nb * k / 4 )); b1=$(( nb * (k + 1) / 4 ))
        out=$out_dir/$stem/shard$k.npz
        [[ -e $out ]] && { echo "skip $out"; continue; }
        "$py" "$root/validation/run_port.py" "$card" "$n" "$b0" "$b1" "$out" --seed "$seed" --parent-sampler "$sampler" \
            || echo "FAILED $stem shard$k"
    done
done
echo "all done"
