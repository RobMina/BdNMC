# GPU port: physics validation

How the JAX port in [`gpu/`](../gpu) is checked against stock BdNMC, and the results so far. Environments (L1 laptop,
G1 A100 node) are described in [test-environments.md](test-environments.md); throughput is in
[gpu-performance.md](gpu-performance.md).

**Status (2026-12-03).** Scope: pi0 and eta decay with Sanford-Wang or BMPT production or a particle list, on-shell
`DecayDM` and off-shell `DecayDM_Off_Shell`, and proton bremsstrahlung (`V_decay` with `proton_brem`); sphere,
cylinder and cuboid detectors; `NCE_electron`, `NCE_nucleon` and `NCE_nucleon_baryonic` (incoherent and coherent), and `Pion_Inelastic` (with its
charged and Delta_to_Gamma variants), and `Inelastic_Nucleon_Scattering` (rate only); the `Pseudoscalar_Mediator` model (proton brem, `NCE_electron`); the `Dark_Scalar` model (proton brem, `Scalar_Signal_Decay`); the `Inelastic_Dark_Matter` model (on-shell pi0 and eta, off-shell meson, proton brem; `NCE_electron`, `NCE_nucleon` incoherent and coherent, `DM2_Signal_Decay`); one or several production channels per card; rho, omega and phi decays; position offsets, `max_meson_momentum`, Sanford-Wang parameter files and timing cuts.
- **pi0, `parent_sampler="stock"`** (the default) passes V0, V1 and V2 on CPU (L1) and on an A100 (G1).
- **pi0, `parent_sampler="envelope"`** is validated on G1 under a pre-declared repeat rule, after failing V2 once
  (see [below](#the-envelope-sampler)).
- **Proton brem** (stock sampler only) passes V0 on L1, and V1 and V2 on G1 at the first attempt
  ([below](#proton-bremsstrahlung)).
- **eta** passes V0, and V1 and V2 on G1 with both parent samplers ([below](#eta-decay)). The envelope sampler's
  pre-declared repeat missed one of its conditions; on review the envelope was accepted for eta anyway.
- **`particle_list`** passes V1 on G1. V2 fails, only on the parent histograms, which the port and stock draw from
  the same finite list ([below](#particle_list)).
- **Off-shell pi0 decay** (stock sampler) passes V1 and V2 on G1 at the first attempt ([below](#off-shell-decays)).
  Its V0 entries (pi0 and eta) pass.
- **Several production channels in one card** (pi0 + eta + brem, and eta + brem with eta closed) pass V1 and V2
  on G2 at the first attempt, in float64 and in float32 ([below](#several-production-channels), 2026-11-30).
- **Vector mesons** (`rho_decay`, `omega_decay`, `phi_decay`; bmpt, Sanford-Wang and particle_list parents) pass V1
  and V2 on G2 in float64 and float32, after one fix found by the first comparison ([below](#vector-mesons), 2026-11-30).
- **On a V100** (G2, float64, stock sampler) pi0, brem, eta and off-shell pass V1 and V2 again, and `particle_list`
  gives the same V1 pass and parent-only V2 failure ([below](#v1-and-v2-on-a-v100)).
- **float32** (`BDNMC_JAX_PRECISION=float32`, for GPUs without fast float64), with four float32-safe rewrites, agrees
  with float64 rates within about 0.1 % and in every distribution, in two independent samples. It missed single
  statistics in both, by a few percent of their limits (as the float64 control also did in the repeat), so under
  the pre-declared rule it is not a validated configuration ([below](#float32)). It is nevertheless the default
  since `3c54e7e`, by the user's decision; `BDNMC_JAX_PRECISION=float64` selects the validated configuration.
- **All V1/V2 results above are float64** (set explicitly in the validation jobs).
- **Cylinder detectors** (along, tilted from and across the beam) pass V1 and V2 on G2 in float64 at the first
  attempt, and in float32 after one fix to its rim handling ([below](#cylinder-detector), 2026-11-30).
- **Card options** (`dist_mod position_offset`, `max_meson_momentum`, Sanford-Wang parameter files, `timing_cut`)
  pass V1 and V2 against stock on G2 in float64 and float32 at the first attempt; float32 against float64 misses
  one V2 statistic ([below](#card-options), 2026-11-30).
- **NCE_nucleon** (incoherent) passes V1 and V2 against stock on G2 in float64 and float32 at the first attempt;
  float32 against float64 misses one tail statistic ([below](#nce_nucleon), 2026-12-01).
- **Coherent NCE_nucleon** passes V1 and V2 against stock on G2 in float64 at the first attempt and in float32 after
  its recoil was rewritten in T ([below](#coherent-nce_nucleon), 2026-12-01).
- **NCE_nucleon_baryonic** (incoherent and coherent) passes V1 and V2 against stock on G2 in float64 and float32, and
  float32 against float64, at the first attempt at alpha_D 1e-3; a first freeze at 1e-6 was replaced before any
  comparison, as its production integral does not converge ([below](#nce_nucleon_baryonic), 2026-12-01).
- **Pion_Inelastic** (Delta production; `Pion_Inelastic_Charged`, `Inelastic_Delta_to_Gamma`) passes V1 and V2 against
  stock on G2 in float64 and float32, and float32 against float64, at the first attempt ([below](#pion_inelastic),
  2026-12-01).
- **Inelastic_Nucleon_Scattering** (tabulated cross sections, no final state; and its baryonic version) passes V1
  against stock on G2 in float64 and float32 at the first attempt, on synthetic tables; there are no stock events, so
  no V2. Stock's unweighted rate is up to 9 % high from its running pMax ([below](#inelastic_nucleon_scattering),
  2026-12-01).
- **Pseudoscalar_Mediator** (proton brem of a pseudoscalar, a -> chi chi, `NCE_electron`) passes V1 and V2 against a
  stock build with one uninitialized variable set (stock `bf45d75` gives a NaN rate), on G2 in float64 at the first
  attempt, and in float32 and float32 against float64 after three float32 rewrites of its electron kinematics and
  cross section ([below](#pseudoscalar_mediator), 2026-12-02).
- **Dark_Scalar** (proton brem of a Higgs-mixed scalar, decaying to e+e- or mu+mu- inside the detector) passes V1 and
  V2 against stock `bf45d75` on G2 in float64 and float32, and float32 against float64, at the first attempt
  ([below](#dark_scalar), 2026-12-02).
- **Inelastic_Dark_Matter** (A' -> chi_1 chi_2 from meson decay or proton brem; chi_1 and chi_2 scattering off
  electrons, nucleons or nuclei, or chi_2 -> l l chi_1 in the detector) passes V1 and V2 against stock `bf45d75` on
  G2 in float64 at the first attempt, and in float32 and float32 against float64 after one float32 rewrite of the
  recoil sampler (in the target's kinetic energy) ([below](#inelastic_dark_matter), 2026-12-03).
- **Axion_Dark_Photon** (meson -> gamma a A', brem of the A' or the axion, `Reactor_Production`; a e -> A' e and
  A' e -> a e, or the A' decaying to gamma a or e e a in the detector) passes V1 against stock `bf45d75` in float64
  and float32, V2 in float64, and float32 against float64, after the port took stock's kinetic-energy cut (stock reads
  an uninitialised bool); float32 fails V2 on one parent histogram (p 4.2e-5), traced to its stock reference
  ([below](#axion_dark_photon), 2026-12-04).
- **Not validated yet:** the other signals and other models ([list](#not-validated-yet)).
- **Event output** (text and HDF5) is tested for format and content ([Unit tests](#unit-tests)); it does not change
  the physics.

## Method

The port is compared with stock BdNMC statistically, not event by event: it uses its own random-number scheme, so
the same seed gives different events. Four levels:

| Level | What is compared | Pass criterion |
|---|---|---|
| Unit tests | parser, geometry, kinematics, sampler laws, reproducibility | `python -m pytest` in `gpu/` |
| V0 deterministic | closed-form functions, port against the stock C++ called directly | relative difference <= 1e-12 + 64 eps x condition number; `Ldet` within 1e-9 m with identical hit/miss |
| V1 normalisation | predicted signal events `se` per point | pulls against stock weighted `se` (below) |
| V2 distributions | shapes of 14 histograms per point | two-sample chi2 p-values (below) |

Validation uses generic, experiment-independent cards only (no experiment's meson lists or detector geometry).

### Reference build and cards

- Stock BdNMC built from `RobMina/BdNMC` `bf45d75` (environment L1), at `-O0` (as shipped) and `-O2`. Its
  acceptance, burn-in, prediction and BMPT code is the same as upstream master `6cba825`. With the same seed `-O0`
  and `-O2` give the same events, with printed values within 2.3e-9 relative, so `-O2` is used for the references.
- Four base cards in `gpu/phase0/cards/`, all `model Dark_Photon`, epsilon 1e-3, alpha_D 0.1, m_V = 100 MeV,
  `signal_channel NCE_electron`, carbon + hydrogen detector material, recoil window 35 MeV up to the beam
  energy (or 0.9 GeV):

  | Card | Beam | Production | Detector |
  |---|---|---|---|
  | `mb_pi0` | 8.9 GeV | `pi0_decay`, `pi0_sanfordwang` (upstream `parameter.dat` setup) | sphere, r = 5 m, 491 m downstream |
  | `he_pi0_cuboid` | 120 GeV, carbon target | `pi0_decay`, `bmpt` | cuboid 3 x 3 x 10 m, 500 m downstream |
  | `mb_brem` | 8.9 GeV | `V_decay`, `proton_brem` (z 0.3-0.7, pT < 0.2 GeV) | as `mb_pi0` |
  | `he_brem_cuboid` | 120 GeV | `V_decay`, `proton_brem` (z 0.1-0.9, pT < 1 GeV) | as `he_pi0_cuboid` |

- Each base card at m_chi = 1, 5, 20 and 45 MeV gives 16 reference points (`phase0/make_ref_cards.py`).
- Six more base cards, added with their channels, each at the same four masses:

  | Card | Made from | Change |
  |---|---|---|
  | `mb_eta` | `mb_pi0` | `eta_decay`, `k0_sanfordwang`, `meson_per_pi0` 1/30 |
  | `he_eta_cuboid` | `he_pi0_cuboid` | `eta_decay`, `bpmt_k0`, `meson_per_pi0` 1/30 |
  | `mb_list` | `mb_pi0` | `production_distribution particle_list`, `particle_list_position true` (`phase0/make_lists.py`) |
  | `he_list_cuboid` | `he_pi0_cuboid` | as `mb_list` |
  | `mb_offshell` | `mb_pi0` | m_V = 200 MeV, above m_pi0, so pi0 -> gamma V* -> gamma chi chi at every m_chi (`phase0/make_offshell_cards.py`) |
  | `he_offshell_cuboid` | `he_pi0_cuboid` | as `mb_offshell` |

  Each has its own seed.

### Stock reference sets

| Set | Content | Generator |
|---|---|---|
| unweighted (`ref`) | one run per point: about 1e6 recoil electrons for the pi0 points, 2e7 trials for brem; event files in comprehensive mode | `phase0/make_ref_cards.py` |
| weighted (`ref_w`) | `weighted true`, 8 independent-seed replicas per point; 5e8 / 4e7 / 2e7 / 2e7 trials per point in all for `mb_pi0` / `he_pi0` / `mb_brem` / `he_brem` | `phase0/make_weighted_cards.py` |
| long weighted (`ref_wl`) | `he_pi0` only: one weighted run of 8.6e7 trials per mass, as long as the unweighted run | `phase0/make_long_weighted_cards.py` |
| repeat (`ref_r2`) | `mb_eta` and `he_eta_cuboid` at 5 MeV: the `ref` cards with seed + 1,000,000 | `phase0/make_ref_repeat_cards.py` |
| split unweighted (`ref_s`) | off-shell points: each `ref` card as N parts with their own seeds, samplesize / N events and max_trials / N (`mb_offshell` 40 x 25,000, `he_offshell_cuboid` 10 x 100,000) | `phase0/make_split_ref_cards.py` |

Stock's weighted mode is the main V1 reference. Its unweighted prediction is biased (next section). The weighted
error is the spread of the replicas.

The pi0, brem, eta and list references ran on L1 (stock `-O2`), one run per point. The eta repeat ran on C1 with
the node's gcc build, and the off-shell references on C1 with the container build
([test-environments.md](test-environments.md)): 264 single-core runs (40 x 4 + 10 x 4 parts, plus the 64 weighted
replicas) started at once and took 2-7 min each. For split references, `validation/merge_stock_parts.py` joins the
parts' electrons for V2, and `compare_v.py` combines the parts' logs for V1 (trial-weighted mean of their `se`; sigma
= `se` / sqrt(accepted events of all parts)).

### Stock behaviours that matter for the comparison

Measured on the reference sets (`phase0/bias_weighted.py`, `phase0/compare_long_weighted.py`):

- **Unweighted `se` is biased high by the running pMax.** Each event is accepted against the pMax known when it is
  drawn, but the prediction uses the final pMax.

  | Card | unweighted / weighted - 1, at 1, 5, 20, 45 MeV | Combined |
  |---|---|---|
  | `mb_pi0` (Sanford-Wang) | +0.40, +0.48, +0.35, +0.16 % | +0.34 ± 0.08 % |
  | `he_pi0_cuboid` (BMPT; against the long weighted runs) | +0.43, +0.27, +0.62, +0.39 % | +0.44 ± 0.07 % |
  | `mb_brem` | -0.00, +0.04, -0.09, +0.08 % | +0.03 ± 0.04 % |
  | `he_brem_cuboid` | +0.09, +0.01, -0.00, +0.04 % | +0.03 ± 0.05 % |

- **`Pseudoscalar_Mediator`'s brem rate is NaN.** `Proton_Brem` sets `sppM`, the scale of its pp cross section,
  only in `set_fit_parameters`, which nothing calls, so it is uninitialized: the rate is NaN and an unweighted run's
  burn-in never ends. The `Dark_Photon` brem does not use it. The Pseudoscalar_Mediator references come from a build
  with it set ([below](#pseudoscalar_mediator)).
- **`Dark_Scalar` gives mu mu the e e branching ratio.** `Scalar_Mediator`'s mu mu channel is registered with
  Gamma(S -> ee) / Gamma, so above the dimuon threshold the two lepton channels are equally likely and the summed
  branching ratio is 2 BR(ee), not BR(ee) + BR(mu mu). The port keeps it (the mu mu share is 0.5 at every point
  above threshold).
- **`Inelastic_Dark_Matter`'s Vnum is a Monte Carlo number.** Stock integrates the three-body widths (meson -> chi_1
  chi_2 gamma, chi_2 -> l l chi_1) with plain Monte Carlo, stopped when two estimates agree within 1 %, so its Vnum
  and widths differ from run to run by 0.1-1 %. The port integrates them deterministically; V1 compares se / Vnum
  and checks the port's Vnum against the stock runs' mean separately ([below](#inelastic_dark_matter)).
- **Stock prints V_num to 6 significant digits.** Where every stock run has the same Vnum (proton brem), the
  comparison cannot resolve a difference below half a unit in the sixth digit.
- **`SignalDecay_2` aborts a weighted run.** With no burn-in, pMax is 0 and every candidate with a decay
  probability > 0 is accepted; a slow chi_2 whose probability is ~5e-324 makes `generate_decay_time` miss [t1, t2]
  500 times, and stock throws (exit 134, the message in the run's stderr). Two of the eight
  `he_idm_pi0_dm2decay` weighted replicas ended so; the comparison drops runs that end with that abort and records
  them. The port's decay time (log1p and expm1) is finite there.
- **`Axion_Dark_Photon`'s electron energy cuts act on the kinetic energy.** Its `Electron_Scatter` never calls
  `set_kinetic_energy_cut`, so the scatter reads an uninitialised bool, which acted as true in every reference run (no
  electron below `min_scatter_energy` + m_e at any point), whatever `kinetic_energy_cut` says. The port keeps it
  (`axion.STOCK_KINETIC_CUT`); with the total-energy cut the window starts 0.5 MeV lower, at the steepest part of the
  1 / t peak, and the rate is 0.2-0.3 % higher.
- **`Axion_Dark_Photon` with a massive axion can hang.** `dsigma_a_to_DP` uses a massless axion's s, so it is 0
  below the massless threshold while the recoil window opens up to m_a^2 / 2 m_e below it; the cross-section table
  is interpolated linearly, so an axion in that gap can be accepted for a scatter whose accept loop never ends. The
  probe runs at m_a 10 and 60 MeV (m_A' 50 MeV) stopped writing events within seconds. The V points avoid it
  (`axion.stock_hang_gap`); the port draws no scatter there.
- **BMPT's parent sampler has a run-length bias.** It keeps its own running maximum (10,000 burn-in draws), so
  early parents are spread too widely. 5e6-trial weighted runs come out 0.20 ± 0.07 % below an 8.6e7-trial run
  (-0.24, +0.11, -0.27, -0.24 % at the four masses).
- Behaviours the port reproduces on purpose:
  - Sanford-Wang uses a fixed bar (54.25) and its built-in 8.89 GeV parameters whatever `beam_energy` says; values
    above the bar are clipped.
  - `min/max_scatter_energy` are total electron energies.
  - The branching-ratio integrator counts its first node twice (a few 1e-4 high).
  - `ThetaEe` can return NaN at the recoil endpoint; the port fails on it rather than writing it.
  - The value of a card key keeps everything after the first space.
  - Proton brem:
    - `d2N_proton_brem_to_V(z, pt2)` is called with pT in its pT^2 slot, by both the rate integral and the sampler;
      the port evaluates the same function at the same arguments.
    - The channel's DM count is `V_prod_rate x POT` (Simpson cubature, 100 x 100 steps), with no V -> chi chi
      branching ratio.
    - The V carries z times the beam momentum along the beam axis and pT transverse to it, with uniform azimuth.
    - `V_decay_gen` tests the first DM and counts the second only if the first misses the detector (a
      short-circuit `||`), so a brem event has at most one DM in the detector.
    - Brem events have no meson line: V, DM, recoil DM, electron.
  - `particle_list`: the file's E column is read but ignored (E is recomputed from the meson mass), and the rows are
    reused from the top when the list runs out. The port maps trial i to row i mod N.
  - Off-shell decays:
    - stock uses `DecayDM_Off_Shell` when the off-shell branching ratio exceeds 1.3x the on-shell one, except when
      2 m_chi <= m_V < m_meson and 2 m_chi >= 0.97 m_V;
    - it builds the V* along +z and turns it with `Rotate_z(mtheta)` then `Rotate_y(mphi)`. The first rotation
      leaves a z vector unchanged, so the V* direction is uniform in angle within the x-z plane, not isotropic.
- **`max_trials` wraps.** It is a `long long` in `Parameter` but an `int` in the event loop, so 5e9 becomes
  705,032,704 and values from 2^31 to 2^32 - 1 become negative, which means no limit. The `mb_eta` unweighted
  references stop at 705,032,704 trials (about 2.3e5 electrons per point instead of 1e6).

The port differs from stock where batching needs it:
- it unweights against the global maximum of the whole run (two passes), so its unweighted `se` is unbiased;
- the trial count is fixed (stock stops at `samplesize` events);
- the BMPT bar is fixed (a grid maximum x 1.02), so it samples the density without clipping, and it fails if any
  proposal exceeds the bar;
- the brem bar is fixed the same way. Stock's brem bar starts at d2N(zmin, ptmin) and rises when exceeded; on both
  generic brem cards that starting value is the window maximum (a unit test checks it), so stock's brem sampler
  never clips and the two sample the same law;
- an invalid brem window (z or pT bounds out of order, negative z) raises an error; stock prints one and continues
  with a zero-rate channel;
- the off-shell (s, theta) sampler has a fixed bar (a grid maximum x 1.02, with a fine grid around the V pole when it
  is inside the window); stock's starts low and rises when exceeded;
- `particle_list` refuses what stock would skip or misread: lines with fewer than four fields or an empty field, zero
  momentum when positions are read, an empty file.

## V0: function values against the stock C++

`gpu/v0/v0_dump.cpp` links the stock `-O2` library and prints about 15,400 values at `%.17g`:
- `EeTMax`, `EeTMin`, `sigma2`, `dsigmadEe`, `ThetaEe`;
- `Ldet` for a sphere, a cuboid and a rotated cuboid, and for cylinders along, tilted from and across the beam (12,000 rays);
- the pi0 branching ratios;
- the Sanford-Wang density and the BMPT invariant cross section;
- proton brem: `wpp` on a (z, pT^2, m_A) grid (1,323 points), `d2N` (726 points) and `V_prod_rate` for the two
  generic brem windows at m_A = 0.02, 0.1 and 0.3 GeV;
- eta: its two branching ratios, and the K0 laws used for eta (`sanfordwang_k0`, `bmpt_k0_ics`, 1,600 points each).

The off-shell entries (branching ratio and (s, theta) density for pi0 and eta, 5 regimes, 20 x 10 points each)
were added when the harness was rebuilt on 2026-10-31; every earlier value in the dump was unchanged.

`tests/test_v0.py` compares the port with them.
- **Tolerance:** (1e-12 + 64 eps x condition number) relative. The condition number covers cancellation (EeTMax at
  high energy, `F2(Emax) - F2(Emin)`, BMPT near xR = 1, Sanford-Wang at p = p_max), where clang's FMA contraction
  and XLA round differently by about eps x condition.
- **`ThetaEe` endpoint:** rows at the recoil endpoint may be NaN or <= 3e-8 in either code.
- **Brem tolerances:** `wpp` and `d2N` use the same rule, with a condition number that also covers sigma_pp(s')
  as s' cancels near z = 1. `V_prod_rate` (40,401 positive terms summed in a different order) is within 1e-10.
- **Result:** passes on L1 and on G1, with the brem and eta entries (harness rebuilt 2026-10-29); the off-shell
  entries pass on L1 (rebuilt 2026-10-31; 10 tests, none skipped). Dumps from three C1
  builds also pass: the node gcc build, Intel icpx, and the container build
  ([gpu-performance.md](gpu-performance.md#stock-bdnmc-on-a-linux-cluster-node-c1)).

## V1 and V2

Thresholds and binning were frozen in `gpu/validation/v_config.json` before the first port-against-stock comparison
(sha256 `7058b254019718dd6d98f269a6f212398abd7c57006f8b0e2e279aa971c0467a`, recorded in every result).

- **Points:** the eight pi0 points (`mb_pi0` and `he_pi0_cuboid` at 1, 5, 20, 45 MeV). The brem, eta, list and
  off-shell points each have their own copy of the criteria (sections below).
- **Port runs:** 5e8 trials per `mb_pi0` point and 4e7 per `he_pi0` point, the reference card's seed, 4 block-range
  shards per point merged exactly (`validation/run_v_set.sh`).
- **V1:**
  - Port weighted `se` = sum of scatter probabilities / trials x `Vnum`; its sigma comes from per-trial sums.
  - Compared with stock weighted `se` (replica spread).
  - Pass: every |pull| <= 3; |mean pull| x sqrt(8) <= 3; chi2 over the 8 points p >= 0.01.
  - Secondary: within max(1 %, 2 sigma) of stock unweighted `se`.
- **V2:**
  - Port candidates with prob > 0, weighted by prob, against every recoil electron of the stock unweighted event
    file (with its incoming DM and parent pion).
  - Histograms: E_e, theta_e, E_e theta_e^2, E_chi, theta_chi, vertex x/y/z, parent p, parent theta, and theta_e in
    four E_e slices (14 per point, 112 in all).
  - Binning: 40 bins of equal stock population, >= 25 stock events per bin; two-sample chi2 with sum-of-squared
    weights, ndf 39.
  - Pass: KS of the 112 p-values against uniform p > 0.01, every p > 1e-4, and the fraction above the stock 99th
    percentile of E_e and theta_e within 3 sigma.
  - Fail closed: any NaN, under-filled stock bin or empty port bin fails.
- Tools: `validation/extract_stock.py`, `validation/compare_v.py`.

### Results

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| stock sampler, CPU | L1 | `846cead` | 2.15 / +0.80 / 0.47 | 0.50 / 0.0028 / 2.51 | **pass** |
| stock sampler, GPU | G1 | `846cead` | same as CPU to 11-12 digits | same | **pass** |
| stock sampler, GPU, traced masses + batching | G1 | `7c3fbe0` | 2.15 / +0.80 / 0.47 | 0.50 / 0.0028 / 2.51 | **pass** |
| envelope sampler, GPU | G1 | `ed09f8d` | 2.51 / +0.84 / 0.031 | 0.12 / **5.6e-5** / 2.31 | **fail** (V2 min p < 1e-4) |
| envelope sampler, GPU, new seeds (pre-declared repeat) | G1 | `91c2c3e` | 1.51 / +0.22 / 0.71 | 1.00 / 0.0082 / 2.24 | **pass** |
| stock sampler, GPU, new seeds (control) | G1 | `91c2c3e` | 1.67 / +0.76 / 0.48 | 0.24 / 0.0039 / 1.93 | **pass** |

"New seeds" adds 1,000,000 to every reference card's seed (`SEED_OFFSET` in `validation/run_v_set.sh`). The stock
reference sets are the same for every row.

Per point, stock sampler, V1:

| Point (1, 5, 20, 45 MeV) | Port / stock weighted - 1 | Pull |
|---|---|---|
| `mb_pi0` | +0.14, +0.13, +0.12, +0.04 % | +0.90, +0.69, +0.59, +0.16 |
| `he_pi0_cuboid` | +0.05, +0.13, +0.36, +0.19 % | +0.37, +0.64, +2.15, +0.88 |

- All eight pulls are positive (about 1 % likely by chance), though every criterion passes. For `he_pi0` this is
  BMPT's run-length bias in the 5e6-trial stock replicas. Against the long weighted runs the pulls are -1.51,
  +1.48, +0.67, -0.26. For `mb_pi0` the mean pull is +0.58 over 4 points: not significant, not explained.
- Secondary: the port is 0.03-0.62 % below stock unweighted `se`, inside the 1 % floor, the sign and size of the
  running-pMax bias.

### The envelope sampler

`parent_sampler="envelope"` samples the same parent law as stock's proposal, with a piecewise bound on a (p, v) grid
instead of one bar (see `gpu/src/bdnmc_jax/parents.py`). It draws different random numbers.

**First run (`ed09f8d`): V2 failed.**
- Parent theta at `he_pi0` 45 MeV had p = 5.6e-5 (and 0.018 at 1 MeV).
- V1 passed, but with chi2 p = 0.031 (pulls +2.06, +0.07, +0.58, -0.76 for `mb_pi0` and +2.51, -0.27, +2.30,
  +0.19 for `he_pi0`).

**High-statistics check: no difference in the parent law.** `validation/compare_parent_samplers.py` on G1 drew
1.34e8 parents from each sampler:
- `he_pi0` (BMPT): p, theta (log bins down to 1e-5 rad), pT and v = theta / theta*(p) give p = 0.54, 0.40, 0.88 and
  0.14;
- `mb_pi0` (Sanford-Wang): p, theta and pT give p = 0.64, 0.53 and 0.54;
- no proposal exceeded its bound.

**Pre-declared repeat (`gpu/validation/v_rerun_envelope_20261029.json`, committed before the jobs ran).**
- Rule: the envelope is validated only if a run with new seeds
  1. passes every V1 and V2 criterion,
  2. gives p > 0.01 for the histogram that failed (`he_pi0` 45 MeV parent theta), and
  3. has no bound violation.
- No further repeats are allowed under the rule; the stock sampler runs on the same new seeds as a control.
- **Result: all three conditions hold.** The rerun passes V1 (max |pull| 1.51, chi2 p 0.71) and V2 (KS 1.00, min p
  0.0082 for `he_pi0` 45 MeV parent momentum, tails 2.24). The failed histogram has p = 0.019, and there were no
  bound violations. **The envelope is validated.** The control passes too.

The failed histogram, parent theta at `he_pi0` 45 MeV, gives p = 0.20 (stock sampler, original seeds), 5.6e-5
(envelope, first run), 0.019 (envelope, new seeds) and 0.023 (stock sampler, new seeds). The stock reference sample
is the same in every run, so p-values of one histogram are correlated across port runs. A reference that sits a
little off in this histogram, plus one unlucky port run, accounts for the first failure. Both envelope runs stay on
record.

### Proton bremsstrahlung

Thresholds, binning and variables are copied unchanged from `v_config.json` into
`gpu/validation/v_config_brem.json`, frozen before the first brem comparison (sha256
`3a8d5c3eef3c602c1400d5aa710f4c2ef3979de29ad498ea36c3275bb46cbff4`). Only the points differ.

- **Points:** `mb_brem` and `he_brem_cuboid` at 1, 5, 20, 45 MeV, against the same stock reference sets (`ref`,
  `ref_w`). The 5 MeV unweighted references are the 2e7-trial timing runs of the base cards.
- **Port runs:** 2e7 trials per point, the reference card's seed, 4 shards (`V_SET=brem validation/run_v_set.sh`;
  `compare_v.py --config validation/v_config_brem.json`).
- **V2:** the parent is the V (stock writes no meson line), so `parent_p` and `parent_theta` are the V's.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| stock sampler, GPU | G1 | `9127b57` | 1.13 / +0.06 / 0.90 | 0.54 / 6.3e-4 / 2.70 | **pass** |

Per point, V1:

| Point (1, 5, 20, 45 MeV) | Port / stock weighted - 1 | Pull |
|---|---|---|
| `mb_brem` | +0.07, +0.01, -0.08, +0.01 % | +0.83, +0.14, -0.96, +0.28 |
| `he_brem_cuboid` | -0.00, +0.07, -0.05, -0.02 % | -0.00, +1.13, -0.64, -0.26 |

- **Secondary:** within 0.09 % of stock unweighted `se` at every point. Brem has no measurable running-pMax bias
  (+0.03 % on both cards, above), so the two references agree.
- **V2:** no histogram failed closed. 4 of the 112 p-values are below 0.01, where 1.1 are expected; the KS test of
  all 112 against uniform gives 0.54. Three of the four are at `mb_brem` 20 MeV, histograms of the same events
  and so not independent: parent momentum (6.3e-4, the smallest), theta_e (0.002) and theta_e in the lowest E_e
  slice (0.0019). The fourth is theta_e in the third E_e slice at `mb_brem` 45 MeV (0.0039). The largest tail pull is
  E_e at `he_brem` 1 MeV (+2.70). `mb_brem` 20 MeV is the point to watch in a repeat.
- **No proposal exceeded the fixed bar** at any point.

**The envelope sampler for brem** (`parent_sampler="envelope"`, commit `d6bea9f`): a piecewise-constant bound on a
128 x 128 (z, pT) grid (z bins equal, pT bins equal in log(pT - ptmin + c0)), each cell's bound the maximum on a 6 x 6
sub-grid x 1.2; cells are chosen by bound x area and points accepted against shape / bound, so the law is stock's.
Its tables are built per mass and passed as traced arrays (no recompilation per mass).
- **Pre-declared** in `gpu/validation/v_rerun_envelope_brem_20261031.json` before any job (criteria
  `v_config_brem.json` unchanged; one repeat at seed offset 1e6 only if the first run failed).
- **Parent law** (`validation/compare_parent_samplers.py`, 1.0e8 parents per sampler on a V100): z, pT, log pT, V
  momentum and angle and the joint (z, pT) histogram agree with stock's proposal, p 0.06-0.99; no proposal above its
  cell's bound.
- **V1/V2 against stock, first run (V100, float64): pass.** V1 max |pull| 1.75, mean +0.05, chi2 p 0.76. V2: KS of
  the 112 p-values against uniform 0.0146 (limit 0.01: the closest statistic to its limit), smallest p 0.0080, max
  tail pull 1.62, nothing failed closed; within 0.13 % of stock unweighted `se` at every point; `parent_over_bar` = 0
  in all 32 shards.
- Unit tests check the bound on 400 k points per card and mass, the law against stock's proposal, batch independence
  and that a second mass compiles nothing (`gpu/tests/test_brem_envelope.py`).
- **A small reproducibility caveat, CPU only** (found by those tests, with either sampler; measured with
  `validation/batch_invariance.py`, batch 1/cap 64 against batch 3/cap 8192, 3 blocks):
  - On the GPU (V100, float64 and float32) every brem and pi0 array is bit-identical between the two settings.
  - On CPU the candidate sets, parents, V and random numbers stay bit-identical, but XLA's code for brem's
    V -> chi chi decay depends on the number of blocks per call: on x86-64 (Xeon Gold 6248) the DM four-momenta of
    about 3 % of the candidates differ by up to 7e-13 relative, and downstream quantities inherit it (electron
    2e-9, `prob` and `L` up to 1.8e-7 relative at a grazing crossing where `L` is 4e-9 m; vertex 2e-9 m). On
    arm64 (L1) only the electron and Recoil_DM showed it, in the last bit. pi0 is bit-identical on both.
  - The test compares those floats at rtol 1e-6 (1e-8 m absolute for lengths). On CPU an accepted brem event can
    in principle change between batch shapes, with odds of order 1e-7 per candidate at most.

### Eta decay

`gpu/validation/v_config_eta.json` (sha256 `38c688d1a72f38fb4be6263c03b67924fa9de46ade27c3718c82f68f6c6ef9b6`):
criteria copied unchanged from `v_config.json`, frozen before the first eta comparison.
- **Points:** `mb_eta` (`k0_sanfordwang`) and `he_eta_cuboid` (`bpmt_k0`) at 1, 5, 20, 45 MeV. The parent in V2 is
  the eta.
- **Port runs:** 5e8 trials per `mb_eta` point, 2e8 per `he_eta_cuboid` point (`V_SET=eta`).
- **References:** the `mb_eta` unweighted references hold about 2.3e5 electrons per point, because stock's
  `max_trials` wraps ([above](#stock-behaviours-that-matter-for-the-comparison)); the others hold about 1e6.
- **Scope:** `eta_decay` with any other parent distribution (`bmpt`, `pi0_sanfordwang`, `proton_brem`) is refused.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| stock sampler, GPU | G1 | `69468ea` | 1.89 / -0.30 / 0.49 | 0.29 / 0.0074 / 2.91 | **pass** |
| envelope sampler, GPU | G1 | `69468ea` | 2.48 / -0.13 / 0.12 | 0.24 / 0.0025 / 2.32 | **pass** |
| envelope sampler, GPU, new seeds (pre-declared repeat) | G1 | `852a259` | 1.05 / -0.21 / 0.90 | 0.70 / 0.0053 / 2.18 | **pass**; the rule's condition 2 not met (below) |
| stock sampler, GPU, new seeds (control) | G1 | `852a259` | 2.61 / -0.31 / 0.29 | 0.85 / 0.0040 / **3.09** | **fail** (tail pull > 3); a reference fluctuation (below) |

Per point, stock sampler, first seeds, V1:

| Point (1, 5, 20, 45 MeV) | Port / stock weighted - 1 | Pull |
|---|---|---|
| `mb_eta` | -0.14, -0.17, -0.46, +0.31 % | -0.56, -0.61, -1.89, +0.91 |
| `he_eta_cuboid` | +0.07, -0.10, -0.03, +0.02 % | +0.94, -1.15, -0.26, +0.18 |

Secondary: within 0.8 % of stock unweighted `se` at every point.

**The envelope repeat (`gpu/validation/v_rerun_envelope_eta_20261029.json`, committed before the jobs ran).** The
first envelope run passed, but 4 of its 112 p-values were below 0.01 (1.1 expected), all `theta_e` histograms at
`mb_eta` 5 MeV. The rule: the envelope is validated for eta only if a run with new seeds
1. passes every V1 and V2 criterion,
2. gives p > 0.01 for each of those four histograms,
3. has no bound violation, and
4. a high-statistics parent check on both K0 laws gives p > 0.001 for every histogram, with no bound violation.

Result: conditions 1, 3 and 4 hold. The parent check (`validation/compare_parent_samplers.py`, 1.34e8 parents per
sampler) gives p = 0.83, 0.89, 0.048 for p, theta and pT on `k0_sanfordwang`, and 0.26, 0.61, 0.11, 0.65 for p,
theta, pT and v on `bpmt_k0`. Condition 2 fails: `theta_e` in the lowest E_e slice at `mb_eta` 5 MeV has p = 0.0053.
Under the rule the envelope is therefore **not validated for eta**. **On review, the envelope was accepted for eta
anyway (2026-10-30)**, overriding the rule; this record keeps both.

**Second stock reference (`gpu/validation/eta_second_reference_20261029.json`, declared before it ran).** The
control's failure (`theta_e` tail pull -3.09 at `he_eta_cuboid` 5 MeV) and the low `theta_e|E_e_q0` p-values at
`mb_eta` 5 MeV recur across independent port runs against the same stock sample, so a second stock reference was
run at those two points (`ref_r2`, new seeds, on C1).
- Test A, first reference against second (`validation/compare_stock_refs.py`): `he_eta_cuboid` 5 MeV `theta_e`
  tail pull -2.10, so the first reference has more tail than the second.
- Test B, the four port runs against the second reference (`compare_v.py --stock-dir validation/out/stock_r2`): the
  `he_eta_cuboid` `theta_e` tail pulls are -0.26, +0.21, +0.34, -0.70 (mean -0.10), and `mb_eta` `theta_e|E_e_q0`
  has p = 0.21, 0.68, 0.33, 0.32.
- Verdict under the declared rule: **"reference"**. The control's V2 failure is a fluctuation of the first
  reference, and the stock-sampler eta configuration stays validated on its first run.
- The two stock references disagree at 6 of their 28 histograms at p < 0.05 (1.4 expected). They also differ in
  build (L1 against C1), which may contribute; not checked further.

### particle_list

`gpu/validation/v_config_list.json` (sha256 `0f90e4a2...`): criteria copied unchanged from `v_config.json`, frozen
before the first list comparison.
- **Lists:** `phase0/make_lists.py` writes two synthetic lists of 1e6 pi0 each: Sanford-Wang parents at 8.9 GeV for
  `mb_list`, BMPT parents at 120 GeV on carbon for `he_list_cuboid` (drawn with the port's envelope sampler, fixed
  seed). Each row has a synthetic decay vertex (x, y Gaussian with sigma 0.2 m, z uniform in [0, 50] m, t = z / c),
  so `particle_list_position` is exercised. The lists are not tracked; the script regenerates them and checks them
  against the sha256 in `lists/MANIFEST.json`.
- **Port runs:** 5e8 trials per `mb_list` point, 4e7 per `he_list_cuboid` point (`V_SET=list`).
- **Parser:** `tests/data/plist_formats.dat` covers the separators and column counts stock accepts; the port's
  parents and positions match stock's own echo of that file (`v0/plist_echo.sh`).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| GPU | G1 | `eeb7003` | 1.52 / +0.40 / 0.78 | **0.0054 / 4.8e-9** / 2.26 | V1 pass; **V2 fails** on two parent histograms |

- **V1:** pulls +0.81, -0.13, -0.48, -0.46 (`mb_list`) and +0.81, +0.70, +1.52, +0.43 (`he_list_cuboid`); the port
  is within 0.18 % of stock weighted `se` at every point.
- **V2:** only two of 112 histograms have p < 0.01, both at `mb_list` 45 MeV: `parent_p` (3.3e-8) and `parent_theta`
  (4.8e-9). They pull the KS test below 0.01. Every electron, DM and vertex histogram passes.
- **Why the parent histograms fail:** both codes draw their parents from the same rows of the same list, so the two
  samples share their inputs and the two-sample test does not apply to them. Every row is used many times (500 times
  in the port's 5e8 trials, 1,200-2,000 times in stock's runs), so both samples are clumped on the same values.
  Stock also writes the parent at 10 significant digits, which piles repeated values onto the equal-population bin
  edges (`validation/diagnose_ties.py`). An amendment that would drop these two histograms for list points was
  drafted but not declared, so this is recorded as a V2 fail confined to the shared inputs.

### Off-shell decays

`gpu/validation/v_config_offshell.json` (sha256 `b729ebda...` after its amendment): criteria copied unchanged from
`v_config.json`, frozen before the first off-shell comparison and amended, still before it, for the reference runs
(split parts, C1 container build).
- **Points:** `mb_offshell` and `he_offshell_cuboid` at 1, 5, 20, 45 MeV (m_V = 200 MeV); stock sampler only.
- **Port runs:** 5e8 trials per `mb_offshell` point, 4e7 per `he_offshell_cuboid` point (`V_SET=offshell`).
- **References:** split unweighted references (`ref_s`) and 8 weighted replicas per point, all on C1
  ([above](#stock-reference-sets)); 1.00-1.10e6 electrons per point.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| stock sampler, GPU | G1 | `c4ce8d5` | 1.94 / -0.18 / 0.51 | 0.91 / 0.016 / 2.04 | **pass** |

Per point, V1:

| Point (1, 5, 20, 45 MeV) | Port / stock weighted - 1 | Pull |
|---|---|---|
| `mb_offshell` | +0.04, +0.00, -0.30, +0.04 % | +0.20, +0.00, -1.94, +0.19 |
| `he_offshell_cuboid` | -0.05, -0.26, +0.04, +0.22 % | -0.22, -1.22, +0.21, +1.35 |

- **V2:** no histogram failed closed; 10 of 112 p-values are below 0.05 (5.6 expected), none below 0.01.
- **Secondary:** the port is 0.7-1.4 % below stock unweighted `se`, outside max(1 %, 2 sigma) at three
  `he_offshell` points. This is a larger running-pMax excess than the single-run references show (0.03-0.62 % at the
  pi0 points; 0.2-0.3 % at three `he_list_cuboid` points, 1.27 % at the fourth). Each split part starts again from
  a 1000-DM burn-in, so a larger share of the sample is drawn under a low pMax; the amendment noted the extra
  burn-ins before the comparison. The secondary comparison is not a pass criterion.
- **Unit tests** check the off-shell mode choice and `Vnum` against the stock logs, the sampler against its density,
  and the decay kinematics, including stock's x-z-plane V* direction.

### Several production channels

A card with several `production_channel` blocks: the port splits the trials among the channels in proportion to
their Vnum and scales each by Vnum_i / n_i; stock draws a channel per trial with the same probabilities
([install-and-quickstart.md](install-and-quickstart.md#what-the-port-accepts)). Both accept against one pMax.

`gpu/validation/v_config_multichannel.json` (written by `phase0/make_multichannel_cards.py`, frozen before the first
comparison): criteria copied unchanged from `v_config.json`.
- **Points:** `mb_multi` (Sanford-Wang pi0 + K0 Sanford-Wang eta + proton brem, sphere) and `he_multi_cuboid` (BMPT
  pi0 + BMPT K0 eta + proton brem, cuboid) at 1, 5, 20, 45 MeV (m_V = 100 MeV), each channel with the parent
  distribution it was validated with alone; and `mb_multi_closed_m300`, `he_multi_closed_cuboid_m300`: eta + brem at
  m_chi = 300 MeV, m_V = 900 MeV, where eta is closed (stock: branching ratio 0, so Vnum 0) and the run is brem
  alone. Trial shares pi0 / eta / brem: 88 / 12 / 0.1 % (`mb`) and 88 / 12 / 0.5 % (`he`); brem gives 11-24 % and
  3-3.5 % of the signal.
- **Port runs:** 5e8 trials per `mb` point, 8e7 per `he` point (`V_SET=multichannel`), float64 and float32, on G2
  (RTX A6000).
- **References:** split unweighted references (40 parts per `mb` point, 20 per `he`) and 8 weighted replicas per
  point, on C1 with the container build; 1.00-1.18e6 electrons per point.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `0970bd4` (+ `fcc2ba5` top-up) | 1.79 / +0.14 / 0.23 | 0.39 / 0.0057 / 2.52 | **pass** |
| float32 | G2 | `fcc2ba5` | 1.92 / -0.13 / 0.79 | 0.43 / 0.0044 / 2.24 | **pass** |
| float32 against float64 | G2 | | 1.39 / -0.21 / 0.74 | 0.24 / 0.0027 / 2.18 | **pass** |

Per point, V1 (float64):

| Point (1, 5, 20, 45 MeV) | Port / stock weighted - 1 | Pull |
|---|---|---|
| `mb_multi` | -0.12, +0.29, +0.08, -0.27 % | -0.81, +1.67, +0.50, -1.66 |
| `he_multi_cuboid` | -0.20, +0.17, +0.05, +0.06 % | -1.79, +1.42, +0.48, +0.52 |
| `mb_multi_closed_m300`, `he_multi_closed_cuboid_m300` | +0.06, +0.02 % | +0.80, +0.23 |

- **V2:** no histogram failed closed. float64: 9 of 140 p-values below 0.05 (7.0 expected), 3 below 0.01 (1.4).
  float32 against stock: 9 and 1. float32 against float64: 18 below 0.05 and 6 below 0.01, more than expected,
  with the spread still consistent with uniform (KS p 0.24). The float32 run against stock does not show the excess.
- **Secondary:** within max(1 %, 2 sigma) of stock unweighted `se` at nine points. At `mb_multi_m045` the port
  is 1.21 % below (float64; 1.07 % in float32), the running-pMax excess of split references (each part starts
  from its own burn-in), as in the off-shell set. Not a pass criterion.
- **Unit tests** (`test_multichannel.py`):
  - the trial split and the per-channel normalisation;
  - channel 0 against the card with that channel alone (identical rows);
  - the device event path against the host path;
  - shards across a channel boundary, and the batch size;
  - closed channels as stock (eta left out, pi0 stops the run);
  - the text and HDF5 output.
- **Found while running it:** the first port set split its shards over ceil(n / 2^16) blocks, but each channel
  rounds up on its own, so the last 27-59 thousand trials of each three-channel point were missing. `compare_v.py`
  refuses such a set. The blocks were run as a fifth shard per point, and `run_v_set.sh` now asks
  `pipeline.n_blocks`.

### Vector mesons

`rho_decay`, `omega_decay`, `phi_decay` (`{rho,omega,phi}_decay_gen`). The meson turns into the V by mixing: V takes
the meson's three-momentum with mass m_V, and decays to two DM (TwoBodyDecay); both DM are tested. Vnum = br(meson
-> V) x br(V -> chi chi) x POT x `meson_per_pi0` x `pi0_per_POT`.

`gpu/validation/v_config_vector.json` (written by `phase0/make_vector_cards.py --freeze` after a rate probe,
before the first comparison): criteria copied unchanged from `v_config.json`. m_chi = m_V / 3 throughout.

| Points | Parents | m_V (GeV) |
|---|---|---|
| `he_rho_cuboid` | bmpt, 120 GeV on carbon, cuboid | 0.45, 0.77, 1.10 |
| `he_omega_cuboid` | bmpt, 120 GeV on carbon, cuboid | 0.74, 0.82 |
| `he_phi_cuboid` | bmpt, 120 GeV on carbon, cuboid | 0.95, 1.10 |
| `mb_rho`, `mb_omega`, `mb_phi` | pi0_sanfordwang, sphere | 0.77, 0.78, 1.02 |
| `he_vec_list_cuboid` | particle_list (`he_list_cuboid`, with positions), rho + omega + phi in one card | 0.80 (phi is outside its window: closed) |

- **Port runs:** 8e7 trials per `he` point, 2e9 per `mb` point (`V_SET=vector`), float64 and float32, on G2.
- **References:** split unweighted references, 40 parts per `he` point (5e5 electrons) and 80 per `mb` point (1e5
  electrons: these accept 2-3e-5 per trial, so 1e6 would take stock about 46 core-hours per point), and 8 weighted
  replicas per point, on C1.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64, first attempt | G2 | `386a902` | 52.4 / +4.69 / 0.00 | 0.09 / 0 / 1.78 | **fail** at `he_vec_list_cuboid` |
| float64 | G2 | `4b527ec` (list point; the others unchanged) | 1.36 / -0.14 / 0.76 | 0.38 / 0.0017 / 1.78 | **pass** |
| float32 | G2 | `4b527ec` (list point) | 1.56 / +0.10 / 0.83 | 0.36 / 0.0045 / 2.68 | **pass** |
| float32 against float64 | G2 | | 2.30 / +0.23 / 0.81 | 0.76 / 0.00014 / 2.09 | **pass** |

- **The first attempt** failed at the particle-list point: the port was 9.0 % above stock (pull +52) and its V2
  failed, while the ten points with analytic parents passed (max |pull| 1.36).
  - **Cause:** stock's vector generators make the V as a new particle at (0, 0, 0, 0) and never link it to the
    meson, so TwoBodyDecay's `Link_Particles` starts the DM at the V's zero position. The DM of a vector meson
    therefore leave from the origin even with `particle_list_position true`; only the meson line carries the list
    position. The port had started them at the list position, as pi0 and eta (whose generators do pass it on) do.
  - **Fix:** `4b527ec` reproduces stock. Only the list point runs through the changed code, so it alone was rerun
    (the earlier shards are kept beside the set); the criteria are unchanged.
- **Per point (float64, after the fix):** port / stock weighted - 1 within -0.82 % and +0.17 % (`mb_phi` -0.82 %,
  pull -1.23); the list point -0.12 % (pull -0.71).
- **V2:** no histogram failed closed. float64 7 of 154 p-values below 0.05 (7.7 expected), 3 below 0.01 (1.5).
  float32 against stock 14 and 3; float32 against float64 5 and 2.
- **Secondary:** outside at every point. The port is 2.6-3.5 % below stock unweighted `se` at the `he` points and
  4.7-6.3 % at the `mb` points, while its weighted `se` matches stock weighted within 0.3 % (`mb_phi` 0.8 %). The
  excess is therefore stock's own: the running-pMax bias of unweighted `se`, large here because the references are
  split into many small parts (12,500 events per `he` part, 1,250 per `mb` part), each from its own 1000-DM burn-in.
  Not a pass criterion.
- **Kinematics shared:** rho and phi at the same m_V give the same events for the same seed, because the V takes
  only the meson's momentum and BMPT draws the same momenta; only Vnum differs.
- **V0:** the three branching ratios on an m_V grid (`br_vector` in `v0_dump.cpp`). CI builds the harness and
  checks them; a committed `v0_dump.txt` from before these entries skips the test.

### Cylinder detector

`detector cylinder` (`detector_cylinder::Ldet`). Stock collects the crossing parameters t > 0 in a fixed order: the
two circular faces (when the ray is not parallel to them and meets them within the radius), then, while fewer than
two are found, the two roots of the side quadratic whose axial coordinate is strictly inside the faces. Two
crossings give the chord; one (a ray that starts inside) gives entry 0 and the crossing as exit; more than two make
stock throw, which ends the run (only on the rim, within rounding).
- **float64:** stock's algorithm, step for step; more than two crossings are refused (the run raises).
- **float32:** the chord as the intersection of the slab between the faces and the infinite tube, clipped at t = 0.
  Stock's count is not usable there: its face and side tests round differently near the rim, so a rim point can be
  counted twice (three crossings) or by neither test (one crossing, read as a ray from inside: a path from the
  origin, hundreds of metres). The tube interval is computed from the components perpendicular to the axis, since
  stock's quadratic cancels terms of order (|o| |l|)^2.

`gpu/validation/v_config_cylinder.json` (written by `phase0/make_cylinder_cards.py --freeze` after a rate probe,
before the first comparison): criteria copied unchanged from `v_config.json`. Each point is a validated card with
only its detector block replaced, so the comparison tests the cylinder alone.

| Point | From | Cylinder (centre; length, radius; det-theta, det-phi) |
|---|---|---|
| `mb_pi0_cyl` | `mb_pi0_m005` (pi0_sanfordwang) | along the beam: (0, -1.9, 491) m; 10, 5 m |
| `he_pi0_cyl_tilted` | `he_pi0_cuboid_m005` (bmpt) | tilted: (0.5, -2, 500) m; 8, 2.5 m; 0.3, 0.5 |
| `he_brem_cyl_across` | `he_brem_cuboid_m005` (proton brem) | across the beam: (0, -1, 500) m; 6, 2 m; pi/2, 0 |
| `mb_brem_cyl` | `mb_brem_m005` (proton brem) | as `mb_pi0_cyl` |
| `he_list_cyl` | `he_list_cuboid_m005` (particle list with positions) | along the beam: (0, -2, 500) m; 10, 3 m |

- **Port runs:** 2e9 trials at `mb_pi0_cyl`, 8e7 at the others (`V_SET=cylinder`), float64 and float32, on G2.
- **References:** 5e5 electrons per point, split into 8 parts (`mb_pi0_cyl`) or 4, and 8 weighted replicas per
  point, on C1. The cylinders accept 1.1e-3 (`mb_pi0_cyl`) to 0.17 (`he_brem_cyl_across`) per trial, so few parts
  were needed.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `193daab` | 2.71 / +0.55 / 0.17 | 0.35 / 0.0072 / 2.36 | **pass** |
| float32, first attempt | G2 | `193daab` | | | **stopped**: three crossings in one shard |
| float32 | G2 | `1734e7c` | 1.96 / +0.39 / 0.42 | 0.44 / 0.00061 / 2.88 | **pass** |
| float32 against float64 | G2 | `1734e7c` | 1.21 / +0.01 / 0.84 | 0.52 / 0.0014 / 2.23 | **pass** |

- **The float32 first attempt** stopped in one shard of `he_pi0_cyl_tilted`: a ray met the boundary three times,
  which the port (as stock) refuses. That is the rim inconsistency above, which float64 does not reach in practice.
  `1734e7c` replaced the float32 branch by the interval form; the float64 code is unchanged, so its run and the
  stock references were kept and only float32 was rerun.
- **Per point (float64):** port / stock weighted - 1 within -0.02 % and +0.08 %; the largest pull is `mb_brem_cyl`,
  +2.71 (+0.077 %, where stock's replica spread is 0.007 %). float32: within -0.03 % and +0.09 %.
- **V2:** no histogram failed closed; 4 of 70 p-values below 0.05 (3.5 expected), 1 below 0.01 (0.7), in both
  precisions. The lowest is `vertex_z` at `he_list_cyl` (float64 0.0072, float32 0.00061, the same port seeds):
  its per-bin pulls (`validation/v2_bins.py`) are scattered over the whole detector length, largest -3.3 at 500.8 m,
  with no pattern at the faces, and float32 repeats float64's pattern bin for bin.
- **Secondary:** within its tolerance at every point (stock unweighted 0.01-0.89 % above the port's weighted `se`).
  The vector-meson set, with 40-80 small parts per point, missed it everywhere; with 4-8 large parts the running-pMax
  bias of stock's unweighted `se` is small, as expected.
- **V0:** `Ldet` for the three unit-test cylinders on the 2,000 V0 rays (`Ldet_cylinder*` in `v0_dump.cpp`), within
  1e-9 m of stock. CI builds the harness and checks them; a committed `v0_dump.txt` from before these entries skips
  the test.

### Card options

`dist_mod position_offset`, `max_meson_momentum`, Sanford-Wang parameter files and `timing_cut` (see the quickstart
for what each does and stock's quirks: integer offsets, the vector mesons' DM at the origin, the re-burned
Sanford-Wang bar, the timing factor measured from (0, 0, 0)). `gpu/validation/v_config_cardopts.json` (written by
`phase0/make_cardopts_cards.py --freeze` after a rate probe, before the first comparison): criteria copied
unchanged from `v_config.json`. Each point is a validated card with one option added.

| Point | From | Option |
|---|---|---|
| `he_pi0_offset_cuboid` | `he_pi0_cuboid_m005` (bmpt) | `x-offset 1.6`, `z-offset 100.9` (stock and port: 1, 0, 100 m) |
| `he_brem_offset_cuboid` | `he_brem_cuboid_m005` (proton brem) | `y-offset -1`, `z-offset 100` |
| `he_list_offset_cuboid` | `he_list_cuboid_m005` (particle list with positions) | `x-offset 1`, `z-offset 50.5` (50 m) |
| `he_pi0_pmax_cuboid`, `he_eta_pmax_cuboid` | `he_pi0_cuboid_m005`, `he_eta_cuboid_m005` (bmpt, bpmt_k0) | `max_meson_momentum 20` |
| `mb_pi0_swfile`, `mb_eta_swfile` | `mb_pi0_m005`, `mb_eta_m005` (pi0_sanfordwang, k0_sanfordwang) | `sanfordwang_file` (`cards/params/sw_pi0.dat`: c3, d3, c6, d6, `maximum_pi_momentum 7`; `sw_k0.dat`: e2, e6) |
| `mb_pi0_timing`, `he_pi0_timing_cuboid` | `mb_pi0_m045`, `he_pi0_cuboid_m045` (m_chi 45 MeV) | `timing_cut 1e-8`, `2e-11` (median timing factor 0.20 and 0.51) |

- **Port runs:** 2e9 trials per `mb` point, 2e8 per `pmax` point, 8e7 per other `he` point (`V_SET=cardopts`),
  float64 and float32, on G2.
- **References:** 5e5 electrons per point, split into 4 to 40 parts of about 5 min, and 8 weighted replicas per
  point, on C1 (208 runs, about 17 core-hours).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `2f4cfce` | 1.77 / +0.72 / 0.58 | 0.45 / 0.0032 / 2.11 | **pass** |
| float32 | G2 | `2f4cfce` | 2.09 / +0.77 / 0.14 | 0.51 / 0.0045 / 1.93 | **pass** |
| float32 against float64 | G2 | `2f4cfce` | 2.00 / +0.07 / 0.52 | 0.0084 / 0.0073 / 2.26 | V1 passes; V2 **fails** (KS p below 0.01) |

- **Per point (float64):** port / stock weighted - 1 within -0.002 % and +0.18 %; largest pull `mb_pi0_timing`
  +1.77 (+0.18 %). float32: within -0.17 % and +0.25 % (`mb_pi0_swfile` +2.09).
- **V2 against stock:** no histogram failed closed; float64 7 of 126 p-values below 0.05 (6.3 expected), 1 below 0.01
  (1.3); float32 6 and 1.
- **float32 against float64:** the V2 failure is the uniformity of its 126 p-values, from an excess at the top
  (26 and 17 in the last two deciles, against 12.6 each), not at the bottom (10 below 0.1 against 12.6; 1 below 0.01
  against 1.3): the two precisions agree better than independent samples should, by that statistic. It is counted
  as a failure, as the frozen rule says, like the single-statistic misses of the float32 study ([below](#float32)).
  float64, the validated configuration, and float32 against stock pass at every point.
- **Secondary:** within its tolerance at eight points; at `mb_pi0_timing` stock unweighted is 1.26 % above the port
  (float32 1.23 %), the running-pMax bias of the 16 split parts (each 31,250 events from its own burn-in), seen at
  other split references (above). Not a pass criterion.
- **Spot check of the stock runs:** stock wrote the offset parent, V and DM at (1, 0, 100) for `x-offset 1.6`,
  `z-offset 100.9`, as the port reads them, and opened the parameter files.
- **V0:** the Sanford-Wang densities with a parameter map (`sanfordwang_params`: c3, d3, c6, e2 and
  `maximum_pi_momentum` set through stock's own `set_fit_parameters`), pi+/pi- and K0. CI builds the harness and
  checks them. `max_meson_momentum` and the offsets change no function, and stock's timing factor is in `main.cpp`
  (not in the library), so they are checked by unit tests against stock's expressions.

### NCE_nucleon

`signal_channel NCE_nucleon` (incoherent, kinetic mixing: `Nucleon_Scatter` with BdNMC_LANL's `DMNscattering`
cross sections and BBA-03 form factors). The port reproduces stock's setup-time tables (the DM-energy grid by
repeated addition, the double-exponential integrals at precision 1e-3, the maxima by `mnbrak` and `golden`), its
linear interpolation spaced evenly over [E_min, `max_dm_energy`] whatever the grid's real step (a stretch of 1.07 %
at 8.9 GeV and 0.08 % at 120 GeV with the default 0.1 GeV, 5.1 % at the coarse point), the proton/neutron choice by
their cross-section share, the drop of a DM whose chosen nucleon has an empty final-energy window (after its accept,
as stock), and the clipped rejection for the final DM energy. `gpu/validation/v_config_nucleon.json` (written by
`phase0/make_nucleon_cards.py --freeze` after a rate probe, before the first comparison): criteria copied
unchanged from `v_config.json`; the V2 recoil variables (`E_e`, `theta_e`, ...) are the nucleon's.

| Point | From | Nucleon kinetic energy |
|---|---|---|
| `mb_pi0_nucleon` (m_chi 5, 20 MeV), `mb_brem_nucleon` | `mb_pi0_m005`, `mb_pi0_m020`, `mb_brem_m005` | 0.035-0.9 GeV |
| `he_pi0_nucleon_cuboid` (5, 45 MeV), `he_brem_nucleon_cuboid`, `he_list_nucleon_cuboid` | the `he` cards | 0.035-2 GeV |
| `mb_pi0_nucleon_coarse` | `mb_pi0_m005`, `dm_energy_resolution 0.3`, `max_dm_energy 6` | 0.035-0.9 GeV |

- **Port runs:** 2e9 trials per `mb_pi0` point, 8e7 per other point (`V_SET=nucleon`), float64 and float32, on G2.
- **References:** 5e5 events per point in 4 or 8 parts and 8 weighted replicas per point, on C1 (108 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `d692533` | 1.52 / +0.09 / 0.64 | 0.30 / 0.003 / 2.11 | **pass** |
| float32 | G2 | `d692533` | 1.87 / +0.17 / 0.57 | 0.71 / 0.00097 / 2.29 | **pass** |
| float32 against float64 | G2 | `d692533` | 0.75 / +0.00 / 0.97 | 0.19 / 0.00036 / 3.21 | V1 passes; V2 **fails** (one tail pull above 3) |

- **Per point (float64):** port / stock weighted - 1 within -0.16 % and +0.14 %, the coarse point +0.03 % (so the
  5 % stretch is reproduced). float32 within -0.21 % and +0.12 %.
- **V2 against stock:** no histogram failed closed; float64 1 of 112 p-values below 0.05 (5.6 expected), float32 4.
- **float32 against float64:** the failure is the high-energy nucleon tail (`E_e`) at `mb_pi0_nucleon_m020`: 1.027 %
  of the float32 weight above the float64 sample's 99 % point, pull 3.21 (limit 3). Against stock the two precisions
  are -1.03 (float64) and +0.47 (float32) there; the direct comparison, with only the port's (larger) samples, puts
  them 3.2 sigma apart. Among the 16 tail tests one value this large comes up by chance about 2 % of the time. It is
  counted as a failure, as the frozen rule says; float64 and float32 against stock pass everywhere.
- **Secondary:** within its tolerance at every point (stock unweighted within 0.23 % of the port's weighted `se`).
- **Stock's events:** the recoil line is `proton` or `neutron` (`extract_stock.py` reads both); a 120 GeV part had
  92 % protons, as the carbon and hydrogen of these cards give.
- **V0:** the four form factors on a q^2 grid across the fits' breaks at 6 and 10 GeV^2; dsigma/dE_f for proton and
  neutron, Efmin and Ef_to_N_Theta on an (E, E_f) grid at three masses; and 104 whole table points built with stock's
  own `DoubleExponential_adapt`, `mnbrak` and `golden` (two kinetic windows, two masses), within 1e-9 (CI, 16 tests).

### Coherent NCE_nucleon

`signal_channel NCE_nucleon` with `coherent true` (`Nucleon_Scatter::generate_coherent_cross_sections`): one table
per material with `dsigmadEdmP_coherent` (Z^2 F(q)^2 times the point-nucleus cross section, the nucleus mass
(A - Z) m_n + Z m_p), the card's material mass for the final-energy window and the recoil, and stock's cumulative
material choice by sigma_i n_i. `gpu/validation/v_config_coherent.json` (written by `phase0/make_coherent_cards.py
--freeze` after a rate probe, before the first comparison): criteria copied unchanged from `v_config.json`. The
nucleus's kinetic energy window is [1e-5, 0.01] GeV (coherent recoils are small).

| Points | From | Targets |
|---|---|---|
| `mb_pi0_coherent` (m_chi 5, 20 MeV), `mb_brem_coherent`, `mb_pi0_coherent_coarse` (0.3 GeV table to 6 GeV) | the `mb` cards | carbon + hydrogen |
| `he_pi0_coherent_cuboid`, `he_brem_coherent_cuboid` | the `he` cards | carbon + hydrogen |
| `he_pi0_coherent_argon_cuboid` | `he_pi0_cuboid_m005` | argon only (A 40, Z 18) |

- **Port runs:** 2e9 trials per `mb_pi0` point, 8e7 per other point (`V_SET=coherent`), on G2. **References:** 5e5
  events per point in 4 or 8 parts and 8 weighted replicas, on C1 (96 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `aaa5909` | 1.74 / +0.13 / 0.46 | 0.42 / 0.01 / 1.55 | **pass** |
| float32, first attempt | G2 | `aaa5909` | 2.15 / +0.36 / 0.23 | 0.05 / 2.4e-181 / 1.50 | **fail**: `E_e` at every point, argon angles NaN |
| float32 | G2 | `a0c0caa` | 2.15 / +0.36 / 0.23 | 0.57 / 0.035 / 1.56 | **pass** |
| float32 against float64 | G2 | `a0c0caa` | 1.17 / +0.31 / 0.77 | 0.25 / 0.0046 / 1.56 | **pass** |

- **The float32 first attempt** failed V2 on the recoil energy at all seven points (p down to 2.4e-181), with
  non-finite angles at the argon point; its rates passed. A coherent recoil has T of 1e-5 to 0.01 GeV on a nucleus of
  11 to 37 GeV, and float32 lost it three ways: the stored energy M + T resolves ~1e-6 GeV (4e-6 for argon), the
  sampled E_f next to E keeps T only to ~1e-6 GeV, and sqrt((E + M - E_f)^2 - M^2) cancels (negative for argon:
  NaN). The per-bin view (`v2_bins.py`) showed carbon's bins one or two float32 steps wide, pulls alternating -8.8,
  +12.2, -8.3.
- **The fix** (`a0c0caa`, chosen by the user over refusing float32 for coherent mode): float32 samples in T (window,
  cross sections, angle (E + M) sqrt(T) / (p sqrt(T + 2M)) and momentum sqrt(T (T + 2M)) without E - E_f); float64
  keeps stock's forms, so its run was kept. Output and V2 rebuild a nucleon or nucleus energy from its momentum in
  float64 (`output.recoil_energy`), for the port and for stock's sample (its masses from the recoil line's name):
  a change to the comparison code made after the failure, which leaves electron sets and the float64 result as
  they were (the float64 statistics above are identical with it). Only float32 was rerun; the criteria are unchanged.
- **Per point:** port / stock weighted - 1 within -0.18 % and +0.15 % (float64), -0.23 % and +0.11 % (float32).
- **V2:** float64 8 of 98 p-values below 0.05 (4.9 expected), none below 0.01; float32 4 and none; float32 against
  float64 11 and 2.
- **Secondary:** within its tolerance at every point (stock unweighted within 0.35 % of the port's weighted `se`).
- **The form factor in float32** (changed after validation, 2026-12-03): 3 j1(x) / x cancels at small x = q R in
  float32, and with T_lo = 0 (stock's default `min_scatter_energy`) it gives F up to 3 at the window's low end (for
  under 1e-4 of a uniform-T draw). float32's T path now uses its series below x = 0.3
  (`nucleon.coherent_form_factor_f32`, as Inelastic_Dark_Matter's float32 sampler), within 4e-6 of float64
  everywhere and never above 1. On the V sets' windows (T >= 1e-5 GeV) the old form was within 2.5e-4 of float64
  (hydrogen; 6e-6 carbon, 1e-6 argon) and the T law's integral moves by at most 6e-8
  (`validation/diagnose_coherent_ff_f32.py`), so the coherent and baryonic float32 V sets were not rerun. float64
  is unchanged.
- **V0:** `CoherentFormFactor` for A = 1, 12, 16, 40, `dsigmadEdmP_coherent` for carbon and hydrogen, and 104 table
  points built with stock's functions and the card's material masses (CI, 17 tests).

### NCE_nucleon_baryonic

`signal_channel NCE_nucleon_baryonic`: the `NCE_nucleon` machinery (tables, interpolation, recoil, coherent switch,
float32 T forms) with `DMNscattering_Baryonic`'s three cross sections. A vector coupled to baryon number, with quark
couplings g_u = sqrt(4 pi alpha_D) / 3 - 2 kappa sqrt(4 pi alpha) / 3 and g_d = sqrt(4 pi alpha_D) / 3 + kappa sqrt(4 pi
alpha) / 3, the BBA-03 form factors in isovector and isoscalar combinations (strange terms zero, as stock) and the
prefactor alpha_D; coherent, A^2 F(q)^2 times the point-nucleus cross section with alpha_D^2 and no kappa. Production
is unchanged (kinetic mixing). `gpu/validation/v_config_baryonic_ad1e3.json` (written by `phase0/make_baryonic_cards.py
--freeze` after a rate probe, before the first comparison): criteria copied unchanged from `v_config.json`.

| Points | From | Signal |
|---|---|---|
| `mb_pi0_baryonic` (m_chi 5, 20 MeV) | the `mb` cards (Sanford-Wang, sphere) | incoherent, T in [0.035, 0.9] GeV |
| `he_pi0_baryonic_cuboid`, `he_brem_baryonic_cuboid` | the `he` cards (bmpt, brem; cuboid) | incoherent, T in [0.035, 2] GeV |
| `mb_pi0_baryonic_coherent` | `mb_pi0_m005` | coherent, carbon + hydrogen, T in [1e-5, 0.01] GeV |
| `he_pi0_baryonic_coherent_argon_cuboid` | `he_pi0_cuboid_m005` | coherent, argon only |

- **alpha_D 1e-3** on every point. The baryonic cross sections go as alpha_D^2 with no kappa^2, so the base cards' 0.1
  gives scattering probabilities of 0.14 (incoherent) to 54 (coherent argon) per detector crossing; at 1e-3 they are
  1.4e-5 to 5.4e-3.
- **A first freeze at alpha_D 1e-6** (`v_config_baryonic.json`, kept as frozen; its cards are replaced and
  `V_SET=baryonic` refuses) was never compared. At 1e-6 the V is so narrow that the pi0 -> gamma chi chi branching
  integral (`DoubleExponential_adapt` over s) does not converge: stock warns on stderr and goes on with a branching
  ratio 0.7 % high at m_chi 5 MeV and 10 % low at 20 MeV, and the port refuses the card. The integral converges for
  alpha_D >= 1e-5 (`gpu/validation/branching_convergence.py`; in about a second at 1e-3). The set was refrozen at 1e-3
  with new seeds; the run sizes and the criteria are unchanged.
- **Port runs:** 2e9 trials per `mb_pi0` point, 8e7 per other point (`V_SET=baryonic_ad1e3`), on G2.
  **References:** 5e5 events per point in 4 or 8 parts and 8 weighted replicas, on C1 (84 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `9bdb9e2` | 1.30 / +0.25 / 0.53 | 0.71 / 0.014 / 1.40 | **pass** |
| float32 | G2 | `9bdb9e2` | 2.20 / +0.65 / 0.27 | 0.62 / 0.0092 / 1.89 | **pass** |
| float32 against float64 | G2 | `9bdb9e2` | 1.67 / +0.54 / 0.68 | 0.93 / 0.018 / 2.45 | **pass** |

- **At the first attempt** at alpha_D 1e-3, both precisions.
- **Per point:** port / stock weighted - 1 within -0.06 % and +0.10 % (float64), -0.02 % and +0.23 % (float32).
- **V2:** float64 3 of 84 p-values below 0.05 (4.2 expected), none below 0.01; float32 6 and 1; float32 against
  float64 2 and none.
- **Secondary:** within its tolerance at every point (stock unweighted within 0.43 % of the port's weighted `se`).
- **V0:** the proton, neutron and coherent (carbon) baryonic cross sections on an (E, E_f) grid at two masses (858
  values) and 156 table points built with stock's integrator and minimizer (CI).

### Pion_Inelastic

`signal_channel Pion_Inelastic`, `Pion_Inelastic_Charged` and `Inelastic_Delta_to_Gamma` (stock
`src/Pion_Inelastic.cpp`): chi N -> chi Delta(1232) off protons and neutrons, then Delta -> N pi, with kinetic-mixing
production. Stock builds, per DM energy, the integrated cross section over the Delta's lab energy window and its
maximum (the magnetic-dipole form factor G_M from `data/delta_production_form_factor.dat`), picks the nucleon by
sigma n, draws the Delta energy by rejection, the Delta's angle from its energy, and decays it isotropically. The
card's `min_scatter_energy`/`max_scatter_energy` and angle limits act on the pion. `gpu/validation/v_config_pioninel.json`
(written by `phase0/make_pion_inelastic_cards.py --freeze` after a rate probe, before the first comparison): criteria
copied unchanged from `v_config.json`; the V2 recoil variables are the pion's.

| Points | From | Signal |
|---|---|---|
| `mb_pi0_pioninel` (m_chi 5, 20 MeV) | the `mb` cards (Sanford-Wang, sphere) | `Pion_Inelastic`, pion T in (0.035, 0.9) GeV |
| `he_pi0_pioninel_cuboid`, `he_brem_pioninel_cuboid` | the `he` cards (bmpt, brem; cuboid) | `Pion_Inelastic`, pion T above 0.035 GeV |
| `mb_pi0_pioninel_charged`, `he_pi0_pioninel_charged_cuboid` | `mb_pi0_m005`, `he_pi0_cuboid_m005` | `Pion_Inelastic_Charged` |
| `mb_pi0_deltagamma` | `mb_pi0_m005` | `Inelastic_Delta_to_Gamma` |

- **Stock behaviours kept:** `Inelastic_Delta_to_Gamma` sets the photon final state and the constructor's
  `if (final_state == 2) ... else` then overwrites it with the pi0 one, so it is the same signal as `Pion_Inelastic`
  (the probe gave identical rates); `Er_to_theta` uses the neutron mass in two terms whatever the nucleon; the table's
  first value, computed at E_min + dE, sits at E_min (shifted one step and stretched, as `NCE_nucleon`'s stretch);
  the cuts act on the pion after the accept.
- **The rejection's bar** is max(dsigma(ER_min), the interpolated maximum). With the shifted table it stays at the
  maximum one step up while the proton's window closes at its threshold (E_min): acceptance down to ~1e-7 a hair
  above it. At 120 GeV the window is up to ~E wide while dsigma is peaked at low Q^2 and 0 above the form factor's
  last Q^2 (30 GeV^2): acceptance ~4e-4 per proposal. Stock's loop has no limit and runs only for accepted DM; the
  port samples every hit, so it proposes only up to the Q^2 = 30 GeV^2 edge (dsigma is exactly 0 above it), draws 8
  proposals per row and round, and gives rows still waiting after 10,000 rounds a second stage of 4096 proposals
  per round, each row taking its first accepted proposal: the same law as stock's (a unit test compares the sampled
  ER with stock's law at 60 GeV). Found by the rate probe, before the freeze (`gpu/validation/diagnose_pion_recoil.py`).
- **Table accuracy:** stock's double-exponential rule at precision 1e-4 is within 5e-6 to 1.8e-4 of an adaptive
  integration split at G_M's interpolation nodes (`gpu/validation/pion_table_accuracy.py`); the port reproduces it.
- **Port runs:** 2e9 trials per `mb` point, 8e7 per `he` point (`V_SET=pioninel`), on G2. **References:** 5e5 events
  per point in 4 or 16 parts and 8 weighted replicas, on C1 (132 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `2911b71` | 1.88 / -0.04 / 0.19 | 0.22 / 0.001 / 2.14 | **pass** |
| float32 | G2 | `2911b71` | 1.87 / -0.24 / 0.34 | 0.92 / 0.0045 / 2.19 | **pass** |
| float32 against float64 | G2 | `2911b71` | 1.94 / +0.03 / 0.14 | 0.12 / 0.0037 / 2.55 | **pass** |

- **At the first attempt,** both precisions.
- **Per point:** port / stock weighted - 1 within -0.26 % and +0.17 % (float64), -0.14 % and +0.23 % (float32).
- **V2:** float64 6 of 98 p-values below 0.05 (4.9 expected) and 3 below 0.01 (1.0 expected; 3 or more has a chance of
  about 8 %), on three points and three variables (`theta_e` in the lowest `E_e` quantile at `he_pi0`, `theta_e` in
  the highest at `he_brem`, `E_e` at `mb_pi0_charged`); float32 6 and 2; float32 against float64 7 and 1.
- **Secondary:** within its tolerance at every point (stock unweighted within 0.85 % of the port's weighted `se`).
- **V0:** the Delta's energy limits and angle, G_M, dsigma/dER on proton and neutron at both branchings (1144
  values), the threshold E_min, and the interpolated tables against stock's `Linear_Interpolation` (CI).

### Inelastic_Nucleon_Scattering

`signal_channel Inelastic_Nucleon_Scattering` and `Inelastic_Nucleon_Scattering_Baryonic` (stock
`src/Inelastic_Nucleon_Scatter.cpp`): per-energy proton and neutron cross sections read from the card's
`scatter_dist_filename` (femtobarn, made at the epsilon and alpha_D in the file's first two numbers), scaled to the
card's couplings ((kappa / epsilon_file)^2 alpha_D / alpha_D_file, baryonic (alpha_D / alpha_D_file)^2), interpolated
by `Linear_Interpolation` (values spread evenly between the first and the last energy: a file with uneven energies is
stretched) and turned into the probability L (sigma_p n_p + sigma_n n_n). No final state is simulated, and stock
refuses `output_mode comprehensive` for these channels: there are no stock events, so **V2 does not apply** and the
comparison is the rate (V1, and the secondary). `gpu/validation/v_config_inelnuc.json` (written by
`phase0/make_inelastic_nucleon_cards.py --freeze` after a rate probe, before the first comparison): V1 copied
unchanged from `v_config.json`, V2 null; `compare_v.py` and `compare_precision.py` skip V2 for a null V2.

- **Tables:** stock ships none, so `phase0/make_inelastic_tables.py` writes two synthetic ones (a smooth made-up
  shape at epsilon 1e-3, alpha_D 0.5): energies every 0.5 GeV from 0.5 to 150 GeV, and 60 log-spaced energies over
  the same range (stretched by stock's interpolation: at 8.9 GeV its rate is 0.4 % of the even table's). Port and
  stock read the same file; what is validated is how they read, scale and interpolate it, not any physical cross
  section.

| Points | From | Table |
|---|---|---|
| `mb_pi0_inelnuc` (m_chi 5, 20 MeV) | the `mb` cards (Sanford-Wang, sphere) | even |
| `he_pi0_inelnuc_cuboid`, `he_brem_inelnuc_cuboid` | the `he` cards (bmpt, brem; cuboid) | even |
| `he_pi0_inelnuc_baryonic_cuboid` | `he_pi0_cuboid_m005` | even, `Inelastic_Nucleon_Scattering_Baryonic` |
| `mb_pi0_inelnuc_uneven` | `mb_pi0_m005` | log-spaced |

- **Port runs:** 2e9 trials per `mb` point, 8e7 per `he` point (`V_SET=inelnuc`), on G2. **References:** 1e5 events
  per point in 4 to 32 parts (no V2, so fewer than the 5e5 of the other sets) and 8 weighted replicas, on C1 (108
  runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2 | Result |
|---|---|---|---|---|---|
| float64 | G2 | `9015094` | 1.49 / +0.59 / 0.44 | n/a | **pass** |
| float32 | G2 | `9015094` | 1.50 / +0.42 / 0.75 | n/a | **pass** |
| float32 against float64 | G2 | `9015094` | 1.56 / -0.23 / 0.47 | n/a | **pass** |

- **At the first attempt,** both precisions.
- **Per point:** port / stock weighted - 1 within -0.13 % and +0.26 % (float64), -0.07 % and +0.26 % (float32).
- **Secondary outside its tolerance at 5 of 6 points:** stock's unweighted rate is 2.2 % to 3.3 % above its own
  weighted rate at the even-table pi0 points and 9.0 % at the log-spaced one; at the brem point it agrees (+0.2 %).
  This is stock's running pMax: an unweighted stock run accepts DM against the largest probability seen so far,
  starting from a 1000-event burn-in, so until pMax reaches its final value too many DM are accepted and the rate,
  computed with the final pMax, comes out high. Here the burn-in ends far below the final pMax (on average over the
  parts: 0.61 of it at the log-spaced point, 0.77 to 0.88 at the even-table pi0 points, 0.997 at brem), and the
  excess follows it. The port's own unweighted rate (a fixed pMax from pass 1) agrees with its weighted rate within
  0.12 % at every point. The secondary is reported, not a pass criterion.
- **V0:** the tables read, scaled and interpolated by stock's `Inelastic_Nucleon_Scatter` for both channels and both
  tables, inside and outside their energy range (CI).

### Pseudoscalar_Mediator

`model Pseudoscalar_Mediator` (stock `src/Pseudoscalar.cpp`): a pseudoscalar a coupled to quarks (`g_quark`), to
electrons (`g_pseudoscalar_electron`) and to DM (`g_chi`). It is made by proton bremsstrahlung (`production_channel
Proton_Bremsstrahlung`, through stock's generic `Proton_Brem` with `brem_split_pseudoscalar`; stock's Drell-Yan is
commented out), decays a -> chi chi, and the DM scatter off electrons (`signal_channel NCE_electron`, stock's
`Elastic_Scatter` with the pseudoscalar's cross sections). Unlike the Dark_Photon brem, both DM of a decay are tested
against the detector.

- **The stock reference is patched.** In `bf45d75` the brem rate is NaN ([above](#stock-behaviours-that-matter-for-the-comparison)).
  The references come from a build of branch `stock-sppm-fix` (`a3c1611`): `bf45d75` plus one line in the
  `Proton_Brem` constructor, `sppM = pow(2*MASS_PROTON+Mpp,2)`, the value `set_fit_parameters` would set. A
  Dark_Photon card gives byte-identical events with and without the line. The port uses the same value. None of the
  84 reference runs' logs contains a NaN.
- **What the port accepts:** `production_distribution` `proton_beam`, `proton_brem` or `proton_brem_baryonic` (the
  points use `proton_beam`; a card without one raises), stock parent sampler only; a mediator lighter than 2 m_chi (stock: a -> two
  neutrinos, which then scatter) is refused.
- **Frozen config** `gpu/validation/v_config_pseudoscalar.json` (`phase0/make_pseudoscalar_cards.py --freeze`, after a
  rate probe, before the first comparison): V1 and V2 copied unchanged from `v_config.json`. All points have
  g_chi = 1, g_quark = g_e = 1e-3 and stock's default brem window z in [0.1, 0.9], pT <= 1 GeV unless listed.

| Point | Beam, detector | Differs by |
|---|---|---|
| `he_ps_brem_cuboid_m005` | 120 GeV, cuboid | m_a 0.1 GeV, m_chi 5 MeV |
| `he_ps_brem_cuboid_m020` | 120 GeV, cuboid | m_a 0.3 GeV, m_chi 20 MeV |
| `mb_ps_brem_m005` | 8.9 GeV, sphere | m_a 0.1 GeV, m_chi 5 MeV, E_e <= 0.9 GeV |
| `he_ps_brem_window_cuboid_m005` | 120 GeV, cuboid | brem window z in [0.3, 0.7], pT in [0.1, 0.5] GeV |
| `he_ps_brem_cut_cuboid_m005` | 120 GeV, cuboid | electron window E_e in [0.5, 5] GeV, angle < 0.05 |
| `he_ps_brem_heavy_cuboid_m100` | 120 GeV, cuboid | m_a 1 GeV, m_chi 100 MeV |

- **Port runs:** 8e7 trials per 120 GeV point and 8e8 at 8.9 GeV, on G2. **References:** 5e5 unweighted events per
  point in 4 to 16 parts and 8 weighted replicas, on C1 (84 runs, the patched build).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `0ba5ce6` | 2.12 / +0.12 / 0.35 | 0.48 / 0.0067 / 1.82 | **pass** |
| float32 | G2 | `0ba5ce6` | 7.16 / +0.09 / 0.00 | 0.21 / 0.00038 / 4.46 | **fail** |
| float32 against float64 | G2 | `0ba5ce6` | 6.85 / +0.31 / 0.00 | 0.00 / 2.1e-16 / 10.9 | **fail** |
| float32 | G2 | `197b726` | 2.42 / +0.08 / 0.04 | 0.78 / 0.0024 / 2.32 | **pass** |
| float32 against float64 | G2 | `197b726` | 1.51 / -0.07 / 0.34 | 0.80 / 0.0018 / 1.66 | **pass** |

- **float64, at the first attempt.** Port / stock weighted - 1 within -0.05 % and +0.10 % at every point; the
  secondary (stock's unweighted rate) within -0.57 % and +0.19 %.
- **float32 failed first,** by +0.39 % (pull +5.35) at the 1 GeV mediator and -0.23 % (pull -7.16) at m_a 0.3 GeV,
  and in the electron's energy and angle against float64. Three float32 losses
  (`validation/float32_electron_terms.py`, float32 against float64 of the same functions):
  - **E2fMax** (the electron's maximum energy): stock's denominator (E + m_e)^2 - (E^2 - m_chi^2) cos^2 cancels at
    cos = 1, ~1 % off at 100 GeV;
  - **sigma_tot:** stock's antiderivative difference cancels to third order when m_a^2 >> 2 m_e E_e (7 % off for the
    1 GeV mediator);
  - **the electron's angle:** acos of a number near 1, 100 % off near the window top.

  Each has an exact form without the cancellation ([below](#electron-kinematics-in-float32)); float64 keeps stock's
  forms. After them (`197b726`) float32 passes against stock and against float64, within -0.07 % and +0.11 % of
  stock per point.
- **V0:** the pseudoscalar's cross sections (dsigma, sigma_Ef, the window ends), the brem rate (stock's Simpson
  rule) and d2N, from a card read by stock's `Pseudoscalar` with `sppM` set on the harness's own `Proton_Brem`
  (CI).

### Dark_Scalar

`model Dark_Scalar` (stock `src/Scalar_Mediator.cpp`): a scalar S mixing with the Higgs, with couplings `epsilon_l`
(leptons), `epsilon_q` (quarks) and `epsilon_W` (W loop in S -> gamma gamma; defaults to `epsilon_q`). It is made by
proton bremsstrahlung (`production_channel proton_brem`, stock's `Generic_Bremsstrahlung` with the scalar's
splitting function times a fit of the pp cross section at the reduced energy), and the signal is its decay inside the
detector (`signal_channel Scalar_Signal_Decay`, stock's `SignalDecay_2`): the scalar is the candidate, accepted with
the probability that it decays between its detector entry and exit times the summed lepton branching ratio, and the
event carries the two leptons from the decay vertex.

- **What the port accepts:** `production_distribution` `proton_beam`, `proton_brem` or `proton_brem_baryonic`, the
  window keys `zmin`, `zmax`, `ptmin`, `ptmax`, stock parent sampler only; `min_scatter_energy` is the scalar's total
  energy (`max_scatter_energy` and the angle cuts are read but `SignalDecay_2` does not use them). Refused: m_S <=
  2 m_e, the envelope sampler, position offsets and timing cuts.
- **Behaviours kept from stock:** the mu mu branching ratio ([above](#stock-behaviours-that-matter-for-the-comparison));
  the rate's adaptive Simpson cubature (100 x 100, doubled until the change is below 1 %) divided by the pp cross
  section at the beam energy taken as kinetic (s = 2 m_p (E + 2 m_p)), while the brem uses it as total; the brem's
  running bar starts at 0 when `ptmin` is 0; each lepton is written only if its path in the detector is > 0 (always:
  it starts inside).
- **float32:** the decay probability exp(-t1/tau) - exp(-t2/tau) cancels for a long lifetime (the m_S 0.15 GeV point
  has tau ~ 1e-5 s, so t/tau ~ 1e-7), and the decay time's inverse CDF with it. float32 uses exp(-t1/tau) (-expm1(-(t2 -
  t1)/tau)) and t1 - tau log1p(u expm1(-(t2 - t1)/tau)); float64 keeps stock's forms for the probability.
- **Frozen config** `gpu/validation/v_config_scalar.json` (`phase0/make_scalar_cards.py --freeze`, after the rate
  probe, before the first comparison): V1 copied from `v_config.json`; V2 with the first lepton as `E_e`, `theta_e`,
  the scalar as `E_chi`, `theta_chi`, the decay vertex, the second lepton's energy `E_l2` and the opening angle (the
  parent variables would repeat the scalar and are dropped), plus the mu mu share as a pull (|pull| <= 3). All points
  have epsilon_l = epsilon_q = 1e-4 and stock's default brem window z in [0.1, 0.9], pT <= 1 GeV unless listed.

| Point | Beam, detector | Differs by |
|---|---|---|
| `he_scalar_brem_cuboid_m030` | 120 GeV, cuboid | m_S 0.3 GeV (e e and mu mu) |
| `he_scalar_brem_cuboid_m015` | 120 GeV, cuboid | m_S 0.15 GeV, epsilon_l 1e-3 (e e only, long lifetime) |
| `he_scalar_brem_heavy_cuboid_m100` | 120 GeV, cuboid | m_S 1 GeV (decay length tens to hundreds of metres) |
| `mb_scalar_brem_m030` | 8.9 GeV, sphere | m_S 0.3 GeV |
| `he_scalar_brem_window_cuboid_m030` | 120 GeV, cuboid | brem window z in [0.3, 0.7], pT in [0.1, 0.5] GeV |
| `he_scalar_brem_cut_cuboid_m030` | 120 GeV, cuboid | `min_scatter_energy` 20 GeV (with the unused `max_scatter_energy` 50, `max_scatter_angle` 0.001) |

- **Port runs:** 4e8 trials per 120 GeV point and 8e8 at 8.9 GeV, on G2 (the whole set in 610 s in float64, 511 s
  in float32). **References:** 5e5 unweighted events per point in 4 or 8 parts and 8 weighted replicas, on C1 (stock
  `bf45d75`, 82 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `f16abb3` | 2.22 / +0.34 / 0.21 | 0.30 / 0.012 / 1.59 | **pass** |
| float32 | G2 | `f16abb3` | 1.29 / -0.22 / 0.84 | 0.59 / 0.014 / 1.64 | **pass** |
| float32 against float64 | G2 | `f16abb3` | 2.08 / -0.58 / 0.094 | 0.80 / 0.018 / 2.12 | **pass** |

- **float64:** port / stock weighted - 1 within -0.02 % and +0.02 % at the 120 GeV points and +0.16 % (pull +2.22)
  at 8.9 GeV; the secondary (stock's unweighted rate) within -0.18 % and +0.33 %. The mu mu share agrees with stock
  within 1.6 sigma (0.4992 to 0.5003 in stock, 0.5000 to 0.5003 in the port).
- **float32:** within -0.03 % and +0.02 % of stock per point, and within -0.14 % and +0.02 % of float64 (largest
  pulls -2.08 at m_S 0.15 GeV and -2.02 at 8.9 GeV). Analysis by `validation/compare_v.py` and
  `validation/compare_precision.py` at `08c486e`.
- **V0:** the widths (e e, mu mu, gamma gamma with its loop form factor) on a mass grid, the pp cross-section fit, the
  brem density d2N on a 9 x 9 grid, the rate over two windows and the decay probability, from stock's
  `Scalar_Mediator` and `Generic_Bremsstrahlung` (CI).

### Inelastic_Dark_Matter

`model Inelastic_Dark_Matter` (stock `src/Inelastic_Dark_Matter.cpp`): two DM states chi_1 (m_1) and the heavier
chi_2 (m_2) coupled to a dark photon A' (m_A', kinetic mixing `epsilon`, `alpha_D`), which decays to chi_1 chi_2 only.

- **Production**, with stock's generators: `pi0_decay` and `eta_decay` on-shell (meson -> gamma A', A' -> chi_1
  chi_2, both DM tested) or off-shell (meson -> chi_1 chi_2 gamma through the three-body generator; stock tests chi_2
  and the photon, not chi_1), off-shell when the three-body branching ratio exceeds 1.8 times the on-shell one; and
  `V_decay` with `proton_brem` (the Dark_Photon brem, Vnum = rate x POT).
- **Signals:** `NCE_electron` (chi_1 e -> chi_2 e and chi_2 e -> chi_1 e), `NCE_nucleon` off protons and neutrons
  or, with `coherent true`, each material's nucleus (both directions), and `DM2_Signal_Decay` (chi_2 -> l+ l- chi_1
  inside the detector, stock's `SignalDecay_2`).
- **The chi_2 chain:** with an NCE signal and a finite chi_2 lifetime, the produced chi_2 decays in flight (chi_2 ->
  e e chi_1 or mu mu chi_1 by partial width): its detector path ends at the decay point, and the chi_1 it makes is a
  candidate too. A scattered chi_2 decays after the scatter; its products are written when they reach the detector.
- **Behaviours kept from stock:** a chi_2 whose decay products reach the detector is a second candidate (stock
  inserts it into the event twice); the sphere's `END_SET` exit (a particle decaying before its exit has its exit
  set to path parameter 1, so it misses unless its entry is below 1); the off-shell chi_1 not tested; Vnum's
  three-body branching ratio in both modes; `min_scatter_energy` and `max_scatter_energy` on the target recoil's
  total energy, or its kinetic energy with `kinetic_energy_cut true`, and the angle cuts on the recoil.
- **Where the port differs:** the three-body widths are adaptive Gauss-Kronrod integrals (stock: Monte Carlo,
  [above](#stock-behaviours-that-matter-for-the-comparison)); the three-body samplers and the recoil sampler use
  fixed bars where stock's start at 0 and rise (with 1000 burn-in draws); the decay time uses log1p and expm1. The
  recoil sampler draws stock's law min(dsigma / bar, 1) in the momentum transfer t, with proposals ~ 1 / (c - t)^2
  and a bound from a grid uniform in log(c - t) (a grid uniform in the recoil energy missed the peak off nucleons at
  |t| ~ 0.1-1 GeV^2). Stock draws the recoil energy uniformly and accepts about 1e-4 of the draws off nuclei, so its
  brem NCE points cost 187 (nucleons) and 1438 (nuclei) us per trial on a C1 core, against 7.5-28 us at the other
  points.
- **What the port accepts:** `pi0_decay` with `pi0_sanfordwang` or `bmpt`, `eta_decay` with `k0_sanfordwang` or
  `bpmt_k0`, `V_decay` with `proton_brem`, stock parent sampler only. Refused: the envelope sampler, position offsets
  and timing cuts, `DM2_Signal_Decay` with m_2 <= m_1 + 2 m_e (stock fails there too), brem with m_A' < m_1 + m_2
  (stock throws), coherent scattering without a material. A closed meson channel (m_1 + m_2 > the meson mass) is left
  out, as stock gives it Vnum 0.
- **float32:** in float32 the target recoil's total energy cannot hold its kinetic energy (off a carbon nucleus, T ~
  1e-5 GeV on 11 GeV). float32 samples the kinetic energy T = -t / (2 m_target) directly: the window, dsigma (in t =
  -2 m_target T) and the angle (sin^2 from the window's ends, atan2) all in T, and the coherent form factor by its
  series below x = 0.3, where the spherical Bessel form cancels. float64 keeps stock's forms. Also in float32 only:
  the recoil angle from atan2 with sin^2 = s (r_hi - E4)(E4 - r_lo) / (p1^2 p4^2) (acos was on a ~0.3 mrad grid
  forward), and -log1p(-u) decay times.
- **Frozen config** `gpu/validation/v_config_idm.json` (`phase0/make_idm_cards.py --freeze`, after the stock runs
  were sized from the port's rates, before the first comparison): V1 copied from `v_config.json`, but on se / Vnum
  (stock's weighted se divided by its own Vnum, times the port's), with the port's Vnum checked against the mean of
  every stock run's logged V_num (|pull| <= 3, or a relative 1e-6 where the stock runs agree exactly); V2 with the
  target recoil as `E_e`, `theta_e`, the scattered DM as `E_chi`, `theta_chi`, and the parent; for
  `DM2_Signal_Decay` the first lepton as the electron, chi_2 as the DM, the second lepton's energy `E_l2` and the
  opening angle; the chi_2 share of the scattered DM and the second target's share (neutron, or hydrogen of the
  coherent pair) as pulls (|pull| <= 3). All points have epsilon 1e-3, alpha_D 0.1, m_A' 0.1 GeV, m_1 5 MeV, m_2 8
  MeV unless listed; the detector, beam and materials are those of the validated Dark_Photon cards.

| Point | Production, detector | Signal | Differs by |
|---|---|---|---|
| `he_idm_pi0_electron` | 120 GeV BMPT pi0, cuboid | `NCE_electron` | (chi_2 lives far beyond the detector) |
| `he_idm_pi0_chain` | 120 GeV BMPT pi0, cuboid | `NCE_electron` | m_2 30 MeV: chi_2 decays on the way (~100 m), the chain's chi_1 scatters, a scattered chi_2 decays |
| `he_idm_eta_offshell` | 120 GeV BMPT eta, cuboid | `NCE_electron` | m_A' 0.6 GeV, m_1 50, m_2 80 MeV: off-shell eta -> chi_1 chi_2 gamma |
| `he_idm_brem_nucleon` | 120 GeV proton brem, cuboid | `NCE_nucleon` | protons and neutrons |
| `he_idm_brem_coherent` | 120 GeV proton brem, cuboid | `NCE_nucleon`, `coherent true` | the carbon and hydrogen nuclei |
| `he_idm_pi0_dm2decay` | 120 GeV BMPT pi0, cuboid | `DM2_Signal_Decay` | m_2 30 MeV |
| `he_idm_brem_dm2decay` | 120 GeV proton brem, cuboid | `DM2_Signal_Decay` | m_2 30 MeV |
| `mb_idm_pi0_electron` | 8.9 GeV Sanford-Wang pi0, sphere | `NCE_electron` | the sphere's `END_SET` exit |
| `he_idm_pi0_cut` | 120 GeV BMPT pi0, cuboid | `NCE_electron` | `kinetic_energy_cut true`, recoil T in [0.1, 5] GeV, angle in [0.001, 0.05] |

- **Port runs:** 1e8 trials at the brem NCE points, 2e8 at `he_idm_pi0_electron`, 8e8 at 8.9 GeV and 4e8 at the
  others, on G2 (RTX A6000; the set's sampling took 883 s in float64 and 628 s in float32). **References:** 5e5
  unweighted events per point in 4 or 8 parts and 8 weighted replicas (4e8 trials, 8e8 at 8.9 GeV, 4e7 and 1.6e7 at
  the brem NCE points, where stock is slowest), on C1 (stock `bf45d75`, 124 runs).

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64 | G2 | `312a356` | 1.94 / -0.44 / 0.17 | 0.98 / 0.0023 / 1.90 | **pass** |
| float32 | G2 | `f6c2487` | 1.68 / -0.34 / 0.55 | 0.24 / 0.0084 / 1.71 | **pass** |
| float32 against float64 | G2 | `f6c2487` | 1.47 / -0.02 / 0.70 | 0.49 / 0.0005 / 2.13 | **pass** |

- **float64** (run at `312a356`; the float64 code path is the same at `f6c2487`): port / stock weighted - 1 per
  point:

  | Point | port / stock - 1 | pull | against stock unweighted | Vnum: port / stock mean - 1 |
  |---|---|---|---|---|
  | `he_idm_pi0_electron` | +0.040 % | +0.63 | -0.56 % | +2.2e-3 (pull +1.55) |
  | `he_idm_pi0_chain` | -0.050 % | -0.76 | -0.79 % | +2.0e-3 (+1.03) |
  | `he_idm_eta_offshell` | -0.021 % | -0.20 | -2.04 % | -7.6e-5 (-0.26) |
  | `he_idm_brem_nucleon` | -0.082 % | -1.69 | -0.15 % | -1.7e-6 (stock runs identical) |
  | `he_idm_brem_coherent` | -0.068 % | -1.08 | +0.09 % | -1.7e-6 (identical) |
  | `he_idm_pi0_dm2decay` | +0.008 % | +0.05 | -0.44 % | +4.1e-4 (+0.33) |
  | `he_idm_brem_dm2decay` | +0.161 % | +1.94 | -0.09 % | -1.7e-6 (identical) |
  | `mb_idm_pi0_electron` | -0.162 % | -1.45 | -0.47 % | -5.4e-4 (-0.48) |
  | `he_idm_pi0_cut` | -0.059 % | -1.39 | -0.10 % | -3.4e-3 (-1.96) |

  The chi_2 shares (0.016 at the chain point, 0.50 to 0.99 elsewhere) and the second-target shares (neutrons 0.0038
  at the nucleon point, hydrogen 0.228 at the coherent point) agree with stock within 0.82 sigma. Stock's
  brem rate is identical in every run and the port's differs from it by -1.7e-6, which the 6-digit print cannot
  resolve.
- **float32:** within -0.106 % and +0.127 % of stock per point (largest pulls -1.68 at the coherent point and +1.53
  at `he_idm_brem_dm2decay`), and within -0.09 % and +0.12 % of float64 (largest pull +1.47 at the cut point). The
  shares agree with stock within 1.33 sigma.
- **Deviations from the frozen config**, all decided after the first comparison and recorded here:
  - **Vnum at the brem points:** the frozen rule's relative 1e-6 (for stock runs that agree exactly) is finer than
    stock's 6-digit V_num print; the check passes when the difference is within max(1e-6, half a unit in the
    printed sixth digit) (`compare_v.py`, `f6c2487`). The three brem points differ by 1.7e-6 and 1.8e-6.
  - **`he_idm_pi0_dm2decay`:** 6 weighted replicas, not 8: two ended with stock's `SignalDecay_2` abort
    ([above](#stock-behaviours-that-matter-for-the-comparison)) and are dropped (`compare_v.py`, `74453f5`).
  - **Secondary at `he_idm_eta_offshell`:** the port is 2.04 % below stock's unweighted rate, outside the
    secondary's max(1 %, 2 sigma); stock's unweighted rate is itself 2.1 % above its own weighted rate (the running
    pMax, [above](#stock-behaviours-that-matter-for-the-comparison)), and the port agrees with the weighted rate
    (-0.02 %). The secondary is not a pass criterion.
- **float32 history:** the first float32 run failed V1 at `he_idm_brem_coherent` (pull -1291) with non-finite
  recoil angles at both brem NCE points: the recoil's total energy held its kinetic energy in a few ulp. The kinetic
  energy sampler then failed the bar on the coherent point (449 proposals over it in a unit test), from the Bessel
  form factor's cancellation in float32; its series fixed it. Both rewrites are float32 only.
  Analysis by `validation/compare_v.py` and `validation/compare_precision.py` at `f6c2487`.
- **V0:** Gamma(A' -> chi_1 chi_2), the visible width and BR(pi0 -> gamma A') on a mass grid, the R ratio, the meson
  and chi_2 -> l l chi_1 amplitudes and `d_decay_width_2` on a grid, the three-body widths (by stock's deterministic
  `SimpsonCubature`, as stock's Monte Carlo widths cannot be compared value by value), and `Two_to_Two_Scatter`'s
  recoil window, t, angle and the electron, nucleon and coherent dsigma in both directions, from stock's
  `Inelastic_Dark_Matter` with its masses set directly (CI).

### Axion_Dark_Photon

`model Axion_Dark_Photon` (stock `src/Axion_Dark_Photon.cpp`): an axion a (m_a) and a dark photon A' (m_A')
coupled through the a gamma A' vertex `gagpg`; A' -> gamma a is the A' width.

- **Production**, with stock's generators: `pi0_decay` and `eta_decay` (meson -> gamma a A', stock's three-body
  generator; the branching ratio is stock's deterministic 100 x 100 Riemann sum, reproduced exactly); `brem_dp` and
  `brem_axion` (the card's parent distribution with the A' or axion mass, Vnum = POT x `num_per_pot`); and
  `Reactor_Production` (the same with the A', Vnum = POT).
- **Signals:** `Electron_Scatter` (a e -> A' e and A' e -> a e, stock's `dsigma_a_to_DP` and `dsigma_DP_to_a`),
  `DP_gamma_a_Decay` and `DP_e_ep_a_Decay` (the A' decaying inside the detector to gamma a or e+ e- a).
- **The chain:** with `Electron_Scatter` the produced A' decays in flight to gamma a (c tau ~ 5 cm at the
  `Electron_Scatter` points); its path ends at the decay point and the decay's axion is a candidate. A scattered
  axion's recoil A' decays after the scatter, written when its products reach the detector.
- **Behaviours kept from stock:** the electron energy cuts on the kinetic energy whatever `kinetic_energy_cut` says
  ([above](#stock-behaviours-that-matter-for-the-comparison)); the massless axion's s and flux in `dsigma_a_to_DP`;
  a meson's A' inserted into the event a second time when its decay's axion reaches the detector (a second A'
  candidate); from `brem_dp` the decay photon written when it hits and the A' not a candidate.
- **Where the port differs:** fixed sampler bars where stock keeps running maxima (its three-body decays start at 0
  with 1000 burn-in draws); an axion in stock's hang gap
  ([above](#stock-behaviours-that-matter-for-the-comparison)) draws no scatter.
- **What the port accepts:** `pi0_decay` with `pi0_sanfordwang` or `bmpt`, `eta_decay` with `k0_sanfordwang` or
  `bpmt_k0`, `brem_dp`, `brem_axion` and `Reactor_Production` with a parent distribution, stock parent sampler only.
  Refused (stock gives no signal or fails there): `brem_dp` or `brem_axion` with a DP decay signal,
  `Reactor_Production` with `Electron_Scatter`, `DP_Signal_Decay`, a card without `gagpg` (stock reads it
  uninitialised), `DP_e_ep_a_Decay` below m_a + 2 m_e, the envelope sampler, offsets and timing cuts.
- **float32:** no float32-specific code; the scatter uses the Inelastic_Dark_Matter recoil sampler, which works in
  the electron's kinetic energy in float32.
- **Frozen config** `gpu/validation/v_config_axion.json` (`phase0/make_axion_cards.py --freeze`, 2026-12-03, after
  the stock runs were sized from probe runs, before the first comparison): V1 and V2 criteria copied from
  `v_config_idm.json`; V2 with the recoil electron as `E_e`, `theta_e`, the scattering (or decaying) DM as `E_chi`,
  `theta_chi`, and the parent; for `DP_e_ep_a_Decay` the second lepton's energy and the opening angle; the A' share
  of the scattering DM as a pull (|pull| <= 3). All points have epsilon 1e-3, m_A' 50 MeV, m_a 0 and gagpg 1e-4
  unless listed; the detector, beam and materials are those of the validated Dark_Photon cards.

| Point | Production, detector | Signal | Differs by |
|---|---|---|---|
| `he_adp_pi0_electron_m0` | 120 GeV BMPT pi0, cuboid | `Electron_Scatter` | (the A' decays in flight, the chain's axion scatters) |
| `he_adp_pi0_electron_ma` | 120 GeV BMPT pi0, cuboid | `Electron_Scatter` | m_a 1 MeV |
| `he_adp_pi0_stable` | 120 GeV BMPT pi0, cuboid | `Electron_Scatter` | m_A' 5, m_a 6 MeV: a stable A', both the axion and the A' scatter |
| `he_adp_eta_gamma_a` | 120 GeV BMPT eta, cuboid | `DP_gamma_a_Decay` | m_a 10 MeV, m_A' 0.3 GeV, gagpg 5e-7 |
| `he_adp_pi0_gamma_a` | 120 GeV BMPT pi0, cuboid | `DP_gamma_a_Decay` | m_a 10 MeV, gagpg 1.5e-5 |
| `he_adp_pi0_eea` | 120 GeV BMPT pi0, cuboid | `DP_e_ep_a_Decay` | as `he_adp_pi0_gamma_a` |
| `he_adp_reactor_gamma_a` | 120 GeV BMPT (A' mass), cuboid | `DP_gamma_a_Decay` | `Reactor_Production` |
| `he_adp_bremaxion_electron` | 120 GeV BMPT (axion mass), cuboid | `Electron_Scatter` | `brem_axion`, m_a 1 MeV |
| `he_adp_bremdp_electron` | 120 GeV BMPT (A' mass), cuboid | `Electron_Scatter` | `brem_dp`: the A' decays in flight, its photon written, no parent line |
| `mb_adp_pi0_gamma_a` | 8.9 GeV Sanford-Wang pi0, sphere | `DP_gamma_a_Decay` | gagpg 1e-5 |
| `he_adp_pi0_cut` | 120 GeV BMPT pi0, cuboid | `Electron_Scatter` | `kinetic_energy_cut true`, scatter energy and angle cuts |

Two points were changed before the freeze, after probe runs hung in stock (m_a 10 and 60 MeV at m_A' 50 MeV, in the
hang gap): `he_adp_pi0_stable` (was m_a 10 MeV) and `he_adp_bremaxion_electron` (was m_a 10 MeV).
`make_axion_cards.py` refuses an `Electron_Scatter` point that can hang (`axion.stock_hang_gap`).

- **Port runs:** 4e8 trials per point, 8e8 at 8.9 GeV. **References:** 5e5 unweighted events per point in 4 parts (8
  at 8.9 GeV) and 8 weighted replicas (4e8 trials, 8e8 at 8.9 GeV), on C1 (stock `bf45d75`, 136 runs of 10-28
  minutes); 5.4e5 electrons per `Electron_Scatter` point.

| Configuration | Env | Commit | V1: max \|pull\| / mean pull / chi2 p | V2: KS p / min p / max tail pull | Result |
|---|---|---|---|---|---|
| float64, first comparison | G2 (V100) | `7306317` | **7.83 / +2.34 / 1.3e-25** | **7.2e-4 / 3.8e-49 / 16.7** | **fail** (total-energy cut) |
| float32, first comparison | G2 (V100) | `7306317` | **9.05 / +2.91 / 6.5e-33** | **6.9e-5 / 2.9e-41 / 15.8** | **fail** (the same) |
| float64 | G1 | `1522a62` | 0.90 / -0.04 / 1.00 | 0.041 / 1.2e-4 / 2.30 | **pass** |
| float32 | G2 (A6000) | `1522a62` | 1.66 / +0.53 / 0.57 | 0.028 / **4.2e-5** / 2.39 | V1 pass; **V2 fails** on one parent histogram |
| float32 against float64 | G1, G2 | `1522a62` | 1.57 / +0.54 / 0.56 | 0.21 / 9.2e-4 / 2.995 | **pass** |
| float32, new seeds (diagnostic) | G2 (A6000) | `1522a62` | 1.13 / +0.22 / 0.99 | 0.014 / **7.9e-5** / 2.71 | V1 pass; **V2 fails** on the same histogram |

The `1522a62` rows are analysed by `compare_v.py` at `4a53382` (the share fix below); `compare_precision.py` at
`1522a62`.

- **float64:** port / stock weighted - 1 within -0.05 % and +0.05 % at every point (largest pull -0.90 at
  `he_adp_bremaxion_electron`); the A' share at `he_adp_pi0_stable` (stock 1.8e-5, port 1.3e-5) agrees within
  0.77 sigma.
- **float32:** within -0.03 % and +0.37 % of stock (largest pulls +1.66 at `he_adp_pi0_electron_m0` and +1.62 at
  `he_adp_pi0_cut`), and within 1.57 sigma of float64 at every point.
- **Why the first comparison failed:** the port then cut on the electron's total energy, as the card's
  `kinetic_energy_cut false` asks; stock's uninitialised bool acts as true
  ([above](#stock-behaviours-that-matter-for-the-comparison)), so the port's window started 0.5 MeV lower and its
  rate was 0.19-0.32 % high at the four uncut `Electron_Scatter` points, with an excess of electrons in the theta_e
  tail (pulls 10-17). The DP decay points and the cut point passed. The port now keeps stock's behaviour
  (`axion.STOCK_KINETIC_CUT`, `1522a62`).
- **The float32 V2 fail:** one of 162 histograms is below the frozen 1e-4: `parent_p` (the pi0 momentum) at
  `he_adp_pi0_electron_ma`, p 4.2e-5 (float64 1.2e-4 at the same seeds, float32 at independent seeds 7.9e-5). The
  bin pulls alternate in sign with no trend (`validation/v2_bins.py`). Stock's `he_adp_pi0_electron_ma` sample
  against stock's `he_adp_pi0_electron_m0` sample (m_a 1 MeV against 0, the same parent law) gives `parent_p` p
  9e-4 (`validation/compare_stock_refs.py`), while the port passes `parent_p` at `he_adp_pi0_electron_m0` (p 0.18,
  0.24). The stock rows are not independent either: 536,580 rows come from 500,000 parents (7 % of parents give two
  rows with the same parent; `validation/diagnose_ties.py`), which inflates the parent histograms' chi2 by about
  1.14. This points to a fluctuation of that stock reference, not the port; it is recorded as a V2 fail.
- **Deviations from the frozen config**, decided after a comparison and recorded here:
  - **The kinetic-energy cut** (above), changed after the first comparison (`1522a62`).
  - **The A' share at a stock count of 0:** at the three points where the A' decays (`he_adp_pi0_electron_m0`,
    `_ma`, `he_adp_pi0_cut`) stock has 0 of 5.4e5 A' scatters and the port a share of 1.1e-11, which predicts 6e-6
    stock rows; the binomial variance at stock's own share (0) gave pulls of +6.4 to +7.2. Stock's variance there
    now takes the port's share (`compare_v.py`, `4a53382`); shares strictly between 0 and 1 are unchanged.
  - **Unweighted split parts:** `compare_v.py` looked up a point's parts by its full stem; points whose stem has
    a mass suffix take their base's entry (`1522a62`).
- **Sampling time** of the 11 points: 2312 s (float64) and 1976 s (float32) on a V100 at `7306317`; 1795 s (float64,
  A100-SXM4-80GB) and 1592 s (float32, RTX A6000) at `1522a62`.
- **V0:** Gamma(A' -> gamma a), the meson and A' -> e e a three-body amplitudes and `d_decay_width_2`, the
  Riemann-sum branching ratios, the recoil windows and both directions' dsigma on a grid, from stock's
  `Axion_Dark_Photon` (CI; the `adp_*` entries, card `BDNMC_V0_ADP_CARD`).

### V1 and V2 on a V100

The five V sets rerun unchanged (same points, trials and seeds, frozen configs; commit `51d982f`, float64, stock
sampler) on a V100-SXM2-32GB (G2), one GPU per set, and compared with the same stock references:

| Set | V1: max \|pull\|, mean pull, chi2 p | V2: KS p, smallest p, max \|tail pull\| | Verdict |
|---|---|---|---|
| pi0 | 2.15, +0.80, 0.47 | 0.50, 0.0028, 2.51 | pass |
| brem | 1.13, +0.06, 0.90 | 0.54, 0.00063, 2.70 | pass |
| eta | 1.89, -0.30, 0.49 | 0.29, 0.0074, 2.91 | pass |
| off-shell | 1.94, -0.18, 0.51 | 0.91, 0.016, 2.04 | pass |
| `particle_list` | 1.52, +0.40, 0.78 | 0.01, 4.8e-9, 2.26 | V1 pass; V2 fails on the parent histograms only, as on G1 |

At the same seeds the V100 gives the same accepted events as the A100: every count, `se` and V1/V2 statistic of
these runs equals the G1 result (checked for brem: 1,765,857 / 1,769,739 / 1,860,216 accepted at the first three
points on both). So these runs reproduce G1 on another GPU model rather than repeat it; the independent repeat is
the seed-offset float64 control [below](#float32).

## float32

float32 runs the device code with JAX's 64-bit mode off; host-side setup, pass 2 and the sums stay in float64. It is
**the default since `3c54e7e`** (the user's decision, on the results below: it is 1.4-10x faster depending on the GPU
and agrees with float64 within about 0.1 %, although it did not pass the pre-declared rule);
`BDNMC_JAX_PRECISION=float64`, set before `bdnmc_jax` is first imported, gives float64, the configuration that passes
V1/V2 under the frozen rules. Results and HDF5 files record their precision. Its cost is measured three ways:
`validation/precision_v0.py` (the V0 function checks as a per-function error report), the five V sets against
stock with the frozen configs, and `validation/compare_precision.py` (float32 against float64 run with the same
points and seeds; the two precisions draw different random bits, so the samples are independent).

Plain float32 of stock's expressions fails in four places, each fixed for float32 only (float64 keeps stock's
expressions); the electron kinematics were rewritten again later ([below](#electron-kinematics-in-float32)):
- **`acos` of a cosine just above 1.** pz/|p| of a DM along the beam axis (0.99999997 in float64) rounds past 1 on
  the GPU, and `theta_ee`'s argument does so near the recoil endpoint. Both stopped most `mb` runs with a
  non-finite electron; both are clipped to the endpoint (`theta_ee` since `7be41e8` by its atan2 form instead).
- **The Lorentz boost.** Stock goes gamma -> beta = sqrt(1 - 1/gamma^2) -> 1/sqrt(1 - beta^2), which loses about
  2 eps gamma^2 of gamma (several % at gamma ~ 700). float32 boosts from the parent's four-momentum (gamma = E/m,
  gamma beta = |p|/m). Before this, `E_chi` failed V2 against float64 at every 120 GeV point.
- **`sigma2`**, the scatter cross section, a difference of two large F2 values: written as the difference of its
  1/x and log terms (worst float32 error against the stock dump 110 % -> 1e-4).
- **The sphere's path length:** the discriminant from the closest approach instead of B^2 - 4AC (worst error
  0.29 m -> 9e-5 m; no hit/miss flips in 2,000 rays).

**Results with all four fixes** (commit `c10833f`, the five V sets on V100s, the same points, trials and seeds as the
float64 runs):

| Set | float32 vs float64: V1 max \|pull\|, mean; V2 KS p, smallest p | float32 vs stock (frozen configs) |
|---|---|---|
| pi0 | 1.65, -0.16; 0.26, 0.0035 | V1 **fails**: one pull of 3.13 (`he_pi0_cuboid_m020`; limit 3); V2 passes |
| brem | 1.56, -0.21; 0.62, 0.018 | V1 passes; V2 **fails**: one tail pull of 3.15 (limit 3) |
| eta | 2.26, +0.13; 0.96, 0.0079 | V1 and V2 pass |
| off-shell | 1.82, +0.11; 0.02, 0.00079 | V1 and V2 pass |
| `particle_list` | 0.97, -0.35; 0.13, 0.0027 | V1 passes; V2 fails on the parent histograms only, as in float64 |

- **Against float64, float32 passes V1 and V2 on every set.** Per point, `se` differs by 0.003-0.37 % (each within
  the statistical error: pulls within ±2.3), with no common shift: the mean pulls of -0.35 to +0.13 over 8 points
  bound a float32 bias of the rate to about 0.1 %. No histogram differs.
- **Against stock**, the two misses are single statistics just past their limits. Among 40 V1 pulls and about 128
  tail tests, values this large are expected by chance about 7 % and 20 % of the time, and the more direct float32
  against float64 comparison shows nothing at either point. They are counted as failures, as the frozen rules say;
  a repeat with independent seeds would settle them.
- **The functions** (`precision_v0.py`, float32 against the stock dump): median relative errors 1e-7 to 1e-5; worst
  cases after the fixes (before the electron rewrites [below](#electron-kinematics-in-float32)) `sigma2` 1e-4, `dsigma_dEe` 3e-3, `theta_ee` 2.4 % (away from the endpoint; acos is
  ill-conditioned near 1), BMPT 2 %, path lengths within 1e-4 m with no hit/miss flips; brem functions <= 4e-7.

**The pre-declared repeat** (`gpu/validation/v_rerun_float32_20261031.json`, committed before the jobs: seed offset
1,000,000, the five sets in float32 and as a float64 control, same frozen configs and stock references):

| Set | float32 vs stock | float64 control vs stock | float32 vs float64 control |
|---|---|---|---|
| pi0 | pass | pass | pass |
| brem | V2 **fails**: `E_e` tail pull +3.23 (`he_brem_cuboid_m020`) | pass | pass |
| eta | pass | V2 fails: tail pull 3.09 | pass |
| off-shell | pass | V2 fails: KS p 0.01 | V1 **fails**: one pull -3.59 (`he_offshell_cuboid_m001`) |
| `particle_list` | V1 pass, V2 parent-only | V1 pass, V2 parent-only | pass |

- **Verdict under the rule: float32 is not validated** (it needed every row to pass; the rule allows no third run).
- **The failing statistics against the control:**
  - The brem one is the high-energy electron tail of `he_brem_cuboid`. Over the four independent samples at the
    same points (float64 and float32, two seeds each), that tail pull is +2.70, +1.61, +3.15, +1.70 at 1 MeV and
    +2.08, +2.44, -0.36, +3.23 at 20 MeV: both precisions lean the same way by about the same amount. It is common
    to the port against this stock reference (all four are compared with one stock sample), not a float32 effect;
    float64 stays under 3 by chance.
  - The off-shell one is two opposite fluctuations: at that point float64 is +1.56 and float32 -1.60 against stock
    (at the first seeds -0.22 and -0.30), and the direct comparison, which carries only the port's errors, puts
    them 3.6 sigma apart.
  - The float64 control misses two limits of its own, so at these sample sizes the limits trip at a rate of a few per
    full set in either precision.
- **What is established:** float32 reproduces the float64 rates within about 0.1 % and no distribution differs, in
  two independent samples; a strict pass of the frozen rule was not reached.

### Electron kinematics in float32

The fix for `Pseudoscalar_Mediator` ([above](#pseudoscalar_mediator)) found the same losses in the Dark_Photon
electron code (`electron.py`), and two more; all are rewritten for float32 only (float64 keeps stock's forms).
`validation/float32_electron_terms.py --model dark_photon|pseudoscalar` measures each against float64 of the same
function, the differential cross sections at float32 inputs both precisions share:

| Function | Stock's form in float32 | Rewritten | Error after |
|---|---|---|---|
| EeTMax (`ee_theta` at cos 1) | the denominator cancels: 8e-3 off at 100 GeV | (E + m_e)^2 sin^2 + (2 E m_e + m_e^2 + m_chi^2) cos^2 | 3e-7 |
| `theta_ee` | acos near 1: 100 % off at 0.999 of the window top, 6.5e-3 at a quarter | atan2(sin, cos), sin^2 from EeTMax - E_e (E_e above EeTMax by rounding gives angle 0, as the clip did) | 3.5e-5 at 0.999 of the top (float32's resolution of E_e there), 3e-7 elsewhere |
| `dsigma_dEe` | near the window top its two terms (~E m_chi^2 each) cancel to ~E m_e^2: 1e-3 off at m_chi 45 MeV | the numerator in double-float (`bdnmc_jax/dfloat.py`: float32 pairs, a masked 12-bit split that fused multiply-adds cannot break), m_e as a pair | 4e-7 for a mass float32 holds exactly |
| `sigma2` | its two terms cancel when dsigma's numerator is small across the window (heavy DM at low E: 9e-5) | A [r (X0 - x_hi) / x_hi + (r - log1p r)], two terms of one sign, X0 - x_hi from the double-float numerator | 8e-7 |

- **What remains in `dsigma_dEe`** at the window top is the run's own mass: a float32 run has m_chi = float32(0.045)
  = 0.04500000179, and dsigma at the top moves as ~2 dm (m_chi / m_e)^2 with it (6e-4 at 45 MeV, 7e-5 at 20 MeV,
  5e-6 at 5 MeV), so it is not an evaluation error. `precision_v0.py`, which rounds the stock dump's float64 inputs
  to float32, still shows 3e-3 for it for the same reason: near the top dsigma is ~4e5 times as sensitive to E_e as
  the rounding; its other worst cases drop from 1.4e-3 to 1.6e-7 (EeTMax), 2.4 % to 8.7e-7 (`theta_ee`) and 9.9e-5
  to 4.3e-7 (`sigma2`).
- **The nine Dark_Photon electron V sets, rerun** (`771a7f9`, both precisions, the same points, trials and seeds and
  the frozen configs): float64 gives the earlier results exactly (the code is unchanged), and float32 gives the same
  verdicts with nearly the same statistics as before the rewrites, against stock and against float64: the pi0 pull
  of 3.13 and the brem tail pull of 3.11 [above](#float32), the parent-only `particle_list` failure, cardopts' one
  V2 statistic against float64; the rest pass. The rewrites matter where the window's top or a heavy DM dominates,
  which these sets' points do not.
- **Cost, not yet measured:** the double-float numerator adds about 60 float32 operations per recoil proposal. The
  float32 V-set jobs of the five original sets took 15-30 % longer than at `c10833f` (pi0 403 -> 482 s, brem 836 ->
  1026 s; the other four sets within ±10 %); these job times include compilation and are not separated from
  node-to-node variation.

## Reproducibility

- **Per seed:** results do not depend on the batch size (blocks per device call), the candidate cap or the split
  into shards; tests check this bit for bit on CPU, and on the GPU it holds bit for bit for the brem and pi0 cards
  measured (V100, both precisions).
  The exception is proton brem on CPU, whose DM and downstream values can differ in the last bits between batch
  shapes (see the brem envelope section).
  Each 2^16-trial block's random numbers depend only on (seed, channel, block).
- **GPU against CPU:** with the stock sampler, the GPU runs give the same number of detector hits and accepted
  events at all eight pi0 points as the CPU run, and `se` within 6e-14 relative. (Brem, eta, `particle_list` and
  off-shell have run on G1 only.)
  - Per candidate (64 blocks at two points), the candidate sets are identical and values agree within 3.6e-6
    relative (`prob`) and 2.8e-6 (`recoil_dm`, a difference of nearly equal momenta).
  - The two backends round transcendental functions differently, so this is not bit-identical.
- **Code changes:** making masses runtime inputs (`7c3fbe0`) moved values by up to 1.6e-8 relative (`prob` near the
  `sigma2` threshold) with unchanged candidate sets (`validation/check_shard_repro.py`).

## Unit tests

`python -m pytest` in `gpu/` (about 2 min on G1, where compilation dominates; CI runs it on every push and pull
request, environment C1 in [test-environments.md](test-environments.md)):
- **Parser:** stock quirks.
- **Geometry:** sphere, cuboid and cylinder path lengths against analytic results (the cylinder against an independent slab-and-tube chord, 10 nm: stock's side quadratic cancels near the axis); the cylinder's one-crossing branch (a ray from inside), rays along its axis and parallel to its faces, its float32 branch against float64, and its card keys.
- **Physics:**
  - `sigma2` against the integral of `dsigmadEe`;
  - inverse kinematics;
  - branching ratios and `Vnum` against stock logs (5e-6);
  - the integrator's stock behaviour.
- **V0.**
- **Pipeline:**
  - finite outputs;
  - same seed gives the same result, and a shorter run is a prefix of a longer one;
  - momentum conservation at the scatter;
  - zero-probability hits are never accepted;
  - no recompile across masses;
  - batch and cap invariance.
- **Parent samplers:**
  - theta* against xR;
  - envelope against stock law (KS);
  - bound violations reported.
- **Output:**
  - number formatting matches stock's 10-digit lines token for token;
  - event structure (`Run`, `event N`, 5 or 8 particle lines, `endevent N`, ` Summary`);
  - the text reads back through the same parser used on stock event files, giving the accepted rows;
  - each DM's interaction point lies between its detector entry and exit;
  - weighted output writes one DM per event;
  - HDF5 weights sum to the predicted signal in both modes.
- **Proton brem:**
  - `Vnum` against the eight stock brem logs (5e-6);
  - the Simpson cubature is exact for cubics;
  - the fixed bar covers the density, and stock's starting bar is the window maximum on both cards;
  - V kinematics, and at most one DM in the detector per event;
  - one compile across masses;
  - text events start with the V line (no meson).

- **Eta:**
  - branching ratio and `Vnum` against the stock logs;
  - the K0 laws differ from the pi0 ones and keep stock's choices;
  - eta kinematics, text output with the eta as parent;
  - other parent distributions are refused.
- **`particle_list`:**
  - the parser against stock's echo of a test list, with and without positions;
  - the refusals; rows cycling across blocks;
  - a list of a sampler's parents reproduces that sampler's run bit for bit;
  - positions move the decay vertex; an eta list uses the eta mass.
- **Off-shell:**
  - mode choice and `Vnum` against the stock logs, at several (m_V, m_chi) regimes;
  - the (s, theta) sampler follows its density, and the bar covers a V pole inside the window;
  - decay kinematics in the meson frame (with stock's x-z-plane V* direction) and momentum conservation in the lab;
  - on-shell cards are unchanged.
- **NCE_nucleon** (`test_nucleon.py`): host and device cross sections and form factors agree (and the fits'
  breaks at 6 and 10 GeV^2); the grid by addition and the stretched interpolation; a table point's maximum and
  integral against dense sampling; events conserve energy and momentum, carry nucleon masses, stay in the kinetic
  window and split proton/neutron by the cross-section share; empty windows drop the DM; text output names the
  nucleon; coherent mode: the form factor (1 at q = 0, falling) and the Z^2 enhancement, the card's masses and A, Z
  per material, events and the material split, output names; float32's form factor (the series) within 2e-5 of
  float64's down to T = 0 and never above 1; float32's T forms equal stock's E_f forms in float64,
  and float32 coherent runs (carbon, argon) keep the recoil (finite, in the window, T spectrum as float64's);
  baryonic: host and device cross sections and their T forms agree, g_u - g_d = -kappa sqrt(4 pi alpha), the
  proton's F1 at q^2 = 0 is 2 g_u + g_d, the coherent cross section does not depend on kappa, and incoherent and
  coherent runs conserve momentum and differ from `NCE_nucleon` on the same card.
- **Pion_Inelastic** (`test_pion_inelastic.py`): host and device kinematics, cross section and G_M agree; stock's
  neutron mass in the Delta angle; the grid from E_min + dE; a table point against a dense integral; the variants
  (Delta_to_Gamma equals Pion_Inelastic, the charged branching 1); events conserve four-momentum through the Delta
  and its decay, keep the pion cuts and split proton/neutron and pion charge as stock; the text reads back through
  the stock-event parser and HEPEVT writes nucleon and pion; rows just above threshold finish; the sampled Delta
  energy follows stock's law (KS); a float32 run keeps four-momentum and the pion spectrum.
- **Inelastic_Nucleon_Scattering** (`test_inelastic_nucleon.py`): the table's scaling (both channels) and stock's
  even spacing of an uneven table; the probability and the energy range; missing table and key; every DM with prob > 0
  scatters, with stock's probability; text and HEPEVT output refuse.
- **Pseudoscalar_Mediator** (`test_pseudoscalar.py`): the cross sections (sigma_tot against the integral of dsigma,
  the float32 difference, the bar is dsigma's maximum), the brem rate against an adaptive integral, the window's
  refusals; events (both DM tested, momentum kept, the electron on shell and in its window, stock's probability);
  text output as the patched stock writes it, read back through the stock-event parser.
- **Dark_Scalar** (`test_scalar.py`): the widths and branching ratios (stock's mu mu and the corrected one), the brem
  rate against `dblquad`, the float32 decay probability against float64, the decay time (inside [t1, t2], with the
  truncated exponential's mean); events (the vertex between
  entry and exit, the leptons on shell and conserving the scalar's four-momentum, the channel split); text output
  read back through the stock-event parser, HEPEVT; weighted and unweighted `se`; the refusals.
- **Inelastic_Dark_Matter** (`test_idm.py`): the widths and the meson branching ratio against stock's smoke runs,
  the deterministic width against `dblquad` over the Dalitz plot, the three-body kinematics and law, the recoil
  windows (elastic limits, the inelastic threshold), the vectorised cross-section table and the gathered dsigma
  against the scalar ones, the recoil sampler off a proton (no proposal over the bound, stock's law), `Ldet` of a
  decaying particle (the sphere's `END_SET` exit), the float32 recoil angle against float64, the float32
  kinetic-energy sampler off a proton and off carbon; smoke rates against stock, the candidates, the chi_2 chain;
  text output read back through the stock-event parser, HEPEVT; the refusals.
- **float32 electron kinematics** (`test_float32_electron.py`): EeTMax / E2fMax, sigma_tot, the angle and dsigma in
  float32 against float64 (own processes) for both models, within float32 rounding (near-empty windows and the run's
  own float32 mass allowed for); `test_dfloat.py`: two_sum and two_prod exact against float64 on 2e5 pairs, eager and
  compiled, and add / mul through a 1e-5 cancellation.
- **Card options** (`test_card_options.py`): offsets read with stoi and added up, a zero offset changes nothing,
  an offset equals the detector moved back by it (pi0 and brem), the vector mesons' offset reaches the meson only, a
  list's positions plus the offset; `max_meson_momentum` caps BMPT, is refused above its kinematic limit and is
  ignored by Sanford-Wang; parameter files (keys that do not apply keep stock's clipping bar; a later file wins; the
  new bar covers the law; a missing file raises); the timing factor against stock's expression (float32 within
  2e-6), a negligible cut changes nothing, and `se`, `se_weighted` and the output weights carry the factors.
- **Split references:** the part cards differ from their reference card only in seed, samplesize and max_trials;
  their seeds are unique; the merge and the combination of the parts' logs.

266 tests in all: in CI (`690a344`, CPU), 235 pass and 31 skip (those read stock run logs under `phase0/out` or need
the V0 harness, which that job does not have), and the V0 job runs its 23 against the Linux stock dump.

## Not validated yet

- the envelope sampler with off-shell decays or with `particle_list` (not run), and the brem envelope in float32;
- `Dark_Photon` off-shell eta decay in V1/V2 (only pi0 has reference points);
- V2 of the parent histograms for `particle_list` (see [above](#particle_list));
- signal channels other than `NCE_electron`, `NCE_nucleon` and `NCE_nucleon_baryonic` (incoherent and coherent) and
  `Pion_Inelastic` (and its variants), `Inelastic_Nucleon_Scattering` (rate only: stock writes no events), and
  models other than `Dark_Photon`, `Pseudoscalar_Mediator`, `Dark_Scalar`, `Inelastic_Dark_Matter` and
  `Axion_Dark_Photon` (none left in stock `bf45d75`);
- `Pseudoscalar_Mediator` with signals other than `NCE_electron`, or with a mediator lighter than 2 m_chi (refused);
- `Dark_Scalar` with the envelope sampler, offsets or timing cuts (refused), or with the corrected mu mu branching
  ratio (`scalar.branching(stock=False)` exists, the pipeline does not use it);
- `Inelastic_Dark_Matter` with the envelope sampler, offsets, timing cuts, `particle_list` or `V_decay` without
  `proton_brem` (refused), or with several production channels in one card (not run);
- `Axion_Dark_Photon` with the envelope sampler, offsets, timing cuts or `particle_list` (refused), with an axion in
  stock's hang gap (stock does not finish), or with several production channels in one card (not run).
