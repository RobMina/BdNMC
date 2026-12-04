# Install and quickstart

Two codes live in this repository: stock BdNMC (C++, top level) and its batched JAX port (`gpu/`). They read the
same parameter cards ([parameter-card.md](parameter-card.md)); the port accepts only a subset of them (below).

## Stock BdNMC (C++)

**Requirements:** git, make and a C++14 compiler. `build/makefile` calls `g++`; on macOS that is Apple clang, which
works.

```bash
git clone https://github.com/pgdeniverville/BdNMC.git
cd BdNMC
git submodule update --init --recursive
```

The submodule `BdNMC_LANL` (BSD-3-Clause) provides `DMNscattering.cpp` and `DMNscattering_Baryonic.cpp`, which the
makefile needs. The build fails without it.

**Build and run:**

```bash
./bin/BDNMC parameter.dat
```

`bin/BDNMC`:
- creates `Events/`;
- runs `make main` in `build/` (an incremental build: the first run compiles everything);
- runs `build/main` on each card given, from the repository root. Card paths are relative to the directory you
  started in; an absolute path does not work, because the script prefixes it with that directory.
- With no argument it runs `parameter.dat`.

BdNMC opens `data/*.dat` relative to the working directory, and `output_file` / `summary_file` in the card are
relative to the repository root.

The sample card ends with the result to expect:

```
Predicted number of signal events = 284.31
Predicted number of signal events from channel 1 pi0_decay = 284.31
```

The card says this varies by about ±10 at its sample size of 1,000 events.

**Optimised build.** The makefile sets no optimisation flag, so the default build is `-O0`. To build with `-O2`:

```bash
cd build
rm -f *.o main && rm -rf .d
make main CXXFLAGS="-std=c++14 -O2"
cd ..
```

On the generic cards this is 3-7x faster. With the same seed it gives the same events, with printed values within
2.3e-9 relative ([gpu-performance.md](gpu-performance.md)).

**Card generator.** `Parameter_Card_Generator.py` copies a card, replaces the values of the keys you give
(`run_output_file(card, new_card, {"dark_photon_mass": 0.1, ...})`) and, by default, runs `./bin/BDNMC` on the
copy; its `test()` scans three dark-photon masses with `parameter.dat`. Run it from the repository root.

**Outputs:**
- `output_mode comprehensive` writes every particle of every event to `output_file`;
- `summary` writes only the summary line;
- `particle_list` writes parent four-momenta for reuse as `production_distribution particle_list`.
- `dm_detector_distribution` writes one line per DM that reaches the detector.

All of them, with the pitfalls of the card format, are in [parameter-card.md](parameter-card.md#output).

## JAX port (`gpu/`)

**Requirements:**
- Python >= 3.11 (tested with 3.14).
- JAX: tested with 0.12.0.1; pinned versions of the CPU environment are in `gpu/requirements-lock.txt`.
- For a GPU, an NVIDIA GPU with fast float64 (tested on the A100). Consumer and workstation GPUs run, but slowly
  in float64.

```bash
cd gpu
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'                # CPU: jax, numpy, pytest, scipy, h5py
.venv/bin/python -m pip install 'jax[cuda12]==0.12.0.1'      # NVIDIA GPU: adds the CUDA plugin and libraries
.venv/bin/python -c 'import jax; print(jax.default_backend(), jax.devices())'
.venv/bin/python -m pytest -q
```

- `import bdnmc_jax` turns on float64 in JAX; the port relies on it.
- If the backend prints `cpu` on a GPU node, the CUDA wheels did not install or do not match the driver.
- Optional: `XLA_PYTHON_CLIENT_PREALLOCATE=false` stops JAX reserving most of the GPU memory at start-up.

**Quickstart:**

```bash
.venv/bin/python examples/quickstart.py phase0/cards/ref/mb_pi0_m005.dat --trials 4194304
```

prints, for example (laptop CPU):

```
backend cpu (cpu), 4194304 trials in 3.5 s (compile included), parent sampler stock
DM reaching the detector: 8777; accepted (two-pass unweighted): 3211
Predicted number of signal events (weighted) = 190.379
Predicted number of signal events (unweighted, two-pass) = 190.107
```

For comparison, stock gives 190.82 ± 0.28 (weighted) for this card. `--save out.npz` keeps the pass-1 candidates:
every DM that reached the detector, with its scatter probability, recoil electron, recoil DM, vertex, parent and
mediator.

**Event output:**

```bash
.venv/bin/python examples/quickstart.py phase0/cards/ref/mb_pi0_m005.dat --trials 1048576 \
    --text events.dat --summary summary.dat --hdf5 events.h5 [--weighted]
```

- **`--text`:** stock's comprehensive event format, the same lines as stock's `output_file`.
  - Layout: `Run`; then per event `event N`, the `pion`, `V`, `DM`, `Recoil_DM` and `electron` lines with stock's
    17 fields at 10 significant digits, and `endevent N`; then the ` Summary` line.
  - Tools that read stock event files read it unchanged.
- **`--summary`:** appends stock's three summary lines.
- **`--hdf5`:** one row per accepted DM in group `accepted`.
  - Arrays: `event`, `weight`, `prob`, `dm`, `electron`, `recoil_dm`, `vertex`, `parent`, `mediator` (four-vectors
    E, px, py, pz; vertex x, y, z, t), `L`, `crossing`, `block`, `trial`, `slot`; `channel` for a card with several
    production channels.
  - Attributes: the card text, the seed, the predictions and `channels` (JSON: each channel's Vnum, trials and
    prediction).
  - `weight` sums to the predicted number of signal events. HDF5 is the fast format; text is 10-100x slower per
    event to write (13x on a laptop core, about 120x on the GPU node).
- **`--weighted`:** writes every DM that reached the detector and passed the angle cuts, with its weight, instead of
  the unweighted (accepted) sample.

Differences from stock's files:
- the Summary line's last number is the number of events written, not the card's `samplesize` (the port runs a
  fixed number of trials);
- weighted text output writes one DM per event, with that DM's scatter probability on the `event` line. Stock writes
  one weight per event, the last DM's, which misstates events with two DM;
- with several production channels, the events come channel after channel (stock interleaves them, one channel
  drawn per trial). The summary file has stock's lines: one per channel with its own prediction and Vnum, then the
  total.

**Several production channels.** Stock draws a channel for each trial with probability Vnum_i / Vnum_total; the
port gives channel i that share of the trials outright (largest remainder, `pipeline.allocate`), runs each channel's
blocks on their own (`pipeline.n_blocks` counts them: each channel rounds up to whole blocks), and scales channel i
by Vnum_i / n_i. The expectation is stock's, without the multinomial noise of the draw; all channels are accepted
against one maximum probability, as stock shares one pMax. `res["channels"]` holds each channel's Vnum, trials, hits
and prediction; HDF5 output adds a `channel` array (an index into the `channels` attribute). A channel with a small
Vnum share gets few trials (in stock too): proton brem gets 0.1 % of the trials of a MiniBooNE-like pi0 + eta + brem
card but gives 11-24 % of its signal, so count the trials it needs.

From Python: `bdnmc_jax.output.write_text(res, path, summary_path=None)` and `write_hdf5(res, path)`, where `res`
is `pipeline.finish(candidates, weighted=...)`, or, faster for large outputs, `pipeline.events(card, n_trials,
weighted=..., batch=..., cap=...)`: the same events, with only the accepted rows copied off the device. With
`stream=True` the rows stay on the device per batch, copies started, and `write_hdf5` writes each batch as it
arrives; `output.collect(res)` joins them in memory instead.

**From Python:**

```python
import bdnmc_jax                       # float32 by default (BDNMC_JAX_PRECISION=float64 for float64)
from bdnmc_jax import pipeline

res = pipeline.run("phase0/cards/ref/he_pi0_cuboid_m005.dat", n_trials=1 << 24, batch=64)
print(res["se_weighted"], res["se"], res["accepted"])
c = res["candidates"]                  # dict of arrays: prob, electron (E, px, py, pz), vertex (x, y, z, t), ...
electrons = c["electron"][res["accepted_mask"]]
```

- **Large runs:** for a run that does not fit one process, split the blocks over processes with
  `validation/run_port.py` and merge the shards with `bdnmc_jax.shards.load_all` and `pipeline.merge`. The merged
  run is identical to a single-process run.
- **`batch`:** 2^16-trial blocks per device call (8 by default). Use 64-256 on an A100; it does not change the
  results.
- **Precision:** float32 by default (since `3c54e7e`): 1.4-2x faster than float64 on an A100 or V100 and 2.3-10x on
  GPUs with slow float64, and within about 0.1 % of float64 in rate and in every validated distribution (it did not
  pass the pre-declared validation rule on single statistics; [gpu-validation.md](gpu-validation.md#float32)).
  `BDNMC_JAX_PRECISION=float64` in the environment, before `bdnmc_jax` is first imported, runs in float64, the
  configuration that passes V1/V2 under the frozen rules; `bdnmc_jax.PRECISION` and every result, shard and HDF5 file
  record which one ran. The test suite runs in float64.
- **Mass scans:** masses are runtime inputs, so the cards of a scan share the compiled kernel;
  `validation/run_grid.py` runs a grid of base cards and masses to a target number of accepted events each.

### What the port accepts

| Card setting | Port |
|---|---|
| `model` | `Dark_Photon` (and `Dark_Photon_DM`); `Pseudoscalar_Mediator` with `production_channel Proton_Bremsstrahlung` (`production_distribution` `proton_beam`, `proton_brem` or `proton_brem_baryonic`; the window keys `zmin`, `zmax`, `ptmin`, `ptmax`) and `signal_channel NCE_electron`, keys `dark_mediator_mass`, `dark_matter_mass`, `g_chi`, `g_quark`, `g_pseudoscalar_electron` (a mediator lighter than 2 m_chi is refused). Both DM of a decay are tested against the detector. Its brem uses the `sppM` that stock's `set_fit_parameters` sets: stock `bf45d75` leaves it uninitialized and its rate is NaN. Text output is the patched stock's: an unnamed massless beam-proton line, `Pseudoscalar`, then `DM`, `Recoil_DM`, `Electron`; `Dark_Scalar` with `production_channel proton_brem` (`production_distribution` `proton_beam`, `proton_brem` or `proton_brem_baryonic`; the window keys) and `signal_channel Scalar_Signal_Decay`, keys `dark_scalar_mass`, `epsilon_l`, `epsilon_q`, `epsilon_W` (default `epsilon_q`); the scalar decays to e+e- or mu+mu- between its detector entry and exit, with stock's branching ratios (mu mu gets the e e value, so the two are equally likely above the dimuon threshold); `min_scatter_energy` is the scalar's total energy. Refused: m_S <= 2 m_e, the envelope sampler, offsets, timing cuts. Text output as stock: `Dark_Scalar`, then `Decay_Electron` and `Decay_Positron` (or `Decay_Muon` and `Decay_Antimuon`); HEPEVT writes the two leptons; `Inelastic_Dark_Matter` with `pi0_decay` (`pi0_sanfordwang`, `bmpt`), `eta_decay` (`k0_sanfordwang`, `bpmt_k0`) or `V_decay` with `proton_brem`, and `signal_channel` `NCE_electron` (also `Electron_Scatter`), `NCE_nucleon` (also `Nucleon_Scatter`; `coherent true` for nuclei) or `DM2_Signal_Decay`, keys `dark_photon_mass`, `dark_matter_1_mass` and `dark_matter_2_mass` (or `dark_matter_mass` for both), `epsilon`, `alpha_D`; the meson decays on-shell (via A') or off-shell (three-body) by stock's 1.8x rule, the three-body widths are integrated deterministically (stock's Monte Carlo widths vary by 0.1-1 % run to run, and so does its Vnum), and with an NCE signal a chi_2 with a finite lifetime decays in flight to l l chi_1, whose chi_1 is a candidate too. `min_scatter_energy`/`max_scatter_energy` bound the target recoil's total energy, or its kinetic energy with `kinetic_energy_cut true`. Needs `data/rratio.dat`. Refused: the envelope sampler, offsets, timing cuts, `particle_list`. Text output as stock (`Pi0`/`eta` or `Dark_Photon`, then the candidates `Dark_Matter_1`/`Dark_Matter_2` with their `Recoil_Dark_Matter_<1|2>` and target, then the decay products); HEPEVT writes each scatter's target and outgoing DM, or the decay's two leptons and chi_1; `Axion_Dark_Photon` with `pi0_decay` (`pi0_sanfordwang`, `bmpt`), `eta_decay` (`k0_sanfordwang`, `bpmt_k0`), `brem_axion` or `brem_dp` (`bmpt` with the axion or A' mass, `num_per_pot`) or `Reactor_Production` (`bmpt`, Vnum = POT), and `signal_channel` `Electron_Scatter` (a e -> A' e and A' e -> a e by photon exchange), `DP_gamma_a_Decay` or `DP_e_ep_a_Decay` (the A' decaying inside the detector), keys `axion_mass`, `dark_photon_mass`, `gagpg` (the a gamma A' coupling; `epsilon`, `gagg`, `gagpgp`, `gaee` are printed only); the meson decays to gamma a A' by stock's 100 x 100 Riemann-sum branching ratio, and with `Electron_Scatter` an A' with a finite lifetime decays in flight to gamma a, whose axion is a candidate too, and a scattered axion's A' decays after the scatter. `min_scatter_energy`/`max_scatter_energy` bound the electron's kinetic energy whatever `kinetic_energy_cut` says (stock never sets the flag and reads it uninitialised; it acted as true in every reference run). Stock's a e -> A' e can loop forever for a massive axion just below the massless threshold (its cross section uses a massless axion's s); the port draws no scatter there. Refused: the envelope sampler, offsets, timing cuts, `particle_list`, `Reactor_Production` with `Electron_Scatter`, the brem channels with a DP decay signal, `DP_Signal_Decay`, a DP decay with a stable A', `DP_e_ep_a_Decay` with m_A' < m_a + 2 m_e. Text output as stock (`Pi0`/`eta`, the chain's `Axion`, the A' copy, the primary `Axion` and `Dark_Photon` candidates with `Recoil_Dark_Photon` / `Recoil_Axion` and `Electron`, then decay products); HEPEVT writes each scatter's electron and outgoing particle, or the decay's products |
| `production_channel` | one or more blocks: `pi0_decay`, `eta_decay`, the vector mesons `rho_decay`, `omega_decay`, `phi_decay` (not the `_baryonic` variants), or `V_decay` (also `Brem_V`) with `production_distribution proton_brem`. With several, the trials are split among them in proportion to their Vnum (below) |
| closed channels | in a card with several channels, an `eta_decay` with 2 m_chi > m_eta, or a vector meson with branching ratio 0 (below), is left out (stock gives it Vnum 0) and recorded in `closed_channels`. A closed `pi0_decay` raises (stock's pion generator throws and the run stops), and `V_decay` with 2 m_chi >= m_V is refused (stock keeps its Vnum and cannot decay the V) |
| `production_distribution` | for `pi0_decay`: `pi0_sanfordwang` or `bmpt`; for `eta_decay`: `k0_sanfordwang` or `bpmt_k0`; for `rho_decay`, `omega_decay`, `phi_decay`: `pi0_sanfordwang` or `bmpt` (the parent law with the vector meson's mass, as stock sets it), stock parent sampler only; for any of these mesons: `particle_list` (with `particle_list_file`, optionally `particle_list_position true`); for `V_decay`: `proton_brem` |
| `particle_list` file | as stock reads it (E ignored, rows reused from the top), but lines stock would skip or misread raise an error: fewer than four fields, an empty field, zero momentum with positions, an empty file. A relative path is opened from the working directory, as in stock |
| masses, meson decays | 2 m_chi < m_meson. Stock's choice between the on-shell `DecayDM` and the off-shell `DecayDM_Off_Shell` (meson -> gamma V* -> gamma chi chi) is reproduced: off-shell when the total branching ratio exceeds 1.3x the on-shell one, except when 2 m_chi <= m_V < m_meson with 2 m_chi >= 0.97 m_V |
| masses, vector mesons | stock's windows and line shapes: `rho_decay` for m_V <= 1.6 GeV, evaluated at m_V = 0.77 GeV times a fixed line shape, so it is zero once 2 m_chi >= 0.77 GeV whatever m_V is (stock's quirk, kept); `omega_decay` and `phi_decay` within 0.1 and 0.15 GeV of the meson mass; all need m_V > 2 m_chi. Outside, the channel is closed (branching ratio 0, as eta). The meson turns into the V by mixing: the V takes the meson's momentum with mass m_V and decays to two DM, both tested against the detector. As in stock, the V and its DM start at (0, 0, 0, 0) also with `particle_list_position true` (only the meson line carries the list position) |
| masses, `proton_brem` | 2 m_chi < m_V |
| `proton_brem` window | `zmin`, `zmax`, `ptmax` (and `ptmin`, default 0) in the channel block, with 0 <= `zmin` <= `zmax` and `ptmin` <= `ptmax`; otherwise an error (stock continues with a zero-rate channel) |
| `parent_sampler` (port option) | `"envelope"` works for the analytic meson distributions (validated for pi0 and on-shell eta; not run with off-shell decays) and for `proton_brem` (validated); refused for `particle_list` |
| `signal_channel` | `NCE_electron`; `Inelastic_Nucleon_Scattering` or `Inelastic_Nucleon_Scattering_Baryonic` (cross sections from the `scatter_dist_filename` table, opened from the working directory: epsilon and alpha_D of the table, then `E sigma_p sigma_n` in femtobarn; no final state, so `write_text` and `write_hepevt` refuse and `write_hdf5` keeps each DM's weight and vertex, as stock allows summary output only); `Pion_Inelastic`, `Pion_Inelastic_Charged` or `Inelastic_Delta_to_Gamma` (Delta production off nucleons, Delta -> N pi, with stock's tables from `data/delta_production_form_factor.dat`: `min_scatter_energy`/`max_scatter_energy` and the angle limits cut on the pion; `Inelastic_Delta_to_Gamma` is the same signal as `Pion_Inelastic`, as in stock; the pion is written in the `electron` field, the Delta and nucleon in `delta` and `nucleon`, and `species` gives the nucleon and pion: 0 p pi0, 1 n pi0, 2 n pi+, 3 p pi-); or `NCE_nucleon` or `NCE_nucleon_baryonic` (a vector coupled to baryon number: stock's `DMNscattering_Baryonic` cross sections, which go as alpha_D^2 with no kappa^2, so keep `alpha_D` small enough for scattering probabilities well below 1; production stays kinetic mixing): incoherent on protons and neutrons, or with `coherent true` (exactly that text, as stock) on each material's nucleus, with A = `proton_number` + `neutron_number`, Z = `proton_number`, and the card's material `mass` for the kinematics (the cross section uses (A - Z) m_n + Z m_p, as stock). For `NCE_nucleon` the card's `min_scatter_energy`/`max_scatter_energy` bound the target's kinetic energy, and `max_dm_energy` (default `beam_energy`) and `dm_energy_resolution` (default 0.1 GeV) set stock's cross-section table, which stock interpolates as if spread evenly over [m_chi + resolution / 100, `max_dm_energy`] (stretched when that range is not a whole number of steps; kept, as it changes the rate). The recoil is written as `proton` or `neutron` (HEPEVT PDG 2212, 2112), or, coherent, by its material's name (HEPEVT 100ZZZAAA0), in the `electron` field with `target` its index. Text and HEPEVT output give the target's energy as mass + T from its momentum; in a float32 HDF5 file take T from the momentum (T = p^2 / (sqrt(m^2 + p^2) + m)), since a float32 energy cannot hold a nucleus's T |
| `detector` | `sphere`, `cylinder` (`det-theta`, `det-phi` orient its axis) and `cuboid` (rotations included): stock's three shapes. Stock aborts a run when a ray meets a cylinder's boundary more than twice (only on the rim, within rounding); the port then raises |
| `dist_mod position_offset` | in a channel block: `x-offset`, `y-offset`, `z-offset`, `t-offset` (m, s), read as integers as stock does (1.7 is 1, -0.5 is 0), added to the parent's origin; several blocks add up, other `dist_mod` names are ignored (stock). The DM start there, except for the vector mesons, whose DM start at (0, 0, 0, 0) in stock (only the meson line moves) |
| `max_meson_momentum` | BMPT's upper momentum (`bmpt`, `bpmt_k0`; ignored by the other distributions, as in stock). Above BMPT's kinematic limit it is refused: stock's theta loop never ends there |
| `sanfordwang_file`, `distribution_parameter_file` | stock's keys (`Beam_Energy`, `maximum_pi_momentum`, `c1`..`c9`, `d1`..`d9`, `e1`..`e9`), later files overriding earlier ones; used by the Sanford-Wang laws only. When a key of the law is set, stock re-burns its bar (20 000 draws); the port samples the unclipped law against a grid maximum instead (stock's clipping at its burned-in bar is of order 1e-8 of the probability). A file that cannot be opened or a value that is not a number raises (stock goes on with the defaults) |
| `timing_cut` | in seconds: each accepted DM counts with min(t_delay / timing_cut, 1), t_delay = \|x\| / (beta c) - \|x\| / c with x the interaction point measured from (0, 0, 0), as stock (main.cpp); in the predicted signal, the event weights and `se`. It weights, it does not select: the events written are the same. Runs with a cut take the host pass 2 (`events_path` "host") |
| used as in stock | `epsilon`, `alpha_D`, `dark_matter_mass`, `dark_photon_mass`, `POT`, `pi0_per_POT`, `meson_per_pi0`, `beam_energy`, `p_num_target` + `n_num_target` (BMPT target A), materials, `min/max_scatter_energy`, `min/max_scatter_angle`, `efficiency`, `seed` |
| ignored | `samplesize`, `max_trials`, `burn_max`, `burn_timeout`, `repeat_count`, `output_file`, `summary_file`, `output_mode` (the trial count is an argument; files are written only where asked) |
| `run` | used as the run name in text output (default: the current Unix time, as in stock) |
| `weighted` | not needed: the port always returns both the weighted and the two-pass unweighted prediction |

Anything else raises `NotImplementedError` rather than running with a silent difference.
- **Seeds:** the same seed gives the same events in the port, on any batch size or device. It does not give
  stock's events: the random-number schemes differ.
- **Card parser:** it follows stock's semantics, including its quirks. Its production-channel block also accepts
  the extra keys of the `RobMina/BdNMC` fork (`secondary_spectrum_file`, `z_production_start`/`_end`,
  `spectrum_prune_fraction`, `brem_table_*`, `target_Z`, `target_A`, `target_n_density`), which upstream's parser
  does not know.

## Running the validation

Each validation step and its tools are in [gpu-validation.md](gpu-validation.md).
- **Stock side:** build stock at `-O2` into `gpu/stock/O2/` (`gpu/phase0/run_stock.sh` expects it there), generate
  the reference cards with the `phase0/make_*_cards.py` scripts, run them with `run_stock.sh`, and extract the
  electrons with `validation/extract_stock.py`.
- **Port side and comparison:** run `validation/run_v_set.sh`, then `validation/compare_v.py`. For the other point
  sets: `V_SET=<set> validation/run_v_set.sh`, then `compare_v.py --config validation/v_config_<set>.json`, with
  `<set>` one of `brem`, `eta`, `list`, `offshell`. The list points need the lists from `phase0/make_lists.py`.
- **Split references:** `phase0/make_split_ref_cards.py` writes a reference point as parallel parts;
  `validation/merge_stock_parts.py` joins their electrons, and a config's `stock_runs` tells `compare_v.py` where the
  parts are.
