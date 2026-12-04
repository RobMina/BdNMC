# V0 harness

`v0_dump.cpp` links the stock `-O2` library and prints stock function values, with their inputs, at `%.17g`:
`EeTMax`, `EeTMin`, `sigma2`, `dsigmadEe`, `ThetaEe`, `Ldet` (sphere, cuboid, rotated cuboid, and cylinders along, tilted from and across the beam), the pi0 branching
ratios, the Sanford-Wang density, the BMPT invariant cross section, and for proton brem `wpp`, `d2N_proton_brem_to_V`
and `V_prod_rate` (the `Proton_Brem_Distribution` constructor also prints a bare `proton_brem` line, which the test
ignores), and the other models' functions (see the comments in `v0_dump.cpp`). The `Inelastic_Dark_Matter` entries (`idm_*`) read their model from the card in `BDNMC_V0_IDM_CARD` (default `../gpu/phase0/cards/smoke/idm_pi0_dm2decay.dat`, relative to the BdNMC source root) and are skipped when it is absent; a dump without them skips `test_idm`. The `Axion_Dark_Photon` entries (`adp_*`: Gamma(A' -> gamma a), the meson and A' -> e e a three-body amplitudes and `d_decay_width_2`, the Riemann-sum branching ratios, the recoil windows and both directions' dsigma) read their model from `BDNMC_V0_ADP_CARD` (default `../gpu/phase0/cards/smoke/adp_pi0_eea.dat`) and are skipped when it is absent; a dump without them skips `test_adp`. `tests/test_v0.py` compares the JAX port with
it at the V0 tolerances: (1e-12 + 64 eps x condition number) relative for closed-form functions (the condition number
covers cancellation, where clang's default FMA contraction and XLA round differently), 1e-9 m for `Ldet`. It skips
when `v0_dump.txt` is absent. The committed `v0_dump.txt` comes from a stock build of `RobMina/BdNMC` `bf45d75`.

Build, with `BDNMC_SRC` the BdNMC source tree and `STOCK` the directory of its `-O2` build (`libBdNMC.so`):

```bash
c++ -std=c++14 -O2 -I"$BDNMC_SRC/src" v0/v0_dump.cpp "$STOCK/libBdNMC.so" -o v0/v0_dump
```

(on Linux link with `-L"$STOCK" -lBdNMC` instead: the library has no soname, so linking it by path records that
path in the binary).

Run from the BdNMC source root (stock opens `data/*.dat` relative to the working directory); on Linux use
`LD_LIBRARY_PATH`:

```bash
(cd "$BDNMC_SRC" && DYLD_LIBRARY_PATH="$STOCK" "$OLDPWD/v0/v0_dump") > v0/v0_dump.txt
```
