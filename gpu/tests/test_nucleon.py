"""NCE_nucleon: the LANL cross sections on host scalars and device arrays, stock's tables (grid by repeated addition,
the stretched interpolation, the maxima), and the pipeline's nucleon recoils (kinematics, the proton/neutron split,
the kinetic-energy window, text output)."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import nucleon, output, pipeline, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "phase0" / "cards" / "ref"
M, MV, KAP, ALD = 0.005, 0.1, 1e-3, 0.1


def _card(tmp_path, src, **keys):
    lines = src.read_text().splitlines()
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:
            lines.append(f"{k} {v}")
    path = tmp_path / "n.dat"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_host_and_device_cross_sections_agree():
    E = np.array([0.1, 0.5, 2.0, 8.0])
    for f, mN in ((nucleon.dsigma_p, MASS_PROTON), (nucleon.dsigma_n, MASS_NEUTRON)):
        lo = np.array([nucleon.efmin(e, M, mN) for e in E])
        Ef = lo + 0.7 * (E - lo)
        host = np.array([f(float(a), float(b), M, MV, ALD, KAP) for a, b in zip(E, Ef)])
        dev = np.asarray(f(jnp.asarray(E), jnp.asarray(Ef), M, MV, ALD, KAP))
        assert (host > 0).all()
        np.testing.assert_allclose(dev, host, rtol=1e-14)
    # the form factors switch fits at q^2 = 6 and vanish above 10 GeV^2, on both paths
    q2 = np.array([5.9, 6.0, 6.1, 9.99, 10.01])
    for f in (nucleon.F1P, nucleon.F2P, nucleon.F1N, nucleon.F2N):
        host = np.array([f(float(q)) for q in q2])
        np.testing.assert_allclose(np.asarray(f(jnp.asarray(q2))), host, rtol=1e-14)
        assert host[-1] == 0
    assert nucleon.GEP03(6.0) == pytest.approx(nucleon.GEPact(6.0), rel=1e-15)  # continuous at the break


def test_grid_by_addition_and_stretched_interpolation():
    grid = nucleon.energy_grid(0.006, 8.9, 0.1)
    assert len(grid) == 89 and grid[0] == 0.006 and grid[-1] < 8.9
    x = 0.006
    for _ in range(88):
        x += 0.1
    assert grid[-1] == x  # repeated addition, as stock's loop
    table = jnp.asarray(np.r_[np.arange(89.0), 0.0][None, :])
    one = jnp.ones(1)
    ns = nucleon.NucleonScatter(M, MV, KAP, ALD, 0.0, 1e9, 0.006, 8.9, (8.9 - 0.006) / 88, table, table, one, one,
                                one, one)
    # node k of the table sits at xmin + k (xmax - xmin) / 88, not at the grid point it was computed at
    k = np.array([0, 10, 88])
    at = 0.006 + k * (8.9 - 0.006) / 88
    np.testing.assert_allclose(np.asarray(nucleon.interpolate(ns, ns.sig[0], jnp.asarray(at))), k, rtol=1e-12)
    assert np.asarray(nucleon.interpolate(ns, ns.sig[0], jnp.asarray([0.005, 8.9001]))).tolist() == [0.0, 0.0]
    rows = jnp.zeros(3, jnp.int32)  # the per-row form used by the recoil
    np.testing.assert_allclose(np.asarray(nucleon.interpolate(ns, ns.sig, jnp.asarray(at), rows)), k, rtol=1e-12)
    with pytest.raises(ValueError, match="fewer than two"):
        nucleon.tables(M, MV, ALD, KAP, 0.0, 1e9, 0.006, 0.05, 0.1)


@pytest.mark.parametrize("dsig,mN", [(nucleon.dsigma_p, MASS_PROTON), (nucleon.dsigma_n, MASS_NEUTRON)])
def test_table_point_maximum_and_integral(dsig, mN):
    for E, tmin, tmax in ((1.0, 0.0, 1e9), (3.0, 0.035, 0.9)):
        tot, mx = nucleon._table_point(dsig, E, M, mN, MV, ALD, KAP, tmin, tmax)
        lo, hi = nucleon.scat_min(E, M, mN, tmax), nucleon.scat_max(E, tmin)
        x = np.linspace(lo, hi, 200001)
        f = np.array(dsig(jnp.asarray(np.full_like(x, E)), jnp.asarray(x), M, MV, ALD, KAP))
        assert mx == pytest.approx(f.max(), rel=1e-6)
        assert tot == pytest.approx(np.trapezoid(f, x), rel=2e-3)  # stock's integrator runs at precision 1e-3


def test_nucleon_events(tmp_path):
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel="NCE_nucleon", max_dm_energy=30,
                 min_scatter_energy=0.05, max_scatter_energy=2.0)
    det, ns, _ = pipeline.setup(parse_card(path))
    assert isinstance(ns, nucleon.NucleonScatter) and ns.x_max == 30 and not ns.coherent
    res = pipeline.run(path, 16 * rng.BLOCK, seed=2, batch=4)
    c = res["candidates"]
    ok = c["ang_ok"]
    assert ok.sum() > 50 and res["se_weighted"] > 0
    n4, dm, r4, tg = c["electron"][ok], c["dm"][ok], c["recoil_dm"][ok], c["target"][ok]
    m = np.where(tg == 0, MASS_PROTON, MASS_NEUTRON)
    np.testing.assert_allclose(n4[:, 0] ** 2 - (n4[:, 1:] ** 2).sum(1), m * m, rtol=1e-9)
    np.testing.assert_allclose(n4[:, 1:] + r4[:, 1:], dm[:, 1:], atol=1e-9)
    np.testing.assert_allclose(dm[:, 0] + m, n4[:, 0] + r4[:, 0], rtol=1e-9)  # energy conserved
    T = n4[:, 0] - m
    assert (T >= 0.05 * (1 - 1e-9)).all() and (T <= 2.0 * (1 + 1e-9)).all()
    # the split follows sigma_p n_p : sigma_n n_n (carbon and hydrogen: protons dominate)
    xp, xn = (np.asarray(a) for a in nucleon.xdm(ns, jnp.asarray(dm[:, 0])))
    frac = (xp / (xp + xn)).mean()
    assert abs((tg == 0).mean() - frac) < 4 * np.sqrt(frac * (1 - frac) / len(tg))
    text = tmp_path / "ev.dat"
    output.write_text(res, text)
    names = {ln.split()[0] for ln in text.read_text().splitlines() if ln and ln[0].isalpha()}
    assert {"proton", "DM", "Recoil_DM"} <= names and "electron" not in names


def test_empty_window_drops_the_dm(tmp_path):
    # a kinetic window above what most DM can give: rows with an empty E_f window never scatter
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel="NCE_nucleon", max_dm_energy=30,
                 min_scatter_energy=1.5, max_scatter_energy=2.0)
    ns = pipeline.setup(parse_card(path))[1]
    res = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=4)
    c = res["candidates"]
    E = c["dm"][:, 0]
    hi = E - 1.5
    lo_p = np.maximum(np.array([nucleon.efmin(float(e), M, MASS_PROTON) for e in E]), E - 2.0)
    live = c["prob"] > 0
    assert not (c["ang_ok"] & (hi < lo_p) & (c["target"] == 0)).any()
    assert (live & ~c["ang_ok"]).any()  # some DM are dropped
    assert ns.t_min == 1.5


def test_coherent_form_factor_and_cross_section():
    A = np.array([1.0, 12.0, 40.0])
    q = np.array([0.0, 0.05, 0.2])
    host = np.array([[nucleon.coherent_form_factor(float(x), float(a)) for x in q] for a in A])
    assert (host[:, 0] == 1).all() and (np.diff(host, axis=1) < 0).all()  # 1 at q = 0, falling
    dev = np.asarray(nucleon.coherent_form_factor(jnp.asarray(np.tile(q, 3)), jnp.asarray(np.repeat(A, 3))))
    np.testing.assert_allclose(dev.reshape(3, 3), host, rtol=1e-13)
    # at small momentum transfer the nucleus scatters as Z^2 point charges (coherent enhancement)
    E, Edm = 1.0, 1.0 - 1e-6
    mass = 6 * MASS_NEUTRON + 6 * MASS_PROTON
    pt = nucleon.dsigma_atom(E, Edm, M, MV, ALD, KAP, mass)
    assert nucleon.dsigma_coherent(E, Edm, M, MV, ALD, KAP, 12.0, 6.0) == pytest.approx(36 * pt, rel=3e-3)


def test_coherent_events(tmp_path):
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel="NCE_nucleon", coherent="true",
                 max_dm_energy=30, min_scatter_energy=0.0001, max_scatter_energy=0.05)
    card = parse_card(path)
    ns = pipeline.setup(card)[1]
    assert ns.coherent and ns.sig.shape[0] == len(card.materials) == 2
    np.testing.assert_allclose(np.asarray(ns.mass), [m.mass for m in card.materials])  # the card's masses
    np.testing.assert_allclose(np.asarray(ns.A), [12, 1]) and np.testing.assert_allclose(np.asarray(ns.Z), [6, 1])
    res = pipeline.run(path, 16 * rng.BLOCK, seed=4, batch=4)
    c = res["candidates"]
    ok = c["ang_ok"]
    assert ok.sum() > 20
    n4, dm, r4, tg = c["electron"][ok], c["dm"][ok], c["recoil_dm"][ok], c["target"][ok]
    m = np.asarray(ns.mass)[tg]
    np.testing.assert_allclose(n4[:, 0] ** 2 - (n4[:, 1:] ** 2).sum(1), m * m, rtol=1e-9)
    np.testing.assert_allclose(n4[:, 1:] + r4[:, 1:], dm[:, 1:], atol=1e-9)
    T = n4[:, 0] - m
    assert (T >= 0.0001 * (1 - 1e-6)).all() and (T <= 0.05 * (1 + 1e-6)).all()
    # the material split follows sigma_i n_i, here carbon's Z^2 against hydrogen's 1
    parts = [np.asarray(x) for x in nucleon.xdm(ns, jnp.asarray(dm[:, 0]))]
    frac = (parts[0] / (parts[0] + parts[1])).mean()
    assert abs((tg == 0).mean() - frac) < 4 * np.sqrt(frac * (1 - frac) / len(tg)) + 1e-9
    text = tmp_path / "ev.dat"
    output.write_text(res, text)
    names = {ln.split()[0] for ln in text.read_text().splitlines() if ln and ln[0].isalpha()}
    assert "Carbon" in names and "proton" not in names
    assert output._targets(res)[0] == ("Carbon", card.materials[0].mass, 1000060120)


def test_t_forms_equal_the_stock_forms():
    # float32's recoil works in T = E - E_f; in float64 its expressions equal stock's E_f forms
    E = jnp.asarray([0.3, 2.0, 9.0])
    T = jnp.asarray([2e-5, 3e-3, 0.4])
    for coherent, A, Z, mN in ((False, 1.0, 1.0, MASS_PROTON), (False, 1.0, 0.0, MASS_NEUTRON),
                               (True, 12.0, 6.0, 11.2593), (True, 40.0, 18.0, 37.2155)):
        if coherent:
            got = nucleon.dsigma_coherent_T(E, T, M, MV, ALD, KAP, A, Z)
            ref = nucleon.dsigma_coherent(E, E - T, M, MV, ALD, KAP, A, Z)
        else:
            f1, f2, m = (nucleon.F1P, nucleon.F2P, MASS_PROTON) if Z == 1 else (nucleon.F1N, nucleon.F2N, MASS_NEUTRON)
            got = nucleon._dsigma_T(f1, f2, m, E, T, M, MV, ALD, KAP)
            ref = (nucleon.dsigma_p if Z == 1 else nucleon.dsigma_n)(E, E - T, M, MV, ALD, KAP)
        # stock's form loses (E - E_f) to rounding: relative error up to eps E / T
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-9)
        lo, hi = nucleon.t_window(E, M, mN, 1e-5, 0.5)
        np.testing.assert_allclose(np.asarray(lo), np.asarray(E - nucleon.scat_max(E, 1e-5)), rtol=1e-9)
        np.testing.assert_allclose(np.asarray(hi), np.asarray(E - nucleon.scat_min(E, M, mN, 0.5)), rtol=1e-9)
        np.testing.assert_allclose(np.asarray(nucleon.recoil_angle_T(E, T, M, mN)),
                                   np.asarray(nucleon.ef_to_n_theta(E, E - T, M, mN)), rtol=1e-6)


def test_coherent_form_factor_float32():
    # float32's T path uses the series below x = 0.3: within float32 rounding of float64's j1 form and never above 1,
    # down to T -> 0 (stock's default min_scatter_energy 0), where the j1 form cancels (F up to ~3 in float32)
    for A, mN in ((1.0, 0.945778), (12.0, 11.2593), (40.0, 37.2155)):
        T = np.concatenate([[0.0], np.geomspace(1e-14, 1e-2, 2001)])
        q64 = np.sqrt(2 * mN * T)
        # the reference is the series in float64 (exact to 1e-10 below x = 0.3): stock's j1 form also cancels in
        # float64, below x ~ 1e-4 (T ~ 1e-14 GeV), where it is 1.0002
        ref = np.asarray(nucleon.coherent_form_factor_f32(jnp.asarray(q64), A))
        x = q64 * float(nucleon.radius(A))
        ok = x > 1e-3
        np.testing.assert_allclose(np.asarray(nucleon.coherent_form_factor(jnp.asarray(q64), A))[ok], ref[ok],
                                   rtol=1e-9, atol=1e-12)
        q32 = jnp.sqrt(jnp.float32(2 * mN) * jnp.asarray(T, dtype=jnp.float32))
        got = nucleon.coherent_form_factor_f32(q32, jnp.float32(A))
        assert got.dtype == jnp.float32
        got = np.asarray(got, dtype=np.float64)
        assert (got <= 1).all() and np.abs(got - ref).max() < 2e-5
        j1 = np.asarray(nucleon.coherent_form_factor(q32, jnp.float32(A)), dtype=np.float64)
        assert np.abs(j1 - ref).max() > 0.1  # what the series replaces
    E, T = jnp.asarray([2.0, 9.0], dtype=jnp.float32), jnp.asarray([0.0, 1e-12], dtype=jnp.float32)
    d = np.asarray(nucleon.dsigma_coherent_T(E, T, M, MV, ALD, KAP, 12.0, 6.0), dtype=np.float64)
    ref = np.asarray(nucleon.dsigma_coherent_T(jnp.asarray([2.0, 9.0]), jnp.asarray([0.0, 1e-12]), M, MV, ALD, KAP,
                                               12.0, 6.0))
    np.testing.assert_allclose(d, ref, rtol=1e-5)


def test_recoil_energy_from_momentum():
    m, T = 37.2155, np.array([1e-5, 1e-3, 0.01])
    p = np.sqrt(T * (T + 2 * m))
    np.testing.assert_allclose(output.recoil_energy(np.column_stack([p, 0 * p, 0 * p]), np.full(3, m)) - m, T,
                               rtol=1e-9)


@pytest.mark.parametrize("material", ["carbon", "argon"])
def test_coherent_float32_keeps_the_recoil(tmp_path, material):
    # float32 runs (own process): finite recoils inside the window, T (from the momentum) distributed as in float64
    import os
    import subprocess
    import sys
    from scipy import stats
    from bdnmc_jax import shards
    keys = dict(signal_channel="NCE_nucleon", coherent="true", max_dm_energy=30, min_scatter_energy=1e-5,
                max_scatter_energy=0.01)
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", **keys)
    if material == "argon":
        lines = path.read_text().splitlines()
        i = next(j for j, ln in enumerate(lines) if ln.startswith("material"))
        path.write_text("\n".join(lines[:i] + ["material Argon", "number_density 2.11e22", "proton_number 18",
                                               "neutron_number 22", "electron_number 18", "mass 37.2155"]) + "\n")
    runs = {}
    for prec in ("float32", "float64"):
        out = tmp_path / f"{prec}.npz"
        subprocess.run([sys.executable, str(ROOT / "validation" / "run_port.py"), str(path), str(8 * rng.BLOCK), "0",
                        "8", str(out), "--seed", "5" if prec == "float32" else "6"],
                       env=os.environ | {"BDNMC_JAX_PRECISION": prec}, check=True, capture_output=True)
        runs[prec] = shards.load(out)
    T = {}
    for prec, res in runs.items():
        c = res["candidates"]
        ok = c["ang_ok"]
        assert ok.sum() > 200 and np.isfinite(c["electron"][ok]).all()
        m = output.target_masses(res)[ok]
        T[prec] = output.recoil_energy(c["electron"][ok, 1:], m) - m
        assert (T[prec] >= 1e-5 * (1 - 1e-4)).all() and (T[prec] <= 0.01 * (1 + 1e-4)).all()
    assert runs["float32"]["candidates"]["electron"].dtype == np.float32
    # independent seeds: the T spectra agree (unweighted rows; the weights are each run's own probabilities)
    assert stats.ks_2samp(T["float32"], T["float64"]).pvalue > 1e-3


def test_baryonic_cross_sections():
    E = np.array([0.3, 2.0, 8.0])
    T = np.array([0.05, 0.2, 1.0])
    for f, fT, F1, F2, mN in ((nucleon.dsigma_p_baryonic, nucleon._dsigma_T_b, nucleon.F1Pb, nucleon.F2Pb, MASS_PROTON),
                              (nucleon.dsigma_n_baryonic, nucleon._dsigma_T_b, nucleon.F1Nb, nucleon.F2Nb, MASS_NEUTRON)):
        host = np.array([f(float(a), float(a - t), M, MV, ALD, KAP) for a, t in zip(E, T)])
        assert (host > 0).all()
        np.testing.assert_allclose(np.asarray(f(jnp.asarray(E), jnp.asarray(E - T), M, MV, ALD, KAP)), host, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(fT(F1, F2, mN, jnp.asarray(E), jnp.asarray(T), M, MV, ALD, KAP)), host,
                                   rtol=1e-9)
    # the couplings: gu - gd = -kappa sqrt(4 pi alpha), and at q^2 = 0 the proton's F1 is 2 gu + gd (its charge of
    # quarks: F1P(0) = 1, F1N(0) = 0)
    assert nucleon.gu(ALD, KAP) - nucleon.gd(ALD, KAP) == pytest.approx(-KAP * np.sqrt(4 * np.pi / 137.035999074),
                                                                        rel=1e-12)
    assert nucleon.F1Pb(0.0, ALD, KAP) == pytest.approx(2 * nucleon.gu(ALD, KAP) + nucleon.gd(ALD, KAP), rel=1e-12)
    # coherent: A^2 (not Z^2) and alpha_D^2 (no kappa)
    a = nucleon.dsigma_coherent_baryonic(1.0, 1.0 - 1e-6, M, MV, ALD, KAP, 12.0, 6.0)
    b = nucleon.dsigma_coherent_baryonic(1.0, 1.0 - 1e-6, M, MV, ALD, 2 * KAP, 12.0, 6.0)
    assert a == b
    np.testing.assert_allclose(np.asarray(nucleon.dsigma_coherent_T(jnp.asarray([1.0]), jnp.asarray([1e-6]), M, MV, ALD,
                                                                    KAP, 12.0, 6.0, True)), a, rtol=1e-9)


@pytest.mark.parametrize("coherent", [False, True])
def test_baryonic_events(tmp_path, coherent):
    keys = dict(signal_channel="NCE_nucleon_baryonic", max_dm_energy=30)
    keys |= dict(coherent="true", min_scatter_energy=1e-4, max_scatter_energy=0.05) if coherent else dict(
        min_scatter_energy=0.05, max_scatter_energy=2.0)
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", **keys)
    ns = pipeline.setup(parse_card(path))[1]
    assert ns.baryonic and ns.coherent == coherent
    res = pipeline.run(path, 8 * rng.BLOCK, seed=6, batch=4)
    c = res["candidates"]
    ok = c["ang_ok"]
    assert ok.sum() > 20 and res["se_weighted"] > 0
    n4, dm, r4 = c["electron"][ok], c["dm"][ok], c["recoil_dm"][ok]
    np.testing.assert_allclose(n4[:, 1:] + r4[:, 1:], dm[:, 1:], atol=1e-9)
    # the baryonic signal differs from the kinetic-mixing one at the same card
    km = pipeline.setup(parse_card(_card(tmp_path, path, signal_channel="NCE_nucleon")))[1]
    assert not km.baryonic and not np.allclose(np.asarray(km.sig), np.asarray(ns.sig))
