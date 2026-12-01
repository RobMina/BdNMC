"""Pion_Inelastic (Delta production, Delta -> N pi): the cross section and kinematics on host scalars and device
arrays, stock's tables (the grid from E_min + dE, shifted onto E_min by Linear_Interpolation), the variants, and the
pipeline's events (four-momentum conservation through the Delta and its decay, the pion cuts, the nucleon and
charge split, text and HEPEVT output, float32)."""
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import output, pion_inelastic as pin, pipeline, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "phase0" / "cards" / "ref"
M, MV, KAP, ALD = 0.005, 0.1, 1e-3, 0.1
FF = pin.form_factor(host=True)
FF_DEV = pin.form_factor()


def _card(tmp_path, src, name="p.dat", **keys):
    lines = src.read_text().splitlines()
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:
            lines.append(f"{k} {v}")
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def test_host_and_device_agree():
    E = np.array([0.6, 2.0, 8.0, 25.0])
    for mN in (MASS_PROTON, MASS_NEUTRON):
        lo = np.array([pin.er_min(float(e), M, mN) for e in E])
        hi = np.array([pin.er_max(float(e), M, mN) for e in E])
        assert (hi > lo).all() and (lo > pin.MDELTA).all()
        np.testing.assert_allclose(np.asarray(pin.er_min(jnp.asarray(E), M, mN)), lo, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(pin.er_max(jnp.asarray(E), M, mN)), hi, rtol=1e-13)
        ER = lo + 0.37 * (hi - lo)
        host = np.array([pin.dsigma(float(a), float(b), M, MV, ALD, KAP, mN, FF, 2 / 3) for a, b in zip(E, ER)])
        assert (host > 0).all()
        dev = np.asarray(pin.dsigma(jnp.asarray(E), jnp.asarray(ER), M, MV, ALD, KAP, mN, FF_DEV, 2 / 3))
        np.testing.assert_allclose(dev, host, rtol=1e-12)
        th = np.array([pin.er_to_theta(float(a), float(b), M, mN) for a, b in zip(E, ER)])
        np.testing.assert_allclose(np.asarray(pin.er_to_theta(jnp.asarray(E), jnp.asarray(ER), M, mN)), th, rtol=1e-12)
    # G_M: the file's values at its nodes, 0 above its last Q^2 and below its first
    q2_min, q2_max, vals = pin.load_form_factor()
    assert pin.GM(q2_min, FF) == vals[0] and pin.GM(q2_max + 1e-9, FF) == 0.0 and pin.GM(-1e-3, FF) == 0.0
    assert pin.GM(q2_min + 7 * FF.q2_res, FF) == pytest.approx(vals[7], rel=1e-12)


def test_theta_uses_the_neutron_mass():
    # stock's Er_to_theta writes mn in two terms: on a neutron the window's ends are forward (cos 1), on a proton not
    for E in (1.0, 3.0, 20.0):
        for mN, forward in ((MASS_NEUTRON, True), (MASS_PROTON, False)):
            for ER in (pin.er_min(E, M, mN), pin.er_max(E, M, mN)):
                x = pin.er_to_cos(E, ER, M, mN)
                assert (abs(1 - x) < 1e-9) == forward and x < 1 + 1e-9


def test_tables_and_grid():
    e0 = max(M + 0.001, pin.edm_kinetic_min(M, MASS_NEUTRON), pin.edm_kinetic_min(M, MASS_PROTON))
    grid, sig, mx = pin.tables(M, MV, ALD, KAP, e0, 3.0, 0.1, FF, 2 / 3)
    # the grid starts one step above E_min, by repeated addition
    assert grid[0] == e0 + 0.1 and np.all(np.diff(grid) > 0.0999) and grid[-1] <= 3.0
    # a table point against dense sampling: the integral and the maximum
    j = len(grid) // 2
    E = float(grid[j])
    # (dsigma has kinks where G_M's interpolation does: stock's double-exponential rule at precision 1e-4 is within
    # 5e-6 to 1.8e-4 of the integral there, validation/pion_table_accuracy.py; a 4e5-point trapezoid within 1e-5)
    for i, mN in enumerate((MASS_PROTON, MASS_NEUTRON)):
        x = np.linspace(pin.er_min(E, M, mN), pin.er_max(E, M, mN), 400_001)
        f = np.asarray(pin.dsigma(jnp.full(x.shape, E), jnp.asarray(x), M, MV, ALD, KAP, mN, FF_DEV, 2 / 3))
        assert sig[i, j] == pytest.approx(np.trapezoid(f, x), rel=5e-4)
        assert mx[i, j] == pytest.approx(f.max(), rel=1e-6)


def test_variants(tmp_path):
    keys = dict(max_dm_energy=12, min_scatter_energy=0.0, max_scatter_energy=10.0)
    sc = {v: pipeline.setup(parse_card(_card(tmp_path, REF / "he_pi0_cuboid_m005.dat", f"{v}.dat",
                                             signal_channel=v, **keys)))[1] for v in pin.VARIANTS}
    a, b, c = (sc[v] for v in ("Pion_Inelastic", "Inelastic_Delta_to_Gamma", "Pion_Inelastic_Charged"))
    # stock's constructor overwrites the photon final state: Delta_to_Gamma is Pion_Inelastic
    np.testing.assert_array_equal(np.asarray(a.sig), np.asarray(b.sig))
    assert not a.charged and c.charged
    # the charged variant's branching is 1, not 2/3
    np.testing.assert_allclose(np.asarray(c.sig), 1.5 * np.asarray(a.sig), rtol=1e-12)
    # below Edmmin nothing scatters
    E = jnp.asarray([a.e_min * 0.999, a.e_min + 0.3])
    p = np.asarray(pin.scatter_probability(a, E, jnp.asarray([1.0, 1.0])))
    assert p[0] == 0 and p[1] > 0


@pytest.mark.parametrize("variant", ["Pion_Inelastic", "Pion_Inelastic_Charged"])
def test_events(tmp_path, variant):
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel=variant, max_dm_energy=30,
                 min_scatter_energy=0.05, max_scatter_energy=3.0)
    sc = pipeline.setup(parse_card(path))[1]
    res = pipeline.run(path, 8 * rng.BLOCK, seed=4, batch=4)
    c = res["candidates"]
    ok = c["ang_ok"]
    assert ok.sum() > 50 and res["se_weighted"] > 0
    dm, r4, d4, n4, p4, sp = (np.asarray(c[k])[ok] for k in ("dm", "recoil_dm", "delta", "nucleon", "electron",
                                                              "species"))
    np.testing.assert_allclose(d4[:, 1:] + r4[:, 1:], dm[:, 1:], atol=1e-9)  # DM = Recoil_DM + Delta
    np.testing.assert_allclose(n4 + p4, d4, atol=1e-9)  # Delta -> N pi
    m2 = lambda v: v[:, 0] ** 2 - (v[:, 1:] ** 2).sum(1)  # noqa: E731
    np.testing.assert_allclose(np.sqrt(m2(d4)), pin.MDELTA, rtol=1e-9)
    table = np.array([s[4] for s in pin.SPECIES])
    np.testing.assert_allclose(np.sqrt(np.maximum(m2(p4), 0)), table[sp], atol=1e-6)
    ke = p4[:, 0] - table[sp]
    assert (ke > 0.05).all() and (ke < 3.0).all()
    # proton share as the cross sections weigh it; charged pions a third of the time in the charged variant
    xp, xn = (np.asarray(v) for v in pin.xdm(sc, jnp.asarray(dm[:, 0])))
    struck = sp % 2
    assert abs((struck == 0).mean() - (xp / (xp + xn)).mean()) < 4 * np.sqrt(0.25 / len(sp))
    frac = (sp >= 2).mean()
    if variant == "Pion_Inelastic":
        assert frac == 0
    else:
        assert abs(frac - 1 / 3) < 4 * np.sqrt(2 / 9 / len(sp))
    text = tmp_path / "events.dat"
    output.write_text(res, text)
    lines = [ln.split() for ln in text.read_text().splitlines() if ln and ln[0].isalpha()]
    names = [ln[0] for ln in lines]
    assert {"DM", "Recoil_DM", "Delta", "pi0"} <= set(names) and "electron" not in names
    i = names.index("Recoil_DM")
    assert names[i + 1] == "Delta" and names[i + 2] in ("Proton", "Neutron") and names[i + 3] in ("pi0", "pi+", "pi-")
    # the text reads back through the stock-event parser: one pion, Delta and nucleon per accepted DM
    sys.path.insert(0, str(ROOT / "validation"))
    from extract_stock import extract
    acc = np.asarray(res["accepted_mask"])
    back = extract(text)
    assert len(back["electron"]) == len(back["delta"]) == len(back["nucleon"]) == acc.sum() > 0
    assert set(back["pion_name"]) <= {"pi0", "pi+", "pi-"}
    np.testing.assert_allclose(np.sort(back["electron"][:, 0]), np.sort(np.asarray(c["electron"])[acc][:, 0]),
                               rtol=1e-9)
    hep = tmp_path / "events.hepevt"
    n_ev = output.write_hepevt(res, hep, per_interaction=True)
    head = [ln for ln in hep.read_text().splitlines() if len(ln.split()) == 2]
    assert n_ev == acc.sum() and all(ln.split()[1] == "3" for ln in head)


def test_float32_events(tmp_path):
    # a float32 run (own process): finite, four-momentum kept, the pion spectrum as float64's
    from scipy import stats
    from bdnmc_jax import shards
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel="Pion_Inelastic_Charged",
                 max_dm_energy=30, min_scatter_energy=0.0, max_scatter_energy=10.0)
    runs = {}
    for prec in ("float32", "float64"):
        out = tmp_path / f"{prec}.npz"
        subprocess.run([sys.executable, str(ROOT / "validation" / "run_port.py"), str(path), str(8 * rng.BLOCK), "0",
                        "8", str(out), "--seed", "5" if prec == "float32" else "6"],
                       env=os.environ | {"BDNMC_JAX_PRECISION": prec}, check=True, capture_output=True)
        runs[prec] = shards.load(out)
    assert runs["float32"]["candidates"]["electron"].dtype == np.float32
    E = {}
    for prec, res in runs.items():
        c = res["candidates"]
        ok = np.asarray(c["ang_ok"])
        p4, n4, d4 = (np.asarray(c[k], np.float64)[ok] for k in ("electron", "nucleon", "delta"))
        assert np.isfinite(p4).all() and np.isfinite(n4).all()
        np.testing.assert_allclose(n4 + p4, d4, atol=1e-4 if prec == "float32" else 1e-9)
        E[prec] = p4[:, 0]
    assert stats.ks_2samp(E["float32"], E["float64"]).pvalue > 1e-3


def test_rows_just_above_threshold_finish(tmp_path):
    # a DM just above E_min (the proton's threshold): the proton's window and dsigma go to 0 while the shifted
    # table's bar does not (acceptance ~1e-5 here); the second stage still samples ER inside the window
    path = _card(tmp_path, REF / "mb_pi0_m005.dat", signal_channel="Pion_Inelastic")
    sc = pipeline.setup(parse_card(path))[1]
    E = np.r_[np.full(48, sc.e_min * (1 + 1e-7)), np.linspace(sc.e_min + 0.2, 8.0, 208)]
    p = np.sqrt(E ** 2 - M ** 2)
    dm = jnp.asarray(np.stack([E, 0 * E, 0 * E, p], axis=-1))
    keys = [jax.random.fold_in(jax.random.key(3), i) for i in range(5)]
    pi4, r4, d4, n4, species, ok, done = pin.recoil(sc, *keys, dm, jnp.ones(len(E), bool))
    assert np.asarray(done).all()
    mN = np.where(np.asarray(species) % 2 == 0, MASS_PROTON, MASS_NEUTRON)
    ER = np.asarray(d4)[:, 0]
    lo = np.array([pin.er_min(float(e), M, m) for e, m in zip(E, mN)])
    hi = np.array([pin.er_max(float(e), M, m) for e, m in zip(E, mN)])
    assert ((ER >= lo * (1 - 1e-12)) & (ER <= hi * (1 + 1e-12))).all()
    assert (np.asarray(species)[:48] % 2 == 0).any()  # some of the near-threshold rows struck a proton


def test_delta_energy_follows_stocks_law(tmp_path):
    # the port proposes on [ER_min, er_support_max] with several proposals per round; stock proposes on the whole
    # window [ER_min, ER_max] one at a time: the same law, min(max(dsigma, 0), bar) on the window
    from scipy import stats
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", signal_channel="Pion_Inelastic", max_dm_energy=80)
    sc = pipeline.setup(parse_card(path))[1]
    E0, n = 60.0, 8192
    assert pin.er_support_max(MASS_PROTON, FF) < pin.er_max(E0, M, MASS_PROTON)  # the support is cut here
    x_cut = pin.er_support_max(MASS_PROTON, FF)
    assert pin.dsigma(E0, x_cut * (1 + 1e-9), M, MV, ALD, KAP, MASS_PROTON, FF, 2 / 3) == 0.0
    assert pin.dsigma(E0, x_cut * (1 - 1e-3), M, MV, ALD, KAP, MASS_PROTON, FF, 2 / 3) != 0.0
    E = np.full(n, E0)
    dm = jnp.asarray(np.stack([E, 0 * E, 0 * E, np.sqrt(E ** 2 - M ** 2)], axis=-1))
    keys = [jax.random.fold_in(jax.random.key(11), i) for i in range(5)]
    _, _, d4, _, species, _, done = pin.recoil(sc, *keys, dm, jnp.ones(n, bool))
    assert np.asarray(done).all()
    for row, mN in ((0, MASS_PROTON), (1, MASS_NEUTRON)):
        ER = np.asarray(d4)[np.asarray(species) == row, 0]
        lo, hi = pin.er_min(E0, M, mN), pin.er_max(E0, M, mN)
        x = np.linspace(lo, hi, 2_000_001)
        f = np.asarray(pin.dsigma(jnp.full(x.shape, E0), jnp.asarray(x), M, MV, ALD, KAP, mN, FF_DEV, sc.branch))
        bar = max(f[0], float(pin.interpolate(sc, sc.mx, jnp.asarray([E0]), jnp.asarray([row]))[0]))
        dens = np.minimum(np.maximum(f, 0), bar)
        cdf = np.r_[0, np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(x))]
        cdf /= cdf[-1]
        assert stats.kstest(ER, lambda v: np.interp(v, x, cdf)).pvalue > 1e-3
