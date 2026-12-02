"""Pseudoscalar_Mediator: the electron cross sections (the antiderivative against the integral, the float32 form,
the bar), the pseudoscalar brem (rate, the window's refusals), the pipeline's events (both DM tested, the recoil's
kinematics and window) and the refusals."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

import bdnmc_jax  # noqa: F401
from bdnmc_jax import pipeline, pseudoscalar as ps, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_ELECTRON as Me

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "phase0" / "cards" / "smoke" / "ps_brem.dat"
MCHI, MA, GCHI, GQ, GE = 0.005, 0.1, 1.0, 1e-3, 1e-3


def _card(tmp_path, **keys):
    lines = CARD.read_text().splitlines()
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:
            lines.append(f"{k} {v}")
    path = tmp_path / "ps.dat"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_cross_sections():
    sc = ps.PseudoscalarElectron(MCHI, MA, GCHI, GE, 0.035, 120.0)
    for E in (0.5, 3.0, 30.0):
        lo, hi = float(ps.scat_min(sc, jnp.asarray(E))), float(ps.scat_max(sc, jnp.asarray(E)))
        assert hi > lo
        # sigma_Ef is the antiderivative of dsigma: sigma_tot is dsigma's integral over the window
        num = integrate.quad(lambda x: ps.dsigma(E, x, MCHI, MA, GCHI, GE), lo, hi, epsrel=1e-11, limit=200)[0]
        assert float(ps.sigma_tot(sc, jnp.asarray(E))) == pytest.approx(num, rel=1e-8)
        # the float32 form of the difference equals stock's in float64
        assert float(ps._sigma_difference(E, hi, lo, MCHI, MA, GCHI, GE)) == pytest.approx(num, rel=1e-9)
        # dsigma rises with E_f: the bar max(dsigma(E_f max), dsigma(E_f min)) is its maximum (nothing clipped)
        x = np.linspace(lo, hi, 1001)
        f = np.asarray(ps.dsigma(jnp.full(x.shape, E), jnp.asarray(x), MCHI, MA, GCHI, GE))
        assert np.all(np.diff(f) > 0) and f.max() == pytest.approx(max(f[0], f[-1]), rel=1e-14)
    # an empty window (E_f max below the card's minimum) gives sigma_tot < 0 and probability 0
    E = jnp.asarray([0.006])
    assert float(ps.scat_max(sc, E)[0]) < float(ps.scat_min(sc, E)[0])
    assert float(ps.scatter_probability(sc, E, jnp.asarray([1.0]), 1e23)[0]) == 0.0


def test_brem_rate_and_window():
    dist = ps.PseudoscalarBrem(120.0, 0.1, 0.9, 0.0, 1.0, g_quark=GQ)
    rate = dist.v_prod_rate(None, MA)
    # stock's Simpson rule on 200 x 200 steps against an adaptive integral of the same function (pT in the pT^2 slot)
    ref = integrate.dblquad(lambda pt, z: float(ps.d2N(z, pt, 120.0, MA, GQ)), 0.1, 0.9, 0.0, 1.0,
                            epsabs=0, epsrel=1e-9)[0]
    assert rate == pytest.approx(ref, rel=1e-6)
    # the sampler's shape is d2N without its constant factors
    z, pt = jnp.asarray([0.2, 0.7]), jnp.asarray([0.1, 0.8])
    ratio = np.asarray(dist.shape(z, pt, MA)) / np.asarray(ps.d2N(z, pt, 120.0, MA, GQ))
    assert ratio[0] == pytest.approx(ratio[1], rel=1e-12)
    with pytest.raises(ValueError):
        ps.PseudoscalarBrem(120.0, 0.5, 0.2, 0.0, 1.0, g_quark=GQ).check()


def test_refusals(tmp_path):
    with pytest.raises(NotImplementedError, match="neutrinos"):
        pipeline.setup(parse_card(_card(tmp_path, dark_mediator_mass=0.008)))
    with pytest.raises(NotImplementedError, match="signal channel"):
        pipeline.setup(parse_card(_card(tmp_path, signal_channel="NCE_nucleon")))
    lines = [ln for ln in CARD.read_text().splitlines() if not ln.startswith("production_distribution")]
    (tmp_path / "nodist.dat").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="beam distribution"):
        pipeline.setup(parse_card(tmp_path / "nodist.dat"))
    lines = [ln for ln in CARD.read_text().splitlines() if not ln.startswith("g_chi")]
    (tmp_path / "nog.dat").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="g_chi"):
        pipeline.setup(parse_card(tmp_path / "nog.dat"))


def test_events(tmp_path):
    path = _card(tmp_path)
    det, sc, chans = pipeline.setup(parse_card(path))
    ch = chans[0]
    assert ch.kind == "brem" and ch.both_dm and ch.vnum > 0
    res = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=4)
    c = res["candidates"]
    ok = np.asarray(c["ang_ok"])
    assert ok.sum() > 50 and res["se_weighted"] > 0
    # both DM of a trial can reach the detector (no short-circuit)
    trial = np.asarray(c["block"]).astype(np.int64) * rng.BLOCK + np.asarray(c["trial"])
    assert (np.unique(trial, return_counts=True)[1] == 2).any()
    e4, r4, dm = (np.asarray(c[k])[ok] for k in ("electron", "recoil_dm", "dm"))
    np.testing.assert_allclose(e4[:, 1:] + r4[:, 1:], dm[:, 1:], atol=1e-9)
    # on shell: E = sqrt(m_e^2 + p^2) (E^2 - p^2 would cancel: E / m_e is up to ~1e5 here)
    np.testing.assert_allclose(e4[:, 0], np.sqrt(Me ** 2 + (e4[:, 1:] ** 2).sum(1)), rtol=1e-14)
    E = jnp.asarray(dm[:, 0])
    hi, lo = np.asarray(ps.scat_max(sc, E)), np.asarray(ps.scat_min(sc, E))
    assert ((e4[:, 0] >= lo * (1 - 1e-12)) & (e4[:, 0] <= hi * (1 + 1e-12))).all()
    # each row's probability is stock's L x 100 x 3.89e-28 x sigma_tot x n_e
    e_dens = sum(m.electron_number * m.number_density for m in parse_card(path).materials)
    Ea, La = jnp.asarray(np.asarray(c["dm"])[:, 0]), np.asarray(c["L"])
    p = np.asarray(ps.scatter_probability(sc, Ea, jnp.asarray(La), e_dens))
    # sigma_tot is sigma_Ef(hi) - sigma_Ef(lo), which cancels for narrow windows: the compiled block and this eager
    # evaluation round differently, so the bound is on the size of the two terms (as in V0)
    terms = np.abs(np.asarray(ps.sigma_Ef(Ea, ps.scat_max(sc, Ea), MCHI, MA, GCHI, GE))) + np.abs(
        np.asarray(ps.sigma_Ef(Ea, ps.scat_min(sc, Ea), MCHI, MA, GCHI, GE)))
    scale = 100 * La * 3.89e-28 * e_dens * terms
    assert (np.abs(np.asarray(c["prob"]) - p) <= 1e-13 * scale).all()


def test_text_output(tmp_path):
    # stock's lines for this model (a patched-stock run of the same card): an unnamed massless beam proton with
    # p = sqrt(E_beam^2 - m_p^2), Pseudoscalar, then DM, Recoil_DM, Electron per accepted DM; the Summary's model
    # report is m_a m_chi g_chi g_quark g_e
    import sys
    from bdnmc_jax import output
    from bdnmc_jax.constants import MASS_PROTON
    path = _card(tmp_path)
    res = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=4)
    text, summ = tmp_path / "events.dat", tmp_path / "summary.dat"
    n = output.write_text(res, text, summ)
    lines = text.read_text().splitlines()
    first = lines.index("event 1")
    beam, med = lines[first + 1], lines[first + 2]
    assert beam.startswith(" ") and med.split()[0] == "Pseudoscalar" and float(med.split()[5]) == MA
    pb = np.sqrt(120.0 ** 2 - MASS_PROTON ** 2)
    np.testing.assert_allclose([float(v) for v in beam.split()[:5]], [pb, 0, 0, pb, 0], rtol=1e-9)
    names = {ln.split()[0] for ln in lines if ln and ln[0].isalpha()}
    assert {"Pseudoscalar", "DM", "Recoil_DM", "Electron"} <= names and "electron" not in names
    summary = [ln for ln in lines if ln.startswith(" Summary")][0].split()
    assert [float(v) for v in summary[2:7]] == [MA, MCHI, GCHI, GQ, GE] and summary[7] == "NCE_electron"
    assert summ.read_text().splitlines()[1].startswith(" 0.1 0.005 1 0.001 0.001 ")  # the empty channel name
    sys.path.insert(0, str(ROOT / "validation"))
    from extract_stock import extract
    back = extract(text)
    acc = np.asarray(res["accepted_mask"])
    assert len(back["electron"]) == acc.sum() and n > 0
    np.testing.assert_allclose(np.sort(back["electron"][:, 0]), np.sort(np.asarray(res["candidates"]["electron"])[acc][:, 0]),
                               rtol=1e-9)
    # the parent is the Pseudoscalar line, as the port's `parent` (the mediator) for a brem channel
    assert np.all(back["parent"][:, 0] > 0)


@pytest.mark.parametrize("ma, mchi, emin, emax", [(1.0, 0.005, 0.035, 120.0), (0.1, 0.02, 0.035, 120.0),
                                                  (0.1, 0.005, 0.5, 5.0)])
def test_float32_terms(tmp_path, ma, mchi, emin, emax):
    # E2fMax, sigma_tot and the electron's angle in float32 (own process) against float64: stock's forms are 1 %
    # (E2fMax at 100 GeV), 7 % (sigma_tot, heavy mediator) and 100 % (the angle near the window top) off in float32
    import os
    import subprocess
    import sys
    script = ROOT / "validation" / "ps_float32_terms.py"
    t = {}
    for prec in ("float32", "float64"):
        out = tmp_path / f"{prec}.npz"
        subprocess.run([sys.executable, str(script), "--ma", str(ma), "--mchi", str(mchi), "--emin", str(emin),
                        "--emax", str(emax), "--dump", str(out)], check=True,
                       env={**os.environ, "BDNMC_JAX_PRECISION": prec})
        t[prec] = dict(np.load(out))
    assert t["float32"]["E2fMax"].dtype == np.float32 and t["float64"]["E2fMax"].dtype == np.float64
    for k, tol in (("E2fMax", 1e-6), ("sigma_tot", 2e-5), ("theta(0.999 top)", 1e-4), ("theta(1/4)", 1e-5)):
        a, b = t["float32"][k].astype(float), t["float64"][k]
        ok = np.isfinite(b) & (b > 0)
        # the sigma_tot and quarter-window angle bounds leave out near-empty windows (hi - lo below 1 % of lo, DM
        # just above threshold), where float32's resolution of hi - lo (and of E2fMax - E_f) is the limit (7e-5 at
        # hi - lo = 6.5e-4 lo)
        if k in ("sigma_tot", "theta(1/4)"):
            E = np.geomspace(0.5, 110.0, len(b))
            sc = ps.PseudoscalarElectron(mchi, ma, 1.0, 1e-3, emin, emax)
            hi, lo = np.asarray(ps.scat_max(sc, jnp.asarray(E))), np.asarray(ps.scat_min(sc, jnp.asarray(E)))
            ok &= hi - lo > 0.01 * lo
        assert ok.sum() > 100
        assert np.abs(a[ok] / b[ok] - 1).max() < tol, k
