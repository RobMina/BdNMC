"""Axion_Dark_Photon: the widths and Riemann-sum branching ratios against stock's smoke logs, the cross sections'
two forms, the two-to-two scatter's law (photon exchange), the production chain (A' -> gamma a in flight), the DP
decay signals, the event output, and the pipeline's rates on the stock smoke cards."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import axion, idm, pipeline, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_ELECTRON as Me, MASS_PION_NEUTRAL as MPI

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "phase0" / "cards" / "smoke"


def test_widths_and_brs_against_stock_smoke():
    # stock smoke logs and summaries (bf45d75, UVA): A_width (Summary, 10 digits), the meson and e e a branching
    # ratios (Three_Body_Decay_Gen's Riemann sum, printed to 6 digits)
    md = axion.model(0.0, 0.05, 1e-3, 1e-4)
    assert md.width == pytest.approx(4.144659976e-15, rel=1e-9)
    assert md.tauA == pytest.approx(1.58939e-10, rel=1e-5)
    assert axion.meson_br(md, "pi0_decay") == pytest.approx(8.92353e-15, rel=1e-5)
    md = axion.model(0.01, 0.05, 1e-3, 1.5e-5)
    assert md.width == pytest.approx(8.25059225e-17, rel=1e-9)
    assert axion.meson_br(md, "pi0_decay") == pytest.approx(1.65202e-16, rel=1e-5)
    assert axion.eea_br(md) == pytest.approx(0.0123978, rel=1e-5)
    md = axion.model(0.01, 0.3, 1e-3, 1e-4)
    assert md.width == pytest.approx(8.92266e-13, rel=1e-5)
    assert axion.meson_br(md, "eta_decay") == pytest.approx(6.42725e-15, rel=1e-5)
    # closed: m_a + m_A > m_meson; A' lighter than the axion: no width
    assert axion.meson_br(axion.model(0.1, 0.05, 1e-3, 1e-4), "pi0_decay") == 0.0
    assert axion.model(0.06, 0.05, 1e-3, 1e-4).width == 0.0


def test_riemann_against_quadrature():
    # stock's 100 x 100 left Riemann sum against the adaptive integral of the same d_decay_width_2 (it is a
    # deterministic, slightly biased estimate: the port keeps it, the branching ratio is stock's)
    md = axion.model(0.01, 0.05, 1e-3, 1e-4)
    amp = axion.meson_amp(md, MPI)
    r = axion.riemann_width(amp, MPI, 0.0, md.ma, md.mA)
    q = idm.integrate_width(amp, MPI, 0.0, md.ma, md.mA)
    assert r == pytest.approx(q, rel=0.03)
    r = axion.riemann_width(axion.eea_amp(md), md.mA, Me, Me, md.ma)
    q = idm.integrate_width(axion.eea_amp(md), md.mA, Me, Me, md.ma)
    assert r == pytest.approx(q, rel=0.2)


def test_dsigma_forms():
    # the t form equals the E4 form; both positive inside the window; a -> A' needs s >= (m_A + m_e)^2 with
    # stock's massless s
    mA, g = 0.05, 1e-4
    for d, (mi, mo) in enumerate(((0.01, mA), (mA, 0.01))):
        for E1 in (5.0, 10.0, 80.0):  # above a e -> A' e's threshold, ~2.7 GeV
            lo, hi = idm.e4_window(E1, mi, Me, mo, Me)
            E4 = np.linspace(lo, hi, 101)[1:-1]
            a = axion.dsigma_ax(E1, E4, d, mA, g)
            b = axion.dsigma_ax(E1, idm.t_lab(E4, Me, Me), d, mA, g, in_t=True)
            np.testing.assert_allclose(a, b, rtol=1e-14)
            assert (a > 0).all()
    E_thr = ((mA + Me) ** 2 - Me ** 2) / (2 * Me)
    assert axion.dsigma_a_to_dp(0.99 * E_thr, Me + 1e-3, mA, g) == 0.0


def test_scatter_law():
    """Both channels: no proposal above the bound, and E4 follows stock's min(dsigma / bar, 1) (photon exchange:
    proposals ~ 1 / t^2)."""
    from scipy import stats
    card = parse_card(SMOKE / "adp_pi0_electron.dat")
    md = axion.from_card(card)
    tt, lens = axion.build_two_to_two(card, md, sum(m.electron_number * m.number_density for m in card.materials))
    assert tt.in_state == (1, 2) and tt.m_out == (md.mA, md.ma) and tt.ax == (md.mA, md.g)
    E1, n = 10.0, 20000
    for state, m_in in ((1, md.ma), (2, md.mA)):
        k = state - 1
        p1 = np.sqrt(E1 ** 2 - m_in ** 2)
        dm = jnp.asarray(np.tile([E1, 0.0, 0.0, p1], (n, 1)))
        chan, rec, rec2, ok, done, info = idm.scatter(tt, lens, jax.random.key(3 + k), dm,
                                                      jnp.full(n, state, jnp.int32), jnp.full(n, 3.0),
                                                      jnp.ones(n, bool))
        assert np.asarray(done).all() and int(info["scatter_over_bar"]) == 0
        assert (np.asarray(chan) == k).all()
        rec, rec2 = np.asarray(rec), np.asarray(rec2)
        np.testing.assert_allclose(rec[:, 1:] + rec2[:, 1:], np.asarray(dm)[:, 1:], atol=1e-10 * E1)
        np.testing.assert_allclose(rec2[:, 0] ** 2 - (rec2[:, 1:] ** 2).sum(1), tt.m_out[k] ** 2,
                                   atol=1e-9 * E1 ** 2)
        lo, hi = tt.window(k, E1)
        bar = float(idm.interp_dev(tt.maxima[k], lens[k], tt.m_in[k], tt.e_max, jnp.asarray(E1)))
        grid = lo + (hi - lo) * np.linspace(0, 1, 400001) ** 4  # dense at small |t|
        dens = np.minimum(np.asarray(tt.dsigma(k, np.full_like(grid, E1), grid)) / bar, 1)
        cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
        cdf /= cdf[-1]
        assert stats.kstest(rec[:, 0], lambda v: np.interp(v, grid, cdf)).pvalue > 1e-3, state


SMOKE_SE = {  # stock smoke se (unweighted, 1000 events; its running pMax biases it a little high)
    "adp_pi0_electron_m0": 2.99017e-07, "adp_pi0_gamma_a": 2.78694, "adp_pi0_eea": 0.0345873,
    "adp_reactor_gamma_a": 6.98778e15, "adp_bremaxion_electron": 1.7168e7}


@pytest.fixture(scope="module")
def runs():
    return {name: pipeline.run(SMOKE / f"{name}.dat", 4 * rng.BLOCK, seed=3) for name in SMOKE_SE}


def test_stock_hang_gap():
    """Stock's a e -> A' e accept loop never ends for a massive axion between the massive and massless thresholds
    (dsigma uses the massless s, the tabulated sigma is interpolated); the port draws nothing there and finishes."""
    assert axion.stock_hang_gap(0.0, 0.05, 0.035, 120.0) is None
    assert axion.stock_hang_gap(0.001, 0.05, 0.035, 120.0) is None  # the 35 MeV recoil cut closes the window
    assert axion.stock_hang_gap(0.006, 0.005, 0.035, 120.0) is None
    card = parse_card(SMOKE / "adp_pi0_electron.dat")
    md = axion.from_card(card)
    gap = axion.stock_hang_gap(md.ma, md.mA, card.min_scatter_energy, card.max_scatter_energy)
    assert gap is not None
    tt, lens = axion.build_two_to_two(card, md, sum(m.electron_number * m.number_density for m in card.materials))
    n = 4096
    E1 = np.linspace(*gap, n)
    p1 = np.sqrt(E1 ** 2 - md.ma ** 2)
    dm = jnp.asarray(np.stack([E1, 0 * E1, 0 * E1, p1], axis=1))
    chan, rec, rec2, ok, done, info = idm.scatter(tt, lens, jax.random.key(5), dm, jnp.ones(n, jnp.int32),
                                                  jnp.full(n, 3.0), jnp.ones(n, bool))
    assert np.asarray(done).all() and not np.asarray(ok).any() and int(info["scatter_over_bar"]) == 0


def test_smoke_rates(runs):
    for name, res in runs.items():
        assert res["se"] == pytest.approx(SMOKE_SE[name], rel=0.15), name


def test_vnum(runs):
    assert runs["adp_pi0_electron_m0"]["vnum"] == pytest.approx(1.78471e6, rel=1e-5)
    assert runs["adp_pi0_gamma_a"]["vnum"] == pytest.approx(33040.4, rel=1e-5)
    assert runs["adp_reactor_gamma_a"]["vnum"] == runs["adp_bremaxion_electron"]["vnum"] == 1e20


def test_chain_candidates(runs):
    c = runs["adp_pi0_electron_m0"]["candidates"]
    slot = c["slot"] // rng.BLOCK
    live = c["prob"] > 0
    # A' (c tau ~ 5 cm, gamma ~ 10^2..10^3) decays long before the detector: the candidates are the chain's axion
    # (slot 0) and the primary axion (slot 2) in about equal numbers, and the A' copy (slot 1) exists only when the
    # chain's axion hits
    share = np.bincount(slot[live], minlength=4) / live.sum()
    assert share[0] + share[2] > 0.99 and 0.3 < share[0] < 0.7
    k = slot == 0
    np.testing.assert_allclose(c["dm_origin"][k], c["adp_dp_end"][k])
    assert (c["dm_state"][k] == 1).all() and (c["dm_state"][slot == 1] == 2).all()
    acc = c["ang_ok"]
    # stock's cut acts on the electron's kinetic energy (axion.STOCK_KINETIC_CUT): E_e >= min_scatter_energy + m_e
    assert (c["electron"][acc][:, 0] >= 0.035 + Me - 1e-12).all()
    np.testing.assert_allclose(c["electron"][acc][:, 1:] + c["recoil_dm"][acc][:, 1:], c["dm"][acc][:, 1:],
                               atol=1e-9)
    # a scattered axion's A' decays to gamma a (channel 0) after its lifetime from the interaction point
    a1 = acc & (c["dm_state"] == 1)
    assert (c["recoil_channel"][a1] == axion.CHANNEL_GAMMA_A).all()
    np.testing.assert_allclose(c["recoil_l1"][a1] + c["recoil_l2"][a1], c["recoil_dm"][a1], rtol=1e-9, atol=1e-9)
    assert (c["recoil_end"][a1][:, 3] >= c["vertex"][a1][:, 3]).all()


def test_decay_candidates(runs):
    for name in ("adp_pi0_gamma_a", "adp_pi0_eea", "adp_reactor_gamma_a"):
        c = runs[name]["candidates"]
        assert (c["dm_state"] == 2).all() and (c["slot"] // rng.BLOCK == axion.DP).all()
        acc = c["ang_ok"]
        tot = c["electron"][acc] + c["lepton2"][acc] + c["recoil_dm"][acc]
        np.testing.assert_allclose(tot, c["dm"][acc], rtol=1e-9, atol=1e-9)
        # products from inside the detector always reach it
        assert c["recoil_hit"][acc][:, :2].all()
        assert c["recoil_hit"][acc][:, 2].all() == (name == "adp_pi0_eea")


def _events(path):
    """{event number: [particle names]} of a text event file."""
    ev, cur = {}, None
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w or w[0] in ("Run", "Summary"):
            continue
        if w[0] == "event":
            cur = ev.setdefault(int(w[1]), [])
        elif w[0] != "endevent":
            cur.append(w[0])
    return ev


def test_text_and_hepevt_output(runs, tmp_path):
    from bdnmc_jax import output
    res = runs["adp_pi0_electron_m0"]
    n = output.write_text(res, tmp_path / "e.dat", tmp_path / "s.dat")
    ev = _events(tmp_path / "e.dat")
    assert len(ev) == n > 0
    n_c = 0
    for names in ev.values():
        assert names[0] == "Pi0"
        for i, x in enumerate(names):
            if x in ("Axion", "Dark_Photon"):
                n_c += 1
                assert names[i + 1:i + 3] == [("Recoil_Dark_Photon" if x == "Axion" else "Recoil_Axion"), "Electron"]
    assert n_c == int(res["accepted_mask"].sum())
    summary = (tmp_path / "e.dat").read_text().splitlines()[-1].split()
    # se, m_a m_A epsilon gagg gagpg gagpgp A_width, the signal
    assert summary[0] == "Summary" and summary[9] == "Electron_Scatter" and float(summary[7]) == pytest.approx(
        4.144659976e-15, rel=1e-9)
    assert (tmp_path / "s.dat").read_text().splitlines()[1].split()[0] == "pi0_decay"
    assert output.write_hepevt(res, tmp_path / "e.hepevt") == n
    # DP decays: the A', then its products at the end; the meson's axion, when written, before the A'
    for name, prods in (("adp_pi0_gamma_a", ["Decay_Photon", "Decay_Axion"]),
                        ("adp_pi0_eea", ["Decay_Electron", "Decay_Positron", "Decay_Axion"])):
        res = runs[name]
        n = output.write_text(res, tmp_path / "d.dat")
        for names in _events(tmp_path / "d.dat").values():
            assert names[0] == "Pi0" and names[-len(prods):] == prods
            assert names[1:-len(prods)] in (["Dark_Photon"], ["Axion", "Dark_Photon"])
        assert output.write_hepevt(res, tmp_path / "d.hepevt") == n
    output.write_text(runs["adp_reactor_gamma_a"], tmp_path / "r.dat", tmp_path / "rs.dat")
    for names in _events(tmp_path / "r.dat").values():
        assert names == ["Dark_Photon", "Decay_Photon", "Decay_Axion"]
    assert (tmp_path / "rs.dat").read_text().splitlines()[1].split()[0] == "Reactor_Production"
    output.write_text(runs["adp_bremaxion_electron"], tmp_path / "b.dat")
    for names in _events(tmp_path / "b.dat").values():
        assert names[:3] == ["Axion", "Recoil_Dark_Photon", "Electron"]


def test_brem_dp_chain(tmp_path):
    # brem_dp with a decaying A': only the decay's axion is a candidate; its photon is written when it hits
    from bdnmc_jax import output
    res = pipeline.run(SMOKE / "adp_bremdp_electron.dat", 2 * rng.BLOCK, seed=4)
    c = res["candidates"]
    assert (c["slot"] // rng.BLOCK == 0).all() and (c["dm_state"] == 1).all()
    output.write_text(res, tmp_path / "e.dat")
    for names in _events(tmp_path / "e.dat").values():
        assert "Dark_Photon" not in names
        assert names[names.index("Axion"):names.index("Axion") + 3] == ["Axion", "Recoil_Dark_Photon", "Electron"]
        assert names.index("Axion") in (0, 1) and (names.index("Axion") == 0 or names[0] == "Photon")


def test_refusals(tmp_path):
    cases = [
        ("adp_reactor_gamma_a", "signal_channel DP_gamma_a_Decay", "signal_channel Electron_Scatter"),
        ("adp_bremdp_electron", "signal_channel Electron_Scatter", "signal_channel DP_gamma_a_Decay"),
        ("adp_bremaxion_electron", "signal_channel Electron_Scatter", "signal_channel DP_e_ep_a_Decay"),
        ("adp_pi0_gamma_a", "signal_channel DP_gamma_a_Decay", "signal_channel DP_Signal_Decay"),
        ("adp_pi0_gamma_a", "gagpg 1.5e-05\n", ""),
        ("adp_bremaxion_electron", "production_distribution bmpt", "production_distribution pi0_sanfordwang"),
        ("adp_bremaxion_electron", "num_per_pot 1\n", ""),
        ("adp_pi0_eea", "axion_mass 0.01", "axion_mass 0.0495"),
        ("adp_pi0_gamma_a", "signal_channel DP_gamma_a_Decay", "signal_channel DP_gamma_a_Decay\ntiming_cut 1e-9"),
    ]
    for stem, old, new in cases:
        text = (SMOKE / f"{stem}.dat").read_text()
        assert old in text, (stem, old)
        p = tmp_path / "r.dat"
        p.write_text(text.replace(old, new))
        with pytest.raises((NotImplementedError, ValueError)):
            pipeline.setup(parse_card(p))
    # a closed pi0 channel alone is refused
    p = tmp_path / "c.dat"
    p.write_text((SMOKE / "adp_pi0_gamma_a.dat").read_text().replace("dark_photon_mass 0.05", "dark_photon_mass 0.13"))
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(p))


def test_scatter_float32():
    """float32 samples the electron's kinetic energy T: every recoil finite, the bound holds, and T follows float64's
    law at one axion energy."""
    from scipy import stats
    card = parse_card(SMOKE / "adp_pi0_electron.dat")
    md = axion.from_card(card)
    tt, lens = axion.build_two_to_two(card, md, sum(m.electron_number * m.number_density for m in card.materials))
    tt32 = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), tt)
    E1, n = 30.0, 20000
    p1 = np.sqrt(E1 ** 2 - md.ma ** 2)
    dm = jnp.asarray(np.tile([E1, 0.0, 0.0, p1], (n, 1)), jnp.float32)
    chan, rec, _, ok, done, info = idm.scatter(tt32, lens, jax.random.key(9), dm, jnp.ones(n, jnp.int32),
                                               jnp.full(n, 3.0, jnp.float32), jnp.ones(n, bool))
    rec = np.asarray(rec, np.float64)
    assert np.asarray(done).all() and int(info["scatter_over_bar"]) == 0 and np.isfinite(rec).all()
    p = np.linalg.norm(rec[:, 1:], axis=1)
    T = p ** 2 / (np.sqrt(Me * Me + p ** 2) + Me)
    lo, hi = tt.window(0, E1)
    bar = float(idm.interp_dev(tt.maxima[0], lens[0], tt.m_in[0], tt.e_max, jnp.asarray(E1)))
    grid = (hi - lo) * np.linspace(0, 1, 400001) ** 4
    dens = np.minimum(np.asarray(tt.dsigma(0, np.full_like(grid, E1), lo + grid)) / bar, 1)
    cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
    cdf /= cdf[-1]
    assert stats.kstest(T - (lo - Me), lambda v: np.interp(v, grid, cdf)).pvalue > 1e-3
