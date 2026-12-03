"""Inelastic_Dark_Matter: the widths against stock's smoke logs and an independent integral, the three-body sampler
(kinematics and its m12 law), the two-to-two scatter (windows, tables, recoils), the detector path of a decaying
particle, and the pipeline's candidates on the three smoke cards (production chain, scatter, chi_2 decay)."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import detector, idm, pipeline, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_ELECTRON as Me, MASS_MUON as Mmu, MASS_PION_NEUTRAL as MPI

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "phase0" / "cards" / "smoke"
F64 = rng.FLOAT == jnp.float64


def test_widths_against_stock_smoke():
    # the stock smoke runs' logs and summaries (bf45d75, UVA): A_width is analytic; Gamma(chi_2) and the meson
    # branching ratio are stock's Monte Carlo (nominal 1 %)
    md = idm.model(0.1, 1e-3, 0.005, 0.008, 0.1)
    assert md.wA == pytest.approx(0.00332848, rel=2e-6)
    assert md.dm2_width == pytest.approx(5.39175e-20, rel=0.015)
    assert md.w_ll[1] == 0.0  # below 2 m_mu
    br3, on_shell, off = idm.meson_channel(md, "pi0_decay")
    assert not off and br3 == pytest.approx(1.83828e-07, rel=0.02)
    md2 = idm.model(0.1, 1e-3, 0.005, 0.03, 0.1)
    assert md2.dm2_width == pytest.approx(1.46059e-15, rel=0.015)
    assert idm.meson_channel(md2, "pi0_decay")[0] == pytest.approx(1.81123e-07, rel=0.02)
    # off-shell whenever m_A > m_meson (the on-shell reference is 0)
    md3 = idm.model(0.2, 1e-3, 0.005, 0.03, 0.1)
    br3, on_shell, off = idm.meson_channel(md3, "pi0_decay")
    assert off and on_shell == 0.0 and br3 > 0
    # closed: m1 + m2 > m_meson
    assert idm.meson_channel(idm.model(0.3, 1e-3, 0.07, 0.08, 0.1), "pi0_decay") == (0.0, 0.0, False)


def test_width_integral_independent():
    # the deterministic width against scipy's dblquad over the Dalitz plot in (m12^2, m23^2) (PDG 47.22,
    # |M|^2 / (32 (2 pi m0)^3) dm12^2 dm23^2): a different variable set and rule
    from scipy.integrate import quad
    md = idm.model(0.1, 1e-3, 0.005, 0.03, 0.1)
    m0, m1, m2, m3 = md.m2, Me, Me, md.m1
    amp = md.amp_dm2(Me)

    def inner(s12):
        e2 = (s12 - m1 * m1 + m2 * m2) / (2 * np.sqrt(s12))
        e3 = (m0 * m0 - s12 - m3 * m3) / (2 * np.sqrt(s12))
        p2, p3 = np.sqrt(max(e2 * e2 - m2 * m2, 0)), np.sqrt(max(e3 * e3 - m3 * m3, 0))
        lo, hi = (e2 + e3) ** 2 - (p2 + p3) ** 2, (e2 + e3) ** 2 - (p2 - p3) ** 2
        return quad(lambda s23: amp(s12, s23), lo, hi, epsabs=0, epsrel=1e-11)[0]
    ref = quad(inner, (m1 + m2) ** 2, (m0 - m3) ** 2, epsabs=0, epsrel=1e-10, limit=200)[0] / (32 * (2 * np.pi * m0) ** 3)
    assert md.w_ll[0] == pytest.approx(ref, rel=1e-7)
    # and the meson's, through the A' peak
    g3 = idm.integrate_width(idm.meson_amp(md, MPI), MPI, md.m1, md.m2, 0.0, breaks=idm._peak_breaks(md.mA, md.wA))
    m0, m1, m2, m3 = MPI, md.m1, md.m2, 0.0
    amp = idm.meson_amp(md, MPI)
    ref = quad(inner, (m1 + m2) ** 2, (m0 - m3) ** 2, epsabs=0, epsrel=1e-10, limit=400,
               points=[md.mA ** 2])[0] / (32 * (2 * np.pi * m0) ** 3)
    assert g3 == pytest.approx(ref, rel=1e-7)


def test_three_body_kinematics_and_law():
    md = idm.model(0.1, 1e-3, 0.005, 0.03, 0.1)
    m0, ml, m3 = md.m2, Me, md.m1
    amp = md.amp_dm2(Me)
    bar = idm.find_bar(amp, m0, ml, ml, m3)
    n = 200_000
    E = 5.0
    parent = jnp.tile(jnp.asarray([[E, 0.3, -0.2, np.sqrt(E * E - m0 * m0 - 0.13)]]), (n, 1))
    d1, d2, d3, info = idm.three_body(jax.random.key(4), parent, m0, ml, ml, m3, amp, bar)
    assert int(info["filled"]) == n and int(info["over_bar"]) == 0
    d1, d2, d3, parent = map(np.asarray, (d1, d2, d3, parent))
    tot = d1 + d2 + d3
    tol = 1e-10 if F64 else 2e-4
    np.testing.assert_allclose(tot, parent, rtol=tol, atol=tol * E)
    for d, m in ((d1, ml), (d2, ml), (d3, m3)):
        np.testing.assert_allclose(d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1), m * m, atol=(1e-12 if F64 else 1e-3) * E * E)
    # m12 (the lepton pair's mass) follows the marginal of d_width: KS against the integrated CDF
    p12 = d1 + d2
    m12 = np.sqrt(np.maximum(p12[:, 0] ** 2 - (p12[:, 1:] ** 2).sum(1), 0))
    grid = np.linspace(2 * ml, m0 - m3, 4001)
    dens = np.array([np.sum(np.nan_to_num(idm.d_width(amp, g, idm._GL_X, m0, ml, ml, m3)) * idm._GL_W) for g in grid])
    cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
    cdf /= cdf[-1]
    xs = np.sort(m12)
    ks = np.max(np.abs(np.interp(xs, grid, cdf) - np.arange(1, n + 1) / n))
    assert ks < 1.63 / np.sqrt(n) * 1.5  # p ~ 0.01, with room for the CDF's trapezoid rule


def test_two_to_two_windows():
    # E4min/E4max: elastic limits for m3 = m1; the inelastic threshold for chi_1 e -> chi_2 e
    m1, m2 = 0.005, 0.008
    lo, hi = idm.e4_window(1.0, m1, Me, m1, Me)
    assert lo == pytest.approx(Me, rel=1e-12)
    s = idm.s_lab(1.0, m1, Me)
    p1 = np.sqrt(1.0 - m1 ** 2)
    assert hi == pytest.approx(Me + 2 * Me * p1 ** 2 / s, rel=1e-9)  # elastic E4max = m + 2 m p^2 / s
    # threshold: s = (m_e + m2)^2
    e_thr = ((Me + m2) ** 2 - m1 ** 2 - Me ** 2) / (2 * Me)
    assert idm.e4_window(0.99 * e_thr, m1, Me, m2, Me)[1] == 0.0
    lo, hi = idm.e4_window(1.5 * e_thr, m1, Me, m2, Me)
    assert hi > lo > 0


def test_vectorised_table_matches_scalar(tmp_path):
    # the vectorised sigma table takes each energy's scalar steps: equal to rounding (the sums' order is the same)
    for name, extra in (("idm_pi0_electron", ""), ("idm_brem_nucleon", ""), ("idm_brem_nucleon", "coherent true\n")):
        text = (SMOKE / f"{name}.dat").read_text() + "max_dm_energy 3\n" + extra
        path = tmp_path / "t.dat"
        path.write_text(text)
        card = parse_card(path)
        md = idm.from_card(card)
        tt, lens = idm.build_two_to_two(card, md, idm.densities(card))
        for k in range(len(tt.in_state)):
            ref = idm._table_scalar(tt, k, 0.1)
            np.testing.assert_allclose(np.asarray(tt.sigma[k, :lens[k]]), ref, rtol=1e-13, atol=0, err_msg=(name, k))
        # the scatter sampler's dsigma with each row's gathered channel parameters equals the per-channel dsigma
        K = len(tt.in_state)
        rs = np.random.default_rng(5)
        chan = jnp.asarray(rs.integers(0, K, 4000))
        E1 = jnp.asarray(rs.uniform(0.5, 3.0, 4000))
        x = jnp.asarray(rs.uniform(0, 1, 4000))
        lo, hi = jnp.zeros_like(E1), jnp.zeros_like(E1)
        for k in range(K):
            a, b = tt.window(k, E1, jnp)
            lo, hi = jnp.where(chan == k, a, lo), jnp.where(chan == k, b, hi)
        E4 = lo + (hi - lo) * x
        ref = sum(jnp.where(chan == k, tt.dsigma(k, E1, E4), 0.0) for k in range(K))
        # atol: rows 1e20 below the largest (the form-factor tail, a large cancellation) differ by rounding order
        ref = np.asarray(ref)
        np.testing.assert_allclose(np.asarray(tt.dsigma_rows(chan, E1, E4)), ref, rtol=1e-12,
                                   atol=1e-12 * np.abs(ref).max(), err_msg=name)


def test_tables_and_scatter():
    card = parse_card(SMOKE / "idm_pi0_electron.dat")
    md = idm.from_card(card)
    tt, lens = idm.build_two_to_two(card, md, idm.densities(card))
    assert tt.in_state == (1, 2) and tt.m_out == (md.m2, md.m1)
    # a grid point of the table equals the integral at that point (the stretch maps it to another energy)
    k, j = 1, 50
    E = md.m2 + (j + 1) * 0.1
    lo, hi = tt.window(k, E)
    from scipy.integrate import quad
    ref = quad(lambda x: idm.dsigma_e(E, x, md.m2, md.m1, md.mA, md.alpha_d, md.eps), lo, hi, epsrel=1e-8,
               limit=200)[0]
    assert float(tt.sigma[k, j]) == pytest.approx(ref, rel=2e-4)
    # recoils: three-momentum kept, masses on shell, in the window
    n = 4096
    rs = np.random.default_rng(1)
    Edm = rs.uniform(1, 50, n)
    th = rs.uniform(0, 0.02, n)
    p = np.sqrt(Edm ** 2 - md.m1 ** 2)
    dm = jnp.asarray(np.stack([Edm, p * np.sin(th), 0 * p, p * np.cos(th)], -1))
    state = jnp.ones(n, jnp.int32)
    chan, rec, rec2, ok, done, info = idm.scatter(tt, lens, jax.random.key(2), dm, state, jnp.full(n, 3.0),
                                                  jnp.ones(n, bool))
    assert int(info["scatter_over_bar"]) == 0
    rec, rec2, dm = map(np.asarray, (rec, rec2, dm))
    assert np.asarray(done).all() and (np.asarray(chan) == 0).all()
    good = np.asarray(ok)
    assert good.mean() > 0.5
    np.testing.assert_allclose(rec[good, 1:] + rec2[good, 1:], dm[good, 1:], rtol=0, atol=1e-10 * Edm.max())
    np.testing.assert_allclose(rec2[:, 0] ** 2 - (rec2[:, 1:] ** 2).sum(1), md.m2 ** 2, rtol=1e-6)
    assert (rec[good, 0] >= card.min_scatter_energy - 1e-12).all()
    # E4's law at one DM energy: stock's uniform proposal accepted with min(dsigma / bar, 1), bar the maximum table
    from scipy import stats
    E1, n = 10.0, 20000
    p1 = np.sqrt(E1 ** 2 - md.m1 ** 2)
    dm = jnp.asarray(np.tile([E1, 0.0, 0.0, p1], (n, 1)))
    _, rec, _, ok, done, info = idm.scatter(tt, lens, jax.random.key(7), dm, jnp.ones(n, jnp.int32),
                                            jnp.full(n, 3.0), jnp.ones(n, bool))
    assert np.asarray(done).all() and int(info["scatter_over_bar"]) == 0
    x = np.asarray(rec)[:, 0]
    lo, hi = tt.window(0, E1)
    bar = float(idm.interp_dev(tt.maxima[0], lens[0], tt.m_in[0], tt.e_max, jnp.asarray(E1)))
    grid = np.linspace(lo, hi, 20001)
    dens = np.minimum(np.array([idm.dsigma_e(E1, g, md.m1, md.m2, md.mA, md.alpha_d, md.eps) for g in grid]) / bar, 1)
    cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
    cdf /= cdf[-1]
    assert stats.kstest(x, lambda v: np.interp(v, grid, cdf)).pvalue > 1e-3


def test_scatter_nucleon_bound_and_law():
    """Off a proton the E4 window spans tens of GeV and the weight peaks at small |t|: the sampler's bound holds
    (no proposal above it) and E4 follows stock's min(dsigma / bar, 1) at one DM energy."""
    from scipy import stats
    card = parse_card(SMOKE / "idm_brem_nucleon.dat")
    md = idm.from_card(card)
    tt, lens = idm.build_two_to_two(card, md, idm.densities(card))
    n = 8192
    rs = np.random.default_rng(3)
    Edm = rs.uniform(0.5, 110, n)
    p = np.sqrt(Edm ** 2 - md.m1 ** 2)
    dm = jnp.asarray(np.stack([Edm, 0 * p, 0 * p, p], -1))
    *_, done, info = idm.scatter(tt, lens, jax.random.key(4), dm, jnp.ones(n, jnp.int32), jnp.full(n, 3.0),
                                 jnp.ones(n, bool))
    assert np.asarray(done).all()
    assert int(info["scatter_over_bar"]) == 0 and float(info["scatter_max_ratio"]) < 1
    E1, n = 30.0, 20000
    p1 = np.sqrt(E1 ** 2 - md.m1 ** 2)
    dm = jnp.asarray(np.tile([E1, 0.0, 0.0, p1], (n, 1)))
    chan, rec, _, _, done, info = idm.scatter(tt, lens, jax.random.key(8), dm, jnp.ones(n, jnp.int32),
                                              jnp.full(n, 3.0), jnp.ones(n, bool))
    assert np.asarray(done).all() and int(info["scatter_over_bar"]) == 0
    chan, x = np.asarray(chan), np.asarray(rec)[:, 0]
    for k in np.unique(chan):
        lo, hi = tt.window(int(k), E1)
        bar = float(idm.interp_dev(tt.maxima[k], lens[k], tt.m_in[k], tt.e_max, jnp.asarray(E1)))
        grid = lo + (hi - lo) * np.linspace(0, 1, 400001) ** 4  # dense at small |t| (E4 near lo)
        dens = np.minimum(np.asarray(tt.dsigma(int(k), np.full_like(grid, E1), grid)) / bar, 1)
        cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
        cdf /= cdf[-1]
        xk = x[chan == k]
        if len(xk) > 100:
            assert stats.kstest(xk, lambda v: np.interp(v, grid, cdf)).pvalue > 1e-3, k


def test_ldet_decaying():
    cub = detector.make_cuboid(0, 0, 500, 3, 3, 10, 0, 0, 0)
    sph = detector.Sphere((0.0, 0.0, 500.0), 5.0)
    o = jnp.zeros((3, 3))
    p = jnp.asarray([[0.0, 0.0, 10.0]] * 3)
    dec = jnp.asarray([10.0, 50.0, 100.0])  # decays before, inside (at z = 500 m), beyond the detector
    L, a, b = detector.ldet_decaying(cub, o, p, dec)
    np.testing.assert_allclose(np.asarray(L), [0.0, 5.0, 10.0])
    L, a, b = detector.ldet_decaying(sph, o, p, dec)
    np.testing.assert_allclose(np.asarray(L), [0.0, 0.0, 10.0])  # the sphere's END_SET bug: exit = 1


@pytest.fixture(scope="module")
def runs():
    out = {}
    for name in ("idm_pi0_electron", "idm_pi0_dm2decay", "idm_brem_nucleon"):
        out[name] = pipeline.run(SMOKE / f"{name}.dat", 4 * rng.BLOCK, seed=3)
    return out


def test_smoke_rates(runs):
    # stock smoke se (unweighted, 1000 events; its running pMax biases it a little high)
    stock = {"idm_pi0_electron": 41356.6, "idm_pi0_dm2decay": 3.56677e8, "idm_brem_nucleon": 3046.63}
    for name, res in runs.items():
        assert res["se"] == pytest.approx(stock[name], rel=0.15), name


def test_smoke_candidates(runs):
    res = runs["idm_pi0_electron"]
    c = res["candidates"]
    live = c["prob"] > 0
    slot = c["slot"] // rng.BLOCK
    # chi_2's decay length (~1.6e6 m at 10 GeV) is far beyond the detector: a chi_2 decays on the way (a chain
    # chi_1 candidate, slot 0, or the chi_2 copy, slot 1) ~1e-3 of the time
    assert np.isin(slot[live], (idm.CHI1, idm.CHI2)).mean() > 0.99
    # both DM states scatter, chi_1 -> chi_2 needs E above threshold
    assert set(np.unique(c["dm_state"][live])) == {1, 2}
    acc = c["ang_ok"]
    e = c["electron"][acc]
    assert (e[:, 0] >= 0.035 - 1e-12).all()
    np.testing.assert_allclose(c["electron"][acc][:, 1:] + c["recoil_dm"][acc][:, 1:], c["dm"][acc][:, 1:],
                               atol=1e-9)
    # DM2_Signal_Decay: chi_2 candidates only, products from the vertex conserving its four-momentum
    c = runs["idm_pi0_dm2decay"]["candidates"]
    assert (c["dm_state"] == 2).all() and (c["slot"] // rng.BLOCK == idm.CHI2).all()
    acc = c["ang_ok"]
    tot = c["electron"][acc] + c["lepton2"][acc] + c["recoil_dm"][acc]
    np.testing.assert_allclose(tot, c["dm"][acc], rtol=1e-9, atol=1e-9)
    # NCE_nucleon off protons and neutrons, both directions (channels 0..3)
    c = runs["idm_brem_nucleon"]["candidates"]
    assert set(np.unique(c["target"][c["ang_ok"]])) <= {0, 1, 2, 3} and (c["target"][c["ang_ok"]] < 2).mean() > 0.5


def test_chain(tmp_path):
    # a 25 MeV splitting: chi_2 (lifetime ~4.5e-10 s) decays in flight; its chi_1 is a candidate, and a chi_2 that
    # reaches the detector while its products do too is a second candidate
    lines = (SMOKE / "idm_pi0_dm2decay.dat").read_text().replace("DM2_Signal_Decay", "NCE_electron")
    card = tmp_path / "chain.dat"
    card.write_text(lines)
    res = pipeline.run(card, 4 * rng.BLOCK, seed=5)
    c = res["candidates"]
    slot = c["slot"] // rng.BLOCK
    assert (slot == 0).sum() > 0
    # the chain's chi_1 (slot 0) starts at the chi_2's decay point, which lies on the chi_2's line
    k = slot == 0
    np.testing.assert_allclose(c["dm_origin"][k], c["chi2_end"][k])
    d = c["chi2_end"][k][:, :3] - c["chi_origin"][k][:, :3]
    cross = np.cross(d, c["chi2"][k][:, 1:])
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(c["chi2"][k][:, 1:], axis=1)
    assert (np.linalg.norm(cross, axis=1) <= 1e-9 * scale + 1e-12).all()
    # slot 1 (the second chi_2 entry) exists only when a product of the chi_2's decay hits
    k3 = slot == 1
    if k3.any():
        assert (c["chi2_copy"][k3]).all()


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
    res = runs["idm_pi0_electron"]
    n = output.write_text(res, tmp_path / "e.dat")
    ev = _events(tmp_path / "e.dat")
    assert len(ev) == n > 0
    n_dm = 0
    for names in ev.values():
        # on-shell: Pi0 and Dark_Photon first, Dark_Photon again after the candidates
        assert names[:2] == ["Pi0", "Dark_Photon"] and "Dark_Photon" in names[2:]
        for i, x in enumerate(names):
            if x.startswith("Dark_Matter_"):
                n_dm += 1
                s = int(x[-1])
                assert names[i + 1:i + 3] == [f"Recoil_Dark_Matter_{3 - s}", "Electron"]
    assert n_dm == int(res["accepted_mask"].sum())
    summary = (tmp_path / "e.dat").read_text().splitlines()[-1].split()
    assert summary[0] == "Summary" and summary[9] == "NCE_electron"  # se, 7 model values, the signal
    assert output.write_hepevt(res, tmp_path / "e.hepevt") == n
    # DM2_Signal_Decay: the chi_2 candidate, its products at the end of the event
    res = runs["idm_pi0_dm2decay"]
    n = output.write_text(res, tmp_path / "d.dat")
    for names in _events(tmp_path / "d.dat").values():
        assert names[:2] == ["Pi0", "Dark_Photon"] and "Dark_Matter_2" in names
        k = names.index("Dark_Photon", 2)
        assert all(x.startswith("Decay_") for x in names[k + 1:])
    assert output.write_hepevt(res, tmp_path / "d.hepevt") == n
    # brem: Dark_Photon first; nucleon targets
    res = runs["idm_brem_nucleon"]
    output.write_text(res, tmp_path / "b.dat")
    for names in _events(tmp_path / "b.dat").values():
        assert names[0] == "Dark_Photon" and ({"Proton", "Neutron"} & set(names))


def test_refusals(tmp_path):
    base = (SMOKE / "idm_pi0_electron.dat").read_text()
    for old, new in (("signal_channel NCE_electron", "signal_channel Pion_Inelastic"),
                     ("signal_channel NCE_electron", "signal_channel NCE_electron\ntiming_cut 1e-9"),
                     ("production_distribution bmpt", "production_distribution particle_list")):
        p = tmp_path / "r.dat"
        p.write_text(base.replace(old, new))
        with pytest.raises((NotImplementedError, ValueError)):
            pipeline.setup(parse_card(p))


def test_theta_from_e4_float32():
    """float32's atan2 form of the recoil angle against float64's acos at the same (float32) energies, across the
    window and within 1e-4 of its ends, for chi_1 -> chi_2 and chi_2 -> chi_1 off electrons and off a proton."""
    for name in ("idm_pi0_electron", "idm_brem_nucleon"):
        card = parse_card(SMOKE / f"{name}.dat")
        md = idm.from_card(card)
        tt, lens = idm.build_two_to_two(card, md, idm.densities(card))
        for k in range(min(len(tt.in_state), 2)):
            mi, mt, mo = tt.m_in[k], tt.m_target[k], tt.m_out[k]
            f = np.concatenate([np.linspace(0, 1, 201), 1 - np.logspace(-4, -1, 20), np.logspace(-4, -1, 20)])
            for E1 in (2.0, 10.0, 60.0):
                lo, hi = tt.window(k, E1)
                if not hi > lo:
                    continue
                E4 = (lo + (hi - lo) * f).astype(np.float32)
                # float64's acos defined, E4 at least 2 float32 ulps below the top
                ulp = float(np.spacing(np.float32(hi)))
                E4 = E4[(E4.astype(np.float64) >= lo) & (E4.astype(np.float64) <= hi - 2 * ulp)]
                E1s = np.full_like(E4, E1)
                th32 = np.asarray(idm.theta_from_e4(jnp.asarray(E1s), jnp.asarray(E4), mi, mt, mo, mt))
                th64 = np.asarray(idm.theta_from_e4(jnp.asarray(E1s, jnp.float64), jnp.asarray(E4, jnp.float64),
                                                    mi, mt, mo, mt))
                assert th32.dtype == np.float32 and np.isfinite(th32).all(), (name, k, E1)
                # near the top the angle goes as sqrt(hi - E4): float32's top (r_hi), a few ulps off float64's, moves
                # it by d theta / theta = d hi / (2 (hi - E4)), allowed as 4 ulps; acos in float32 is off by ~3e-4
                # rad there, which this fails
                d = hi - E4.astype(np.float64)
                tol = 1e-3 * th64 + 2e-6 + th64 * 4 * ulp / d
                bad = np.abs(th32 - th64) > tol
                assert not bad.any(), (name, k, E1, E4[bad], th32[bad], th64[bad])


@pytest.mark.parametrize("extra", ["", "coherent true\n"])
def test_scatter_float32_kinetic(tmp_path, extra):
    """float32 samples the target's kinetic energy T: off a proton and off carbon (T ~ 1e-5..1e-2 GeV on 11 GeV,
    below a float32 E4's resolution) every recoil has a finite angle and momentum, the bound holds, and T (from the
    momentum, in float64) follows float64's law min(dsigma / bar, 1) at one DM energy."""
    from scipy import stats
    path = tmp_path / "c.dat"
    path.write_text((SMOKE / "idm_brem_nucleon.dat").read_text() + extra)
    card = parse_card(path)
    md = idm.from_card(card)
    tt, lens = idm.build_two_to_two(card, md, idm.densities(card))
    tt32 = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), tt)
    E1, n = 30.0, 20000
    p1 = np.sqrt(E1 ** 2 - md.m1 ** 2)
    dm = jnp.asarray(np.tile([E1, 0.0, 0.0, p1], (n, 1)), jnp.float32)
    chan, rec, _, ok, done, info = idm.scatter(tt32, lens, jax.random.key(9), dm, jnp.ones(n, jnp.int32),
                                               jnp.full(n, 3.0, jnp.float32), jnp.ones(n, bool))
    rec, chan = np.asarray(rec, np.float64), np.asarray(chan)
    assert rec.dtype == np.float64 and np.asarray(done).all() and int(info["scatter_over_bar"]) == 0
    p = np.linalg.norm(rec[:, 1:], axis=1)
    assert np.asarray(ok).all() and (p > 0).all() and np.isfinite(rec).all()
    for k in np.unique(chan):
        M = tt.m_target[k]
        T = p[chan == k] ** 2 / (np.sqrt(M * M + p[chan == k] ** 2) + M)
        lo, hi = tt.window(int(k), E1)
        bar = float(idm.interp_dev(tt.maxima[k], lens[k], tt.m_in[k], tt.e_max, jnp.asarray(E1)))
        grid = (hi - lo) * np.linspace(0, 1, 400001) ** 4  # T - T_lo, dense at small |t|
        e4 = lo + grid
        dens = np.minimum(np.asarray(tt.dsigma(int(k), np.full_like(e4, E1), e4)) / bar, 1)
        cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
        cdf /= cdf[-1]
        if len(T) > 100:
            assert stats.kstest(T - (lo - M), lambda v: np.interp(v, grid, cdf)).pvalue > 1e-3, (extra, k)
