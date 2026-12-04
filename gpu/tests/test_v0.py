"""V0: the port against stock C++ function values (v0/v0_dump.txt, written by v0/v0_dump.cpp)."""
from collections import defaultdict
import math
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import branching, brem, detector, electron, offshell, parents
from bdnmc_jax.constants import MASS_ELECTRON as Me

DUMP = Path(os.environ.get("BDNMC_V0_DUMP", Path(__file__).resolve().parents[1] / "v0" / "v0_dump.txt"))  # override:
# another stock build's dump
REL = 1e-12  # closed-form functions
LDET_ABS = 1e-9  # metres
M, MV, KAP, ALD = 0.005, 0.1, 1e-3, 0.1


@pytest.fixture(scope="module")
def dump():
    if not DUMP.exists():
        pytest.skip("v0/v0_dump.txt not built yet (see v0/README.md)")
    rows = defaultdict(list)
    for line in DUMP.read_text().splitlines():
        name, *vals = line.split()
        rows[name].append([float(v) for v in vals])
    return {k: np.array(v) for k, v in rows.items()}


EPS = np.finfo(float).eps


def close(got, ref, cond=1.0, rel=REL):
    """|got - ref| <= (rel + 64 eps cond) |ref|, with cond the condition number of the stock expression at that
    input. Stock is compiled with clang's default FMA contraction and XLA rounds differently, so where an expression
    cancels (cond >> 1) the two codes legitimately differ by about eps x cond; elsewhere the bound is `rel`."""
    got, ref = np.asarray(got), np.asarray(ref)
    both_nan = np.isnan(got) & np.isnan(ref)
    got, ref = np.where(both_nan, 0, got), np.where(both_nan, 0, ref)
    tol = (rel + 64 * EPS * np.broadcast_to(cond, ref.shape)) * np.abs(ref)
    bad = ~(np.abs(got - ref) <= tol)
    assert not bad.any(), (f"{bad.sum()} of {bad.size} beyond tolerance; worst rel diff "
                           f"{np.max(np.abs(got - ref)[bad] / np.abs(ref[bad])):.3g} at cond {np.asarray(cond)[bad].max() if np.ndim(cond) else cond:.3g}")


def cond_ee_theta(E, c):
    """EeTheta's denominator (E+Me)^2 - (E^2-m^2) cos^2 cancels at high E."""
    a, b = (E + Me) ** 2, (E * E - M * M) * c * c
    return (a + b) / np.abs(a - b)


def test_electron_kinematics(dump):
    E = dump["EeTMax"][:, 0]
    close(electron.ee_tmax(jnp.asarray(E), M), dump["EeTMax"][:, 1], cond_ee_theta(E, 1.0))
    close(electron.ee_tmin(jnp.asarray(E), M), dump["EeTMin"][:, 1], cond_ee_theta(E, electron.COS_HALF_PI))
    t = dump["ThetaEe"]
    got = np.asarray(electron.theta_ee(jnp.asarray(t[:, 0]), jnp.asarray(t[:, 1]), M))
    # At Ee = EeTMax(E) the acos argument is 1 within an ulp: stock itself gives 0 or NaN there, the port 0,
    # ~1.5e-8 (acos(1 - eps)) or NaN. Both codes share that hazard; at the endpoint only require that each value
    # is one of those rounding outcomes.
    stock_tmax = dict(zip(dump["EeTMax"][:, 0], dump["EeTMax"][:, 1]))
    end = np.isclose(t[:, 0], np.array([stock_tmax[e] for e in t[:, 1]]), rtol=1e-14, atol=0)
    edge = lambda v: np.isnan(v) | (np.abs(v) <= 3e-8)
    assert edge(got[end]).all() and edge(t[end, 2]).all()
    x = np.sqrt((t[:, 0] - Me) / (t[:, 0] + Me)) * (t[:, 1] + Me) / np.sqrt(t[:, 1] ** 2 - M * M)
    with np.errstate(divide="ignore", invalid="ignore"):  # acos is ill-conditioned near x = 1
        cond = np.abs(x) / (np.sqrt(1 - x * x) * np.arccos(x))
    close(got[~end], t[~end, 2], np.nan_to_num(cond[~end], nan=1e16, posinf=1e16))


def test_sigma2_and_dsigma(dump):
    s = dump["sigma2"]
    hi = np.asarray(electron.F2(jnp.asarray(s[:, 1]), jnp.asarray(s[:, 0]), M, MV))
    lo = np.asarray(electron.F2(jnp.asarray(s[:, 2]), jnp.asarray(s[:, 0]), M, MV))
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.nan_to_num((np.abs(hi) + np.abs(lo)) / np.abs(hi - lo), nan=1.0, posinf=1e16)
    close(electron.sigma2(jnp.asarray(s[:, 0]), M, MV, KAP, ALD, jnp.asarray(s[:, 1]), jnp.asarray(s[:, 2])),
          s[:, 3], cond)
    d = dump["dsigmadEe"]
    Ee, E = d[:, 0], d[:, 1]
    num = 2 * E * Me * (-Ee + E + Me) + M * M * (Me - Ee)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.nan_to_num((2 * E * Me * (Ee + E + Me) + M * M * (Me + Ee)) / np.abs(num), posinf=1e16)
    close(electron.dsigma_dEe(jnp.asarray(Ee), jnp.asarray(E), M, MV, KAP, ALD), d[:, 2], cond)


@pytest.mark.parametrize("name,det", [
    ("Ldet_sphere", detector.Sphere((0.0, -1.9, 491.0), 5.0)),
    ("Ldet_cuboid", detector.make_cuboid(0.0, -2.0, 500.0, 3.0, 3.0, 10.0, 0.0, 0.0, 0.0)),
    ("Ldet_rotated", detector.make_cuboid(0.5, -2.0, 500.0, 3.0, 4.0, 10.0, 0.3, 0.05, -0.2)),
    ("Ldet_cylinder", detector.make_cylinder(0.0, -2.0, 500.0, 10.0, 3.0, 0.0, 0.0)),
    ("Ldet_cylinder_tilted", detector.make_cylinder(0.5, -2.0, 500.0, 8.0, 2.5, 0.3, 0.5)),
    ("Ldet_cylinder_across", detector.make_cylinder(0.0, -1.0, 500.0, 6.0, 2.0, math.pi / 2, 0.0)),
])
def test_ldet(dump, name, det):
    if name not in dump:
        pytest.skip(f"v0_dump.txt predates the {name} entries (rebuild the harness)")
    r = dump[name]
    L = np.asarray(detector.ldet(det, jnp.zeros((len(r), 3)), jnp.asarray(r[:, :3]))[0])
    assert ((L > 0) == (r[:, 3] > 0)).all(), "hit/miss disagrees"
    np.testing.assert_allclose(L, r[:, 3], rtol=0, atol=LDET_ABS)


def test_branching_ratios(dump):
    for mx, br in dump["brpi0_to_gamma_dm_dm"]:
        assert branching.brpi0_to_gamma_dm_dm(MV, mx, KAP, ALD) == pytest.approx(br, rel=REL)
    for mx, br in dump["brpi0toVgamma"]:
        assert branching.brpi0toVgamma(MV, mx, KAP, ALD) == pytest.approx(br, rel=REL)
    for mx, br in dump["brV_to_dm_dm"]:
        assert branching.brV_to_dm_dm(MV, mx, KAP, ALD) == pytest.approx(br, rel=REL)


def _cond_sum(*terms):
    """Condition number of a sum: sum of |terms| / |sum|."""
    terms = [np.asarray(t, float) for t in terms]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(sum(np.abs(t) for t in terms) / np.abs(sum(terms)), nan=1e16, posinf=1e16)


def _wpp_cond(z, pt2, mA):
    mp = 0.938272
    H = pt2 + (1 - z) * mA * mA + (z * mp) ** 2
    return 50 + _cond_sum((1 + (1 - z) ** 2) / z, -2 * z * (1 - z) * (2 * mp * mp + mA * mA) / H,
                          4 * z * (1 - z) * (z * mp * mp / H) ** 2, 2 * z * (1 - z) * (z + (1 - z) ** 2) * (mp * mA / H) ** 2,
                          2 * z * ((1 - z) * mA * mA / H) ** 2)


def test_proton_brem(dump):
    if "wpp" not in dump:
        pytest.skip("v0_dump.txt predates the proton-brem entries (rebuild the harness)")
    w = dump["wpp"]
    close(brem.wpp(w[:, 0], w[:, 1], w[:, 2]), w[:, 3], _wpp_cond(w[:, 0], w[:, 1], w[:, 2]))
    d = dump["d2N"]
    E, mA, z, pt = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    mp = 0.938272
    EV = np.sqrt(mA * mA + pt + z * z * (E * E - mp * mp))
    # sigma_pp(s') with s' = 2 mp (E - E_V): the difference cancels as z -> 1; log^2 and the powers add a few units.
    cond = _wpp_cond(z, pt, mA) + 50 * (1 + E / np.abs(E - EV))
    got = np.array([float(brem.d2N(zi, pi, Ei, KAP, mi)) for Ei, mi, zi, pi in zip(E, mA, z, pt)])
    close(got, d[:, 4], cond)
    for E_, zmin, zmax, ptmax, mA_, rate in dump["V_prod_rate"]:
        r = brem.ProtonBrem(E_, zmin, zmax, 0.0, ptmax).v_prod_rate(KAP, mA_)
        # 40,401 positive terms summed in a different order (numpy pairwise against stock's loops)
        assert r == pytest.approx(rate, rel=1e-10)


def _check_sanfordwang(sw, s):
    # (1 - p / (pB - c9)) is exactly 0 at p = ppimax (for the pi0 fits), leaving only rounding; the exponent (up to
    # ~100) adds |argument| to the conditioning.
    c9 = sw.e[9] if sw.kind == "k0" else sw.c[9]
    with np.errstate(divide="ignore"):
        cond = np.nan_to_num(1 / np.abs(1 - s[:, 0] / (sw.pB - c9)), posinf=1e16) + 200
    close(sw.density(jnp.asarray(s[:, 0]), jnp.asarray(s[:, 1])), s[:, 2], cond)


def _check_bmpt_ics(bm, b, alpha):
    p, th = b[:, 0], b[:, 1]
    # xR's numerator cancels large terms, and (1 - xR)^alpha amplifies its error by alpha xR / (1 - xR).
    E, Mm = bm.beam_energy, bm.meson_mass
    Ep = np.sqrt(p * p + Mm ** 2)
    mp = 0.938272
    terms = (bm.s + 2 * mp * mp + Mm ** 2 + 2 * E * mp + 2 * E * Ep + 2 * np.sqrt(E ** 2 - mp * mp) * p * np.abs(np.cos(th))
             + 2 * Ep * mp + Mm ** 2)
    xr = np.asarray(bm.xR(jnp.asarray(p), jnp.asarray(th)))
    with np.errstate(divide="ignore", invalid="ignore"):
        cond_xr = terms / np.abs(xr * (bm.s - 1.88 ** 2 + Mm ** 2))
        cond = 200 + cond_xr * (1 + alpha * np.abs(xr) / np.abs(1 - xr))
    close(bm.ics(jnp.asarray(p), jnp.asarray(th)), b[:, 2], np.nan_to_num(cond, nan=1e16, posinf=1e16))


def test_parent_densities(dump):
    _check_sanfordwang(parents.SanfordWang(), dump["sanfordwang"])
    _check_bmpt_ics(parents.BMPT(120.0, 12.0), dump["bmpt_ics"], 3.45)


def test_eta(dump):
    if "breta_to_gamma_dm_dm" not in dump:
        pytest.skip("v0_dump.txt predates the eta entries (rebuild the harness)")
    for mx, br in dump["breta_to_gamma_dm_dm"]:
        assert branching.breta_to_gamma_dm_dm(MV, mx, KAP, ALD) == pytest.approx(br, rel=REL)
    for mx, br in dump["bretatoVgamma"]:
        assert branching.bretatoVgamma(MV, mx, KAP, ALD) == pytest.approx(br, rel=REL)
    _check_sanfordwang(parents.SanfordWang.k0(), dump["sanfordwang_k0"])
    _check_bmpt_ics(parents.BMPT(120.0, 12.0, choice="k0"), dump["bmpt_k0_ics"], 2.45)


def test_offshell(dump):
    if "d2br_offshell_pi0" not in dump:
        pytest.skip("v0_dump.txt predates the off-shell entries (rebuild the harness)")
    for meson, br_f, d2_f in (("pi0", branching.brpi0_to_gamma_dm_dm, branching.d2brpi0_to_gamma_dm_dm),
                              ("eta", branching.breta_to_gamma_dm_dm, branching.d2breta_to_gamma_dm_dm)):
        for mv, mx, br in dump[f"br_offshell_{meson}"]:
            assert br_f(mv, mx, KAP, ALD) == pytest.approx(br, rel=REL)
        rows = dump[f"d2br_offshell_{meson}"]
        got = [d2_f(mv, mx, KAP, ALD, s, th) for mv, mx, s, th, _ in rows]
        close(got, rows[:, 4])
        # the sampler's shape is the same density up to a constant per (m_V, m_chi)
        osh = offshell.OffShell(meson)
        for mv, mx in {(r[0], r[1]) for r in rows}:
            sel = (rows[:, 0] == mv) & (rows[:, 1] == mx)
            shape = np.asarray(osh.shape(jnp.asarray(rows[sel, 2]), jnp.asarray(rows[sel, 3]), osh.m_meson, mv, mx,
                                         offshell.mv_gamma(mv, mx, KAP, ALD)))
            ratio = rows[sel, 4] / shape
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)


def test_vector_mesons(dump):
    if "br_vector" not in dump:
        pytest.skip("v0_dump.txt predates the vector-meson entries (rebuild the harness)")
    from bdnmc_jax.constants import momega, mphi, mrho
    rows = dump["br_vector"]
    for col, (f, m) in enumerate(((branching.brrho_to_V, mrho), (branching.bromega_to_V, momega),
                                  (branching.brphi_to_V, mphi)), start=2):
        got = [f(mv, mx, KAP, ALD) for mv, mx in rows[:, :2]]
        # the Breit-Wigner's m^2 - m_V^2 cancels near the resonance (rho: stock evaluates it at m_V = 0.77)
        mv = np.full(len(rows), 0.77) if col == 2 else rows[:, 0]
        close(got, rows[:, col], cond=(m * m + mv * mv) / np.maximum(np.abs(m * m - mv * mv), 1e-300))
    close([branching.brV_to_dm_dm(mv, mx, KAP, ALD) for mv, mx in rows[:, :2]], rows[:, 5])
    # the windows: omega and phi are zero outside +-0.1 and +-0.15 GeV, rho above 1.6 GeV
    assert (rows[np.abs(rows[:, 0] - momega) > 0.1 + 1e-9, 3] == 0).all()
    assert (rows[np.abs(rows[:, 0] - mphi) > 0.15 + 1e-9, 4] == 0).all() and (rows[rows[:, 0] > 1.6 + 1e-9, 2] == 0).all()


def test_sanfordwang_parameter_file(dump):
    if "sanfordwang_params" not in dump:
        pytest.skip("v0_dump.txt predates the Sanford-Wang parameter entries (rebuild the harness)")
    params = {"c3": "1.2", "d3": "6.0", "c6": "5.0", "e2": "1.8", "maximum_pi_momentum": "7.0"}
    r = dump["sanfordwang_params"]
    sw = parents.SanfordWang.from_params("pi0", params)
    k0 = parents.SanfordWang.from_params("k0", params)
    assert sw.ppimax == 7.0 and not sw.clip and not k0.clip
    _check_sanfordwang(sw, r[:, [0, 1, 2]])
    _check_sanfordwang(k0, r[:, [0, 1, 3]])


def test_nucleon(dump):
    if "nucleon_table" not in dump:
        pytest.skip("v0_dump.txt predates the NCE_nucleon entries (rebuild the harness)")
    from bdnmc_jax import nucleon
    from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON
    ff = dump["nucleon_ff"]
    for col, f in enumerate((nucleon.F1P, nucleon.F2P, nucleon.F1N, nucleon.F2N), start=1):
        got = np.array([f(float(q)) for q in ff[:, 0]])
        # the BBA-03 fits are ratios of sixth-order polynomials in q^2: the conditioning is that of the polynomial
        close(got, ff[:, col], cond=1e4)
        np.testing.assert_allclose(np.asarray(f(jnp.asarray(ff[:, 0]))), got, rtol=1e-14, atol=0)
    mN = (MASS_PROTON, MASS_NEUTRON)
    e = dump["nucleon_efmin"]
    close([nucleon.efmin(E, mx, mN[int(n)]) for n, mx, E in e[:, :3]], e[:, 3])
    d = dump["nucleon_dsigma"]
    ds = [(nucleon.dsigma_p if n == 0 else nucleon.dsigma_n)(E, Ef, mx, MV, ALD, KAP) for n, mx, E, Ef in d[:, :4]]
    # (E - E_f) cancels at E_f -> E, and the F2 terms against the F1 terms: condition number E / (E - E_f) at most
    with np.errstate(divide="ignore"):
        cond = np.nan_to_num(d[:, 2] / np.abs(d[:, 2] - d[:, 3]), posinf=1e16) + 100
    close(ds, d[:, 4], cond)
    th = np.asarray(nucleon.ef_to_n_theta(jnp.asarray(d[:, 2]), jnp.asarray(d[:, 3]), jnp.asarray(d[:, 1]),
                                          jnp.asarray(np.where(d[:, 0] == 0, MASS_PROTON, MASS_NEUTRON))))
    fin = np.isfinite(d[:, 5]) & np.isfinite(th)
    # the acos argument is +-1 at the window's ends (j = 0, 10 of each 11), where either code may round past it
    ends = np.isin(np.arange(len(d)) % 11, (0, 10))
    assert ((np.isfinite(th) == np.isfinite(d[:, 5])) | ends).all()
    # acos is ill-conditioned near its ends (error ~ sqrt(eps) in the angle): an absolute bound
    np.testing.assert_allclose(th[fin & ~ends], d[fin & ~ends, 5], rtol=0, atol=1e-7)
    t = dump["nucleon_table"]
    for n, tmin, tmax, mx, E, tot, mx_val in t:
        got = nucleon._table_point(nucleon.dsigma_p if n == 0 else nucleon.dsigma_n, E, mx, mN[int(n)], MV, ALD, KAP,
                                   tmin, tmax)
        # the integrator and the minimiser take the same steps as stock, so agreement is at rounding level
        np.testing.assert_allclose(got, (tot, mx_val), rtol=1e-9, atol=0)


def test_coherent_nucleon(dump):
    if "coherent_table" not in dump:
        pytest.skip("v0_dump.txt predates the coherent NCE_nucleon entries (rebuild the harness)")
    from bdnmc_jax import nucleon
    ff = dump["coherent_ff"]
    got = [nucleon.coherent_form_factor(float(q), float(A)) for A, q in ff[:, :2]]
    # 3 j1(x) / x cancels sin(x) / x against cos(x) at small x: condition number ~ 1 / x^2
    x = ff[:, 1] * np.array([nucleon.radius(float(A)) for A in ff[:, 0]])
    with np.errstate(divide="ignore"):
        cond = np.nan_to_num(10.0 / x ** 2, posinf=1.0) + 10
    close(got, ff[:, 2], cond)
    d = dump["coherent_dsigma"]
    ds = np.array([nucleon.dsigma_coherent(E, Ef, mx, MV, ALD, KAP, A, Z) for A, Z, mx, E, Ef in d[:, :5]])
    with np.errstate(divide="ignore"):
        cond = np.nan_to_num(d[:, 3] / np.abs(d[:, 3] - d[:, 4]), posinf=1e16) + 100
    # E_f at the top of the grid can round above E: NaN in both codes (sqrt of a negative q^2)
    fin = np.isfinite(d[:, 5])
    assert (np.isfinite(ds) == fin).all()
    close(ds[fin], d[fin, 5], cond[fin])
    t, tmax_ = dump["coherent_table"], dump["coherent_table_max"][:, 0]
    for (A, Z, mass, tmin, tmax, mx, E, tot), mval in zip(t, tmax_):
        got = nucleon._table_point(nucleon._coherent_dsig(A, Z), E, mx, mass, MV, ALD, KAP, tmin, tmax)
        np.testing.assert_allclose(got, (tot, mval), rtol=1e-9, atol=0)


def test_baryonic_nucleon(dump):
    if "baryonic_table" not in dump:
        pytest.skip("v0_dump.txt predates the NCE_nucleon_baryonic entries (rebuild the harness)")
    from bdnmc_jax import nucleon
    from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON
    funcs = (nucleon.dsigma_p_baryonic, nucleon.dsigma_n_baryonic,
             lambda E, x, mdm, mV, alD, kap: nucleon.dsigma_coherent_baryonic(E, x, mdm, mV, alD, kap, 12.0, 6.0))
    masses = (MASS_PROTON, MASS_NEUTRON, 11.2593)
    d = dump["baryonic_dsigma"]
    ds = np.array([funcs[int(n)](E, Ef, mx, MV, ALD, KAP) for n, mx, E, Ef in d[:, :4]])
    with np.errstate(divide="ignore"):
        cond = np.nan_to_num(d[:, 2] / np.abs(d[:, 2] - d[:, 3]), posinf=1e16) + 100
    fin = np.isfinite(d[:, 4])
    assert (np.isfinite(ds) == fin).all()
    close(ds[fin], d[fin, 4], cond[fin])
    for n, tmin, tmax, mx, E, tot, mval in dump["baryonic_table"]:
        got = nucleon._table_point(funcs[int(n)], E, mx, masses[int(n)], MV, ALD, KAP, tmin, tmax)
        np.testing.assert_allclose(got, (tot, mval), rtol=1e-9, atol=0)


def test_pion_inelastic(dump):
    if "pion_table" not in dump:
        pytest.skip("v0_dump.txt predates the Pion_Inelastic entries (rebuild the harness)")
    from bdnmc_jax import pion_inelastic as pin
    from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON
    ff = pin.form_factor(host=True)
    mN = (MASS_PROTON, MASS_NEUTRON)
    g = dump["pion_gm"]
    close([pin.GM(float(q2), ff) for q2 in g[:, 0]], g[:, 1], 1e3)  # the interpolation's index rounds
    for n, mx, E, lo, hi in dump["pion_er"]:
        a, b, c = pin._er_parts(E, mx, mN[int(n)])
        close(pin.er_max(E, mx, mN[int(n)]), hi)
        close(pin.er_min(E, mx, mN[int(n)]), lo, (a + b) / abs(a - b))
    t = dump["pion_theta"]
    got = np.array([pin.er_to_theta(E, ER, mx, mN[int(n)]) for n, mx, E, ER in t[:, :4]])
    # compared as cos(theta): acos is ill-conditioned at the window's ends, where cos theta is 1 (both codes NaN
    # where rounding takes it above 1)
    assert (np.isnan(got) == np.isnan(t[:, 4])).all()
    ok = ~np.isnan(got)
    np.testing.assert_allclose(np.cos(got[ok]), np.cos(t[ok, 4]), rtol=0, atol=1e-12)
    d = dump["pion_dsigma"]
    branch = {0: pin.DELTA_TO_PI0, 2: pin.DELTA_TO_PI0 + pin.DELTA_TO_PION_CHARGED}
    ds = np.array([pin.dsigma(E, ER, mx, MV, ALD, KAP, mN[int(n)], ff, branch[int(fs)])
                   for fs, n, mx, E, ER in d[:, :5]])
    # relative to the peak of its window (the 11 points of one fs, nucleon, mass and energy): at the window's end
    # dsigma goes to 0 and its numerator cancels, so a relative bound cannot hold there
    peak = np.repeat(np.abs(d[:, 5]).reshape(-1, 11).max(axis=1), 11)
    assert (np.abs(ds - d[:, 5]) <= 1e-11 * peak).all(), np.max(np.abs(ds - d[:, 5]) / peak)
    inner = np.abs(d[:, 5]) > 1e-3 * peak
    np.testing.assert_allclose(ds[inner], d[inner, 5], rtol=1e-10, atol=0)
    emin = {}
    for fs, mx, e in dump["pion_emin"]:
        emin[(int(fs), mx)] = max(mx + 0.1 / 100.0, max(pin.edm_kinetic_min(mx, MASS_NEUTRON),
                                                         pin.edm_kinetic_min(mx, MASS_PROTON)))
        assert emin[(int(fs), mx)] == pytest.approx(e, rel=1e-15)
    for (fs, mx), e0 in emin.items():
        _, sig, smax = pin.tables(mx, MV, ALD, KAP, e0, 8.9, 0.1, ff, branch[fs])
        res = (8.9 - e0) / (sig.shape[1] - 1)
        rows = dump["pion_table"][(dump["pion_table"][:, 0] == fs) & (dump["pion_table"][:, 1] == mx)]
        tab = [np.r_[v, 0.0] for v in (sig[0], sig[1], smax[0], smax[1])]
        got = np.array([[pin._interp_host(E, e0, 8.9, res, y) for y in tab] for E in rows[:, 2]])
        np.testing.assert_allclose(got, rows[:, 3:], rtol=1e-9, atol=0)


def test_inelastic_nucleon(dump):
    if "inel_xs" not in dump:
        pytest.skip("v0_dump.txt predates the Inelastic_Nucleon_Scatter entries (rebuild the harness)")
    from bdnmc_jax import inelastic_nucleon as inel
    params = Path(__file__).resolve().parents[1] / "phase0" / "cards" / "params"
    names = ("inelastic_nucleon_even.dat", "inelastic_nucleon_uneven.dat")
    for t, b, E, xp, xn, e_min, e_max in dump["inel_xs"]:
        eps_f, ald_f, Et, sp, sn = inel.read_table(params / names[int(t)])
        chan = inel.CHANNELS[int(b)]
        f = inel.scale(chan, KAP, ALD, eps_f, ald_f) * inel.FEMTOBARN * 100.0 ** 2
        assert (Et[0], Et[-1]) == (e_min, e_max)
        res = (Et[-1] - Et[0]) / (len(Et) - 1)
        for y, ref in ((sp, xp), (sn, xn)):
            sc = inel.InelasticNucleon(Et[0], Et[-1], res, jnp.asarray(np.stack([np.r_[y * f, 0.0]] * 2)),
                                       jnp.ones(2))
            got = float(inel.interpolate(sc, 0, jnp.asarray(E)))
            assert got == pytest.approx(ref, rel=1e-12, abs=0)


def test_pseudoscalar(dump):
    if "ps_model" not in dump:
        pytest.skip("v0_dump.txt predates the Pseudoscalar_Mediator entries (rebuild the harness)")
    from bdnmc_jax import pseudoscalar as ps
    mchi, ma, gchi, gq, ge, smin, smax = dump["ps_model"][0]
    sc = ps.PseudoscalarElectron(mchi, ma, gchi, ge, smin, smax)
    d = dump["ps_dsigma"]
    Ei, Ef = jnp.asarray(d[:, 0]), jnp.asarray(d[:, 1])
    close(ps.dsigma(Ei, Ef, mchi, ma, gchi, ge), d[:, 2], 1e3)  # (Ef - me)^2 cancels at the window's low end
    close(ps.sigma_Ef(Ei, Ef, mchi, ma, gchi, ge), d[:, 3], 1e2)
    th = np.asarray(ps.theta_from_e2f(Ef, Ei, mchi, Me))
    assert (np.isnan(th) == np.isnan(d[:, 4])).all()
    ok = ~np.isnan(th)
    np.testing.assert_allclose(np.cos(th[ok]), np.cos(d[ok, 4]), rtol=0, atol=1e-12)  # acos is ill-conditioned at 0
    s = dump["ps_sigma"]
    E = jnp.asarray(s[:, 0])
    close(ps.e2f_max(E, mchi, Me), s[:, 3], cond_ee_theta(s[:, 0], 1.0))
    close(ps.e2f_min(E, mchi, Me), s[:, 4], cond_ee_theta(s[:, 0], ps.COS_HALF_PI))
    # sigma_tot is a difference of the antiderivative at the window's ends: bounded by those terms' size
    hi, lo = np.asarray(ps.scat_max(sc, E)), np.asarray(ps.scat_min(sc, E))
    scale = np.abs(np.asarray(ps.sigma_Ef(E, jnp.asarray(hi), mchi, ma, gchi, ge))) + np.abs(
        np.asarray(ps.sigma_Ef(E, jnp.asarray(lo), mchi, ma, gchi, ge)))
    got = np.asarray(ps.sigma_tot(sc, E))
    assert (np.abs(got - s[:, 1]) <= 1e-12 * scale + 1e-300).all()
    close(ps.dsigma(E, jnp.asarray(lo), mchi, ma, gchi, ge), s[:, 2], 1e3)  # dsig_max: dsigma at max(E_min, E2fMin)
    for E0, ma_, gq_, rate in dump["ps_brem_rate"]:
        dist = ps.PseudoscalarBrem(E0, 0.1, 0.9, 0.0, 1.0, g_quark=gq_)
        assert dist.v_prod_rate(None, ma_) == pytest.approx(rate, rel=1e-11)
    b = dump["ps_brem_d2N"]
    close(ps.split(b[:, 1], b[:, 2], ma, gq), b[:, 3])
    close(np.array([float(ps.d2N(z, pt, E0, ma, gq)) for E0, z, pt in b[:, :3]]), b[:, 4], 10.0)


def test_scalar(dump):
    if "scalar_model" not in dump:
        pytest.skip("v0_dump.txt predates the Dark_Scalar entries (rebuild the harness)")
    from bdnmc_jax import scalar
    m_s, el, eq, ew, E, width, w_ee = dump["scalar_model"][0]
    assert scalar.s_width(m_s, el, eq, ew) == pytest.approx(width, rel=1e-12)
    assert scalar.s_to_2leptons(el, m_s, Me) == pytest.approx(w_ee, rel=1e-12)
    for ms, l_, q_, w_, ee, mm, tt, gg in dump["scalar_width"]:
        got = (scalar.s_to_2leptons(l_, ms, Me), scalar.s_to_2leptons(l_, ms, scalar.mmu),
               scalar.s_to_2leptons(l_, ms, scalar.MASS_TAU), scalar.s_to_2photon(l_, q_, w_, ms))
        # betha^3 cancels just above threshold (0.2116 GeV for the muon): condition ~ 3 / (1 - (2m/m_S)^2); the
        # photon amplitudes (complex logs, std::pow of a complex) may partly cancel in their sum
        for g, r, m_l in zip(got, (ee, mm, tt, gg), (Me, scalar.mmu, scalar.MASS_TAU, None)):
            cond = 1e3 if m_l is None else 3 / abs(1 - (2 * m_l / ms) ** 2) if ms > 2 * m_l else 1.0
            close(g, r, cond)
    for x, re, im in dump["scalar_ff"]:
        f = scalar.form_factor(x)
        close(f.real, re, 1e3)  # the log of (1 + r) / (1 - r) loses digits as x -> 1+ and x -> inf
        assert f.imag == pytest.approx(im, rel=1e-12, abs=1e-300)
    s = dump["scalar_sigma_pp"]
    close(scalar.sigma_pp(s[:, 0]), s[:, 1], 1e2)  # Z + B log^2 - C2 (...) cancels near its minimum
    b = dump["scalar_brem"]
    close(scalar.split(b[:, 0], b[:, 1], m_s, eq), b[:, 2])
    close(scalar.d2N(b[:, 0], b[:, 1], E, m_s, eq), b[:, 3], 1e3)  # E_beam - E_S + m_p cancels mildly at large z
    for E0, z0, z1, p0, p1, rate, stot in dump["scalar_rate"]:
        dist = scalar.ScalarBrem(E0, z0, z1, p0, p1, eps_q=eq)
        assert scalar.sig_tot(E0) == pytest.approx(stot, rel=1e-12)
        assert dist.v_prod_rate(None, m_s) == pytest.approx(rate / stot, rel=1e-11)
    d = dump["scalar_decay_prob"]
    t1, t2, tau = (jnp.asarray(d[:, k]) for k in range(3))
    # exp(-t2 / tau) - exp(-t1 / tau) cancels for (t2 - t1) << tau: condition ~ tau / (t2 - t1)
    close(scalar.decay_probability(t1, t2, tau), d[:, 3], np.maximum(1.0, d[:, 2] / (d[:, 1] - d[:, 0])))


def test_idm(dump):
    if "idm_model" not in dump:
        pytest.skip("v0_dump.txt predates the Inelastic_Dark_Matter entries (rebuild the harness)")
    from bdnmc_jax import idm
    from bdnmc_jax.constants import MASS_NEUTRON, MASS_PION_NEUTRAL, MASS_PROTON, brpi0to2gamma
    mA, m1, m2, eps, ad, wA = dump["idm_model"][0]
    assert idm.gamma_a_to_dm1_dm2(mA, m1, m2, ad) + idm.gamma_v_to_visible(mA, eps) == pytest.approx(wA, rel=1e-12)
    for mA_, a, b, g, vis, br in dump["idm_gamma"]:
        close(idm.gamma_a_to_dm1_dm2(mA_, a, b, 0.1), g)
        close(idm.gamma_v_to_visible(mA_, 1e-3), vis)
        close(idm.br_meson_to_v_gamma(MASS_PION_NEUTRAL, brpi0to2gamma, mA_, 1e-3), br)
    r = dump["idm_rratio"]
    close([idm.rratio(x) for x in r[:, 0]], r[:, 1])
    amps = {0: idm.meson_amp2, 1: idm.dm2_amp2, 2: idm.dm2_amp2}
    for k, m0, a, b, c3, m12, c, m23s, amp, dw in dump["idm_threebody"]:
        k = int(k)
        f = lambda s12, s23: amps[k](s12, s23, m0, a, b, c3, mA, wA, ad, eps)  # noqa: E731
        close(idm.cos_to_m23s(m12 * m12, c, m0, a, b, c3), m23s, 1e3)
        close(f(m12 * m12, m23s), amp, 1e4)  # the amplitudes are sums of terms of both signs
        close(idm.d_width(f, np.array(m12), np.array(c), m0, a, b, c3), dw, 1e4)
    w = {}
    for k, P, m0, a, b, c3, val in dump["idm_width"]:
        w.setdefault(int(k), {})[int(P)] = (m0, a, b, c3, val)
    for k, by_p in w.items():
        m0, a, b, c3, s1000 = by_p[1000]
        s500 = by_p[500][4]
        f = lambda s12, s23: amps[k](s12, s23, m0, a, b, c3, mA, wA, ad, eps)  # noqa: E731
        got = idm.integrate_width(f, m0, a, b, c3, breaks=idm._peak_breaks(mA, wA) if k == 0 else ())
        # Simpson in cos is exact (|M|^2 is quadratic in cos); in m12 its error is below its own refinement step
        assert got == pytest.approx(s1000, rel=10 * abs(s500 - s1000) / s1000 + 1e-10), (k, got, s1000, s500)
    tm = (Me, MASS_PROTON, MASS_NEUTRON, 11.2593)
    for k, d, E1, lo, hi in dump["idm_e4"]:
        mi, mo, mt = (m2, m1, tm[int(k)]) if d else (m1, m2, tm[int(k)])
        glo, ghi = idm.e4_window(E1, mi, mt, mo, mt, xp=np)
        close(glo, lo, 1e8)  # E4 = (m2^2 + m4^2 - t) / 2 m2: t cancels against 2 m^2 near threshold
        close(ghi, hi, 1e8)
    for k, d, E1, E4, ds, th in dump["idm_dsigma"]:
        k = int(k)
        mi, mo, mt = (m2, m1, tm[k]) if d else (m1, m2, tm[k])
        if k == 0:
            got = idm.dsigma_e(E1, E4, mi, mo, mA, ad, eps)
        elif k == 3:
            got = idm.dsigma_coherent(E1, E4, mi, mo, 12.0, 6.0, mt, mA, ad, eps)
        else:
            got = idm.dsigma_n(E1, E4, mi, mo, mt, k == 2, mA, ad, eps)
        close(got, ds, 1e8)
        close(float(idm.theta_from_e4(E1, E4, mi, mt, mo, mt)), th, 1e8)


def test_adp(dump):
    if "adp_gamma" not in dump:
        pytest.skip("v0_dump.txt predates the Axion_Dark_Photon entries (rebuild the harness)")
    from bdnmc_jax import axion, idm
    from bdnmc_jax.constants import MASS_PION_NEUTRAL as MPI
    for g, ma, mA, w in dump["adp_gamma"]:
        close(axion.gamma_a_gamma(ma, mA, g), w, 1e3)  # (mA^2 - ma^2)^3 cancels near mA = ma
    g = 1e-4
    amps = {0: lambda m0, a, b, c3: (lambda s12, s23: axion.meson_amp2(s12, s23, MPI, a, b, c3, g)),
            1: lambda m0, a, b, c3: (lambda s12, s23: axion.meson_amp2(s12, s23, MPI, a, b, c3, g)),
            2: lambda m0, a, b, c3: (lambda s12, s23: axion.meson_amp2(s12, s23, m0, a, b, c3, g)),
            3: lambda m0, a, b, c3: (lambda s12, s23: axion.eea_amp2(s12, s23, m0, a, c3, g))}
    geom = {}
    for k, m0, a, b, c3, m12, c, m23s, amp, dw in dump["adp_threebody"]:
        k = int(k)
        geom[k] = (m0, a, b, c3)
        f = amps[k](m0, a, b, c3)
        close(idm.cos_to_m23s(m12 * m12, c, m0, a, b, c3), m23s, 1e3)
        close(f(m12 * m12, m23s), amp, 1e5)  # sums of terms of both signs
        close(idm.d_width(f, np.array(m12), np.array(c), m0, a, b, c3), dw, 1e5)
    for k, width, br in dump["adp_br"]:
        m0, a, b, c3 = geom[int(k)]
        # the 100 x 100 Riemann sum, summed in another order
        close(axion.riemann_width(amps[int(k)](m0, a, b, c3), m0, a, b, c3) / width, br, 1e5)
    mA = 0.05
    for ma, d, E1, lo, hi in dump["adp_e4"]:
        mi, mo = (mA, ma) if d else (ma, mA)
        glo, ghi = idm.e4_window(E1, mi, Me, mo, Me, xp=np)
        close(glo, lo, 1e8)
        close(ghi, hi, 1e8)
    for ma, d, E1, E4, ds in dump["adp_dsigma"]:
        close(axion.dsigma_ax(E1, E4, int(d), mA, g), ds, 1e8)  # t = 2 m_e^2 - 2 m_e E4 cancels near E4 = m_e
    for s, t, mA_, amp in dump["adp_amp"]:
        close(axion.axion_dp_amp(s, t, mA_, Me, g), amp, 1e6)
