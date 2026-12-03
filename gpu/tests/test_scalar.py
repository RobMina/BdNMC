"""Dark_Scalar: the widths and stock's branching ratios, the brem rate's adaptive cubature, the decay probability and
time (float32 form, the truncated exponential), the pipeline's candidates (the scalar's decay in the detector, its
leptons), the text output against stock's line format, and the refusals."""
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import output, pipeline, rng, scalar
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import MASS_ELECTRON as Me, MASS_MUON as Mmu, speed_of_light

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "phase0" / "cards" / "smoke" / "scalar_brem.dat"
MS, EL, EQ = 0.3, 1e-4, 1e-4


def _card(tmp_path, drop=(), extra=(), **keys):
    lines = [ln for ln in CARD.read_text().splitlines() if ln.split()[:1] not in [[d] for d in drop]]
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:
            lines.append(f"{k} {v}")
    path = tmp_path / "scalar.dat"
    path.write_text("\n".join(list(lines) + list(extra)) + "\n")
    return path


def test_branching_and_widths():
    # stock's mu mu channel takes the ee branching ratio (Scalar_Mediator.cpp:155)
    ee, mm = scalar.branching(MS, EL, EQ, EQ)
    assert mm == ee > 0
    ee_t, mm_t = scalar.branching(MS, EL, EQ, EQ, stock=False)
    assert ee_t == ee and mm_t > 0.99
    assert scalar.branching(0.2, EL, EQ, EQ)[1] == 0.0  # below 2 m_mu
    assert scalar.s_to_2leptons(EL, 2 * Mmu, Mmu) == 0.0
    # the widths' sum, the lifetime and br_total as SignalDecay_2 builds them
    w = scalar.s_width(MS, EL, EQ, EQ)
    assert w == pytest.approx(sum(scalar.s_to_2leptons(EL, MS, m) for m in (Me, Mmu, scalar.MASS_TAU))
                              + scalar.s_to_2photon(EL, EQ, EQ, MS), rel=1e-15)
    sc = scalar.build(parse_card(CARD))
    assert sc.lifetime == scalar.hbar / w and sc.br_total == 2 * ee and sc.e_min == 0.035


def test_brem_rate():
    # the adaptive cubature converges to the integral (its first doubling meets the 1 % goal here); the rate is per
    # proton (divided by sigma_pp(2 m_p (E + 2 m_p)))
    from scipy import integrate
    b = scalar.ScalarBrem(120.0, 0.1, 0.9, 0.0, 1.0, eps_q=EQ)
    rate = b.v_prod_rate(None, MS)
    ref, _ = integrate.dblquad(lambda pt, z: scalar.d2N(z, pt, 120.0, MS, EQ), 0.1, 0.9, 0.0, 1.0, epsabs=0,
                               epsrel=1e-10)
    assert rate == pytest.approx(ref / scalar.sig_tot(120.0), rel=1e-6)
    assert scalar.ScalarBrem(120.0, 0.9, 0.1, 0.0, 1.0, eps_q=EQ).v_prod_rate(None, MS) == 0.0
    with pytest.raises(ValueError):
        scalar.ScalarBrem(120.0, 0.1, 0.9, 1.0, 0.5, eps_q=EQ).check()


def test_decay_probability_float32():
    # stock's difference of exponentials is all rounding in float32 for (t2 - t1) << tau; the expm1 form is not
    t1 = np.array([1e-9, 1.6e-6, 1.6e-6, 1.7e-6], np.float32)
    dt = np.array([1e-10, 3.3e-8, 3e-10, 1e-12], np.float32)
    tau = np.array([1e-9, 1e-7, 1e-3, 1e2], np.float32)
    got = np.asarray(scalar.decay_probability(jnp.asarray(t1), jnp.asarray(t1 + dt), jnp.asarray(tau)))
    assert got.dtype == np.float32
    a, b, T = (x.astype(float) for x in (t1, t1 + dt, tau))
    ref = np.exp(-a / T) * -np.expm1(-(b - a) / T)
    np.testing.assert_allclose(got, ref, rtol=2e-6)
    # float64 keeps stock's form
    np.testing.assert_allclose(np.asarray(scalar.decay_probability(jnp.asarray(a), jnp.asarray(b), jnp.asarray(T))),
                               np.abs(np.exp(-b / T) - np.exp(-a / T)), rtol=1e-14)


@pytest.mark.parametrize("tau", [3e-8, 1e-6, 1e3])
def test_decay_time(tau):
    # the inverse of the exponential truncated to [t1, t2]: inside it, with the truncated exponential's mean
    t1, t2 = 1.6e-6, 1.65e-6
    u = (np.arange(200_000) + 0.5) / 200_000
    t = np.asarray(scalar.decay_time(jnp.asarray(t1), jnp.asarray(t2), jnp.asarray(tau), jnp.asarray(u)))
    assert (t >= t1).all() and (t <= t2).all() and (np.diff(t) >= 0).all()
    d = t2 - t1
    mean = t1 + tau - d / np.expm1(d / tau)
    assert t.mean() == pytest.approx(mean, rel=1e-9)


def test_events(tmp_path):
    path = _card(tmp_path)
    det, sc, chans = pipeline.setup(parse_card(path))
    ch = chans[0]
    assert ch.kind == "scalar" and ch.vnum == pytest.approx(47350.9, rel=1e-6)  # stock's smoke run's Vnum
    res = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=4)
    c = res["candidates"]
    live = np.asarray(c["prob"]) > 0
    assert live.sum() > 100 and res["se_weighted"] > 0
    # one candidate per trial: the scalar itself
    trial = np.asarray(c["block"]).astype(np.int64) * rng.BLOCK + np.asarray(c["trial"])
    assert len(np.unique(trial)) == len(trial)
    dm, vtx, cr, l1, l2, chan = (np.asarray(c[k])[live] for k in ("dm", "vertex", "crossing", "electron", "lepton2",
                                                                    "decay_channel"))
    # probability: br_total x |exp(-t2 / tau gamma) - exp(-t1 / tau gamma)|, t = E x crossing / c
    T = sc.lifetime * dm[:, 0] / MS
    t1, t2 = dm[:, 0] * cr[:, 0] / speed_of_light, dm[:, 0] * cr[:, 1] / speed_of_light
    np.testing.assert_allclose(np.asarray(c["prob"])[live], sc.br_total * np.abs(np.exp(-t2 / T) - np.exp(-t1 / T)),
                               rtol=1e-9)
    assert (dm[:, 0] >= sc.e_min).all() and not (np.asarray(c["prob"])[~live] > 0).any()
    # the vertex lies on the scalar's path between its entry and exit, at the decay time
    np.testing.assert_allclose(vtx[:, :3], vtx[:, 3:] * speed_of_light / dm[:, :1] * dm[:, 1:], rtol=1e-12)
    assert ((vtx[:, 3] >= t1 * (1 - 1e-12)) & (vtx[:, 3] <= t2 * (1 + 1e-12))).all()
    assert ((vtx[:, 2] > 495 - 1e-9) & (vtx[:, 2] < 505 + 1e-9)).all()
    # the leptons: the channel's mass, momentum and energy conserved, invariant mass m_S
    m_l = np.where(chan == 0, Me, Mmu)
    for lep in (l1, l2):  # a lepton emitted backwards has E << E_S: the boost leaves it eps x E_S absolute
        assert (np.abs(lep[:, 0] - np.sqrt(m_l ** 2 + (lep[:, 1:] ** 2).sum(1))) <= 1e-12 * lep[:, 0]
                + 1e-14 * dm[:, 0]).all()
    np.testing.assert_allclose(l1 + l2, dm, rtol=1e-10, atol=1e-12)
    # stock's branching: ee and mu mu equally likely (both have BR(ee))
    f = chan.mean()
    assert abs(f - 0.5) < 5 * np.sqrt(0.25 / len(chan))
    # the leptons start inside the detector: entry 0, exit > 0
    lc = np.asarray(c["lepton_crossing"])[live]
    assert (lc[:, [0, 2]] == 0).all() and (lc[:, [1, 3]] > 0).all()


def test_text_output(tmp_path):
    # stock's lines (its smoke run of this card): Dark_Scalar from (0, 0, 0, 0) to the decay point with its entry and
    # exit distances, then Decay_Electron and Decay_Positron (or Decay_Muon and Decay_Antimuon) from the decay point,
    # end zero, entry 0 and their exit distance; the Summary's model report is m_S eps_q eps_l eps_W Gamma_S
    path = _card(tmp_path)
    res = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=4)
    text, summ = tmp_path / "events.dat", tmp_path / "summary.dat"
    n = output.write_text(res, text, summ)
    lines = text.read_text().splitlines()
    first = lines.index("event 1")
    s, a, b = (lines[first + k].split() for k in (1, 2, 3))
    assert s[0] == "Dark_Scalar" and float(s[5]) == MS and [float(v) for v in s[6:10]] == [0, 0, 0, 0]
    assert (a[0], b[0]) in (("Decay_Electron", "Decay_Positron"), ("Decay_Muon", "Decay_Antimuon"))
    assert a[6:10] == s[10:14] == b[6:10] and [float(v) for v in a[10:14]] == [0, 0, 0, 0] and float(a[15]) == 0
    summary = [ln for ln in lines if ln.startswith(" Summary")][0].split()
    w = scalar.s_width(MS, EL, EQ, EQ)
    np.testing.assert_allclose([float(v) for v in summary[2:7]], [MS, EQ, EL, EQ, w], rtol=1e-9)
    assert summary[7] == "Scalar_Signal_Decay"
    assert summ.read_text().splitlines()[1].startswith("Dark_Bremsstrahlung 0.3 0.0001 0.0001 0.0001 7.85394e-18 ")
    sys.path.insert(0, str(ROOT / "validation"))
    from extract_stock import extract
    back = extract(text)
    assert len(back["electron"]) == np.asarray(res["accepted_mask"]).sum() == n > 0
    assert set(back["lepton_name"]) <= {"Decay_Electron", "Decay_Muon"} and len(back["lepton2"]) == n
    np.testing.assert_array_equal(back["dm"], back["parent"])
    hep = tmp_path / "events.hepevt"
    assert output.write_hepevt(res, hep) == n
    pdg = {ln.split()[1] for ln in hep.read_text().splitlines() if len(ln.split()) > 2}
    assert pdg <= {"11", "-11", "13", "-13"}


def test_weighted_and_unweighted_se(tmp_path):
    # weighted se = sum(br_total x prob) / trials x Vnum; unweighted = accepted / trials x Vnum x pMax
    path = _card(tmp_path)
    res = pipeline.run(path, 4 * rng.BLOCK, seed=5, batch=4)
    c = res["candidates"]
    prob = np.asarray(c["prob"])
    assert res["se_weighted"] == pytest.approx(prob.sum() / res["trials"] * res["vnum"], rel=1e-12)
    assert res["se"] == pytest.approx(res["accepted"] / res["trials"] * res["vnum"] * prob.max(), rel=1e-12)


def test_refusals(tmp_path):
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(_card(tmp_path, signal_channel="NCE_electron")))
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(_card(tmp_path, timing_cut=1e-9)))
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(_card(tmp_path)), parent_sampler="envelope")
    with pytest.raises(ValueError, match="epsilon_q"):
        pipeline.setup(parse_card(_card(tmp_path, drop=("epsilon_q",))))
    with pytest.raises(ValueError, match="m_S <= 2 m_e"):
        pipeline.setup(parse_card(_card(tmp_path, dark_scalar_mass=0.001)))
    with pytest.raises(ValueError):
        pipeline.setup(parse_card(_card(tmp_path, zmin=0.95)))  # zmax < zmin: stock throws
    # epsilon_W defaults to epsilon_q
    assert scalar.params(parse_card(_card(tmp_path)))[3] == EQ
    assert scalar.params(parse_card(_card(tmp_path, epsilon_W=5e-4)))[3] == 5e-4
