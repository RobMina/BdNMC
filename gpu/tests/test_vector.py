"""Vector mesons (rho_decay, omega_decay, phi_decay): branching ratios and their windows, Vnum, the mixing kinematics
(V takes the meson's momentum with mass m_V, then V -> chi chi with both DM tested), closed channels, the refused
combinations, particle_list parents, and text output."""
from pathlib import Path

import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import branching, output, parents, pipeline, rng
from bdnmc_jax.card import parse_card
from bdnmc_jax.constants import momega, mphi, mrho

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "phase0" / "cards" / "ref"
MASS = {"rho_decay": mrho, "omega_decay": momega, "phi_decay": mphi}
BR = {"rho_decay": branching.brrho_to_V, "omega_decay": branching.bromega_to_V, "phi_decay": branching.brphi_to_V}


def _card(tmp_path, stem, **keys):
    lines = (REF / f"{stem}.dat").read_text().splitlines()
    for k, v in keys.items():
        lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
    path = tmp_path / f"{stem}.dat"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_windows_and_line_shapes():
    kap, ald, mx = 1e-3, 0.1, 0.005
    assert branching.bromega_to_V(momega + 0.1001, mx, kap, ald) == 0 == branching.bromega_to_V(momega - 0.1001, mx,
                                                                                                    kap, ald)
    assert branching.brphi_to_V(mphi + 0.1501, mx, kap, ald) == 0 and branching.brrho_to_V(1.6001, mx, kap, ald) == 0
    assert branching.bromega_to_V(momega, mx, kap, ald) > branching.bromega_to_V(momega + 0.05, mx, kap, ald) > 0
    # rho: its value at m_V = 0.77 times exp(-14 (0.77 - m_V)) below, exp(20 (0.77 - m_V)) above
    r = branching.brrho_to_V(0.77, mx, kap, ald)
    assert branching.brrho_to_V(0.67, mx, kap, ald) == pytest.approx(r * np.exp(-1.4), rel=1e-14)
    assert branching.brrho_to_V(0.87, mx, kap, ald) == pytest.approx(r * np.exp(-2.0), rel=1e-14)
    # stock's quirk, kept: rho is evaluated at m_V 0.77, so it is 0 once 2 m_chi >= 0.77 whatever m_V is
    assert branching.brrho_to_V(1.2, 0.4, kap, ald) == 0 and branching.brV_to_dm_dm(1.2, 0.4, kap, ald) > 0
    # the channel's ratio includes V -> chi chi, which is 0 for m_V <= 2 m_chi
    assert branching.vector_channel(branching.brphi_to_V)(1.0, 0.5, kap, ald) == (0.0, False)


@pytest.mark.parametrize("stem", ["he_rho_cuboid_mv0770", "he_omega_cuboid_mv0740", "mb_phi_mv1020"])
def test_channel_vnum_and_mixing_kinematics(stem):
    card_path = REF / f"{stem}.dat"
    card = parse_card(card_path)
    (ch,) = pipeline.setup(card)[2]
    name = card.channels[0].production_channel
    br = BR[name](card.mass_v, card.mass_dm, card.epsilon, card.alpha_d) * branching.brV_to_dm_dm(
        card.mass_v, card.mass_dm, card.epsilon, card.alpha_d)
    assert ch.mixing and ch.offshell is None and ch.m_meson == MASS[name]
    assert ch.vnum == pytest.approx(br * card.pot * card.channels[0].meson_per_pi0 * card.pi0_per_pot, rel=1e-15)
    res = pipeline.run(card_path, 4 * rng.BLOCK, seed=3, batch=2)
    c = res["candidates"]
    assert res["n_hits"] > 0
    par, med, dm = (np.asarray(c[k], dtype=float) for k in ("parent", "mediator", "dm"))
    mass2 = lambda p: p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)  # noqa: E731
    np.testing.assert_allclose(mass2(par), MASS[name] ** 2, rtol=1e-6)
    np.testing.assert_allclose(mass2(med), card.mass_v ** 2, rtol=1e-6)
    np.testing.assert_allclose(med[:, 1:], par[:, 1:], rtol=0, atol=0)  # V takes the meson's three-momentum
    np.testing.assert_allclose(mass2(dm), card.mass_dm ** 2, rtol=1e-5)
    # both DM of a decay can hit (unlike brem); their slots are trial and trial + BLOCK
    assert np.isfinite(c["electron"][c["prob"] > 0]).all() and res["accepted"] > 0


def test_a_vector_meson_outside_its_window_is_closed(tmp_path):
    card = _card(tmp_path, "he_omega_cuboid_mv0740", dark_photon_mass=0.95, dark_matter_mass=0.3)
    with pytest.raises(pipeline.ClosedChannel):
        pipeline.setup(parse_card(card))


def _small_list(tmp_path):
    """The list card he_vec_list_cuboid_mv0800 with its list (not in the repository) replaced by 2^16 rows of
    BMPT momenta (he_rho_cuboid's parents) at positions spread over 0-50 m along z."""
    (ch,) = pipeline.setup(parse_card(REF / "he_rho_cuboid_mv0770.dat"))[2]
    p = np.asarray(parents.sample_block(ch.dist, rng.block_key(9, 0, 0), rng.BLOCK, ch.fmax, ch.m_meson)[0])
    pos = np.zeros((len(p), 4))
    pos[:, 2] = np.linspace(0.0, 50.0, len(p))
    rows = np.column_stack([p[:, 1:], np.ones(len(p)), pos])
    lst = tmp_path / "vec_list.dat"
    lst.write_text("# px py pz E x y z t\n" + "\n".join(" ".join("%.17g" % v for v in r) for r in rows) + "\n")
    lines = [f"particle_list_file {lst}" if ln.startswith("particle_list_file ") else ln
             for ln in (REF / "he_vec_list_cuboid_mv0800.dat").read_text().splitlines()]
    card = tmp_path / "vec_list_card.dat"
    card.write_text("\n".join(lines) + "\n")
    return card


def test_the_list_card_leaves_phi_out_and_runs_rho_and_omega(tmp_path):
    card = _small_list(tmp_path)
    closed = []
    _, _, chans = pipeline.setup(parse_card(card), closed=closed)
    assert closed == ["phi_decay"] and [ch.name for ch in chans] == ["rho_decay", "omega_decay"]
    assert all(ch.kind == "list" and ch.mixing for ch in chans)
    res = pipeline.run(card, 2 * rng.BLOCK, seed=2)
    c = res["candidates"]
    for i, name in enumerate(("rho_decay", "omega_decay")):
        p = np.asarray(c["parent"][c["channel"] == i], dtype=float)
        if len(p):  # the list rows' energy is recomputed with the vector meson's mass
            np.testing.assert_allclose(p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1), MASS[name] ** 2, rtol=1e-6)
    # stock's vector GenDM never links the V to the meson: the DM start at (0, 0, 0, 0) although the list gives the
    # meson a position (kept in `origin`, written on the meson line)
    live = c["prob"] > 0
    vtx, dm = np.asarray(c["vertex"][live], dtype=float), np.asarray(c["dm"][live], dtype=float)
    assert (np.abs(np.asarray(c["origin"])[:, :3]).max(axis=1) > 0).any()
    np.testing.assert_allclose(np.cross(vtx[:, :3], dm[:, 1:]), 0, atol=1e-6 * np.abs(vtx[:, :3]).max() * np.abs(dm).max())


@pytest.mark.parametrize("change", [("production_distribution bmpt", "production_distribution bpmt_k0"),
                                    ("production_distribution bmpt", "production_distribution k0_sanfordwang")])
def test_unvalidated_vector_distributions_are_refused(change, tmp_path):
    text = (REF / "he_rho_cuboid_mv0770.dat").read_text().replace(*change)
    (tmp_path / "c.dat").write_text(text)
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(tmp_path / "c.dat"))


def test_the_envelope_sampler_is_refused_for_vector_mesons():
    with pytest.raises(NotImplementedError):
        pipeline.setup(parse_card(REF / "he_rho_cuboid_mv0770.dat"), "envelope")


def test_text_output_parent_line(tmp_path):
    res = pipeline.finish(pipeline.candidates(REF / "he_phi_cuboid_mv0950.dat", 2 * rng.BLOCK, seed=4))
    path = tmp_path / "events.dat"
    assert output.write_text(res, path, run="v") > 0
    lines = path.read_text().splitlines()
    first = lines.index("event 1")
    meson, v = lines[first + 1].split(), lines[first + 2].split()
    assert meson[0] == "phi" and float(meson[5]) == mphi
    assert v[0] == "V" and float(v[5]) == 0.95
