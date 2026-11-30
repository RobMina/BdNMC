"""Small card options: `dist_mod position_offset` (stoi offsets added to the parent's origin), `max_meson_momentum`
(BMPT's upper momentum), Sanford-Wang parameter files, and `timing_cut` (each accepted DM counts with its timing
factor)."""
import math
from pathlib import Path

import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import output, parents, pipeline, rng
from bdnmc_jax.card import parse_card, parse_parameter_file
from bdnmc_jax.constants import speed_of_light

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "phase0" / "cards" / "ref"
CARDS = ROOT / "phase0" / "cards"


def _card(tmp_path, src, name="c.dat", channel_extra=(), set_keys=None, append=()):
    """A copy of `src` with lines inserted after its production_distribution line, keys replaced, lines appended."""
    out = []
    for ln in src.read_text().splitlines():
        key = ln.split()[:1]
        if set_keys and key and key[0] in set_keys:
            ln = f"{key[0]} {set_keys[key[0]]}"
        out.append(ln)
        if key == ["production_distribution"]:
            out += list(channel_extra)
    path = tmp_path / name
    path.write_text("\n".join(out + list(append)) + "\n")
    return path


OFFSET = ["dist_mod position_offset", "x-offset 1.7", "y-offset -0.5", "z-offset 40", "t-offset 2"]


def test_offsets_are_read_with_stoi_and_add_up(tmp_path):
    extra = OFFSET + ["dist_mod position_offset", "z-offset 10", "dist_mod some_other_mod", "x-offset 99"]
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", channel_extra=extra)
    card = parse_card(path)
    assert card.channels[0].dist_mods[0] == ("position_offset", {"x-offset": 1, "y-offset": 0, "z-offset": 40,
                                                                 "t-offset": 2})
    (ch,) = pipeline.setup(card)[2]
    # stoi: 1.7 -> 1, -0.5 -> 0; the two position_offset blocks add; an unknown dist_mod is ignored (stock)
    assert ch.offset == (1.0, 0.0, 50.0, 2.0)
    assert card.channels[0].production_distribution == "bmpt"  # the channel block goes on after the dist_mod


def test_zero_offset_changes_nothing(tmp_path):
    base = REF / "he_pi0_cuboid_m005.dat"
    zero = _card(tmp_path, base, channel_extra=["dist_mod position_offset", "z-offset 0"])
    a = pipeline.run(base, 4 * rng.BLOCK, seed=5, batch=2)
    b = pipeline.run(zero, 4 * rng.BLOCK, seed=5, batch=2)
    for k in ("prob", "L", "vertex", "electron"):
        np.testing.assert_array_equal(a["candidates"][k], b["candidates"][k])
    assert (b["candidates"]["origin"] == 0).all() and a["se_weighted"] == b["se_weighted"]


@pytest.mark.parametrize("stem", ["he_pi0_cuboid_m005", "he_brem_cuboid_m005"])
def test_offset_is_the_detector_moved_back(tmp_path, stem):
    # a parent offset of dz along the beam sees the detector as one moved dz closer: same parents and decays (same
    # seed), so the same path lengths and probabilities, and vertices shifted by dz
    src = REF / f"{stem}.dat" if (REF / f"{stem}.dat").exists() else CARDS / f"{stem}.dat"
    z = float(next(ln.split()[1] for ln in src.read_text().splitlines() if ln.startswith("z-position")))
    off = _card(tmp_path, src, "off.dat", channel_extra=["dist_mod position_offset", "z-offset 60", "x-offset 1"])
    moved = _card(tmp_path, src, "moved.dat", set_keys={"z-position": z - 60, "x-position": -1.0})
    a = pipeline.run(off, 4 * rng.BLOCK, seed=7, batch=2)
    b = pipeline.run(moved, 4 * rng.BLOCK, seed=7, batch=2)
    ca, cb = a["candidates"], b["candidates"]
    assert len(ca["prob"]) == len(cb["prob"]) > 0
    np.testing.assert_allclose(ca["L"], cb["L"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ca["prob"], cb["prob"], rtol=1e-9)
    np.testing.assert_allclose(ca["vertex"][:, :3] - cb["vertex"][:, :3], np.tile([1.0, 0.0, 60.0], (len(ca["L"]), 1)),
                               atol=1e-6)
    np.testing.assert_array_equal(ca["origin"], np.tile([1.0, 0.0, 60.0, 0.0], (len(ca["L"]), 1)))


def test_vector_meson_offset_moves_only_the_meson(tmp_path):
    # stock's vector GenDM starts the V and its DM at (0, 0, 0, 0): the offset reaches the meson line only
    src = REF / "he_rho_cuboid_mv0770.dat"
    off = _card(tmp_path, src, "off.dat", channel_extra=["dist_mod position_offset", "z-offset 60"])
    a = pipeline.run(src, 4 * rng.BLOCK, seed=9, batch=2)
    b = pipeline.run(off, 4 * rng.BLOCK, seed=9, batch=2)
    np.testing.assert_array_equal(a["candidates"]["prob"], b["candidates"]["prob"])
    assert (b["candidates"]["origin"][:, 2] == 60).all()


def test_list_offset_adds_to_the_list_positions(tmp_path):
    lst = tmp_path / "l.dat"
    rows = np.array([[0.01, -0.02, 30.0, 0.0, 0.5, -0.3, 20.0, 0.0], [0.03, 0.01, 50.0, 0.0, 0.1, 0.2, 40.0, 0.0]])
    lst.write_text("\n".join(" ".join(f"{v:g}" for v in r) for r in rows) + "\n")
    src = REF / "he_list_cuboid_m005.dat" if (REF / "he_list_cuboid_m005.dat").exists() else CARDS / "he_list_cuboid_m005.dat"
    path = _card(tmp_path, src, channel_extra=["dist_mod position_offset", "z-offset 5", "x-offset 2"])
    text = "\n".join(f"particle_list_file {lst}" if ln.startswith("particle_list_file") else ln
                     for ln in path.read_text().splitlines())
    path.write_text(text + "\n")
    res = pipeline.run(path, 2 * rng.BLOCK, seed=1, batch=2)
    o = res["candidates"]["origin"]
    assert len(o) > 0
    assert {tuple(r) for r in np.round(o[:, :3], 9)} <= {(2.5, -0.3, 25.0), (2.1, 0.2, 45.0)}


def test_max_meson_momentum_caps_bmpt(tmp_path):
    src = REF / "he_pi0_cuboid_m005.dat"
    path = _card(tmp_path, src, channel_extra=["max_meson_momentum 30"])
    (ch,) = pipeline.setup(parse_card(path))[2]
    assert ch.dist.p_max == 30.0 and ch.dist.p_cap == 30.0
    full = pipeline.setup(parse_card(src))[2][0]
    assert ch.fmax == pytest.approx(full.fmax, rel=1e-2)  # the peak is at low momentum, inside the cap
    res = pipeline.run(path, 4 * rng.BLOCK, seed=2, batch=2)
    p = np.linalg.norm(res["candidates"]["parent"][:, 1:], axis=1)
    assert len(p) > 0 and p.max() <= 30.0
    with pytest.raises(NotImplementedError, match="kinematic limit"):
        pipeline.setup(parse_card(_card(tmp_path, src, "hi.dat", channel_extra=["max_meson_momentum 200"])))
    # Sanford-Wang ignores it, as stock does
    sw = _card(tmp_path, REF / "mb_pi0_m005.dat", "sw.dat", channel_extra=["max_meson_momentum 3"])
    assert pipeline.setup(parse_card(sw))[2][0].dist == parents.SanfordWang()


def test_parameter_file_without_its_keys_keeps_the_clipping_bar(tmp_path):
    f = tmp_path / "p.dat"
    f.write_text("# a comment\nunused_key 3\ne3 4.5\n")
    d = parents.SanfordWang.from_params("pi0", parse_parameter_file(f))
    # pi0 laws re-burn only for pB, ppimax or a c/d key: the e key changes the K0 fit, not these
    assert d.clip and d.fmax == 54.25 and d.e[3] == 4.5 and d.c == parents.SanfordWang().c


def test_parameter_file_sets_the_fit_and_a_new_bar(tmp_path):
    f1, f2 = tmp_path / "a.dat", tmp_path / "b.dat"
    f1.write_text("c3 1.2\nd3 6.0\nmaximum_pi_momentum 7.0\n")
    f2.write_text("c3 1.1\n")
    src = REF / "mb_pi0_m005.dat"
    path = _card(tmp_path, src, channel_extra=[f"sanfordwang_file {f1}", f"distribution_parameter_file {f2}"])
    (ch,) = pipeline.setup(parse_card(path))[2]
    d = ch.dist
    assert d.c[3] == 1.1 and d.d[3] == 6.0 and d.ppimax == 7.0 and not d.clip  # the later file wins
    # the bar is the grid maximum x 1.02: above every value on a finer random sample
    u = np.random.default_rng(0).uniform(size=(200000, 2))
    f = np.asarray(d.density(u[:, 0] * d.ppimax, u[:, 1] * math.pi / 2))
    assert f.max() < d.fmax and f.max() > d.fmax / 1.02 * 0.99
    res = pipeline.run(path, 4 * rng.BLOCK, seed=4, batch=2)
    assert res["parent_over_bar"] == 0 and res["n_hits"] > 0
    assert np.linalg.norm(res["candidates"]["parent"][:, 1:], axis=1).max() <= 7.0
    with pytest.raises(FileNotFoundError):
        pipeline.setup(parse_card(_card(tmp_path, src, "missing.dat", channel_extra=["sanfordwang_file nope.dat"])))


def test_timing_factor_is_stocks():
    from bdnmc_jax.pipeline import timing_factor
    import jax.numpy as jnp
    m, tcut = 0.045, 1e-8
    E = np.array([0.1, 0.3, 1.0, 5.0])
    p = np.sqrt(E * E - m * m)
    dm = np.column_stack([E, 0 * p, 0 * p, p])
    vtx = np.tile([0.0, -1.9, 491.0, 0.0], (4, 1))
    got = np.asarray(timing_factor(tcut, jnp.asarray(vtx), jnp.asarray(dm), m))
    pos = math.sqrt(1.9 ** 2 + 491 ** 2)
    td = pos / (p / E) / speed_of_light - pos / speed_of_light
    np.testing.assert_allclose(got, np.where(td > tcut, 1.0, 1 - (tcut - td) / tcut), rtol=1e-12)
    assert got[0] == 1.0 and 0 < got[-1] < got[-2] < 1
    g32 = np.asarray(timing_factor(tcut, jnp.asarray(vtx, jnp.float32), jnp.asarray(dm, jnp.float32), m))
    assert g32.dtype == np.float32
    np.testing.assert_allclose(g32, got, rtol=2e-6)


def test_timing_cut_weights_the_signal_and_the_output(tmp_path):
    src = REF / "mb_pi0_m045.dat"
    none = pipeline.run(src, 8 * rng.BLOCK, seed=3, batch=2)
    tiny = pipeline.run(_card(tmp_path, src, "tiny.dat", append=["timing_cut 1e-30"]), 8 * rng.BLOCK, seed=3, batch=2)
    # every factor is 1 for a negligible cut: the same result
    assert (tiny["candidates"]["timing"] == 1).all()
    assert tiny["se_weighted"] == pytest.approx(none["se_weighted"], rel=1e-14)
    assert tiny["se"] == pytest.approx(none["se"], rel=1e-14)
    path = _card(tmp_path, src, "cut.dat", append=["timing_cut 1e-8"])
    cut = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=2)
    c = cut["candidates"]
    t = c["timing"]
    assert 0 < t.min() < 1 and t.max() <= 1
    np.testing.assert_array_equal(c["prob"], none["candidates"]["prob"])  # the cut weights, it does not select
    w = np.where(c["ang_ok"], c["prob"], 0.0)
    assert cut["se_weighted"] == pytest.approx((w * t).sum() / cut["trials"] * cut["vnum"] * cut["efficiency"],
                                               rel=1e-12)
    acc = cut["accepted_mask"]
    assert cut["se"] == pytest.approx(t[acc].sum() / cut["trials"] * cut["vnum"] * cut["pmax"] * cut["efficiency"],
                                      rel=1e-12)
    rows = np.flatnonzero(acc)
    assert output.row_weights(cut, rows).sum() == pytest.approx(cut["se"], rel=1e-12)
    ev = pipeline.events(path, 8 * rng.BLOCK, seed=3, batch=2)
    assert ev["events_path"] == "host" and ev["se"] == pytest.approx(cut["se"], rel=1e-14)
    wt = pipeline.run(path, 8 * rng.BLOCK, seed=3, batch=2, weighted=True)
    assert output.row_weights(wt, np.flatnonzero(wt["accepted_mask"])).sum() == pytest.approx(wt["se"], rel=1e-12)
