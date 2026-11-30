"""Cards with several production channels: the trial split, the per-channel normalisation, channel 0 against the
same card with that channel alone, the device event path, shards across a channel boundary, closed channels and
the output (text parents and summary lines, HDF5 weights)."""
from pathlib import Path

import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import card as cardmod, output, pipeline, rng

CARDS = Path(__file__).resolve().parents[1] / "phase0" / "cards"
ETA = ["production_channel eta_decay", "production_distribution k0_sanfordwang", "meson_per_pi0 0.0333333333333"]
BREM = ["production_channel V_decay", "production_distribution proton_brem", "zmin 0.3", "zmax 0.7", "ptmax 0.2"]
N = 8 * rng.BLOCK - 77
# On CPU the brem V -> chi chi decay differs in the last bits between batch shapes (test_brem_envelope.py): these
# keys are compared exactly, the rest at that test's tolerances
EXACT = ("block", "trial", "slot", "ang_ok", "u_acc", "parent", "mediator", "channel")
ATOL_M = {"L": 1e-8, "crossing": 1e-8, "vertex": 1e-8}


def _card(tmp_path, name, blocks, **keys):
    """mb_pi0_m005 with the channel blocks `blocks` (lists of lines) after its pi0 block (an empty first block drops
    the pi0 block), and top-level `keys` replaced."""
    lines = (CARDS / "mb_pi0_m005.dat").read_text().splitlines()
    i = lines.index("production_channel pi0_decay")
    pi0 = lines[i:i + 2]
    head, tail = lines[:i], lines[i + 2:]
    for k, v in keys.items():
        head = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in head]
    body = [ln for b in blocks for ln in (pi0 if b == "pi0" else b)]
    path = tmp_path / f"{name}.dat"
    path.write_text("\n".join(head + body + tail) + "\n")
    return path


def test_allocate_splits_in_proportion_and_sums_exactly():
    assert pipeline.allocate(1000, [5.0]) == [1000]
    n = pipeline.allocate(1000, [1.0, 2.0, 7.0])
    assert n == [100, 200, 700] and sum(n) == 1000
    n = pipeline.allocate(10, [1.0, 1.0, 1.0])
    assert sum(n) == 10 and max(n) - min(n) == 1 and n[0] == 4  # the remainder goes to the earlier channel
    assert sum(pipeline.allocate(rng.BLOCK + 1, [3.0, 1e-9])) == rng.BLOCK + 1
    with pytest.raises(ValueError):
        pipeline.allocate(10, [0.0, 0.0])


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """pi0 + eta + brem in one card, its result and the per-channel trials."""
    card = _card(tmp_path_factory.mktemp("multi"), "pi0_eta_brem", ["pi0", ETA, BREM])
    return card, pipeline.candidates(card, N, seed=7, batch=2)


def test_channels_are_recorded_and_normalised(three):
    card, res = three
    chs = res["channels"]
    assert [ch["production_channel"] for ch in chs] == ["pi0_decay", "eta_decay", "V_decay"]
    assert [ch["kind"] for ch in chs] == ["meson", "meson", "brem"]
    vn = [ch["vnum"] for ch in chs]
    assert [ch["trials"] for ch in chs] == pipeline.allocate(N, vn) and res["trials"] == N
    assert res["vnum"] == pytest.approx(sum(vn)) and res["closed_channels"] == []
    c = res["candidates"]
    assert set(np.unique(c["channel"])) <= {0, 1, 2}
    for i, ch in enumerate(chs):
        assert (c["channel"] == i).sum() == ch["n_hits"]
    out = pipeline.finish(res, weighted=True)
    want = sum(c["prob"][c["ang_ok"] & (c["channel"] == i)].sum(dtype=np.float64) / ch["trials"] * ch["vnum"]
               for i, ch in enumerate(chs) if ch["trials"]) * res["efficiency"]
    assert out["se_weighted"] == pytest.approx(want, rel=1e-12)
    assert out["se"] == pytest.approx(sum(ch["se"] for ch in out["channels"]), rel=1e-12)
    assert "se" not in res["channels"][0]  # finish does not change its input
    un = pipeline.finish(res)
    assert un["pmax"] == float(c["prob"].max())  # one maximum over every channel, as stock's shared pMax


def test_channel_zero_is_the_card_with_that_channel_alone(three, tmp_path):
    card, res = three
    n0 = res["channels"][0]["trials"]
    alone = pipeline.candidates(_card(tmp_path, "pi0_alone", ["pi0"]), n0, seed=7, batch=2)
    c, a = res["candidates"], alone["candidates"]
    sel = c["channel"] == 0
    assert alone["n_hits"] == res["channels"][0]["n_hits"] > 0
    for k in a:  # channel 0's blocks are 0..: the global block equals its own. NaN rows (zero probability) compare equal
        np.testing.assert_array_equal(c[k][sel], a[k], err_msg=k)
    # the one-channel result keeps its shape: no channel column, no filled-in keys
    assert "channel" not in a and "origin" not in a and len(alone["channels"]) == 1


def test_every_channel_row_has_the_uniform_keys(three):
    _, res = three
    c = res["candidates"]
    brem = c["channel"] == 2
    assert brem.any()
    np.testing.assert_array_equal(c["parent"][brem], c["mediator"][brem])  # a brem event's parent is its V
    assert (c["origin"] == 0).all()  # no particle_list channel here
    assert np.allclose(c["med_mass"], cardmod.parse_card(three[0]).mass_v)  # all on-shell


@pytest.mark.parametrize("weighted", [False, True])
def test_device_event_path_matches_the_host_path(three, weighted):
    card, _ = three
    kw = {"seed": 7, "batch": 2, "cap": 1024}
    host = pipeline.finish(pipeline.candidates(card, N, **kw), weighted)
    rows, event = output.accepted_events(host)
    for ev in (pipeline.events(card, N, weighted=weighted, **kw),
               output.collect(pipeline.events(card, N, weighted=weighted, stream=True, **kw))):
        for k in ("se", "se_weighted", "pmax", "accepted", "n_hits", "prob_sum"):
            assert ev[k] == host[k], k
        assert [ch["se"] for ch in ev["channels"]] == [ch["se"] for ch in host["channels"]]
        r2, e2 = output.accepted_events(ev)
        assert (e2 == event).all()
        for k in host["candidates"]:
            np.testing.assert_array_equal(np.asarray(ev["candidates"][k])[r2], host["candidates"][k][rows], err_msg=k)


def test_shards_across_a_channel_boundary_merge_exactly(three):
    card, full = three
    plan = pipeline._plan(N, pipeline.setup(cardmod.parse_card(card))[2])
    nblocks = len(plan)
    # cut inside channel 0, at its end, and one block into the next channel
    first = sum(1 for c, _, _ in plan if c == 0)
    cut = sorted({0, max(first // 2, 1), first, min(first + 1, nblocks), nblocks})
    assert len(cut) >= 3
    parts = [pipeline.candidates(card, N, seed=7, blocks=range(a, b), batch=2) for a, b in zip(cut, cut[1:])]
    merged = pipeline.merge(parts)
    _same(merged["candidates"], full["candidates"])
    for k in ("trials", "n_hits", "parent_over_bar"):
        assert merged[k] == full[k]
    assert [ch["trials"] for ch in merged["channels"]] == [ch["trials"] for ch in full["channels"]]
    assert pipeline.finish(merged)["se"] == pytest.approx(pipeline.finish(full)["se"], rel=1e-12)


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if k in EXACT:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=ATOL_M.get(k, 0), err_msg=k)


def test_n_blocks_counts_every_channels_blocks(three):
    card, res = three
    nb = pipeline.n_blocks(card, N)
    assert res["blocks"] == [0, nb]  # a full run covers every global block
    assert nb > -(-N // rng.BLOCK)  # each of the three channels rounds up on its own
    assert pipeline.n_blocks(CARDS / "mb_pi0_m005.dat", N) == -(-N // rng.BLOCK)


def test_batch_does_not_change_a_multichannel_run(three):
    card, ref = three
    _same(pipeline.candidates(card, N, seed=7, batch=3)["candidates"], ref["candidates"])


def test_a_closed_eta_channel_is_left_out_of_a_multichannel_card(tmp_path):
    # 2 m_chi = 0.6 GeV > m_eta: eta's branching ratio is 0 (stock goes on with Vnum 0); brem (m_V 0.9) is open
    keys = {"dark_matter_mass": 0.3, "dark_photon_mass": 0.9}
    card = _card(tmp_path, "closed", [ETA, BREM], **keys)
    closed = []
    _, _, chans = pipeline.setup(cardmod.parse_card(card), closed=closed)
    assert closed == ["eta_decay"] and [ch.name for ch in chans] == ["Dark_Bremsstrahlung"]
    res = pipeline.candidates(card, rng.BLOCK, seed=3)
    assert res["closed_channels"] == ["eta_decay"] and len(res["channels"]) == 1 and res["trials"] == rng.BLOCK
    with pytest.raises(pipeline.ClosedChannel):  # alone, the closed channel is refused as before
        pipeline.setup(cardmod.parse_card(_card(tmp_path, "eta_closed", [ETA], **keys)))


def test_a_closed_pi0_channel_stops_the_run_as_in_stock(tmp_path):
    # stock's pion_decay_gen throws for 2 m_chi > m_pi0, also when other channels are open
    card = _card(tmp_path, "pi0_closed", ["pi0", ETA], dark_matter_mass=0.07, dark_photon_mass=0.21)
    with pytest.raises(ValueError, match="pi0_decay forbidden"):
        pipeline.setup(cardmod.parse_card(card))


def test_text_output_has_each_channels_parent_and_summary_line(three, tmp_path):
    card, res = three
    out = pipeline.finish(res)
    n = output.write_text(out, tmp_path / "ev.txt", tmp_path / "sum.txt", run="multi")
    lines = (tmp_path / "ev.txt").read_text().splitlines()
    assert n > 0
    # the first particle of each event: pion, eta, or V for brem; in channel order, as the events are written
    first = [lines[i + 1].split()[0] for i, ln in enumerate(lines) if ln.startswith("event ")]
    acc, event = output.accepted_events(out)
    chans = out["candidates"]["channel"][acc][np.r_[True, event[1:] != event[:-1]]]
    assert first == [("pion", "eta", "V")[i] for i in chans]
    lines = (tmp_path / "sum.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == ["Run", "pi0_decay", "eta_decay", "Dark_Bremsstrahlung", "Total"]
    per = [float(ln.split()[5]) for ln in lines[1:4]]
    assert sum(per) == pytest.approx(float(lines[4].split()[5]), rel=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
def test_hdf5_weights_sum_to_the_prediction_with_several_channels(three, tmp_path, weighted):
    h5py = pytest.importorskip("h5py")
    card, res = three
    out = pipeline.finish(res, weighted)
    output.write_hdf5(out, tmp_path / "a.h5")
    stream = pipeline.events(card, N, seed=7, batch=2, weighted=weighted, stream=True)
    output.write_hdf5(stream, tmp_path / "b.h5")
    for f in ("a.h5", "b.h5"):
        with h5py.File(tmp_path / f) as h:
            g = h["accepted"]
            assert g["weight"][()].sum() == pytest.approx(out["se"], rel=1e-9), f
            assert set(np.unique(g["channel"][()])) <= {0, 1, 2}
            assert len(__import__("json").loads(h.attrs["channels"])) == 3
