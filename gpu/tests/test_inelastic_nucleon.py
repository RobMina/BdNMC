"""Inelastic_Nucleon_Scattering: the scatter_dist_filename table (read, scaled to the card's couplings, interpolated
with stock's even spacing), the probability, the pipeline's accepted DM (no final state) and the output refusals."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401
from bdnmc_jax import inelastic_nucleon as inel, output, pipeline, rng
from bdnmc_jax.card import parse_card

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "phase0" / "cards" / "ref"
PARAMS = ROOT / "phase0" / "cards" / "params"
EVEN, UNEVEN = PARAMS / "inelastic_nucleon_even.dat", PARAMS / "inelastic_nucleon_uneven.dat"


def _card(tmp_path, src, name="i.dat", **keys):
    lines = src.read_text().splitlines()
    for k, v in keys.items():
        if any(ln.split()[:1] == [k] for ln in lines):
            lines = [f"{k} {v}" if ln.split()[:1] == [k] else ln for ln in lines]
        else:
            lines.append(f"{k} {v}")
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def _keys(table=EVEN, channel="Inelastic_Nucleon_Scattering"):
    return dict(signal_channel=channel, output_mode="summary", scatter_dist_filename=str(table))


def test_table_scaling_and_interpolation(tmp_path):
    card = parse_card(_card(tmp_path, REF / "mb_pi0_m005.dat", **_keys(UNEVEN)))
    sc = inel.build(card)
    eps_f, ald_f, E, sp, sn = inel.read_table(UNEVEN)
    f = (card.epsilon / eps_f) ** 2 * card.alpha_d / ald_f * 1e-43 * 1e4
    assert (sc.e_min, sc.e_max) == (E[0], E[-1])
    # stock spaces the values evenly between the first and the last energy, whatever the file's energies: the k-th
    # value sits at e_min + k (e_max - e_min) / (n - 1), not at E_k
    k = np.arange(0, len(E), 7)
    x = sc.e_min + k * sc.x_res
    np.testing.assert_allclose(np.asarray(inel.interpolate(sc, 0, jnp.asarray(x))), sp[k] * f, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(inel.interpolate(sc, 1, jnp.asarray(x))), sn[k] * f, rtol=1e-12)
    assert not np.allclose(x[1:-1], E[k][1:-1])  # the log-spaced file is stretched
    # the baryonic scaling (alpha_D / alpha_D_file)^2
    cb = parse_card(_card(tmp_path, REF / "mb_pi0_m005.dat", "b.dat",
                          **_keys(UNEVEN, "Inelastic_Nucleon_Scattering_Baryonic")))
    np.testing.assert_allclose(np.asarray(inel.build(cb).sig), np.asarray(sc.sig) * (card.alpha_d / ald_f) ** 2
                               / ((card.epsilon / eps_f) ** 2 * card.alpha_d / ald_f), rtol=1e-12)


def test_probability_and_range(tmp_path):
    sc = inel.build(parse_card(_card(tmp_path, REF / "mb_pi0_m005.dat", **_keys())))
    E = jnp.asarray([sc.e_min * 0.999, sc.e_min, 3.3, sc.e_max, sc.e_max * 1.001])
    L = jnp.full(5, 2.0)
    p = np.asarray(inel.scatter_probability(sc, E, L))
    xp = np.asarray(inel.interpolate(sc, 0, E)) * float(sc.dens[0])
    xn = np.asarray(inel.interpolate(sc, 1, E)) * float(sc.dens[1])
    np.testing.assert_allclose(p, 100 * 2.0 * (xp + xn), rtol=1e-14)
    assert p[0] == 0 and p[-1] == 0 and p[2] > 0


def test_missing_table(tmp_path):
    with pytest.raises(FileNotFoundError):
        inel.build(parse_card(_card(tmp_path, REF / "mb_pi0_m005.dat", **_keys(tmp_path / "none.dat"))))
    keys = _keys()
    keys.pop("scatter_dist_filename")
    with pytest.raises(ValueError, match="scatter_dist_filename"):
        inel.build(parse_card(_card(tmp_path, REF / "mb_pi0_m005.dat", **keys)))


def test_events(tmp_path):
    path = _card(tmp_path, REF / "he_pi0_cuboid_m005.dat", **_keys())
    sc = pipeline.setup(parse_card(path))[1]
    res = pipeline.run(path, 8 * rng.BLOCK, seed=4, batch=4)
    c = res["candidates"]
    live = np.asarray(c["prob"]) > 0
    ok = np.asarray(c["ang_ok"])
    assert live.sum() > 50 and res["se_weighted"] > 0
    np.testing.assert_array_equal(ok, live)  # every DM with prob > 0 scatters: no final state, no cuts
    assert (np.asarray(c["electron"]) == 0).all()
    # each row's probability is stock's L x 100 x (sigma_p n_p + sigma_n n_n) at its energy
    E, L = np.asarray(c["dm"])[:, 0], np.asarray(c["L"])
    np.testing.assert_allclose(np.asarray(c["prob"]), np.asarray(inel.scatter_probability(sc, jnp.asarray(E),
                                                                                         jnp.asarray(L))), rtol=1e-14)
    with pytest.raises(ValueError, match="summary output only"):
        output.write_text(res, tmp_path / "events.dat")
    with pytest.raises(ValueError, match="summary output only"):
        output.write_hepevt(res, tmp_path / "events.hepevt")
