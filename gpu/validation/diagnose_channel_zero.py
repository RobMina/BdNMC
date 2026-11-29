"""Channel 0 of a multi-channel card against the same card with that channel alone, on the same trials and seed:
per candidate key, the rows that differ and the largest relative difference. Controls: the channel alone run twice
(determinism) and with another batch size.
Usage: diagnose_channel_zero.py <multi card> <alone card> [--trials N] [--seed S] [--batch B]
"""
import argparse
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import PRECISION, pipeline, rng  # noqa: E402


def report(label, a, b):
    print(f"== {label}")
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            print(f"   {k:<10} shapes {x.shape} {y.shape}")
        elif not np.array_equal(x, y):
            d = x != y
            rel = np.abs(x - y)[d] / np.maximum(np.abs(x), np.abs(y))[d] if x.dtype.kind == "f" else np.array([np.inf])
            rows = d.reshape(len(d), -1).any(axis=1)
            print(f"   {k:<10} {int(rows.sum())} of {len(rows)} rows differ, max rel {rel.max():.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("multi", type=Path)
    ap.add_argument("alone", type=Path)
    ap.add_argument("--trials", type=int, default=8 * rng.BLOCK - 77)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    print(f"backend {jax.default_backend()}, precision {PRECISION}")
    multi = pipeline.candidates(a.multi, a.trials, seed=a.seed, batch=a.batch)
    n0 = multi["channels"][0]["trials"]
    c = multi["candidates"]
    m0 = {k: v[c["channel"] == 0] for k, v in c.items() if k not in ("channel", "origin", "med_mass")}
    alone = pipeline.candidates(a.alone, n0, seed=a.seed, batch=a.batch)["candidates"]
    again = pipeline.candidates(a.alone, n0, seed=a.seed, batch=a.batch)["candidates"]
    other = pipeline.candidates(a.alone, n0, seed=a.seed, batch=1)["candidates"]
    print(f"channel 0: {n0} trials, {len(m0['prob'])} rows; alone {len(alone['prob'])} rows")
    report("multi channel 0 vs alone", m0, alone)
    report("alone vs alone again", alone, again)
    report("alone batch 1 vs batch", other, alone)


if __name__ == "__main__":
    main()
