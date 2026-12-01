"""Per-channel rates of cards with several production channels: each channel's Vnum share, trials, hits, accepted
DM per trial (unweighted, against the run's one maximum) and se, from one port run per card. Used to size the stock
reference runs of a multi-channel V set (phase0/make_multichannel_cards.py).
Usage: channel_rates.py <card> [<card> ...] [--trials N] [--seed S]
"""
import argparse
from pathlib import Path
import sys
import time

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import PRECISION, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cards", type=Path, nargs="+")
    ap.add_argument("--trials", type=int, default=1 << 24)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    print(f"backend {jax.default_backend()} ({jax.devices()[0].device_kind}), precision {PRECISION}")
    for card in args.cards:
        t0 = time.perf_counter()
        res = pipeline.events(card, args.trials, seed=args.seed, batch=64)
        dt = time.perf_counter() - t0
        rows = res["candidates"]
        print(f"== {card.name}: {res['trials']} trials in {dt:.1f} s, accepted {res['accepted']} "
              f"({res['accepted'] / res['trials']:.3g} per trial), se {res['se']:.5g}, pmax {res['pmax']:.3g}, "
              f"closed {res['closed_channels']}")
        for i, ch in enumerate(res["channels"]):
            acc = int((rows["channel"] == i).sum()) if "channel" in rows else res["accepted"]
            print(f"   {ch['name']:<20} Vnum {ch['vnum']:.4g} ({ch['vnum'] / res['vnum']:.3g}), trials {ch['trials']}, "
                  f"hits {ch['n_hits']}, accepted {acc} ({acc / max(ch['trials'], 1):.3g} per trial), se {ch['se']:.5g}")
        if "timing" in rows:  # timing_cut: the accepted rows' timing factors
            t = np.asarray(rows["timing"], dtype=np.float64)
            q = np.quantile(t, [0.1, 0.5, 0.9]) if len(t) else [np.nan] * 3
            print(f"   timing factor: mean {t.mean():.3g}, 10/50/90 % {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}, "
                  f"fraction 1: {(t == 1).mean():.3g}")


if __name__ == "__main__":
    main()
