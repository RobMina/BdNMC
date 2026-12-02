"""How long stock's brem sampler stays clipped: `Proton_Brem::sample_momentum` (and Proton_Brem_Distribution's)
draws (z, pT) uniform on the window and accepts when d2N > u x bar, the bar starting at d2N(zmin, ptmin) and raised
to any accepted value above it. Any proposal above the bar is accepted (u < 1) and raises it, so after k proposals
the bar is max(start, the largest d2N among the first k): computed here exactly for one stream of proposals, against
the port's fixed bar (the grid maximum). Until the bar reaches the maximum, values above it are accepted with
probability 1 instead of d2N / max (the law is clipped there).
Prints the starting bar / maximum, the proposals and accepted events until the bar reaches 0.9, 0.99 and 0.999 of
the maximum, and the fraction of the first n accepted events that were clipped (proposed above the bar then).
Usage: brem_running_bar.py <card> [--proposals 2e7] [--seed 1]
"""
import argparse
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import pipeline  # noqa: E402
from bdnmc_jax.card import parse_card  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("card", type=Path)
    ap.add_argument("--proposals", type=float, default=2e7)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ch = [c for c in pipeline.setup(parse_card(args.card))[2] if c.kind == "brem"][0]
    d, m = ch.dist, ch.m_v
    fmax = ch.fmax / d.margin  # the grid maximum, without the port's margin
    start = float(d.shape(jnp.asarray(d.zmin), jnp.asarray(d.ptmin), m))
    rs = np.random.default_rng(args.seed)
    n, chunk = int(args.proposals), 1 << 22
    bar, k0 = start, 0
    reach = {}
    acc_total, clipped_first = 0, {10 ** e: None for e in range(3, 7)}
    acc_flags = []
    while k0 < n:
        c = min(chunk, n - k0)
        z = d.zmin + (d.zmax - d.zmin) * rs.random(c)
        pt = d.ptmin + (d.ptmax - d.ptmin) * rs.random(c)
        f = np.asarray(d.shape(jnp.asarray(z), jnp.asarray(pt), m))
        u = rs.random(c)
        bars = np.maximum(bar, np.maximum.accumulate(np.r_[bar, f])[:-1])  # the bar each proposal sees
        acc = f > u * bars
        clip = acc & (f > bars)
        for q in (0.9, 0.99, 0.999):
            if q not in reach:
                hit = np.flatnonzero(bars >= q * fmax)
                if len(hit):
                    i = hit[0]
                    reach[q] = (k0 + i, acc_total + int(acc[:i].sum()))
        acc_flags.append(clip[acc])
        acc_total += int(acc.sum())
        bar = max(bar, float(f.max()))
        k0 += c
        if all(q in reach for q in (0.9, 0.99, 0.999)) and acc_total > max(clipped_first):
            break
    flags = np.concatenate(acc_flags)
    print(f"{args.card.name}: start bar / max = {start / fmax:.4f}; {k0} proposals, {acc_total} accepted")
    for q in (0.9, 0.99, 0.999):
        print(f"   bar >= {q} max after {reach[q][0] if q in reach else 'never'} proposals "
              f"({reach[q][1] if q in reach else '-'} accepted events)")
    for n_acc in clipped_first:
        if n_acc <= len(flags):
            print(f"   first {n_acc:>7d} accepted: {flags[:n_acc].mean():.3e} clipped")


if __name__ == "__main__":
    main()
