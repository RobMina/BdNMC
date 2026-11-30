"""Per-bin view of one V2 histogram: compare_v.py's binning (stock quantiles) and chi2 terms, bin by bin, to see where
a low p-value comes from. Diagnostic only; compare_v.py is the test.
Usage: v2_bins.py --point <stem> --variable <name> [--port-dir D] [--stock-dir D] [--config C]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_v import CONFIG, ROOT, port_v2_sample, variables  # noqa: E402
from bdnmc_jax import pipeline, shards  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--point", required=True)
    ap.add_argument("--variable", required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--port-dir", type=Path, default=ROOT / "validation" / "out" / "v")
    ap.add_argument("--stock-dir", type=Path, default=ROOT / "validation" / "out" / "stock")
    args = ap.parse_args()
    nbins = json.loads(args.config.read_text())["V2"]["n_bins"]
    res = pipeline.merge(shards.load_all((args.port_dir / args.point).glob("shard*.npz")))
    s = np.load(args.stock_dir / f"{args.point}.npz")
    xs = variables(s["electron"], s["dm"], s["parent"], s["vertex"])[args.variable]
    vp, w = port_v2_sample(res)
    xp = vp[args.variable]
    edges = np.quantile(xs, np.linspace(0, 1, nbins + 1))
    lo, hi = edges[0], edges[-1]
    edges[0], edges[-1] = -np.inf, np.inf
    n = np.histogram(xs, edges)[0].astype(float)
    wi = np.histogram(xp, edges, weights=w)[0]
    si = np.histogram(xp, edges, weights=w * w)[0]
    N, W = n.sum(), wi.sum()
    pull = (W * n - N * wi) / np.sqrt(W * W * n + N * N * si)  # stock minus port, in sigma; chi2 = sum(pull^2)
    print(f"{args.point} {args.variable}: stock {int(N)} rows in [{lo:.6g}, {hi:.6g}], port {len(xp)} rows, "
          f"port outside the stock range: {np.mean(xp < lo):.2e} below, {np.mean(xp > hi):.2e} above (weighted "
          f"{w[xp < lo].sum() / W:.2e}, {w[xp > hi].sum() / W:.2e}); chi2 {np.sum(pull ** 2):.1f} / {nbins - 1}")
    print(" bin        lower        upper  stock frac   port frac   pull(stock-port)")
    for k in range(nbins):
        a = lo if k == 0 else edges[k]
        b = hi if k == nbins - 1 else edges[k + 1]
        print(f"{k:4d} {a:12.6g} {b:12.6g} {n[k] / N:11.5f} {wi[k] / W:11.5f} {pull[k]:+8.2f}")


if __name__ == "__main__":
    main()
