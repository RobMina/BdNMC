"""Inelastic_Dark_Matter NCE rows of one pass-1 block whose scatter did not finish ("recoil sampler ran out of
rounds") or whose recoil is not finite: per row the DM's energy and state, the chosen channel, its E4 window, the
dsigma-maximum table's value at E (the sampler's bar) and dsigma on a grid across the window, recomputed on the host
from the block's rows and the run's Two_to_Two tables. Also the table's entries around E and the true maximum at E.
Usage: diagnose_idm_scatter.py <card> <block> [<block> ...] [--seed S] [--cap 4096] [--max-rows 20]
"""
import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bdnmc_jax  # noqa: E402,F401
from bdnmc_jax import card as cardmod, idm, pipeline, rng  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("card", type=Path)
    ap.add_argument("blocks", type=int, nargs="+")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--max-rows", type=int, default=20)
    args = ap.parse_args()
    card = cardmod.parse_card(args.card)
    seed = card.seed if args.seed is None else args.seed
    det, sc, (ch,) = pipeline.setup(card)
    tt, lens = sc.tt, sc.lens
    nce = tt is not None
    sig, mx = (np.asarray(tt.sigma), np.asarray(tt.maxima)) if nce else (None, None)
    for k in range(len(tt.in_state) if nce else 0):
        print(f"channel {k}: state {tt.in_state[k]} m_in {tt.m_in[k]} target {tt.m_target[k]} out {tt.m_out[k]} "
              f"table length {lens[k]}, E_max {tt.e_max}; first entries sigma {sig[k, :4]} max {mx[k, :4]}")
    for block in args.blocks:
        out = jax.device_get(pipeline.blocks_batch(det, sc, ch, card.e_density, seed, 0, jnp.asarray([block]),
                                                   jnp.asarray([rng.BLOCK]), args.cap))
        out = jax.tree.map(lambda x: x[0], out)
        n = int(out["count"])
        if n > args.cap:
            print(f"block {block}: {n} candidates > cap {args.cap}: only the first {args.cap} are shown")
        row = np.arange(args.cap) < n
        live = row & (out["prob"] > 0)
        stuck = np.flatnonzero(live & ~out["recoil_done"])
        nonfin = np.flatnonzero(live & ~out["e_finite"])
        print(f"block {block}: {n} candidates, {live.sum()} live, {len(stuck)} unfinished, {len(nonfin)} non-finite; "
              f"accepted angle/window {out['ang_ok'][live].sum()}")
        print(f"  decays_ok {bool(out['decays_ok'])}; samplers (0 production, 1 scatter or signal decay, 2 a scattered "
              f"chi_2's decay): " + ", ".join(f"{k} {float(v):.4g}" for k, v in sorted(out["sampler_info"].items())))
        for label, rows in (("unfinished", stuck), ("non-finite", nonfin)) if nce else ():
            for r in rows[:args.max_rows]:
                E, s, k = float(out["dm"][r][0]), int(out["dm_state"][r]), int(out["target"][r])
                lo, hi = tt.window(k, E)
                res = (tt.e_max - tt.m_in[k]) / (lens[k] - 1)
                i = (E - tt.m_in[k]) / res
                bar = float(idm.interp_dev(jnp.asarray(mx[k]), lens[k], tt.m_in[k], tt.e_max, jnp.asarray(E)))
                xs = lo + (hi - lo) * np.linspace(0, 1, 11)
                ds = [float(tt.dsigma(k, E, x)) for x in xs]
                print(f"  {label} row {r}: E {E:.9g} state {s} channel {k} prob {out['prob'][r]:.4g} window "
                      f"[{lo:.9g}, {hi:.9g}] table index {i:.3f} bar {bar:.6g}; electron {out['electron'][r]}")
                print(f"     slot {int(out['slot'][r]) // rng.BLOCK} dm {out['dm'][r]} origin {out['dm_origin'][r]} "
                      f"vertex "
                      f"{out['vertex'][r]} recoil_dm {out['recoil_dm'][r]} L {out['L'][r]:.6g} crossing "
                      f"{out['crossing'][r]}")
                print(f"     dsigma across the window: {np.array2string(np.array(ds), precision=4)}; "
                      f"max/bar {max(ds) / bar if bar else float('nan'):.4g}")


if __name__ == "__main__":
    main()
