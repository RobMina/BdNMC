"""Pion_Inelastic's Delta-energy rejection loop per DM energy: the bar it uses (max(dsigma(ER_min), the interpolated
table maximum), as scatterevent) against the mean of dsigma over the window, i.e. the acceptance per round, and
non-finite values. The table is shifted one step (stock), so just above E_min the bar is the maximum at E + dE.
Usage: diagnose_pion_recoil.py <card> [--n 2000]
"""
import argparse
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import pion_inelastic as pin, pipeline  # noqa: E402
from bdnmc_jax.card import parse_card  # noqa: E402
from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("card", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    sc = pipeline.setup(parse_card(args.card))[1]
    print(f"E_min {sc.e_min:.6g}, E_max {sc.x_max:.6g}, step {sc.x_res:.6g}, branch {sc.branch:.4g}")
    E = sc.e_min + (sc.x_max - sc.e_min) * (np.arange(args.n) + 0.5) / args.n
    E = np.r_[sc.e_min * (1 + np.array([1e-9, 1e-6, 1e-4, 1e-3])), E]
    u = np.linspace(0, 1, 2001)
    for row, mN in ((0, MASS_PROTON), (1, MASS_NEUTRON)):
        lo = np.asarray(pin.er_min(jnp.asarray(E), sc.m_dm, mN))
        hi = np.asarray(pin.er_max(jnp.asarray(E), sc.m_dm, mN))
        x = lo[:, None] + (hi - lo)[:, None] * u[None, :]
        Eg = np.broadcast_to(E[:, None], x.shape)
        f = np.asarray(pin.dsigma(jnp.asarray(Eg), jnp.asarray(x), sc.m_dm, sc.m_v, sc.alpha_d, sc.kappa, mN, sc.ff,
                                  sc.branch))
        bar = np.maximum(f[:, 0], np.asarray(pin.interpolate(sc, sc.mx, jnp.asarray(E), jnp.full(E.shape, row))))
        acc = f.mean(1) / bar
        bad = ~np.isfinite(f).all(1) | ~np.isfinite(bar)
        print(f"{'proton' if row == 0 else 'neutron'}: {bad.sum()} energies with non-finite dsigma or bar; "
              f"{(f < 0).any(1).sum()} with dsigma < 0; {(f.max(1) > bar * (1 + 1e-9)).sum()} with dsigma above the "
              "bar (clipped)")
        neg = (f < 0).mean(1)
        trap = lambda g: ((g[:, 1:] + g[:, :-1]) / 2 * np.diff(x, axis=1)).sum(1)  # noqa: E731
        share = -trap(np.minimum(f, 0)) / trap(np.maximum(f, 0))
        has = neg > 0
        if has.any():
            print(f"   dsigma < 0: on {neg[has].mean():.3g} of the window on average ({neg.max():.3g} at most), "
                  f"the negative part {share[has].mean():.3g} of the positive integral on average ({share.max():.3g} "
                  f"at most); energies {E[has].min():.4g} to {E[has].max():.4g} GeV; where: ER / ER_max "
                  f"{(x[f < 0] / np.broadcast_to(hi[:, None], x.shape)[f < 0]).min():.4g} and up")
        order = np.argsort(np.where(np.isfinite(acc), acc, -1))[:8]
        for k in order:
            print(f"   E {E[k]:.9g}: window [{lo[k]:.9g}, {hi[k]:.9g}], bar {bar[k]:.4g}, max dsigma {np.nanmax(f[k]):.4g},"
                  f" acceptance {acc[k]:.3g}, rounds for 1e-3 left over {np.log(1e-3) / np.log1p(-acc[k]) if 0 < acc[k] < 1 else float('nan'):.3g}")
        q = np.quantile(acc[np.isfinite(acc)], [0, 0.01, 0.5])
        print(f"   acceptance min / 1 % / median: {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}")


if __name__ == "__main__":
    main()
