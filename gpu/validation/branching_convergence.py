"""Whether the off-shell meson -> gamma chi chi branching integral (branching.brpi0_to_gamma_dm_dm /
breta_to_gamma_dm_dm, stock's DoubleExponential_adapt) converges, over a list of alpha_D. A small alpha_D narrows the
V width, the integrand becomes a narrow Breit-Wigner peak at s = m_V^2, and the integrator reaches DDMAX: stock warns
and goes on with an unconverged value, the port refuses. Prints per alpha_D: converged or not, the integral, the
narrow-width (on-shell) product BR(meson -> V gamma) BR(V -> chi chi) and their ratio.
Usage: branching_convergence.py --mx 0.005 --mv 0.1 --kappa 1e-3 --alpha-d 1e-6 1e-4 1e-3 1e-2 0.1 [--meson pi0|eta]
"""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import branching  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mx", type=float, required=True)
    ap.add_argument("--mv", type=float, required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--alpha-d", type=float, nargs="+", required=True)
    ap.add_argument("--meson", choices=("pi0", "eta"), default="pi0")
    args = ap.parse_args()
    full = branching.brpi0_to_gamma_dm_dm if args.meson == "pi0" else branching.breta_to_gamma_dm_dm
    to_v = branching.brpi0toVgamma if args.meson == "pi0" else branching.bretatoVgamma
    print(f"{args.meson}: m_chi {args.mx}, m_V {args.mv}, kappa {args.kappa}")
    for ad in args.alpha_d:
        t0 = time.perf_counter()
        onshell = to_v(args.mv, args.mx, args.kappa, ad) * branching.brV_to_dm_dm(args.mv, args.mx, args.kappa, ad)
        try:
            br, ok = full(args.mv, args.mx, args.kappa, ad), "converged"
        except RuntimeError:
            br, ok = float("nan"), "DDMAX"
        print(f"alpha_D {ad:<8g} {ok:<9} integral {br:.6g}  on-shell {onshell:.6g}  ratio {br / onshell:.6g}  "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
