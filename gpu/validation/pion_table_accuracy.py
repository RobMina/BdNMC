"""How accurate stock's Pion_Inelastic table integrals are: at a few DM energies, the double-exponential rule at
stock's precision 1e-4 (pion_inelastic._table_point, as generate_cross_sections) against scipy's adaptive quad with
the form factor's interpolation nodes as break points, and a dense trapezoid; and the table maximum against dense
sampling. dsigma/dER is piecewise smooth (G_M is a linear interpolation in Q^2 = 2 m_N ER - m_N^2 - M_Delta^2), so
a rule for smooth integrands converges slowly across the kinks.
Usage: pion_table_accuracy.py [--mx 0.005] [--E 0.6 1.5 3 8 30]
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import pion_inelastic as pin  # noqa: E402
from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mx", type=float, default=0.005)
    ap.add_argument("--E", type=float, nargs="+", default=[0.6, 1.5, 3.0, 8.0, 30.0])
    args = ap.parse_args()
    ff = pin.form_factor(host=True)
    mv, ald, kap = 0.1, 0.1, 1e-3
    for E in args.E:
        for name, mN in (("p", MASS_PROTON), ("n", MASS_NEUTRON)):
            lo, hi = pin.er_min(E, args.mx, mN), pin.er_max(E, args.mx, mN)
            f = lambda x: pin.dsigma(E, x, args.mx, mv, ald, kap, mN, ff, 2 / 3)  # noqa: E731
            total, peak = pin._table_point(E, args.mx, mv, ald, kap, mN, ff, 2 / 3)
            # G_M's nodes in ER: Q^2 = k dq2 at ER = (k dq2 + m_N^2 + M^2) / (2 m_N)
            k = np.arange(int(np.ceil((2 * mN * lo - mN ** 2 - pin.MDELTA ** 2) / ff.q2_res)),
                          int(np.floor((2 * mN * hi - mN ** 2 - pin.MDELTA ** 2) / ff.q2_res)) + 1)
            nodes = (k * ff.q2_res + mN ** 2 + pin.MDELTA ** 2) / (2 * mN)
            nodes = nodes[(nodes > lo) & (nodes < hi)]
            edges = np.r_[lo, nodes, hi]
            quad = sum(integrate.quad(f, a, b, epsabs=0, epsrel=1e-12, limit=200)[0] for a, b in zip(edges[:-1],
                                                                                                    edges[1:]))
            x = np.linspace(lo, hi, 400_001)
            fx = np.array([f(float(v)) for v in x])
            trap = np.trapezoid(fx, x)
            print(f"E {E:<5g} {name}: {len(nodes):4d} G_M nodes in the window; DE {total:.10g} quad {quad:.10g} "
                  f"(DE / quad - 1 = {total / quad - 1:+.2e}); trapezoid 4e5 / quad - 1 = {trap / quad - 1:+.2e}; "
                  f"max {peak:.8g} / dense {fx.max():.8g} - 1 = {peak / fx.max() - 1:+.2e}", flush=True)


if __name__ == "__main__":
    main()
