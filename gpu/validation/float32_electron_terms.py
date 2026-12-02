"""Pseudoscalar_Mediator float32 error, term by term: for DM energies across the beam, the relative error of float32
E2fMax, E_f window top, sigma_tot and the recoil electron's angle (at the window top and at a quarter of it) against
float64 of the same port functions, each precision in its own process (BDNMC_JAX_PRECISION, as the port's runs).
Prints the median and max |rel| per term and DM energy range.
Usage: ps_float32_terms.py [--ma 1.0] [--mchi 0.005] [--emin 0.035] [--emax 120]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import jax.numpy as jnp  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bdnmc_jax import pseudoscalar as ps  # noqa: E402
from bdnmc_jax.constants import MASS_ELECTRON as me  # noqa: E402


def terms(E, sc):
    E = jnp.asarray(E)
    hi, lo = ps.scat_max(sc, E), ps.scat_min(sc, E)
    return {"E2fMax": ps.e2f_max(E, sc.m_dm, me), "sigma_tot": ps.sigma_tot(sc, E),
            "theta(0.999 top)": ps.theta_from_e2f(0.999 * hi, E, sc.m_dm, me),
            "theta(1/4)": ps.theta_from_e2f(lo + 0.25 * (hi - lo), E, sc.m_dm, me)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ma", type=float, default=1.0)
    ap.add_argument("--mchi", type=float, default=0.005)
    ap.add_argument("--emin", type=float, default=0.035)
    ap.add_argument("--emax", type=float, default=120.0)
    ap.add_argument("--dump", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    sc = ps.PseudoscalarElectron(a.mchi, a.ma, 1.0, 1e-3, a.emin, a.emax)
    E = np.geomspace(0.5, 110.0, 4000)
    if a.dump:
        np.savez(a.dump, **{k: np.asarray(v) for k, v in terms(E, sc).items()})
        return
    t = {}
    with tempfile.TemporaryDirectory() as d:
        for prec in ("float32", "float64"):
            out = Path(d) / f"{prec}.npz"
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--dump", str(out)], check=True,
                           env={**os.environ, "BDNMC_JAX_PRECISION": prec})
            t[prec] = dict(np.load(out))
    t32, t64 = t["float32"], t["float64"]
    assert t32["E2fMax"].dtype == np.float32 and t64["E2fMax"].dtype == np.float64
    print(f"m_a {a.ma} m_chi {a.mchi} window [{a.emin}, {a.emax}]: float32 / float64 - 1")
    for lo_e, hi_e in ((0.5, 5), (5, 20), (20, 110)):
        sel = (E >= lo_e) & (E < hi_e)
        row = []
        for k in t64:
            r = np.abs(np.asarray(t32[k], float)[sel] / np.asarray(t64[k])[sel] - 1)
            row.append(f"{k} med {np.median(r):.1e} max {r.max():.1e}")
        print(f"  E_chi [{lo_e:>4}, {hi_e:>3}): " + "; ".join(row))


if __name__ == "__main__":
    main()
