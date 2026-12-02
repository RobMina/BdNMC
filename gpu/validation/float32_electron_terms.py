"""Float32 error of the DM-electron kinematics and cross sections, term by term: for DM energies across the beam, the
relative error of float32 E_e max (EeTMax / E2fMax), sigma_tot and the recoil electron's angle (at 0.999 of the
window top and at a quarter of the window) against float64 of the same port functions, each precision in its own
process (BDNMC_JAX_PRECISION, as the port's runs). --model dark_photon is electron.py (Dark_Photon NCE_electron,
--ma the dark photon mass), pseudoscalar is pseudoscalar.py (Pseudoscalar_Mediator). Prints the median and max |rel|
per term and DM energy range.
Usage: float32_electron_terms.py [--model pseudoscalar|dark_photon] [--ma 1.0] [--mchi 0.005] [--emin 0.035]
       [--emax 120]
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
from bdnmc_jax import electron, pseudoscalar as ps  # noqa: E402
from bdnmc_jax.constants import MASS_ELECTRON as me  # noqa: E402


def terms(E, model, mchi, ma, emin, emax):
    E = jnp.asarray(E)
    if model == "pseudoscalar":
        sc = ps.PseudoscalarElectron(mchi, ma, 1.0, 1e-3, emin, emax)
        hi, lo = ps.scat_max(sc, E), ps.scat_min(sc, E)
        tmax, sig = ps.e2f_max(E, mchi, me), ps.sigma_tot(sc, E)

        def angle(x):
            return ps.theta_from_e2f(x, E, mchi, me)
    else:
        sc = electron.ElectronScatter(mchi, ma, 1e-3, 0.5, emin, emax)
        hi, lo = electron.scat_max(sc, E), electron.scat_min(sc, E)
        tmax, sig = electron.ee_tmax(E, mchi), electron.sigma2(E, mchi, ma, 1e-3, 0.5, hi, lo)

        def angle(x):
            return electron.theta_ee(x, E, mchi)
    return {"E2fMax": tmax, "sigma_tot": sig, "theta(0.999 top)": angle(0.999 * hi),
            "theta(1/4)": angle(lo + 0.25 * (hi - lo))}


def window(E, model, mchi, ma, emin, emax):
    """(hi, lo) of the electron energy window, in this process's precision."""
    E = jnp.asarray(E)
    if model == "pseudoscalar":
        sc = ps.PseudoscalarElectron(mchi, ma, 1.0, 1e-3, emin, emax)
        return np.asarray(ps.scat_max(sc, E)), np.asarray(ps.scat_min(sc, E))
    sc = electron.ElectronScatter(mchi, ma, 1e-3, 0.5, emin, emax)
    return np.asarray(electron.scat_max(sc, E)), np.asarray(electron.scat_min(sc, E))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("pseudoscalar", "dark_photon"), default="pseudoscalar")
    ap.add_argument("--ma", type=float, default=1.0)
    ap.add_argument("--mchi", type=float, default=0.005)
    ap.add_argument("--emin", type=float, default=0.035)
    ap.add_argument("--emax", type=float, default=120.0)
    ap.add_argument("--dump", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    E = np.geomspace(0.5, 110.0, 4000)
    if a.dump:
        np.savez(a.dump, **{k: np.asarray(v) for k, v in terms(E, a.model, a.mchi, a.ma, a.emin, a.emax).items()})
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
    print(f"{a.model} m_med {a.ma} m_chi {a.mchi} window [{a.emin}, {a.emax}]: float32 / float64 - 1")
    for lo_e, hi_e in ((0.5, 5), (5, 20), (20, 110)):
        sel = (E >= lo_e) & (E < hi_e)
        row = []
        for k in t64:
            r = np.abs(np.asarray(t32[k], float)[sel] / np.asarray(t64[k])[sel] - 1)
            row.append(f"{k} med {np.median(r):.1e} max {r.max():.1e}")
        print(f"  E_chi [{lo_e:>4}, {hi_e:>3}): " + "; ".join(row))


if __name__ == "__main__":
    main()
