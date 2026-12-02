"""Float32 DM-electron kinematics and cross sections (electron.py for Dark_Photon, pseudoscalar.py for
Pseudoscalar_Mediator) against float64, each in its own process (validation/float32_electron_terms.py). Stock's forms
are up to 1 % (E_e max at 100 GeV), 7 % (the pseudoscalar sigma_tot, heavy mediator), 100 % (the electron's angle
near the window top) and ~m^2 / Me^2 x 1e-7 (Dark_Photon's dsigma at the window top) off in float32."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "validation" / "float32_electron_terms.py"
sys.path.insert(0, str(ROOT / "validation"))
from float32_electron_terms import window  # noqa: E402

TOL = {"E2fMax": 1e-6, "sigma_tot": 1e-5, "theta(0.999 top)": 1e-4, "theta(1/4)": 1e-5}


@pytest.mark.parametrize("model, mmed, mchi, emin, emax", [
    ("pseudoscalar", 1.0, 0.005, 0.035, 120.0), ("pseudoscalar", 0.1, 0.02, 0.035, 120.0),
    ("pseudoscalar", 0.1, 0.005, 0.5, 5.0),
    ("dark_photon", 0.015, 0.005, 0.035, 120.0), ("dark_photon", 0.06, 0.02, 0.035, 120.0),
    ("dark_photon", 0.015, 0.005, 0.5, 5.0), ("dark_photon", 0.135, 0.044921875, 0.035, 120.0),
    ("dark_photon", 0.135, 0.045, 0.035, 120.0)])
def test_float32_terms(tmp_path, model, mmed, mchi, emin, emax):
    t = {}
    for prec in ("float32", "float64"):
        out = tmp_path / f"{prec}.npz"
        subprocess.run([sys.executable, str(SCRIPT), "--model", model, "--ma", str(mmed), "--mchi", str(mchi),
                        "--emin", str(emin), "--emax", str(emax), "--dump", str(out)], check=True,
                       env={**os.environ, "BDNMC_JAX_PRECISION": prec})
        t[prec] = dict(np.load(out))
    assert t["float32"]["E2fMax"].dtype == np.float32 and t["float64"]["E2fMax"].dtype == np.float64
    E = np.geomspace(0.5, 110.0, len(t["float64"]["E2fMax"]))  # the script's grid
    hi, lo = window(E, model, mchi, mmed, emin, emax)
    for k, tol in TOL.items():
        a, b = t["float32"][k].astype(float), t["float64"][k]
        ok = np.isfinite(b) & (b > 0)
        # the sigma_tot and quarter-window angle bounds leave out near-empty windows (hi - lo below 1 % of lo, DM
        # just above threshold), where float32's resolution of hi - lo (and of E_e max - E_e) is the limit (7e-5 at
        # hi - lo = 6.5e-4 lo)
        if k in ("sigma_tot", "theta(1/4)"):
            ok &= hi - lo > 0.01 * lo
        assert ok.sum() > 100
        bound = np.full(ok.sum(), tol)
        if k == "sigma_tot":
            # hi - lo carries float32's rounding of each end (EeTMax / E2fMax ~2.5e-7 relative): relative to the
            # window that grows as lo / (hi - lo) (2.6e-5 for Dark_Photon at hi - lo = 1.2e-2 lo)
            bound = bound + 1e-6 * lo[ok] / (hi[ok] - lo[ok])
        assert (np.abs(a[ok] / b[ok] - 1) < bound).all(), k
    # the differential cross sections at shared float32 inputs: Dark_Photon's (double-float numerator) to float32
    # rounding even at the window top, where float32 lost ~m^2 / Me^2; what is left there is the run's own mass,
    # float32(m) (relative error dm), to which dsigma at the top is sensitive as ~2 dm (m / Me)^2 (0 for the exactly
    # representable 0.044921875, 6e-4 for 0.045)
    dm = abs(float(np.float32(mchi)) - mchi) / mchi
    for k in [k for k in t["float64"] if k.startswith("dsigma(")]:
        a, b = t["float32"][k].astype(float), t["float64"][k]
        ok = np.isfinite(b) & (b > 0)
        assert ok.sum() > 100
        assert np.abs(a[ok] / b[ok] - 1).max() < 2e-6 + 2.5 * dm * (mchi / 0.00051099895) ** 2, k
