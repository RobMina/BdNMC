"""How far float32's coherent form factor (nucleon.coherent_form_factor, 3 j1(x) / x with x = q R) is from float64,
over the recoil kinetic-energy windows that the coherent NCE_nucleon float32 sampler draws from (uniform in T on
[T_lo, T_hi], q = sqrt(2 M T)), and how much that changes the T law there.

For each material (A, Z, the card's mass M) and window it prints: x at T_lo, the largest |F32 - F64| on the window
(absolute, F <= 1: a relative error is meaningless at F's zeros) on a grid uniform in T and one uniform in log T, the
largest F32, the share of a uniform-T draw with |F32 - F64| > 1e-3, and
the relative change of the window's dsigma integral (F^2 x the point-nucleus law) when F32 replaces F64. F64 is the
series in float64 below x = 0.3 (exact to 1e-10 there; stock's j1 form also cancels in float64 below x ~ 1e-4). The same for
nucleon.coherent_form_factor_f32 (the series below x = 0.3) in its float32 form.

Host numpy only (float32 arithmetic in numpy, as XLA's would be to rounding). Usage: diagnose_coherent_ff_f32.py
"""
import numpy as np

from bdnmc_jax import nucleon

# (name, A, Z, card mass) of the coherent V-set materials, and windows (T_lo, T_hi) in GeV: the V sets' [1e-5, 1e-2]
# and a card without min_scatter_energy (T_lo 0; T_hi as above)
MATERIALS = [("Hydrogen", 1, 1, 0.945778), ("Carbon", 12, 6, 11.2593), ("Argon", 40, 18, 37.2155)]
WINDOWS = [(1e-5, 1e-2), (0.0, 1e-2)]


def ff(q, A, dtype, series):
    q = np.asarray(q, dtype=dtype)
    R = dtype(nucleon.radius(float(A)))
    x = q * R
    with np.errstate(divide="ignore", invalid="ignore"):
        full = dtype(3) / x * (np.sin(x) / x - np.cos(x)) / x
    if series:
        x2 = x * x
        s = 1 - x2 / 10 * (1 - x2 / 28 * (1 - x2 / 54 * (1 - x2 / 88)))
        full = np.where(x < 0.3, s, full)
    full = np.where(q == 0, dtype(1), full)
    return full * np.exp(-(dtype(nucleon.SUPPRESSION) * q / dtype(0.197)) ** 2 / 2)


def law(T, M, F):
    # the point-nucleus dsigma/dT shape at E >> M, m_V = 0.1: (4 E M - 2 T M)^2 / (m_V^2 + 2 M T)^2 ~ 1 / (m_V^2 + q^2)^2
    return F ** 2 / (0.01 + 2 * M * T) ** 2


def main():
    for series in (False, True):
        print("== coherent_form_factor" + ("_f32 (series below x = 0.3)" if series else " (3 j1(x) / x)"))
        for name, A, Z, M in MATERIALS:
            for lo, hi in WINDOWS:
                T_lin = np.linspace(lo, hi, 2_000_001)
                T_log = np.geomspace(max(lo, 1e-14), hi, 200_001)
                out = []
                for T in (T_lin, T_log):
                    q64 = np.sqrt(2 * M * T)
                    q32 = np.sqrt(np.float32(2 * M) * T.astype(np.float32))
                    f64 = ff(q64, A, np.float64, True)  # the series: j1's form cancels in float64 too below x ~ 1e-4
                    f32 = ff(q32, A, np.float32, series).astype(np.float64)
                    rel = np.abs(f32 - f64)
                    out.append((rel, f64, f32, T))
                rel_lin, f64, f32, T = out[0]
                share = float(np.mean(rel_lin > 1e-3))
                integ = float(np.trapezoid(law(T, M, f32), T) / np.trapezoid(law(T, M, f64), T) - 1)
                x_lo = float(np.sqrt(2 * M * lo) * nucleon.radius(float(A)))
                print(f"{name:8s} T in [{lo:g}, {hi:g}]: x(T_lo) {x_lo:.3g}; max |F32 - F64| uniform-T "
                      f"{np.nanmax(rel_lin):.2e}, log-T {np.nanmax(out[1][0]):.2e} (max F32 {np.nanmax(out[1][2]):.3g}); "
                      f"share > 1e-3 {share:.1e}; integral change {integ:+.1e}")


if __name__ == "__main__":
    main()
