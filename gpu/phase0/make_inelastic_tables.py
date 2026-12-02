"""Write the synthetic cross-section tables for the Inelastic_Nucleon_Scattering validation (stock ships none).

Stock's `scatter_dist_filename` format: epsilon and alpha_D of the table, then `E sigma_p sigma_n` (femtobarn) per
DM energy. The values are a smooth made-up shape, not physics: the port and stock read the same file, and what is
validated is how they read, scale and interpolate it. Two tables, both at epsilon 1e-3 and alpha_D 0.5 (the cards'
alpha_D 0.1 exercises the scaling):
- cards/params/inelastic_nucleon_even.dat: E from 0.5 to 150 GeV every 0.5 GeV;
- cards/params/inelastic_nucleon_uneven.dat: 60 log-spaced energies from 0.5 to 150 GeV, which stock's
  Linear_Interpolation spreads evenly between the first and the last (the stretch the port keeps).
Usage: make_inelastic_tables.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PARAMS = HERE / "cards" / "params"
EPS, ALPHA_D = 1e-3, 0.5


def sigma(E):
    """(sigma_p, sigma_n) in femtobarn: a rise from a 0.5 GeV threshold to a plateau with a slow log growth."""
    rise = (1 - 0.5 / E) ** 2 * np.log1p(E / 2.0)
    sp = 4.0e3 * rise
    sn = 3.6e3 * rise * (1 + 0.1 * np.sin(E / 7.0))
    return sp, sn


def write(path, E):
    sp, sn = sigma(E)
    lines = [f"{EPS:.17g} {ALPHA_D:.17g}"] + [f"{e:.17g} {a:.17g} {b:.17g}" for e, a, b in zip(E, sp, sn)]
    path.write_text("\n".join(lines) + "\n")


def main():
    PARAMS.mkdir(parents=True, exist_ok=True)
    write(PARAMS / "inelastic_nucleon_even.dat", 0.5 + 0.5 * np.arange(300))
    write(PARAMS / "inelastic_nucleon_uneven.dat", np.geomspace(0.5, 150.0, 60))
    print(f"wrote {PARAMS / 'inelastic_nucleon_even.dat'} and {PARAMS / 'inelastic_nucleon_uneven.dat'}")


if __name__ == "__main__":
    main()
