"""Tabulated inelastic DM-nucleon scattering, `Inelastic_Nucleon_Scattering` and
`Inelastic_Nucleon_Scattering_Baryonic` (stock src/Inelastic_Nucleon_Scatter.cpp).

Stock reads the cross sections from the card's `scatter_dist_filename` and simulates no final state:
- **The file:** whitespace-separated numbers: the epsilon and alpha_D the table was made with, then per DM energy
  `E sigma_p sigma_n` in femtobarn (stock reads token by token, so the line breaks do not matter).
- **Scaling** to the card's couplings: (kappa / epsilon_file)^2 x alpha_D / alpha_D_file, or for the baryonic channel
  (alpha_D / alpha_D_file)^2; then x femtobarn (1e-43 m^2) x 100^2, i.e. cm^2.
- **Interpolation:** `Linear_Interpolation` from the first to the last energy of the file, its values spaced evenly
  between them (a file with uneven energies is stretched; stock's behaviour, kept).
- **Probability:** 0 below the first or above the last energy; else L (cm) x (sigma_p n_p + sigma_n n_n).
- **Event:** none. probscatter inserts a massless `nucleon` with no momentum, and stock refuses
  `output_mode comprehensive` for these channels (summary output only); it sets the scatter-energy window to
  [0, 1e9]. The port keeps every accepted DM (its weight, vertex and energy) and refuses event text and HEPEVT.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .constants import convmcm

FEMTOBARN = 1e-43  # constants.h, in m^2
CHANNELS = ("Inelastic_Nucleon_Scattering", "Inelastic_Nucleon_Scattering_Baryonic")


def read_table(path):
    """(epsilon, alpha_D, E (n,), sigma_p (n,), sigma_n (n,)) as written in the file (femtobarn)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"scatter_dist_filename {str(path)!r} not found (stock opens it from the working "
                                "directory and throws)")
    tok = np.array(path.read_text().split(), dtype=np.float64)
    if len(tok) < 2 + 6 or (len(tok) - 2) % 3:
        raise ValueError(f"{path}: expected epsilon, alpha_D and whole `E sigma_p sigma_n` rows (at least two); got "
                         f"{len(tok)} numbers")
    rows = tok[2:].reshape(-1, 3)
    return float(tok[0]), float(tok[1]), rows[:, 0], rows[:, 1], rows[:, 2]


def scale(channel, kappa, alpha_d, eps_file, alpha_file):
    """load_cross_sections' factor from the file's couplings to the card's."""
    if channel == "Inelastic_Nucleon_Scattering_Baryonic":
        return (alpha_d / alpha_file) ** 2
    return (kappa / eps_file) ** 2 * alpha_d / alpha_file


@dataclass(frozen=True)
class InelasticNucleon:
    e_min: float  # the file's first and last energy
    e_max: float
    x_res: float  # Linear_Interpolation's spacing (e_max - e_min) / (n - 1)
    sig: object  # (2, n + 1) proton and neutron cross sections in cm^2, with stock's trailing 0
    dens: object  # (2,) proton and neutron number densities (per cm^3)


jax.tree_util.register_dataclass(InelasticNucleon, data_fields=[f.name for f in fields(InelasticNucleon)],
                                 meta_fields=[])


def build(card, dtype=None):
    path = card.keymap.get("scatter_dist_filename", "")
    if not path:
        raise ValueError(f"No scatter_dist_filename provided for {card.signal_channel} (stock stops)")
    eps_f, ald_f, E, sp, sn = read_table(path)
    f = scale(card.signal_channel, card.epsilon, card.alpha_d, eps_f, ald_f) * FEMTOBARN * convmcm ** 2
    sig = np.stack([np.r_[sp * f, 0.0], np.r_[sn * f, 0.0]])
    dens = [sum(m.proton_number * m.number_density for m in card.materials),
            sum(m.neutron_number * m.number_density for m in card.materials)]
    e_min, e_max = float(E[0]), float(E[-1])
    return InelasticNucleon(e_min, e_max, (e_max - e_min) / (len(E) - 1), jnp.asarray(sig, dtype=dtype),
                            jnp.asarray(np.array(dens, np.float64), dtype=dtype))


def interpolate(sc, row, x):
    """Linear_Interpolation::Interpolate on row 0 (proton) or 1 (neutron)."""
    t = sc.sig[row]
    index = (x - sc.e_min) / sc.x_res
    n = t.shape[-1] - 1
    lo_f = jnp.floor(index)
    lo = jnp.clip(lo_f.astype(jnp.int32), 0, n - 1)
    val = (lo_f + 1 - index) * t[lo] + (index - lo_f) * t[lo + 1]
    return jnp.where((x < sc.e_min) | (x > sc.e_max), 0.0, val)


def scatter_probability(sc, E, L):
    """probscatter's prob: 0 outside [E_min, E_max], else L (m) x 100 x (sigma_p n_p + sigma_n n_n)."""
    xp = interpolate(sc, 0, E) * sc.dens[0]
    xn = interpolate(sc, 1, E) * sc.dens[1]
    return jnp.where((E < sc.e_min) | (E > sc.e_max), 0.0, convmcm * L * (xp + xn))
