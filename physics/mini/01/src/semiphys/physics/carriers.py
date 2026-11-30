
import numpy as np
from typing import Dict, Any, Tuple
from .bandgap import varshni_bandgap, K_B, Q, K_B_EV

# Effective mass ratios (m* / m0) and reference values for Si and Ge
SEMICONDUCTOR_CONSTANTS = {
    "Si": {
        "mc_ratio": 1.08,        # Density-of-states effective mass for electrons
        "mv_ratio": 0.81,        # Density-of-states effective mass for holes
        "epsilon_r": 11.7,       # Relative permittivity
        "mu_n_300": 1400.0,      # cm^2 / (V s) at 300K
        "mu_p_300": 450.0,       # cm^2 / (V s) at 300K
        "Ed_P": 0.045,           # Phosphorus donor ionization energy [eV]
        "Ea_B": 0.045            # Boron acceptor ionization energy [eV]
    },
    "Ge": {
        "mc_ratio": 0.55,
        "mv_ratio": 0.37,
        "epsilon_r": 16.0,
        "mu_n_300": 3900.0,
        "mu_p_300": 1900.0,
        "Ed_P": 0.012,           # eV
        "Ea_B": 0.010            # eV
    },
    "GaAs": {
        "mc_ratio": 0.067,
        "mv_ratio": 0.45,
        "epsilon_r": 12.9,
        "mu_n_300": 8500.0,
        "mu_p_300": 400.0,
        "Ed_P": 0.006,
        "Ea_B": 0.026
    }
}

M0_ELECTRON = 9.1093837e-31 # kg
H_PLANCK = 6.62607015e-34    # J s


def effective_density_of_states(
    temperature_kelvin: np.ndarray,
    material: str = "Si"
) -> Tuple[np.ndarray, np.ndarray]:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    c = SEMICONDUCTOR_CONSTANTS[material]

    me = c["mc_ratio"] * M0_ELECTRON
    mh = c["mv_ratio"] * M0_ELECTRON

    # in m^-3
    nc_m3 = 2.0 * ((2.0 * np.pi * me * K_B * T) / (H_PLANCK**2)) ** 1.5
    nv_m3 = 2.0 * ((2.0 * np.pi * mh * K_B * T) / (H_PLANCK**2)) ** 1.5

    # convert m^-3 to cm^-3 (multiply by 1e-6)
    nc_cm3 = nc_m3 * 1e-6
    nv_cm3 = nv_m3 * 1e-6

    return nc_cm3, nv_cm3


def intrinsic_carrier_concentration(
    temperature_kelvin: np.ndarray,
    material: str = "Si"
) -> np.ndarray:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    nc, nv = effective_density_of_states(T, material)
    eg = varshni_bandgap(T, material)

    # Exponent: Eg / (2 * kB * T)
    kt_ev = K_B_EV * T
    exponent = -eg / (2.0 * kt_ev)
    exponent_clipped = np.clip(exponent, -300.0, 0.0)

    ni = np.sqrt(nc * nv) * np.exp(exponent_clipped)
    return ni


def carrier_concentration_vs_temperature(
    temperature_kelvin: np.ndarray,
    nd_cm3: float = 1e16,
    na_cm3: float = 0.0,
    material: str = "Si"
) -> Dict[str, np.ndarray]:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    c = SEMICONDUCTOR_CONSTANTS[material]
    ed = c["Ed_P"]

    nc, nv = effective_density_of_states(T, material)
    ni = intrinsic_carrier_concentration(T, material)

    n_carriers = np.zeros_like(T)
    regimes = []

    for idx, t_val in enumerate(T):
        kt = K_B_EV * t_val
        ni_val = ni[idx]
        nc_val = nc[idx]

        # Freeze-out carrier density approximation
        # n_freeze = sqrt(Nc * Nd / 2) * exp(-ed / (2*kt))
        arg_fo = -ed / (2.0 * kt)
        n_freeze = np.sqrt(nc_val * nd_cm3 / 2.0) * np.exp(np.clip(arg_fo, -100, 0))

        # Extrinsic complete ionization
        n_extrinsic = max(nd_cm3 - na_cm3, 1.0)

        # Intrinsic regime
        n_intrinsic = np.sqrt((n_extrinsic / 2.0)**2 + ni_val**2) + (n_extrinsic / 2.0)

        # Smooth physical transition:
        # At very low T, freeze-out limits carrier density: 1/n = 1/n_freeze + 1/n_extrinsic
        n_low = (n_freeze * n_extrinsic) / (n_freeze + n_extrinsic + 1e-15)
        n_total = np.sqrt((n_low / 2.0)**2 + ni_val**2) + (n_low / 2.0)

        n_carriers[idx] = n_total

    return {
        "T": T,
        "n_carriers": n_carriers,
        "ni": ni,
        "nc": nc,
        "nv": nv
    }


def carrier_mobility_model(
    temperature_kelvin: np.ndarray,
    n_impurity_cm3: float = 1e16,
    material: str = "Si"
) -> Dict[str, np.ndarray]:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    c = SEMICONDUCTOR_CONSTANTS[material]
    mu_ref = c["mu_n_300"]

    # Lattice mobility
    mu_lattice = mu_ref * (T / 300.0) ** (-1.5)

    # Impurity mobility
    c_i = 12000.0 * (1e16 / max(n_impurity_cm3, 1e14))
    mu_impurity = c_i * (T / 300.0) ** 1.5

    # Combined mobility via Matthiessen's rule
    mu_total = 1.0 / (1.0 / (mu_lattice + 1e-6) + 1.0 / (mu_impurity + 1e-6))

    return {
        "T": T,
        "mu_total": mu_total,
        "mu_lattice": mu_lattice,
        "mu_impurity": mu_impurity
    }
