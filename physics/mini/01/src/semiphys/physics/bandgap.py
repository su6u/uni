
import numpy as np
from scipy import stats
from typing import Tuple, Dict, Any, Optional

# Physical Constants (CODATA 2022)
K_B = 1.380649e-23      # Boltzmann constant [J/K]
Q = 1.602176634e-19     # Elementary charge [C]
K_B_EV = K_B / Q        # Boltzmann constant in eV/K (approx 8.617333e-5 eV/K)
H_PLANCK = 6.62607015e-34 # Planck constant [J s]
C_LIGHT = 2.99792458e8   # Speed of light [m/s]

# Varshni Parameters: Eg(T) = Eg(0) - alpha * T^2 / (T + beta)
VARSHNI_PARAMS = {
    "Si": {"Eg0": 1.166, "alpha": 4.73e-4, "beta": 636.0},   # eV, eV/K, K
    "Ge": {"Eg0": 0.7437, "alpha": 4.77e-4, "beta": 235.0},
    "GaAs": {"Eg0": 1.519, "alpha": 5.41e-4, "beta": 204.0},
    "InP": {"Eg0": 1.4236, "alpha": 4.90e-4, "beta": 327.0},
    "GaN": {"Eg0": 3.47, "alpha": 9.09e-4, "beta": 830.0}
}


def varshni_bandgap(T: np.ndarray, material: str = "Si") -> np.ndarray:
    if material not in VARSHNI_PARAMS:
        raise ValueError(f"Unknown material '{material}'. Available: {list(VARSHNI_PARAMS.keys())}")
    p = VARSHNI_PARAMS[material]
    T_arr = np.asarray(T, dtype=np.float64)
    return p["Eg0"] - (p["alpha"] * T_arr**2) / (T_arr + p["beta"])


def tauc_analysis(
    photon_energy_ev: np.ndarray,
    absorbance_or_alpha: np.ndarray,
    transition_type: str = "direct_allowed",
    fit_range: Optional[Tuple[float, float]] = None
) -> Dict[str, Any]:
    h_nu = np.asarray(photon_energy_ev, dtype=np.float64)
    alpha = np.asarray(absorbance_or_alpha, dtype=np.float64)

    # Exponent 1/n
    n_map = {
        "direct_allowed": 2.0,       # exponent is 1/(1/2) = 2
        "indirect_allowed": 0.5,     # exponent is 1/2 = 0.5
        "direct_forbidden": 2.0/3.0,
        "indirect_forbidden": 1.0/3.0
    }
    power = n_map.get(transition_type, 2.0)
    tauc_y = (np.maximum(alpha, 0.0) * h_nu) ** power

    # Automatic detection of linear region if not supplied
    if fit_range is None:
        # Compute numerical derivative to find maximum slope point
        dy_dx = np.gradient(tauc_y, h_nu)
        peak_idx = np.argmax(dy_dx)
        window = max(3, len(h_nu) // 20)
        start_idx = max(0, peak_idx - window)
        end_idx = min(len(h_nu), peak_idx + window + 1)
    else:
        mask = (h_nu >= fit_range[0]) & (h_nu <= fit_range[1])
        indices = np.where(mask)[0]
        if len(indices) < 2:
            raise ValueError(f"Insufficient data points in fit range {fit_range}")
        start_idx, end_idx = indices[0], indices[-1] + 1

    x_fit = h_nu[start_idx:end_idx]
    y_fit = tauc_y[start_idx:end_idx]

    cov, res_cov = np.polyfit(x_fit, y_fit, 1, cov=True)
    slope, intercept = float(cov[0]), float(cov[1])
    sm2, sc2, smc = float(res_cov[0, 0]), float(res_cov[1, 1]), float(res_cov[0, 1])

    # Tangent extrapolation to y = 0: 0 = slope * Eg + intercept => Eg = -intercept / slope
    eg_extracted = -intercept / slope if slope != 0 else np.nan

    # Covariance propagation: Eg = -c/m
    dEg_dm = intercept / (slope**2)
    dEg_dc = -1.0 / slope
    u_eg = float(np.sqrt(max(0.0, (dEg_dm**2) * sm2 + (dEg_dc**2) * sc2 + 2.0 * dEg_dm * dEg_dc * smc)))

    # Compute correlation coefficient R^2
    y_pred = slope * x_fit + intercept
    ss_tot = np.sum((y_fit - np.mean(y_fit))**2)
    ss_res = np.sum((y_fit - y_pred)**2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "Eg_ev": eg_extracted,
        "Eg_err_ev": u_eg,
        "transition_type": transition_type,
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "std_err": np.sqrt(sm2),
        "h_nu": h_nu,
        "tauc_y": tauc_y,
        "fit_x": x_fit,
        "fit_y": y_fit,
        "extrapolation_x": np.array([eg_extracted, np.max(x_fit)]),
        "extrapolation_y": np.array([0.0, slope * np.max(x_fit) + intercept])
    }


def arrhenius_thermal_bandgap(
    temperature_kelvin: np.ndarray,
    reverse_saturation_current: np.ndarray,
    include_t3_correction: bool = True
) -> Dict[str, Any]:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    Is = np.asarray(reverse_saturation_current, dtype=np.float64)

    if np.any(Is <= 0):
        valid = Is > 0
        T = T[valid]
        Is = Is[valid]

    inv_T = 1.0 / T # x-axis in 1/K
    inv_T_1000 = 1000.0 / T # x-axis in 1000/K for standard display

    if include_t3_correction:
        y_val = np.log(Is / (T**3))
    else:
        y_val = np.log(Is)

    slope, intercept, r_value, p_value, std_err = stats.linregress(inv_T, y_val)

    # slope = - Eg / k_B  => Eg [J] = - slope * k_B => Eg [eV] = - slope * (k_B / q)
    eg_ev = -slope * K_B_EV
    eg_err_ev = std_err * K_B_EV

    return {
        "Eg_ev": eg_ev,
        "Eg_err_ev": eg_err_ev,
        "r_squared": r_value**2,
        "slope": slope,
        "intercept": intercept,
        "std_err": std_err,
        "T_kelvin": T,
        "inv_T": inv_T,
        "inv_T_1000": inv_T_1000,
        "y_arrhenius": y_val,
        "include_t3_correction": include_t3_correction
    }


def four_probe_resistivity_bandgap(
    temperature_kelvin: np.ndarray,
    resistivity_ohm_cm: np.ndarray
) -> Dict[str, Any]:
    T = np.asarray(temperature_kelvin, dtype=np.float64)
    rho = np.asarray(resistivity_ohm_cm, dtype=np.float64)

    valid = (rho > 0) & (T > 0)
    T = T[valid]
    rho = rho[valid]

    inv_T = 1.0 / T
    ln_rho = np.log(rho)

    slope, intercept, r_value, p_value, std_err = stats.linregress(inv_T, ln_rho)

    # Slope = Eg / (2 * k_B)
    eg_ev = 2.0 * slope * K_B_EV
    eg_err_ev = 2.0 * std_err * K_B_EV

    return {
        "Eg_ev": eg_ev,
        "Eg_err_ev": eg_err_ev,
        "r_squared": r_value**2,
        "slope": slope,
        "intercept": intercept,
        "std_err": std_err,
        "inv_T": inv_T,
        "ln_rho": ln_rho
    }
