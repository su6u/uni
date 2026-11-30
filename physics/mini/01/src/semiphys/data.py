
import numpy as np
from scipy.signal import savgol_filter
from typing import Dict, Any, Tuple
from semiphys.physics.bandgap import varshni_bandgap, K_B, Q
from semiphys.physics.diode import diode_current_lambertw


def generate_diode_iv_dataset(
    diode_type: str = "1N4007_Si",
    temperature_kelvin: float = 300.0,
    noise_sigma: float = 0.015,
    random_seed: int = 42
) -> Dict[str, np.ndarray]:
    np.random.seed(random_seed)

    # Physical parameters calibrated to real laboratory measurements
    configs = {
        "1N4007_Si": {
            "is_300": 1.2e-9,       # 1.2 nA
            "eta": 1.45,
            "rs": 0.58,             # 0.58 ohms
            "rsh": 2.5e7,           # 25 M-ohms
            "v_range": np.concatenate([np.linspace(-2.0, 0.0, 21), np.linspace(0.02, 0.82, 81)])
        },
        "1N34A_Ge": {
            "is_300": 2.4e-6,       # 2.4 uA (much higher leakage due to Eg=0.66 eV)
            "eta": 1.15,
            "rs": 1.42,             # 1.42 ohms
            "rsh": 4.5e5,           # 450 k-ohms
            "v_range": np.concatenate([np.linspace(-2.0, 0.0, 21), np.linspace(0.01, 0.45, 61)])
        },
        "1N5819_Schottky": {
            "is_300": 8.5e-7,       # 0.85 uA
            "eta": 1.05,
            "rs": 0.18,             # 0.18 ohms
            "rsh": 1.2e6,
            "v_range": np.concatenate([np.linspace(-2.0, 0.0, 21), np.linspace(0.01, 0.55, 71)])
        }
    }

    cfg = configs.get(diode_type, configs["1N4007_Si"])

    # Scale Is with temperature using Is(T) = Is_300 * (T/300)^3 * exp(-Eg/(kB*T) + Eg_300/(kB*300))
    mat = "Ge" if "Ge" in diode_type else "Si"
    eg_t = varshni_bandgap(temperature_kelvin, mat)
    eg_300 = varshni_bandgap(300.0, mat)

    vt_t = (K_B / Q) * temperature_kelvin
    vt_300 = (K_B / Q) * 300.0

    temp_factor = (temperature_kelvin / 300.0)**3 * np.exp(-eg_t / vt_t + eg_300 / vt_300)
    is_t = cfg["is_300"] * temp_factor

    v = cfg["v_range"]
    i_true = diode_current_lambertw(v, is_t, cfg["eta"], cfg["rs"], cfg["rsh"], temperature_kelvin)

    # Add proportional relative noise + absolute noise floor
    noise = np.random.normal(0, noise_sigma, size=len(i_true)) * np.abs(i_true) + np.random.normal(0, 1e-11, size=len(i_true))
    i_meas = i_true + noise

    # Savitzky-Golay filtering for denoised baseline
    if len(i_meas) > 11:
        i_filtered = savgol_filter(i_meas, window_length=11, polyorder=3)
    else:
        i_filtered = i_meas.copy()

    return {
        "diode_type": diode_type,
        "temperature_kelvin": temperature_kelvin,
        "voltage": v,
        "current_raw": i_meas,
        "current_filtered": i_filtered,
        "current_ground_truth": i_true,
        "ground_truth_params": {
            "is_sat": is_t,
            "eta": cfg["eta"],
            "rs": cfg["rs"],
            "rsh": cfg["rsh"]
        }
    }


def generate_temperature_series_dataset(
    diode_type: str = "1N4007_Si",
    temperatures_celsius: np.ndarray = np.array([25, 35, 45, 55, 65, 75, 85, 95]),
    base_seed: int = 100
) -> Dict[str, Any]:
    temps_k = temperatures_celsius + 273.15
    is_list = []
    iv_curves = []

    for idx, t_k in enumerate(temps_k):
        ds = generate_diode_iv_dataset(diode_type, temperature_kelvin=t_k,
                                       random_seed=base_seed + idx)
        iv_curves.append(ds)
        # Reverse saturation current measured at V = -1.5 V
        rev_mask = np.isclose(ds["voltage"], -1.5, atol=0.1)
        if np.any(rev_mask):
            is_val = np.abs(ds["current_raw"][rev_mask][0])
        else:
            is_val = np.abs(ds["current_raw"][0])
        is_list.append(is_val)

    return {
        "diode_type": diode_type,
        "temperatures_c": temperatures_celsius,
        "temperatures_k": temps_k,
        "is_measured": np.array(is_list),
        "iv_curves": iv_curves
    }


def generate_four_probe_dataset(random_seed: int = 42) -> Dict[str, np.ndarray]:
    t_c = np.array([30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160])
    t_k = t_c + 273.15

    # Germanium: Eg ~ 0.66 eV
    # In intrinsic regime: rho = rho_0 * exp(Eg / (2 * kB * T))
    eg_ge = 0.665 # eV
    rho_0 = 4.2e-4 # ohm-cm
    vt = (K_B / Q) * t_k

    rho_true = rho_0 * np.exp(eg_ge / (2.0 * vt))
    # Add 2.5% experimental noise
    np.random.seed(random_seed)
    rho_meas = rho_true * (1.0 + np.random.normal(0, 0.025, size=len(t_k)))

    return {
        "material": "Germanium (Ge)",
        "temperature_c": t_c,
        "temperature_k": t_k,
        "resistivity_ohm_cm": rho_meas,
        "true_eg": eg_ge
    }


def generate_optical_uv_vis_dataset(random_seed: int = 123) -> Dict[str, Dict[str, np.ndarray]]:
    np.random.seed(random_seed)

    # 1. GaAs (Direct Bandgap, n=1/2 => (alpha*h*nu)^2 vs h*nu)
    h_nu_gaas = np.linspace(1.20, 1.80, 150) # eV
    eg_gaas = 1.424
    alpha_gaas_true = np.where(
        h_nu_gaas >= eg_gaas,
        (4.5e4 / h_nu_gaas) * np.sqrt(np.maximum(h_nu_gaas - eg_gaas, 0)),
        150.0 + 80.0 * np.exp((h_nu_gaas - eg_gaas) / 0.03) # Urbach tail
    )
    alpha_gaas_meas = alpha_gaas_true * (1.0 + np.random.normal(0, 0.02, size=len(h_nu_gaas)))

    # 2. Silicon (Indirect Bandgap, n=2 => (alpha*h*nu)^0.5 vs h*nu)
    h_nu_si = np.linspace(1.00, 1.50, 150)
    eg_si = 1.12
    alpha_si_true = np.where(
        h_nu_si >= eg_si,
        (1.8e3 / h_nu_si) * (h_nu_si - eg_si)**2,
        40.0 + 20.0 * np.exp((h_nu_si - eg_si) / 0.04)
    )
    alpha_si_meas = alpha_si_true * (1.0 + np.random.normal(0, 0.02, size=len(h_nu_si)))

    return {
        "GaAs_direct": {
            "material": "GaAs",
            "type": "direct_allowed",
            "true_eg": eg_gaas,
            "photon_energy_ev": h_nu_gaas,
            "alpha": alpha_gaas_meas
        },
        "Si_indirect": {
            "material": "Si",
            "type": "indirect_allowed",
            "true_eg": eg_si,
            "photon_energy_ev": h_nu_si,
            "alpha": alpha_si_meas
        }
    }


def generate_led_dataset() -> Dict[str, Any]:
    leds = [
        {"color": "Red",    "lambda_nm": 650.0, "eg_theory": 1.907, "vk": 1.82, "is": 1e-14, "eta": 1.8, "rs": 4.5},
        {"color": "Amber",  "lambda_nm": 590.0, "eg_theory": 2.101, "vk": 2.01, "is": 1e-15, "eta": 1.9, "rs": 5.2},
        {"color": "Green",  "lambda_nm": 525.0, "eg_theory": 2.361, "vk": 2.28, "is": 1e-17, "eta": 2.1, "rs": 8.0},
        {"color": "Blue",   "lambda_nm": 465.0, "eg_theory": 2.666, "vk": 2.58, "is": 1e-19, "eta": 2.3, "rs": 12.0},
        {"color": "UV-GaN", "lambda_nm": 395.0, "eg_theory": 3.138, "vk": 3.05, "is": 1e-22, "eta": 2.5, "rs": 15.0}
    ]

    v_sweep = np.linspace(0.0, 3.8, 150)
    curves = {}

    for led in leds:
        # Generate I-V curve
        i_curve = diode_current_lambertw(v_sweep, led["is"], led["eta"], led["rs"], 1e8, 300.0)
        # Add small measurement noise
        np.random.seed(int(led["lambda_nm"]))
        i_noise = i_curve + np.random.normal(0, 1e-6, size=len(v_sweep))
        curves[led["color"]] = {
            "wavelength_nm": led["lambda_nm"],
            "photon_energy_ev": 1239.84 / led["lambda_nm"],
            "theoretical_eg": led["eg_theory"],
            "knee_voltage": led["vk"],
            "voltage": v_sweep,
            "current": np.maximum(i_noise, 0.0)
        }

    return curves
