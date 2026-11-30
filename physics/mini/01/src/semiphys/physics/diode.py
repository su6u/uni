
import numpy as np
from scipy.special import lambertw
from typing import Union, Tuple, Optional
import torch

K_B = 1.380649e-23
Q = 1.602176634e-19


def thermal_voltage(temperature_kelvin: Union[float, np.ndarray, torch.Tensor]) -> Union[float, np.ndarray, torch.Tensor]:
    if isinstance(temperature_kelvin, torch.Tensor):
        return (K_B / Q) * temperature_kelvin
    return (K_B / Q) * np.asarray(temperature_kelvin, dtype=np.float64)


def ideal_shockley(
    voltage: np.ndarray,
    is_sat: float,
    eta: float,
    temperature_kelvin: float = 300.0
) -> np.ndarray:
    vt = (K_B / Q) * temperature_kelvin
    v = np.asarray(voltage, dtype=np.float64)
    # Clip exponent to prevent overflow in floating point
    arg = np.clip(v / (eta * vt), -100.0, 100.0)
    return is_sat * (np.exp(arg) - 1.0)


def diode_current_lambertw(
    voltage: np.ndarray,
    is_sat: float,
    eta: float,
    rs: float,
    rsh: float = 1e8,
    temperature_kelvin: float = 300.0
) -> np.ndarray:
    vt = (K_B / Q) * temperature_kelvin
    v = np.asarray(voltage, dtype=np.float64)

    # Edge case: If Rs is zero, reduces to explicit form
    if rs <= 1e-12:
        arg = np.clip(v / (eta * vt), -100.0, 100.0)
        return is_sat * (np.exp(arg) - 1.0) + (v / rsh)

    # Handle very high Rsh (ideal shunt limit)
    if rsh > 1e11:
        # z = (Is * Rs / (eta * Vt)) * exp((V + Is * Rs) / (eta * Vt))
        exponent = (v + is_sat * rs) / (eta * vt)
        exponent_clipped = np.clip(exponent, -100.0, 80.0)
        z = (is_sat * rs / (eta * vt)) * np.exp(exponent_clipped)
        w = np.real(lambertw(z))
        return (eta * vt / rs) * w - is_sat

    # General case with both Rs and Rsh
    theta = rsh / (rs + rsh)
    factor = (theta * rs * is_sat) / (eta * vt)
    exponent = (theta * (v + is_sat * rs)) / (eta * vt)
    exponent_clipped = np.clip(exponent, -100.0, 80.0)

    z = factor * np.exp(exponent_clipped)
    w = np.real(lambertw(z))

    i_val = (eta * vt / rs) * w - (is_sat * theta) + (theta * v / rsh)
    return i_val


def diode_voltage_explicit(
    current: np.ndarray,
    is_sat: float,
    eta: float,
    rs: float,
    temperature_kelvin: float = 300.0
) -> np.ndarray:
    vt = (K_B / Q) * temperature_kelvin
    i_arr = np.asarray(current, dtype=np.float64)
    # Forward current must be > -Is
    ratio = np.maximum(i_arr / is_sat + 1.0, 1e-15)
    return eta * vt * np.log(ratio) + i_arr * rs


def dynamic_resistance(
    voltage: np.ndarray,
    current: np.ndarray
) -> np.ndarray:
    di_dv = np.gradient(current, voltage)
    # Prevent division by zero
    di_dv_safe = np.where(np.abs(di_dv) < 1e-15, 1e-15, di_dv)
    return 1.0 / di_dv_safe


# Vectorized PyTorch Implementation for GPU Acceleration

def pytorch_diode_current(
    v: torch.Tensor,
    is_sat: torch.Tensor,
    eta: torch.Tensor,
    rs: torch.Tensor,
    rsh: torch.Tensor,
    temperature_kelvin: float = 300.0,
    halley_iterations: int = 5
) -> torch.Tensor:
    vt = (K_B / Q) * temperature_kelvin
    theta = rsh / (rs + rsh)
    factor = (theta * rs * is_sat) / (eta * vt)
    exponent = (theta * (v + is_sat * rs)) / (eta * vt)
    exponent = torch.clamp(exponent, -50.0, 50.0)

    z = factor * torch.exp(exponent)

    # Initial approximation for Lambert W_0(z)
    # For small z: W(z) ~ z - z^2
    # For large z: W(z) ~ ln(z) - ln(ln(z))
    log_z = torch.log(torch.clamp(z, min=1e-12))
    w = torch.where(z < 1.0, z * (1.0 - z), log_z - torch.log(torch.clamp(log_z, min=1e-6)))

    # Halley's Iteration: w_{n+1} = w_n - [f / (f' - f * f'' / (2 * f'))]
    # where f(w) = w * e^w - z
    # f' = e^w * (w + 1)
    # f'' = e^w * (w + 2)
    for _ in range(halley_iterations):
        ew = torch.exp(torch.clamp(w, -50.0, 50.0))
        w_ew = w * ew
        f = w_ew - z
        f_prime = ew * (w + 1.0)
        f_double_prime = ew * (w + 2.0)
        denom = f_prime - (f * f_double_prime) / (2.0 * f_prime + 1e-12)
        step = f / (denom + 1e-12)
        w = w - step

    i_val = (eta * vt / rs) * w - (is_sat * theta) + (theta * v / rsh)
    return i_val
