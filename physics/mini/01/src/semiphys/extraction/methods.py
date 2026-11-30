
import numpy as np
from scipy.optimize import curve_fit
from scipy import stats
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from semiphys.physics.diode import diode_current_lambertw, pytorch_diode_current, thermal_voltage, K_B, Q


def cheung_extraction(
    voltage: np.ndarray,
    current: np.ndarray,
    temperature_kelvin: float = 300.0,
    current_threshold_min: float = 1e-5
) -> Dict[str, Any]:
    v = np.asarray(voltage, dtype=np.float64)
    i_arr = np.asarray(current, dtype=np.float64)
    vt = (K_B / Q) * temperature_kelvin

    # Filter forward bias data where I > current_threshold_min
    mask = (i_arr > current_threshold_min) & (v > 0)
    v_filt = v[mask]
    i_filt = i_arr[mask]

    if len(v_filt) < 5:
        raise ValueError("Insufficient data points in forward linear/series region for Cheung extraction.")

    ln_i = np.log(i_filt)

    # Numerical differentiation: dV / d(ln I)
    dv_dlni = np.gradient(v_filt, ln_i)

    # Linear regression on dV/d(ln I) vs I
    slope1, intercept1, r1, p1, stderr1 = stats.linregress(i_filt, dv_dlni)

    rs_extracted = max(0.0, float(slope1))
    eta_extracted = float(intercept1 / vt)

    # Secondary function H(I)
    h_i = v_filt - eta_extracted * vt * ln_i
    slope2, intercept2, r2, p2, stderr2 = stats.linregress(i_filt, h_i)

    # Is extraction from intercept2: intercept2 = - eta * vt * ln(Is) => ln(Is) = -intercept2 / (eta * vt)
    # Wait: V = eta*Vt*ln(I/Is) + I*Rs => V - eta*Vt*ln(I) = -eta*Vt*ln(Is) + I*Rs
    # So Intercept = - eta * Vt * ln(Is) => ln(Is) = - intercept / (eta * Vt)
    is_extracted = float(np.exp(-intercept2 / (eta_extracted * vt)))

    return {
        "eta": eta_extracted,
        "rs_ohm": rs_extracted,
        "is_sat_a": is_extracted,
        "r_squared_dv_dlni": r1**2,
        "r_squared_hi": r2**2,
        "i_filtered": i_filt,
        "dv_dlni": dv_dlni,
        "h_i": h_i,
        "intercept1": intercept1,
        "slope1": slope1,
        "intercept2": intercept2,
        "slope2": slope2
    }


def fit_diode_lambertw_scipy(
    voltage: np.ndarray,
    current: np.ndarray,
    temperature_kelvin: float = 300.0,
    p0: Tuple[float, float, float, float] = (1e-9, 1.2, 1.0, 1e7)
) -> Dict[str, Any]:
    v = np.asarray(voltage, dtype=np.float64)
    i_meas = np.asarray(current, dtype=np.float64)

    # Wrapper function for curve_fit
    def model_fn(v_eval, log10_is, eta, log10_rs, log10_rsh):
        is_val = 10.0**log10_is
        rs_val = 10.0**log10_rs
        rsh_val = 10.0**log10_rsh
        return diode_current_lambertw(v_eval, is_val, eta, rs_val, rsh_val, temperature_kelvin)

    init_p = [np.log10(p0[0]), p0[1], np.log10(p0[2]), np.log10(p0[3])]
    bounds = (
        [-15.0, 0.9, -3.0, 3.0],   # lower: Is=1e-15, eta=0.9, Rs=1e-3, Rsh=1e3
        [-4.0, 3.0, 3.0, 11.0]     # upper: Is=1e-4, eta=3.0, Rs=1e3, Rsh=1e11
    )

    popt, pcov = curve_fit(
        model_fn, v, i_meas,
        p0=init_p,
        bounds=bounds,
        maxfev=5000
    )

    perr = np.sqrt(np.diag(pcov))

    is_fit = 10.0**popt[0]
    eta_fit = popt[1]
    rs_fit = 10.0**popt[2]
    rsh_fit = 10.0**popt[3]

    i_pred = diode_current_lambertw(v, is_fit, eta_fit, rs_fit, rsh_fit, temperature_kelvin)
    residuals = i_meas - i_pred
    rmse = np.sqrt(np.mean(residuals**2))

    return {
        "is_sat_a": is_fit,
        "eta": eta_fit,
        "rs_ohm": rs_fit,
        "rsh_ohm": rsh_fit,
        "is_err": perr[0],
        "eta_err": perr[1],
        "rs_err": perr[2],
        "rsh_err": perr[3],
        "rmse": rmse,
        "i_pred": i_pred,
        "residuals": residuals
    }


class DifferentiableDiodeSolver(nn.Module):
    def __init__(
        self,
        init_is: float = 1e-9,
        init_eta: float = 1.2,
        init_rs: float = 1.0,
        init_rsh: float = 1e7,
        temperature_kelvin: float = 300.0
    ):
        super().__init__()
        # Parameterize in log-space for unconditional numerical stability and positive bounds
        self.log_is = nn.Parameter(torch.tensor([np.log10(init_is)], dtype=torch.float64))
        self.eta_raw = nn.Parameter(torch.tensor([init_eta], dtype=torch.float64))
        self.log_rs = nn.Parameter(torch.tensor([np.log10(init_rs)], dtype=torch.float64))
        self.log_rsh = nn.Parameter(torch.tensor([np.log10(init_rsh)], dtype=torch.float64))
        self.T = temperature_kelvin

    def get_physical_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_sat = 10.0 ** self.log_is
        eta = torch.clamp(self.eta_raw, min=0.9, max=3.0)
        rs = 10.0 ** self.log_rs
        rsh = 10.0 ** self.log_rsh
        return is_sat, eta, rs, rsh

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        is_sat, eta, rs, rsh = self.get_physical_params()
        return pytorch_diode_current(v, is_sat, eta, rs, rsh, self.T)


def gpu_optimize_diode(
    voltage: np.ndarray,
    current: np.ndarray,
    temperature_kelvin: float = 300.0,
    epochs: int = 400,
    lr: float = 0.05,
    device: str = "cpu"
) -> Dict[str, Any]:
    device_obj = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")

    v_tensor = torch.tensor(voltage, dtype=torch.float64, device=device_obj)
    i_tensor = torch.tensor(current, dtype=torch.float64, device=device_obj)

    model = DifferentiableDiodeSolver(temperature_kelvin=temperature_kelvin).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    loss_history = []
    i_max = torch.max(torch.abs(i_tensor)) + 1e-12

    for epoch in range(epochs):
        optimizer.zero_grad()
        i_pred = model(v_tensor)

        # Hybrid Multi-Objective Loss
        # 1. Log-domain loss for low-current exponential fidelity
        pos_mask = (i_tensor > 1e-12) & (i_pred > 1e-12)
        if torch.any(pos_mask):
            log_loss = torch.mean((torch.log10(i_pred[pos_mask]) - torch.log10(i_tensor[pos_mask])) ** 2)
        else:
            log_loss = torch.tensor(0.0, device=device_obj)

        # 2. Normalized linear domain loss for high-current series resistance fidelity
        lin_loss = torch.mean(((i_pred - i_tensor) / i_max) ** 2)

        total_loss = log_loss + 10.0 * lin_loss
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

    is_opt, eta_opt, rs_opt, rsh_opt = model.get_physical_params()
    i_pred_np = model(v_tensor).detach().cpu().numpy()

    return {
        "is_sat_a": float(is_opt.item()),
        "eta": float(eta_opt.item()),
        "rs_ohm": float(rs_opt.item()),
        "rsh_ohm": float(rsh_opt.item()),
        "final_loss": loss_history[-1],
        "loss_history": loss_history,
        "i_pred": i_pred_np
    }
