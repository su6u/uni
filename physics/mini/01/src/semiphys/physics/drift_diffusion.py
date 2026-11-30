
import numpy as np
import torch
from typing import Dict, Any
from .bandgap import K_B, Q
from .diode import thermal_voltage

EPS_0 = 8.8541878128e-12 # F/m
EPS_SI = 11.7 * EPS_0    # F/m for Silicon


def bernoulli(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    res = np.empty_like(x_arr)
    small = np.abs(x_arr) < 1e-4
    res[small] = 1.0 - 0.5 * x_arr[small] + (x_arr[small]**2) / 12.0 - (x_arr[small]**4) / 720.0
    res[~small] = x_arr[~small] / (np.expm1(x_arr[~small]) + 1e-30)
    return res


class DriftDiffusion1D:
    def __init__(
        self,
        length_um: float = 4.0,
        n_grid: int = 300,
        na_cm3: float = 1.0e17,
        nd_cm3: float = 1.0e16,
        temperature_kelvin: float = 300.0,
        ni_cm3: float = 1.5e10
    ):
        self.L_um = length_um
        self.L_m = length_um * 1e-6
        self.N = n_grid
        self.x_m = np.linspace(0, self.L_m, self.N)
        self.x_um = self.x_m * 1e6
        self.x_mid = self.L_m / 2.0 # metallurgical junction at center

        self.Na = na_cm3 * 1e6 # m^-3
        self.Nd = nd_cm3 * 1e6 # m^-3
        self.ni = ni_cm3 * 1e6 # m^-3
        self.T = temperature_kelvin
        self.vt = (K_B / Q) * temperature_kelvin # ~0.02586 V

        # Built-in potential V_bi
        self.v_bi = float(self.vt * np.log((self.Na * self.Nd) / (self.ni**2)))

        # Depletion approximation calculation
        # W = sqrt((2 * eps / q) * V_bi * (1/Na + 1/Nd))
        coeff = (2.0 * EPS_SI / Q) * self.v_bi * (1.0 / self.Na + 1.0 / self.Nd)
        self.W = float(np.sqrt(coeff)) # meters
        self.x_p = float(self.W * (self.Nd / (self.Na + self.Nd)))
        self.x_n = float(self.W * (self.Na / (self.Na + self.Nd)))

        # Peak electric field at junction
        self.e_max = float(Q * self.Na * self.x_p / EPS_SI) # V/m

    def solve_equilibrium(self) -> Dict[str, np.ndarray]:
        x_rel = self.x_m - self.x_mid # 0 at metallurgical junction

        psi = np.zeros(self.N)
        e_field = np.zeros(self.N)

        for i, xr in enumerate(x_rel):
            if xr < -self.x_p:
                # Neutral p-region
                psi[i] = 0.0
                e_field[i] = 0.0
            elif xr <= 0.0:
                # p-side space charge region
                psi[i] = (Q * self.Na / (2.0 * EPS_SI)) * (xr + self.x_p)**2
                e_field[i] = - (Q * self.Na / EPS_SI) * (xr + self.x_p)
            elif xr <= self.x_n:
                # n-side space charge region
                psi[i] = self.v_bi - (Q * self.Nd / (2.0 * EPS_SI)) * (self.x_n - xr)**2
                e_field[i] = - (Q * self.Nd / EPS_SI) * (self.x_n - xr)
            else:
                # Neutral n-region
                psi[i] = self.v_bi
                e_field[i] = 0.0

        # Smooth Debye tails using Boltzmann exponential statistics
        # Normalized so p = Na on p-neutral, n = Nd on n-neutral
        p_density = (self.Na * 1e-6) * np.exp(np.clip(-psi / self.vt, -40.0, 0.0))
        n_density = (self.Nd * 1e-6) * np.exp(np.clip((psi - self.v_bi) / self.vt, -40.0, 0.0))

        # Enforce physical minority carrier floors (ni^2 / doping)
        p_min = (self.ni * 1e-6)**2 / (self.Nd * 1e-6)
        n_min = (self.ni * 1e-6)**2 / (self.Na * 1e-6)
        p_density = np.maximum(p_density, p_min)
        n_density = np.maximum(n_density, n_min)

        return {
            "x_um": self.x_um,
            "potential_v": psi,
            "electric_field_v_m": e_field,
            "electric_field_kv_cm": np.abs(e_field) * 1e-5,
            "hole_density_cm3": p_density,
            "electron_density_cm3": n_density,
            "v_bi": self.v_bi,
            "w_depletion_um": self.W * 1e6,
            "e_max_kv_cm": self.e_max * 1e-5
        }
