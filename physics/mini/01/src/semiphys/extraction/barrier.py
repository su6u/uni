
import os
import sys

import numpy as np
import pandas as pd


from semiphys.physics.diode import K_B, Q

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data"
)

RICHARDSON_CM2 = {"1N4007_Si": 3.2, "1N34A_Ge": 1.6, "1N5819_Schottky": 3.2}
AREA_CM2 = 1.0e-4
GAMMA = 2
TEMPERATURE_K = 300.0

DIODE_FILES = {
    "1N4007_Si": "diode_1N4007_Si_300K.csv",
    "1N34A_Ge": "diode_1N34A_Ge_300K.csv",
    "1N5819_Schottky": "diode_1N5819_Schottky_300K.csv",
}

TRUE_RS_OHM = {"1N4007_Si": 0.58, "1N34A_Ge": 1.42, "1N5819_Schottky": 0.18}


def _forward_branch(v, i, i_min=1e-9):
    mask = (v > 0.0) & (i > i_min)
    order = np.argsort(v[mask])
    return v[mask][order], i[mask][order]


def _linregress(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(slope), float(intercept), 1.0 - ss_res / ss_tot


def barrier_from_saturation(is_sat, a_star=3.2, area=AREA_CM2, temperature=TEMPERATURE_K):
    vt = K_B * temperature / Q
    return vt * np.log(area * a_star * temperature ** 2 / is_sat)


def cheung_h_function(v, i, eta, a_star=3.2, area=AREA_CM2, temperature=TEMPERATURE_K):
    vt = K_B * temperature / Q
    return v - eta * vt * np.log(i / (area * a_star * temperature ** 2))


def norde_function(v, i, gamma=GAMMA, a_star=3.2, area=AREA_CM2, temperature=TEMPERATURE_K):
    vt = K_B * temperature / Q
    return v / gamma - vt * np.log(i / (area * a_star * temperature ** 2))


def run():
    benchmarks = pd.read_csv(os.path.join(DATA_DIR, "processed", "diode_parameter_benchmarks.csv"))
    rows = []

    for diode, filename in DIODE_FILES.items():
        raw = pd.read_csv(os.path.join(DATA_DIR, "raw", filename))
        v = raw["voltage_V"].to_numpy(dtype=float)
        i_filt = raw["current_filtered_A"].to_numpy(dtype=float)
        i_true = raw["current_true_A"].to_numpy(dtype=float) if "current_true_A" in raw else None
        a_star = RICHARDSON_CM2[diode]
        vt = K_B * TEMPERATURE_K / Q

        sub = benchmarks[benchmarks["diode"] == diode].set_index("method")
        eta_cheung = float(sub.loc["Cheung-Cheung", "eta"])
        eta_lw = float(sub.loc["SciPy LambertW", "eta"])

        for label, is_sat, eta in [
            ("Cheung-Cheung", float(sub.loc["Cheung-Cheung", "is_sat_A"]), eta_cheung),
            ("SciPy LambertW", float(sub.loc["SciPy LambertW", "is_sat_A"]), eta_lw),
            ("PyTorch GradInversion", float(sub.loc["PyTorch GradInversion", "is_sat_A"]),
             float(sub.loc["PyTorch GradInversion", "eta"])),
        ]:
            rows.append({
                "diode": diode,
                "route": f"Barrier from $I_s$ ({label})",
                "route_key": f"phi_from_Is_{label}",
                "phi_b_ev": float(barrier_from_saturation(is_sat, a_star)),
                "rs_ohm": np.nan,
                "r2": np.nan,
                "gamma": np.nan,
                "v0": np.nan,
            })

        # Cheung H(I) construction on the filtered forward branch.
        v_f, i_f = _forward_branch(v, i_filt)
        h = cheung_h_function(v_f, i_f, eta_cheung, a_star)
        slope, intercept, r2 = _linregress(i_f, h)
        rows.append({
            "diode": diode,
            "route": "Cheung H(I) intercept",
            "route_key": "phi_cheung_H",
            "phi_b_ev": intercept / eta_cheung,
            "rs_ohm": slope,
            "r2": r2,
            "gamma": np.nan,
            "v0": np.nan,
        })

        # Norde minimum on the same branch.
        f = norde_function(v_f, i_f, a_star=a_star)
        k = int(np.argmin(f))
        v0, i0, f0 = float(v_f[k]), float(i_f[k]), float(f[k])
        phi_norde = f0 + v0 / GAMMA - vt
        rs_norde = vt * (GAMMA - eta_cheung) / i0
        rows.append({
            "diode": diode,
            "route": f"Norde F(V) minimum, gamma={GAMMA}",
            "route_key": "phi_norde",
            "phi_b_ev": phi_norde,
            "rs_ohm": rs_norde,
            "r2": np.nan,
            "gamma": GAMMA,
            "v0": v0,
        })

        if i_true is not None:
            v_t, i_t = _forward_branch(v, i_true)
            h_t = cheung_h_function(v_t, i_t, eta_cheung, a_star)
            slope_t, intercept_t, _ = _linregress(i_t, h_t)
            rows.append({
                "diode": diode,
                "route": "Cheung H(I) on the noiseless trace",
                "route_key": "phi_H_noiseless",
                "phi_b_ev": intercept_t / eta_cheung,
                "rs_ohm": slope_t,
                "r2": np.nan,
                "gamma": np.nan,
                "v0": np.nan,
            })

    df = pd.DataFrame(rows)
    df["rs_true_ohm"] = df["diode"].map(TRUE_RS_OHM)
    df["rs_err_pct"] = 100.0 * (df["rs_ohm"] / df["rs_true_ohm"] - 1.0)
    out = os.path.join(DATA_DIR, "processed", "barrier_height_routes.csv")
    df.to_csv(out, index=False)
    cols = ["diode", "route", "phi_b_ev", "rs_ohm", "rs_err_pct", "r2", "v0"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    return df


if __name__ == "__main__":
    run()
