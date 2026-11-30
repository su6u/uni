
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import sys


from semiphys.physics.diode import K_B, Q, diode_current_lambertw, diode_voltage_explicit

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "data" / "processed" / "diode_parameter_benchmarks.csv"
OUTFILE = ROOT / "data" / "processed" / "circuit_impact_of_estimator_error.csv"

TEMPERATURE_K = 300.0

# Ground truth used by the dataset generator (src/data_loader.py).
GROUND_TRUTH = {
    "1N4007_Si": {"is_sat": 1.2e-9, "eta": 1.45, "rs": 0.58, "rsh": 2.5e7},
    "1N34A_Ge": {"is_sat": 2.4e-6, "eta": 1.15, "rs": 1.42, "rsh": 4.5e5},
    "1N5819_Schottky": {"is_sat": 8.5e-7, "eta": 1.05, "rs": 0.18, "rsh": 1.2e6},
}

METHOD_LABEL = {
    "Cheung-Cheung": "Cheung",
    "SciPy LambertW": "LambertW-LSQ",
    "PyTorch GradInversion": "GradInversion",
}

OPERATING_CURRENTS_A = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])

# Highest forward current actually sampled by the generating sweep, so that any
# evaluation above it is labelled an extrapolation rather than an interpolation.
SAMPLED_MAX_CURRENT_A = {}


def thermal_voltage(temperature_kelvin: float = TEMPERATURE_K) -> float:
    return (K_B / Q) * temperature_kelvin


def load_fits() -> dict[str, dict[str, dict[str, float]]]:
    fits: dict[str, dict[str, dict[str, float]]] = {d: {} for d in GROUND_TRUTH}
    with BENCHMARKS.open() as handle:
        for row in csv.DictReader(handle):
            device = row["diode"]
            method = METHOD_LABEL.get(row["method"])
            if method is None:
                continue
            fits[device][method] = {
                "is_sat": float(row["is_sat_A"]),
                "eta": float(row["eta"]),
                "rs": float(row["rs_ohm"]),
                "rsh": float(row.get("rsh_ohm") or "nan"),
            }
    return fits


def sampled_max_currents() -> dict[str, float]:
    out: dict[str, float] = {}
    for device in GROUND_TRUTH:
        path = ROOT / "data" / "raw" / f"diode_{device}_300K.csv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        key = "current_true_A"
        peak = max(float(r[key]) for r in rows if float(r[key]) > 0.0)
        out[device] = peak
    return out


def voltage_parts(params: dict[str, float], current: np.ndarray, vt: float) -> tuple:
    log_term = params["eta"] * vt * np.log1p(current / params["is_sat"])
    ohmic_term = current * params["rs"]
    return log_term, ohmic_term


def discrepancy_parts(
    fit: dict[str, float], truth: dict[str, float], current: np.ndarray, vt: float
) -> tuple:
    eta_t, is_t, rs_t = truth["eta"], truth["is_sat"], truth["rs"]
    eta_f, is_f, rs_f = fit["eta"], fit["is_sat"], fit["rs"]

    d_eta = (eta_f - eta_t) * vt * np.log1p(current / is_t)
    d_is = eta_f * vt * (np.log1p(current / is_f) - np.log1p(current / is_t))
    d_rs = current * (rs_f - rs_t)
    return d_eta, d_is, d_rs


def verify_ground_truth(fits: dict) -> None:
    for device, truth in GROUND_TRUTH.items():
        path = ROOT / "data" / "raw" / f"diode_{device}_300K.csv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        v = np.array([float(r["voltage_V"]) for r in rows])
        i_true = np.array([float(r["current_true_A"]) for r in rows])
        i_model = diode_current_lambertw(
            v, truth["is_sat"], truth["eta"], truth["rs"], truth["rsh"], TEMPERATURE_K
        )
        pos = i_true > 1e-8
        rel = np.max(np.abs(i_model[pos] - i_true[pos]) / i_true[pos])
        if rel > 1e-9:
            raise AssertionError(
                f"ground truth for {device} reproduces the sweep to {rel:.3e} relative error"
            )
        print(f"  {device}: ground truth reproduces noiseless sweep (max rel dev {rel:.2e})")


def run() -> list[dict]:
    vt = thermal_voltage()
    fits = load_fits()
    verify_ground_truth(fits)
    peaks = sampled_max_currents()
    print(f"  sampled forward current peaks (A): "
          + ", ".join(f"{k} {v:.3f}" for k, v in peaks.items()))

    records: list[dict] = []
    for device, truth in GROUND_TRUTH.items():
        v_true = diode_voltage_explicit(
            OPERATING_CURRENTS_A, truth["is_sat"], truth["eta"], truth["rs"], TEMPERATURE_K
        )
        p_true = v_true * OPERATING_CURRENTS_A
        for method in ("Cheung", "LambertW-LSQ", "GradInversion"):
            fit = fits[device][method]
            v_fit = diode_voltage_explicit(
                OPERATING_CURRENTS_A, fit["is_sat"], fit["eta"], fit["rs"], TEMPERATURE_K
            )
            d_eta, d_is, d_rs = discrepancy_parts(fit, truth, OPERATING_CURRENTS_A, vt)
            for idx, i_op in enumerate(OPERATING_CURRENTS_A):
                dv = v_fit[idx] - v_true[idx]
                records.append(
                    {
                        "diode": device,
                        "method": method,
                        "operating_current_A": i_op,
                        "v_forward_truth_V": v_true[idx],
                        "v_forward_fit_V": v_fit[idx],
                        "delta_v_mV": dv * 1e3,
                        "delta_v_ideality_mV": d_eta[idx] * 1e3,
                        "delta_v_saturation_mV": d_is[idx] * 1e3,
                        "delta_v_series_mV": d_rs[idx] * 1e3,
                        "delta_power_mW": (v_fit[idx] * i_op - p_true[idx]) * 1e3,
                        "is_extrapolation": int(i_op > peaks[device]),
                    }
                )

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTFILE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"  wrote {len(records)} rows to {OUTFILE.relative_to(ROOT)}")
    return records


def report(records: list[dict]) -> None:
    for device in GROUND_TRUTH:
        print(f"\n=== {device} ===")
        subset = [r for r in records if r["diode"] == device]
        for method in ("Cheung", "LambertW-LSQ", "GradInversion"):
            rows = [r for r in subset if r["method"] == method]
            head = "  {:<15}".format(method)
            cells = []
            for r in rows:
                tag = "*" if r["is_extrapolation"] else ""
                cells.append(f"{r['operating_current_A']:>8.0e}{tag}: "
                             f"{r['delta_v_mV']:+7.1f} mV "
                             f"({r['delta_v_ideality_mV']:+6.1f}/{r['delta_v_saturation_mV']:+6.1f}/{r['delta_v_series_mV']:+6.1f}) "
                             f"{r['delta_power_mW']:+8.1f} mW")
            print(head + " | ".join(cells[:4]))
            print(" " * 18 + " | ".join(cells[4:]))


if __name__ == "__main__":
    report(run())
