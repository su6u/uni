
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from semiphys.data import generate_diode_iv_dataset
from semiphys.extraction.methods import (
    cheung_extraction,
    fit_diode_lambertw_scipy,
    gpu_optimize_diode,
)

DIODES = ["1N4007_Si", "1N34A_Ge", "1N5819_Schottky"]


def _realisation(diode, seed, sigma, window=11):
    ds = generate_diode_iv_dataset(diode, temperature_kelvin=300.0,
                                  noise_sigma=sigma, random_seed=seed)
    v = ds["voltage"]
    i_raw = ds["current_raw"]
    if sigma == 0.0:
        i_filt = i_raw.copy()
    elif len(i_raw) > window + 2:
        i_filt = savgol_filter(i_raw, window_length=window, polyorder=3)
    else:
        i_filt = i_raw.copy()
    gt = ds["ground_truth_params"]
    return v, i_filt, gt


def monte_carlo(n_realisations=200, sigma=0.015, include_torch=False):
    rows = []
    for diode in DIODES:
        for k in range(n_realisations):
            v, i_filt, gt = _realisation(diode, seed=1000 + k, sigma=sigma)

            ch = cheung_extraction(v, i_filt, temperature_kelvin=300.0)
            rows.append(dict(diode=diode, method="Cheung-Cheung", seed=1000 + k,
                             eta=ch["eta"], rs=ch["rs_ohm"],
                             is_a=ch["is_sat_a"], rsh=np.nan,
                             eta_true=gt["eta"], rs_true=gt["rs"],
                             is_true=gt["is_sat"], rsh_true=gt["rsh"]))

            try:
                sp = fit_diode_lambertw_scipy(v, i_filt, temperature_kelvin=300.0)
                rows.append(dict(diode=diode, method="SciPy LambertW", seed=1000 + k,
                                 eta=sp["eta"], rs=sp["rs_ohm"], is_a=sp["is_sat_a"],
                                 rsh=sp["rsh_ohm"],
                                 eta_true=gt["eta"], rs_true=gt["rs"],
                                 is_true=gt["is_sat"], rsh_true=gt["rsh"]))
            except Exception:
                pass

            if include_torch:
                try:
                    to = gpu_optimize_diode(v, i_filt, temperature_kelvin=300.0,
                                            epochs=350, lr=0.04)
                    rows.append(dict(diode=diode, method="PyTorch GradInversion",
                                     seed=1000 + k, eta=to["eta"], rs=to["rs_ohm"],
                                     is_a=to["is_sat_a"], rsh=to["rsh_ohm"],
                                     eta_true=gt["eta"], rs_true=gt["rs"],
                                     is_true=gt["is_sat"], rsh_true=gt["rsh"]))
                except Exception:
                    pass

    df = pd.DataFrame(rows)
    df["eta_pct"] = 100.0 * (df["eta"] - df["eta_true"]) / df["eta_true"]
    df["rs_pct"] = 100.0 * (df["rs"] - df["rs_true"]) / df["rs_true"]
    df["is_log10_err"] = np.log10(df["is_a"]) - np.log10(df["is_true"])
    df["rsh_log10_err"] = np.log10(df["rsh"]) - np.log10(df["rsh_true"])
    return df


def summarise(df):
    out = []
    for (diode, method), g in df.groupby(["diode", "method"]):
        out.append(dict(
            diode=diode, method=method, n=len(g),
            eta_bias=g["eta_pct"].mean(), eta_sd=g["eta_pct"].std(ddof=1),
            rs_bias=g["rs_pct"].mean(), rs_sd=g["rs_pct"].std(ddof=1),
            is_bias_dex=g["is_log10_err"].mean(), is_sd_dex=g["is_log10_err"].std(ddof=1),
            rsh_bias_dex=g["rsh_log10_err"].mean(), rsh_sd_dex=g["rsh_log10_err"].std(ddof=1),
            eta_rmse=np.sqrt((g["eta_pct"] ** 2).mean()),
            rs_rmse=np.sqrt((g["rs_pct"] ** 2).mean()),
        ))
    return pd.DataFrame(out)


def noise_sweep(n_realisations=40, sigmas=(0.0, 0.005, 0.015, 0.03, 0.06)):
    rows = []
    for sigma in sigmas:
        df = monte_carlo(n_realisations=n_realisations, sigma=sigma)
        s = summarise(df)
        s["sigma"] = sigma
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def savgol_sweep(n_realisations=40, windows=(5, 11, 21, 31), sigma=0.015):
    rows = []
    for w in windows:
        acc = []
        for diode in DIODES:
            for k in range(n_realisations):
                v, i_filt, gt = _realisation(diode, seed=1000 + k, sigma=sigma, window=w)
                ch = cheung_extraction(v, i_filt, temperature_kelvin=300.0)
                acc.append(dict(diode=diode, window=w,
                                eta_pct=100 * (ch["eta"] - gt["eta"]) / gt["eta"],
                                rs_pct=100 * (ch["rs_ohm"] - gt["rs"]) / gt["rs"]))
        a = pd.DataFrame(acc)
        for (diode, window), g in a.groupby(["diode", "window"]):
            rows.append(dict(diode=diode, window=window, n=len(g),
                             eta_bias=g["eta_pct"].mean(), eta_sd=g["eta_pct"].std(ddof=1),
                             rs_bias=g["rs_pct"].mean(), rs_sd=g["rs_pct"].std(ddof=1)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    print("Monte Carlo, 200 realisations per device at sigma = 1.5% ...")
    mc = monte_carlo(n_realisations=200, sigma=0.015)
    mc.to_csv("data/processed/monte_carlo_realisations.csv", index=False)
    mc_sum = summarise(mc)
    mc_sum.to_csv("data/processed/monte_carlo_summary.csv", index=False)
    print(mc_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nNoise sweep ...")
    ns = noise_sweep(n_realisations=40)
    ns.to_csv("data/processed/noise_sensitivity_sweep.csv", index=False)
    print(ns[["diode", "method", "sigma", "eta_bias", "eta_sd", "rs_bias", "rs_sd"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nSavitzky-Golay window sweep (Cheung-Cheung) ...")
    sg = savgol_sweep(n_realisations=40)
    sg.to_csv("data/processed/savgol_window_sweep.csv", index=False)
    print(sg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nPyTorch gradient inversion, 20 realisations per device ...")
    to = monte_carlo(n_realisations=20, sigma=0.015, include_torch=True)
    to = to[to["method"] == "PyTorch GradInversion"]
    to_sum = summarise(to)
    to_sum.to_csv("data/processed/monte_carlo_torch_summary.csv", index=False)
    print(to_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
