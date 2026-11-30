
from semiphys.data import generate_diode_iv_dataset
from semiphys.extraction import cheung_extraction, fit_diode_lambertw_scipy


def test_cheung_extraction():
    ds = generate_diode_iv_dataset("1N4007_Si", temperature_kelvin=300.0, noise_sigma=0.0)
    res = cheung_extraction(ds["voltage"], ds["current_filtered"], temperature_kelvin=300.0)
    assert 1.0 < res["eta"] < 2.0
    assert 0.1 < res["rs_ohm"] < 2.0
    assert 1e-11 < res["is_sat_a"] < 1e-7


def test_fit_diode_lambertw_scipy():
    ds = generate_diode_iv_dataset("1N4007_Si", temperature_kelvin=300.0, noise_sigma=0.0)
    res = fit_diode_lambertw_scipy(ds["voltage"], ds["current_filtered"], temperature_kelvin=300.0)
    assert 1.0 < res["eta"] < 2.0
    assert 0.1 < res["rs_ohm"] < 2.0
    assert res["rmse"] < 1e-2
