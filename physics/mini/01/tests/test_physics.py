
import numpy as np
import pytest
from semiphys.physics import (
    thermal_voltage,
    ideal_shockley,
    diode_current_lambertw,
    varshni_bandgap,
    tauc_analysis,
    effective_density_of_states,
    intrinsic_carrier_concentration,
)


def test_thermal_voltage():
    vt_300 = thermal_voltage(300.0)
    assert np.isclose(vt_300, 0.02585, atol=1e-4)


def test_varshni_bandgap_silicon():
    eg_300 = varshni_bandgap(300.0, material="Si")
    assert 1.11 < eg_300 < 1.14


def test_varshni_bandgap_germanium():
    eg_300 = varshni_bandgap(300.0, material="Ge")
    assert 0.65 < eg_300 < 0.68


def test_ideal_shockley_forward():
    v = np.array([0.0, 0.5, 0.6, 0.7])
    is_sat = 1e-9
    eta = 1.0
    i = ideal_shockley(v, is_sat=is_sat, eta=eta, temperature_kelvin=300.0)
    assert i[0] == 0.0
    assert np.all(np.diff(i) > 0)


def test_diode_current_lambertw():
    v = np.linspace(0.1, 0.8, 10)
    is_sat = 1e-9
    eta = 1.2
    rs = 0.5
    rsh = 1e6
    i = diode_current_lambertw(v, is_sat=is_sat, eta=eta, rs=rs, rsh=rsh, temperature_kelvin=300.0)
    assert len(i) == 10
    assert np.all(np.diff(i) > 0)


def test_tauc_analysis_direct():
    h_nu = np.linspace(1.2, 2.0, 50)
    eg_true = 1.42
    alpha = np.where(h_nu > eg_true, np.sqrt(np.maximum(0, h_nu - eg_true)), 0.0)
    res = tauc_analysis(h_nu, alpha, transition_type="direct_allowed", fit_range=(1.45, 1.9))
    assert np.isclose(res["Eg_ev"], eg_true, atol=0.05)
