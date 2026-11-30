
from semiphys.data import (
    generate_diode_iv_dataset,
    generate_temperature_series_dataset,
    generate_four_probe_dataset,
    generate_optical_uv_vis_dataset,
    generate_led_dataset,
)


def test_diode_iv_generation():
    for name in ["1N4007_Si", "1N34A_Ge", "1N5819_Schottky"]:
        ds = generate_diode_iv_dataset(name)
        assert "voltage" in ds
        assert "current_raw" in ds
        assert len(ds["voltage"]) > 50


def test_four_probe_dataset():
    ds = generate_four_probe_dataset()
    assert "temperature_k" in ds
    assert "resistivity_ohm_cm" in ds
    assert len(ds["temperature_k"]) > 10


def test_optical_dataset():
    ds = generate_optical_uv_vis_dataset()
    assert "GaAs_direct" in ds
    assert "Si_indirect" in ds
    assert "photon_energy_ev" in ds["GaAs_direct"]
