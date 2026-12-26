"""Validation tests for Step 1: core schemas, ISO 9613-1 air absorption (V1), and point source."""

from __future__ import annotations

import numpy as np
import pytest

from src.config.defaults import ISO9613_REF_PRESSURE_PA, STANDARD_OCTAVE_BANDS_HZ
from src.core import (
    AtmosphereConfig,
    InvalidPhysicsInputError,
    PhysicsValidityWarning,
    SourceConfig,
)
from src.source import (
    PointSoundSource,
    attenuation_coefficient_db_per_m,
    energetic_sum_db,
    integrate_path_absorption_db,
    molar_concentration_water_vapour,
    relaxation_frequency_nitrogen,
    relaxation_frequency_oxygen,
    saturation_pressure_ratio,
    spherical_spreading_loss_db,
)


class TestISO9613AirAbsorptionV1:
    """Benchmark V1 against ISO 9613-1:1993 Table 1 and ricemath/phonometry reference values."""

    def test_exact_reference_primitives_at_20c_50rh(self) -> None:
        # Reference values verified against ricemath-outdoor-sound (60-digit mpmath oracle)
        assert saturation_pressure_ratio(293.15) == pytest.approx(
            0.023060749597593348, rel=1e-12
        )
        assert molar_concentration_water_vapour(50.0, 293.15, 101_325.0) == pytest.approx(
            1.1530374798796674, rel=1e-12
        )
        assert relaxation_frequency_oxygen(1.0, 101_325.0) == pytest.approx(
            29648.730409777138, rel=1e-12
        )
        assert relaxation_frequency_nitrogen(1.0, 293.15, 101_325.0) == pytest.approx(
            289.0, rel=1e-12
        )
        alpha = attenuation_coefficient_db_per_m(1000.0, 20.0, 50.0, 101_325.0)
        assert alpha == pytest.approx(0.004664731873821476, rel=1e-10)

    def test_iso9613_table1_cells(self) -> None:
        # ISO 9613-1 Table 1(g): 10 °C, 70 % RH, 1000 Hz -> 3.66 dB/km
        alpha_10c_70rh_km = attenuation_coefficient_db_per_m(
            1000.0, temperature_c=10.0, relative_humidity_pct=70.0, exact_midband=True
        ) * 1000.0
        assert alpha_10c_70rh_km == pytest.approx(3.66, rel=4e-3)

        # Reference octave vector at 20 °C, 50 % RH (phonometry docs) [dB/km]
        alpha_oct_km = attenuation_coefficient_db_per_m(
            list(STANDARD_OCTAVE_BANDS_HZ), temperature_c=20.0, relative_humidity_pct=50.0
        ) * 1000.0
        expected_km = np.array([0.12, 0.44, 1.31, 2.73, 4.66, 9.89, 29.67, 105.29])
        np.testing.assert_allclose(np.round(alpha_oct_km, 2), expected_km, atol=0.02)

    def test_debye_no_overflow_at_extreme_frequency(self) -> None:
        with pytest.warns(PhysicsValidityWarning):
            val = attenuation_coefficient_db_per_m(1e8, temperature_c=20.0, relative_humidity_pct=50.0)
        assert np.isfinite(val) and val > 0.0

    def test_validity_warning_and_input_errors(self) -> None:
        with pytest.warns(PhysicsValidityWarning):
            attenuation_coefficient_db_per_m(1000.0, temperature_c=60.0, relative_humidity_pct=50.0)
        with pytest.raises(InvalidPhysicsInputError):
            attenuation_coefficient_db_per_m(1000.0, temperature_c=20.0, relative_humidity_pct=120.0)
        with pytest.raises(InvalidPhysicsInputError):
            attenuation_coefficient_db_per_m(-50.0)

    def test_path_integration_matches_homogeneous_exact(self) -> None:
        freqs = np.array([250.0, 1000.0, 4000.0])
        seg_len = np.full(10, 50.0)  # 500 m total
        seg_t = np.full(10, 15.0)
        seg_rh = np.full(10, 70.0)
        seg_p = np.full(10, ISO9613_REF_PRESSURE_PA)

        integrated = integrate_path_absorption_db(freqs, seg_len, seg_t, seg_rh, seg_p)
        direct = attenuation_coefficient_db_per_m(freqs, 15.0, 70.0, ISO9613_REF_PRESSURE_PA) * 500.0
        np.testing.assert_allclose(integrated, direct, rtol=1e-12)


class TestPointSoundSource:
    def test_point_source_level_matches_ricemath(self) -> None:
        # ricemath README: point_source_level(100.0, 1.0, 50.0) == 55.028501273058666 dB
        cfg = SourceConfig(
            position_xyz=(0.0, 0.0, 2.0),
            sound_power_level_db=100.0,
            frequencies_hz=np.array([1000.0]),
            directivity_factor=1.0,
        )
        src = PointSoundSource(cfg)
        spl = src.free_field_spl_db(50.0)
        assert spl[0] == pytest.approx(55.028501273058666, rel=1e-12)

    def test_six_db_drop_per_distance_doubling(self) -> None:
        loss_10 = spherical_spreading_loss_db(10.0)
        loss_20 = spherical_spreading_loss_db(20.0)
        assert (loss_20 - loss_10) == pytest.approx(20.0 * np.log10(2.0), rel=1e-12)

    def test_receiver_spl_and_energetic_sum(self) -> None:
        cfg = SourceConfig(
            position_xyz=(0.0, 0.0, 5.0),
            sound_power_level_db=np.array([90.0, 90.0]),
            frequencies_hz=np.array([500.0, 2000.0]),
        )
        atm = AtmosphereConfig(ground_temp_c=20.0, relative_humidity_pct=50.0)
        src = PointSoundSource(cfg)

        # Receiver 100 m away horizontally at same height (z = 5 m)
        spl = src.receiver_spl_db((100.0, 0.0, 5.0), atmosphere=atm)
        assert spl[1] < spl[0]  # Higher frequency loses more energy to air absorption
        assert energetic_sum_db([60.0, 60.0]) == pytest.approx(60.0 + 10.0 * np.log10(2.0), rel=1e-12)

    def test_immutability_and_invalid_schemas(self) -> None:
        cfg = SourceConfig(
            position_xyz=(0.0, 0.0, 1.0),
            sound_power_level_db=95.0,
            frequencies_hz=np.array([100.0, 500.0]),
        )
        with pytest.raises(ValueError):
            cfg.frequencies_hz[0] = 999.0  # Read-only array protection

        with pytest.raises(InvalidPhysicsInputError):
            SourceConfig(
                position_xyz=(0.0, 0.0, -1.0),
                sound_power_level_db=95.0,
                frequencies_hz=np.array([100.0]),
            )
