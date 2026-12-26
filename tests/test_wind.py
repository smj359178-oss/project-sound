"""Validation tests for Step 2: wind profiles, direction conventions, atmosphere & analytical derivatives."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config.defaults import ISA_SEA_LEVEL_TEMP_K, ISO9613_REF_PRESSURE_PA, VON_KARMAN_K
from src.core import AtmosphereConfig, InvalidPhysicsInputError, PhysicsValidityWarning, WindConfig
from src.wind import (
    StratifiedAtmosphere,
    WindProfile,
    from_harmonoise_class,
    from_wilson_regime,
    wind_direction_unit_vector,
    wind_to_azimuth_deg,
)


class TestWindDirectionConventions:
    def test_meteo_from_conventions_match_gharbi_and_defrance(self) -> None:
        # 270 deg (West wind) blows toward +x (Gharbi 2026 Sec. 3.2; Baumann 2026 Sec. 3.1)
        assert wind_direction_unit_vector(270.0, "from_meteo") == pytest.approx((1.0, 0.0))
        assert wind_to_azimuth_deg(270.0, "from_meteo") == pytest.approx(0.0)
        # 0 deg (North wind) blows toward -y
        assert wind_direction_unit_vector(0.0, "from_meteo") == pytest.approx((0.0, -1.0))
        # 90 deg (East wind) blows toward -x
        assert wind_direction_unit_vector(90.0, "from_meteo") == pytest.approx((-1.0, 0.0))
        # 180 deg (South wind) blows toward +y
        assert wind_direction_unit_vector(180.0, "from_meteo") == pytest.approx((0.0, 1.0))

    def test_projection_downwind_upwind_crosswind(self) -> None:
        wp = WindProfile(
            WindConfig(
                profile_type="constant",
                speed_ref_m_s=10.0,
                direction_deg=270.0,
                direction_convention="from_meteo",  # blows toward +x (azimuth 0 deg)
            )
        )
        assert wp.component_along_azimuth_m_s(5.0, 0.0) == pytest.approx(10.0)
        assert wp.component_along_azimuth_m_s(5.0, 180.0) == pytest.approx(-10.0)
        assert wp.component_along_azimuth_m_s(5.0, 90.0) == pytest.approx(0.0, abs=1e-12)
        # 60 deg off propagation path -> cos(60°) = 0.5 -> 5.0 m/s
        assert wp.component_along_azimuth_m_s(5.0, 60.0) == pytest.approx(5.0)


class TestWindProfilesAndDerivatives:
    def test_log_continuous_ground_continuity_and_phonometry_benchmark(self) -> None:
        # phonometry docs: 4 m/s at 10 m over grassland (z0=0.1 m) -> b = 4 / ln(101) = 0.8667 m/s
        wp = WindProfile(
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=4.0,
                ref_height_m=10.0,
                roughness_length_m=0.1,
            )
        )
        assert wp.log_coeff_a == pytest.approx(4.0 / math.log(101.0), rel=1e-12)
        assert wp.speed_m_s(0.0) == pytest.approx(0.0)
        assert wp.speed_m_s(10.0) == pytest.approx(4.0, rel=1e-12)
        assert math.isfinite(wp.speed_gradient_per_s(0.0))

    def test_log_clamped_matches_art_definition(self) -> None:
        wp = WindProfile(
            WindConfig(
                profile_type="log_clamped",
                friction_velocity_m_s=0.6,
                roughness_length_m=0.1,
            )
        )
        assert wp.speed_m_s(0.0) == 0.0
        assert wp.speed_m_s(0.1) == 0.0
        assert wp.speed_gradient_per_s(0.05) == 0.0
        assert wp.speed_m_s(10.0) == pytest.approx((0.6 / VON_KARMAN_K) * math.log(100.0), rel=1e-12)

    @pytest.mark.parametrize(
        "wind_cfg",
        [
            WindConfig(profile_type="constant", speed_ref_m_s=5.0),
            WindConfig(profile_type="linear", speed_ref_m_s=2.3, ref_height_m=10.0),
            WindConfig(profile_type="linear", speed_ref_m_s=1.0, linear_gradient_per_s=0.15),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=5.0, ref_height_m=10.0, roughness_length_m=0.2),
            WindConfig(profile_type="log_clamped", friction_velocity_m_s=0.6, roughness_length_m=0.1),
            WindConfig(
                profile_type="loglin",
                friction_velocity_m_s=0.3,
                roughness_length_m=0.1,
                monin_obukhov_length_m=50.0,
                is_night=True,
            ),
            WindConfig(
                profile_type="tabulated",
                tabulated_heights_m=np.array([0.0, 5.0, 20.0, 50.0, 100.0]),
                tabulated_speeds_m_s=np.array([0.0, 3.2, 5.8, 7.9, 9.5]),
            ),
        ],
    )
    def test_analytical_wind_derivative_matches_finite_difference(self, wind_cfg: WindConfig) -> None:
        wp = WindProfile(wind_cfg)
        z_test = 12.5
        h = 1e-6
        fd = (wp.speed_m_s(z_test + h, warn_validity=False) - wp.speed_m_s(z_test - h, warn_validity=False)) / (2.0 * h)
        analytic = wp.speed_gradient_per_s(z_test, warn_validity=False)
        assert analytic == pytest.approx(fd, rel=1e-7, abs=1e-9)

    def test_harmonoise_daytime_loglin_emits_validity_warning(self) -> None:
        wp = WindProfile(
            WindConfig(
                profile_type="loglin",
                friction_velocity_m_s=0.2,
                monin_obukhov_length_m=-20.0,  # valid up to 0.5 * |L| = 10 m
                is_night=False,
            )
        )
        with pytest.warns(PhysicsValidityWarning):
            wp.speed_m_s(25.0)

    def test_tabulated_clamps_outside_bounds(self) -> None:
        wp = WindProfile(
            WindConfig(
                profile_type="tabulated",
                tabulated_heights_m=np.array([0.0, 10.0, 50.0]),
                tabulated_speeds_m_s=np.array([0.0, 4.0, 8.0]),
            )
        )
        assert wp.speed_m_s(120.0) == pytest.approx(8.0)
        assert wp.speed_gradient_per_s(120.0) == 0.0


class TestStratifiedAtmosphere:
    def test_isa_temperature_and_pressure(self) -> None:
        atm = StratifiedAtmosphere(AtmosphereConfig(temp_profile_type="isa"))
        assert atm.temperature_k(0.0) == pytest.approx(ISA_SEA_LEVEL_TEMP_K)
        assert atm.temperature_k(1000.0) == pytest.approx(288.15 - 6.5)
        assert atm.pressure_pa(0.0) == pytest.approx(ISO9613_REF_PRESSURE_PA)
        assert atm.pressure_pa(1000.0) == pytest.approx(89874.56, rel=1e-4)

    @pytest.mark.parametrize(
        "atm_cfg",
        [
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=20.0),
            AtmosphereConfig(temp_profile_type="linear", ground_temp_c=15.0, temp_gradient_k_m=-0.0098),
            AtmosphereConfig(temp_profile_type="isa"),
            AtmosphereConfig(
                temp_profile_type="loglin",
                ground_temp_c=5.0,
                temp_scale_k=0.2,
                monin_obukhov_length_m=50.0,
                is_night=True,
            ),
            AtmosphereConfig(
                temp_profile_type="log_temp",
                ground_temp_c=10.0,
                log_temp_delta_k=-8.3,
                log_temp_ref_height_m=10.0,
                roughness_length_m=0.4,
            ),
            AtmosphereConfig(
                temp_profile_type="tabulated",
                tabulated_heights_m=np.array([0.0, 10.0, 50.0, 150.0]),
                tabulated_temps_c=np.array([12.0, 13.5, 14.2, 13.0]),
            ),
        ],
    )
    def test_analytical_sound_speed_derivative_matches_finite_difference(
        self, atm_cfg: AtmosphereConfig
    ) -> None:
        atm = StratifiedAtmosphere(atm_cfg)
        z_test = 15.0
        h = 1e-3
        fd = (atm.sound_speed_m_s(z_test + h) - atm.sound_speed_m_s(z_test - h)) / (2.0 * h)
        analytic = atm.sound_speed_gradient_per_s(z_test)
        assert analytic == pytest.approx(fd, rel=1e-7, abs=1e-9)

    def test_eval_ray_state_matches_vectorized_methods(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="isa"),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=7.5,
                direction_deg=35.0,
                direction_convention="to",
            ),
        )
        z = 22.0
        c, dc, vx, vy, dvx, dvy = atm.eval_ray_state(z)
        assert c == pytest.approx(atm.sound_speed_m_s(z), rel=1e-13)
        assert dc == pytest.approx(atm.sound_speed_gradient_per_s(z), rel=1e-13)
        assert (vx, vy) == pytest.approx(atm.wind.vector_xy_m_s(z), rel=1e-13)
        assert (dvx, dvy) == pytest.approx(atm.wind.gradient_xy_per_s(z), rel=1e-13)

    def test_effective_sound_speed_upwind_vs_downwind_asymmetry(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=8.0, direction_deg=0.0),
        )
        # Downwind (+x, 0°): positive vertical gradient; Upwind (-x, 180°): negative vertical gradient
        assert atm.effective_sound_speed_gradient_per_s(5.0, 0.0) > 0.0
        assert atm.effective_sound_speed_gradient_per_s(5.0, 180.0) < 0.0
        assert atm.effective_sound_speed_gradient_per_s(5.0, 90.0) == pytest.approx(0.0, abs=1e-12)

    def test_harmonoise_and_wilson_presets_and_invalid_height(self) -> None:
        h_atm = from_harmonoise_class("W3", "S5", wind_direction_deg=0.0)
        assert h_atm.effective_sound_speed_gradient_per_s(5.0, 0.0) > 0.0

        w_day = from_wilson_regime("low_wind_clear_day")
        assert w_day.sound_speed_gradient_per_s(5.0) < 0.0

        with pytest.warns(PhysicsValidityWarning):
            w_night = from_wilson_regime("low_wind_clear_night")
        assert w_night.sound_speed_gradient_per_s(5.0) > 0.0

        with pytest.raises(InvalidPhysicsInputError):
            h_atm.sound_speed_m_s(-1.0)