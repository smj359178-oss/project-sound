"""Validation tests for Step 4: ShadowZoneDetector, Hofmann (2005), Gharbi (2026), and Benchmarks V3/V5/V6."""

from __future__ import annotations

import numpy as np
import pytest

from src.config.defaults import GAMMA_AIR, KELVIN_OFFSET, R_AIR
from src.core import AtmosphereConfig, PhysicsValidityWarning, SourceConfig, WindConfig
from src.propagation import linear_shadow_zone_distance_m
from src.shadow_zone import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    estimate_upwind_caustic_and_shadow,
    hofmann_meteorological_effect_db,
    is_in_shadow,
    probe_receiver_point,
    shadow_excess_attenuation_db,
    shadow_onset_range_at_height,
)
from src.source import PointSoundSource
from src.wind import StratifiedAtmosphere


def _exact_linear_c_atmosphere(c0: float, gradient_per_s: float) -> StratifiedAtmosphere:
    gamma_r = GAMMA_AIR * R_AIR
    t0_k = (c0 * c0) / gamma_r
    temp_grad = gradient_per_s / (0.5 * gamma_r / c0)
    return StratifiedAtmosphere(
        AtmosphereConfig(
            temp_profile_type="loglin",
            ground_temp_c=t0_k - KELVIN_OFFSET,
            temp_gradient_k_m=temp_grad,
            temp_scale_k=0.0,
            monin_obukhov_length_m=None,
        ),
        WindConfig(profile_type="zero"),
    )


class TestShadowZoneBenchmarkV3:
    """Benchmark V3: Numerical lower-envelope shadow boundary vs exact linear analytical formula."""

    def test_linear_shadow_boundary_matches_ricemath_exact(self) -> None:
        c0 = 340.0
        g = -0.1
        zs = 2.0
        atm = _exact_linear_c_atmosphere(c0, g)
        detector = ShadowZoneDetector(atm)
        sl = detector.detect_slice(
            (0.0, 0.0, zs),
            azimuth_deg=0.0,
            config=ShadowZoneConfig(
                max_range_m=450.0, n_range_samples=450, n_envelope_rays=80, dt_s=0.01
            ),
        )
        assert sl.has_shadow

        # Exact distances: hs=2, hr=1.5 -> 217.5858 m; hs=2, hr=2.0 -> 233.2038 m
        r_15 = shadow_onset_range_at_height(sl, 1.5)
        r_20 = shadow_onset_range_at_height(sl, 2.0)
        assert r_15 is not None and r_20 is not None
        assert r_15 == pytest.approx(linear_shadow_zone_distance_m(2.0, 1.5, c0, g), abs=0.5)
        assert r_20 == pytest.approx(linear_shadow_zone_distance_m(2.0, 2.0, c0, g), abs=0.5)

        in_lit, _ = is_in_shadow(sl, 150.0, 1.5)
        in_dark, z_b = is_in_shadow(sl, 300.0, 1.5)
        assert not in_lit
        assert in_dark and z_b is not None and z_b > 1.5

    def test_no_shadow_zone_downwind_or_homogeneous(self) -> None:
        atm_down = _exact_linear_c_atmosphere(340.0, +0.1)
        sl_down = ShadowZoneDetector(atm_down).detect_slice((0.0, 0.0, 2.0), azimuth_deg=0.0)
        assert not sl_down.has_shadow
        assert sl_down.touchdown_range_m is None

        atm_flat = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="zero"),
        )
        sl_flat = ShadowZoneDetector(atm_flat).detect_slice((0.0, 0.0, 2.0), azimuth_deg=0.0)
        assert not sl_flat.has_shadow


class TestBaumann2026BenchmarkV5:
    """Benchmark V5: Baumann et al. (2026) Case 3b (linear wind) & Case 3d (log wind), zs=75 m."""

    def test_case_3b_linear_wind_upwind_shadow(self) -> None:
        # Case 3b: zs=75 m, isothermal T=10°C, linear wind u10=2.3 m/s (blowing +x, upwind=-x/180 deg)
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=10.0),
            WindConfig(
                profile_type="linear",
                speed_ref_m_s=2.3,
                ref_height_m=10.0,
                direction_deg=270.0,
                direction_convention="from_meteo",  # blows toward +x
            ),
        )
        detector = ShadowZoneDetector(atm)
        sl_up = detector.detect_slice(
            (0.0, 0.0, 75.0),
            azimuth_deg=180.0,  # upwind (-x)
            config=ShadowZoneConfig(
                max_range_m=1000.0, n_range_samples=500, n_envelope_rays=80, dt_s=0.02
            ),
        )
        assert sl_up.has_shadow
        r_shadow_4m = shadow_onset_range_at_height(sl_up, 4.0)
        assert r_shadow_4m is not None
        c0 = float(atm.sound_speed_m_s(0.0))
        exact_ceff = linear_shadow_zone_distance_m(75.0, 4.0, c0, -0.23)
        # Exact Pierce moving-medium advection (~567 m) sits ~0.74% inside stationary c_eff (~571.3 m)
        assert r_shadow_4m == pytest.approx(exact_ceff, rel=0.01)
        assert r_shadow_4m < exact_ceff

    def test_case_3d_logarithmic_wind_caustic_and_shadow_onset(self) -> None:
        # Case 3d: zs=75 m, z0=0.4 m, log_continuous wind u10=5.0 m/s
        # Point shadow boundary at z=4 m is ~597 m; top of Baumann's 8 m cell (z=8 m) is ~675-710 m
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=10.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=5.0,
                ref_height_m=10.0,
                roughness_length_m=0.4,
                direction_deg=270.0,
                direction_convention="from_meteo",
            ),
        )
        detector = ShadowZoneDetector(atm)
        sl_up = detector.detect_slice(
            (0.0, 0.0, 75.0),
            azimuth_deg=180.0,
            config=ShadowZoneConfig(
                max_range_m=1100.0, n_range_samples=440, n_envelope_rays=90, dt_s=0.02
            ),
        )
        assert sl_up.has_shadow
        assert sl_up.touchdown_range_m is not None
        r_shadow_4m = shadow_onset_range_at_height(sl_up, 4.0)
        r_shadow_8m = shadow_onset_range_at_height(sl_up, 8.0)
        assert r_shadow_4m is not None and r_shadow_8m is not None
        # Strong caustic separation: ground touchdown occurs well before shadow onset at 4 m
        assert sl_up.touchdown_range_m < r_shadow_4m - 140.0
        # Geometric shadow onset at z=4 m exceeds linear Case 3b (~567 m) and matches ~597 m physics
        assert 580.0 < r_shadow_4m < 635.0
        # Top of Baumann's 0-8 m ground control volume matches Fig. 7 drop (~675-710 m)
        assert 650.0 < r_shadow_8m < 750.0


class TestHofmann2005AndBenchmarkV6:
    """Benchmark V6: Logarithmic surface layer (b=-1 m/s, z0=0.1 m, zs=2 m) + Hofmann attenuation."""

    def test_hofmann_table_i_exact_formula_and_clamping(self) -> None:
        # Exact check at 1000 Hz (Approach A): A0=-2.1, A1=-157.4
        d_1k = hofmann_meteorological_effect_db([1000.0], dR_m=5.0, dX_m=60.0, lR_m=100.0)
        assert d_1k[0] == pytest.approx(-2.1 + (-157.4) * (5.0 / 100.0), rel=1e-12)

        # Exact check at 80 Hz deep inside shadow (Approach B: B0=-0.7, B1=-0.025, dX=180 -> -5.2 < -5)
        d_80_deep = hofmann_meteorological_effect_db([80.0], dR_m=14.0, dX_m=180.0, lR_m=200.0)
        assert d_80_deep[0] == pytest.approx(-0.7 - 0.0250 * 180.0, rel=1e-12)

        # Near shadow border at 200 Hz (Approach C triggered because d_B > -5 dB)
        d_200_near = hofmann_meteorological_effect_db([200.0], dR_m=1.0, dX_m=10.0, lR_m=70.0)
        expected_c = -1.4 - 0.0511 * 10.0 + 4520.0 * (0.1 ** 3)
        assert d_200_near[0] == pytest.approx(expected_c, rel=1e-12)

        # Validity warning emitted for dX > 200 m
        with pytest.warns(PhysicsValidityWarning):
            hofmann_meteorological_effect_db([500.0], dR_m=20.0, dX_m=250.0, lR_m=300.0)

        # Harmonoise cap mode returns exact 15 dB
        cap = shadow_excess_attenuation_db([250.0, 1000.0], mode="harmonoise_cap")
        np.testing.assert_allclose(cap, [15.0, 15.0])

    def test_hofmann_setup_receiver_in_shadow_and_probe_workflow(self) -> None:
        # Hofmann & Heutschi (2005) Sec. 3 & phonometry benchmark: b=-1 m/s (u*=0.4), z0=0.1 m, zs=2 m
        atm = StratifiedAtmosphere(
            AtmosphereConfig(
                temp_profile_type="constant", ground_temp_c=15.0, relative_humidity_pct=60.0
            ),
            WindConfig(
                profile_type="log_continuous",
                friction_velocity_m_s=0.40,  # u*/K = 1.0 m/s -> b = -1.0 m/s upwind
                roughness_length_m=0.10,
                direction_deg=0.0,  # blows toward +x; upwind is 180 deg (-x)
                direction_convention="to",
            ),
        )
        src = PointSoundSource(
            SourceConfig(
                position_xyz=(0.0, 0.0, 2.0),
                sound_power_level_db=100.0,
                frequencies_hz=np.array([125.0, 500.0, 1000.0, 2000.0]),
            )
        )

        # Upwind at (-150, 0, 2): deep inside shadow zone (Hofmann receivers start at 60 m)
        probe_up = probe_receiver_point(src, atm, (-150.0, 0.0, 2.0), shadow_model="hofmann_2005")
        assert probe_up.in_shadow_zone
        assert probe_up.limiting_ray_dR_m is not None and probe_up.limiting_ray_dR_m > 0.0
        assert probe_up.limiting_ray_dX_m is not None and probe_up.limiting_ray_dX_m > 0.0
        assert probe_up.shadow_excess_db is not None
        assert probe_up.shadow_excess_db[2] > 5.0
        assert (
            probe_up.estimated_spl_db[2]
            < probe_up.free_field_spl_db[2] - probe_up.air_absorption_db[2]
        )

        # Downwind at (+150, 0, 2): no shadow zone
        probe_down = probe_receiver_point(src, atm, (150.0, 0.0, 2.0), shadow_model="hofmann_2005")
        assert not probe_down.in_shadow_zone
        assert probe_down.shadow_excess_db is None
        assert probe_down.estimated_spl_db[2] > probe_up.estimated_spl_db[2] + 5.0


class TestTopDownMapAndGharbi2026:
    def test_topdown_map_upwind_downwind_asymmetry(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=6.0,
                ref_height_m=10.0,
                roughness_length_m=0.1,
                direction_deg=0.0,  # blows toward +x
            ),
        )
        detector = ShadowZoneDetector(atm)
        td_map = detector.detect_topdown_map(
            (0.0, 0.0, 5.0),
            receiver_height_m=2.0,
            n_azimuths=12,
            config=ShadowZoneConfig(
                max_range_m=500.0, n_range_samples=150, n_envelope_rays=36, dt_s=0.03
            ),
        )
        # Index 0 is azimuth 0 deg (downwind -> no shadow); index 6 is 180 deg (upwind -> shadow)
        assert not td_map.has_shadow_mask[0]
        assert np.isnan(td_map.shadow_onset_ranges_m[0])
        assert td_map.has_shadow_mask[6]
        assert 20.0 < td_map.shadow_onset_ranges_m[6] < 350.0

    def test_gharbi_2026_elevated_upwind_estimator(self) -> None:
        # Gharbi et al. (2026) Fig. 1 setup: v10=5 m/s, z0=0.1 m, z_src=500 m
        est = estimate_upwind_caustic_and_shadow(5.0, 0.1, 500.0)
        assert est.in_validity_range
        assert est.start_distance_m == pytest.approx(-2147.1818, abs=0.01)
        assert est.spatial_extent_m == pytest.approx(1147.2, abs=0.01)
        assert est.approx_shadow_onset_m == pytest.approx(-3294.3818, abs=0.01)

        with pytest.warns(PhysicsValidityWarning):
            est_low = estimate_upwind_caustic_and_shadow(5.0, 0.1, 10.0)
        assert not est_low.in_validity_range