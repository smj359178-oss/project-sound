"""Validation tests for the 4 engineering upgrades:
1. Weyl-Van der Pol spherical-wave ground effect (Miki & Delany-Bazley vs ricemath & phonometry)
2. Adaptive ray-fan display angles for elevated sources (Plot 2D fix)
3. Crosswind probe projection offset detection (Plot 2D fix)
4. Latin Hypercube Sampling (LHS) uncertainty & sensitivity analysis
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core import AtmosphereConfig, SourceConfig, WindConfig
from src.propagation import (
    delany_bazley_impedance,
    miki_ground_impedance,
    spherical_reflection_coefficient,
    two_ray_ground_effect_db,
)
from src.shadow_zone import (
    UncertaintyConfig,
    analyze_probe_uncertainty,
    probe_receiver_point,
)
from src.source import PointSoundSource
from src.ui import (
    compute_display_launch_angles_deg,
    plot_sensitivity_tornado,
    plot_uncertainty_boundary_band,
    plot_upwind_downwind_section,
    probe_wind_axis_offsets_m,
)
from src.wind import StratifiedAtmosphere


class TestWeylVanDerPolGroundEffect:
    def test_delany_bazley_matches_ricemath_oracle(self) -> None:
        # ricemath README: delany_bazley_impedance(1000, 20000) -> 1.482901267442605 +/- 0.6843824406559281j
        # (Positive imaginary part in Salomons e^{-i*omega*t} convention)
        z = delany_bazley_impedance([1000.0], 20_000.0)[0]
        assert z.real == pytest.approx(1.482901267442605, rel=1e-12)
        assert z.imag == pytest.approx(+0.6843824406559281, rel=1e-12)

    def test_miki_ground_effect_matches_phonometry_benchmark(self) -> None:
        # phonometry ground-barriers.md: octaves [125, 250, 500, 1000] Hz, sigma=200 kPa*s/m^2,
        # hs=1.0 m, hr=1.5 m, d=50.0 m, c=343.0 m/s -> [3.84, -3.18, -13.19, -2.96] dB
        res = two_ray_ground_effect_db(
            [125.0, 250.0, 500.0, 1000.0],
            source_height_m=1.0,
            receiver_height_m=1.5,
            horizontal_distance_m=50.0,
            flow_resistivity_pa_s_m2=200_000.0,
            model="miki",
            speed_of_sound_m_s=343.0,
        )
        expected = np.array([3.84, -3.18, -13.19, -2.96])
        np.testing.assert_allclose(res.relative_level_db, expected, atol=0.25)

    def test_hard_ground_plus_6db_reciprocity_and_grazing_ground_wave(self) -> None:
        # Rigid ground (|Z| -> inf) at low frequency / long range -> coherent +6 dB enhancement
        res_hard = two_ray_ground_effect_db(
            [50.0],
            source_height_m=1.0,
            receiver_height_m=1.0,
            horizontal_distance_m=200.0,
            normalized_impedance=1e7 + 0j,
            speed_of_sound_m_s=343.0,
        )
        assert res_hard.relative_level_db[0] == pytest.approx(6.02, abs=0.05)

        # Reciprocity: swapping source and receiver heights leaves Delta_L unchanged
        r_a = two_ray_ground_effect_db(
            [250.0, 1000.0], 1.2, 3.8, 80.0, flow_resistivity_pa_s_m2=200_000.0
        )
        r_b = two_ray_ground_effect_db(
            [250.0, 1000.0], 3.8, 1.2, 80.0, flow_resistivity_pa_s_m2=200_000.0
        )
        np.testing.assert_allclose(r_a.relative_level_db, r_b.relative_level_db, atol=1e-12)

        # Near-grazing incidence (hs=hr=0.02 m at 50 m, 500 Hz, Miki 200 kPa*s/m^2):
        # Matches phonometry benchmark: |Rp| ~ 0.993, |Q| ~ 1.26, Delta_L(Q) ~ -11.9 dB vs Delta_L(Rp) ~ -40.1 dB
        res_graz = two_ray_ground_effect_db(
            [500.0],
            source_height_m=0.02,
            receiver_height_m=0.02,
            horizontal_distance_m=50.0,
            flow_resistivity_pa_s_m2=200_000.0,
            model="miki",
            speed_of_sound_m_s=343.0,
        )
        z = miki_ground_impedance([500.0], 200_000.0)
        q, rp = spherical_reflection_coefficient(
            [500.0], z, 0.02, 0.02, 50.0, speed_of_sound_m_s=343.0
        )
        assert abs(rp[0]) == pytest.approx(0.993, abs=0.01)
        assert abs(q[0]) == pytest.approx(1.26, abs=0.02)
        assert res_graz.relative_level_db[0] == pytest.approx(-11.9, abs=0.3)

        # Verify plane-wave-only field collapses near -40 dB (ground wave buys ~28 dB)
        k = 2.0 * np.pi * 500.0 / 343.0
        plane_only_db = 20.0 * np.log10(
            abs(
                1.0
                + rp[0]
                * (res_graz.r_direct_m / res_graz.r_reflected_m)
                * np.exp(1j * k * res_graz.path_difference_m)
            )
        )
        assert plane_only_db == pytest.approx(-40.1, abs=0.5)
        assert res_graz.relative_level_db[0] - plane_only_db > 25.0


class TestPlotFixesAndUncertaintyLHS:
    def test_elevated_source_display_rays_reach_ground_and_shadow_border(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=10.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=6.0,
                ref_height_m=10.0,
                roughness_length_m=0.2,
                direction_deg=0.0,
            ),
        )
        angles = compute_display_launch_angles_deg(
            atm, source_height_m=180.0, azimuth_deg=180.0, max_range_m=600.0
        )
        # Steep downward rays (< -30 deg) must be generated for 180 m source in 600 m domain
        assert float(np.min(angles)) < -30.0
        fig = plot_upwind_downwind_section(
            (0.0, 0.0, 180.0), atm, max_range_m=600.0, max_height_m=240.0
        )
        assert len(fig.data) > 10

    def test_crosswind_probe_projection_offset_detection(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=6.0, direction_deg=90.0),
        )
        src = PointSoundSource(
            SourceConfig((0.0, 0.0, 5.0), 100.0, np.array([500.0, 1000.0]))
        )
        probe = probe_receiver_point(src, atm, (-250.0, 0.0, 2.0))
        along_m, cross_m = probe_wind_axis_offsets_m(src.position_xyz, probe, atm)
        assert along_m == pytest.approx(0.0, abs=1e-9)
        assert abs(cross_m) == pytest.approx(250.0, abs=1e-9)
        assert probe.ground_effect_db is not None

        fig = plot_upwind_downwind_section(src.position_xyz, atm, max_range_m=400.0, probe=probe)
        assert any("off-axis" in (tr.name or "") for tr in fig.data)

    def test_lhs_uncertainty_and_sensitivity_behavior(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=6.0,
                ref_height_m=10.0,
                roughness_length_m=0.1,
                direction_deg=0.0,
            ),
        )
        src = PointSoundSource(
            SourceConfig((0.0, 0.0, 5.0), 105.0, np.array([250.0, 500.0, 1000.0]))
        )
        u_cfg = UncertaintyConfig(
            n_samples=16,
            wind_speed_std_m_s=1.2,
            wind_direction_std_deg=15.0,
            roughness_rel_std=0.2,
            ground_temp_std_c=1.0,
            seed=123,
        )

        # Deep upwind (-250, 0, 2) -> high shadow probability
        u_up = analyze_probe_uncertainty(
            src, atm, (-250.0, 0.0, 2.0), uncertainty_config=u_cfg, max_range_m=400.0
        )
        assert u_up.shadow_probability > 0.85
        assert u_up.overall_spl_p10_db <= u_up.overall_spl_p50_db <= u_up.overall_spl_p90_db
        assert set(u_up.sensitivity_spearman.keys()) == {
            "Wind Speed",
            "Wind Direction",
            "Surface Roughness (z0)",
            "Ground Temperature",
        }

        # Deep downwind (+250, 0, 2) -> zero shadow probability
        u_down = analyze_probe_uncertainty(
            src, atm, (250.0, 0.0, 2.0), uncertainty_config=u_cfg, max_range_m=400.0
        )
        assert u_down.shadow_probability == 0.0

        # Plots build cleanly
        probe = probe_receiver_point(src, atm, (-250.0, 0.0, 2.0))
        fig_band = plot_uncertainty_boundary_band(u_up, probe)
        fig_sens = plot_sensitivity_tornado(u_up)
        assert len(fig_band.data) == 4
        assert len(fig_sens.data) == 1