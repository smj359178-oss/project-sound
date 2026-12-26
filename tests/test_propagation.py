"""Validation tests for Step 3: analytical linear geometry and 3-D Pierce-RK4 ray tracing (V2 & V4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config.defaults import GAMMA_AIR, KELVIN_OFFSET, R_AIR
from src.core import AtmosphereConfig, NoShadowZoneError, WindConfig
from src.propagation import (
    AtmosphericRayTracer,
    RayTraceConfig,
    blokhintzev_factor,
    linear_ray_height_m,
    linear_shadow_zone_distance_m,
    ray_curvature_radius_m,
    ray_tube_spreading_loss_db,
)
from src.wind import StratifiedAtmosphere


def _exact_linear_c_atmosphere(c0: float, gradient_per_s: float) -> StratifiedAtmosphere:
    """Construct a zero-wind StratifiedAtmosphere with exact c(z) = c0 + gradient * z."""
    gamma_r = GAMMA_AIR * R_AIR
    t0_k = (c0 * c0) / gamma_r
    # In loglin with temp_scale_k=0: b_c = 0.5 * (gamma_r / c0) * temp_gradient_k_m
    temp_grad = gradient_per_s / (0.5 * gamma_r / c0)
    atm_cfg = AtmosphereConfig(
        temp_profile_type="loglin",
        ground_temp_c=t0_k - KELVIN_OFFSET,
        temp_gradient_k_m=temp_grad,
        temp_scale_k=0.0,
        monin_obukhov_length_m=None,
    )
    return StratifiedAtmosphere(atm_cfg, WindConfig(profile_type="zero"))


class TestAnalyticalLinearBenchmarks:
    """Reference checks against ricemath-outdoor-sound and phonometry analytical formulas."""

    def test_ricemath_and_phonometry_exact_values(self) -> None:
        # ricemath README: ray_radius_of_curvature(340.0, -0.1, 0.0) == 3400.0
        assert ray_curvature_radius_m(340.0, -0.1, 0.0) == pytest.approx(3400.0, rel=1e-12)
        # ricemath README: ray_height(340.0, -0.1, 0.05, 100.0) == 6.480935915545262
        assert linear_ray_height_m(340.0, -0.1, 0.05, 100.0) == pytest.approx(
            6.480935915545262, rel=1e-12
        )
        # ricemath README: shadow_zone_distance(2.0, 1.5, 340.0, -0.1) == 217.5857963865899
        assert linear_shadow_zone_distance_m(2.0, 1.5, 340.0, -0.1) == pytest.approx(
            217.5857963865899, rel=1e-12
        )
        # Zero gradient -> straight ray z = x * tan(theta)
        assert linear_ray_height_m(340.0, 0.0, 0.1, 200.0, source_height_m=5.0) == pytest.approx(
            5.0 + 200.0 * math.tan(0.1), rel=1e-12
        )

    def test_no_shadow_zone_for_non_negative_gradient(self) -> None:
        with pytest.raises(NoShadowZoneError):
            linear_shadow_zone_distance_m(2.0, 1.5, 340.0, 0.0)
        with pytest.raises(NoShadowZoneError):
            linear_shadow_zone_distance_m(2.0, 1.5, 340.0, 0.1)


class TestRayTracerBenchmarkV2:
    """Benchmark V2: RK4 trajectory matches exact circular arc (< 1e-4 m) & dispersion invariant (< 1e-9)."""

    def test_upward_refraction_matches_exact_circle(self) -> None:
        c0 = 340.0
        g = -0.1
        zs = 5.0
        elev_deg = 3.0
        atm = _exact_linear_c_atmosphere(c0, g)
        tracer = AtmosphericRayTracer(atm)
        ray = tracer.trace_ray(
            (0.0, 0.0, zs),
            launch_elevation_deg=elev_deg,
            launch_azimuth_deg=0.0,
            config=RayTraceConfig(dt_s=0.02, max_time_s=3.0, stop_on_ground=True),
        )

        c_launch = c0 + g * zs
        x_vals = ray.xyz_m[:, 0]
        z_num = ray.xyz_m[:, 2]
        z_exact = np.array(
            [linear_ray_height_m(c_launch, g, math.radians(elev_deg), float(x), zs) for x in x_vals]
        )

        max_err_m = float(np.max(np.abs(z_num - z_exact)))
        assert max_err_m < 1e-4
        assert ray.max_dispersion_error < 1e-9
        # Wavefront normals remain unit vectors everywhere
        norms = np.linalg.norm(ray.normal_xyz, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_downward_refraction_ground_reflection_and_turning_points(self) -> None:
        atm = _exact_linear_c_atmosphere(340.0, +0.2)
        tracer = AtmosphericRayTracer(atm)
        ray = tracer.trace_ray(
            (0.0, 0.0, 5.0),
            launch_elevation_deg=2.0,
            launch_azimuth_deg=0.0,
            config=RayTraceConfig(dt_s=0.02, max_time_s=4.0, stop_on_ground=False, max_reflections=5),
        )
        assert ray.ground_reflections >= 1
        assert ray.turning_points >= 1
        assert np.all(ray.xyz_m[:, 2] >= 0.0)
        assert ray.max_dispersion_error < 1e-9

    def test_homogeneous_ground_reflection_exact_image_geometry(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="zero"),
        )
        tracer = AtmosphericRayTracer(atm)
        # Source at z=10 m, launch at -45 deg -> hits ground at x = 10 m, then climbs to z = 10 m at x = 20 m
        ray = tracer.trace_ray(
            (0.0, 0.0, 10.0),
            launch_elevation_deg=-45.0,
            launch_azimuth_deg=0.0,
            config=RayTraceConfig(dt_s=0.01, max_time_s=0.2, stop_on_ground=False),
        )
        assert ray.ground_reflections == 1
        hit_idx = int(np.argmin(ray.xyz_m[:, 2]))
        assert ray.xyz_m[hit_idx, 2] == pytest.approx(0.0, abs=1e-10)
        assert ray.xyz_m[hit_idx, 0] == pytest.approx(10.0, abs=1e-6)
        # After bounce, ray rises at +45 deg: z == x - 10
        after = ray.xyz_m[hit_idx + 1 :]
        np.testing.assert_allclose(after[:, 2], after[:, 0] - 10.0, atol=1e-6)


class TestSchafer2021BenchmarkV4:
    """Benchmark V4: Schäfer & Vorländer (2021) Sec. 3.1, Table 1 & Fig. 7 (Downwind/Upwind/Sidewind)."""

    @staticmethod
    def _build_schafer_atmosphere(wind_direction_deg: float) -> StratifiedAtmosphere:
        return StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="isa"),
            WindConfig(
                profile_type="log_clamped",
                friction_velocity_m_s=0.6,
                roughness_length_m=0.1,
                direction_deg=wind_direction_deg,
                direction_convention="to",
            ),
        )

    def test_downwind_upwind_and_sidewind_advection(self) -> None:
        cfg = RayTraceConfig(dt_s=0.1, max_time_s=10.0, stop_on_ground=False)
        src = (0.0, 0.0, 200.0)

        # 1) Downwind (wind toward +x, ray launched toward +x at 0 deg elevation)
        ray_down = AtmosphericRayTracer(self._build_schafer_atmosphere(0.0)).trace_ray(
            src, launch_elevation_deg=0.0, launch_azimuth_deg=0.0, config=cfg
        )
        # 2) Upwind (wind toward -x, ray launched toward +x at 0 deg elevation)
        ray_up = AtmosphericRayTracer(self._build_schafer_atmosphere(180.0)).trace_ray(
            src, launch_elevation_deg=0.0, launch_azimuth_deg=0.0, config=cfg
        )
        # 3) Sidewind (wind toward +y, ray launched toward +x at 0 deg elevation)
        ray_side = AtmosphericRayTracer(self._build_schafer_atmosphere(90.0)).trace_ray(
            src, launch_elevation_deg=0.0, launch_azimuth_deg=0.0, config=cfg
        )

        # Upwind climbs well above source; downwind drops below upwind (even with ISA lapse)
        assert ray_up.xyz_m[-1, 2] > ray_down.xyz_m[-1, 2]
        assert ray_up.xyz_m[-1, 2] > 200.0
        # Sidewind advection produces ~100-150 m lateral drift in +y over ~3.4 km (Fig. 7d)
        assert 3000.0 < ray_side.xyz_m[-1, 0] < 3600.0
        assert 95.0 < ray_side.xyz_m[-1, 1] < 155.0
        # Dispersion invariant preserved across all 3 regimes
        assert ray_down.max_dispersion_error < 1e-8
        assert ray_up.max_dispersion_error < 1e-8
        assert ray_side.max_dispersion_error < 1e-8

    def test_ray_fan_vertical_and_blokhintzev_zero_wind_limit(self) -> None:
        tracer = AtmosphericRayTracer(self._build_schafer_atmosphere(90.0))
        rays = tracer.trace_ray_fan(
            (0.0, 0.0, 200.0),
            launch_elevations_deg=[-20.0, 0.0, 20.0, 90.0],
            launch_azimuth_deg=0.0,
            config=RayTraceConfig(dt_s=0.1, max_time_s=5.0),
        )
        assert len(rays) == 4
        # Vertical ray (+90 deg) still climbs monotonically and drifts in +y due to sidewind
        assert rays[-1].xyz_m[-1, 2] > 1800.0
        assert rays[-1].xyz_m[-1, 1] > 40.0

        # Blokhintzev zero-wind limit matches exact 20 * log10(r) spherical spreading
        b0 = blokhintzev_factor(340.0, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        assert b0 == pytest.approx(340.0, rel=1e-12)
        loss_100m = ray_tube_spreading_loss_db(1.0, 100.0**2, b0, b0)
        assert loss_100m == pytest.approx(40.0, rel=1e-12)