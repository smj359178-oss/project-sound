"""Phase 1 Final Acceptance Tests: Edge/Chaos, Cross-Module Consistency, Symmetry & i18n Parity."""

from __future__ import annotations

import math
import string
import warnings

import numpy as np
import pytest

from src.config.defaults import STANDARD_OCTAVE_BANDS_HZ, WILSON_2015_REGIMES
from src.core import (
    AcousticSimulationError,
    AtmosphereConfig,
    InvalidPhysicsInputError,
    PhysicsValidityWarning,
    SourceConfig,
    WindConfig,
)
from src.propagation import AtmosphericRayTracer, RayTraceConfig
from src.shadow_zone import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    UncertaintyConfig,
    analyze_probe_uncertainty,
    estimate_upwind_caustic_and_shadow,
    probe_receiver_point,
)
from src.source import PointSoundSource, energetic_sum_db, integrate_path_absorption_db
from src.ui.i18n import OPTION_LABELS, TRANSLATIONS
from src.ui.plot_topdown import plot_topdown_shadow_map
from src.wind import StratifiedAtmosphere, from_harmonoise_class, from_wilson_regime

_FREQS = np.array(STANDARD_OCTAVE_BANDS_HZ, dtype=np.float64)


class TestLayer3EdgeAndChaos:
    def test_atmosphere_config_rejects_nan_inf_and_invalid_parameters(self) -> None:
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(ground_temp_c=-273.15)
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(temp_scale_k=float("nan"))
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(monin_obukhov_length_m=0.0)
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(monin_obukhov_length_m=float("inf"))
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(log_temp_delta_k=float("nan"))
        with pytest.raises(InvalidPhysicsInputError):
            AtmosphereConfig(log_temp_ref_height_m=0.0)

    def test_air_absorption_validates_freqs_on_zero_segments_and_tiny_pressure(self) -> None:
        with pytest.raises(InvalidPhysicsInputError):
            integrate_path_absorption_db([-100.0], [0.0], [15.0], [50.0], [101325.0])
        # Near-zero pressure must not divide by zero or produce NaN/inf
        res = integrate_path_absorption_db([1000.0], [10.0], [15.0], [0.0], [1e-300])
        assert np.all(np.isfinite(res))

    def test_ray_tracer_large_dt_near_ground_and_supersonic_rejection(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=8.0, roughness_length_m=0.1),
        )
        tracer = AtmosphericRayTracer(atm)
        ray = tracer.trace_ray(
            (0.0, 0.0, 2.0),
            -1.0,
            launch_azimuth_deg=0.0,
            config=RayTraceConfig(dt_s=1.0, max_time_s=2.0, stop_on_ground=False, max_reflections=25),
        )
        assert ray.t_s[-1] == pytest.approx(2.0, abs=0.05)
        assert ray.max_dispersion_error < 1e-5

        # Supersonic wind must raise clean AcousticSimulationError
        atm_super = StratifiedAtmosphere(
            AtmosphereConfig(),
            WindConfig(profile_type="constant", speed_ref_m_s=350.0, direction_deg=0.0),
        )
        with pytest.raises(AcousticSimulationError):
            AtmosphericRayTracer(atm_super).trace_ray((0.0, 0.0, 5.0), 0.0, 180.0)

    def test_log_clamped_invalid_z0_and_ground_source_and_elevated_corner(self) -> None:
        with pytest.raises(InvalidPhysicsInputError):
            StratifiedAtmosphere(
                AtmosphereConfig(),
                WindConfig(profile_type="log_clamped", speed_ref_m_s=5.0, ref_height_m=10.0, roughness_length_m=20.0),
            )

        atm_lc = StratifiedAtmosphere(
            AtmosphereConfig(roughness_length_m=0.5),
            WindConfig(profile_type="log_clamped", speed_ref_m_s=6.0, roughness_length_m=0.5),
        )
        src_gnd = PointSoundSource(SourceConfig((0.0, 0.0, 0.0), 105.0, _FREQS))
        p_gnd = probe_receiver_point(src_gnd, atm_lc, (-200.0, 0.0, 2.0))
        assert np.all(np.isfinite(p_gnd.estimated_spl_db))
        assert any("zero-wind clamped layer" in w for w in p_gnd.warnings)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", PhysicsValidityWarning)
            est = estimate_upwind_caustic_and_shadow(20.0, 1.2, 25.0)
        assert not est.in_validity_range
        assert est.upwind_start_range_m == 0.0
        assert len(caught) >= 1

    def test_tabulated_upward_refraction_above_100m_detected(self) -> None:
        z_tab = np.array([0.0, 50.0, 100.0, 150.0, 250.0], dtype=np.float64)
        v_tab = np.array([0.0, 0.0, 0.0, 10.0, 20.0], dtype=np.float64)
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(
                profile_type="tabulated",
                direction_deg=0.0,
                tabulated_heights_m=z_tab,
                tabulated_speeds_m_s=v_tab,
            ),
        )
        sl = ShadowZoneDetector(atm).detect_slice(
            (0.0, 0.0, 10.0), 180.0, ShadowZoneConfig(max_range_m=800.0, n_range_samples=120, n_envelope_rays=32)
        )
        # Must NOT exit early before checking tabulated layer above 100 m
        assert len(sl.direct_rays) > 0


class TestLayer4PhysicsConsistencyAndSymmetry:
    def test_90_degree_rotational_invariance(self) -> None:
        src = PointSoundSource(SourceConfig((0.0, 0.0, 5.0), 105.0, _FREQS))
        cfg = ShadowZoneConfig(max_range_m=500.0, n_range_samples=180, n_envelope_rays=48, dt_s=0.02)

        atm_0 = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=7.0, direction_deg=0.0),
        )
        p_0 = probe_receiver_point(src, atm_0, (-220.0, 35.0, 2.0), detector_config=cfg)

        # Rotate both wind and receiver by +90 deg CCW: (-220, 35) -> (-35, -220)
        atm_90 = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=7.0, direction_deg=90.0),
        )
        p_90 = probe_receiver_point(src, atm_90, (-35.0, -220.0, 2.0), detector_config=cfg)

        assert p_0.in_shadow_zone == p_90.in_shadow_zone is True
        assert p_0.limiting_ray_dR_m == pytest.approx(p_90.limiting_ray_dR_m, rel=1e-4, abs=1e-3)
        assert p_0.limiting_ray_dX_m == pytest.approx(p_90.limiting_ray_dX_m, rel=1e-4, abs=1e-2)
        assert p_0.limiting_ray_lR_m == pytest.approx(p_90.limiting_ray_lR_m, rel=1e-4, abs=1e-2)
        assert energetic_sum_db(p_0.estimated_spl_db) == pytest.approx(
            energetic_sum_db(p_90.estimated_spl_db), abs=1e-3
        )

    def test_precomputed_slice_matches_and_rejects_mismatched_origin(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=6.0, direction_deg=0.0),
        )
        cfg = ShadowZoneConfig(max_range_m=500.0, n_range_samples=150, n_envelope_rays=40, dt_s=0.02)
        src_a = PointSoundSource(SourceConfig((0.0, 0.0, 5.0), 105.0, _FREQS))
        sl_a = ShadowZoneDetector(atm).detect_slice((0.0, 0.0, 5.0), 180.0, config=cfg)

        p_direct = probe_receiver_point(src_a, atm, (-240.0, 0.0, 2.0), detector_config=cfg)
        p_pre = probe_receiver_point(
            src_a, atm, (-240.0, 0.0, 2.0), detector_config=cfg, precomputed_slice=sl_a
        )
        assert np.allclose(p_direct.estimated_spl_db, p_pre.estimated_spl_db, atol=1e-12)

        # Slice built for src_a=(0,0,5) must NOT be mistakenly reused for src_b=(100,0,5)
        src_b = PointSoundSource(SourceConfig((100.0, 0.0, 5.0), 105.0, _FREQS))
        p_b_clean = probe_receiver_point(src_b, atm, (-140.0, 0.0, 2.0), detector_config=cfg)
        p_b_wrong = probe_receiver_point(
            src_b, atm, (-140.0, 0.0, 2.0), detector_config=cfg, precomputed_slice=sl_a
        )
        assert np.allclose(p_b_clean.estimated_spl_db, p_b_wrong.estimated_spl_db, atol=1e-12)

    def test_lhs_zero_spurious_correlations_for_calm_wind_and_isa_temp(self) -> None:
        src = PointSoundSource(SourceConfig((0.0, 0.0, 5.0), 105.0, _FREQS))

        # Calm wind: wind speed, direction, and roughness are inactive -> Spearman must be exact 0.0
        atm_calm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(profile_type="zero"),
        )
        u_calm = analyze_probe_uncertainty(
            src,
            atm_calm,
            (-250.0, 0.0, 2.0),
            uncertainty_config=UncertaintyConfig(n_samples=12, seed=7),
        )
        assert u_calm.sensitivity_spearman["Wind Speed"] == 0.0
        assert u_calm.sensitivity_spearman["Wind Direction"] == 0.0
        assert u_calm.sensitivity_spearman["Surface Roughness (z0)"] == 0.0

        # ISA temperature: ground_temp_c is ignored -> Ground Temperature Spearman must be exact 0.0
        atm_isa = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="isa", relative_humidity_pct=60.0),
            WindConfig(profile_type="log_continuous", speed_ref_m_s=6.0),
        )
        u_isa = analyze_probe_uncertainty(
            src,
            atm_isa,
            (-250.0, 0.0, 2.0),
            uncertainty_config=UncertaintyConfig(n_samples=12, seed=7),
        )
        assert u_isa.sensitivity_spearman["Ground Temperature"] == 0.0

    def test_all_25_harmonoise_and_4_wilson_regimes_valid(self) -> None:
        for wc in ("W1", "W2", "W3", "W4", "W5"):
            for sc in ("S1", "S2", "S3", "S4", "S5"):
                atm = from_harmonoise_class(wc, sc, roughness_length_m=0.1)
                for z in (0.0, 2.0, 10.0, 50.0, 120.0):
                    v = atm.wind.speed_m_s(z, warn_validity=False)
                    c = atm.sound_speed_m_s(z)
                    assert math.isfinite(v) and v >= 0.0
                    assert math.isfinite(c) and 250.0 < c < 420.0

        for reg in WILSON_2015_REGIMES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PhysicsValidityWarning)
                atm = from_wilson_regime(reg, roughness_length_m=0.1)
            for z in (0.0, 2.0, 10.0, 80.0, 150.0):
                v = atm.wind.speed_m_s(z, warn_validity=False)
                c = atm.sound_speed_m_s(z)
                assert math.isfinite(v) and v >= 0.0
                assert math.isfinite(c) and 250.0 < c < 420.0

    def test_i18n_en_fa_100_percent_key_and_placeholder_parity(self) -> None:
        en_keys = set(TRANSLATIONS["en"].keys())
        fa_keys = set(TRANSLATIONS["fa"].keys())
        assert en_keys == fa_keys, f"Mismatch: en-fa={en_keys - fa_keys}, fa-en={fa_keys - en_keys}"

        fmt = string.Formatter()
        for k in en_keys:
            en_fields = {f for _, f, _, _ in fmt.parse(TRANSLATIONS["en"][k]) if f is not None}
            fa_fields = {f for _, f, _, _ in fmt.parse(TRANSLATIONS["fa"][k]) if f is not None}
            assert en_fields == fa_fields, f"Placeholder mismatch in key '{k}': {en_fields} vs {fa_fields}"

        for group, langs in OPTION_LABELS.items():
            assert set(langs["en"].keys()) == set(langs["fa"].keys()), f"Option mismatch in group '{group}'"

    def test_topdown_renders_single_azimuth_narrow_shadow(self) -> None:
        from src.shadow_zone.detector import TopDownShadowMap

        az = np.linspace(0.0, 360.0, 12, endpoint=False)
        onsets = np.full(12, np.nan)
        mask = np.zeros(12, dtype=bool)
        onsets[6] = 150.0
        mask[6] = True
        td = TopDownShadowMap((0.0, 0.0, 5.0), 2.0, az, onsets, mask, ())
        fig = plot_topdown_shadow_map(td, 0.0, max_range_m=400.0, lang="fa")
        assert any(tr_obj.fill == "toself" for tr_obj in fig.data)
