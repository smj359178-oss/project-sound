"""Tests covering physics audit edge cases and the independent GFPE validation suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core import AtmosphereConfig, PhysicsValidityWarning, WindConfig
from src.shadow_zone import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    hofmann_meteorological_effect_db,
)
from src.wind import StratifiedAtmosphere
from validation.validate_independent import run_all_validations


def test_short_range_elevated_source_does_not_report_false_shadow() -> None:
    """Audit fix #1: zs=75 m, u10=5 m/s has true touchdown ~415 m; no shadow exists inside 200 m."""
    atm = StratifiedAtmosphere(
        AtmosphereConfig(temp_profile_type="constant", ground_temp_c=10.0),
        WindConfig(
            profile_type="log_continuous",
            speed_ref_m_s=5.0,
            ref_height_m=10.0,
            roughness_length_m=0.4,
            direction_deg=0.0,
        ),
    )
    sl = ShadowZoneDetector(atm).detect_slice(
        (0.0, 0.0, 75.0),
        azimuth_deg=180.0,
        config=ShadowZoneConfig(max_range_m=200.0, n_range_samples=100, n_envelope_rays=40, dt_s=0.02),
    )
    assert not sl.has_shadow
    assert sl.touchdown_range_m is None


def test_hofmann_turbulence_floor_prevents_unphysical_extrapolation() -> None:
    """Audit fix #2: extreme dR/lR warns and respects the physical turbulence floor (-30 dB)."""
    with pytest.warns(PhysicsValidityWarning):
        d_met = hofmann_meteorological_effect_db([1600.0], dR_m=150.0, dX_m=400.0, lR_m=500.0)
    assert d_met[0] == pytest.approx(-30.0)


def test_independent_gfpe_validation_suite_passes(tmp_path: Path) -> None:
    """Run all Tier 1 (analytical/ISO) & Tier 2 (GFPE full-wave) validation checks."""
    checks = run_all_validations(output_dir=tmp_path)
    assert len(checks) == 5
    for c in checks:
        assert c.passed, f"Validation check {c.code} failed: {c.metric} (target {c.target})"
    assert (tmp_path / "validation_report.md").is_file()
    assert (tmp_path / "validation_gfpe_overlay.html").is_file()