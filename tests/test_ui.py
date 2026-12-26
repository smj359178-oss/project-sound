"""Smoke & integration tests for 3-D live viewport, 2-D plots, bilingual/dark themes, and end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

plotly_go = pytest.importorskip("plotly.graph_objects")

from main import run_demo_simulation
from src.core import AtmosphereConfig, SourceConfig, WindConfig
from src.shadow_zone import ShadowZoneConfig, ShadowZoneDetector, probe_receiver_point
from src.source import PointSoundSource
from src.ui import (
    compute_3d_scene_data,
    plot_atmosphere_profiles,
    plot_probe_spectrum,
    plot_shadow_slice_2d,
    plot_topdown_shadow_map,
    plot_upwind_downwind_section,
    render_3d_viewport_html,
)
from src.wind import StratifiedAtmosphere


class TestUIPlotsAndEndToEnd:
    def test_2d_and_topdown_figures_including_angle_wraparound(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=7.0,
                ref_height_m=10.0,
                roughness_length_m=0.1,
                direction_deg=180.0,
                direction_convention="to",
            ),
        )
        src = PointSoundSource(
            SourceConfig(
                position_xyz=(0.0, 0.0, 4.0),
                sound_power_level_db=100.0,
                frequencies_hz=np.array([250.0, 1000.0]),
            )
        )
        cfg = ShadowZoneConfig(max_range_m=400.0, n_range_samples=100, n_envelope_rays=30, dt_s=0.03)
        detector = ShadowZoneDetector(atm)

        sl = detector.detect_slice(src.position_xyz, azimuth_deg=0.0, config=cfg)
        probe = probe_receiver_point(src, atm, (220.0, 0.0, 2.0), detector_config=cfg)

        fig_slice = plot_shadow_slice_2d(sl, src.position_xyz, probe=probe)
        assert isinstance(fig_slice, plotly_go.Figure)
        assert len(fig_slice.data) >= 3

        fig_sec = plot_upwind_downwind_section(
            src.position_xyz,
            atm,
            max_range_m=400.0,
            max_height_m=60.0,
            n_display_rays=7,
            probe=probe,
            slice_config=cfg,
        )
        assert isinstance(fig_sec, plotly_go.Figure)
        assert len(fig_sec.data) >= 10
        assert fig_sec.layout.dragmode == "pan"

        td_map = detector.detect_topdown_map(
            src.position_xyz, receiver_height_m=2.0, n_azimuths=16, config=cfg
        )
        fig_td = plot_topdown_shadow_map(
            td_map, atm.wind.to_azimuth_deg, wind_speed_10m_m_s=7.0, max_range_m=400.0, probe=probe
        )
        assert isinstance(fig_td, plotly_go.Figure)
        assert any(tr.name == "Shadow Zone" for tr in fig_td.data)

        fig_prof = plot_atmosphere_profiles(atm, max_height_m=60.0)
        assert isinstance(fig_prof, plotly_go.Figure)
        assert len(fig_prof.data) == 3

        fig_fa_dark = plot_upwind_downwind_section(
            src.position_xyz,
            atm,
            max_range_m=400.0,
            max_height_m=60.0,
            n_display_rays=5,
            probe=probe,
            slice_config=cfg,
            theme="dark",
            lang="fa",
        )
        assert "مقطع عمودی" in (fig_fa_dark.layout.title.text or "")
        assert fig_fa_dark.layout.paper_bgcolor == "#0b1120"

        fig_spec = plot_probe_spectrum(src.frequencies_hz, probe, theme="dark", lang="fa")
        assert isinstance(fig_spec, plotly_go.Figure)
        assert len(fig_spec.data) == 2

    def test_3d_live_viewport_data_and_html_renderer(self) -> None:
        atm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant", ground_temp_c=15.0),
            WindConfig(
                profile_type="log_continuous",
                speed_ref_m_s=6.0,
                ref_height_m=10.0,
                roughness_length_m=0.1,
                direction_deg=30.0,
            ),
        )
        src = PointSoundSource(
            SourceConfig(
                position_xyz=(20.0, -15.0, 10.0),
                sound_power_level_db=105.0,
                frequencies_hz=np.array([500.0, 1000.0]),
            )
        )
        probe = probe_receiver_point(src, atm, (-180.0, -100.0, 2.0))
        scene = compute_3d_scene_data(
            src.position_xyz,
            atm,
            probe=probe,
            max_range_m=450.0,
            max_height_m=90.0,
            n_wave_azimuths=16,
            n_wave_elevations=5,
            n_time_samples=14,
        )
        assert scene["source"] == {"x": 20.0, "y": -15.0, "z": 10.0}
        assert scene["shadow"]["has_shadow"] is True
        assert len(scene["shadow"]["quads"]) > 10
        assert len(scene["wind"]["levels"]) >= 3
        assert scene["wind"]["v10"] == pytest.approx(6.0, abs=0.1)

        html_fa = render_3d_viewport_html(scene, theme="dark", lang="fa")
        assert "<canvas id=\"scene\">" in html_fa
        assert "موج زنده" in html_fa
        assert "https://" not in html_fa  # Strictly zero external CDN dependency

        # Calm wind edge case (zero wind -> no shadow canopy, clean HTML)
        atm_calm = StratifiedAtmosphere(
            AtmosphereConfig(temp_profile_type="constant"),
            WindConfig(profile_type="zero"),
        )
        scene_calm = compute_3d_scene_data(
            (0.0, 0.0, 5.0), atm_calm, max_range_m=300.0, max_height_m=60.0, n_wave_azimuths=16, n_time_samples=12
        )
        assert scene_calm["shadow"]["has_shadow"] is False
        html_en = render_3d_viewport_html(scene_calm, theme="light", lang="en")
        assert "Calm (No Wind)" in html_en

    def test_end_to_end_demo_exports_html(self, tmp_path: Path) -> None:
        res = run_demo_simulation(output_dir=tmp_path)
        assert res["onset_2m"] is not None and float(res["onset_2m"]) > 20.0
        assert res["probe_up"].in_shadow_zone is True
        assert res["probe_down"].in_shadow_zone is False
        saved = res["saved_files"]
        assert len(saved) == 4
        for path in saved:
            assert path.is_file() and path.stat().st_size > 1000