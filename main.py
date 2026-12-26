"""End-to-end demonstration & report generator for project-sound.

Runs a complete outdoor propagation simulation (Source + Wind + 3-D Pierce-RK4
Ray Tracing + Shadow Zone Detection + Ground Effect + Receiver Probing) and
exports interactive HTML visualizations (including standalone 60-FPS 3-D scene)
into `outputs/`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config.defaults import ROUGHNESS_LENGTH_PRESETS_M, STANDARD_OCTAVE_BANDS_HZ
from src.core import AtmosphereConfig, SourceConfig, WindConfig
from src.shadow_zone import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    estimate_upwind_caustic_and_shadow,
    probe_receiver_point,
    shadow_onset_range_at_height,
)
from src.source import PointSoundSource, energetic_sum_db
from src.ui import (
    compute_3d_scene_data,
    plot_atmosphere_profiles,
    plot_topdown_shadow_map,
    plot_upwind_downwind_section,
    render_3d_viewport_html,
)
from src.wind import StratifiedAtmosphere


def run_demo_simulation(output_dir: Path | None = Path("outputs")) -> dict[str, object]:
    """Execute a canonical upwind/downwind outdoor propagation scenario."""
    atm = StratifiedAtmosphere(
        AtmosphereConfig(
            temp_profile_type="constant",
            ground_temp_c=15.0,
            relative_humidity_pct=60.0,
            roughness_length_m=ROUGHNESS_LENGTH_PRESETS_M["grassland"],
        ),
        WindConfig(
            profile_type="log_continuous",
            speed_ref_m_s=6.0,
            ref_height_m=10.0,
            direction_deg=0.0,  # Wind blowing toward +x
            direction_convention="to",
            roughness_length_m=ROUGHNESS_LENGTH_PRESETS_M["grassland"],
        ),
    )

    freqs = np.array(STANDARD_OCTAVE_BANDS_HZ, dtype=np.float64)
    source = PointSoundSource(
        SourceConfig(
            position_xyz=(0.0, 0.0, 5.0),
            sound_power_level_db=105.0,
            frequencies_hz=freqs,
            directivity_factor=1.0,
        )
    )

    sh_cfg = ShadowZoneConfig(max_range_m=600.0, n_range_samples=240, n_envelope_rays=56, dt_s=0.02)
    detector = ShadowZoneDetector(atm)
    upwind_slice = detector.detect_slice(source.position_xyz, azimuth_deg=180.0, config=sh_cfg)
    onset_2m = shadow_onset_range_at_height(upwind_slice, 2.0)

    probe_up = probe_receiver_point(
        source, atm, (-250.0, 0.0, 2.0), shadow_model="hofmann_2005", detector_config=sh_cfg
    )
    probe_down = probe_receiver_point(
        source, atm, (+250.0, 0.0, 2.0), shadow_model="hofmann_2005", detector_config=sh_cfg
    )

    td_map = detector.detect_topdown_map(
        source.position_xyz,
        receiver_height_m=2.0,
        n_azimuths=36,
        config=ShadowZoneConfig(max_range_m=600.0, n_range_samples=160, n_envelope_rays=40, dt_s=0.025),
    )

    scene_data = compute_3d_scene_data(
        source.position_xyz, atm, topdown_map=td_map, probe=probe_up, max_range_m=600.0, max_height_m=80.0
    )
    html_3d = render_3d_viewport_html(scene_data, theme="dark", lang="fa", height_px=720)

    fig_2d = plot_upwind_downwind_section(
        source.position_xyz,
        atm,
        max_range_m=600.0,
        max_height_m=80.0,
        probe=probe_up,
        slice_config=sh_cfg,
    )
    fig_top = plot_topdown_shadow_map(
        td_map,
        atm.wind.to_azimuth_deg,
        wind_speed_10m_m_s=6.0,
        max_range_m=600.0,
        probe=probe_up,
    )
    fig_prof = plot_atmosphere_profiles(atm, max_height_m=80.0)

    saved_files: list[Path] = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        p3d = output_dir / "live_3d_scene.html"
        p3d.write_text(html_3d, encoding="utf-8")
        saved_files.append(p3d)
        for fname, fig in (
            ("vertical_section_2d.html", fig_2d),
            ("topdown_shadow_map.html", fig_top),
            ("atmosphere_profiles.html", fig_prof),
        ):
            out_path = output_dir / fname
            fig.write_html(str(out_path))
            saved_files.append(out_path)

    return {
        "onset_2m": onset_2m,
        "probe_up": probe_up,
        "probe_down": probe_down,
        "elevated_sample": estimate_upwind_caustic_and_shadow(5.0, 0.1, 100.0, warn_validity=False),
        "saved_files": saved_files,
    }


def main() -> None:
    res = run_demo_simulation(Path("outputs"))
    probe_up = res["probe_up"]
    probe_down = res["probe_down"]

    print("=== Project Sound — End-to-End Simulation Summary ===")
    print(f"Upwind shadow onset at z=2.0 m : {res['onset_2m']:.1f} m")
    print(
        f"Probe Upwind   (-250, 0, 2) m  : in_shadow={probe_up.in_shadow_zone}, "
        f"overall SPL={energetic_sum_db(probe_up.estimated_spl_db):.1f} dB"
    )
    print(
        f"Probe Downwind (+250, 0, 2) m  : in_shadow={probe_down.in_shadow_zone}, "
        f"overall SPL={energetic_sum_db(probe_down.estimated_spl_db):.1f} dB"
    )
    print(
        f"Upwind/Downwind asymmetry      : "
        f"{energetic_sum_db(probe_down.estimated_spl_db) - energetic_sum_db(probe_up.estimated_spl_db):.1f} dB"
    )
    for path in res["saved_files"]:
        print(f"Saved interactive plot         : {path.resolve()}")


if __name__ == "__main__":
    main()