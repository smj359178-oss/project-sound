"""Industrial-grade 60-FPS interactive 3-D acoustic wavefront, wind-flow & shadow-zone engine.

Architecture:
1. `compute_3d_scene_data(...)` runs the exact Python physics core (3-D Pierce-RK4
   ray tracer + lower-envelope ShadowZoneDetector + stratified wind profile) and
   serializes a compact (~40 KB) physics payload.
2. `render_3d_viewport_html(...)` builds a self-contained, zero-CDN, Retina-ready
   HTML5 3-D viewport with:
   - Smooth 60-FPS animated translucent 3-D acoustic pressure wave domes (continuous
     interpolation over exact RK4 ray trajectories — visibly stretching downwind,
     bouncing on the ground, lifting over the upwind shadow canopy, and drifting in crosswind)
   - Animated Windy-style 3-D aerodynamic wind streamlines colored by altitude speed V(z)
   - Clean glassmorphic Wind Profile Gauge HUD showing exact speeds at multiple altitudes
   - Translucent depth-sorted 3-D Shadow Zone canopy + glowing ground footprint
   - Crisp 3-D Source beacon + vertical mast and Receiver Probe marker + status badge
   - Full mouse-wheel zoom, drag orbit, right-drag pan, camera presets, speed & layer toggles
   - Complete Persian (RTL) and English (LTR) localization, Dark and Light themes
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from src.core.schemas import ProbeResult
from src.propagation.ray_tracer import AtmosphericRayTracer, RayTraceConfig
from src.shadow_zone.detector import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    TopDownShadowMap,
    _compute_grazing_elevation_deg,
)
from src.source.sound_source import energetic_sum_db
from src.ui.i18n import Language, ThemeMode
from src.wind.atmosphere import StratifiedAtmosphere


def _round_or_none(val: float) -> float | None:
    return round(float(val), 1) if math.isfinite(val) else None


def compute_3d_scene_data(
    source_xyz: tuple[float, float, float],
    atmosphere: StratifiedAtmosphere,
    *,
    topdown_map: TopDownShadowMap | None = None,
    probe: ProbeResult | None = None,
    max_range_m: float = 600.0,
    max_height_m: float = 100.0,
    n_wave_azimuths: int = 36,
    n_wave_elevations: int = 11,
    n_time_samples: int = 32,
) -> dict[str, Any]:
    """Compute exact 3-D Pierce-RK4 wavefield, wind profile, and watertight shadow-zone canopy data."""
    sx, sy, sz = (float(source_xyz[0]), float(source_xyz[1]), float(source_xyz[2]))
    r_max = float(max_range_m)
    z_max = max(float(max_height_m), sz * 1.25, 25.0)
    n_az = max(16, int(n_wave_azimuths))
    n_el = max(5, int(n_wave_elevations))
    n_t = max(12, int(n_time_samples))

    tracer = AtmosphericRayTracer(atmosphere)
    c0 = max(100.0, float(atmosphere.sound_speed_m_s(sz)))
    t_max = r_max / c0
    z_dome_clip = max(z_max * 1.40, r_max * 0.36)

    ray_cfg_bounce = RayTraceConfig(
        dt_s=max(0.02, t_max / 64.0),
        max_time_s=t_max * 1.08,
        max_range_m=r_max * 1.06,
        max_height_m=z_dome_clip * 1.15,
        stop_on_ground=False,
        max_reflections=3,
    )
    ray_cfg_direct = RayTraceConfig(
        dt_s=max(0.02, t_max / 64.0),
        max_time_s=t_max * 1.08,
        max_range_m=r_max * 1.06,
        max_height_m=z_dome_clip * 1.15,
        stop_on_ground=True,
    )

    az_grid = np.linspace(0.0, 360.0, n_az, endpoint=False, dtype=np.float64)
    t_grid = np.linspace(0.0, t_max, n_t, dtype=np.float64)
    # Non-uniform normalized spacing clustered near grazing angles and reaching up to 74° dome cap
    u_el = np.linspace(0.0, 1.0, n_el, dtype=np.float64) ** 1.55
    el_max = 74.0

    # Compact nested lists [t][az][el] -> [x, y, z] or None
    wf_x = np.full((n_t, n_az, n_el), np.nan, dtype=np.float64)
    wf_y = np.full((n_t, n_az, n_el), np.nan, dtype=np.float64)
    wf_z = np.full((n_t, n_az, n_el), np.nan, dtype=np.float64)

    # Collect clean representative 3-D rays along wind axis + crosswind + diagonals (8 azimuths)
    wind_az = atmosphere.wind.to_azimuth_deg
    ray_paths_out: list[dict[str, Any]] = []
    ray_stride = max(1, n_az // 8)
    ray_el_pick = sorted({0, max(1, n_el // 4), max(2, n_el // 2), max(3, (3 * n_el) // 4)})

    z_col_check = np.concatenate(([0.0], np.geomspace(0.05, max(sz, 100.0), 28)))
    for ia, az in enumerate(az_grid):
        az_f = float(az)
        cos_rel = math.cos(math.radians(az_f - wind_az))
        theta_tan = _compute_grazing_elevation_deg(atmosphere, sz, az_f)
        # Check upward refraction across the full vertical column (matching detector.py)
        grads_col = np.asarray(
            atmosphere.effective_sound_speed_gradient_per_s(z_col_check, az_f, warn_validity=False),
            dtype=np.float64,
        )
        is_upward_refracting = bool(np.any(grads_col < -1e-6))

        if is_upward_refracting:
            # Start right above the limiting grazing ray so the wavefront peels cleanly over the shadow canopy
            el_min = theta_tan + 0.15
            cfg_use = ray_cfg_direct
        else:
            # Downwind / neutral: start horizontal (or slightly downward for elevated source) and hug ground
            geom_down = -math.degrees(math.atan2(sz, max(0.55 * r_max, 1.0))) if sz > 1.0 else 0.0
            el_min = max(-18.0, min(0.0, geom_down))
            cfg_use = ray_cfg_bounce

        el_grid = el_min + (el_max - el_min) * u_el

        for ie, el in enumerate(el_grid):
            ray = tracer.trace_ray(
                (sx, sy, sz), float(el), launch_azimuth_deg=az_f, config=cfg_use
            )
            # If the lowest upwind grazing ray clipped the ground due to discrete angle tolerance,
            # lift slightly so the wavefront rim never drops out along that azimuth.
            if is_upward_refracting and ie == 0 and ray.terminated_on_ground:
                ray = tracer.trace_ray(
                    (sx, sy, sz), float(el) + 0.35, launch_azimuth_deg=az_f, config=ray_cfg_bounce
                )
            t_r = ray.t_s
            if t_r.size >= 2:
                valid_t = t_grid <= float(t_r[-1])
                if np.any(valid_t):
                    xi = np.interp(t_grid[valid_t], t_r, ray.xyz_m[:, 0])
                    yi = np.interp(t_grid[valid_t], t_r, ray.xyz_m[:, 1])
                    zi = np.interp(t_grid[valid_t], t_r, ray.xyz_m[:, 2])
                    in_dom = (zi <= z_dome_clip) & (np.hypot(xi - sx, yi - sy) <= r_max * 1.03)
                    wf_x[valid_t, ia, ie] = np.where(in_dom, xi, np.nan)
                    wf_y[valid_t, ia, ie] = np.where(in_dom, yi, np.nan)
                    wf_z[valid_t, ia, ie] = np.where(in_dom, zi, np.nan)

            if (ia % ray_stride == 0) and (ie in ray_el_pick):
                pts = ray.xyz_m
                step = max(1, pts.shape[0] // 40)
                sub = pts[::step]
                if pts.shape[0] > 1 and (pts.shape[0] - 1) % step != 0:
                    sub = np.vstack((sub, pts[-1:]))
                clipped = [
                    [round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 1)]
                    for p in sub
                    if p[2] <= z_max and math.hypot(p[0] - sx, p[1] - sy) <= r_max * 1.01
                ]
                if len(clipped) >= 2:
                    regime = "down" if cos_rel > 0.25 else ("up" if cos_rel < -0.25 else "cross")
                    ray_paths_out.append({"regime": regime, "pts": clipped})

    # Flatten wavefront arrays compactly
    wf_flat_x = [_round_or_none(v) for v in wf_x.ravel()]
    wf_flat_y = [_round_or_none(v) for v in wf_y.ravel()]
    wf_flat_z = [_round_or_none(v) for v in wf_z.ravel()]

    # Shadow Zone 3-D watertight canopy mesh + ground footprint + outer curtain
    td = topdown_map
    if td is None:
        td = ShadowZoneDetector(atmosphere).detect_topdown_map(
            (sx, sy, sz),
            receiver_height_m=probe.point_xyz[2] if probe is not None else 2.0,
            n_azimuths=36,
            config=ShadowZoneConfig(max_range_m=r_max, n_range_samples=100, n_envelope_rays=34, dt_s=0.03),
        )

    shadow_quads: list[list[list[float]]] = []
    shadow_ground_quads: list[list[list[float]]] = []
    shadow_wall_quads: list[list[list[float]]] = []
    footprint_segments: list[list[list[float]]] = []
    has_shadow = False

    if td.slices and any(sl.has_shadow for sl in td.slices):
        has_shadow = True
        n_sl = len(td.slices)
        n_u = 18
        u_grid = np.linspace(0.0, 1.0, n_u, dtype=np.float64)

        # Build normalized radial rows u in [0, 1] from touchdown_range_m to r_max for watertight quads
        canopy_rows: list[list[list[float]] | None] = []
        ground_rows: list[list[list[float]] | None] = []
        current_seg: list[list[float]] = []

        for i in range(n_sl):
            sl = td.slices[i]
            az_rad = math.radians(sl.azimuth_deg)
            ca, sa = math.cos(az_rad), math.sin(az_rad)
            if sl.has_shadow and sl.touchdown_range_m is not None and sl.touchdown_range_m < r_max * 0.995:
                touch = float(sl.touchdown_range_m)
                r_span = touch + u_grid * (r_max - touch)
                z_span = np.interp(r_span, sl.ranges_m, sl.boundary_heights_m)
                z_span[0] = 0.0  # Anchor leading edge cleanly to ground z = 0
                z_span = np.minimum(z_span, z_max)

                row_canopy = [
                    [round(sx + float(r_span[j]) * ca, 1), round(sy + float(r_span[j]) * sa, 1), round(float(z_span[j]), 1)]
                    for j in range(n_u)
                ]
                row_ground = [
                    [round(sx + float(r_span[j]) * ca, 1), round(sy + float(r_span[j]) * sa, 1), 0.05]
                    for j in range(n_u)
                ]
                canopy_rows.append(row_canopy)
                ground_rows.append(row_ground)
                current_seg.append([round(sx + touch * ca, 1), round(sy + touch * sa, 1), 0.15])
            else:
                canopy_rows.append(None)
                ground_rows.append(None)
                if len(current_seg) >= 2:
                    footprint_segments.append(current_seg)
                current_seg = []

        if len(current_seg) >= 2:
            footprint_segments.append(current_seg)
        # Close wrap-around if both index 0 and index n_sl-1 are shadowed
        if canopy_rows[0] is not None and canopy_rows[-1] is not None:
            footprint_segments.append([canopy_rows[-1][0][:2] + [0.15], canopy_rows[0][0][:2] + [0.15]])

        for i in range(n_sl):
            ra = canopy_rows[i]
            rb = canopy_rows[(i + 1) % n_sl]
            ga = ground_rows[i]
            gb = ground_rows[(i + 1) % n_sl]
            if ra is None or rb is None or ga is None or gb is None:
                continue
            for j in range(n_u - 1):
                shadow_quads.append([ra[j], ra[j + 1], rb[j + 1], rb[j]])
            # Ground footprint sector quad (touch -> r_max)
            shadow_ground_quads.append([ga[0], ga[-1], gb[-1], gb[0]])
            # Outer domain curtain at r = r_max (z=0 -> z_boundary)
            if ra[-1][2] > 0.5 or rb[-1][2] > 0.5:
                shadow_wall_quads.append([ga[-1], ra[-1], rb[-1], gb[-1]])

    # Wind vertical profile samples for streamlines & HUD gauge
    raw_z = [2.0, 10.0, 0.35 * z_max, 0.62 * z_max, 0.88 * z_max]
    wind_z_levels = sorted({round(zv, 1) for zv in raw_z if 0.5 <= zv <= 0.95 * z_max})
    if not wind_z_levels:
        wind_z_levels = [round(0.5 * z_max, 1)]
    wx, wy = atmosphere.wind.unit_direction_xy
    wind_samples = [
        {
            "z": zv,
            "speed": round(float(atmosphere.wind.speed_m_s(zv, warn_validity=False)), 2),
        }
        for zv in wind_z_levels
    ]
    v10 = round(float(atmosphere.wind.speed_m_s(10.0, warn_validity=False)), 2)

    probe_data: dict[str, Any] | None = None
    if probe is not None:
        probe_data = {
            "x": round(probe.point_xyz[0], 1),
            "y": round(probe.point_xyz[1], 1),
            "z": round(probe.point_xyz[2], 1),
            "in_shadow": bool(probe.in_shadow_zone),
            "spl": round(energetic_sum_db(probe.estimated_spl_db), 1),
            "range": round(probe.horizontal_range_m, 1),
        }

    return {
        "source": {"x": round(sx, 1), "y": round(sy, 1), "z": round(sz, 1)},
        "domain": {
            "r_max": round(r_max, 1),
            "z_max": round(z_max, 1),
            "z_dome_clip": round(z_dome_clip, 1),
            "t_max": round(t_max, 3),
        },
        "wind": {
            "v10": v10,
            "az_deg": round(wind_az, 1),
            "ux": round(float(wx), 5),
            "uy": round(float(wy), 5),
            "levels": wind_samples,
        },
        "wavefront": {
            "n_t": n_t,
            "n_az": n_az,
            "n_el": n_el,
            "x": wf_flat_x,
            "y": wf_flat_y,
            "z": wf_flat_z,
        },
        "rays": ray_paths_out,
        "shadow": {
            "has_shadow": has_shadow,
            "quads": shadow_quads,
            "ground_quads": shadow_ground_quads,
            "wall_quads": shadow_wall_quads,
            "footprint": footprint_segments,
        },
        "probe": probe_data,
    }


def render_3d_viewport_html(
    scene_data: dict[str, Any],
    *,
    theme: ThemeMode = "dark",
    lang: Language = "fa",
    height_px: int = 660,
) -> str:
    """Render a standalone, zero-CDN 60-FPS interactive 3-D acoustic scene as HTML."""
    is_fa = lang == "fa"
    is_dark = theme == "dark"

    ui_text = {
        "play": "پخش" if is_fa else "Play",
        "pause": "توقف" if is_fa else "Pause",
        "pulse_single": "تک‌پالس" if is_fa else "1× Pulse",
        "pulse_double": "پیوسته ۲×" if is_fa else "2× Pulses",
        "cam_iso": "نمای ۳بعدی" if is_fa else "3-D Orbit",
        "cam_side": "نمای بغل" if is_fa else "Side View",
        "cam_top": "دید از بالا" if is_fa else "Top View",
        "layer_waves": "موج زنده" if is_fa else "Live Waves",
        "layer_wind": "جریان باد" if is_fa else "Wind Flow",
        "layer_shadow": "سایه ۳بعدی" if is_fa else "3-D Shadow",
        "layer_rays": "مسیر پرتو" if is_fa else "Ray Paths",
        "wind_hud_title": "میدان باد و برش عمودی" if is_fa else "Wind Field & Shear",
        "wind_calm": "آرام (بدون باد)" if is_fa else "Calm (No Wind)",
        "wind_dir_lbl": "جهت وزش" if is_fa else "Blows toward",
        "source_lbl": "منبع صوت" if is_fa else "Sound Source",
        "probe_shadow": "گیرنده (داخل سایه)" if is_fa else "Probe (IN SHADOW)",
        "probe_lit": "گیرنده (ناحیه روشن)" if is_fa else "Probe (LIT)",
        "compass": ["شرق +X", "شمال +Y", "غرب −X", "جنوب −Y"] if is_fa else ["E (+X)", "N (+Y)", "W (−X)", "S (−Y)"],
        "hint": (
            "کشیدن موس: چرخش ۳بعدی · چرخ موس: زوم · Shift+کشیدن: جابه‌جایی"
            if is_fa
            else "Drag: 3-D Orbit · Mouse Wheel: Zoom · Shift+Drag: Pan"
        ),
        "speed_unit": "m/s",
        "dir_attr": "rtl" if is_fa else "ltr",
        "time_lbl": "زمان" if is_fa else "Time",
        "is_dark": is_dark,
        "is_fa": is_fa,
    }

    payload_json = json.dumps(scene_data, separators=(",", ":"), allow_nan=False)
    ui_json = json.dumps(ui_text, ensure_ascii=False, allow_nan=False)

    bg_top = "#070d19" if is_dark else "#eef4fa"
    bg_bot = "#0e1a30" if is_dark else "#f8fafc"
    hud_bg = "rgba(13, 23, 42, 0.80)" if is_dark else "rgba(255, 255, 255, 0.86)"
    hud_border = "rgba(148, 163, 184, 0.22)" if is_dark else "rgba(15, 23, 42, 0.14)"
    text_main = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#94a3b8" if is_dark else "#475569"
    btn_bg = "rgba(30, 41, 59, 0.85)" if is_dark else "rgba(241, 245, 249, 0.95)"
    btn_active = "#0284c7" if not is_dark else "#0ea5e9"

    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: radial-gradient(circle at 50% 35%, {bg_bot} 0%, {bg_top} 100%);
    font-family: {'"Vazirmatn", Tahoma, "Segoe UI", sans-serif' if is_fa else '"Inter", "Segoe UI", system-ui, sans-serif'};
    color: {text_main};
    user-select: none;
  }}
  #wrap {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid {hud_border};
  }}
  canvas {{
    display: block;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}

  .hud-card {{
    position: absolute;
    background: {hud_bg};
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid {hud_border};
    border-radius: 12px;
    padding: 10px 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
    direction: {ui_text['dir_attr']};
    pointer-events: auto;
  }}

  #wind-hud {{
    top: 14px;
    {'left: 14px;' if is_fa else 'right: 14px;'}
    min-width: 196px;
  }}
  .hud-title {{
    font-size: 12px;
    font-weight: 700;
    color: {text_main};
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .wind-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    margin: 4px 0;
    direction: ltr;
  }}
  .wind-z {{
    width: 44px;
    color: {text_muted};
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .wind-bar-bg {{
    flex: 1;
    height: 6px;
    border-radius: 99px;
    background: {'rgba(148,163,184,0.18)' if is_dark else 'rgba(15,23,42,0.10)'};
    overflow: hidden;
  }}
  .wind-bar-fg {{
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
  }}
  .wind-val {{
    width: 54px;
    color: {text_main};
    font-weight: 600;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}

  #legend-hud {{
    top: 14px;
    {'right: 14px;' if is_fa else 'left: 14px;'}
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    font-size: 11.5px;
    max-width: 62%;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: {text_main};
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
  }}

  #controls-bar {{
    bottom: 14px;
    left: 14px;
    right: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 12px;
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .btn {{
    background: {btn_bg};
    color: {text_main};
    border: 1px solid {hud_border};
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11.5px;
    font-family: inherit;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .btn:hover {{
    border-color: {btn_active};
    color: {btn_active};
  }}
  .btn.active {{
    background: {btn_active};
    border-color: {btn_active};
    color: #ffffff;
  }}
  #time-slider {{
    width: 140px;
    accent-color: {btn_active};
    cursor: pointer;
    direction: ltr;
  }}
  #time-readout {{
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
    color: {text_muted};
    min-width: 72px;
    direction: ltr;
    text-align: center;
  }}
  #hint-bar {{
    position: absolute;
    bottom: 66px;
    left: 50%;
    transform: translateX(-50%);
    font-size: 11px;
    color: {text_muted};
    background: {hud_bg};
    border: 1px solid {hud_border};
    border-radius: 999px;
    padding: 3px 12px;
    pointer-events: none;
    white-space: nowrap;
  }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="scene"></canvas>

  <div id="legend-hud" class="hud-card">
    <span class="leg-item"><span class="swatch" style="background:#fbbf24"></span><span id="leg-src"></span></span>
    <span class="leg-item"><span class="swatch" style="background:#00e5ff"></span><span id="leg-wav"></span></span>
    <span class="leg-item"><span class="swatch" style="background:#ef4444"></span><span id="leg-sh"></span></span>
    <span class="leg-item"><span class="swatch" style="background:#38bdf8"></span><span id="leg-wnd"></span></span>
  </div>

  <div id="wind-hud" class="hud-card">
    <div class="hud-title">
      <span id="wind-title"></span>
      <span id="wind-dir-badge" style="color:#38bdf8;font-variant-numeric:tabular-nums;"></span>
    </div>
    <div id="wind-rows"></div>
  </div>

  <div id="hint-bar"></div>

  <div id="controls-bar" class="hud-card">
    <div class="ctrl-group">
      <button id="btn-play" class="btn active"></button>
      <input id="time-slider" type="range" min="0" max="1000" value="350" />
      <span id="time-readout">0.00 s</span>
      <button id="btn-speed" class="btn">1.0×</button>
      <button id="btn-pulse" class="btn"></button>
    </div>

    <div class="ctrl-group">
      <button id="tog-waves" class="btn active"></button>
      <button id="tog-wind" class="btn active"></button>
      <button id="tog-shadow" class="btn active"></button>
      <button id="tog-rays" class="btn"></button>
    </div>

    <div class="ctrl-group">
      <button id="cam-iso" class="btn"></button>
      <button id="cam-side" class="btn"></button>
      <button id="cam-top" class="btn"></button>
    </div>
  </div>
</div>

<script>
(() => {{
  const DATA = {payload_json};
  const UI = {ui_json};

  const canvas = document.getElementById("scene");
  const ctx = canvas.getContext("2d");

  // Populate localized static labels
  document.getElementById("leg-src").textContent = UI.source_lbl;
  document.getElementById("leg-wav").textContent = UI.layer_waves;
  document.getElementById("leg-sh").textContent = UI.layer_shadow;
  document.getElementById("leg-wnd").textContent = UI.layer_wind;
  document.getElementById("wind-title").textContent = UI.wind_hud_title;
  document.getElementById("hint-bar").textContent = UI.hint;
  document.getElementById("tog-waves").textContent = UI.layer_waves;
  document.getElementById("tog-wind").textContent = UI.layer_wind;
  document.getElementById("tog-shadow").textContent = UI.layer_shadow;
  document.getElementById("tog-rays").textContent = UI.layer_rays;
  document.getElementById("cam-iso").textContent = UI.cam_iso;
  document.getElementById("cam-side").textContent = UI.cam_side;
  document.getElementById("cam-top").textContent = UI.cam_top;

  // Build Wind Profile HUD gauge
  const windRows = document.getElementById("wind-rows");
  const windDirBadge = document.getElementById("wind-dir-badge");
  const maxWind = Math.max(1.0, ...DATA.wind.levels.map(l => l.speed));
  if (DATA.wind.v10 <= 0.05 && maxWind <= 1.0 && DATA.wind.levels.every(l => l.speed <= 0.05)) {{
    windDirBadge.textContent = "0.0 m/s";
    windRows.innerHTML = `<div style="font-size:11px;color:{text_muted};padding:4px 0;">${{UI.wind_calm}}</div>`;
  }} else {{
    windDirBadge.textContent = `${{DATA.wind.az_deg.toFixed(0)}}° →`;
    const revLevels = [...DATA.wind.levels].reverse();
    windRows.innerHTML = revLevels.map(lv => {{
      const pct = Math.min(100, (lv.speed / Math.max(maxWind, 1.0)) * 100);
      return `<div class="wind-row">
        <span class="wind-z">${{lv.z}}m</span>
        <div class="wind-bar-bg"><div class="wind-bar-fg" style="width:${{pct.toFixed(0)}}%"></div></div>
        <span class="wind-val">${{lv.speed.toFixed(1)}} m/s</span>
      </div>`;
    }}).join("");
  }}

  // Domain & vertical exaggeration for clear readability
  const sx = DATA.source.x, sy = DATA.source.y, sz = DATA.source.z;
  const rMax = DATA.domain.r_max;
  const zMax = DATA.domain.z_max;
  const zDomeClip = DATA.domain.z_dome_clip || (zMax * 1.40);
  const tMax = DATA.domain.t_max;

  // Fixed World Coordinate Frame: keep camera & world grid anchored to (0, 0) when source is
  // near the origin so moving Source (x_s, y_s) visibly translates the source, waves & shadow
  // across the ground grid! If source moves very far (> 0.65 * rMax), snap world center in 200m steps.
  const srcDistOrigin = Math.hypot(sx, sy);
  const snapStep = Math.max(100, Math.round(rMax / 3 / 50) * 50);
  const worldCx = srcDistOrigin > 0.65 * rMax ? Math.round(sx / snapStep) * snapStep : 0;
  const worldCy = srcDistOrigin > 0.65 * rMax ? Math.round(sy / snapStep) * snapStep : 0;
  const worldExtent = Math.max(rMax, Math.hypot(sx - worldCx, sy - worldCy) + rMax * 0.92);
  const zExag = Math.min(3.2, Math.max(1.0, (0.36 * worldExtent) / Math.max(zMax, 1.0)));

  // Camera state (spherical orbit around fixed world center)
  const cam = {{
    yaw: -0.62,
    pitch: 0.44,
    dist: 2.65,
    panX: 0,
    panY: 0,
    targetX: worldCx,
    targetY: worldCy,
    targetZ: 0.16 * zMax,
  }};

  const state = {{
    playing: true,
    phase: 0.32,
    speedMult: 1.0,
    singlePulse: true,
    showWaves: true,
    showWind: true,
    showShadow: true,
    showRays: false,
  }};

  // UI Buttons & Sliders
  const btnPlay = document.getElementById("btn-play");
  const btnSpeed = document.getElementById("btn-speed");
  const btnPulse = document.getElementById("btn-pulse");
  const slider = document.getElementById("time-slider");
  const timeReadout = document.getElementById("time-readout");

  function syncPulseBtn() {{
    btnPulse.textContent = state.singlePulse ? UI.pulse_single : UI.pulse_double;
    btnPulse.classList.toggle("active", state.singlePulse);
  }}
  syncPulseBtn();
  btnPulse.addEventListener("click", () => {{
    state.singlePulse = !state.singlePulse;
    syncPulseBtn();
  }});

  function syncPlayBtn() {{
    btnPlay.textContent = state.playing ? `⏸ ${{UI.pause}}` : `▶ ${{UI.play}}`;
    btnPlay.classList.toggle("active", state.playing);
  }}
  syncPlayBtn();

  btnPlay.addEventListener("click", () => {{
    state.playing = !state.playing;
    syncPlayBtn();
  }});

  const speeds = [0.5, 1.0, 2.0];
  let speedIdx = 1;
  btnSpeed.addEventListener("click", () => {{
    speedIdx = (speedIdx + 1) % speeds.length;
    state.speedMult = speeds[speedIdx];
    btnSpeed.textContent = `${{state.speedMult.toFixed(1)}}×`;
  }});

  slider.addEventListener("input", () => {{
    state.playing = false;
    syncPlayBtn();
    state.phase = Number(slider.value) / 1000.0;
  }});

  function bindToggle(id, prop) {{
    const el = document.getElementById(id);
    el.addEventListener("click", () => {{
      state[prop] = !state[prop];
      el.classList.toggle("active", state[prop]);
    }});
  }}
  bindToggle("tog-waves", "showWaves");
  bindToggle("tog-wind", "showWind");
  bindToggle("tog-shadow", "showShadow");
  bindToggle("tog-rays", "showRays");

  document.getElementById("cam-iso").addEventListener("click", () => {{
    cam.yaw = -0.62; cam.pitch = 0.44; cam.dist = 2.55; cam.panX = 0; cam.panY = 0;
  }});
  document.getElementById("cam-side").addEventListener("click", () => {{
    cam.yaw = -(DATA.wind.az_deg * Math.PI / 180.0);
    cam.pitch = 0.06; cam.dist = 2.45; cam.panX = 0; cam.panY = 18;
  }});
  document.getElementById("cam-top").addEventListener("click", () => {{
    cam.yaw = 0.0; cam.pitch = 1.54; cam.dist = 2.55; cam.panX = 0; cam.panY = 0;
  }});

  // Pointer & wheel interaction (smooth orbit, wheel zoom, Shift+drag pan)
  let dragging = false, panning = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => {{
    dragging = true;
    panning = e.shiftKey || e.button === 2;
    lastX = e.clientX;
    lastY = e.clientY;
  }});
  window.addEventListener("mouseup", () => {{ dragging = false; }});
  window.addEventListener("mousemove", (e) => {{
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (panning) {{
      cam.panX += dx;
      cam.panY += dy;
    }} else {{
      cam.yaw -= dx * 0.0075;
      cam.pitch = Math.max(0.03, Math.min(1.55, cam.pitch + dy * 0.0065));
    }}
  }});
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0011);
    cam.dist = Math.max(1.05, Math.min(6.5, cam.dist * factor));
  }}, {{ passive: false }});
  canvas.addEventListener("dblclick", () => {{
    cam.yaw = -0.62; cam.pitch = 0.44; cam.dist = 2.55; cam.panX = 0; cam.panY = 0;
  }});

  // Hi-DPI resize handling
  let W = 800, H = 640;
  function resize() {{
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(300, rect.width);
    H = Math.max(300, rect.height);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  resize();
  window.addEventListener("resize", resize);

  // Exact 3-D camera projection (verified right-handed: +X East, +Y North, +Z Up)
  function project(x, y, z) {{
    const dx = (x - cam.targetX) / worldExtent;
    const dy = (y - cam.targetY) / worldExtent;
    const dz = ((z - cam.targetZ) * zExag) / worldExtent;

    const cy = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw);
    const rx = dx * cy - dy * syaw;
    const ry = dx * syaw + dy * cy;

    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const depth = cam.dist + ry * cp - dz * sp;
    if (depth <= 0.12) return null;

    const screenY = ry * sp + dz * cp;
    const f = 1.18 * Math.min(W, H);
    return {{
      x: W * 0.5 + cam.panX + (rx * f) / depth,
      y: H * 0.52 + cam.panY - (screenY * f) / depth,
      d: depth,
    }};
  }}

  // Pre-seed animated 3-D wind particles (Windy-style aerodynamic streamlines)
  const windParticles = [];
  const ux = DATA.wind.ux, uy = DATA.wind.uy;
  const pxOrtho = -uy, pyOrtho = ux;
  const hasWind = DATA.wind.levels.some(l => l.speed > 0.08);
  if (hasWind) {{
    let seed = 1337;
    const rand = () => {{
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    }};
    const levels = DATA.wind.levels;
    for (let i = 0; i < 84; i++) {{
      const lv = levels[i % levels.length];
      windParticles.push({{
        along: (rand() * 2 - 1) * worldExtent * 0.92,
        across: (rand() * 2 - 1) * worldExtent * 0.85,
        z: lv.z,
        speed: lv.speed,
        len: 42 + (lv.speed / Math.max(maxWind, 1)) * 68,
      }});
    }}
  }}

  // Helper to interpolate wavefront coordinates at continuous phase p in [0, 1)
  const WF = DATA.wavefront;
  const nT = WF.n_t, nAz = WF.n_az, nEl = WF.n_el;
  const strideT = nAz * nEl;

  function sampleWaveGrid(phase) {{
    const f = Math.max(0, Math.min(nT - 1.0001, phase * (nT - 1)));
    const k0 = Math.floor(f);
    const k1 = Math.min(k0 + 1, nT - 1);
    const a = f - k0;
    const base0 = k0 * strideT;
    const base1 = k1 * strideT;

    const pts = new Array(strideT);
    for (let idx = 0; idx < strideT; idx++) {{
      const z0 = WF.z[base0 + idx];
      const z1 = WF.z[base1 + idx];
      if (z0 === null || z1 === null) {{
        pts[idx] = null;
        continue;
      }}
      const x = WF.x[base0 + idx] * (1 - a) + WF.x[base1 + idx] * a;
      const y = WF.y[base0 + idx] * (1 - a) + WF.y[base1 + idx] * a;
      const z = z0 * (1 - a) + z1 * a;
      pts[idx] = {{ x, y, z, p: project(x, y, z) }};
    }}
    return pts;
  }}

  function drawGroundPlane() {{
    // 1) Fixed World Ground Plane (square Cartesian grid anchored at worldCx, worldCy)
    const gHalf = worldExtent;
    const corners = [
      project(worldCx - gHalf, worldCy - gHalf, 0),
      project(worldCx + gHalf, worldCy - gHalf, 0),
      project(worldCx + gHalf, worldCy + gHalf, 0),
      project(worldCx - gHalf, worldCy + gHalf, 0),
    ];
    if (corners.every(Boolean)) {{
      ctx.beginPath();
      ctx.moveTo(corners[0].x, corners[0].y);
      ctx.lineTo(corners[1].x, corners[1].y);
      ctx.lineTo(corners[2].x, corners[2].y);
      ctx.lineTo(corners[3].x, corners[3].y);
      ctx.closePath();
      ctx.fillStyle = UI.is_dark ? "rgba(15, 25, 45, 0.70)" : "rgba(226, 232, 240, 0.48)";
      ctx.fill();
      ctx.strokeStyle = UI.is_dark ? "rgba(148,163,184,0.22)" : "rgba(71,85,105,0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }}

    // World Cartesian grid lines (nice round step: 50, 100, 200, or 500 m)
    const rawStep = gHalf / 4.0;
    const niceSteps = [50, 100, 150, 200, 250, 500, 1000];
    let gridStep = niceSteps[niceSteps.length - 1];
    for (const s of niceSteps) {{
      if (s >= rawStep) {{ gridStep = s; break; }}
    }}
    const xStart = Math.ceil((worldCx - gHalf) / gridStep) * gridStep;
    const xEnd = Math.floor((worldCx + gHalf) / gridStep) * gridStep;
    const yStart = Math.ceil((worldCy - gHalf) / gridStep) * gridStep;
    const yEnd = Math.floor((worldCy + gHalf) / gridStep) * gridStep;

    ctx.lineWidth = 1;
    for (let gx = xStart; gx <= xEnd; gx += gridStep) {{
      const p1 = project(gx, worldCy - gHalf, 0);
      const p2 = project(gx, worldCy + gHalf, 0);
      if (!p1 || !p2) continue;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = gx === 0
        ? (UI.is_dark ? "rgba(226,232,240,0.40)" : "rgba(30,41,59,0.38)")
        : (UI.is_dark ? "rgba(148,163,184,0.12)" : "rgba(71,85,105,0.12)");
      ctx.stroke();
      // World X tick label along south edge
      const tp = project(gx, worldCy - gHalf * 1.04, 0);
      if (tp && gx !== 0) {{
        ctx.fillStyle = UI.is_dark ? "rgba(148,163,184,0.72)" : "rgba(71,85,105,0.78)";
        ctx.font = "10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`${{gx}}m`, tp.x, tp.y + 3);
      }}
    }}
    for (let gy = yStart; gy <= yEnd; gy += gridStep) {{
      const p1 = project(worldCx - gHalf, gy, 0);
      const p2 = project(worldCx + gHalf, gy, 0);
      if (!p1 || !p2) continue;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = gy === 0
        ? (UI.is_dark ? "rgba(226,232,240,0.40)" : "rgba(30,41,59,0.38)")
        : (UI.is_dark ? "rgba(148,163,184,0.12)" : "rgba(71,85,105,0.12)");
      ctx.stroke();
      // World Y tick label along west edge
      const tp = project(worldCx - gHalf * 1.04, gy, 0);
      if (tp && gy !== 0) {{
        ctx.fillStyle = UI.is_dark ? "rgba(148,163,184,0.72)" : "rgba(71,85,105,0.78)";
        ctx.font = "10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`${{gy}}m`, tp.x, tp.y + 3);
      }}
    }}

    // Crisp World Origin (0, 0) crosshair marker when inside grid
    if (Math.abs(worldCx) <= gHalf && Math.abs(worldCy) <= gHalf) {{
      const pO = project(0, 0, 0);
      if (pO) {{
        ctx.beginPath();
        ctx.arc(pO.x, pO.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = UI.is_dark ? "#94a3b8" : "#475569";
        ctx.fill();
        if (Math.hypot(sx, sy) > 15) {{
          ctx.font = "600 10px Inter, sans-serif";
          ctx.fillStyle = UI.is_dark ? "#cbd5e1" : "#334155";
          ctx.textAlign = "center";
          ctx.fillText("(0, 0)", pO.x, pO.y + 13);
        }}
      }}
    }}

    // 2) Concentric source-centered acoustic range rings (subtle dashed circles moving WITH source)
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75, 1.0]) {{
      const rr = frac * rMax;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 72; i++) {{
        const ang = (i / 72) * Math.PI * 2;
        const p = project(sx + rr * Math.cos(ang), sy + rr * Math.sin(ang), 0);
        if (!p) continue;
        if (!started) {{ ctx.moveTo(p.x, p.y); started = true; }}
        else ctx.lineTo(p.x, p.y);
      }}
      ctx.strokeStyle = frac === 1.0
        ? (UI.is_dark ? "rgba(56,189,248,0.32)" : "rgba(2,132,199,0.32)")
        : (UI.is_dark ? "rgba(56,189,248,0.14)" : "rgba(2,132,199,0.14)");
      ctx.stroke();

      const lp = project(sx + rr * Math.cos(-0.62), sy + rr * Math.sin(-0.62), 0);
      if (lp) {{
        ctx.fillStyle = UI.is_dark ? "rgba(125,211,252,0.75)" : "rgba(3,105,161,0.82)";
        ctx.font = "10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`${{Math.round(rr)}}m`, lp.x, lp.y - 3);
      }}
    }}
    ctx.restore();

    // 3) Compass labels anchored to fixed world frame
    const cPts = [
      [worldCx + 1.09 * gHalf, worldCy, UI.compass[0]],
      [worldCx, worldCy + 1.09 * gHalf, UI.compass[1]],
      [worldCx - 1.09 * gHalf, worldCy, UI.compass[2]],
      [worldCx, worldCy - 1.09 * gHalf, UI.compass[3]],
    ];
    ctx.font = "600 11px Tahoma, Inter, sans-serif";
    ctx.fillStyle = UI.is_dark ? "#94a3b8" : "#334155";
    ctx.textAlign = "center";
    for (const [cx, cy, txt] of cPts) {{
      const cp = project(cx, cy, 0);
      if (cp) ctx.fillText(txt, cp.x, cp.y + 4);
    }}
  }}

  function drawRays() {{
    if (!state.showRays) return;
    ctx.lineWidth = 1.25;
    for (const ray of DATA.rays) {{
      const pts = ray.pts;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < pts.length; i++) {{
        const p = project(pts[i][0], pts[i][1], pts[i][2]);
        if (!p) {{ started = false; continue; }}
        if (!started) {{ ctx.moveTo(p.x, p.y); started = true; }}
        else ctx.lineTo(p.x, p.y);
      }}
      if (ray.regime === "up") {{
        ctx.strokeStyle = UI.is_dark ? "rgba(251, 146, 60, 0.42)" : "rgba(234, 88, 12, 0.38)";
      }} else if (ray.regime === "down") {{
        ctx.strokeStyle = UI.is_dark ? "rgba(56, 189, 248, 0.40)" : "rgba(2, 132, 199, 0.38)";
      }} else {{
        ctx.strokeStyle = UI.is_dark ? "rgba(148, 163, 184, 0.30)" : "rgba(100, 116, 139, 0.30)";
      }}
      ctx.stroke();
    }}
  }}

  function drawWindStreamlines(dtSec) {{
    if (!state.showWind || !hasWind) return;
    const speedScale = 24.0;
    for (const pt of windParticles) {{
      if (state.playing) {{
        pt.along += pt.speed * speedScale * dtSec * state.speedMult;
        if (pt.along > worldExtent * 0.92) pt.along = -worldExtent * 0.92;
      }}
      const xHead = worldCx + pt.along * ux + pt.across * pxOrtho;
      const yHead = worldCy + pt.along * uy + pt.across * pyOrtho;
      const xTail = xHead - pt.len * ux;
      const yTail = yHead - pt.len * uy;
      if (Math.hypot(xHead - worldCx, yHead - worldCy) > worldExtent * 1.02) continue;

      const pHead = project(xHead, yHead, pt.z);
      const pTail = project(xTail, yTail, pt.z);
      if (!pHead || !pTail) continue;

      const normV = Math.min(1.0, pt.speed / Math.max(maxWind, 1.0));
      const alpha = 0.28 + 0.52 * normV;
      const grad = ctx.createLinearGradient(pTail.x, pTail.y, pHead.x, pHead.y);
      if (UI.is_dark) {{
        grad.addColorStop(0, "rgba(56, 189, 248, 0.0)");
        grad.addColorStop(1, `rgba(${{Math.round(56 + 110 * normV)}}, ${{Math.round(189 - 40 * normV)}}, 248, ${{alpha.toFixed(2)}})`);
      }} else {{
        grad.addColorStop(0, "rgba(2, 132, 199, 0.0)");
        grad.addColorStop(1, `rgba(2, ${{Math.round(132 - 50 * normV)}}, 215, ${{alpha.toFixed(2)}})`);
      }}

      ctx.beginPath();
      ctx.moveTo(pTail.x, pTail.y);
      ctx.lineTo(pHead.x, pHead.y);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.4 + 1.2 * normV;
      ctx.stroke();

      // Crisp small arrowhead at tip
      const ang = Math.atan2(pHead.y - pTail.y, pHead.x - pTail.x);
      const ah = 5.5;
      ctx.beginPath();
      ctx.moveTo(pHead.x, pHead.y);
      ctx.lineTo(pHead.x - ah * Math.cos(ang - 0.45), pHead.y - ah * Math.sin(ang - 0.45));
      ctx.lineTo(pHead.x - ah * Math.cos(ang + 0.45), pHead.y - ah * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fillStyle = UI.is_dark
        ? `rgba(125, 211, 252, ${{(alpha + 0.1).toFixed(2)}})`
        : `rgba(3, 105, 161, ${{(alpha + 0.1).toFixed(2)}})`;
      ctx.fill();
    }}
  }}

  function collectDepthPrimitives() {{
    const prims = [];

    // 1) 3-D Shadow Zone translucent canopy quads + outer rim curtain
    if (state.showShadow && DATA.shadow.has_shadow) {{
      for (const q of DATA.shadow.quads) {{
        const p0 = project(q[0][0], q[0][1], q[0][2]);
        const p1 = project(q[1][0], q[1][1], q[1][2]);
        const p2 = project(q[2][0], q[2][1], q[2][2]);
        const p3 = project(q[3][0], q[3][1], q[3][2]);
        if (!p0 || !p1 || !p2 || !p3) continue;
        const avgD = 0.25 * (p0.d + p1.d + p2.d + p3.d);
        const avgZ = 0.25 * (q[0][2] + q[1][2] + q[2][2] + q[3][2]);
        const hNorm = Math.min(1, avgZ / Math.max(zMax, 1));
        prims.push({{
          d: avgD,
          type: "quad",
          pts: [p0, p1, p2, p3],
          fill: UI.is_dark
            ? `rgba(239, 68, 68, ${{(0.15 + 0.17 * hNorm).toFixed(3)}})`
            : `rgba(220, 38, 38, ${{(0.13 + 0.14 * hNorm).toFixed(3)}})`,
          stroke: UI.is_dark ? "rgba(248, 113, 113, 0.16)" : "rgba(220, 38, 38, 0.13)",
        }});
      }}
      if (DATA.shadow.wall_quads) {{
        for (const q of DATA.shadow.wall_quads) {{
          const p0 = project(q[0][0], q[0][1], q[0][2]);
          const p1 = project(q[1][0], q[1][1], q[1][2]);
          const p2 = project(q[2][0], q[2][1], q[2][2]);
          const p3 = project(q[3][0], q[3][1], q[3][2]);
          if (!p0 || !p1 || !p2 || !p3) continue;
          const avgD = 0.25 * (p0.d + p1.d + p2.d + p3.d);
          prims.push({{
            d: avgD,
            type: "quad",
            pts: [p0, p1, p2, p3],
            fill: UI.is_dark ? "rgba(239, 68, 68, 0.10)" : "rgba(220, 38, 38, 0.08)",
            stroke: UI.is_dark ? "rgba(248, 113, 113, 0.22)" : "rgba(220, 38, 38, 0.18)",
          }});
        }}
      }}
    }}

    // 2) Live Expanding 3-D Acoustic Wavefront Domes (Single-pulse synced to timeReadout, or 2x staggered)
    if (state.showWaves) {{
      const pulses = state.singlePulse
        ? [{{ p: state.phase, lead: true }}]
        : [{{ p: state.phase, lead: true }}, {{ p: (state.phase + 0.5) % 1.0, lead: false }}];
      for (const pulse of pulses) {{
        if (pulse.p < 0.02) continue;
        const fade = Math.pow(Math.sin(Math.PI * pulse.p), 0.55) * (1.0 - 0.22 * pulse.p);
        const grid = sampleWaveGrid(pulse.p);

        for (let ia = 0; ia < nAz; ia++) {{
          const iaNext = (ia + 1) % nAz;
          for (let ie = 0; ie < nEl - 1; ie++) {{
            const g00 = grid[ia * nEl + ie];
            const g01 = grid[ia * nEl + ie + 1];
            const g11 = grid[iaNext * nEl + ie + 1];
            const g10 = grid[iaNext * nEl + ie];
            if (!g00 || !g01 || !g11 || !g10 || !g00.p || !g01.p || !g11.p || !g10.p) continue;

            const avgZ = 0.25 * (g00.z + g01.z + g11.z + g10.z);
            const avgX = 0.25 * (g00.x + g01.x + g11.x + g10.x);
            const avgY = 0.25 * (g00.y + g01.y + g11.y + g10.y);
            const avgR = Math.hypot(avgX - sx, avgY - sy);

            // Smooth altitude & outer-range feathering relative to true zDomeClip eliminates invisible cap clipping
            const zFade = avgZ <= 0.76 * zDomeClip ? 1.0 : Math.max(0.0, 1.0 - (avgZ - 0.76 * zDomeClip) / (0.24 * zDomeClip));
            const rFade = avgR <= 0.88 * rMax ? 1.0 : Math.max(0.0, 1.0 - (avgR - 0.88 * rMax) / (0.14 * rMax));
            const edgeFade = zFade * rFade;
            if (edgeFade <= 0.02) continue;

            const avgD = 0.25 * (g00.p.d + g01.p.d + g11.p.d + g10.p.d);
            const zFrac = Math.min(1, avgZ / Math.max(zMax, 1));
            const baseAlpha = (pulse.lead ? 0.23 : 0.11) * fade * edgeFade;
            const strokeAlpha = (pulse.lead ? 0.52 : 0.22) * fade * edgeFade;
            const isGroundKiss = ie === 0 && (g00.z < 2.2 && g10.z < 2.2);

            prims.push({{
              d: avgD,
              type: "quad",
              pts: [g00.p, g01.p, g11.p, g10.p],
              fill: UI.is_dark
                ? `rgba(${{Math.round(6 + 50 * zFrac)}}, ${{Math.round(230 - 45 * zFrac)}}, 255, ${{baseAlpha.toFixed(3)}})`
                : `rgba(${{Math.round(2 + 12 * zFrac)}}, ${{Math.round(132 + 40 * zFrac)}}, 215, ${{baseAlpha.toFixed(3)}})`,
              stroke: isGroundKiss
                ? (UI.is_dark ? `rgba(52, 211, 153, ${{(strokeAlpha * 1.6).toFixed(3)}})` : `rgba(2, 132, 199, ${{(strokeAlpha * 1.5).toFixed(3)}})`)
                : (ie === 0
                    ? (UI.is_dark ? `rgba(0, 245, 212, ${{(strokeAlpha * 1.35).toFixed(3)}})` : `rgba(3, 105, 161, ${{(strokeAlpha * 1.3).toFixed(3)}})`)
                    : (UI.is_dark ? `rgba(56, 189, 248, ${{(strokeAlpha * 0.30).toFixed(3)}})` : `rgba(14, 165, 233, ${{(strokeAlpha * 0.28).toFixed(3)}})`)),
            }});
          }}
        }}
      }}
    }}

    // Painter's algorithm: farthest first
    prims.sort((a, b) => b.d - a.d);
    return prims;
  }}

  function drawShadowFootprint() {{
    if (!state.showShadow || !DATA.shadow.has_shadow) return;
    // Translucent ground shadow footprint fill
    if (DATA.shadow.ground_quads) {{
      ctx.fillStyle = UI.is_dark ? "rgba(239, 68, 68, 0.14)" : "rgba(220, 38, 38, 0.11)";
      for (const q of DATA.shadow.ground_quads) {{
        const p0 = project(q[0][0], q[0][1], q[0][2]);
        const p1 = project(q[1][0], q[1][1], q[1][2]);
        const p2 = project(q[2][0], q[2][1], q[2][2]);
        const p3 = project(q[3][0], q[3][1], q[3][2]);
        if (!p0 || !p1 || !p2 || !p3) continue;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.closePath();
        ctx.fill();
      }}
    }}
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = UI.is_dark ? "#f87171" : "#dc2626";
    for (const seg of DATA.shadow.footprint) {{
      ctx.beginPath();
      let started = false;
      for (const pt of seg) {{
        const p = project(pt[0], pt[1], pt[2]);
        if (!p) {{ started = false; continue; }}
        if (!started) {{ ctx.moveTo(p.x, p.y); started = true; }}
        else ctx.lineTo(p.x, p.y);
      }}
      ctx.stroke();
    }}
  }}

  function drawBeacons() {{
    // Source vertical mast + glowing beacon
    const pSrcBase = project(sx, sy, 0);
    const pSrcTop = project(sx, sy, sz);
    if (pSrcBase && pSrcTop) {{
      ctx.beginPath();
      ctx.moveTo(pSrcBase.x, pSrcBase.y);
      ctx.lineTo(pSrcTop.x, pSrcTop.y);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.6;
      ctx.stroke();

      // Subtle pulsing halo around source
      const haloR = 11 + 5 * Math.sin(state.phase * Math.PI * 6);
      const glow = ctx.createRadialGradient(pSrcTop.x, pSrcTop.y, 2, pSrcTop.x, pSrcTop.y, haloR);
      glow.addColorStop(0, "rgba(251, 191, 36, 0.95)");
      glow.addColorStop(1, "rgba(251, 191, 36, 0.0)");
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(pSrcTop.x, pSrcTop.y, haloR, 0, Math.PI * 2);
      ctx.fill();

      ctx.beginPath();
      ctx.arc(pSrcTop.x, pSrcTop.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "#fbbf24";
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = UI.is_dark ? "#0b1120" : "#ffffff";
      ctx.stroke();

      ctx.font = "600 11px Inter, Tahoma, sans-serif";
      ctx.fillStyle = UI.is_dark ? "#fde68a" : "#b45309";
      ctx.textAlign = "center";
      ctx.fillText(`(${{sx}}, ${{sy}}, ${{sz}}m)`, pSrcTop.x, pSrcTop.y - 12);
    }}

    // Receiver Probe marker + drop-line + floating status pill
    if (DATA.probe) {{
      const pr = DATA.probe;
      const pBase = project(pr.x, pr.y, 0);
      const pTop = project(pr.x, pr.y, pr.z);
      if (pBase && pTop) {{
        const col = pr.in_shadow ? (UI.is_dark ? "#f87171" : "#dc2626") : (UI.is_dark ? "#34d399" : "#16a34a");
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(pBase.x, pBase.y);
        ctx.lineTo(pTop.x, pTop.y);
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.0;
        ctx.stroke();
        ctx.restore();

        // Diamond marker
        ctx.beginPath();
        ctx.moveTo(pTop.x, pTop.y - 7);
        ctx.lineTo(pTop.x + 7, pTop.y);
        ctx.lineTo(pTop.x, pTop.y + 7);
        ctx.lineTo(pTop.x - 7, pTop.y);
        ctx.closePath();
        ctx.fillStyle = col;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = UI.is_dark ? "#0b1120" : "#ffffff";
        ctx.stroke();

        const splTxt = `\u2066${{pr.spl}} dB\u2069`;
        const tag = `${{pr.in_shadow ? UI.probe_shadow : UI.probe_lit}} · ${{splTxt}}`;
        ctx.font = "600 11px Tahoma, Inter, sans-serif";
        const tw = ctx.measureText(tag).width + 16;
        const bx = pTop.x - tw * 0.5;
        const by = pTop.y - 34;
        ctx.fillStyle = UI.is_dark ? "rgba(15, 23, 42, 0.88)" : "rgba(255, 255, 255, 0.92)";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(bx, by, tw, 19, 6);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.textAlign = "center";
        ctx.fillText(tag, pTop.x, by + 13);
      }}
    }}
  }}

  // Main 60-FPS animation loop
  let prevTs = performance.now();
  function render(nowTs) {{
    const dtSec = Math.min(0.05, (nowTs - prevTs) / 1000.0);
    prevTs = nowTs;

    if (state.playing) {{
      // Full traversal across domain takes ~4.5 seconds at 1.0x speed
      state.phase = (state.phase + (dtSec * state.speedMult) / 4.5) % 1.0;
      slider.value = String(Math.round(state.phase * 1000));
    }}
    timeReadout.textContent = `${{(state.phase * tMax).toFixed(2)}} s`;

    ctx.clearRect(0, 0, W, H);
    drawGroundPlane();
    drawShadowFootprint();
    drawRays();

    const prims = collectDepthPrimitives();
    ctx.lineWidth = 0.85;
    for (const q of prims) {{
      ctx.beginPath();
      ctx.moveTo(q.pts[0].x, q.pts[0].y);
      ctx.lineTo(q.pts[1].x, q.pts[1].y);
      ctx.lineTo(q.pts[2].x, q.pts[2].y);
      ctx.lineTo(q.pts[3].x, q.pts[3].y);
      ctx.closePath();
      ctx.fillStyle = q.fill;
      ctx.fill();
      if (q.stroke) {{
        ctx.strokeStyle = q.stroke;
        ctx.stroke();
      }}
    }}

    drawWindStreamlines(dtSec);
    drawBeacons();

    requestAnimationFrame(render);
  }}
  requestAnimationFrame(render);
}})();
</script>
</body>
</html>
"""