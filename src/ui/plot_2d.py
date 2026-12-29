"""Interactive 2-D vertical cross-section, spectrum, and uncertainty plots (Plotly).

Clean margins (zero title/legend overlap), differentiated upwind/downwind ray colors,
bilingual labels (Persian / English), Dark & Light themes, and mouse-wheel zoom + pan.
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

from src.core.schemas import ProbeResult, RayPath, ShadowZoneSlice
from src.propagation.ray_tracer import AtmosphericRayTracer, RayTraceConfig
from src.shadow_zone.detector import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    _compute_grazing_elevation_deg,
)
from src.shadow_zone.uncertainty import UncertaintyResult
from src.ui.i18n import SENSITIVITY_KEY_FA, Language, ThemeMode, get_theme_palette, tr
from src.wind.atmosphere import StratifiedAtmosphere


def _ray_radial_coords(
    ray: RayPath, source_xy: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    dx = ray.xyz_m[:, 0] - source_xy[0]
    dy = ray.xyz_m[:, 1] - source_xy[1]
    return np.hypot(dx, dy), ray.xyz_m[:, 2]


def _base_layout(
    palette: dict[str, str],
    lang: Language,
    *,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    margin: dict[str, int] | None = None,
) -> dict[str, object]:
    font_family = "Vazirmatn, Tahoma, Segoe UI, sans-serif" if lang == "fa" else "Inter, Segoe UI, sans-serif"
    return {
        "title": {
            "text": title,
            "x": 0.02,
            "y": 0.98,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 14, "color": palette["text"]},
        },
        "xaxis_title": xaxis_title,
        "yaxis_title": yaxis_title,
        "template": palette["plotly_template"],
        "paper_bgcolor": palette["paper_bg"],
        "plot_bgcolor": palette["plot_bg"],
        "font": {"family": font_family, "color": palette["text"], "size": 12},
        "dragmode": "pan",
        "hovermode": "closest",
        "xaxis": {
            "gridcolor": palette["grid"],
            "zerolinecolor": palette["zero_line"],
            "tickfont": {"color": palette["text"], "size": 11},
            "title": {"font": {"color": palette["text"], "size": 12}},
        },
        "yaxis": {
            "gridcolor": palette["grid"],
            "zerolinecolor": palette["zero_line"],
            "tickfont": {"color": palette["text"], "size": 11},
            "title": {"font": {"color": palette["text"], "size": 12}},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.30,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": palette["text"]},
        },
        "height": 500,
        # Legend placed cleanly below x-axis title so neither title nor x-axis can overlap
        "margin": margin or {"l": 60, "r": 24, "t": 58, "b": 122},
    }


def compute_display_launch_angles_deg(
    atmosphere: StratifiedAtmosphere,
    source_height_m: float,
    azimuth_deg: float,
    max_range_m: float,
    n_display_rays: int = 15,
) -> np.ndarray:
    """Build adaptive launch elevation angles so elevated sources illuminate ground & shadow border."""
    n = max(5, int(n_display_rays))
    theta_tan = _compute_grazing_elevation_deg(atmosphere, source_height_m, azimuth_deg)
    geom_ground_angle = -math.degrees(math.atan2(source_height_m, max(0.35 * max_range_m, 1.0)))
    lower_deg = max(-65.0, min(-10.0, theta_tan - 6.0, geom_ground_angle))
    upper_deg = max(14.0, theta_tan + 10.0)

    # Cluster extra rays around shallow angles (-4°..+6°) where atmospheric refraction dominates
    base = np.linspace(lower_deg, upper_deg, max(5, n - 4))
    shallow = np.linspace(-4.0, 6.0, 6)
    extras = np.array([theta_tan - 0.5, theta_tan + 0.05, theta_tan + 0.8], dtype=np.float64)
    combined = np.concatenate((base, shallow, extras))
    combined = combined[(combined > -80.0) & (combined < 80.0)]
    return np.unique(np.round(combined, 3))


def probe_wind_axis_offsets_m(
    source_xyz: tuple[float, float, float],
    probe: ProbeResult,
    atmosphere: StratifiedAtmosphere,
) -> tuple[float, float]:
    """Decompose probe position relative to source into (along_wind_m, crosswind_offset_m)."""
    wx, wy = atmosphere.wind.unit_direction_xy
    dx = probe.point_xyz[0] - source_xyz[0]
    dy = probe.point_xyz[1] - source_xyz[1]
    along_wind = dx * wx + dy * wy
    crosswind = -dx * wy + dy * wx
    return (float(along_wind), float(crosswind))


def plot_shadow_slice_2d(
    shadow_slice: ShadowZoneSlice,
    source_xyz: tuple[float, float, float],
    *,
    probe: ProbeResult | None = None,
    max_display_rays: int = 18,
    max_height_m: float | None = None,
    title: str | None = None,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Plot a single-azimuth vertical slice (r >= 0) showing rays and the shadow-zone envelope."""
    pal = get_theme_palette(theme)
    fig = go.Figure()
    sx, sy, sz = source_xyz

    rays = shadow_slice.direct_rays
    if rays:
        step = max(1, len(rays) // max(1, max_display_rays))
        selected = rays[::step]
        for idx, ray in enumerate(selected):
            r_pts, z_pts = _ray_radial_coords(ray, (sx, sy))
            fig.add_trace(
                go.Scatter(
                    x=r_pts,
                    y=z_pts,
                    mode="lines",
                    line={"color": pal["ray_down"], "width": 1.3},
                    name=tr(lang, "plot_direct_rays") if idx == 0 else None,
                    showlegend=(idx == 0),
                    hovertemplate=(
                        f"θ₀ = {ray.launch_elevation_deg:.2f}°<br>"
                        "r = %{x:.1f} m | z = %{y:.2f} m<extra></extra>"
                    ),
                )
            )

    if shadow_slice.has_shadow and shadow_slice.touchdown_range_m is not None:
        mask = shadow_slice.ranges_m >= shadow_slice.touchdown_range_m
        r_sh = shadow_slice.ranges_m[mask]
        z_sh = shadow_slice.boundary_heights_m[mask]
        if r_sh.size >= 2:
            fig.add_trace(
                go.Scatter(
                    x=r_sh,
                    y=z_sh,
                    mode="lines",
                    line={"color": pal["shadow_line"], "width": 2.6, "dash": "dash"},
                    fill="tozeroy",
                    fillcolor=pal["shadow_fill"],
                    name=tr(lang, "plot_shadow_zone"),
                    hovertemplate="r = %{x:.1f} m | z_shadow = %{y:.2f} m<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[sz],
            mode="markers",
            marker={
                "color": pal["source_color"],
                "size": 13,
                "symbol": "star",
                "line": {"width": 1, "color": pal["text"]},
            },
            name=tr(lang, "plot_source", sz=sz),
        )
    )

    if probe is not None:
        p_color = pal["shadow_line"] if probe.in_shadow_zone else pal["lit_color"]
        p_name = tr(lang, "plot_probe_shadow") if probe.in_shadow_zone else tr(lang, "plot_probe_lit")
        fig.add_trace(
            go.Scatter(
                x=[probe.horizontal_range_m],
                y=[probe.point_xyz[2]],
                mode="markers",
                marker={
                    "color": p_color,
                    "size": 12,
                    "symbol": "diamond",
                    "line": {"width": 1.6, "color": pal["paper_bg"]},
                },
                name=p_name,
                hovertemplate=f"{p_name}<br>r = %{{x:.1f}} m | z = %{{y:.2f}} m<extra></extra>",
            )
        )

    y_top = max_height_m if max_height_m is not None else max(sz * 2.5, 50.0)
    layout = _base_layout(
        pal,
        lang,
        title=title or tr(lang, "plot_slice_title", az=shadow_slice.azimuth_deg),
        xaxis_title=tr(lang, "plot_slice_xaxis"),
        yaxis_title=tr(lang, "plot_yaxis_height"),
    )
    layout["yaxis"] = {**layout["yaxis"], "range": [0.0, y_top]}  # type: ignore[dict-item]
    fig.update_layout(**layout)
    return fig


def compute_upwind_downwind_physics(
    source_xyz: tuple[float, float, float],
    atmosphere: StratifiedAtmosphere,
    *,
    max_range_m: float = 600.0,
    n_display_rays: int = 15,
    slice_config: ShadowZoneConfig | None = None,
) -> tuple[ShadowZoneSlice, ShadowZoneSlice, tuple[RayPath, ...], tuple[RayPath, ...]]:
    """Compute pure RK4 physics (slices + display rays) for the wind-axis 2-D section.

    Independent of UI theme, language, and receiver probe position so callers can cache it cleanly.
    """
    _, _, sz = source_xyz
    downwind_az = atmosphere.wind.to_azimuth_deg
    upwind_az = (downwind_az + 180.0) % 360.0

    sh_cfg = slice_config or ShadowZoneConfig(
        max_range_m=max_range_m, n_range_samples=240, n_envelope_rays=56, dt_s=0.02
    )
    detector = ShadowZoneDetector(atmosphere)
    upwind_slice = detector.detect_slice(source_xyz, upwind_az, config=sh_cfg)
    downwind_slice = detector.detect_slice(source_xyz, downwind_az, config=sh_cfg)

    tracer = AtmosphericRayTracer(atmosphere)
    z_col = np.concatenate(([0.0], np.geomspace(0.05, max(sz, 100.0), 24)))
    ceff_up = np.asarray(
        atmosphere.effective_sound_speed_m_s(z_col, upwind_az, warn_validity=False),
        dtype=np.float64,
    )
    c_min = max(50.0, float(np.min(ceff_up)))
    ray_cfg = RayTraceConfig(
        dt_s=sh_cfg.dt_s,
        max_time_s=max(1.8 * max_range_m / c_min, 2.0),
        max_range_m=max_range_m,
        stop_on_ground=False,
        max_reflections=6,
    )

    elev_up = compute_display_launch_angles_deg(
        atmosphere, sz, upwind_az, max_range_m, n_display_rays=n_display_rays
    )
    elev_down = compute_display_launch_angles_deg(
        atmosphere, sz, downwind_az, max_range_m, n_display_rays=n_display_rays
    )
    rays_up = tracer.trace_ray_fan(source_xyz, elev_up, launch_azimuth_deg=upwind_az, config=ray_cfg)
    rays_down = tracer.trace_ray_fan(source_xyz, elev_down, launch_azimuth_deg=downwind_az, config=ray_cfg)
    return (upwind_slice, downwind_slice, rays_up, rays_down)


def plot_upwind_downwind_section(
    source_xyz: tuple[float, float, float],
    atmosphere: StratifiedAtmosphere,
    *,
    max_range_m: float = 600.0,
    max_height_m: float = 100.0,
    n_display_rays: int = 15,
    probe: ProbeResult | None = None,
    slice_config: ShadowZoneConfig | None = None,
    precomputed_physics: tuple[
        ShadowZoneSlice, ShadowZoneSlice, tuple[RayPath, ...], tuple[RayPath, ...]
    ]
    | None = None,
    title: str | None = None,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Plot a full signed vertical cross-section aligned with the wind axis (− Upwind | + Downwind)."""
    pal = get_theme_palette(theme)
    sx, sy, sz = source_xyz
    downwind_az = atmosphere.wind.to_azimuth_deg

    if precomputed_physics is not None:
        upwind_slice, downwind_slice, rays_up, rays_down = precomputed_physics
    else:
        upwind_slice, downwind_slice, rays_up, rays_down = compute_upwind_downwind_physics(
            source_xyz,
            atmosphere,
            max_range_m=max_range_m,
            n_display_rays=n_display_rays,
            slice_config=slice_config,
        )

    fig = go.Figure()

    # Upwind rays (warm amber-coral on −x)
    for idx, ray in enumerate(rays_up):
        r_pts, z_pts = _ray_radial_coords(ray, (sx, sy))
        fig.add_trace(
            go.Scatter(
                x=-r_pts,
                y=z_pts,
                mode="lines",
                line={"color": pal["ray_up"], "width": 1.3},
                name=tr(lang, "plot_rays_up") if idx == 0 else None,
                showlegend=(idx == 0),
                hovertemplate=(
                    f"θ₀ = {ray.launch_elevation_deg:.1f}°<br>"
                    "x = %{x:.1f} m | z = %{y:.2f} m<extra></extra>"
                ),
            )
        )

    # Downwind rays (clean sky-blue on +x showing ground ducting bounces)
    for idx, ray in enumerate(rays_down):
        r_pts, z_pts = _ray_radial_coords(ray, (sx, sy))
        fig.add_trace(
            go.Scatter(
                x=r_pts,
                y=z_pts,
                mode="lines",
                line={"color": pal["ray_down"], "width": 1.3},
                name=tr(lang, "plot_rays_down") if idx == 0 else None,
                showlegend=(idx == 0),
                hovertemplate=(
                    f"θ₀ = {ray.launch_elevation_deg:.1f}°<br>"
                    "x = %{x:.1f} m | z = %{y:.2f} m<extra></extra>"
                ),
            )
        )

    shown_shadow_legend = False
    for sign, sl in ((-1.0, upwind_slice), (+1.0, downwind_slice)):
        if sl.has_shadow and sl.touchdown_range_m is not None:
            mask = sl.ranges_m >= sl.touchdown_range_m
            r_sh = sign * sl.ranges_m[mask]
            z_sh = sl.boundary_heights_m[mask]
            if r_sh.size >= 2:
                order = np.argsort(r_sh)
                fig.add_trace(
                    go.Scatter(
                        x=r_sh[order],
                        y=z_sh[order],
                        mode="lines",
                        line={"color": pal["shadow_line"], "width": 2.6, "dash": "dash"},
                        fill="tozeroy",
                        fillcolor=pal["shadow_fill"],
                        name=tr(lang, "plot_shadow_zone") if not shown_shadow_legend else None,
                        showlegend=not shown_shadow_legend,
                        hovertemplate="x = %{x:.1f} m | z_shadow = %{y:.2f} m<extra></extra>",
                    )
                )
                shown_shadow_legend = True

    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[sz],
            mode="markers",
            marker={
                "color": pal["source_color"],
                "size": 14,
                "symbol": "star",
                "line": {"width": 1, "color": pal["text"]},
            },
            name=tr(lang, "plot_source", sz=sz),
        )
    )

    if probe is not None:
        along_m, cross_m = probe_wind_axis_offsets_m(source_xyz, probe, atmosphere)
        is_off_axis = abs(cross_m) > 1.0
        p_color = pal["shadow_line"] if probe.in_shadow_zone else pal["lit_color"]
        base_lbl = tr(lang, "plot_probe_shadow") if probe.in_shadow_zone else tr(lang, "plot_probe_lit")
        symbol = "diamond-open" if is_off_axis else "diamond"
        off_tag = tr(lang, "plot_off_axis_tag", cross=abs(cross_m))
        label = f"{base_lbl} ({off_tag})" if is_off_axis else base_lbl
        hover_axes = tr(lang, "plot_hover_wind_axes", along=along_m, cross=cross_m)
        fig.add_trace(
            go.Scatter(
                x=[along_m],
                y=[probe.point_xyz[2]],
                mode="markers",
                marker={
                    "color": p_color,
                    "size": 13,
                    "symbol": symbol,
                    "line": {
                        "width": 2.3 if is_off_axis else 1.6,
                        "color": p_color if is_off_axis else pal["paper_bg"],
                    },
                },
                name=label,
                hovertemplate=f"{base_lbl}<br>{hover_axes}<br>z = %{{y:.2f}} m<extra></extra>",
            )
        )
        if is_off_axis:
            fig.add_annotation(
                x=along_m,
                y=probe.point_xyz[2],
                text=off_tag,
                showarrow=True,
                arrowhead=2,
                ay=-30,
                font={"size": 11, "color": pal["off_axis_text"]},
                bgcolor=pal["off_axis_bg"],
                bordercolor="#f59e0b",
            )

    fig.add_annotation(
        x=0.80 * max_range_m,
        y=0.92 * max_height_m,
        text=tr(lang, "plot_downwind_lbl"),
        showarrow=False,
        font={"size": 12, "color": pal["accent_blue"]},
        bgcolor=pal["annot_bg"],
        bordercolor=pal["border"],
        borderpad=4,
    )
    fig.add_annotation(
        x=-0.80 * max_range_m,
        y=0.92 * max_height_m,
        text=tr(lang, "plot_upwind_lbl"),
        showarrow=False,
        font={"size": 12, "color": pal["shadow_line"]},
        bgcolor=pal["annot_bg"],
        bordercolor=pal["border"],
        borderpad=4,
    )

    layout = _base_layout(
        pal,
        lang,
        title=title or tr(lang, "plot_2d_title", az=downwind_az),
        xaxis_title=tr(lang, "plot_2d_xaxis"),
        yaxis_title=tr(lang, "plot_yaxis_height"),
    )
    layout["xaxis"] = {**layout["xaxis"], "range": [-max_range_m, max_range_m], "zeroline": True}  # type: ignore[dict-item]
    layout["yaxis"] = {**layout["yaxis"], "range": [0.0, max_height_m]}  # type: ignore[dict-item]
    fig.update_layout(**layout)
    return fig


def plot_atmosphere_profiles(
    atmosphere: StratifiedAtmosphere,
    *,
    max_height_m: float = 100.0,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Plot vertical adiabatic sound speed c(z) and upwind/downwind c_eff(z)."""
    pal = get_theme_palette(theme)
    z = np.concatenate(([0.0], np.geomspace(0.05, max_height_m, 120)))
    down_az = atmosphere.wind.to_azimuth_deg
    up_az = (down_az + 180.0) % 360.0

    c_ad = np.asarray(atmosphere.sound_speed_m_s(z), dtype=np.float64)
    c_down = np.asarray(
        atmosphere.effective_sound_speed_m_s(z, down_az, warn_validity=False), dtype=np.float64
    )
    c_up = np.asarray(
        atmosphere.effective_sound_speed_m_s(z, up_az, warn_validity=False), dtype=np.float64
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=c_ad,
            y=z,
            mode="lines",
            name=tr(lang, "plot_c_ad"),
            line={"color": pal["muted"], "dash": "dot", "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=c_down,
            y=z,
            mode="lines",
            name=tr(lang, "plot_c_down"),
            line={"color": pal["accent_blue"], "width": 2.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=c_up,
            y=z,
            mode="lines",
            name=tr(lang, "plot_c_up"),
            line={"color": pal["shadow_line"], "width": 2.4},
        )
    )

    layout = _base_layout(
        pal,
        lang,
        title=tr(lang, "plot_prof_title"),
        xaxis_title=tr(lang, "plot_prof_xaxis"),
        yaxis_title=tr(lang, "plot_yaxis_height"),
        margin={"l": 55, "r": 20, "t": 58, "b": 95},
    )
    fig.update_layout(**layout)
    return fig


def plot_probe_spectrum(
    frequencies_hz: np.ndarray,
    probe: ProbeResult,
    *,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Compare Free-Field SPL against final Estimated SPL across octave bands at the probe."""
    pal = get_theme_palette(theme)
    x_labels = [f"{int(f)} Hz" if f < 1000 else f"{f / 1000:g} kHz" for f in frequencies_hz]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=probe.free_field_spl_db,
            mode="lines+markers",
            name=tr(lang, "col_free"),
            line={"color": pal["muted"], "dash": "dash", "width": 2.0},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=probe.estimated_spl_db,
            name=tr(lang, "col_est"),
            marker_color=pal["shadow_line"] if probe.in_shadow_zone else pal["accent_blue"],
            opacity=0.84,
        )
    )

    layout = _base_layout(
        pal,
        lang,
        title=tr(lang, "plot_spec_title"),
        xaxis_title=tr(lang, "plot_spec_x"),
        yaxis_title=tr(lang, "plot_spec_y"),
        margin={"l": 60, "r": 20, "t": 58, "b": 92},
    )
    fig.update_layout(**layout)
    return fig


def plot_uncertainty_boundary_band(
    uncertainty: UncertaintyResult,
    probe: ProbeResult,
    *,
    max_height_m: float = 80.0,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Plot the P10–P90 shadow-zone boundary uncertainty envelope along the probe azimuth."""
    pal = get_theme_palette(theme)
    fig = go.Figure()
    r = uncertainty.boundary_ranges_m

    fig.add_trace(
        go.Scatter(
            x=r,
            y=uncertainty.boundary_p90_m,
            mode="lines",
            line={"color": pal["shadow_line"], "width": 1.0, "dash": "dot"},
            name=tr(lang, "plot_p90"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=uncertainty.boundary_p10_m,
            mode="lines",
            fill="tonexty",
            fillcolor=pal["shadow_fill"],
            line={"color": pal["shadow_line"], "width": 1.0, "dash": "dot"},
            name=tr(lang, "plot_p1090"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=uncertainty.boundary_p50_m,
            mode="lines",
            line={"color": pal["shadow_line"], "width": 2.6},
            name=tr(lang, "plot_p50"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[probe.horizontal_range_m],
            y=[probe.point_xyz[2]],
            mode="markers",
            marker={
                "color": pal["source_color"],
                "size": 12,
                "symbol": "diamond",
                "line": {"width": 1.5, "color": pal["text"]},
            },
            name=tr(lang, "plot_probe_prob", pct=100.0 * uncertainty.shadow_probability),
        )
    )

    layout = _base_layout(
        pal,
        lang,
        title=tr(lang, "plot_unc_title", n=uncertainty.n_samples, az=probe.azimuth_deg),
        xaxis_title=tr(lang, "plot_slice_xaxis"),
        yaxis_title=tr(lang, "plot_unc_y"),
    )
    layout["yaxis"] = {**layout["yaxis"], "range": [0.0, max_height_m]}  # type: ignore[dict-item]
    fig.update_layout(**layout)
    return fig


def plot_sensitivity_tornado(
    uncertainty: UncertaintyResult,
    *,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Horizontal bar chart of Spearman rank sensitivity of overall SPL to each meteorological input."""
    pal = get_theme_palette(theme)
    items = sorted(uncertainty.sensitivity_spearman.items(), key=lambda kv: abs(kv[1]))
    labels = [SENSITIVITY_KEY_FA.get(k, k) if lang == "fa" else k for k, _ in items]
    values = [v for _, v in items]
    colors = [pal["accent_blue"] if v >= 0.0 else pal["shadow_line"] for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in values],
            textposition=["inside" if abs(v) >= 0.35 else "outside" for v in values],
            insidetextfont={"color": "#ffffff", "size": 11},
            outsidetextfont={"color": pal["text"], "size": 11},
            cliponaxis=False,
        )
    )
    layout = _base_layout(
        pal,
        lang,
        title=tr(lang, "plot_sens_title"),
        xaxis_title=tr(lang, "plot_sens_x"),
        yaxis_title="",
        margin={"l": 150, "r": 35, "t": 58, "b": 55},
    )
    layout["xaxis"] = {**layout["xaxis"], "range": [-1.25, 1.25], "zeroline": True}  # type: ignore[dict-item]
    fig.update_layout(**layout)
    return fig