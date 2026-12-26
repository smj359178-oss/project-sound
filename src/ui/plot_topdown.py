"""Interactive 360-degree top-down (bird's-eye) acoustic shadow-zone map (Plotly).

Fixed label collisions (ring labels placed at -35 deg away from upper-right wind badge),
smooth border closure to r_max, bilingual labels, Dark/Light themes, and mouse-wheel zoom.
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

from src.core.schemas import ProbeResult
from src.shadow_zone.detector import TopDownShadowMap
from src.ui.i18n import Language, ThemeMode, get_theme_palette, tr


def _circular_true_runs(mask: np.ndarray) -> list[list[int]]:
    """Return index lists for each contiguous True sector on a circular boolean array."""
    n = int(mask.size)
    if n == 0 or not np.any(mask):
        return []
    if np.all(mask):
        return [list(range(n))]

    first_false = int(np.flatnonzero(~mask)[0])
    runs: list[list[int]] = []
    current: list[int] = []
    for offset in range(n):
        idx = (first_false + offset) % n
        if mask[idx]:
            current.append(idx)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def plot_topdown_shadow_map(
    topdown_map: TopDownShadowMap,
    wind_to_azimuth_deg: float,
    *,
    wind_speed_10m_m_s: float | None = None,
    max_range_m: float | None = None,
    probe: ProbeResult | None = None,
    title: str | None = None,
    theme: ThemeMode = "light",
    lang: Language = "en",
) -> go.Figure:
    """Plot a 360-degree x-y top-down map of the acoustic shadow zone at receiver_height_m."""
    pal = get_theme_palette(theme)
    sx, sy, sz = topdown_map.source_xyz
    az_deg = topdown_map.azimuths_deg
    onsets = topdown_map.shadow_onset_ranges_m
    mask = topdown_map.has_shadow_mask

    if max_range_m is not None:
        r_max = float(max_range_m)
    elif topdown_map.slices:
        r_max = float(topdown_map.slices[0].ranges_m[-1])
    elif np.any(mask):
        r_max = float(np.nanmax(onsets)) * 1.5
    else:
        r_max = 500.0

    fig = go.Figure()

    # Concentric reference range rings with labels at -35° (cleanly away from wind badge)
    theta_ring = np.linspace(0.0, 2.0 * math.pi, 181)
    lbl_rad = math.radians(-35.0)
    for frac in (0.25, 0.5, 0.75, 1.0):
        rr = frac * r_max
        fig.add_trace(
            go.Scatter(
                x=sx + rr * np.cos(theta_ring),
                y=sy + rr * np.sin(theta_ring),
                mode="lines",
                line={"color": pal["grid"], "width": 1.1, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=sx + rr * math.cos(lbl_rad),
            y=sy + rr * math.sin(lbl_rad),
            text=f"{rr:.0f} m",
            showarrow=False,
            font={"size": 10, "color": pal["muted"]},
        )

    runs = _circular_true_runs(mask)
    is_full_circle = bool(np.all(mask))
    shown_legend = False
    n_az = int(az_deg.size)

    for run in runs:
        if len(run) < 2:
            continue
        az_rad = np.radians(az_deg[run])
        r_inner = np.clip(onsets[run], 0.0, r_max)

        if is_full_circle:
            az_rad = np.append(az_rad, az_rad[0])
            r_inner = np.append(r_inner, r_inner[0])
            unwrapped = az_rad
        else:
            unwrapped = np.unwrap(az_rad)
            # Extend border endpoints cleanly to the outer circle r_max at neighboring non-shadowed azimuth
            step_rad = (2.0 * math.pi) / max(n_az, 4)
            unwrapped = np.concatenate(([unwrapped[0] - 0.5 * step_rad], unwrapped, [unwrapped[-1] + 0.5 * step_rad]))
            r_inner = np.concatenate(([r_max], r_inner, [r_max]))

        x_in = sx + r_inner * np.cos(unwrapped)
        y_in = sy + r_inner * np.sin(unwrapped)

        if is_full_circle:
            outer_angles = np.linspace(2.0 * math.pi, 0.0, 181)
        else:
            outer_angles = np.linspace(float(unwrapped[-1]), float(unwrapped[0]), max(36, len(run) * 4))

        x_out = sx + r_max * np.cos(outer_angles)
        y_out = sy + r_max * np.sin(outer_angles)

        poly_x = np.concatenate((x_in, x_out, [x_in[0]]))
        poly_y = np.concatenate((y_in, y_out, [y_in[0]]))

        fig.add_trace(
            go.Scatter(
                x=poly_x,
                y=poly_y,
                mode="lines",
                fill="toself",
                fillcolor=pal["shadow_fill"],
                line={"color": "rgba(0,0,0,0)", "width": 0},
                name="Shadow Zone" if not shown_legend and lang == "en" else (
                    tr(lang, "plot_shadow_zone") if not shown_legend else None
                ),
                showlegend=not shown_legend,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_in,
                y=y_in,
                mode="lines",
                line={"color": pal["shadow_line"], "width": 2.6},
                name=tr(lang, "plot_shadow_border") if not shown_legend else None,
                showlegend=not shown_legend,
                customdata=np.column_stack((np.degrees(unwrapped) % 360.0, r_inner)),
                hovertemplate="Azimuth: %{customdata[0]:.1f}°<br>Shadow onset: %{customdata[1]:.1f} m<extra></extra>",
            )
        )
        shown_legend = True

    # Source marker
    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[sy],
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

    # Clean Wind vector indicator positioned in the upper-right margin outside the 600 m ring
    w_rad = math.radians(wind_to_azimuth_deg)
    arrow_len = 0.22 * r_max
    cx_w = sx + 0.84 * r_max
    cy_w = sy + 0.84 * r_max
    ax_start = cx_w - 0.5 * arrow_len * math.cos(w_rad)
    ay_start = cy_w - 0.5 * arrow_len * math.sin(w_rad)
    ax_end = ax_start + arrow_len * math.cos(w_rad)
    ay_end = ay_start + arrow_len * math.sin(w_rad)
    fig.add_annotation(
        x=ax_end,
        y=ay_end,
        ax=ax_start,
        ay=ay_start,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.4,
        arrowwidth=2.8,
        arrowcolor=pal["accent_blue"],
    )
    wind_badge_txt = (
        tr(lang, "plot_wind_arrow", v10=wind_speed_10m_m_s, az=wind_to_azimuth_deg)
        if wind_speed_10m_m_s is not None
        else f"Wind → {wind_to_azimuth_deg:.0f}°"
    )
    fig.add_annotation(
        x=cx_w,
        y=sy + 1.03 * r_max,
        text=wind_badge_txt,
        showarrow=False,
        font={"size": 11.5, "color": pal["accent_blue"]},
        bgcolor=pal["annot_bg"],
        bordercolor=pal["border"],
        borderpad=4,
    )

    if probe is not None:
        p_color = pal["shadow_line"] if probe.in_shadow_zone else pal["lit_color"]
        p_name = tr(lang, "plot_probe_shadow") if probe.in_shadow_zone else tr(lang, "plot_probe_lit")
        fig.add_trace(
            go.Scatter(
                x=[probe.point_xyz[0]],
                y=[probe.point_xyz[1]],
                mode="markers",
                marker={
                    "color": p_color,
                    "size": 13,
                    "symbol": "diamond",
                    "line": {"width": 1.6, "color": pal["paper_bg"]},
                },
                name=p_name,
                hovertemplate=f"{p_name}<br>x = %{{x:.1f}} m | y = %{{y:.1f}} m<extra></extra>",
            )
        )

    pad = 1.14 * r_max
    font_family = "Vazirmatn, Tahoma, Segoe UI, sans-serif" if lang == "fa" else "Inter, Segoe UI, sans-serif"
    fig.update_layout(
        title={
            "text": title or tr(lang, "plot_td_title", zr=topdown_map.receiver_height_m),
            "x": 0.02,
            "y": 0.97,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 14, "color": pal["text"]},
        },
        xaxis_title=tr(lang, "plot_td_x"),
        yaxis_title=tr(lang, "plot_td_y"),
        xaxis={
            "range": [sx - pad, sx + pad],
            "gridcolor": pal["grid"],
            "zerolinecolor": pal["zero_line"],
            "tickfont": {"color": pal["text"], "size": 11},
            "title": {"font": {"color": pal["text"], "size": 12}},
        },
        yaxis={
            "range": [sy - pad, sy + pad],
            "scaleanchor": "x",
            "scaleratio": 1.0,
            "gridcolor": pal["grid"],
            "zerolinecolor": pal["zero_line"],
            "tickfont": {"color": pal["text"], "size": 11},
            "title": {"font": {"color": pal["text"], "size": 12}},
        },
        height=600,
        template=pal["plotly_template"],
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        font={"family": font_family, "color": pal["text"], "size": 12},
        dragmode="pan",
        hovermode="closest",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": pal["text"]},
        },
        margin={"l": 60, "r": 25, "t": 95, "b": 55},
    )
    return fig