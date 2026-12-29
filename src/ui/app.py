"""Interactive bilingual (FA/EN) Dark/Light 3-D & 2-D Streamlit dashboard for project-sound.

Launch from the project root with:
    streamlit run src/ui/app.py
"""

from __future__ import annotations

import csv
import io
import numpy as np
import streamlit as st

from src.config.defaults import (
    DRY_ADIABATIC_LAPSE_RATE_K_M,
    GROUND_FLOW_RESISTIVITY_PRESETS_PA_S_M2,
    ROUGHNESS_LENGTH_PRESETS_M,
    STANDARD_OCTAVE_BANDS_HZ,
    WILSON_2015_REGIMES,
)
from src.core import AcousticSimulationError, AtmosphereConfig, SourceConfig, WindConfig
from src.shadow_zone import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    UncertaintyConfig,
    analyze_probe_uncertainty,
    estimate_upwind_caustic_and_shadow,
    probe_receiver_point,
)
from src.source import PointSoundSource, energetic_sum_db
from src.ui.i18n import Language, ThemeMode, get_theme_palette, localize_warning, tr, tr_option
from src.ui.plot_2d import (
    compute_upwind_downwind_physics,
    plot_atmosphere_profiles,
    plot_probe_spectrum,
    plot_sensitivity_tornado,
    plot_shadow_slice_2d,
    plot_uncertainty_boundary_band,
    plot_upwind_downwind_section,
    probe_wind_axis_offsets_m,
)
from src.ui.plot_3d import compute_3d_scene_data, render_3d_viewport_html
from src.ui.plot_topdown import plot_topdown_shadow_map
from src.wind import StratifiedAtmosphere, from_harmonoise_class, from_wilson_regime

PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

_DEFAULTS: dict[str, object] = {
    "ui_lang": "en",
    "ui_theme": "light",
    "src_x": 0.0,
    "src_y": 0.0,
    "src_z": 5.0,
    "src_lw": 105.0,
    "q_dir": 1.0,
    "atm_mode": "custom",
    "harm_wind_class": "W3",
    "harm_stab_class": "S3",
    "wilson_regime": "high_wind_neutral",
    "wind_profile": "log_continuous",
    "wind_speed": 6.0,
    "wind_dir": 0.0,
    "wind_conv": "to",
    "roughness_name": "grassland",
    "temp_profile": "constant",
    "temp_grad": DRY_ADIABATIC_LAPSE_RATE_K_M,
    "ground_temp": 15.0,
    "rel_hum": 60.0,
    "include_ground": True,
    "ground_model": "miki",
    "ground_name": "soft_field_hofmann",
    "shadow_model": "hofmann_2005",
    "max_range": 600.0,
    "max_height": 100.0,
    "rx": -250.0,
    "ry": 0.0,
    "rz": 2.0,
}

_BASE_PRESET: dict[str, object] = {
    "src_x": 0.0,
    "src_y": 0.0,
    "src_z": 5.0,
    "src_lw": 105.0,
    "q_dir": 1.0,
    "atm_mode": "custom",
    "harm_wind_class": "W3",
    "harm_stab_class": "S3",
    "wilson_regime": "high_wind_neutral",
    "wind_profile": "log_continuous",
    "wind_speed": 6.0,
    "wind_dir": 0.0,
    "wind_conv": "to",
    "roughness_name": "grassland",
    "temp_profile": "constant",
    "temp_grad": DRY_ADIABATIC_LAPSE_RATE_K_M,
    "ground_temp": 15.0,
    "rel_hum": 60.0,
    "include_ground": True,
    "ground_model": "miki",
    "ground_name": "soft_field_hofmann",
    "shadow_model": "hofmann_2005",
    "max_range": 600.0,
    "max_height": 100.0,
    "rx": -250.0,
    "ry": 0.0,
    "rz": 2.0,
}

_PRESETS: dict[str, dict[str, object]] = {
    "calm": {**_BASE_PRESET, "wind_profile": "zero", "wind_speed": 0.0},
    "standard": {**_BASE_PRESET},
    "turbine": {
        **_BASE_PRESET,
        "src_z": 75.0,
        "wind_speed": 5.0,
        "roughness_name": "suburban_village",
        "ground_temp": 10.0,
        "max_range": 1100.0,
        "max_height": 160.0,
        "rx": -750.0,
        "rz": 4.0,
    },
    "hofmann": {
        **_BASE_PRESET,
        "src_z": 2.0,
        "wind_speed": 4.6,
        "max_range": 250.0,
        "max_height": 45.0,
        "rx": -150.0,
    },
    "inversion": {
        **_BASE_PRESET,
        "wind_profile": "zero",
        "wind_speed": 0.0,
        "temp_profile": "linear",
        "temp_grad": 0.04,
        "ground_temp": 5.0,
        "rel_hum": 80.0,
    },
}


def _init_session_state() -> None:
    for key, val in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_widget_mirrors() -> None:
    st.session_state["_widget_ver"] = int(st.session_state.get("_widget_ver", 0)) + 1
    for k in [k for k in st.session_state if k.startswith("_sel_")]:
        del st.session_state[k]


def _toggle_language() -> None:
    st.session_state["ui_lang"] = "en" if st.session_state["ui_lang"] == "fa" else "fa"
    _clear_widget_mirrors()


def _toggle_theme() -> None:
    st.session_state["ui_theme"] = "light" if st.session_state["ui_theme"] == "dark" else "dark"


def _apply_preset(preset_key: str) -> None:
    for key, val in _PRESETS[preset_key].items():
        st.session_state[key] = val
    _clear_widget_mirrors()


def _localized_selectbox(
    label: str,
    group: str,
    codes: list[str],
    state_key: str,
    lang: Language,
    *,
    disabled: bool = False,
) -> str:
    """Render a localized selectbox that strictly stores and returns canonical internal codes."""
    current = st.session_state.get(state_key, codes[0])
    if current not in codes:
        resolved = codes[0]
        for lg in ("en", "fa"):
            for c in codes:
                if tr_option(lg, group, c) == current:
                    resolved = c
                    break
        current = resolved
        st.session_state[state_key] = current

    labels = [tr_option(lang, group, c) for c in codes]
    idx = codes.index(current)
    ver = int(st.session_state.get("_widget_ver", 0))
    selected_label = st.selectbox(
        label,
        options=labels,
        index=idx,
        disabled=disabled,
        key=f"_sel_{state_key}_{lang}_{ver}",
    )
    selected_code = codes[labels.index(selected_label)] if selected_label in labels else current
    st.session_state[state_key] = selected_code
    return selected_code


def _render_html_viewport(html_str: str, height_px: int) -> None:
    """Render the 3-D viewport using st.iframe on Streamlit 1.50+ (zero deprecation warnings)."""
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height_px)
    else:
        import streamlit.components.v1 as components

        components.html(html_str, height=height_px, scrolling=False)


def _inject_theme_and_direction_css(theme: ThemeMode, lang: Language) -> None:
    """Inject clean theme & RTL/LTR CSS WITHOUT ever overriding Streamlit Material Symbols icon fonts."""
    pal = get_theme_palette(theme)
    is_rtl = lang == "fa"
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    font_family = "'Vazirmatn', Tahoma, 'Segoe UI', sans-serif" if is_rtl else "'Inter', 'Segoe UI', sans-serif"

    rtl_sidebar_css = (
        """
        [data-testid="stAppViewContainer"] {
            flex-direction: row-reverse !important;
        }
        [data-testid="stSidebar"] {
            border-inline-start: 1px solid """ + pal["border"] + """ !important;
            border-inline-end: none !important;
        }
        """
        if is_rtl
        else f"""
        [data-testid="stAppViewContainer"] {{
            flex-direction: row !important;
        }}
        [data-testid="stSidebar"] {{
            border-inline-end: 1px solid {pal['border']} !important;
            border-inline-start: none !important;
        }}
        """
    )

    st.markdown(
        f"""
        <style>
        :root, .stApp, [data-testid="stAppViewContainer"] {{
            --text-color: {pal['text']};
            --background-color: {pal['paper_bg']};
            --secondary-background-color: {pal['sidebar_bg']};
            background-color: {pal['paper_bg']} !important;
            color: {pal['text']} !important;
        }}
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"] {{
            color: {pal['muted']} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {pal['paper_bg']} !important;
        }}

        {rtl_sidebar_css}

        [data-testid="stMainBlockContainer"],
        [data-testid="stSidebarContent"],
        .stTabs [data-baseweb="tab-list"],
        [data-testid="stMetric"],
        [data-testid="stAlert"] {{
            direction: {direction} !important;
            text-align: {align} !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            justify-content: flex-start !important;
            gap: 8px;
            border-bottom: 1px solid {pal['border']};
            padding-bottom: 6px;
        }}

        [data-testid="stSidebar"] {{
            background-color: {pal['sidebar_bg']} !important;
        }}

        /* Target text nodes ONLY — NEVER override generic `span` or Material Symbols icon fonts */
        .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stExpander"] summary p,
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"],
        [data-testid="stRadio"] label p,
        [data-testid="stCheckbox"] label p,
        .stTabs button p,
        .stButton button p {{
            color: {pal['text']} !important;
            font-family: {font_family} !important;
        }}

        /* Fix Dark Mode expander header & body contrast */
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary {{
            background-color: {pal['card_bg']} !important;
            color: {pal['text']} !important;
            border-color: {pal['border']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            background-color: {pal['plot_bg']} !important;
        }}
        [data-testid="stExpander"] summary svg {{
            fill: {pal['text']} !important;
            color: {pal['text']} !important;
        }}

        [data-testid="stCaptionContainer"] p {{
            color: {pal['muted']} !important;
            font-family: {font_family} !important;
        }}

        [data-testid="stIconMaterial"], .material-symbols-rounded {{
            font-family: "Material Symbols Rounded" !important;
            direction: ltr !important;
        }}

        [data-testid="stMetric"] {{
            background-color: {pal['card_bg']};
            border: 1px solid {pal['border']};
            border-radius: 14px;
            padding: 12px 16px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.10);
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.38rem !important;
            line-height: 1.3 !important;
            direction: ltr !important;
            unicode-bidi: isolate !important;
            text-align: {align} !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
        }}

        [data-baseweb="tab"],
        button[role="tab"],
        .stTabs button[data-baseweb="tab"] {{
            background-color: {pal['card_bg']} !important;
            border: 1px solid {pal['border']} !important;
            border-radius: 10px !important;
            padding: 8px 16px !important;
            color: {pal['text']} !important;
            -webkit-text-fill-color: {pal['text']} !important;
            opacity: 1 !important;
        }}
        [data-baseweb="tab"] *,
        button[role="tab"] *,
        .stTabs button[data-baseweb="tab"] *,
        .stTabs button[data-baseweb="tab"] p {{
            color: {pal['text']} !important;
            -webkit-text-fill-color: {pal['text']} !important;
            opacity: 1 !important;
        }}
        [data-baseweb="tab"][aria-selected="true"],
        button[role="tab"][aria-selected="true"],
        .stTabs button[data-baseweb="tab"][aria-selected="true"] {{
            border-color: {pal['accent_blue']} !important;
            background-color: {pal['plot_bg']} !important;
        }}
        [data-baseweb="tab"][aria-selected="true"] *,
        button[role="tab"][aria-selected="true"] * {{
            font-weight: 700 !important;
        }}
        .stTabs [data-testid="stTabScrollButton"],
        .stTabs button[aria-label*="Scroll"] {{
            background-color: {pal['card_bg']} !important;
            color: {pal['text']} !important;
            border: 1px solid {pal['border']} !important;
        }}

        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 999px;
            border: 1px solid {pal['border']} !important;
            background-color: {pal['card_bg']} !important;
            color: {pal['text']} !important;
            padding: 0.42rem 1rem;
            transition: all 0.16s ease;
        }}
        .stDownloadButton > button p {{
            color: {pal['text']} !important;
            font-family: {font_family} !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: {pal['accent_blue']} !important;
            transform: translateY(-1px);
        }}

        .js-plotly-plot, .plotly, .plot-container, iframe, [data-baseweb="slider"] {{
            direction: ltr !important;
        }}
        input[type="number"] {{
            direction: ltr !important;
            text-align: left !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_atmosphere(atm_params: tuple[object, ...]) -> StratifiedAtmosphere:
    """Build StratifiedAtmosphere from a hashable cache tuple."""
    (
        atm_mode,
        harm_wc,
        harm_sc,
        wilson_reg,
        temp_profile,
        temp_grad,
        ground_temp,
        rel_hum,
        z0,
        wind_profile,
        wind_speed,
        wind_dir,
        wind_conv,
    ) = atm_params
    if atm_mode == "harmonoise":
        return from_harmonoise_class(
            str(harm_wc),
            str(harm_sc),
            wind_direction_deg=float(wind_dir),  # type: ignore[arg-type]
            direction_convention=str(wind_conv),  # type: ignore[arg-type]
            roughness_length_m=float(z0),  # type: ignore[arg-type]
            relative_humidity_pct=float(rel_hum),  # type: ignore[arg-type]
        )
    if atm_mode == "wilson":
        return from_wilson_regime(
            str(wilson_reg),
            wind_direction_deg=float(wind_dir),  # type: ignore[arg-type]
            direction_convention=str(wind_conv),  # type: ignore[arg-type]
            roughness_length_m=float(z0),  # type: ignore[arg-type]
            ground_temp_c=float(ground_temp),  # type: ignore[arg-type]
            relative_humidity_pct=float(rel_hum),  # type: ignore[arg-type]
        )
    return StratifiedAtmosphere(
        AtmosphereConfig(
            temp_profile_type=str(temp_profile),  # type: ignore[arg-type]
            ground_temp_c=float(ground_temp),  # type: ignore[arg-type]
            temp_gradient_k_m=float(temp_grad),  # type: ignore[arg-type]
            relative_humidity_pct=float(rel_hum),  # type: ignore[arg-type]
            roughness_length_m=float(z0),  # type: ignore[arg-type]
        ),
        WindConfig(
            profile_type=str(wind_profile),  # type: ignore[arg-type]
            speed_ref_m_s=float(wind_speed),  # type: ignore[arg-type]
            ref_height_m=10.0,
            direction_deg=float(wind_dir),  # type: ignore[arg-type]
            direction_convention=str(wind_conv),  # type: ignore[arg-type]
            roughness_length_m=float(z0),  # type: ignore[arg-type]
        ),
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_probe(
    src_xyz: tuple[float, float, float],
    src_lw: float,
    q_dir: float,
    atm_params: tuple[object, ...],
    receiver_xyz: tuple[float, float, float],
    shadow_model: str,
    max_range: float,
    include_ground: bool,
    sigma_e: float,
    ground_model: str,
) -> object:
    atm = _build_atmosphere(atm_params)
    freqs = np.array(STANDARD_OCTAVE_BANDS_HZ, dtype=np.float64)
    src = PointSoundSource(
        SourceConfig(
            position_xyz=src_xyz,
            sound_power_level_db=src_lw,
            frequencies_hz=freqs,
            directivity_factor=q_dir,
        )
    )
    sh_cfg = ShadowZoneConfig(max_range_m=max_range, n_range_samples=220, n_envelope_rays=52, dt_s=0.02)
    return probe_receiver_point(
        src,
        atm,
        receiver_xyz,
        shadow_model=shadow_model,  # type: ignore[arg-type]
        detector_config=sh_cfg,
        include_ground_effect=include_ground,
        ground_flow_resistivity_pa_s_m2=sigma_e,
        ground_model=ground_model,  # type: ignore[arg-type]
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_topdown_map(
    src_xyz: tuple[float, float, float],
    atm_params: tuple[object, ...],
    rz: float,
    n_az: int,
    max_range: float,
    n_range_samples: int,
    n_envelope_rays: int,
    dt_s: float,
) -> object:
    atm = _build_atmosphere(atm_params)
    return ShadowZoneDetector(atm).detect_topdown_map(
        src_xyz,
        receiver_height_m=rz,
        n_azimuths=n_az,
        config=ShadowZoneConfig(
            max_range_m=max_range,
            n_range_samples=n_range_samples,
            n_envelope_rays=n_envelope_rays,
            dt_s=dt_s,
        ),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_3d_scene_base(
    src_xyz: tuple[float, float, float],
    atm_params: tuple[object, ...],
    max_range: float,
    max_height: float,
) -> dict[str, object]:
    """Cached 3-D wavefield & shadow canopy (independent of probe height rz;
    compute_3d_scene_data uses only per-slice touchdown_range_m and boundary_heights_m).
    """
    atm = _build_atmosphere(atm_params)
    td_3d = ShadowZoneDetector(atm).detect_topdown_map(
        src_xyz,
        receiver_height_m=2.0,  # placeholder: 3-D canopy mesh is independent of receiver height
        n_azimuths=36,
        config=ShadowZoneConfig(max_range_m=max_range, n_range_samples=100, n_envelope_rays=34, dt_s=0.03),
    )
    return compute_3d_scene_data(
        src_xyz,
        atm,
        topdown_map=td_3d,
        probe=None,
        max_range_m=max_range,
        max_height_m=max_height,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_2d_wind_physics(
    src_xyz: tuple[float, float, float],
    atm_params: tuple[object, ...],
    max_range: float,
) -> object:
    """Cache pure RK4 2-D wind-axis slices & rays (independent of theme, lang, and probe)."""
    atm = _build_atmosphere(atm_params)
    sh_cfg = ShadowZoneConfig(max_range_m=max_range, n_range_samples=220, n_envelope_rays=52, dt_s=0.02)
    return compute_upwind_downwind_physics(
        src_xyz, atm, max_range_m=max_range, slice_config=sh_cfg
    )


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_probe_slice(
    src_xyz: tuple[float, float, float],
    atm_params: tuple[object, ...],
    az_deg_rounded: float,
    slice_max: float,
) -> object:
    """Cache exact probe-azimuth vertical slice (independent of theme and lang)."""
    atm = _build_atmosphere(atm_params)
    slice_cfg = ShadowZoneConfig(
        max_range_m=slice_max, n_range_samples=220, n_envelope_rays=52, dt_s=0.02
    )
    return ShadowZoneDetector(atm).detect_slice(src_xyz, az_deg_rounded, config=slice_cfg)


def _rows_to_csv_bytes(rows: list[dict[str, object]]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def main() -> None:
    _init_session_state()

    lang: Language = st.session_state["ui_lang"]
    theme: ThemeMode = st.session_state["ui_theme"]

    st.set_page_config(
        page_title=tr(lang, "page_title"),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme_and_direction_css(theme, lang)

    # Top Header Bar with clean 1-click Language & Theme toggle buttons
    h_title, h_lang, h_theme = st.columns([5.6, 1.2, 1.2], vertical_alignment="center")
    with h_title:
        st.title(tr(lang, "app_title"))
        st.caption(tr(lang, "app_caption"))
    with h_lang:
        st.button(tr(lang, "toggle_lang_btn"), on_click=_toggle_language, width="stretch")
    with h_theme:
        theme_lbl = (
            tr(lang, "toggle_theme_to_light") if theme == "dark" else tr(lang, "toggle_theme_to_dark")
        )
        st.button(theme_lbl, on_click=_toggle_theme, width="stretch")

    # Quick scenario preset bar (5 canonical acoustic scenarios)
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.button(tr(lang, "preset_calm"), on_click=_apply_preset, args=("calm",), width="stretch")
    p2.button(tr(lang, "preset_standard"), on_click=_apply_preset, args=("standard",), width="stretch")
    p3.button(tr(lang, "preset_turbine"), on_click=_apply_preset, args=("turbine",), width="stretch")
    p4.button(tr(lang, "preset_hofmann"), on_click=_apply_preset, args=("hofmann",), width="stretch")
    p5.button(tr(lang, "preset_inversion"), on_click=_apply_preset, args=("inversion",), width="stretch")

    # Sidebar: Structured physics controls
    with st.sidebar:
        with st.expander(tr(lang, "sec_source"), expanded=True):
            sc1, sc2 = st.columns(2)
            src_x = sc1.number_input(tr(lang, "src_x"), step=25.0, key="src_x")
            src_y = sc2.number_input(tr(lang, "src_y"), step=25.0, key="src_y")
            src_z = st.slider(tr(lang, "src_z"), 0.5, 250.0, step=0.5, key="src_z")
            src_lw = st.slider(tr(lang, "src_lw"), 60.0, 140.0, step=1.0, key="src_lw")
            q_dir = st.slider(tr(lang, "q_dir"), 0.5, 4.0, step=0.1, key="q_dir")

        with st.expander(tr(lang, "sec_wind"), expanded=True):
            atm_mode = _localized_selectbox(
                tr(lang, "atm_mode"),
                "atm_mode",
                ["custom", "harmonoise", "wilson"],
                "atm_mode",
                lang,
            )
            harm_wc = str(st.session_state.get("harm_wind_class", "W3"))
            harm_sc = str(st.session_state.get("harm_stab_class", "S3"))
            wilson_reg = str(st.session_state.get("wilson_regime", "high_wind_neutral"))
            wind_profile = str(st.session_state.get("wind_profile", "log_continuous"))
            wind_speed = float(st.session_state.get("wind_speed", 6.0))
            temp_profile = str(st.session_state.get("temp_profile", "constant"))
            temp_grad = float(st.session_state.get("temp_grad", DRY_ADIABATIC_LAPSE_RATE_K_M))
            ground_temp = float(st.session_state.get("ground_temp", 15.0))

            if atm_mode == "harmonoise":
                hc1, hc2 = st.columns(2)
                harm_wc = hc1.selectbox(
                    tr(lang, "harm_wind_class"),
                    ["W1", "W2", "W3", "W4", "W5"],
                    key="harm_wind_class",
                )
                harm_sc = hc2.selectbox(
                    tr(lang, "harm_stab_class"),
                    ["S1", "S2", "S3", "S4", "S5"],
                    key="harm_stab_class",
                )
            elif atm_mode == "wilson":
                wilson_reg = _localized_selectbox(
                    tr(lang, "wilson_regime"),
                    "wilson_regime",
                    list(WILSON_2015_REGIMES.keys()),
                    "wilson_regime",
                    lang,
                )
            else:
                wind_profile = _localized_selectbox(
                    tr(lang, "wind_profile"),
                    "wind_profile",
                    ["log_continuous", "linear", "log_clamped", "constant", "zero"],
                    "wind_profile",
                    lang,
                )
                wind_speed = st.slider(tr(lang, "wind_speed"), 0.0, 20.0, step=0.5, key="wind_speed")

            wind_conv = _localized_selectbox(
                tr(lang, "wind_conv"),
                "wind_conv",
                ["to", "from_meteo"],
                "wind_conv",
                lang,
            )
            wind_dir_lbl = tr(lang, "wind_dir_from") if wind_conv == "from_meteo" else tr(lang, "wind_dir")
            wind_dir = st.slider(wind_dir_lbl, 0.0, 355.0, step=5.0, key="wind_dir")
            roughness_name = _localized_selectbox(
                tr(lang, "roughness"),
                "roughness",
                list(ROUGHNESS_LENGTH_PRESETS_M.keys()),
                "roughness_name",
                lang,
            )
            z0 = ROUGHNESS_LENGTH_PRESETS_M[roughness_name]

            if atm_mode == "custom":
                temp_profile = _localized_selectbox(
                    tr(lang, "temp_profile"),
                    "temp_profile",
                    ["constant", "linear", "isa"],
                    "temp_profile",
                    lang,
                )
                if temp_profile == "linear":
                    temp_grad = st.slider(
                        tr(lang, "temp_grad"),
                        -0.05,
                        0.08,
                        step=0.002,
                        format="%.3f",
                        key="temp_grad",
                    )
                ground_temp = st.slider(
                    tr(lang, "ground_temp"),
                    -10.0,
                    40.0,
                    step=1.0,
                    key="ground_temp",
                    disabled=(temp_profile == "isa"),
                )
            elif atm_mode == "wilson":
                ground_temp = st.slider(tr(lang, "ground_temp"), -10.0, 40.0, step=1.0, key="ground_temp")

            rel_hum = st.slider(tr(lang, "rel_hum"), 10.0, 100.0, step=5.0, key="rel_hum")

        with st.expander(tr(lang, "sec_ground"), expanded=False):
            include_ground = st.checkbox(tr(lang, "include_ground"), key="include_ground")
            ground_model = _localized_selectbox(
                tr(lang, "ground_model"),
                "ground_model",
                ["miki", "delany_bazley"],
                "ground_model",
                lang,
                disabled=not include_ground,
            )
            ground_name = _localized_selectbox(
                tr(lang, "ground_preset"),
                "ground_preset",
                list(GROUND_FLOW_RESISTIVITY_PRESETS_PA_S_M2.keys()),
                "ground_name",
                lang,
                disabled=not include_ground,
            )
            sigma_e = GROUND_FLOW_RESISTIVITY_PRESETS_PA_S_M2[ground_name]
            shadow_model = _localized_selectbox(
                tr(lang, "shadow_model"),
                "shadow_model",
                ["hofmann_2005", "harmonoise_cap", "geometric"],
                "shadow_model",
                lang,
            )

        with st.expander(tr(lang, "sec_probe"), expanded=True):
            max_range = st.slider(tr(lang, "max_range"), 200.0, 2000.0, step=50.0, key="max_range")
            max_height = st.slider(tr(lang, "max_height"), 20.0, 350.0, step=10.0, key="max_height")
            pr1, pr2 = st.columns(2)
            rx = pr1.number_input(tr(lang, "probe_x"), step=25.0, key="rx")
            ry = pr2.number_input(tr(lang, "probe_y"), step=25.0, key="ry")
            rz = st.number_input(tr(lang, "probe_z"), min_value=0.0, step=0.5, key="rz")

    # Build physics engine with graceful error handling (never crash UI on extreme slider combos)
    atm_params = (
        atm_mode,
        harm_wc,
        harm_sc,
        wilson_reg,
        temp_profile,
        temp_grad,
        ground_temp,
        rel_hum,
        z0,
        wind_profile,
        wind_speed,
        wind_dir,
        wind_conv,
    )
    freqs = np.array(STANDARD_OCTAVE_BANDS_HZ, dtype=np.float64)
    try:
        atm = _build_atmosphere(atm_params)
        src = PointSoundSource(
            SourceConfig(
                position_xyz=(src_x, src_y, src_z),
                sound_power_level_db=src_lw,
                frequencies_hz=freqs,
                directivity_factor=q_dir,
            )
        )
        probe = _cached_probe(
            src.position_xyz,
            src_lw,
            q_dir,
            atm_params,
            (rx, ry, rz),
            shadow_model,
            max_range,
            include_ground,
            sigma_e,
            ground_model,
        )
    except AcousticSimulationError as exc:
        st.error(f"⚠️ {tr(lang, 'sim_error_prefix')}: {exc}")
        st.stop()

    # KPI Banner
    st.markdown("")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        tr(lang, "kpi_status"),
        tr(lang, "status_shadow") if probe.in_shadow_zone else tr(lang, "status_lit"),
    )
    col2.metric(
        tr(lang, "kpi_range"),
        f"{probe.horizontal_range_m:.1f} m ({probe.azimuth_deg:.0f}°)",
    )
    col3.metric(
        tr(lang, "kpi_boundary"),
        f"{probe.shadow_boundary_height_m:.2f} m"
        if probe.shadow_boundary_height_m is not None
        else tr(lang, "none_val"),
    )
    col4.metric(tr(lang, "kpi_spl"), f"{energetic_sum_db(probe.estimated_spl_db):.1f} dB")

    # Tabs: 3-D Live Viewport is FIRST
    tab_3d, tab_2d, tab_top, tab_probe, tab_unc = st.tabs(
        [
            tr(lang, "tab_3d"),
            tr(lang, "tab_2d"),
            tr(lang, "tab_top"),
            tr(lang, "tab_probe"),
            tr(lang, "tab_unc"),
        ]
    )

    with tab_3d:
        try:
            base_scene = _cached_3d_scene_base(
                src.position_xyz,
                atm_params,
                max_range,
                max_height,
            )
            scene_data = {
                **base_scene,
                "probe": {
                    "x": round(probe.point_xyz[0], 1),
                    "y": round(probe.point_xyz[1], 1),
                    "z": round(probe.point_xyz[2], 1),
                    "in_shadow": bool(probe.in_shadow_zone),
                    "spl": round(energetic_sum_db(probe.estimated_spl_db), 1),
                    "range": round(probe.horizontal_range_m, 1),
                },
            }
            html_3d = render_3d_viewport_html(scene_data, theme=theme, lang=lang, height_px=650)
            _render_html_viewport(html_3d, height_px=660)
        except AcousticSimulationError as exc:
            st.error(f"⚠️ {tr(lang, 'sim_error_prefix')}: {exc}")

    with tab_2d:
        st.caption(f"💡 {tr(lang, 'scroll_tip')}")
        _, cross_m = probe_wind_axis_offsets_m(src.position_xyz, probe, atm)
        view_options = [tr(lang, "view_wind_axis"), tr(lang, "view_probe_slice")]
        view_mode = st.radio(tr(lang, "view_mode"), view_options, horizontal=True)

        if view_mode == view_options[0] and abs(cross_m) > 1.0:
            st.info(tr(lang, "off_axis_info", cross=abs(cross_m)))

        try:
            left, right = st.columns([2.6, 1.3], gap="medium")
            with left:
                if view_mode == view_options[0]:
                    phys_2d = _cached_2d_wind_physics(src.position_xyz, atm_params, max_range)
                    fig_2d = plot_upwind_downwind_section(
                        src.position_xyz,
                        atm,
                        max_range_m=max_range,
                        max_height_m=max_height,
                        probe=probe,
                        precomputed_physics=phys_2d,  # type: ignore[arg-type]
                        theme=theme,
                        lang=lang,
                    )
                else:
                    slice_max = round(max(max_range, probe.horizontal_range_m * 1.12), 1)
                    probe_slice = _cached_probe_slice(
                        src.position_xyz, atm_params, round(probe.azimuth_deg, 2), slice_max
                    )
                    fig_2d = plot_shadow_slice_2d(
                        probe_slice,  # type: ignore[arg-type]
                        src.position_xyz,
                        probe=probe,
                        max_height_m=max_height,
                        theme=theme,
                        lang=lang,
                    )
                st.plotly_chart(fig_2d, width="stretch", config=PLOTLY_CONFIG)
            with right:
                fig_prof = plot_atmosphere_profiles(atm, max_height_m=max_height, theme=theme, lang=lang)
                st.plotly_chart(fig_prof, width="stretch", config=PLOTLY_CONFIG)
        except AcousticSimulationError as exc:
            st.error(f"⚠️ {tr(lang, 'sim_error_prefix')}: {exc}")

    with tab_top:
        n_az = st.slider(tr(lang, "az_res"), 12, 72, 48, step=6)
        try:
            td_map = _cached_topdown_map(
                src.position_xyz,
                atm_params,
                rz,
                n_az,
                max_range,
                160,
                40,
                0.025,
            )
            fig_top = plot_topdown_shadow_map(
                td_map,
                atm.wind.to_azimuth_deg,
                wind_speed_10m_m_s=float(atm.wind.speed_m_s(10.0, warn_validity=False)),
                max_range_m=max_range,
                probe=probe,
                theme=theme,
                lang=lang,
            )
            st.plotly_chart(fig_top, width="stretch", config=PLOTLY_CONFIG)
        except AcousticSimulationError as exc:
            st.error(f"⚠️ {tr(lang, 'sim_error_prefix')}: {exc}")

    with tab_probe:
        st.subheader(tr(lang, "probe_sub", rx=rx, ry=ry, rz=rz))
        fig_spec = plot_probe_spectrum(freqs, probe, theme=theme, lang=lang)
        st.plotly_chart(fig_spec, width="stretch", config=PLOTLY_CONFIG)

        rows = []
        for i, f_hz in enumerate(freqs):
            gr_val = float(probe.ground_effect_db[i]) if probe.ground_effect_db is not None else 0.0
            sh_loss = float(probe.shadow_excess_db[i]) if probe.shadow_excess_db is not None else 0.0
            rows.append(
                {
                    tr(lang, "col_freq"): int(f_hz),
                    tr(lang, "col_free"): round(float(probe.free_field_spl_db[i]), 2),
                    tr(lang, "col_air"): round(float(probe.air_absorption_db[i]), 2),
                    tr(lang, "col_ground"): round(gr_val, 2),
                    tr(lang, "col_shadow"): round(sh_loss, 2),
                    tr(lang, "col_est"): round(float(probe.estimated_spl_db[i]), 2),
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)
        st.download_button(
            label=tr(lang, "download_spec_csv"),
            data=_rows_to_csv_bytes(rows),
            file_name="project_sound_spectrum.csv",
            mime="text/csv",
        )

        if probe.in_shadow_zone and probe.limiting_ray_dR_m is not None:
            st.info(
                tr(
                    lang,
                    "limiting_info",
                    dr=probe.limiting_ray_dR_m,
                    dx=probe.limiting_ray_dX_m,
                    lr=probe.limiting_ray_lR_m,
                )
            )

        v10_eff = float(atm.wind.speed_m_s(10.0, warn_validity=False))
        is_neutral_atm = (
            (atm_mode == "custom" and temp_profile == "constant")
            or (
                atm_mode == "custom"
                and temp_profile == "linear"
                and abs(temp_grad - DRY_ADIABATIC_LAPSE_RATE_K_M) <= 0.002
            )
            or (atm_mode == "harmonoise" and harm_sc == "S3")
            or (atm_mode == "wilson" and wilson_reg in ("high_wind_neutral", "low_wind_cloudy"))
        )
        if (
            is_neutral_atm
            and src_z >= 25.0
            and v10_eff >= 1.0
            and atm.wind_config.profile_type in ("log_continuous", "log_clamped", "loglin")
        ):
            est = estimate_upwind_caustic_and_shadow(v10_eff, z0, src_z, warn_validity=False)
            if est.in_validity_range:
                st.info(
                    tr(
                        lang,
                        "caustic_info",
                        start=est.upwind_start_range_m,
                        width=est.spatial_extent_m,
                        onset=est.approx_shadow_range_m,
                    )
                )
            for w_msg in est.warnings:
                st.warning(localize_warning(w_msg, lang))

        if probe.warnings:
            for msg in probe.warnings:
                st.warning(localize_warning(msg, lang))

    with tab_unc:
        st.subheader(tr(lang, "unc_sub"))
        u_col1, u_col2, u_col3, u_col4, u_col5 = st.columns(5)
        n_lhs = u_col1.slider(tr(lang, "lhs_samples"), 16, 64, 24, step=8)
        std_v = u_col2.slider(tr(lang, "std_v"), 0.0, 4.0, 1.0, step=0.25)
        std_dir = u_col3.slider(tr(lang, "std_dir"), 0.0, 45.0, 15.0, step=5.0)
        std_z0 = u_col4.slider(tr(lang, "std_z0"), 0, 50, 20, step=5) / 100.0
        std_t = u_col5.slider(tr(lang, "std_t"), 0.0, 5.0, 1.5, step=0.5)

        lhs_param_key = (
            src.position_xyz,
            src_lw,
            q_dir,
            atm_params,
            (rx, ry, rz),
            shadow_model,
            include_ground,
            sigma_e,
            ground_model,
            max_range,
            n_lhs,
            std_v,
            std_dir,
            std_z0,
            std_t,
        )

        if st.button(tr(lang, "run_lhs"), type="primary"):
            try:
                with st.spinner(tr(lang, "lhs_spinner", n=n_lhs)):
                    u_res = analyze_probe_uncertainty(
                        src,
                        atm,
                        (rx, ry, rz),
                        uncertainty_config=UncertaintyConfig(
                            n_samples=n_lhs,
                            wind_speed_std_m_s=std_v,
                            wind_direction_std_deg=std_dir,
                            roughness_rel_std=std_z0,
                            ground_temp_std_c=std_t,
                        ),
                        shadow_model=shadow_model,
                        include_ground_effect=include_ground,
                        ground_flow_resistivity_pa_s_m2=sigma_e,
                        ground_model=ground_model,
                        max_range_m=max_range,
                    )
                st.session_state["_lhs_result"] = u_res
                st.session_state["_lhs_key"] = lhs_param_key
            except AcousticSimulationError as exc:
                st.error(f"⚠️ {tr(lang, 'sim_error_prefix')}: {exc}")

        u_res_saved = st.session_state.get("_lhs_result")
        if u_res_saved is not None and st.session_state.get("_lhs_key") == lhs_param_key:
            u_res = u_res_saved
            if u_res.n_samples < n_lhs:
                st.warning(
                    tr(
                        lang,
                        "lhs_truncated_warn",
                        dropped=n_lhs - u_res.n_samples,
                        requested=n_lhs,
                        valid=u_res.n_samples,
                    )
                )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(tr(lang, "kpi_sh_prob"), f"{100.0 * u_res.shadow_probability:.1f} %")
            k2.metric(
                tr(lang, "kpi_spl_mean"),
                f"{u_res.overall_spl_mean_db:.1f} ± {u_res.overall_spl_std_db:.2f} dB",
            )
            k3.metric(
                tr(lang, "kpi_spl_p1090"),
                f"{u_res.overall_spl_p10_db:.1f} – {u_res.overall_spl_p90_db:.1f} dB",
            )
            k4.metric(
                tr(lang, "kpi_onset_p1090"),
                f"{u_res.onset_range_p10_m:.0f} – {u_res.onset_range_p90_m:.0f} m"
                if u_res.onset_range_p10_m is not None and u_res.onset_range_p90_m is not None
                else tr(lang, "no_shadow"),
            )
            n_onset = int(getattr(u_res, "n_onset_samples", u_res.n_samples))
            if 0 < n_onset < u_res.n_samples:
                st.caption(
                    tr(
                        lang,
                        "lhs_onset_cond_note",
                        k=n_onset,
                        n=u_res.n_samples,
                    )
                )

            p_left, p_right = st.columns([2.2, 1.3], gap="medium")
            with p_left:
                fig_band = plot_uncertainty_boundary_band(
                    u_res, probe, max_height_m=max_height, theme=theme, lang=lang
                )
                st.plotly_chart(fig_band, width="stretch", config=PLOTLY_CONFIG)
            with p_right:
                fig_sens = plot_sensitivity_tornado(u_res, theme=theme, lang=lang)
                st.plotly_chart(fig_sens, width="stretch", config=PLOTLY_CONFIG)

            lhs_rows = []
            v10_meta = getattr(u_res, "sample_wind_speed_10m_m_s", None)
            has_meta = v10_meta is not None and v10_meta.size == u_res.overall_spl_samples_db.size
            for idx, val in enumerate(u_res.overall_spl_samples_db):
                if has_meta:
                    onset_val = float(u_res.sample_onset_range_m[idx])
                    lhs_rows.append(
                        {
                            "Sample": idx + 1,
                            "Wind_Speed_10m_m_s": round(float(u_res.sample_wind_speed_10m_m_s[idx]), 2),
                            "Wind_Dir_To_deg": round(float(u_res.sample_wind_direction_deg[idx]), 1),
                            "Roughness_z0_m": round(float(u_res.sample_roughness_m[idx]), 4),
                            "Ground_Temp_C": round(float(u_res.sample_ground_temp_c[idx]), 2),
                            "In_Shadow": bool(u_res.sample_in_shadow[idx]),
                            "Shadow_Onset_m": round(onset_val, 1) if np.isfinite(onset_val) else "",
                            "Overall_SPL_dB": round(float(val), 3),
                        }
                    )
                else:
                    lhs_rows.append({"Sample": idx + 1, "Overall_SPL_dB": round(float(val), 3)})
            st.download_button(
                label=tr(lang, "download_lhs_csv"),
                data=_rows_to_csv_bytes(lhs_rows),
                file_name="project_sound_lhs_uncertainty.csv",
                mime="text/csv",
            )
        else:
            st.caption(tr(lang, "lhs_hint"))


if __name__ == "__main__":
    main()