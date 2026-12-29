# Project Sound — 3-D Outdoor Acoustic Propagation & Shadow-Zone Simulator

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-73%20Passed-16a34a)](#verification--validation)
[![GFPE Validation](https://img.shields.io/badge/GFPE%20Validation-5%2F5%20Pass-0284c7)](#verification--validation)
[![Release](https://img.shields.io/badge/Release-v1.0.0-6366f1)](https://github.com/smj359178-oss/project-sound/releases/tag/v1.0.0)

**Project Sound** is a modular, physics-first Python simulation engine and interactive web dashboard for modeling outdoor sound propagation, wind and thermal refraction, finite-impedance ground interference, acoustic shadow zones, and meteorological uncertainty in horizontally stratified moving atmospheres.

The physics engine is completely decoupled from the user interface and can be used either programmatically as a headless Python library or interactively through the bundled Streamlit 3-D/2-D dashboard.

---

## Table of Contents

1. [System Architecture & Data Flow](#system-architecture--data-flow)
2. [Repository Layout & Module Reference](#repository-layout--module-reference)
3. [Coordinate System, Units & Sign Conventions](#coordinate-system-units--sign-conventions)
4. [Physics Pipeline & Implemented Models](#physics-pipeline--implemented-models)
5. [Quick Start](#quick-start)
6. [Programmatic Python API](#programmatic-python-api)
7. [Verification & Validation](#verification--validation)
8. [Developer Guide & Extension Points](#developer-guide--extension-points)
9. [Model Scope, Assumptions & Known Limitations](#model-scope-assumptions--known-limitations)
10. [Scientific References](#scientific-references)

---

## System Architecture & Data Flow

The codebase enforces a **strict unidirectional layered architecture**. Core physics modules have zero dependency on Streamlit, Plotly, or any rendering code:

```text
+-------------------------------------------------------------------+
|  src/config/defaults.py          src/core/schemas.py & exceptions |
|  (SI constants, presets)         (Immutable frozen data contracts)|
+---------------------------------+---------------------------------+
                                  |
                 +----------------+----------------+
                 v                                 v
        +------------------+              +------------------+
        |   src/source/    |              |    src/wind/     |
        | PointSoundSource |              | Wind profiles &  |
        | ISO 9613-1 air   |              | StratifiedAtm.   |
        +--------+---------+              +--------+---------+
                 |                                 |
                 +----------------+----------------+
                                  v
                    +---------------------------+
                    |     src/propagation/      |
                    | 3-D Pierce-RK4 Ray Tracer |
                    | Weyl-Van der Pol Ground   |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |     src/shadow_zone/      |
                    | Lower-Envelope Detector   |
                    | Hofmann / Harmonoise Loss |
                    | Gharbi Caustic Estimator  |
                    | LHS Uncertainty & Sens.   |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |         src/ui/           |
                    | Streamlit 5-Tab Dashboard |
                    | HTML5 Canvas 3-D / Plotly |
                    | EN (LTR) / FA (RTL) i18n  |
                    +---------------------------+
```

### Core Engineering Invariants

- **Strict SI & `float64` Precision:** Every physical quantity internally uses SI units (`m`, `s`, `K`, `Pa`, `Hz`, `rad`, `kg`, `Pa·s/m²`) and IEEE 754 `float64` arrays.
- **Immutable Data Contracts:** All configuration and result objects in `src/core/schemas.py` are frozen dataclasses to guarantee thread/cache safety and prevent silent state mutation across simulation stages.
- **Fail-Fast vs. Warn-Transparent:** Invalid physical inputs (e.g., negative height, non-finite values, receiver coinciding with source) raise `InvalidPhysicsInputError`. Out-of-calibration inputs (e.g., frequencies above Hofmann's `2000 Hz` Table I range) do not crash; instead, they apply physically conservative bounds and emit a `PhysicsValidityWarning` surfaced directly in the API result and UI.
- **Headless Separation:** No physics equations exist inside `src/ui/`, and no UI library is imported inside `src/config/`, `src/core/`, `src/source/`, `src/wind/`, `src/propagation/`, or `src/shadow_zone/`.

---

## Repository Layout & Module Reference

```text
project-sound/
├── main.py                              # Standalone CLI demo & static HTML report exporter
├── pyproject.toml                       # PEP 621 package metadata & pytest configuration
├── requirements.txt                     # Pinned runtime dependencies (Streamlit Cloud ready)
├── src/
│   ├── config/
│   │   └── defaults.py                  # SI constants, ISO octave bands, Harmonoise & Wilson tables
│   ├── core/
│   │   ├── schemas.py                   # Frozen dataclasses (configs, ray/shadow/probe/LHS results)
│   │   └── exceptions.py                # AcousticSimulationError, InvalidPhysicsInputError & PhysicsValidityWarning
│   ├── source/
│   │   ├── sound_source.py              # PointSoundSource, free-field spreading, energetic dB sum
│   │   └── air_absorption.py            # ISO 9613-1:1993 pure-tone & path-integrated absorption
│   ├── wind/
│   │   ├── profiles.py                  # Vertical wind profiles (log, linear, MOST loglin, tabulated)
│   │   └── atmosphere.py                # StratifiedAtmosphere, Harmonoise classes & Wilson regimes
│   ├── propagation/
│   │   ├── ray_tracer.py                # 3-D Pierce-RK4 ray tracer & Blokhintzev spreading invariant
│   │   ├── analytical.py                # Closed-form circular ray & linear shadow-zone oracles
│   │   └── ground_effect.py             # Weyl-Van der Pol spherical reflection (Miki / Delany-Bazley)
│   ├── shadow_zone/
│   │   ├── detector.py                  # Lower-envelope 2-D/360° shadow detector & limiting ray (dR, dX, lR)
│   │   ├── attenuation.py               # Hofmann 2005, Harmonoise 15 dB cap, unified probe_receiver_point
│   │   ├── elevated_upwind.py           # Gharbi et al. (2026) elevated-source upwind caustic estimator
│   │   └── uncertainty.py               # Stratified LHS sampling, P10/P50/P90 stats & Spearman sensitivity
│   └── ui/
│       ├── app.py                       # Main Streamlit 5-tab application & CSV exporters
│       ├── plot_2d.py                   # Plotly 2-D vertical section, c_eff(z), spectrum & LHS plots
│       ├── plot_topdown.py              # Plotly 360° top-down polar shadow-zone map
│       ├── plot_3d.py                   # Zero-CDN 60-FPS HTML5 Canvas 3-D wavefront & shadow viewport
│       └── i18n.py                      # Bilingual English (LTR) / Persian (RTL) string tables
├── tests/                               # 73 automated unit, physics-invariant, chaos, and UI regression tests
├── validation/
│   └── validate_independent.py          # Tier 1 analytical/ISO + Tier 2 full-wave GFPE benchmark suite
└── docs/
    ├── 02_math_specification.md         # Full governing equations & numerical derivation
    └── papers/                          # The 4 primary peer-reviewed reference PDFs
```

---

## Coordinate System, Units & Sign Conventions

To avoid sign or frame mismatches when extending or integrating the solver, all modules adhere to the following contracts:

### 1. Spatial Frame
- Right-handed 3-D Cartesian coordinate system `(x, y, z)` in meters:
  - `+X`: East (`azimuth = 0°`)
  - `+Y`: North (`azimuth = 90°`)
  - `+Z`: Vertical height above flat ground (`z = 0 m` is the ground plane; `z >= 0` enforced).

### 2. Wind Direction Conventions
Two explicit conventions are supported via `WindConfig.direction_convention`:
- **`"to"` (Mathematical / Vector Direction):** Direction *toward which* the wind blows (`0°` = blowing toward `+X`, so upwind shadow forms along `-X` / `180°`).
- **`"from_meteo"` (Meteorological Convention):** Direction *from which* the wind originates (`270°` = West wind blowing toward `+X`; converted internally to vector direction).

### 3. Acoustic Level Budget & Sign Convention
At any 3-D receiver point, per-band Sound Pressure Level `L_p(f)` [dB] is assembled as:

```text
L_p(f) = L_p,free(f) - A_atm(f) + Delta_L_ground(f) - A_shadow(f)
```

| Term | Symbol | Sign Convention | Physical Meaning |
| :--- | :---: | :--- | :--- |
| Free-field SPL | `L_p,free` | Positive [dB] | Spherical geometric spreading from source `L_w` |
| Atmospheric absorption | `A_atm` | `>= 0` [dB] | Subtracted; ISO 9613-1 molecular absorption loss |
| Ground effect | `Delta_L_ground` | `+` or `-` [dB] | Added; positive = constructive reflection, negative = destructive ground dip |
| Shadow excess attenuation | `A_shadow` | Usually `>= 0` [dB] | Subtracted; in Hofmann (2005), `D_met,f < 0` denotes loss, so `A_shadow = -D_met,f` |

---

## Physics Pipeline & Implemented Models

### Stage 1 — Atmospheric & Wind Stratification (`src/wind/`)
- **Wind Profiles:** `log_continuous`, `log_clamped`, `linear`, `loglin` (Monin–Obukhov Similarity Theory / MOST), `constant`, `zero`, and `tabulated` (C² cubic spline interpolation for measured radiosonde/mast profiles).
- **Thermal Profiles:** Isothermal (`constant`), linear temperature gradient (lapse rate or nighttime inversion), Standard Atmosphere (`isa`), and MOST thermal stratification.
- **Built-in Meteorological Regimes:** Standard European **Harmonoise** wind/stability classes (`W1–W5`, `S1–S5`) and **Wilson et al. (2015)** atmospheric boundary-layer presets.

### Stage 2 — 3-D Moving-Medium Ray Tracing (`src/propagation/`)
- Integrates the full 3-D **Pierce** wave-slowness ODEs in a moving stratified medium using **4th-order Runge–Kutta (`RK4`)**, accounting for crosswind advection rather than relying solely on a 2-D effective sound-speed approximation.
- Uses adaptive near-ground substepping and **Brent root finding (`brentq`)** to resolve specular ground reflection points accurately.
- Tracks the **Blokhintzev** ray-tube invariant and checks dispersion-relation residual (`~1e-16` machine precision).

### Stage 3 — Shadow-Zone Detection & Limiting-Ray Geometry (`src/shadow_zone/detector.py`)
- Computes the **lower envelope** of direct (unreflected) rays along any vertical azimuth slice or across a 360° polar sweep at receiver height `z_r`, properly resolving caustics and ray crossings in logarithmic wind shear.
- For receivers inside the shadow zone, extracts the exact **Hofmann & Heutschi (2005, Fig. 5)** limiting-ray geometry:
  - `dR`: shortest perpendicular distance from receiver to the limiting ray [m].
  - `dX`: horizontal penetration distance beyond the shadow boundary at receiver height [m].
  - `lR`: curved arc length along the limiting ray from source to closest approach [m].

### Stage 4 — Attenuation, Ground Effect & Caustics (`src/source/`, `src/propagation/`, `src/shadow_zone/`)
- **Atmospheric Absorption:** Full **ISO 9613-1:1993** overflow-safe Debye relaxation formulation, supporting both homogeneous and stratified path-integrated absorption.
- **Ground Interference:** **Weyl–Van der Pol** spherical-wave two-ray ground effect supporting **Miki (1990)** and **Delany–Bazley (1970)** empirical flow-resistivity impedance models (including normal-incidence vertical reflections).
- **Shadow Excess Attenuation Modes:**
  - `"hofmann_2005"`: Spectral meteorological effect `D_met,f` (`50–2000 Hz`, Approaches A/B/C from Table I) with a configurable `-30 dB` turbulence-scattering floor against extreme linear extrapolation, plus endpoint clamping with `PhysicsValidityWarning` outside `[50, 2000] Hz`.
  - `"harmonoise_cap"`: Constant `15 dB` turbulence-scattering ceiling (Defrance et al., 2007).
  - `"geometric"`: Pure geometric shadow membership (`0 dB` modeled excess loss).
- **Elevated-Source Upwind Caustics:** Integrates **Gharbi et al. (2026)** empirical onset and spatial-extent regressions for elevated sources under neutral stratification.

### Stage 5 — Uncertainty & Sensitivity Analysis (`src/shadow_zone/uncertainty.py`)
- Performs stratified **Latin Hypercube Sampling (`LHS`)** across four meteorological inputs: reference wind speed (`σ [m/s]`), wind direction (`σ [deg]`), aerodynamic roughness length `z0` (`σ [%]`), and ground temperature (`σ [°C]`).
- Outputs shadow-zone membership probability, mean `± σ` SPL, `P10 / P50 / P90` SPL and shadow-boundary envelopes, **Spearman rank correlation** sensitivities, and an **8-column per-sample CSV** (`Sample`, `Wind_Speed_10m_m_s`, `Wind_Dir_To_deg`, `Roughness_z0_m`, `Ground_Temp_C`, `In_Shadow`, `Shadow_Onset_m`, `Overall_SPL_dB`).

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/smj359178-oss/project-sound.git
cd project-sound
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

> **Note:** Installing in editable mode (`pip install -e . --no-deps`) registers the package cleanly so `pytest`, validation scripts, and external notebooks can import `src.*` from any working directory.

### 2. Launch the Interactive 5-Tab Dashboard

```bash
streamlit run src/ui/app.py
```

Open `http://localhost:8501`. The dashboard provides five synchronized views:
1. **3-D Live Wavefront & Shadow:** Zero-CDN 60-FPS HTML5 Canvas with fixed Cartesian world grid, `1×`/`2×` refracted pulses, 3-D shadow canopy, wind streamlines, ray paths, and Orbit/Side/Top cameras.
2. **2-D Vertical Section:** Wind-axis or exact probe-azimuth ray slice paired with the vertical sound-speed profile `c_eff(z)`.
3. **360° Top-Down Map:** Polar shadow footprint sliced at the receiver's exact height `z_r` with adjustable azimuthal slice resolution.
4. **Probe & Frequency Spectrum:** 8-band ISO octave breakdown (`63 Hz–8 kHz`), limiting-ray diagnostics (`dR`, `dX`, `lR`), validity notices, and CSV export.
5. **Sensitivity & Uncertainty (LHS):** Stochastic boundary envelope, Spearman sensitivity bar chart, and 8-column per-sample CSV export.

### 3. Run the Standalone CLI Exporter

```bash
python main.py
```

Generates standalone interactive HTML visualizations (`live_3d_scene.html`, `vertical_section_2d.html`, `topdown_shadow_map.html`, `atmosphere_profiles.html`) inside `outputs/`.

---

## Programmatic Python API

To invoke the physics engine directly from a script, notebook, or batch pipeline without launching Streamlit:

```python
import numpy as np

from src.config.defaults import STANDARD_OCTAVE_BANDS_HZ
from src.core import AtmosphereConfig, SourceConfig, WindConfig
from src.shadow_zone import ShadowZoneConfig, probe_receiver_point
from src.source import PointSoundSource, energetic_sum_db
from src.wind import StratifiedAtmosphere

# 1. Define atmosphere & logarithmic wind profile
atm = StratifiedAtmosphere(
    AtmosphereConfig(
        temp_profile_type="constant",
        ground_temp_c=15.0,
        relative_humidity_pct=60.0,
        roughness_length_m=0.10,
    ),
    WindConfig(
        profile_type="log_continuous",
        speed_ref_m_s=6.0,
        ref_height_m=10.0,
        direction_deg=0.0,
        direction_convention="to",
        roughness_length_m=0.10,
    ),
)

# 2. Define point sound source (105 dB flat across 8 ISO octave bands)
freqs_hz = np.array(STANDARD_OCTAVE_BANDS_HZ, dtype=np.float64)
source = PointSoundSource(
    SourceConfig(
        position_xyz=(0.0, 0.0, 5.0),
        sound_power_level_db=105.0,
        frequencies_hz=freqs_hz,
        directivity_factor=1.0,
    )
)

# 3. Inspect a 3-D upwind receiver point (-250 m, 0 m, 2 m)
result = probe_receiver_point(
    source=source,
    atmosphere=atm,
    receiver_xyz=(-250.0, 0.0, 2.0),
    shadow_model="hofmann_2005",
    detector_config=ShadowZoneConfig(max_range_m=600.0, n_envelope_rays=52, dt_s=0.02),
    include_ground_effect=True,
    ground_flow_resistivity_pa_s_m2=300_000.0,
    ground_model="miki",
)

print(f"Overall Estimated SPL : {energetic_sum_db(result.estimated_spl_db):.2f} dB")
for f, free, air, gr, sh, est in zip(
    freqs_hz,
    result.free_field_spl_db,
    result.air_absorption_db,
    result.ground_effect_db,
    result.shadow_excess_db,
    result.estimated_spl_db,
):
    print(f"{int(f):4d} Hz | free={free:5.1f}  air=-{air:5.2f}  ground={gr:+6.2f}  shadow=-{sh:5.2f} -> {est:5.2f} dB")
```

---

## Verification & Validation

Run the automated test suite and the independent full-wave validation benchmark:

```bash
# Full automated unit, physics & UI regression suite
pytest -v

# Targeted module tests during development
pytest tests/test_ground_and_uncertainty.py tests/test_ui.py

# Independent Tier 1 (analytical/ISO) & Tier 2 (full-wave GFPE) benchmark
python validation/validate_independent.py
```

| Benchmark | Description | Measured Result | Acceptance Target | Status |
| :---: | :--- | :--- | :--- | :---: |
| `pytest` | Unit, physics invariants, chaos, symmetry & UI suite | **73 / 73 passed** | 100% pass | **PASS** |
| `T1-ISO` | ISO 9613-1 Table 1 (`10 °C`, `70% RH`, `1 kHz`) | `3.658 dB/km` (`0.06%` err) | `3.66 dB/km` (`±0.4%`) | **PASS** |
| `T1-RAY` | Pierce-RK4 vs. exact circular arc & linear shadow | Ray `1.33e-10 m` · Shadow `0.00 m` · Disp `1.2e-16` | `< 1e-4 m`, `< 0.5 m` | **PASS** |
| `T2-WVP` | Weyl–VdP ground effect vs. full-wave GFPE (`400 Hz`) | `MAE = 0.004 dB` (`50–250 m`) | `< 0.50 dB` | **PASS** |
| `T2-SHG` | Upwind shadow onset vs. GFPE wave cliff (`800 Hz`) | `58.7 m` (`z = 2 m`), GFPE drop `48.5 dB` | `[50, 75] m`, `> 10 dB` | **PASS** |
| `T2-ASY` | Upwind/downwind asymmetry (`200 m`, `800 Hz`, `b = ±1`) | `11.6 dB` (turbulent) vs. `63.5 dB` (laminar GFPE) | `> 5 dB`, `GFPE > model` | **PASS** |

---

## Developer Guide & Extension Points

When extending the engine, keep physics isolated from rendering and register new options in `src/core/schemas.py` and `src/config/defaults.py`:

| Extension Task | Target File(s) | Required Follow-Up |
| :--- | :--- | :--- |
| Add a new wind or thermal profile | `src/wind/profiles.py`, `src/wind/atmosphere.py` | Add unit test checking analytical derivative / monotonicity |
| Add a ground impedance model | `src/propagation/ground_effect.py` | Validate against `T2-WVP` / normal-incidence limit |
| Add a shadow-zone attenuation model | `src/shadow_zone/attenuation.py` | Extend `ShadowAttenuationMode` literal and `probe_receiver_point` |
| Add an uncertainty input variable | `src/shadow_zone/uncertainty.py` | Update `UncertaintyResult` arrays & 8-column CSV exporter in `src/ui/app.py` |
| Add a UI view or localization key | `src/ui/app.py`, `src/ui/i18n.py` | Add headless regression check in `tests/test_ui.py` |

---

## Model Scope, Assumptions & Known Limitations

These boundaries are intentional engineering assumptions of `v1.0.0` (not defects):

1. **Flat, Homogeneous Ground Plane:** Terrain is modeled as a flat plane (`z = 0`) with uniform effective flow resistivity and aerodynamic roughness `z0`. 3-D topography, buildings, and acoustic barrier diffraction are out of scope for `v1.0.0`.
2. **Horizontally Stratified Mean Atmosphere:** Wind speed and temperature vary with altitude `z` only (mean boundary-layer profiles). Instantaneous 3-D eddy turbulence is not simulated via LES/FDTD; instead, turbulence scattering into shadow zones is captured via the Hofmann (2005) / Harmonoise turbulence floor, and synoptic meteorological variability is modeled via Tab 5 `LHS`.
3. **Hofmann & Heutschi (2005) Calibration Envelope:** Table I coefficients are calibrated for `50–2000 Hz`, horizontal shadow depth `dX <= 200 m`, `dR/lR <= 0.08`, over neutral soft ground (`300 kPa·s/m²`). Outside these bounds, the engine applies physically conservative clamping (turbulence saturation at `2 kHz` and `-30 dB` floor) and emits an explicit `PhysicsValidityWarning`.
4. **High-Frequency Geometric Ray Limit:** Ray tracing assumes acoustic wavelengths are small relative to atmospheric gradient scales; low-frequency diffraction inside shadow zones is handled empirically by Hofmann (2005) rather than full-wave PE/FDTD at runtime.

---

## Scientific References

Primary peer-reviewed papers bundled in `docs/papers/`:

1. **Defrance et al. (2007)** — *Outdoor sound propagation reference model developed in the European Harmonoise project*, Acta Acustica united with Acustica, 93, 213–227.
2. **Schäfer & Vorländer (2021)** — *Atmospheric Ray Tracing: An efficient, open-source framework for finding eigenrays in a stratified, moving medium*, Acta Acustica, 5, 26.
3. **Hofmann & Heutschi (2005)** — *An engineering model for sound pressure in shadow zones based on numerical simulations*, Acta Acustica united with Acustica, 91, 661–670.
4. **Gharbi et al. (2026)** — *Locating upwind sound pressure level increases for elevated noise sources* (with Baumann et al., 2026), Acta Acustica, 10, 96.

Supplementary standards & models: **ISO 9613-1:1993**, **ISO 9613-2:1996**, **Wilson, Pettit & Ostashev (2015)**, **Salomons (2001)**, **Miki (1990)**, and **Delany & Bazley (1970)**. Complete derivations are provided in [`docs/02_math_specification.md`](docs/02_math_specification.md).
