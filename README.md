# Project Sound — 3-D Outdoor Acoustic Propagation & Shadow-Zone Simulator

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-62%20Passed-16a34a)](#verification--validation)
[![GFPE Validation](https://img.shields.io/badge/GFPE%20Validation-5%2F5%20Pass-0284c7)](#verification--validation)
[![Release](https://img.shields.io/badge/Release-v1.0.0-6366f1)](https://github.com/smj359178-oss/project-sound/releases/tag/v1.0.0)

**Project Sound** is a modular, physics-based Python simulation engine and interactive 3-D/2-D web dashboard for modeling outdoor sound propagation, wind and thermal refraction, ground impedance interference, and acoustic shadow zones in horizontally stratified moving atmospheres.

All internal calculations enforce strict **SI units** (`m`, `s`, `K`, `Pa`, `Hz`, `rad`, `kg`) in `float64` precision with immutable, read-only data contracts.

---

## Key Capabilities

* **3-D Moving-Medium Ray Tracing (`Pierce–RK4`):** Full 3-D wave-slowness ODE integration with crosswind advection, adaptive near-ground substepping, root-found (`brentq`) specular ground reflections, Blokhintzev ray-tube spreading invariant, and machine-precision dispersion diagnostics (`~1e-16`).
* **Nonlinear Shadow-Zone Detection (`Lower Envelope`):** Extracts exact acoustic shadow boundaries and limiting-ray geometry (`dR`, `dX`, `lR`) across arbitrary linear, logarithmic, MOST (`loglin`), and tabulated profiles—accurately resolving caustics and ray crossings in logarithmic wind shear.
* **Atmosphere & Wind Library:**
  * Wind profiles: `log_continuous`, `log_clamped`, `linear`, `loglin` (MOST), `constant`, `zero`, and `tabulated` (C² cubic spline), supporting both mathematical (`to`) and meteorological (`from_meteo`) wind direction conventions.
  * Built-in presets for **Harmonoise** classes (`W1–W5`, `S1–S5`) and **Wilson et al. (2015)** atmospheric boundary-layer regimes, plus custom thermal lapse and nighttime temperature inversions.
* **Acoustic Attenuation & Ground Effect:**
  * **ISO 9613-1:1993** pure-tone and stratified path-integrated atmospheric absorption (overflow-safe Debye formulation).
  * **Weyl–Van der Pol** spherical-wave two-ray ground effect with **Miki (1990)** and **Delany–Bazley (1970)** impedance models (including normal-incidence vertical reflections).
  * **Hofmann & Heutschi (2005)** spectral shadow-zone attenuation (`50–2000 Hz`, Approaches A/B/C with turbulence floor), **Harmonoise 15 dB** turbulence cap, and **Gharbi et al. (2026)** elevated-source upwind caustic estimator.
* **Uncertainty & Sensitivity Analysis (`LHS`):** Stratified Latin Hypercube Sampling over wind speed, wind direction, roughness length (`z0`), and ground temperature—reporting shadow probability, P10/P50/P90 SPL and boundary bands, Spearman rank sensitivities, and full per-sample CSV export.
* **Interactive 3-D / 2-D Dashboard (Streamlit):**
  * Zero-CDN 60-FPS 3-D HTML5 Canvas viewport with fixed Cartesian world grid, single-pulse (`1×`) & continuous (`2×`) refracted wavefronts, watertight 3-D shadow canopy, wind streamlines, and 3-D Orbit / Side / Top camera presets.
  * 2-D vertical sections (wind-axis & exact probe azimuth), 360° top-down polar shadow map, octave-band spectrum breakdown with CSV download, bilingual **English (LTR) / Persian (RTL)** UI, and **Light / Dark** themes.

---

## Scientific Foundation

The core physics and algorithms are grounded in four primary peer-reviewed papers (included in `docs/papers/`) and standard outdoor acoustic references:

1. **Defrance et al. (2007)** — *Acta Acustica united with Acustica*, 93, 213–227 (*Harmonoise*): MOST `loglin` and continuous logarithmic profiles, meteorological classes (`W1–W5`, `S1–S5`), and 15 dB shadow turbulence cap.
2. **Schäfer & Vorländer (2021)** — *Acta Acustica*, 5, 26 (*Atmospheric Ray Tracing*): 3-D Pierce wave-slowness ODEs with RK4 integration, tabulated profiles, and Blokhintzev ray-tube energy conservation.
3. **Hofmann & Heutschi (2005)** — *Acta Acustica united with Acustica*, 91, 661–670: Spectral meteorological effect `D_met,f` (`50–2000 Hz`), limiting-ray geometry (`dR`, `dX`, `lR`), and neutral `300 kPa·s/m²` reference ground.
4. **Gharbi, Juliust & Schady (2026)** — *Acta Acustica*, 10, 96 (with Baumann et al., 2026): Elevated-source upwind caustic onset and spatial extent regressions (`Eqs. 13–14`) and logarithmic wind shadow benchmarks.

*Supplementary standards & models:* **ISO 9613-1:1993** / **ISO 9613-2:1996**, **Wilson, Pettit & Ostashev (2015)**, **Salomons (2001)**, **Miki (1990)**, and **Delany & Bazley (1970)**. Detailed equations are documented in [`docs/02_math_specification.md`](docs/02_math_specification.md).

---

## Project Architecture

```text
project-sound/
├── main.py                              # End-to-end CLI demo & HTML report exporter
├── pyproject.toml                       # Package metadata & pytest configuration
├── requirements.txt                     # Runtime dependencies (Streamlit Cloud ready)
├── src/
│   ├── config/defaults.py               # SI constants, roughness/ground presets, Harmonoise & Wilson tables
│   ├── core/                            # Frozen schemas (schemas.py) & domain exceptions (exceptions.py)
│   ├── source/                          # PointSoundSource & ISO 9613-1 air absorption
│   ├── wind/                            # WindProfile & StratifiedAtmosphere (Harmonoise / Wilson builders)
│   ├── propagation/                     # 3-D Pierce-RK4 ray tracer, analytical linear oracles, Weyl–VdP ground
│   ├── shadow_zone/                     # Lower-envelope detector, Hofmann attenuation, Gharbi estimator, LHS
│   └── ui/                              # Streamlit dashboard (app.py), 3-D engine, 2-D/polar Plotly, EN/FA i18n
├── tests/                               # 62 automated unit, physics, and UI regression tests
├── validation/validate_independent.py   # Tier 1 analytical/ISO + Tier 2 full-wave GFPE benchmark suite
└── docs/
    ├── 02_math_specification.md         # Complete mathematical & physical specification
    └── papers/                          # The 4 core reference papers (PDF)
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/smj359178-oss/project-sound.git
cd project-sound
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Dashboard

```bash
streamlit run src/ui/app.py
```

Open `http://localhost:8501` in your browser. To deploy online, connect this repository directly to **Streamlit Community Cloud** with main file path `src/ui/app.py`.

### 3. Run the Standalone CLI Demo

```bash
python main.py
```

Exports interactive standalone HTML visualizations (`live_3d_scene.html`, `vertical_section_2d.html`, `topdown_shadow_map.html`, `atmosphere_profiles.html`) into `outputs/`.

---

## Verification & Validation

Run the full automated test suite and the independent wave-equation validation benchmark:

```bash
pytest -v
python validation/validate_independent.py
```

| Benchmark | Description | Measured Result | Target | Status |
| :---: | :--- | :--- | :--- | :---: |
| `pytest` | Full unit, physics, UI & edge-case suite | **62 / 62 passed** | 100% pass | **PASS** |
| `T1-ISO` | ISO 9613-1 Table 1 (`10 °C`, `70% RH`, `1 kHz`) | `3.658 dB/km` (`0.06%` err) | `3.66 dB/km` (`±0.4%`) | **PASS** |
| `T1-RAY` | Pierce-RK4 vs. exact circular arc & linear shadow | Ray `1.33e-10 m` · Shadow `0.00 m` · Disp `1.2e-16` | `< 1e-4 m`, `< 0.5 m` | **PASS** |
| `T2-WVP` | Weyl–VdP ground effect vs. full-wave GFPE (`400 Hz`) | `MAE = 0.004 dB` (`50–250 m`) | `< 0.50 dB` | **PASS** |
| `T2-SHG` | Upwind shadow onset vs. GFPE wave cliff (`800 Hz`) | `58.7 m` (`z = 2 m`), GFPE drop `48.5 dB` | `[50, 75] m`, `> 10 dB` | **PASS** |
| `T2-ASY` | Upwind/downwind asymmetry (`200 m`, `800 Hz`, `b = ±1`) | `11.6 dB` (turbulent) vs. `63.5 dB` (laminar GFPE) | `> 5 dB`, `GFPE > model` | **PASS** |
