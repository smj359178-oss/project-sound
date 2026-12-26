"""Physical constants, surface roughness presets, ground impedance presets, and meteorological regimes.

All internal units are strict SI (m, s, K, Pa, Hz, rad, kg).

Primary references:
- ISO 9613-1:1993 (atmospheric absorption reference values)
- Defrance et al. (2007), Acta Acustica 93, 213-227 (Harmonoise profiles & classes)
- Wilson, Pettit & Ostashev (2015), Acoustics Today 11(2), 44-53 (ABL regimes)
- Schäfer & Vorländer (2021), Acta Acustica 5, 26 (ISA & gas constants)
- Gharbi, Juliust & Schady (2026), Acta Acustica 10, 96 (roughness ranges)
- Attenborough & Van Renterghem (2021); Salomons (2001) (ground flow resistivities)
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

# ---------------------------------------------------------------------------
# Fundamental physical & thermodynamic constants (SI)
# ---------------------------------------------------------------------------
GAMMA_AIR: float = 1.4  # Adiabatic index cp/cv for dry air [-]
R_AIR: float = 287.058  # Specific gas constant for dry air [J/(kg*K)]
VON_KARMAN_K: float = 0.40  # Von Karman constant [-]
GRAVITY_M_S2: float = 9.80665  # Standard gravitational acceleration [m/s^2]

# Temperature lapse rates [K/m]
DRY_ADIABATIC_LAPSE_RATE_K_M: float = -0.0098  # Neutral ABL (Wilson 2015; Gharbi 2026)
HARMONOISE_ADIABATIC_LAPSE_RATE_K_M: float = -0.0097  # Defrance et al. (2007, Eq. 20)
ISA_LAPSE_RATE_K_M: float = -0.0065  # ISO 2533 troposphere z < 11 km (Schäfer 2021)
ISA_SEA_LEVEL_TEMP_K: float = 288.15  # 15.0 °C [K]
ISA_PRESSURE_EXPONENT: float = 5.2561  # Barometric exponent for ISA troposphere [-]

# Reference thermodynamic & acoustic states (ISO 9613-1:1993)
KELVIN_OFFSET: float = 273.15  # [K]
ISO9613_REF_TEMP_K: float = 293.15  # T0 = 20.0 °C [K]
ISO9613_TRIPLE_POINT_TEMP_K: float = 273.16  # T01 [K]
ISO9613_REF_PRESSURE_PA: float = 101_325.0  # pr = 101.325 kPa [Pa]

REF_SOUND_PRESSURE_PA: float = 2.0e-5  # p0 = 20 uPa [Pa]
REF_SOUND_POWER_W: float = 1.0e-12  # W0 = 1 pW [W]
DEFAULT_GROUND_SOUND_SPEED_M_S: float = 340.0  # [m/s]

# Standard nominal octave-band centre frequencies [Hz] (ISO 9613-2)
STANDARD_OCTAVE_BANDS_HZ: tuple[float, ...] = (
    63.0,
    125.0,
    250.0,
    500.0,
    1000.0,
    2000.0,
    4000.0,
    8000.0,
)

# ---------------------------------------------------------------------------
# Aerodynamic surface roughness length z0 presets [m]
# (Gharbi 2026; Defrance 2007; Attenborough & Van Renterghem 2021)
# ---------------------------------------------------------------------------
ROUGHNESS_LENGTH_PRESETS_M: Mapping[str, float] = MappingProxyType(
    {
        "still_water": 0.0002,
        "airfield_asphalt": 0.01,
        "short_grass": 0.02,
        "grassland": 0.10,  # Default in Harmonoise & ART
        "crops_farmland": 0.20,
        "suburban_village": 0.50,
        "urban_city": 1.20,
    }
)

# ---------------------------------------------------------------------------
# Effective ground flow resistivity sigma_e presets [Pa*s/m^2]
# (Salomons 2001; Hofmann & Heutschi 2005; Bies et al. 2017 Harmonoise classes)
# ---------------------------------------------------------------------------
GROUND_FLOW_RESISTIVITY_PRESETS_PA_S_M2: Mapping[str, float] = MappingProxyType(
    {
        "fresh_snow": 10_000.0,
        "forest_floor": 50_000.0,
        "grassland": 200_000.0,
        "soft_field_hofmann": 300_000.0,  # Exact reference ground in Hofmann & Heutschi (2005)
        "compacted_soil": 1_500_000.0,
        "asphalt_concrete": 20_000_000.0,
    }
)

# ---------------------------------------------------------------------------
# Wilson, Pettit & Ostashev (2015, Fig. 2-3) 4 canonical ASL regimes
# ---------------------------------------------------------------------------
WILSON_2015_REGIMES: Mapping[str, Mapping[str, float | str]] = MappingProxyType(
    {
        "high_wind_neutral": MappingProxyType(
            {
                "u_star_m_s": 0.60,
                "sensible_heat_flux_w_m2": 0.0,
                "description": "High wind (day or night), neutral stratification",
            }
        ),
        "low_wind_clear_day": MappingProxyType(
            {
                "u_star_m_s": 0.10,
                "sensible_heat_flux_w_m2": 200.0,
                "description": "Low wind, clear daytime, unstable (upward refraction)",
            }
        ),
        "low_wind_cloudy": MappingProxyType(
            {
                "u_star_m_s": 0.0,
                "sensible_heat_flux_w_m2": 0.0,
                "description": "Low wind, cloudy (day or night), near-neutral",
            }
        ),
        "low_wind_clear_night": MappingProxyType(
            {
                "u_star_m_s": 0.08,
                "sensible_heat_flux_w_m2": -10.0,
                "description": "Low wind, clear nighttime, stable inversion (downward refraction)",
            }
        ),
    }
)

# ---------------------------------------------------------------------------
# Harmonoise meteorological tables (Defrance et al. 2007, Tables V, VI, VII)
# Keys: (wind_class W1..W5, stability_class S1..S5)
# ---------------------------------------------------------------------------
HARMONOISE_INV_MO_LENGTH_PER_M: Mapping[tuple[str, str], float] = MappingProxyType(
    {
        ("W1", "S1"): -0.08, ("W1", "S2"): -0.05, ("W1", "S3"): 0.0, ("W1", "S4"): 0.04, ("W1", "S5"): 0.06,
        ("W2", "S1"): -0.05, ("W2", "S2"): -0.02, ("W2", "S3"): 0.0, ("W2", "S4"): 0.02, ("W2", "S5"): 0.04,
        ("W3", "S1"): -0.02, ("W3", "S2"): -0.01, ("W3", "S3"): 0.0, ("W3", "S4"): 0.01, ("W3", "S5"): 0.02,
        ("W4", "S1"): -0.01, ("W4", "S2"): 0.0,   ("W4", "S3"): 0.0, ("W4", "S4"): 0.0,  ("W4", "S5"): 0.01,
        ("W5", "S1"): 0.0,   ("W5", "S2"): 0.0,   ("W5", "S3"): 0.0, ("W5", "S4"): 0.0,  ("W5", "S5"): 0.0,
    }
)

HARMONOISE_TEMP_SCALE_K: Mapping[tuple[str, str], float] = MappingProxyType(
    {
        ("W1", "S1"): -0.40, ("W1", "S2"): -0.20, ("W1", "S3"): 0.0, ("W1", "S4"): 0.20, ("W1", "S5"): 0.30,
        ("W2", "S1"): -0.20, ("W2", "S2"): -0.10, ("W2", "S3"): 0.0, ("W2", "S4"): 0.10, ("W2", "S5"): 0.20,
        ("W3", "S1"): -0.10, ("W3", "S2"): -0.05, ("W3", "S3"): 0.0, ("W3", "S4"): 0.05, ("W3", "S5"): 0.10,
        ("W4", "S1"): -0.05, ("W4", "S2"): 0.0,   ("W4", "S3"): 0.0, ("W4", "S4"): 0.0,  ("W4", "S5"): 0.05,
        ("W5", "S1"): 0.0,   ("W5", "S2"): 0.0,   ("W5", "S3"): 0.0, ("W5", "S4"): 0.0,  ("W5", "S5"): 0.0,
    }
)

HARMONOISE_SURFACE_TEMP_C: Mapping[str, float] = MappingProxyType(
    {"S1": 15.0, "S2": 15.0, "S3": 15.0, "S4": 5.0, "S5": 5.0}
)

# Default Harmonoise turbulence cap on excess attenuation inside shadow zones [dB]
# (Defrance et al. 2007, Sec. 2.3 & 4.4.4)
HARMONOISE_SHADOW_EXCESS_CAP_DB: float = 15.0