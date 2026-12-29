"""Atmospheric sound absorption according to ISO 9613-1:1993.

Implements Clauses 4-7 and Annex B:
- Saturation vapour pressure ratio psat / pr
- Molar concentration of water vapour h [%]
- Oxygen and nitrogen relaxation frequencies frO, frN [Hz]
- Pure-tone attenuation coefficient alpha [dB/m] using overflow-safe Debye evaluation
- Path integration along curved rays (Schäfer & Vorländer 2021, Sec. 2.5)
"""

from __future__ import annotations

import math
import warnings
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.config.defaults import (
    ISO9613_REF_PRESSURE_PA,
    ISO9613_REF_TEMP_K,
    ISO9613_TRIPLE_POINT_TEMP_K,
    KELVIN_OFFSET,
)
from src.core.exceptions import InvalidPhysicsInputError, PhysicsValidityWarning

# ISO 9613-1 Clause 6 & 7 constants
_ALPHA_PREFACTOR: float = 8.686  # 20 / ln(10) rounded per standard Eq. (5)
_CLASSICAL_COEFF: float = 1.84e-11
_OXYGEN_COEFF: float = 0.01275
_OXYGEN_TEMP_K: float = 2239.1
_NITROGEN_COEFF: float = 0.1068
_NITROGEN_TEMP_K: float = 3352.0


def _validate_thermo(
    temperature_k: float, relative_humidity_pct: float, pressure_pa: float
) -> tuple[float, float, float]:
    t_k = float(temperature_k)
    rh = float(relative_humidity_pct)
    pa = float(pressure_pa)
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise InvalidPhysicsInputError("temperature_k", "must be finite and > 0 K.")
    if not math.isfinite(rh) or not (0.0 <= rh <= 100.0):
        raise InvalidPhysicsInputError("relative_humidity_pct", "must be finite and in [0, 100] %.")
    if not math.isfinite(pa) or pa <= 0.0:
        raise InvalidPhysicsInputError("pressure_pa", "must be finite and > 0 Pa.")
    return t_k, rh, pa


def exact_third_octave_midband(frequencies_hz: ArrayLike) -> NDArray[np.float64]:
    """Snap frequencies to exact ISO 9613-1 Eq. (6) base-10 third-octave midbands.

    f_m = 1000 * 10^(k / 10), k integer (reproduces ISO 9613-1 Table 1).
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be finite and > 0 Hz.")
    k = np.rint(10.0 * np.log10(f / 1000.0))
    return 1000.0 * (10.0 ** (k / 10.0))


def saturation_pressure_ratio(temperature_k: float) -> float:
    """Ratio psat / pr of water vapour saturation pressure to reference pressure (ISO 9613-1 Annex B)."""
    t_k = float(temperature_k)
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise InvalidPhysicsInputError("temperature_k", "must be finite and > 0 K.")
    exponent = -6.8346 * ((ISO9613_TRIPLE_POINT_TEMP_K / t_k) ** 1.261) + 4.6151
    return float(10.0 ** exponent)


def molar_concentration_water_vapour(
    relative_humidity_pct: float,
    temperature_k: float,
    pressure_pa: float = ISO9613_REF_PRESSURE_PA,
) -> float:
    """Molar concentration of water vapour h [%] (ISO 9613-1 Annex B)."""
    t_k, rh, pa = _validate_thermo(temperature_k, relative_humidity_pct, pressure_pa)
    psat_ratio = saturation_pressure_ratio(t_k)
    return float(rh * psat_ratio * (ISO9613_REF_PRESSURE_PA / pa))


def relaxation_frequency_oxygen(
    molar_concentration_pct: float,
    pressure_pa: float = ISO9613_REF_PRESSURE_PA,
) -> float:
    """Oxygen vibrational relaxation frequency frO [Hz] (ISO 9613-1 Eq. 3)."""
    h = float(molar_concentration_pct)
    pa = float(pressure_pa)
    if not math.isfinite(h) or h < 0.0:
        raise InvalidPhysicsInputError("molar_concentration_pct", "must be finite and >= 0 %.")
    if not math.isfinite(pa) or pa <= 0.0:
        raise InvalidPhysicsInputError("pressure_pa", "must be finite and > 0 Pa.")
    pa_ratio = pa / ISO9613_REF_PRESSURE_PA
    return float(pa_ratio * (24.0 + 4.04e4 * h * ((0.02 + h) / (0.391 + h))))


def relaxation_frequency_nitrogen(
    molar_concentration_pct: float,
    temperature_k: float,
    pressure_pa: float = ISO9613_REF_PRESSURE_PA,
) -> float:
    """Nitrogen vibrational relaxation frequency frN [Hz] (ISO 9613-1 Eq. 4)."""
    h = float(molar_concentration_pct)
    t_k = float(temperature_k)
    pa = float(pressure_pa)
    if not math.isfinite(h) or h < 0.0:
        raise InvalidPhysicsInputError("molar_concentration_pct", "must be finite and >= 0 %.")
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise InvalidPhysicsInputError("temperature_k", "must be finite and > 0 K.")
    if not math.isfinite(pa) or pa <= 0.0:
        raise InvalidPhysicsInputError("pressure_pa", "must be finite and > 0 Pa.")
    pa_ratio = pa / ISO9613_REF_PRESSURE_PA
    tau = t_k / ISO9613_REF_TEMP_K
    exp_term = math.exp(-4.170 * (tau ** (-1.0 / 3.0) - 1.0))
    return float(pa_ratio * (tau ** -0.5) * (9.0 + 280.0 * h * exp_term))


def _debye_term(x: float, fr: float, f: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate x * f^2 / (fr + f^2 / fr) without overflowing f^2 or dividing by zero."""
    if fr <= 0.0 or not math.isfinite(fr):
        return np.zeros_like(f)
    r = f / fr
    high = r >= 1.0
    # Guard both branches safely before np.where so no overflow warning fires.
    u_high = np.where(high, fr / f, 0.0)
    r_low = np.where(high, 0.0, r)
    f_low = np.where(high, 0.0, f)
    val_high = (x * fr) / (1.0 + u_high * u_high)
    val_low = (x * f_low * r_low) / (1.0 + r_low * r_low)
    return np.where(high, val_high, val_low)


def _check_clause7_validity(
    f: NDArray[np.float64], t_k: float, h_pct: float, pa: float
) -> None:
    """Emit PhysicsValidityWarning if inputs fall outside ISO 9613-1 Clause 7.1 (±10% envelope)."""
    t_c = t_k - KELVIN_OFFSET
    issues: list[str] = []
    if not (-20.0 <= t_c <= 50.0):
        issues.append(f"temperature {t_c:.2f} °C outside [-20, +50] °C")
    if not (0.05 <= h_pct <= 5.0):
        issues.append(f"water vapour molar concentration {h_pct:.4f}% outside [0.05, 5]%")
    if pa >= 200_000.0:
        issues.append(f"pressure {pa:.1f} Pa >= 200 kPa")
    f_over_p = f / pa
    if np.any(f_over_p < 4.0e-4) or np.any(f_over_p > 10.0):
        issues.append("frequency/pressure ratio outside [4e-4, 10] Hz/Pa")
    if issues:
        warnings.warn(
            "ISO 9613-1 Clause 7.1 ±10% accuracy range exceeded: " + "; ".join(issues),
            PhysicsValidityWarning,
            stacklevel=3,
        )


@overload
def attenuation_coefficient_db_per_m(
    frequencies_hz: float,
    temperature_c: float = ...,
    relative_humidity_pct: float = ...,
    pressure_pa: float = ...,
    *,
    exact_midband: bool = ...,
    warn_validity: bool = ...,
) -> float: ...


@overload
def attenuation_coefficient_db_per_m(
    frequencies_hz: NDArray[np.float64] | list[float] | tuple[float, ...],
    temperature_c: float = ...,
    relative_humidity_pct: float = ...,
    pressure_pa: float = ...,
    *,
    exact_midband: bool = ...,
    warn_validity: bool = ...,
) -> NDArray[np.float64]: ...


def attenuation_coefficient_db_per_m(
    frequencies_hz: float | ArrayLike,
    temperature_c: float = 20.0,
    relative_humidity_pct: float = 50.0,
    pressure_pa: float = ISO9613_REF_PRESSURE_PA,
    *,
    exact_midband: bool = False,
    warn_validity: bool = True,
) -> float | NDArray[np.float64]:
    """Compute pure-tone atmospheric attenuation coefficient alpha [dB/m] (ISO 9613-1 Eq. 5).

    Args:
        frequencies_hz: Scalar or array of sound frequencies [Hz] (> 0).
        temperature_c: Ambient air temperature [°C].
        relative_humidity_pct: Relative humidity [%] in [0, 100].
        pressure_pa: Static atmospheric pressure [Pa] (> 0).
        exact_midband: If True, snap frequencies to exact ISO 9613-1 Eq. (6) midbands.
        warn_validity: If True, warn when inputs exceed Clause 7.1 ±10% bounds.

    Returns:
        Attenuation coefficient alpha in dB/m (float if scalar input, else float64 ndarray).
    """
    is_scalar = np.ndim(frequencies_hz) == 0
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be finite and > 0 Hz.")

    t_k, rh, pa = _validate_thermo(
        float(temperature_c) + KELVIN_OFFSET, relative_humidity_pct, pressure_pa
    )
    if exact_midband:
        f = exact_third_octave_midband(f)

    h_pct = molar_concentration_water_vapour(rh, t_k, pa)
    if warn_validity:
        _check_clause7_validity(f, t_k, h_pct, pa)

    fr_o = relaxation_frequency_oxygen(h_pct, pa)
    fr_n = relaxation_frequency_nitrogen(h_pct, t_k, pa)

    tau = t_k / ISO9613_REF_TEMP_K
    pa_ratio = pa / ISO9613_REF_PRESSURE_PA

    classical = _CLASSICAL_COEFF * (1.0 / pa_ratio) * math.sqrt(tau)
    x_o = _OXYGEN_COEFF * math.exp(-_OXYGEN_TEMP_K / t_k)
    x_n = _NITROGEN_COEFF * math.exp(-_NITROGEN_TEMP_K / t_k)

    relax_sum = (tau ** -2.5) * (_debye_term(x_o, fr_o, f) + _debye_term(x_n, fr_n, f))
    alpha = _ALPHA_PREFACTOR * (f * (f * classical) + relax_sum)

    if is_scalar:
        return float(alpha[0])
    return np.asarray(alpha, dtype=np.float64)


def integrate_path_absorption_db(
    frequencies_hz: ArrayLike,
    segment_lengths_m: ArrayLike,
    segment_temps_c: ArrayLike,
    segment_rh_pct: ArrayLike,
    segment_pressures_pa: ArrayLike,
    *,
    warn_validity: bool = False,
) -> NDArray[np.float64]:
    """Integrate atmospheric absorption along a segmented/curved ray path [dB].

    Uses left Riemann summation along ray arc segments (Schäfer & Vorländer 2021, Sec. 2.5).
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if f.ndim != 1 or f.size == 0 or np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be finite and > 0 Hz.")
    ds = np.atleast_1d(np.asarray(segment_lengths_m, dtype=np.float64))
    temps = np.atleast_1d(np.asarray(segment_temps_c, dtype=np.float64))
    rhs = np.atleast_1d(np.asarray(segment_rh_pct, dtype=np.float64))
    pressures = np.atleast_1d(np.asarray(segment_pressures_pa, dtype=np.float64))

    if not (ds.shape == temps.shape == rhs.shape == pressures.shape):
        raise InvalidPhysicsInputError(
            "segment_lengths_m", "all segment arrays must have the same length."
        )
    if np.any(ds < 0.0) or np.any(~np.isfinite(ds)):
        raise InvalidPhysicsInputError("segment_lengths_m", "must be finite and >= 0 m.")

    total_db = np.zeros(f.shape, dtype=np.float64)
    for seg_len, t_c, rh, pa in zip(ds, temps, rhs, pressures, strict=True):
        if seg_len == 0.0:
            continue
        alpha = attenuation_coefficient_db_per_m(
            f,
            temperature_c=float(t_c),
            relative_humidity_pct=float(rh),
            pressure_pa=float(pa),
            warn_validity=warn_validity,
        )
        total_db += np.asarray(alpha, dtype=np.float64) * float(seg_len)
    return total_db
