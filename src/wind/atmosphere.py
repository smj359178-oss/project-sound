"""Horizontally stratified atmosphere model combining temperature, pressure, humidity, and wind.

Provides:
- Adiabatic sound speed c(z) = sqrt(gamma * R * T(z)) and analytical dc/dz
- Effective sound speed c_eff(z, phi) = c(z) + u_SR(z, phi) and its gradient
- Barometric pressure p(z) (constant or ISO 2533 ISA)
- Fast scalar evaluation `eval_ray_state(z)` tailored for RK4 3-D ray integration
- Preset builders for Harmonoise (Defrance et al. 2007) and Wilson et al. (2015) regimes
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from src.config.defaults import (
    DRY_ADIABATIC_LAPSE_RATE_K_M,
    GAMMA_AIR,
    HARMONOISE_ADIABATIC_LAPSE_RATE_K_M,
    HARMONOISE_INV_MO_LENGTH_PER_M,
    HARMONOISE_SURFACE_TEMP_C,
    HARMONOISE_TEMP_SCALE_K,
    ISA_LAPSE_RATE_K_M,
    ISA_PRESSURE_EXPONENT,
    ISA_SEA_LEVEL_TEMP_K,
    ISO9613_REF_PRESSURE_PA,
    KELVIN_OFFSET,
    R_AIR,
    VON_KARMAN_K,
    WILSON_2015_REGIMES,
)
from src.core.exceptions import InvalidPhysicsInputError, PhysicsValidityWarning
from src.core.schemas import AtmosphereConfig, WindConfig, WindDirectionConvention
from src.wind.profiles import (
    WindProfile,
    _check_non_negative_height_array,
    _check_non_negative_height_scalar,
)

_GAMMA_R: float = GAMMA_AIR * R_AIR
_ISA_TROPOPAUSE_M: float = 11_000.0
_ISA_TROPOPAUSE_TEMP_K: float = ISA_SEA_LEVEL_TEMP_K + ISA_LAPSE_RATE_K_M * _ISA_TROPOPAUSE_M
_ISA_TROPOPAUSE_PRESSURE_PA: float = ISO9613_REF_PRESSURE_PA * (
    (1.0 + ISA_LAPSE_RATE_K_M * _ISA_TROPOPAUSE_M / ISA_SEA_LEVEL_TEMP_K) ** ISA_PRESSURE_EXPONENT
)

# Representative 10 m wind speeds [m/s] for Harmonoise classes W1..W5 (Defrance 2007, Table I)
_HARMONOISE_WIND_CLASS_SPEEDS_M_S: dict[str, float] = {
    "W1": 0.5,
    "W2": 2.0,
    "W3": 4.5,
    "W4": 8.0,
    "W5": 12.0,
}


class StratifiedAtmosphere:
    """Complete vertically stratified moving atmosphere for outdoor acoustic propagation."""

    def __init__(
        self,
        atmosphere: AtmosphereConfig | None = None,
        wind: WindConfig | None = None,
    ) -> None:
        self._atm_cfg = atmosphere if atmosphere is not None else AtmosphereConfig()
        self._wind_profile = WindProfile(wind if wind is not None else WindConfig(profile_type="zero"))

        self._t0_k: float = self._atm_cfg.ground_temp_c + KELVIN_OFFSET
        self._c0: float = math.sqrt(_GAMMA_R * self._t0_k)
        self._z0: float = self._atm_cfg.roughness_length_m

        # Precompute profile-specific coefficients
        self._a_c: float = 0.0
        self._b_c_stab: float = 0.0
        self._b_c_lapse: float = 0.0
        self._unstable_z_cap: float = math.inf
        self._log_temp_coeff: float = 0.0
        self._spline_t: CubicSpline | None = None
        self._spline_dt: CubicSpline | None = None
        self._t_z_min: float = 0.0
        self._t_z_max: float = math.inf

        ttype = self._atm_cfg.temp_profile_type
        if ttype == "loglin":
            mo_l = self._atm_cfg.monin_obukhov_length_m
            if mo_l is not None and mo_l == 0.0:
                raise InvalidPhysicsInputError("monin_obukhov_length_m", "must be non-zero.")
            inv_l = 0.0 if mo_l is None else 1.0 / mo_l
            beta_t = 4.7 if self._atm_cfg.is_night else 0.74
            t_star = self._atm_cfg.temp_scale_k
            prefactor = 0.5 * (_GAMMA_R / self._c0)
            self._a_c = prefactor * 0.74 * (t_star / VON_KARMAN_K)
            self._b_c_stab = prefactor * (t_star / VON_KARMAN_K) * beta_t * inv_l
            self._b_c_lapse = prefactor * self._atm_cfg.temp_gradient_k_m
            if not self._atm_cfg.is_night and mo_l is not None and mo_l < 0.0:
                self._unstable_z_cap = 0.5 * abs(mo_l)
        elif ttype == "log_temp":
            zr = self._atm_cfg.log_temp_ref_height_m
            if not math.isfinite(zr) or zr <= 0.0:
                raise InvalidPhysicsInputError("log_temp_ref_height_m", "must be > 0 m.")
            self._log_temp_coeff = self._atm_cfg.log_temp_delta_k / math.log1p(zr / self._z0)
        elif ttype == "tabulated":
            assert self._atm_cfg.tabulated_heights_m is not None
            assert self._atm_cfg.tabulated_temps_c is not None
            zh = self._atm_cfg.tabulated_heights_m
            tk = self._atm_cfg.tabulated_temps_c + KELVIN_OFFSET
            self._t_z_min = float(zh[0])
            self._t_z_max = float(zh[-1])
            self._spline_t = CubicSpline(zh, tk, bc_type="not-a-knot")
            self._spline_dt = self._spline_t.derivative(1)

    @property
    def atmosphere_config(self) -> AtmosphereConfig:
        return self._atm_cfg

    @property
    def wind_config(self) -> WindConfig:
        return self._wind_profile.config

    @property
    def wind(self) -> WindProfile:
        return self._wind_profile

    def _sound_speed_and_grad_scalar(self, z: float) -> tuple[float, float]:
        """Fast scalar (c(z), dc/dz) evaluation [m/s, 1/s]."""
        ttype = self._atm_cfg.temp_profile_type
        if ttype == "constant":
            return (self._c0, 0.0)
        if ttype == "linear":
            t_k = self._t0_k + self._atm_cfg.temp_gradient_k_m * z
            if t_k <= 0.0:
                raise InvalidPhysicsInputError(
                    "z_m", f"linear temperature profile reached non-positive temperature at z={z} m."
                )
            c = math.sqrt(_GAMMA_R * t_k)
            dc = 0.5 * (_GAMMA_R / c) * self._atm_cfg.temp_gradient_k_m
            return (c, dc)
        if ttype == "isa":
            if z <= _ISA_TROPOPAUSE_M:
                t_k = ISA_SEA_LEVEL_TEMP_K + ISA_LAPSE_RATE_K_M * z
                c = math.sqrt(_GAMMA_R * t_k)
                dc = 0.5 * (_GAMMA_R / c) * ISA_LAPSE_RATE_K_M
                return (c, dc)
            return (math.sqrt(_GAMMA_R * _ISA_TROPOPAUSE_TEMP_K), 0.0)
        if ttype == "loglin":
            if z <= self._unstable_z_cap:
                c = self._c0 + self._a_c * math.log1p(z / self._z0) + (self._b_c_stab + self._b_c_lapse) * z
                dc = self._a_c / (z + self._z0) + self._b_c_stab + self._b_c_lapse
            else:
                c = (
                    self._c0
                    + self._a_c * math.log1p(z / self._z0)
                    + self._b_c_stab * self._unstable_z_cap
                    + self._b_c_lapse * z
                )
                dc = self._a_c / (z + self._z0) + self._b_c_lapse
            if c <= 0.0:
                raise InvalidPhysicsInputError(
                    "z_m", f"loglin sound speed reached non-positive value at z={z} m."
                )
            return (c, dc)
        if ttype == "log_temp":
            t_k = self._t0_k + self._log_temp_coeff * math.log1p(z / self._z0)
            if t_k <= 0.0:
                raise InvalidPhysicsInputError(
                    "z_m", f"log_temp profile reached non-positive temperature at z={z} m."
                )
            dt = self._log_temp_coeff / (z + self._z0)
            c = math.sqrt(_GAMMA_R * t_k)
            dc = 0.5 * (_GAMMA_R / c) * dt
            return (c, dc)

        # tabulated
        assert self._spline_t is not None and self._spline_dt is not None
        if z < self._t_z_min:
            t_k = float(self._spline_t(self._t_z_min))
            dt = 0.0
        elif z > self._t_z_max:
            t_k = float(self._spline_t(self._t_z_max))
            dt = 0.0
        else:
            t_k = float(self._spline_t(z))
            dt = float(self._spline_dt(z))
        if t_k <= 0.0:
            raise InvalidPhysicsInputError(
                "z_m", f"tabulated temperature spline became non-positive at z={z} m."
            )
        c = math.sqrt(_GAMMA_R * t_k)
        return (c, 0.5 * (_GAMMA_R / c) * dt)

    def eval_ray_state(self, z_m: float) -> tuple[float, float, float, float, float, float]:
        """Fast scalar evaluation for 3-D RK4 ray tracing.

        Returns:
            (c, dc_dz, vx, vy, dvx_dz, dvy_dz) in strict SI units.
        """
        z = _check_non_negative_height_scalar(z_m)
        c, dc_dz = self._sound_speed_and_grad_scalar(z)
        v_mag, dv_dz = self._wind_profile.speed_and_gradient_scalar(z)
        ex, ey = self._wind_profile.unit_direction_xy
        return (c, dc_dz, v_mag * ex, v_mag * ey, dv_dz * ex, dv_dz * ey)

    def sound_speed_m_s(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Adiabatic sound speed c(z) [m/s]."""
        if np.ndim(z_m) == 0:
            z = _check_non_negative_height_scalar(float(z_m))
            return self._sound_speed_and_grad_scalar(z)[0]
        z_arr = _check_non_negative_height_array(z_m)
        return np.array(
            [self._sound_speed_and_grad_scalar(float(zi))[0] for zi in z_arr], dtype=np.float64
        )

    def sound_speed_gradient_per_s(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Vertical adiabatic sound speed gradient dc/dz [1/s]."""
        if np.ndim(z_m) == 0:
            z = _check_non_negative_height_scalar(float(z_m))
            return self._sound_speed_and_grad_scalar(z)[1]
        z_arr = _check_non_negative_height_array(z_m)
        return np.array(
            [self._sound_speed_and_grad_scalar(float(zi))[1] for zi in z_arr], dtype=np.float64
        )

    def temperature_k(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Air temperature T(z) [K] consistent with c(z) = sqrt(gamma * R * T(z))."""
        c = self.sound_speed_m_s(z_m)
        if isinstance(c, float):
            return (c * c) / _GAMMA_R
        return (c * c) / _GAMMA_R

    def temperature_c(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Air temperature T(z) [°C]."""
        tk = self.temperature_k(z_m)
        return tk - KELVIN_OFFSET

    def pressure_pa(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Static atmospheric pressure p(z) [Pa] (ISA barometric law for 'isa', else constant)."""
        if np.ndim(z_m) == 0:
            z = _check_non_negative_height_scalar(float(z_m))
            if self._atm_cfg.temp_profile_type == "isa":
                if z <= _ISA_TROPOPAUSE_M:
                    return float(
                        ISO9613_REF_PRESSURE_PA
                        * ((1.0 + ISA_LAPSE_RATE_K_M * z / ISA_SEA_LEVEL_TEMP_K) ** ISA_PRESSURE_EXPONENT)
                    )
                return _ISA_TROPOPAUSE_PRESSURE_PA
            return self._atm_cfg.ground_pressure_pa

        z_arr = _check_non_negative_height_array(z_m)
        if self._atm_cfg.temp_profile_type == "isa":
            in_trop = z_arr <= _ISA_TROPOPAUSE_M
            z_safe = np.where(in_trop, z_arr, 0.0)
            p_trop = ISO9613_REF_PRESSURE_PA * (
                (1.0 + ISA_LAPSE_RATE_K_M * z_safe / ISA_SEA_LEVEL_TEMP_K) ** ISA_PRESSURE_EXPONENT
            )
            return np.where(in_trop, p_trop, _ISA_TROPOPAUSE_PRESSURE_PA)
        return np.full_like(z_arr, self._atm_cfg.ground_pressure_pa)

    def relative_humidity_pct(self, z_m: float | ArrayLike) -> float | NDArray[np.float64]:
        """Relative humidity [%] (horizontally and vertically uniform in Phase 1)."""
        if np.ndim(z_m) == 0:
            _check_non_negative_height_scalar(float(z_m))
            return self._atm_cfg.relative_humidity_pct
        z_arr = _check_non_negative_height_array(z_m)
        return np.full_like(z_arr, self._atm_cfg.relative_humidity_pct)

    def effective_sound_speed_m_s(
        self,
        z_m: float | ArrayLike,
        propagation_azimuth_deg: float,
        *,
        warn_validity: bool = True,
    ) -> float | NDArray[np.float64]:
        """Effective sound speed c_eff(z, phi) = c(z) + u_SR(z, phi) [m/s]."""
        c = self.sound_speed_m_s(z_m)
        u = self._wind_profile.component_along_azimuth_m_s(
            z_m, propagation_azimuth_deg, warn_validity=warn_validity
        )
        return c + u  # type: ignore[operator]

    def effective_sound_speed_gradient_per_s(
        self,
        z_m: float | ArrayLike,
        propagation_azimuth_deg: float,
        *,
        warn_validity: bool = True,
    ) -> float | NDArray[np.float64]:
        """Vertical gradient dc_eff/dz(z, phi) = dc/dz + du_SR/dz [1/s]."""
        dc = self.sound_speed_gradient_per_s(z_m)
        du = self._wind_profile.component_gradient_along_azimuth_per_s(
            z_m, propagation_azimuth_deg, warn_validity=warn_validity
        )
        return dc + du  # type: ignore[operator]


def from_harmonoise_class(
    wind_class: str,
    stability_class: str,
    *,
    wind_direction_deg: float = 0.0,
    direction_convention: WindDirectionConvention = "to",
    roughness_length_m: float = 0.10,
    speed_10m_m_s: float | None = None,
    relative_humidity_pct: float = 70.0,
) -> StratifiedAtmosphere:
    """Build a StratifiedAtmosphere from Harmonoise meteorological classes (Defrance et al. 2007).

    Args:
        wind_class: One of "W1", "W2", "W3", "W4", "W5" (Table I).
        stability_class: One of "S1", "S2", "S3" (day) or "S4", "S5" (night) (Table III).
        wind_direction_deg: Wind direction angle [deg].
        direction_convention: "to" or "from_meteo".
        roughness_length_m: Aerodynamic roughness length z0 [m] (default 0.10 m).
        speed_10m_m_s: Optional explicit 10 m wind speed; defaults to class midpoint.
        relative_humidity_pct: Relative humidity [%].
    """
    wc = wind_class.strip().upper()
    sc = stability_class.strip().upper()
    if (wc, sc) not in HARMONOISE_INV_MO_LENGTH_PER_M:
        raise InvalidPhysicsInputError(
            "wind_class/stability_class",
            f"invalid Harmonoise class pair ({wind_class!r}, {stability_class!r}). "
            "Use W1..W5 and S1..S5.",
        )

    inv_l = HARMONOISE_INV_MO_LENGTH_PER_M[(wc, sc)]
    mo_l = None if inv_l == 0.0 else 1.0 / inv_l
    t_star = HARMONOISE_TEMP_SCALE_K[(wc, sc)]
    t0_c = HARMONOISE_SURFACE_TEMP_C[sc]
    is_night = sc in ("S4", "S5")
    v10 = _HARMONOISE_WIND_CLASS_SPEEDS_M_S[wc] if speed_10m_m_s is None else float(speed_10m_m_s)

    atm_cfg = AtmosphereConfig(
        temp_profile_type="loglin",
        ground_temp_c=t0_c,
        temp_gradient_k_m=HARMONOISE_ADIABATIC_LAPSE_RATE_K_M,
        relative_humidity_pct=relative_humidity_pct,
        roughness_length_m=roughness_length_m,
        temp_scale_k=t_star,
        monin_obukhov_length_m=mo_l,
        is_night=is_night,
    )
    wind_cfg = WindConfig(
        profile_type="loglin",
        speed_ref_m_s=v10,
        ref_height_m=10.0,
        direction_deg=wind_direction_deg,
        direction_convention=direction_convention,
        roughness_length_m=roughness_length_m,
        monin_obukhov_length_m=mo_l,
        is_night=is_night,
    )
    return StratifiedAtmosphere(atm_cfg, wind_cfg)


def from_wilson_regime(
    regime_name: str,
    *,
    wind_direction_deg: float = 0.0,
    direction_convention: WindDirectionConvention = "to",
    roughness_length_m: float = 0.10,
    ground_temp_c: float = 15.0,
    relative_humidity_pct: float = 50.0,
) -> StratifiedAtmosphere:
    """Build a StratifiedAtmosphere approximating one of the 4 Wilson et al. (2015) ASL regimes.

    Regimes:
        - "high_wind_neutral": u* = 0.6 m/s, neutral adiabatic lapse rate
        - "low_wind_clear_day": u* = 0.1 m/s, strong daytime unstable lapse (upward refraction)
        - "low_wind_cloudy": zero wind, neutral adiabatic lapse rate
        - "low_wind_clear_night": u* = 0.08 m/s, nighttime stable inversion (downward refraction)
    """
    key = regime_name.strip().lower()
    if key not in WILSON_2015_REGIMES:
        raise InvalidPhysicsInputError(
            "regime_name", f"must be one of {sorted(WILSON_2015_REGIMES.keys())}."
        )
    u_star = float(WILSON_2015_REGIMES[key]["u_star_m_s"])

    if key == "high_wind_neutral":
        atm = AtmosphereConfig(
            temp_profile_type="linear",
            ground_temp_c=ground_temp_c,
            temp_gradient_k_m=DRY_ADIABATIC_LAPSE_RATE_K_M,
            relative_humidity_pct=relative_humidity_pct,
        )
        wind = WindConfig(
            profile_type="log_continuous",
            direction_deg=wind_direction_deg,
            direction_convention=direction_convention,
            roughness_length_m=roughness_length_m,
            friction_velocity_m_s=u_star,
        )
    elif key == "low_wind_clear_day":
        atm = AtmosphereConfig(
            temp_profile_type="loglin",
            ground_temp_c=ground_temp_c,
            temp_gradient_k_m=DRY_ADIABATIC_LAPSE_RATE_K_M,
            relative_humidity_pct=relative_humidity_pct,
            roughness_length_m=roughness_length_m,
            temp_scale_k=-0.40,
            monin_obukhov_length_m=-20.0,
            is_night=False,
        )
        wind = WindConfig(
            profile_type="loglin",
            direction_deg=wind_direction_deg,
            direction_convention=direction_convention,
            roughness_length_m=roughness_length_m,
            friction_velocity_m_s=u_star,
            monin_obukhov_length_m=-20.0,
            is_night=False,
        )
    elif key == "low_wind_cloudy":
        atm = AtmosphereConfig(
            temp_profile_type="linear",
            ground_temp_c=ground_temp_c,
            temp_gradient_k_m=DRY_ADIABATIC_LAPSE_RATE_K_M,
            relative_humidity_pct=relative_humidity_pct,
        )
        wind = WindConfig(profile_type="zero")
    else:  # low_wind_clear_night
        warnings.warn(
            "MOST similarity theory loses validity under strong nocturnal inversions "
            "(Wilson et al. 2015); loglin inversion parameters represent a moderate nighttime boundary layer.",
            PhysicsValidityWarning,
            stacklevel=2,
        )
        atm = AtmosphereConfig(
            temp_profile_type="loglin",
            ground_temp_c=ground_temp_c,
            temp_gradient_k_m=DRY_ADIABATIC_LAPSE_RATE_K_M,
            relative_humidity_pct=relative_humidity_pct,
            roughness_length_m=roughness_length_m,
            temp_scale_k=0.30,
            monin_obukhov_length_m=25.0,
            is_night=True,
        )
        wind = WindConfig(
            profile_type="loglin",
            direction_deg=wind_direction_deg,
            direction_convention=direction_convention,
            roughness_length_m=roughness_length_m,
            friction_velocity_m_s=u_star,
            monin_obukhov_length_m=25.0,
            is_night=True,
        )
    return StratifiedAtmosphere(atm, wind)