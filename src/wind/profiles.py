"""Vertical horizontal-wind profiles and analytical derivatives for outdoor acoustics.

All quantities are in strict SI units (m, s, rad).

Supported profiles:
- "zero": V(z) = 0
- "constant": V(z) = V_ref
- "linear": V(z) = V0 + g * z (or V(z) = (V_ref / z_ref) * z if gradient == 0)
- "log_continuous": V(z) = (u*/K) * ln(1 + z / z0) [Defrance 2007 Eq. 19; Baumann 2026 Eq. 14]
- "log_clamped": V(z) = (u*/K) * ln(z / z0) for z > z0 else 0 [Schäfer 2021 Eq. 2; Gharbi 2026 Eq. 4]
- "loglin": V(z) = a_V * ln(1 + z / z0) + b_V * z [Defrance 2007 Eq. 19 MOST/Businger-Paulson]
- "tabulated": C2 cubic spline interpolation over measured heights [Schäfer 2021 Sec. 2.1]
"""

from __future__ import annotations

import math
import warnings
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from src.config.defaults import VON_KARMAN_K
from src.core.exceptions import InvalidPhysicsInputError, PhysicsValidityWarning
from src.core.schemas import WindConfig, WindDirectionConvention


def wind_direction_unit_vector(
    direction_deg: float,
    convention: WindDirectionConvention = "to",
) -> tuple[float, float]:
    """Return horizontal unit vector (ex, ey) pointing in the direction the wind blows TOWARD.

    Coordinate frame: +x = East, +y = North.
    - convention == "to": mathematical azimuth counter-clockwise from +x (0° = +x, 90° = +y).
    - convention == "from_meteo": meteorological compass bearing the wind blows FROM
      (0° = North wind blowing toward -y, 90° = East wind blowing toward -x,
       270° = West wind blowing toward +x; matches Gharbi 2026, Baumann 2026, Defrance 2007).
    """
    ang_deg = float(direction_deg)
    if not math.isfinite(ang_deg):
        raise InvalidPhysicsInputError("direction_deg", "must be finite.")
    rad = math.radians(ang_deg)

    if convention == "to":
        ex = math.cos(rad)
        ey = math.sin(rad)
    elif convention == "from_meteo":
        ex = -math.sin(rad)
        ey = -math.cos(rad)
    else:
        raise InvalidPhysicsInputError("convention", "must be 'to' or 'from_meteo'.")

    # Clean floating-point -0.0 / 1e-16 noise on cardinal axes
    if abs(ex) < 1e-15:
        ex = 0.0
    if abs(ey) < 1e-15:
        ey = 0.0
    return (ex, ey)


def wind_to_azimuth_deg(
    direction_deg: float,
    convention: WindDirectionConvention = "to",
) -> float:
    """Convert any wind direction specification to canonical 'to' azimuth in [0, 360) deg."""
    ex, ey = wind_direction_unit_vector(direction_deg, convention)
    return float(math.degrees(math.atan2(ey, ex)) % 360.0)


def _check_non_negative_height_scalar(z: float) -> float:
    val = float(z)
    if not math.isfinite(val) or val < 0.0:
        raise InvalidPhysicsInputError("z_m", "height must be finite and >= 0 m.")
    return val


def _check_non_negative_height_array(z: ArrayLike) -> NDArray[np.float64]:
    arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise InvalidPhysicsInputError("z_m", "all heights must be finite and >= 0 m.")
    return arr


class WindProfile:
    """Stratified horizontal wind profile V(z) and analytical vertical shear dV/dz."""

    def __init__(self, config: WindConfig) -> None:
        self._config = config
        self._ex, self._ey = wind_direction_unit_vector(
            config.direction_deg, config.direction_convention
        )
        self._to_azimuth_deg = wind_to_azimuth_deg(
            config.direction_deg, config.direction_convention
        )

        # Precompute profile coefficients for O(1) evaluation inside RK4 loops
        self._a_v: float = 0.0
        self._b_v: float = 0.0
        self._v0: float = 0.0
        self._z0: float = config.roughness_length_m
        self._inv_l: float = (
            0.0 if config.monin_obukhov_length_m is None else 1.0 / config.monin_obukhov_length_m
        )
        self._beta_m: float = 4.7 if config.is_night else 1.0
        self._unstable_z_cap: float = (
            0.5 * abs(config.monin_obukhov_length_m)
            if (
                config.profile_type == "loglin"
                and not config.is_night
                and config.monin_obukhov_length_m is not None
                and config.monin_obukhov_length_m < 0.0
            )
            else math.inf
        )
        self._spline: CubicSpline | None = None
        self._spline_deriv: CubicSpline | None = None
        self._z_min: float = 0.0
        self._z_max: float = math.inf

        ptype = config.profile_type
        if ptype == "zero":
            pass
        elif ptype == "constant":
            self._v0 = config.speed_ref_m_s
        elif ptype == "linear":
            if config.linear_gradient_per_s != 0.0:
                self._v0 = config.speed_ref_m_s
                self._b_v = config.linear_gradient_per_s
            else:
                # Calibrate linear shear from ground (V=0) through (ref_height, speed_ref)
                self._v0 = 0.0
                self._b_v = config.speed_ref_m_s / config.ref_height_m
        elif ptype == "log_continuous":
            if config.friction_velocity_m_s is not None:
                self._a_v = config.friction_velocity_m_s / VON_KARMAN_K
            else:
                denom = math.log1p(config.ref_height_m / self._z0)
                self._a_v = config.speed_ref_m_s / denom
        elif ptype == "log_clamped":
            if config.friction_velocity_m_s is not None:
                self._a_v = config.friction_velocity_m_s / VON_KARMAN_K
            else:
                if config.speed_ref_m_s > 0.0 and config.ref_height_m <= self._z0:
                    raise InvalidPhysicsInputError(
                        "ref_height_m",
                        "must be > roughness_length_m for 'log_clamped' wind profile.",
                    )
                denom = math.log(config.ref_height_m / self._z0)
                self._a_v = 0.0 if config.speed_ref_m_s == 0.0 else config.speed_ref_m_s / denom
        elif ptype == "loglin":
            if config.friction_velocity_m_s is not None:
                self._a_v = config.friction_velocity_m_s / VON_KARMAN_K
                self._b_v = self._a_v * self._beta_m * self._inv_l
            else:
                z_ref_eff = min(config.ref_height_m, self._unstable_z_cap)
                denom = (
                    math.log1p(config.ref_height_m / self._z0)
                    + self._beta_m * self._inv_l * z_ref_eff
                )
                if denom <= 0.0:
                    raise InvalidPhysicsInputError(
                        "monin_obukhov_length_m",
                        "loglin profile denominator is non-positive at ref_height_m.",
                    )
                self._a_v = config.speed_ref_m_s / denom
                self._b_v = self._a_v * self._beta_m * self._inv_l
        elif ptype == "tabulated":
            assert config.tabulated_heights_m is not None
            assert config.tabulated_speeds_m_s is not None
            zh = config.tabulated_heights_m
            vs = config.tabulated_speeds_m_s
            self._z_min = float(zh[0])
            self._z_max = float(zh[-1])
            self._spline = CubicSpline(zh, vs, bc_type="not-a-knot")
            self._spline_deriv = self._spline.derivative(1)

    @property
    def config(self) -> WindConfig:
        return self._config

    @property
    def unit_direction_xy(self) -> tuple[float, float]:
        """Unit vector (ex, ey) pointing in the direction the wind blows toward."""
        return (self._ex, self._ey)

    @property
    def to_azimuth_deg(self) -> float:
        """Direction the wind blows toward in [0, 360) degrees (0° = +x, 90° = +y)."""
        return self._to_azimuth_deg

    @property
    def log_coeff_a(self) -> float:
        """Logarithmic profile coefficient a_V [m/s] (= u* / K for log/loglin profiles)."""
        return self._a_v

    @property
    def linear_coeff_b(self) -> float:
        """Linear profile coefficient b_V [1/s]."""
        return self._b_v

    def _warn_loglin_range(self, max_z: float) -> None:
        """Warn if daytime unstable MOST linearization z/L >= -0.5 is exceeded (Defrance 2007)."""
        mo_l = self._config.monin_obukhov_length_m
        if (
            self._config.profile_type == "loglin"
            and not self._config.is_night
            and mo_l is not None
            and mo_l < 0.0
            and (max_z / mo_l) < -0.5
        ):
            warnings.warn(
                f"Harmonoise daytime loglin linearization valid for z < 0.5*|L| = {0.5 * abs(mo_l):.2f} m "
                f"(Defrance et al. 2007, Sec. 4.4.1); evaluated at z = {max_z:.2f} m.",
                PhysicsValidityWarning,
                stacklevel=3,
            )

    def speed_and_gradient_scalar(self, z_m: float) -> tuple[float, float]:
        """Fast scalar (V(z), dV/dz) evaluation for inner ODE loops (no array allocations)."""
        z = _check_non_negative_height_scalar(z_m)
        ptype = self._config.profile_type

        if ptype == "zero":
            return (0.0, 0.0)
        if ptype == "constant":
            return (self._v0, 0.0)
        if ptype == "linear":
            return (self._v0 + self._b_v * z, self._b_v)
        if ptype == "log_continuous":
            return (self._a_v * math.log1p(z / self._z0), self._a_v / (z + self._z0))
        if ptype == "log_clamped":
            if z <= self._z0:
                return (0.0, 0.0)
            return (self._a_v * math.log(z / self._z0), self._a_v / z)
        if ptype == "loglin":
            if z <= self._unstable_z_cap:
                v = self._a_v * math.log1p(z / self._z0) + self._b_v * z
                dv = self._a_v / (z + self._z0) + self._b_v
            else:
                v = self._a_v * math.log1p(z / self._z0) + self._b_v * self._unstable_z_cap
                dv = self._a_v / (z + self._z0)
            return (v, dv)
        # tabulated
        assert self._spline is not None and self._spline_deriv is not None
        if z < self._z_min:
            return (float(self._spline(self._z_min)), 0.0)
        if z > self._z_max:
            return (float(self._spline(self._z_max)), 0.0)
        return (float(self._spline(z)), float(self._spline_deriv(z)))

    @overload
    def speed_m_s(self, z_m: float, *, warn_validity: bool = ...) -> float: ...

    @overload
    def speed_m_s(
        self, z_m: NDArray[np.float64] | list[float] | tuple[float, ...], *, warn_validity: bool = ...
    ) -> NDArray[np.float64]: ...

    def speed_m_s(
        self, z_m: float | ArrayLike, *, warn_validity: bool = True
    ) -> float | NDArray[np.float64]:
        """Evaluate scalar or vectorized horizontal wind speed magnitude V(z) [m/s]."""
        if np.ndim(z_m) == 0:
            z = _check_non_negative_height_scalar(float(z_m))
            if warn_validity:
                self._warn_loglin_range(z)
            return self.speed_and_gradient_scalar(z)[0]

        z_arr = _check_non_negative_height_array(z_m)
        if warn_validity and z_arr.size > 0:
            self._warn_loglin_range(float(np.max(z_arr)))

        ptype = self._config.profile_type
        if ptype == "zero":
            return np.zeros_like(z_arr)
        if ptype == "constant":
            return np.full_like(z_arr, self._v0)
        if ptype == "linear":
            return self._v0 + self._b_v * z_arr
        if ptype == "log_continuous":
            return self._a_v * np.log1p(z_arr / self._z0)
        if ptype == "log_clamped":
            above = z_arr > self._z0
            safe_z = np.where(above, z_arr, self._z0)
            return np.where(above, self._a_v * np.log(safe_z / self._z0), 0.0)
        if ptype == "loglin":
            z_eff = np.minimum(z_arr, self._unstable_z_cap)
            return self._a_v * np.log1p(z_arr / self._z0) + self._b_v * z_eff

        assert self._spline is not None
        z_clipped = np.clip(z_arr, self._z_min, self._z_max)
        return np.asarray(self._spline(z_clipped), dtype=np.float64)

    @overload
    def speed_gradient_per_s(self, z_m: float, *, warn_validity: bool = ...) -> float: ...

    @overload
    def speed_gradient_per_s(
        self, z_m: NDArray[np.float64] | list[float] | tuple[float, ...], *, warn_validity: bool = ...
    ) -> NDArray[np.float64]: ...

    def speed_gradient_per_s(
        self, z_m: float | ArrayLike, *, warn_validity: bool = True
    ) -> float | NDArray[np.float64]:
        """Evaluate analytical vertical wind shear dV/dz [1/s]."""
        if np.ndim(z_m) == 0:
            z = _check_non_negative_height_scalar(float(z_m))
            if warn_validity:
                self._warn_loglin_range(z)
            return self.speed_and_gradient_scalar(z)[1]

        z_arr = _check_non_negative_height_array(z_m)
        if warn_validity and z_arr.size > 0:
            self._warn_loglin_range(float(np.max(z_arr)))

        ptype = self._config.profile_type
        if ptype in ("zero", "constant"):
            return np.zeros_like(z_arr)
        if ptype == "linear":
            return np.full_like(z_arr, self._b_v)
        if ptype == "log_continuous":
            return self._a_v / (z_arr + self._z0)
        if ptype == "log_clamped":
            above = z_arr > self._z0
            safe_z = np.where(above, z_arr, 1.0)
            return np.where(above, self._a_v / safe_z, 0.0)
        if ptype == "loglin":
            b_eff = np.where(z_arr <= self._unstable_z_cap, self._b_v, 0.0)
            return self._a_v / (z_arr + self._z0) + b_eff

        assert self._spline_deriv is not None
        inside = (z_arr >= self._z_min) & (z_arr <= self._z_max)
        z_clipped = np.clip(z_arr, self._z_min, self._z_max)
        return np.where(inside, np.asarray(self._spline_deriv(z_clipped), dtype=np.float64), 0.0)

    def vector_xy_m_s(
        self, z_m: float | ArrayLike, *, warn_validity: bool = True
    ) -> tuple[float, float] | NDArray[np.float64]:
        """Return horizontal wind vector (vx, vy) [m/s]; tuple for scalar z, shape (N, 2) for array."""
        v = self.speed_m_s(z_m, warn_validity=warn_validity)
        if isinstance(v, float):
            return (v * self._ex, v * self._ey)
        return np.column_stack((v * self._ex, v * self._ey))

    def gradient_xy_per_s(
        self, z_m: float | ArrayLike, *, warn_validity: bool = True
    ) -> tuple[float, float] | NDArray[np.float64]:
        """Return horizontal wind shear vector (dvx/dz, dvy/dz) [1/s]."""
        dv = self.speed_gradient_per_s(z_m, warn_validity=warn_validity)
        if isinstance(dv, float):
            return (dv * self._ex, dv * self._ey)
        return np.column_stack((dv * self._ex, dv * self._ey))

    def component_along_azimuth_m_s(
        self,
        z_m: float | ArrayLike,
        propagation_azimuth_deg: float,
        *,
        warn_validity: bool = True,
    ) -> float | NDArray[np.float64]:
        """Projected wind speed u_SR(z) along a propagation azimuth (0° = +x, 90° = +y).

        Positive = downwind, negative = upwind, zero = crosswind.
        """
        phi = math.radians(float(propagation_azimuth_deg))
        proj = self._ex * math.cos(phi) + self._ey * math.sin(phi)
        v = self.speed_m_s(z_m, warn_validity=warn_validity)
        if isinstance(v, float):
            return float(v * proj)
        return np.asarray(v * proj, dtype=np.float64)

    def component_gradient_along_azimuth_per_s(
        self,
        z_m: float | ArrayLike,
        propagation_azimuth_deg: float,
        *,
        warn_validity: bool = True,
    ) -> float | NDArray[np.float64]:
        """Vertical gradient du_SR/dz along a propagation azimuth [1/s]."""
        phi = math.radians(float(propagation_azimuth_deg))
        proj = self._ex * math.cos(phi) + self._ey * math.sin(phi)
        dv = self.speed_gradient_per_s(z_m, warn_validity=warn_validity)
        if isinstance(dv, float):
            return float(dv * proj)
        return np.asarray(dv * proj, dtype=np.float64)