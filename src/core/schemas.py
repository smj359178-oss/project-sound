"""Immutable data contracts shared across all modules of project-sound.

All dataclasses are frozen and normalize NumPy array fields into read-only
float64 arrays so downstream modules (and external consumers) cannot mutate
simulation state in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.config.defaults import ISO9613_REF_PRESSURE_PA, KELVIN_OFFSET
from src.core.exceptions import InvalidPhysicsInputError

WindProfileType = Literal[
    "zero",
    "constant",
    "linear",
    "log_continuous",
    "log_clamped",
    "loglin",
    "tabulated",
]
WindDirectionConvention = Literal["to", "from_meteo"]
TempProfileType = Literal[
    "constant",
    "linear",
    "isa",
    "loglin",
    "log_temp",
    "tabulated",
]


def _readonly_1d_float(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Copy and freeze a finite 1-D float64 array."""
    try:
        arr = np.atleast_1d(np.asarray(values, dtype=np.float64)).copy()
    except (TypeError, ValueError) as exc:
        raise InvalidPhysicsInputError(name, "must be numeric.") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise InvalidPhysicsInputError(name, "must be a non-empty 1-D array.")
    if not np.all(np.isfinite(arr)):
        raise InvalidPhysicsInputError(name, "must contain only finite values.")
    arr.flags.writeable = False
    return arr


def _readonly_2d_float(values: ArrayLike, cols: int, name: str) -> NDArray[np.float64]:
    """Copy and freeze a finite 2-D float64 array with fixed column count."""
    try:
        arr = np.asarray(values, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise InvalidPhysicsInputError(name, "must be numeric.") from exc
    if arr.ndim != 2 or arr.shape[1] != cols or arr.shape[0] == 0:
        raise InvalidPhysicsInputError(
            name, f"must be a non-empty 2-D array of shape (N, {cols})."
        )
    if not np.all(np.isfinite(arr)):
        raise InvalidPhysicsInputError(name, "must contain only finite values.")
    arr.flags.writeable = False
    return arr


def _check_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise InvalidPhysicsInputError(name, "must be a real number.")
    val = float(value)
    if not math.isfinite(val):
        raise InvalidPhysicsInputError(name, "must be finite.")
    return val


@dataclass(frozen=True)
class SourceConfig:
    """Point acoustic source definition in Cartesian SI coordinates."""

    position_xyz: tuple[float, float, float]
    sound_power_level_db: float | NDArray[np.float64]
    frequencies_hz: NDArray[np.float64]
    directivity_factor: float = 1.0

    def __post_init__(self) -> None:
        if len(self.position_xyz) != 3:
            raise InvalidPhysicsInputError("position_xyz", "must be a 3-tuple (x, y, z).")
        px = _check_finite_scalar(self.position_xyz[0], "position_xyz[0]")
        py = _check_finite_scalar(self.position_xyz[1], "position_xyz[1]")
        pz = _check_finite_scalar(self.position_xyz[2], "position_xyz[2]")
        if pz < 0.0:
            raise InvalidPhysicsInputError("position_xyz[2]", "source height z must be >= 0 m.")
        object.__setattr__(self, "position_xyz", (px, py, pz))

        freqs = _readonly_1d_float(self.frequencies_hz, "frequencies_hz")
        if np.any(freqs <= 0.0):
            raise InvalidPhysicsInputError("frequencies_hz", "all frequencies must be > 0 Hz.")
        object.__setattr__(self, "frequencies_hz", freqs)

        if np.ndim(self.sound_power_level_db) == 0:
            lw = _check_finite_scalar(float(self.sound_power_level_db), "sound_power_level_db")
            object.__setattr__(self, "sound_power_level_db", lw)
        else:
            lw_arr = _readonly_1d_float(self.sound_power_level_db, "sound_power_level_db")
            if lw_arr.shape != freqs.shape:
                raise InvalidPhysicsInputError(
                    "sound_power_level_db",
                    f"shape {lw_arr.shape} must match frequencies_hz shape {freqs.shape}.",
                )
            object.__setattr__(self, "sound_power_level_db", lw_arr)

        q_dir = _check_finite_scalar(self.directivity_factor, "directivity_factor")
        if q_dir <= 0.0:
            raise InvalidPhysicsInputError("directivity_factor", "must be > 0.")
        object.__setattr__(self, "directivity_factor", q_dir)

    def power_spectrum_db(self) -> NDArray[np.float64]:
        """Return sound power level Lw [dB] as a read-only 1-D array aligned with frequencies_hz."""
        if isinstance(self.sound_power_level_db, np.ndarray):
            return self.sound_power_level_db
        arr = np.full(self.frequencies_hz.shape, self.sound_power_level_db, dtype=np.float64)
        arr.flags.writeable = False
        return arr


@dataclass(frozen=True)
class WindConfig:
    """Vertical horizontal-wind profile configuration."""

    profile_type: WindProfileType = "log_continuous"
    speed_ref_m_s: float = 0.0
    ref_height_m: float = 10.0
    direction_deg: float = 0.0
    direction_convention: WindDirectionConvention = "to"
    roughness_length_m: float = 0.10
    linear_gradient_per_s: float = 0.0
    friction_velocity_m_s: float | None = None
    monin_obukhov_length_m: float | None = None
    is_night: bool = False
    tabulated_heights_m: NDArray[np.float64] | None = None
    tabulated_speeds_m_s: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        valid_profiles = {
            "zero",
            "constant",
            "linear",
            "log_continuous",
            "log_clamped",
            "loglin",
            "tabulated",
        }
        if self.profile_type not in valid_profiles:
            raise InvalidPhysicsInputError(
                "profile_type", f"must be one of {sorted(valid_profiles)}."
            )
        if self.direction_convention not in ("to", "from_meteo"):
            raise InvalidPhysicsInputError(
                "direction_convention", "must be 'to' or 'from_meteo'."
            )

        v_ref = _check_finite_scalar(self.speed_ref_m_s, "speed_ref_m_s")
        if v_ref < 0.0:
            raise InvalidPhysicsInputError("speed_ref_m_s", "wind speed magnitude must be >= 0.")
        object.__setattr__(self, "speed_ref_m_s", v_ref)

        z_ref = _check_finite_scalar(self.ref_height_m, "ref_height_m")
        if z_ref <= 0.0:
            raise InvalidPhysicsInputError("ref_height_m", "must be > 0 m.")
        object.__setattr__(self, "ref_height_m", z_ref)

        object.__setattr__(
            self, "direction_deg", _check_finite_scalar(self.direction_deg, "direction_deg")
        )

        z0 = _check_finite_scalar(self.roughness_length_m, "roughness_length_m")
        if z0 <= 0.0:
            raise InvalidPhysicsInputError("roughness_length_m", "must be > 0 m.")
        object.__setattr__(self, "roughness_length_m", z0)

        object.__setattr__(
            self,
            "linear_gradient_per_s",
            _check_finite_scalar(self.linear_gradient_per_s, "linear_gradient_per_s"),
        )

        if self.friction_velocity_m_s is not None:
            u_star = _check_finite_scalar(self.friction_velocity_m_s, "friction_velocity_m_s")
            if u_star < 0.0:
                raise InvalidPhysicsInputError("friction_velocity_m_s", "must be >= 0 m/s.")
            object.__setattr__(self, "friction_velocity_m_s", u_star)

        if self.monin_obukhov_length_m is not None:
            mo_l = _check_finite_scalar(self.monin_obukhov_length_m, "monin_obukhov_length_m")
            if mo_l == 0.0:
                raise InvalidPhysicsInputError("monin_obukhov_length_m", "must be non-zero.")
            object.__setattr__(self, "monin_obukhov_length_m", mo_l)

        if self.profile_type == "tabulated":
            if self.tabulated_heights_m is None or self.tabulated_speeds_m_s is None:
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m",
                    "both tabulated_heights_m and tabulated_speeds_m_s are required for 'tabulated'.",
                )
            zh = _readonly_1d_float(self.tabulated_heights_m, "tabulated_heights_m")
            vs = _readonly_1d_float(self.tabulated_speeds_m_s, "tabulated_speeds_m_s")
            if zh.size < 2 or zh.shape != vs.shape:
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m",
                    "must have at least 2 points and match tabulated_speeds_m_s length.",
                )
            if np.any(np.diff(zh) <= 0.0):
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m", "heights must be strictly increasing."
                )
            object.__setattr__(self, "tabulated_heights_m", zh)
            object.__setattr__(self, "tabulated_speeds_m_s", vs)


@dataclass(frozen=True)
class AtmosphereConfig:
    """Thermodynamic and humidity profile configuration for the atmosphere."""

    temp_profile_type: TempProfileType = "constant"
    ground_temp_c: float = 15.0
    temp_gradient_k_m: float = -0.0098
    relative_humidity_pct: float = 50.0
    ground_pressure_pa: float = ISO9613_REF_PRESSURE_PA
    roughness_length_m: float = 0.10
    temp_scale_k: float = 0.0
    monin_obukhov_length_m: float | None = None
    is_night: bool = False
    log_temp_delta_k: float = 0.0
    log_temp_ref_height_m: float = 10.0
    tabulated_heights_m: NDArray[np.float64] | None = None
    tabulated_temps_c: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        valid_temp = {"constant", "linear", "isa", "loglin", "log_temp", "tabulated"}
        if self.temp_profile_type not in valid_temp:
            raise InvalidPhysicsInputError(
                "temp_profile_type", f"must be one of {sorted(valid_temp)}."
            )

        tc = _check_finite_scalar(self.ground_temp_c, "ground_temp_c")
        if tc + KELVIN_OFFSET <= 0.0:
            raise InvalidPhysicsInputError("ground_temp_c", "must be above absolute zero (-273.15 °C).")
        object.__setattr__(self, "ground_temp_c", tc)

        object.__setattr__(
            self,
            "temp_gradient_k_m",
            _check_finite_scalar(self.temp_gradient_k_m, "temp_gradient_k_m"),
        )

        rh = _check_finite_scalar(self.relative_humidity_pct, "relative_humidity_pct")
        if not 0.0 <= rh <= 100.0:
            raise InvalidPhysicsInputError("relative_humidity_pct", "must be in [0, 100] %.")
        object.__setattr__(self, "relative_humidity_pct", rh)

        pa = _check_finite_scalar(self.ground_pressure_pa, "ground_pressure_pa")
        if pa <= 0.0:
            raise InvalidPhysicsInputError("ground_pressure_pa", "must be > 0 Pa.")
        object.__setattr__(self, "ground_pressure_pa", pa)

        z0 = _check_finite_scalar(self.roughness_length_m, "roughness_length_m")
        if z0 <= 0.0:
            raise InvalidPhysicsInputError("roughness_length_m", "must be > 0 m.")
        object.__setattr__(self, "roughness_length_m", z0)

        object.__setattr__(
            self,
            "temp_scale_k",
            _check_finite_scalar(self.temp_scale_k, "temp_scale_k"),
        )
        if self.monin_obukhov_length_m is not None:
            mo_l = _check_finite_scalar(self.monin_obukhov_length_m, "monin_obukhov_length_m")
            if mo_l == 0.0:
                raise InvalidPhysicsInputError("monin_obukhov_length_m", "must be non-zero.")
            object.__setattr__(self, "monin_obukhov_length_m", mo_l)

        object.__setattr__(
            self,
            "log_temp_delta_k",
            _check_finite_scalar(self.log_temp_delta_k, "log_temp_delta_k"),
        )
        lt_zr = _check_finite_scalar(self.log_temp_ref_height_m, "log_temp_ref_height_m")
        if lt_zr <= 0.0:
            raise InvalidPhysicsInputError("log_temp_ref_height_m", "must be > 0 m.")
        object.__setattr__(self, "log_temp_ref_height_m", lt_zr)

        if self.temp_profile_type == "tabulated":
            if self.tabulated_heights_m is None or self.tabulated_temps_c is None:
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m",
                    "both tabulated_heights_m and tabulated_temps_c are required for 'tabulated'.",
                )
            zh = _readonly_1d_float(self.tabulated_heights_m, "tabulated_heights_m")
            tc_arr = _readonly_1d_float(self.tabulated_temps_c, "tabulated_temps_c")
            if zh.size < 2 or zh.shape != tc_arr.shape:
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m",
                    "must have at least 2 points and match tabulated_temps_c length.",
                )
            if np.any(np.diff(zh) <= 0.0):
                raise InvalidPhysicsInputError(
                    "tabulated_heights_m", "heights must be strictly increasing."
                )
            if np.any(tc_arr + KELVIN_OFFSET <= 0.0):
                raise InvalidPhysicsInputError(
                    "tabulated_temps_c", "all temperatures must be above absolute zero."
                )
            object.__setattr__(self, "tabulated_heights_m", zh)
            object.__setattr__(self, "tabulated_temps_c", tc_arr)


@dataclass(frozen=True)
class RayPath:
    """Single traced 3-D acoustic ray trajectory and diagnostics."""

    t_s: NDArray[np.float64]
    xyz_m: NDArray[np.float64]
    normal_xyz: NDArray[np.float64]
    launch_elevation_deg: float
    launch_azimuth_deg: float
    ground_reflections: int
    turning_points: int
    terminated_on_ground: bool
    max_dispersion_error: float

    def __post_init__(self) -> None:
        t_arr = _readonly_1d_float(self.t_s, "t_s")
        xyz = _readonly_2d_float(self.xyz_m, 3, "xyz_m")
        nrm = _readonly_2d_float(self.normal_xyz, 3, "normal_xyz")
        if not (t_arr.shape[0] == xyz.shape[0] == nrm.shape[0]):
            raise InvalidPhysicsInputError(
                "xyz_m", "t_s, xyz_m, and normal_xyz must share the same number of samples."
            )
        object.__setattr__(self, "t_s", t_arr)
        object.__setattr__(self, "xyz_m", xyz)
        object.__setattr__(self, "normal_xyz", nrm)

    @property
    def path_length_m(self) -> float:
        """Total 3-D arc length of the ray path in metres."""
        if self.xyz_m.shape[0] < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.xyz_m, axis=0), axis=1)))


@dataclass(frozen=True)
class ShadowZoneSlice:
    """Acoustic shadow-zone boundary along a single azimuthal vertical plane."""

    azimuth_deg: float
    has_shadow: bool
    touchdown_range_m: float | None
    ranges_m: NDArray[np.float64]
    boundary_heights_m: NDArray[np.float64]
    direct_rays: tuple[RayPath, ...]

    def __post_init__(self) -> None:
        r_arr = _readonly_1d_float(self.ranges_m, "ranges_m")
        z_arr = _readonly_1d_float(self.boundary_heights_m, "boundary_heights_m")
        if r_arr.shape != z_arr.shape:
            raise InvalidPhysicsInputError(
                "boundary_heights_m", "must have the same shape as ranges_m."
            )
        object.__setattr__(self, "ranges_m", r_arr)
        object.__setattr__(self, "boundary_heights_m", z_arr)


@dataclass(frozen=True)
class ProbeResult:
    """Point-inspection query output for any 3-D receiver location.

    Sign conventions:
        - air_absorption_db >= 0 (subtracted from free_field_spl_db)
        - ground_effect_db: level re free field [dB] (+ up to +6 dB over hard ground; - ground dip)
        - shadow_excess_db: positive attenuation inside shadow zone (subtracted from SPL)
        - estimated_spl_db = free_field_spl_db - air_absorption_db + (ground_effect_db or 0) - (shadow_excess_db or 0)
    """

    point_xyz: tuple[float, float, float]
    horizontal_range_m: float
    azimuth_deg: float
    in_shadow_zone: bool
    shadow_boundary_height_m: float | None
    limiting_ray_dR_m: float | None
    limiting_ray_dX_m: float | None
    limiting_ray_lR_m: float | None
    free_field_spl_db: NDArray[np.float64]
    air_absorption_db: NDArray[np.float64]
    shadow_excess_db: NDArray[np.float64] | None
    estimated_spl_db: NDArray[np.float64]
    warnings: tuple[str, ...] = ()
    ground_effect_db: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        ff = _readonly_1d_float(self.free_field_spl_db, "free_field_spl_db")
        aa = _readonly_1d_float(self.air_absorption_db, "air_absorption_db")
        est = _readonly_1d_float(self.estimated_spl_db, "estimated_spl_db")
        if not (ff.shape == aa.shape == est.shape):
            raise InvalidPhysicsInputError(
                "estimated_spl_db",
                "free_field_spl_db, air_absorption_db, and estimated_spl_db must share the same shape.",
            )
        object.__setattr__(self, "free_field_spl_db", ff)
        object.__setattr__(self, "air_absorption_db", aa)
        object.__setattr__(self, "estimated_spl_db", est)
        if self.shadow_excess_db is not None:
            se = _readonly_1d_float(self.shadow_excess_db, "shadow_excess_db")
            if se.shape != ff.shape:
                raise InvalidPhysicsInputError(
                    "shadow_excess_db", "must match free_field_spl_db shape."
                )
            object.__setattr__(self, "shadow_excess_db", se)
        if self.ground_effect_db is not None:
            ge = _readonly_1d_float(self.ground_effect_db, "ground_effect_db")
            if ge.shape != ff.shape:
                raise InvalidPhysicsInputError(
                    "ground_effect_db", "must match free_field_spl_db shape."
                )
            object.__setattr__(self, "ground_effect_db", ge)