"""Closed-form analytical ray geometry for linear effective sound-speed profiles.

Provides exact reference formulas (c_eff(z) = c0 + g * z) used both as fast
engineering screening tools and as machine-precision oracles for numerical RK4
ray-tracing verification (Benchmark V2 & V3).

References:
- Salomons (2001), Computational Atmospheric Acoustics, Sec. 4.4
- Attenborough & Van Renterghem (2021), Predicting Outdoor Sound, Ch. 11
- ricemath-outdoor-sound (cancellation-free circular ray height and exact shadow distance)
"""

from __future__ import annotations

import math

from src.core.exceptions import (
    AcousticSimulationError,
    InvalidPhysicsInputError,
    NoShadowZoneError,
)


def _check_positive(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise InvalidPhysicsInputError(name, "must be finite and > 0.")
    return val


def _check_non_negative(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise InvalidPhysicsInputError(name, "must be finite and >= 0.")
    return val


def _check_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise InvalidPhysicsInputError(name, "must be finite.")
    return val


def _check_launch_angle_rad(angle_rad: float) -> float:
    val = _check_finite(angle_rad, "launch_angle_rad")
    if abs(val) >= 0.5 * math.pi:
        raise InvalidPhysicsInputError(
            "launch_angle_rad", "absolute value must be strictly less than pi/2."
        )
    return val


def ray_curvature_radius_m(
    sound_speed_m_s: float,
    gradient_per_s: float,
    launch_angle_rad: float = 0.0,
) -> float:
    """Exact circular radius of curvature R_c = c0 / (|g| * cos(theta0)) [m]."""
    c0 = _check_positive(sound_speed_m_s, "sound_speed_m_s")
    g = _check_finite(gradient_per_s, "gradient_per_s")
    theta = _check_launch_angle_rad(launch_angle_rad)
    if g == 0.0:
        raise AcousticSimulationError("A straight ray (gradient_per_s == 0) has infinite radius.")
    return float(c0 / (abs(g) * math.cos(theta)))


def linear_ray_height_m(
    sound_speed_m_s: float,
    gradient_per_s: float,
    launch_angle_rad: float,
    distance_m: float,
    source_height_m: float = 0.0,
) -> float:
    """Exact height z(x) [m] of a ray in a linear profile c(z) = c_s + g * (z - z_s).

    Uses the cancellation-free form (exact even as g -> 0):
        a = g * cos(theta0) / c_s
        t = a * x - sin(theta0)
        z(x) = z_s + x * (2 * sin(theta0) - a * x) / (cos(theta0) + sqrt((1 - t)*(1 + t)))

    Args:
        sound_speed_m_s: Sound speed at the launch height c(z_s) [m/s].
        gradient_per_s: Constant vertical gradient g = dc/dz [1/s].
        launch_angle_rad: Launch elevation angle above horizontal [rad], in (-pi/2, pi/2).
        distance_m: Horizontal distance x >= 0 from launch point [m].
        source_height_m: Launch height z_s >= 0 [m].

    Returns:
        Ray height z(x) in metres (may be negative if ground reflection is ignored).
    """
    c_s = _check_positive(sound_speed_m_s, "sound_speed_m_s")
    g = _check_finite(gradient_per_s, "gradient_per_s")
    theta = _check_launch_angle_rad(launch_angle_rad)
    x = _check_non_negative(distance_m, "distance_m")
    zs = _check_non_negative(source_height_m, "source_height_m")

    s = math.sin(theta)
    c = math.cos(theta)
    a = (g * c) / c_s
    t = a * x - s
    q = (1.0 - t) * (1.0 + t)
    if q < 0.0:
        raise AcousticSimulationError(
            "Ray turns vertical before reaching the requested horizontal distance."
        )
    dz = (x * (2.0 * s - a * x)) / (c + math.sqrt(q))
    return float(zs + dz)


def linear_shadow_zone_distance_m(
    source_height_m: float,
    receiver_height_m: float,
    sound_speed_m_s: float,
    gradient_per_s: float,
) -> float:
    """Exact horizontal distance [m] to the acoustic shadow boundary for a linear profile.

    For g < 0 and H = c0 / (-g):
        x_shadow = sqrt(hs * (2*H - hs)) + sqrt(hr * (2*H - hr))

    Raises:
        NoShadowZoneError: If gradient_per_s >= 0 (no upward refraction / no shadow zone),
            or if hs or hr >= H.
    """
    hs = _check_non_negative(source_height_m, "source_height_m")
    hr = _check_non_negative(receiver_height_m, "receiver_height_m")
    c0 = _check_positive(sound_speed_m_s, "sound_speed_m_s")
    g = _check_finite(gradient_per_s, "gradient_per_s")

    if g >= 0.0:
        raise NoShadowZoneError(
            "Linear shadow zone requires a negative vertical sound-speed gradient (g < 0)."
        )
    hh = c0 / (-g)
    if hs >= hh or hr >= hh:
        raise NoShadowZoneError(
            f"Source ({hs} m) and receiver ({hr} m) heights must be below zero-speed height H={hh:.2f} m."
        )
    return float(math.sqrt(hs) * math.sqrt(2.0 * hh - hs) + math.sqrt(hr) * math.sqrt(2.0 * hh - hr))