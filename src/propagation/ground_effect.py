"""Spherical-wave ground reflection and two-ray ground effect (Weyl-Van der Pol).

Uses the Salomons (2001) e^{-i*omega*t} time convention throughout:
- Passive locally reacting ground impedance has Im(Z) > 0.
- Traveling spherical wave carries exp(+i*k*R) / (4*pi*R).
- Relative ground level Delta_L = 20*log10(|1 + Q*(R1/R2)*exp(i*k*Delta_R)|) [dB re free field]:
  positive values indicate constructive reflection enhancement (up to +6 dB on rigid ground);
  negative values indicate destructive ground-effect dips.

References:
- Salomons (2001), Computational Atmospheric Acoustics, Ch. 3 & Appendix D (Eqs. 3.2-3.4, D.57-D.60)
- Attenborough & Van Renterghem (2021), Predicting Outdoor Sound (2e), Ch. 2 (Eqs. 2.40a-c)
- Delany & Bazley (1970), Applied Acoustics 3, 105-116
- Miki (1990), JASA 88(1), 19-24 (passivity-preserving refit preferred for outdoor ground)
- Hofmann & Heutschi (2005), Acta Acustica 91, Sec. 7 (neutral ground effect paired with D_met,f)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import wofz

from src.config.defaults import DEFAULT_GROUND_SOUND_SPEED_M_S
from src.core.exceptions import InvalidPhysicsInputError

GroundImpedanceModel = Literal["miki", "delany_bazley"]


@dataclass(frozen=True)
class GroundEffectResult:
    """Two-ray spherical-wave ground effect over a locally reacting flat surface."""

    frequencies_hz: NDArray[np.float64]
    relative_level_db: NDArray[np.float64]  # Delta_L [dB re free field]
    spherical_reflection_q: NDArray[np.complex128]
    plane_reflection_rp: NDArray[np.complex128]
    normalized_impedance: NDArray[np.complex128]
    r_direct_m: float
    r_reflected_m: float
    path_difference_m: float

    def __post_init__(self) -> None:
        for field in (
            "frequencies_hz",
            "relative_level_db",
            "spherical_reflection_q",
            "plane_reflection_rp",
            "normalized_impedance",
        ):
            arr = np.asarray(getattr(self, field)).copy()
            arr.flags.writeable = False
            object.__setattr__(self, field, arr)


def _validate_freq_and_sigma(
    frequencies_hz: ArrayLike, flow_resistivity_pa_s_m2: float
) -> tuple[NDArray[np.float64], float]:
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if f.ndim != 1 or f.size == 0 or np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be a non-empty 1-D array of > 0 Hz.")
    sigma = float(flow_resistivity_pa_s_m2)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise InvalidPhysicsInputError("flow_resistivity_pa_s_m2", "must be finite and > 0 Pa*s/m^2.")
    return f, sigma


def delany_bazley_impedance(
    frequencies_hz: ArrayLike,
    flow_resistivity_pa_s_m2: float,
) -> NDArray[np.complex128]:
    """Normalized surface impedance Z = Z_s / (rho*c) by Delany & Bazley (1970) [e^{-i*omega*t}].

    With X = 1000 * f / sigma_SI:
        Z = 1 + 9.08 * X^(-0.75) + i * 11.9 * X^(-0.73)
    """
    f, sigma = _validate_freq_and_sigma(frequencies_hz, flow_resistivity_pa_s_m2)
    x = 1000.0 * (f / sigma)
    re = 1.0 + 9.08 * (x ** -0.75)
    im = 11.9 * (x ** -0.73)
    return np.asarray(re + 1j * im, dtype=np.complex128)


def miki_ground_impedance(
    frequencies_hz: ArrayLike,
    flow_resistivity_pa_s_m2: float,
) -> NDArray[np.complex128]:
    """Normalized surface impedance Z = Z_s / (rho*c) by Miki (1990) [e^{-i*omega*t}].

    Passivity-constrained refit of Delany & Bazley recommended for outdoor soils & grassland.
    With X = 1000 * f / sigma_SI:
        Z = 1 + 5.50 * X^(-0.632) + i * 8.43 * X^(-0.632)
    """
    f, sigma = _validate_freq_and_sigma(frequencies_hz, flow_resistivity_pa_s_m2)
    x = 1000.0 * (f / sigma)
    re = 1.0 + 5.50 * (x ** -0.632)
    im = 8.43 * (x ** -0.632)
    return np.asarray(re + 1j * im, dtype=np.complex128)


def ground_impedance_from_flow_resistivity(
    frequencies_hz: ArrayLike,
    flow_resistivity_pa_s_m2: float,
    model: GroundImpedanceModel = "miki",
) -> NDArray[np.complex128]:
    """Evaluate normalized ground surface impedance Z in Salomons e^{-i*omega*t} convention."""
    if model == "miki":
        return miki_ground_impedance(frequencies_hz, flow_resistivity_pa_s_m2)
    if model == "delany_bazley":
        return delany_bazley_impedance(frequencies_hz, flow_resistivity_pa_s_m2)
    raise InvalidPhysicsInputError("model", "must be 'miki' or 'delany_bazley'.")


def two_ray_path_difference_m(
    source_height_m: float,
    receiver_height_m: float,
    horizontal_distance_m: float,
) -> tuple[float, float, float]:
    """Return (r_direct, r_reflected, delta_r) using cancellation-free quotient form.

    delta_r = R2 - R1 = 4 * h_s * h_r / (R1 + R2) avoids catastrophic cancellation at long range.
    """
    hs = float(source_height_m)
    hr = float(receiver_height_m)
    d = float(horizontal_distance_m)
    if not math.isfinite(hs) or hs < 0.0:
        raise InvalidPhysicsInputError("source_height_m", "must be finite and >= 0 m.")
    if not math.isfinite(hr) or hr < 0.0:
        raise InvalidPhysicsInputError("receiver_height_m", "must be finite and >= 0 m.")
    if not math.isfinite(d) or d < 0.0:
        raise InvalidPhysicsInputError("horizontal_distance_m", "must be finite and >= 0 m.")
    if d == 0.0 and (hs + hr) <= 0.0:
        raise InvalidPhysicsInputError(
            "horizontal_distance_m", "cannot be 0 when both source and receiver are on the ground."
        )

    r1 = math.hypot(d, hs - hr)
    r2 = math.hypot(d, hs + hr)
    delta_r = 4.0 * hs * (hr / (r1 + r2)) if (r1 + r2) > 0.0 else 0.0
    return (r1, r2, delta_r)


def spherical_reflection_coefficient(
    frequencies_hz: ArrayLike,
    normalized_impedance: ArrayLike,
    source_height_m: float,
    receiver_height_m: float,
    horizontal_distance_m: float,
    *,
    speed_of_sound_m_s: float = DEFAULT_GROUND_SOUND_SPEED_M_S,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Compute spherical-wave Q and plane-wave Rp reflection coefficients (Weyl-Van der Pol).

    Args:
        frequencies_hz: 1-D array of positive frequencies [Hz].
        normalized_impedance: Complex normalized impedance Z (e^{-i*omega*t}, Im(Z) >= 0).
        source_height_m: Source height h_s >= 0 [m].
        receiver_height_m: Receiver height h_r >= 0 [m].
        horizontal_distance_m: Horizontal separation d > 0 [m].
        speed_of_sound_m_s: Speed of sound c > 0 [m/s].

    Returns:
        Tuple (Q, Rp) of complex128 arrays aligned with frequencies_hz.
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if f.ndim != 1 or f.size == 0 or np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be a non-empty 1-D array of > 0 Hz.")
    c = float(speed_of_sound_m_s)
    if not math.isfinite(c) or c <= 0.0:
        raise InvalidPhysicsInputError("speed_of_sound_m_s", "must be finite and > 0 m/s.")

    z = np.atleast_1d(np.asarray(normalized_impedance, dtype=np.complex128))
    if z.size == 1:
        z = np.full(f.shape, z[0], dtype=np.complex128)
    if z.shape != f.shape or np.any(~np.isfinite(z)) or np.any(np.abs(z) == 0.0):
        raise InvalidPhysicsInputError(
            "normalized_impedance", "must be finite, non-zero, and match frequencies_hz shape."
        )

    _, r2, _ = two_ray_path_difference_m(source_height_m, receiver_height_m, horizontal_distance_m)
    cos_theta = (float(source_height_m) + float(receiver_height_m)) / r2
    k = (2.0 * math.pi * f) / c

    rp = (z * cos_theta - 1.0) / (z * cos_theta + 1.0)
    # Numerical distance w (Salomons Eq. D.57) & boundary-loss factor F(w) (Eq. D.60)
    w = np.sqrt(0.5j * k * r2) * (cos_theta + 1.0 / z)
    f_w = 1.0 + 1j * math.sqrt(math.pi) * w * wofz(w)
    q = rp + (1.0 - rp) * f_w
    return (np.asarray(q, dtype=np.complex128), np.asarray(rp, dtype=np.complex128))


def two_ray_ground_effect_db(
    frequencies_hz: ArrayLike,
    source_height_m: float,
    receiver_height_m: float,
    horizontal_distance_m: float,
    *,
    flow_resistivity_pa_s_m2: float | None = 300_000.0,
    normalized_impedance: ArrayLike | None = None,
    model: GroundImpedanceModel = "miki",
    speed_of_sound_m_s: float = DEFAULT_GROUND_SOUND_SPEED_M_S,
) -> GroundEffectResult:
    """Compute neutral-atmosphere two-ray spherical-wave ground effect Delta_L [dB re free field].

    Supply either `normalized_impedance` (in e^{-i*omega*t} convention) or
    `flow_resistivity_pa_s_m2` (default 300 kPa*s/m^2, matching Hofmann & Heutschi 2005).
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    c = float(speed_of_sound_m_s)
    if not math.isfinite(c) or c <= 0.0:
        raise InvalidPhysicsInputError("speed_of_sound_m_s", "must be finite and > 0 m/s.")

    if normalized_impedance is not None:
        z = np.atleast_1d(np.asarray(normalized_impedance, dtype=np.complex128))
        if z.size == 1:
            z = np.full(f.shape, z[0], dtype=np.complex128)
    elif flow_resistivity_pa_s_m2 is not None:
        z = ground_impedance_from_flow_resistivity(f, flow_resistivity_pa_s_m2, model=model)
    else:
        raise InvalidPhysicsInputError(
            "flow_resistivity_pa_s_m2",
            "provide either flow_resistivity_pa_s_m2 or normalized_impedance.",
        )

    r1, r2, delta_r = two_ray_path_difference_m(
        source_height_m, receiver_height_m, horizontal_distance_m
    )
    if r1 <= 0.0:
        raise InvalidPhysicsInputError(
            "horizontal_distance_m", "direct source-receiver distance must be > 0 m."
        )
    q, rp = spherical_reflection_coefficient(
        f, z, source_height_m, receiver_height_m, horizontal_distance_m, speed_of_sound_m_s=c
    )
    k = (2.0 * math.pi * f) / c
    # Direct + spherical ground-reflected wave interference (Salomons Eq. 3.4)
    ratio = 1.0 + q * (r1 / r2) * np.exp(1j * k * delta_r)
    mag = np.maximum(np.abs(ratio), 1e-12)
    delta_l_db = 20.0 * np.log10(mag)

    return GroundEffectResult(
        frequencies_hz=f,
        relative_level_db=np.asarray(delta_l_db, dtype=np.float64),
        spherical_reflection_q=q,
        plane_reflection_rp=rp,
        normalized_impedance=z,
        r_direct_m=r1,
        r_reflected_m=r2,
        path_difference_m=delta_r,
    )