"""Point acoustic source model: free-field spreading, directivity, and receiver SPL.

References:
- Defrance et al. (2007), Acta Acustica 93, Eqs. (1), (4)
- ISO 9613-1:1993 / ISO 9613-2:1996, Eqs. (3), (7), (8)
- ricemath-outdoor-sound (overflow-safe spherical spreading formulation)
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.config.defaults import (
    ISA_SEA_LEVEL_TEMP_K,
    ISO9613_REF_PRESSURE_PA,
    KELVIN_OFFSET,
)
from src.core.exceptions import InvalidPhysicsInputError
from src.core.schemas import AtmosphereConfig, SourceConfig
from src.source.air_absorption import attenuation_coefficient_db_per_m

_FOUR_PI: float = 4.0 * math.pi


def spherical_spreading_loss_db(distance_m: float, directivity_factor: float = 1.0) -> float:
    """Compute geometric spreading loss [dB] for a point source at distance r.

    A_div = 20 * log10(r) - 10 * log10(Q_dir / (4*pi))
    At r = 1 m and Q_dir = 1: ~10.992 dB (rounded to 11 dB in ISO 9613-2 Eq. 7).
    """
    r = float(distance_m)
    q_dir = float(directivity_factor)
    if not math.isfinite(r) or r <= 0.0:
        raise InvalidPhysicsInputError("distance_m", "must be finite and > 0 m.")
    if not math.isfinite(q_dir) or q_dir <= 0.0:
        raise InvalidPhysicsInputError("directivity_factor", "must be finite and > 0.")
    return float(20.0 * math.log10(r) - 10.0 * math.log10(q_dir / _FOUR_PI))


def energetic_sum_db(levels_db: ArrayLike) -> float:
    """Energetic (incoherent) summation of decibel levels without overflow."""
    arr = np.atleast_1d(np.asarray(levels_db, dtype=np.float64))
    if arr.size == 0 or np.any(~np.isfinite(arr)):
        raise InvalidPhysicsInputError("levels_db", "must be a non-empty array of finite values.")
    peak = float(np.max(arr))
    return float(peak + 10.0 * math.log10(float(np.sum(10.0 ** (0.1 * (arr - peak))))))


class PointSoundSource:
    """Modular acoustic point source encapsulating emission and homogeneous propagation baseline."""

    def __init__(self, config: SourceConfig) -> None:
        self._config = config

    @property
    def config(self) -> SourceConfig:
        return self._config

    @property
    def position_xyz(self) -> tuple[float, float, float]:
        return self._config.position_xyz

    @property
    def frequencies_hz(self) -> NDArray[np.float64]:
        return self._config.frequencies_hz

    def distance_to(self, receiver_xyz: tuple[float, float, float]) -> float:
        """Euclidean 3-D distance [m] from source to receiver."""
        if len(receiver_xyz) != 3:
            raise InvalidPhysicsInputError("receiver_xyz", "must be a 3-tuple (x, y, z).")
        sx, sy, sz = self._config.position_xyz
        rx, ry, rz = (float(receiver_xyz[0]), float(receiver_xyz[1]), float(receiver_xyz[2]))
        if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)):
            raise InvalidPhysicsInputError("receiver_xyz", "coordinates must be finite.")
        return float(math.sqrt((rx - sx) ** 2 + (ry - sy) ** 2 + (rz - sz) ** 2))

    def free_field_spl_db(self, distance_m: float) -> NDArray[np.float64]:
        """Free-field SPL spectrum [dB re 20 uPa] at distance_m (geometric spreading only)."""
        loss_div = spherical_spreading_loss_db(distance_m, self._config.directivity_factor)
        return self._config.power_spectrum_db() - loss_div

    def air_absorption_loss_db(
        self,
        distance_m: float,
        atmosphere: AtmosphereConfig | None = None,
        *,
        exact_midband: bool = False,
        warn_validity: bool = True,
    ) -> NDArray[np.float64]:
        """Homogeneous atmospheric absorption loss A_atm = alpha * r [dB] per frequency."""
        r = float(distance_m)
        if not math.isfinite(r) or r < 0.0:
            raise InvalidPhysicsInputError("distance_m", "must be finite and >= 0 m.")
        if atmosphere is not None and atmosphere.temp_profile_type == "isa":
            temp_c = ISA_SEA_LEVEL_TEMP_K - KELVIN_OFFSET
            rh_pct = atmosphere.relative_humidity_pct
            pa = ISO9613_REF_PRESSURE_PA
        else:
            temp_c = atmosphere.ground_temp_c if atmosphere is not None else 20.0
            rh_pct = atmosphere.relative_humidity_pct if atmosphere is not None else 50.0
            pa = atmosphere.ground_pressure_pa if atmosphere is not None else ISO9613_REF_PRESSURE_PA

        alpha = attenuation_coefficient_db_per_m(
            self._config.frequencies_hz,
            temperature_c=temp_c,
            relative_humidity_pct=rh_pct,
            pressure_pa=pa,
            exact_midband=exact_midband,
            warn_validity=warn_validity,
        )
        return np.asarray(alpha, dtype=np.float64) * r

    def receiver_spl_db(
        self,
        receiver_xyz: tuple[float, float, float],
        atmosphere: AtmosphereConfig | None = None,
        *,
        excess_attenuation_db: ArrayLike | float = 0.0,
        exact_midband: bool = False,
        warn_validity: bool = True,
    ) -> NDArray[np.float64]:
        """Compute receiver SPL spectrum [dB] = Lw + D - A_div - A_atm - A_excess."""
        dist = self.distance_to(receiver_xyz)
        if dist == 0.0:
            raise InvalidPhysicsInputError(
                "receiver_xyz", "receiver cannot coincide with the point source."
            )
        lp_free = self.free_field_spl_db(dist)
        a_atm = self.air_absorption_loss_db(
            dist, atmosphere, exact_midband=exact_midband, warn_validity=warn_validity
        )
        a_exc = np.asarray(excess_attenuation_db, dtype=np.float64)
        if np.any(~np.isfinite(a_exc)):
            raise InvalidPhysicsInputError("excess_attenuation_db", "must be finite.")
        return np.asarray(lp_free - a_atm - a_exc, dtype=np.float64)

    def overall_spl_db(
        self,
        receiver_xyz: tuple[float, float, float],
        atmosphere: AtmosphereConfig | None = None,
        *,
        excess_attenuation_db: ArrayLike | float = 0.0,
    ) -> float:
        """Broadband unweighted overall SPL [dB] obtained by energetic band summation."""
        band_spl = self.receiver_spl_db(
            receiver_xyz, atmosphere, excess_attenuation_db=excess_attenuation_db
        )
        return energetic_sum_db(band_spl)
