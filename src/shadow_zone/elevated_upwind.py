"""Upwind caustic focusing & shadow transition estimator for elevated noise sources.

Implements the engineering regression formulas derived from 2688 simulations in:
- Gharbi, S., Juliust, H., & Schady, A. (2026). "Locating upwind sound pressure level
  increases for elevated noise sources." Acta Acustica, 10, 96, Eqs. (13)-(14).

Predicts the upwind longitudinal start position d_{L,crit} (< 0) and spatial extent
Delta d_{L,crit} (> 0) of the pre-shadow caustic SPL-enhancement zone at 4 m receiver
height in a neutrally stratified logarithmic wind profile.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

from src.core.exceptions import InvalidPhysicsInputError, PhysicsValidityWarning


@dataclass(frozen=True)
class UpwindCausticEstimate:
    """Predicted upwind interference / caustic zone before shadow onset (z_r = 4 m).

    Coordinates follow Gharbi et al. (2026): negative longitudinal distance d_L is upwind.
    """

    start_distance_m: float  # d_{L,crit} [m] (negative = upwind)
    spatial_extent_m: float  # Delta d_{L,crit} [m] (> 0)
    approx_shadow_onset_m: float  # d_{L,crit} - Delta d_{L,crit} [m] (negative = upwind)
    in_validity_range: bool
    warnings: tuple[str, ...] = ()

    @property
    def upwind_start_range_m(self) -> float:
        """Positive horizontal distance from source to start of upwind enhancement [m]."""
        return max(0.0, -self.start_distance_m)

    @property
    def approx_shadow_range_m(self) -> float:
        """Positive horizontal distance from source to shadow transition at 4 m height [m]."""
        return max(0.0, -self.approx_shadow_onset_m)


def estimate_upwind_caustic_and_shadow(
    v10_m_s: float,
    roughness_length_m: float,
    source_height_m: float,
    *,
    warn_validity: bool = True,
) -> UpwindCausticEstimate:
    """Estimate upwind caustic focusing zone and shadow onset (Gharbi et al. 2026, Eqs. 13-14).

    Validity domain:
        - 1 <= v10 <= 20 m/s
        - 0.01 <= z0 <= 1.2 m
        - 25 <= z_src <= 700 m
    Published regression accuracy:
        - Eq. (13) d_{L,crit}: R^2 = 0.96, RMSE = 146 m (higher uncertainty for z_src < 100 m)
        - Eq. (14) Delta d_{L,crit}: R^2 = 0.89, RMSE = 126 m (higher error for v10 > 14 & z0 > 0.8)
    """
    v10 = float(v10_m_s)
    z0 = float(roughness_length_m)
    z_src = float(source_height_m)

    if not math.isfinite(v10) or v10 <= 0.0:
        raise InvalidPhysicsInputError("v10_m_s", "must be finite and > 0 m/s.")
    if not math.isfinite(z0) or z0 <= 0.0:
        raise InvalidPhysicsInputError("roughness_length_m", "must be finite and > 0 m.")
    if not math.isfinite(z_src) or z_src <= 0.0:
        raise InvalidPhysicsInputError("source_height_m", "must be finite and > 0 m.")

    issues: list[str] = []
    in_domain = True

    if not (1.0 <= v10 <= 20.0):
        in_domain = False
        issues.append(f"v10={v10:.2f} m/s outside validity range [1, 20] m/s")
    if not (0.01 <= z0 <= 1.2):
        in_domain = False
        issues.append(f"z0={z0:.3f} m outside validity range [0.01, 1.2] m")
    if not (25.0 <= z_src <= 700.0):
        in_domain = False
        issues.append(f"z_src={z_src:.1f} m outside validity range [25, 700] m")

    if 25.0 <= z_src < 100.0:
        issues.append("z_src < 100 m carries elevated uncertainty in Eq. (13)")
    if v10 > 14.0 and z0 > 0.8:
        issues.append("v10 > 14 m/s with z0 > 0.8 m carries elevated uncertainty in Eq. (14)")

    # Eq. (13): d_{L,crit} [m] (negative = upwind)
    d_l_crit = (
        -(1200.0 / v10)
        + 471.0 * (z0 / (1.0 + z0))
        - 4.9 * z_src
        + 0.2 * z_src * v10
    )

    # Eq. (14): Delta d_{L,crit} [m] (positive width)
    delta_d_l_crit = (
        (186.0 / v10)
        + (1.0 / z0)
        + 0.6 * z_src
        + 8.0 * (z_src / v10)
    )

    if d_l_crit >= 0.0:
        in_domain = False
        issues.append(
            f"Eq. (13) regression yielded non-negative d_L,crit={d_l_crit:+.1f} m "
            "(extreme high-wind/high-roughness/low-source corner outside reliable upwind fit)"
        )

    if warn_validity and issues:
        warnings.warn(
            "Gharbi et al. (2026) estimator notice: " + "; ".join(issues),
            PhysicsValidityWarning,
            stacklevel=2,
        )

    shadow_onset = d_l_crit - delta_d_l_crit
    return UpwindCausticEstimate(
        start_distance_m=float(d_l_crit),
        spatial_extent_m=float(delta_d_l_crit),
        approx_shadow_onset_m=float(shadow_onset),
        in_validity_range=in_domain,
        warnings=tuple(issues),
    )