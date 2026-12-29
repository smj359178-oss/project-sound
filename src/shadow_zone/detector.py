"""Acoustic shadow-zone boundary detection and limiting-ray geometry extraction.

Computes the exact lower envelope of direct acoustic rays in arbitrary
stratified moving atmospheres (linear, logarithmic, MOST/loglin, tabulated).
Handles ray crossings (caustics) in nonlinear upward-refracting wind profiles
so that the shadow boundary tracks the true limiting rays rather than relying
on a single ground-grazing trajectory (Hofmann & Heutschi 2005; Baumann et al. 2026).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.core.exceptions import InvalidPhysicsInputError
from src.core.schemas import RayPath, ShadowZoneSlice
from src.propagation.ray_tracer import AtmosphericRayTracer, RayTraceConfig
from src.wind.atmosphere import StratifiedAtmosphere

_GRADIENT_EPS_PER_S: float = -1e-9
_TOUCHDOWN_HEIGHT_TOL_M: float = 0.05


@dataclass(frozen=True)
class ShadowZoneConfig:
    """Configuration for ray-envelope shadow-zone extraction."""

    max_range_m: float = 1000.0
    n_range_samples: int = 250
    n_envelope_rays: int = 64
    dt_s: float = 0.02
    upper_elevation_deg: float = 5.0
    cluster_power: float = 2.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_range_m) or self.max_range_m <= 0.0:
            raise InvalidPhysicsInputError("max_range_m", "must be finite and > 0 m.")
        if self.n_range_samples < 10:
            raise InvalidPhysicsInputError("n_range_samples", "must be >= 10.")
        if self.n_envelope_rays < 10:
            raise InvalidPhysicsInputError("n_envelope_rays", "must be >= 10.")
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise InvalidPhysicsInputError("dt_s", "must be finite and > 0 s.")
        if not math.isfinite(self.upper_elevation_deg) or not (
            0.0 <= self.upper_elevation_deg < 85.0
        ):
            raise InvalidPhysicsInputError("upper_elevation_deg", "must be in [0, 85) deg.")
        if not math.isfinite(self.cluster_power) or self.cluster_power < 1.0:
            raise InvalidPhysicsInputError("cluster_power", "must be >= 1.0.")


@dataclass(frozen=True)
class LimitingRayGeometry:
    """Relative position of a shadowed receiver with respect to its limiting direct ray.

    Follows Hofmann & Heutschi (2005, Fig. 5):
        - dR_m: Minimum Euclidean distance from receiver to the limiting direct ray [m].
        - dX_m: Horizontal distance from receiver to the shadow border / limiting ray at z_r [m].
        - lR_m: Arc length along the limiting ray from source to closest approach [m].
    """

    dR_m: float
    dX_m: float
    lR_m: float
    limiting_ray_index: int
    closest_point_rz_m: tuple[float, float]


@dataclass(frozen=True)
class TopDownShadowMap:
    """360-degree polar shadow-zone boundary map at a fixed receiver height."""

    source_xyz: tuple[float, float, float]
    receiver_height_m: float
    azimuths_deg: NDArray[np.float64]
    shadow_onset_ranges_m: NDArray[np.float64]
    has_shadow_mask: NDArray[np.bool_]
    slices: tuple[ShadowZoneSlice, ...]

    def __post_init__(self) -> None:
        az = np.asarray(self.azimuths_deg, dtype=np.float64).copy()
        onsets = np.asarray(self.shadow_onset_ranges_m, dtype=np.float64).copy()
        mask = np.asarray(self.has_shadow_mask, dtype=bool).copy()
        az.flags.writeable = False
        onsets.flags.writeable = False
        mask.flags.writeable = False
        object.__setattr__(self, "azimuths_deg", az)
        object.__setattr__(self, "shadow_onset_ranges_m", onsets)
        object.__setattr__(self, "has_shadow_mask", mask)


def _compute_grazing_elevation_deg(
    atmosphere: StratifiedAtmosphere,
    source_height_m: float,
    azimuth_deg: float,
) -> float:
    """Compute analytical launch elevation angle [deg] (<= 0) for the ground-grazing ray.

    Uses the exact Pierce horizontal slowness invariant s_perp = 1 / c_eff_max along the launch plane.
    """
    if source_height_m <= 0.0:
        return 0.0

    z_grid = np.concatenate(
        ([0.0], np.geomspace(min(0.01, 0.1 * source_height_m), source_height_m, 48))
    )
    ceff_vals = np.asarray(
        atmosphere.effective_sound_speed_m_s(z_grid, azimuth_deg, warn_validity=False),
        dtype=np.float64,
    )
    c_eff_max = float(np.max(ceff_vals))

    c_s, _, vx_s, vy_s, _, _ = atmosphere.eval_ray_state(source_height_m)
    phi = math.radians(azimuth_deg)
    u_s = vx_s * math.cos(phi) + vy_s * math.sin(phi)
    c_eff_s = c_s + u_s

    if c_eff_s >= c_eff_max - 1e-12:
        return 0.0

    s_perp = 1.0 / c_eff_max
    denom = 1.0 - s_perp * u_s
    if denom <= 0.0:
        return 0.0
    cos_th = max(-1.0, min(1.0, (c_s * s_perp) / denom))
    return -math.degrees(math.acos(cos_th))


def _ray_radial_rz(
    ray: RayPath, source_xy: tuple[float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract monotonically increasing horizontal range r [m] and height z [m] of a ray."""
    dx = ray.xyz_m[:, 0] - source_xy[0]
    dy = ray.xyz_m[:, 1] - source_xy[1]
    r = np.hypot(dx, dy)
    z = ray.xyz_m[:, 2]
    if r.size < 2:
        return r, z
    dr = np.diff(r)
    bad = np.flatnonzero(dr <= 0.0)
    if bad.size > 0:
        stop = int(bad[0]) + 1
        return r[:stop], z[:stop]
    return r, z


def shadow_onset_range_at_height(
    shadow_slice: ShadowZoneSlice,
    receiver_height_m: float,
) -> float | None:
    """Return horizontal distance [m] where the shadow boundary crosses receiver_height_m."""
    hr = float(receiver_height_m)
    if not math.isfinite(hr) or hr < 0.0:
        raise InvalidPhysicsInputError("receiver_height_m", "must be finite and >= 0 m.")
    if not shadow_slice.has_shadow or shadow_slice.touchdown_range_m is None:
        return None
    if hr == 0.0:
        return float(shadow_slice.touchdown_range_m)

    r = shadow_slice.ranges_m
    zb = shadow_slice.boundary_heights_m
    touch = shadow_slice.touchdown_range_m

    idx = np.flatnonzero((r >= touch) & (zb >= hr))
    if idx.size == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(r[0])
    z_lo, z_hi = float(zb[i - 1]), float(zb[i])
    r_lo, r_hi = float(r[i - 1]), float(r[i])
    if z_hi <= z_lo:
        return r_hi
    frac = (hr - z_lo) / (z_hi - z_lo)
    return float(r_lo + frac * (r_hi - r_lo))


def is_in_shadow(
    shadow_slice: ShadowZoneSlice,
    range_m: float,
    height_m: float,
) -> tuple[bool, float | None]:
    """Check whether a point (range_m, height_m) on the slice lies inside the shadow zone."""
    r_q = float(range_m)
    z_q = float(height_m)
    if not math.isfinite(r_q) or r_q < 0.0:
        raise InvalidPhysicsInputError("range_m", "must be finite and >= 0 m.")
    if not math.isfinite(z_q) or z_q < 0.0:
        raise InvalidPhysicsInputError("height_m", "must be finite and >= 0 m.")

    if not shadow_slice.has_shadow or shadow_slice.touchdown_range_m is None:
        return (False, None)
    if r_q <= shadow_slice.touchdown_range_m:
        return (False, 0.0)
    if r_q > float(shadow_slice.ranges_m[-1]):
        raise InvalidPhysicsInputError(
            "range_m",
            f"query range {r_q:.1f} m exceeds slice max_range_m={float(shadow_slice.ranges_m[-1]):.1f} m.",
        )

    z_boundary = float(np.interp(r_q, shadow_slice.ranges_m, shadow_slice.boundary_heights_m))
    return (z_q < z_boundary, z_boundary)


def compute_limiting_ray_geometry(
    shadow_slice: ShadowZoneSlice,
    source_xy: tuple[float, float],
    range_m: float,
    height_m: float,
) -> LimitingRayGeometry | None:
    """Compute Hofmann & Heutschi (2005, Fig. 5) limiting-ray parameters (dR, dX, lR)."""
    in_sh, _ = is_in_shadow(shadow_slice, range_m, height_m)
    if not in_sh or not shadow_slice.direct_rays:
        return None

    best_d2 = math.inf
    best_idx = -1
    best_lr = 0.0
    best_rz = (0.0, 0.0)

    for idx, ray in enumerate(shadow_slice.direct_rays):
        r_pts, z_pts = _ray_radial_rz(ray, source_xy)
        if r_pts.size < 2:
            continue
        dr = np.diff(r_pts)
        dz = np.diff(z_pts)
        seg_len2 = dr * dr + dz * dz
        seg_len = np.sqrt(seg_len2)
        cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))

        safe_len2 = np.where(seg_len2 > 0.0, seg_len2, 1.0)
        t_proj = ((range_m - r_pts[:-1]) * dr + (height_m - z_pts[:-1]) * dz) / safe_len2
        t_proj = np.clip(t_proj, 0.0, 1.0)
        pr = r_pts[:-1] + t_proj * dr
        pz = z_pts[:-1] + t_proj * dz
        d2 = (pr - range_m) ** 2 + (pz - height_m) ** 2

        local_min = int(np.argmin(d2))
        if float(d2[local_min]) < best_d2:
            best_d2 = float(d2[local_min])
            best_idx = idx
            best_lr = float(cum_s[local_min] + t_proj[local_min] * seg_len[local_min])
            best_rz = (float(pr[local_min]), float(pz[local_min]))

    if best_idx < 0:
        return None

    d_r = math.sqrt(best_d2)

    lim_ray = shadow_slice.direct_rays[best_idx]
    r_lim, z_lim = _ray_radial_rz(lim_ray, source_xy)
    d_x: float | None = None

    diff_z = z_lim - height_m
    crossings: list[float] = []
    for k in range(r_lim.size - 1):
        if r_lim[k] >= range_m:
            break
        z1, z2 = float(diff_z[k]), float(diff_z[k + 1])
        if z1 == 0.0:
            crossings.append(float(r_lim[k]))
        elif z1 * z2 < 0.0:
            frac = -z1 / (z2 - z1)
            r_cross = float(r_lim[k] + frac * (r_lim[k + 1] - r_lim[k]))
            if r_cross <= range_m:
                crossings.append(r_cross)
    if crossings:
        d_x = max(range_m - max(crossings), 0.0)
    else:
        r_border = shadow_onset_range_at_height(shadow_slice, height_m)
        if r_border is not None and r_border <= range_m:
            d_x = max(range_m - r_border, 0.0)
        else:
            d_x = max(range_m - best_rz[0], 0.0)

    return LimitingRayGeometry(
        dR_m=d_r,
        dX_m=d_x,
        lR_m=best_lr,
        limiting_ray_index=best_idx,
        closest_point_rz_m=best_rz,
    )


class ShadowZoneDetector:
    """Extracts 2-D vertical and 360-degree top-down acoustic shadow zones via 3-D RK4 rays."""

    def __init__(self, atmosphere: StratifiedAtmosphere) -> None:
        self._atm = atmosphere
        self._tracer = AtmosphericRayTracer(atmosphere)

    @property
    def atmosphere(self) -> StratifiedAtmosphere:
        return self._atm

    @property
    def tracer(self) -> AtmosphericRayTracer:
        return self._tracer

    def detect_slice(
        self,
        source_xyz: tuple[float, float, float],
        azimuth_deg: float,
        config: ShadowZoneConfig | None = None,
    ) -> ShadowZoneSlice:
        """Compute the shadow-zone lower envelope along a single azimuthal vertical plane."""
        cfg = config if config is not None else ShadowZoneConfig()
        if len(source_xyz) != 3:
            raise InvalidPhysicsInputError("source_xyz", "must be a 3-tuple (x, y, z).")
        xs, ys, zs = (float(source_xyz[0]), float(source_xyz[1]), float(source_xyz[2]))
        if not (math.isfinite(xs) and math.isfinite(ys) and math.isfinite(zs)) or zs < 0.0:
            raise InvalidPhysicsInputError("source_xyz", "coordinates must be finite with z >= 0 m.")

        az = float(azimuth_deg) % 360.0
        ranges = np.linspace(0.0, cfg.max_range_m, cfg.n_range_samples, dtype=np.float64)

        z_check_top = max(zs, 100.0)
        extra_z: list[NDArray[np.float64]] = []
        w_tab = self._atm.wind_config.tabulated_heights_m
        if w_tab is not None and w_tab.size >= 2:
            z_check_top = max(z_check_top, float(w_tab[-1]))
            extra_z.append(w_tab)
            extra_z.append(0.5 * (w_tab[:-1] + w_tab[1:]))
        t_tab = self._atm.atmosphere_config.tabulated_heights_m
        if t_tab is not None and t_tab.size >= 2:
            z_check_top = max(z_check_top, float(t_tab[-1]))
            extra_z.append(t_tab)
            extra_z.append(0.5 * (t_tab[:-1] + t_tab[1:]))

        base_z = np.concatenate(([0.0], np.geomspace(0.05, z_check_top, 48)))
        z_check = np.unique(np.concatenate([base_z, *extra_z])) if extra_z else base_z
        grads = np.asarray(
            self._atm.effective_sound_speed_gradient_per_s(z_check, az, warn_validity=False),
            dtype=np.float64,
        )
        if np.all(grads >= _GRADIENT_EPS_PER_S):
            return ShadowZoneSlice(
                azimuth_deg=az,
                has_shadow=False,
                touchdown_range_m=None,
                ranges_m=ranges,
                boundary_heights_m=np.zeros_like(ranges),
                direct_rays=(),
            )

        theta_tan = _compute_grazing_elevation_deg(self._atm, zs, az)
        theta_upper = max(cfg.upper_elevation_deg, theta_tan + 2.0)

        # Non-uniform ray fan densely clustered right above theta_tan to resolve log-wind caustics
        u = np.linspace(0.0, 1.0, cfg.n_envelope_rays)
        env_angles = theta_tan + 1e-4 + (theta_upper - theta_tan) * (u ** cfg.cluster_power)

        # Cover steeper downward angles continuously so short-range elevated sources never mis-bracket ground hits
        if zs > 0.0 and theta_tan < -1e-6:
            geom_edge = -math.degrees(math.atan2(zs, max(0.8 * cfg.max_range_m, 1.0)))
            steep_floor = max(-80.0, min(theta_tan - 10.0, geom_edge - 8.0))
            dense_below = np.linspace(steep_floor, theta_tan - 0.1, 10, dtype=np.float64)
            fine_below = np.array(
                [theta_tan - 1.0, theta_tan - 0.25, theta_tan - 0.05, theta_tan - 0.005, theta_tan],
                dtype=np.float64,
            )
            probe_below = np.concatenate((dense_below, fine_below))
            probe_below = probe_below[probe_below > -85.0]
            launch_angles = np.unique(np.concatenate((probe_below, env_angles)))
        else:
            launch_angles = np.unique(np.concatenate(([theta_tan], env_angles)))

        ceff_check = np.asarray(
            self._atm.effective_sound_speed_m_s(z_check, az, warn_validity=False),
            dtype=np.float64,
        )
        c_min = max(50.0, float(np.min(ceff_check)))
        max_time_s = max(1.8 * cfg.max_range_m / c_min, 2.0)

        ray_cfg = RayTraceConfig(
            dt_s=cfg.dt_s,
            max_time_s=max_time_s,
            max_range_m=cfg.max_range_m * 1.05,
            stop_on_ground=True,
        )
        rays = self._tracer.trace_ray_fan(
            (xs, ys, zs), launch_angles, launch_azimuth_deg=az, config=ray_cfg
        )

        boundary = np.full_like(ranges, np.inf)
        max_ground_hit_r = 0.0
        best_grazing_zmin = math.inf
        best_grazing_rturn: float | None = None
        end_min_z = math.inf
        end_min_ray: RayPath | None = None

        for ray in rays:
            r_pts, z_pts = _ray_radial_rz(ray, (xs, ys))
            if r_pts.size < 2:
                continue
            r_end = float(r_pts[-1])
            if ray.terminated_on_ground:
                max_ground_hit_r = max(max_ground_hit_r, r_end)
            else:
                min_idx = int(np.argmin(z_pts))
                z_min = float(z_pts[min_idx])
                # Only count as a true grazing turning point if the ray actually turned upward
                if (ray.turning_points > 0 or float(ray.normal_xyz[-1, 2]) > 0.0) and z_min < best_grazing_zmin:
                    best_grazing_zmin = z_min
                    best_grazing_rturn = float(r_pts[min_idx])

            valid = ranges <= r_end
            if np.any(valid):
                z_interp = np.interp(ranges[valid], r_pts, z_pts)
                boundary[valid] = np.minimum(boundary[valid], z_interp)
                if r_end >= cfg.max_range_m:
                    z_at_max = float(z_interp[-1])
                    if z_at_max < end_min_z:
                        end_min_z = z_at_max
                        end_min_ray = ray

        # If the lowest ray at max_range_m is still descending without ever turning upward,
        # the direct-ray touchdown lies beyond max_range_m -> no shadow zone inside domain.
        if (
            zs > 0.0
            and end_min_ray is not None
            and end_min_ray.turning_points == 0
            and float(end_min_ray.normal_xyz[-1, 2]) < -1e-4
        ):
            return ShadowZoneSlice(
                azimuth_deg=az,
                has_shadow=False,
                touchdown_range_m=None,
                ranges_m=ranges,
                boundary_heights_m=np.zeros_like(ranges),
                direct_rays=rays,
            )

        if zs == 0.0:
            touchdown_r = 0.0
        elif best_grazing_rturn is not None and best_grazing_zmin <= max(
            _TOUCHDOWN_HEIGHT_TOL_M, 0.05 * zs
        ):
            touchdown_r = max(max_ground_hit_r, best_grazing_rturn)
        else:
            touchdown_r = max_ground_hit_r

        boundary[ranges <= touchdown_r] = 0.0

        finite_mask = np.isfinite(boundary)
        if not np.any(finite_mask):
            return ShadowZoneSlice(
                azimuth_deg=az,
                has_shadow=False,
                touchdown_range_m=None,
                ranges_m=ranges,
                boundary_heights_m=np.zeros_like(ranges),
                direct_rays=rays,
            )
        if not np.all(finite_mask):
            last_valid = int(np.flatnonzero(finite_mask)[-1])
            boundary[~finite_mask] = boundary[last_valid]

        has_shadow = bool(touchdown_r < cfg.max_range_m and np.max(boundary) > 1e-4)
        if not has_shadow:
            return ShadowZoneSlice(
                azimuth_deg=az,
                has_shadow=False,
                touchdown_range_m=None,
                ranges_m=ranges,
                boundary_heights_m=np.zeros_like(ranges),
                direct_rays=rays,
            )

        return ShadowZoneSlice(
            azimuth_deg=az,
            has_shadow=True,
            touchdown_range_m=float(touchdown_r),
            ranges_m=ranges,
            boundary_heights_m=np.maximum(boundary, 0.0),
            direct_rays=rays,
        )

    def detect_topdown_map(
        self,
        source_xyz: tuple[float, float, float],
        receiver_height_m: float = 2.0,
        *,
        n_azimuths: int = 36,
        config: ShadowZoneConfig | None = None,
    ) -> TopDownShadowMap:
        """Sweep 360 degrees around the source to map shadow onset ranges at receiver_height_m."""
        hr = float(receiver_height_m)
        if not math.isfinite(hr) or hr < 0.0:
            raise InvalidPhysicsInputError("receiver_height_m", "must be finite and >= 0 m.")
        if n_azimuths < 4:
            raise InvalidPhysicsInputError("n_azimuths", "must be >= 4.")

        azimuths = np.linspace(0.0, 360.0, n_azimuths, endpoint=False, dtype=np.float64)
        onsets = np.full(n_azimuths, np.nan, dtype=np.float64)
        mask = np.zeros(n_azimuths, dtype=bool)
        slices: list[ShadowZoneSlice] = []

        for i, az in enumerate(azimuths):
            sl = self.detect_slice(source_xyz, float(az), config=config)
            slices.append(sl)
            onset = shadow_onset_range_at_height(sl, hr)
            if onset is not None:
                onsets[i] = onset
                mask[i] = True

        return TopDownShadowMap(
            source_xyz=(float(source_xyz[0]), float(source_xyz[1]), float(source_xyz[2])),
            receiver_height_m=hr,
            azimuths_deg=azimuths,
            shadow_onset_ranges_m=onsets,
            has_shadow_mask=mask,
            slices=tuple(slices),
        )