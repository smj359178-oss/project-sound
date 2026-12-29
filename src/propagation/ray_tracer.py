"""3-D Atmospheric Ray Tracing engine using Pierce wave-slowness equations and RK4.

Implements exact 3-D refraction and crosswind advection in a horizontally
stratified moving atmosphere (Pierce 1989; Ostashev & Wilson 2015;
Schäfer & Vorländer 2021, Acta Acustica 5, 26, Eqs. 4-6 & 12-13), enhanced with
adaptive near-ground substepping and exact root-found ground-reflection step
splitting at z = 0 to preserve full 4th-order RK4 accuracy across steep
logarithmic shear layers and specular bounces.

Corrections applied relative to published PDF typos in Schäfer & Vorländer (2021):
- Wavefront normal recovery: n = s / ||s|| (not n = |s|).
- Blokhintzev spreading pressure ratio: p_rec / p_ref = sqrt((A_ref / A_rec) * (B_rec / B_ref)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from src.core.exceptions import AcousticSimulationError, InvalidPhysicsInputError
from src.core.schemas import RayPath
from src.wind.atmosphere import StratifiedAtmosphere

_MAX_SUB_BOUNCES_PER_STEP: int = 8
_MAX_SUBSTEPS_PER_STEP: int = 512
_GROUND_TOL_M: float = 1e-11
_NEAR_GROUND_ADAPT_HEIGHT_M: float = 15.0
_MIN_ADAPTIVE_SUBSTEP_S: float = 5e-4


@dataclass(frozen=True)
class RayTraceConfig:
    """Numerical integration and termination parameters for 3-D ray tracing."""

    dt_s: float = 0.02
    max_time_s: float = 10.0
    max_range_m: float | None = None
    max_height_m: float | None = None
    stop_on_ground: bool = False
    max_reflections: int = 10

    def __post_init__(self) -> None:
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise InvalidPhysicsInputError("dt_s", "must be finite and > 0 s.")
        if not math.isfinite(self.max_time_s) or self.max_time_s <= 0.0:
            raise InvalidPhysicsInputError("max_time_s", "must be finite and > 0 s.")
        if self.max_range_m is not None and (
            not math.isfinite(self.max_range_m) or self.max_range_m <= 0.0
        ):
            raise InvalidPhysicsInputError("max_range_m", "must be finite and > 0 m.")
        if self.max_height_m is not None and (
            not math.isfinite(self.max_height_m) or self.max_height_m <= 0.0
        ):
            raise InvalidPhysicsInputError("max_height_m", "must be finite and > 0 m.")
        if self.max_reflections < 0:
            raise InvalidPhysicsInputError("max_reflections", "must be >= 0.")


def blokhintzev_factor(
    sound_speed_m_s: float,
    normal_xyz: tuple[float, float, float],
    wind_xyz: tuple[float, float, float],
) -> float:
    """Evaluate the moving-medium Blokhintzev energy factor B (Schäfer & Vorländer 2021, Eq. 12).

    p^2 ~ B / A, where:
        B = c / ((1 + n·v / c) * sqrt(1 + 2*(n·v)/c + ||v||^2 / c^2))
    """
    c = float(sound_speed_m_s)
    if not math.isfinite(c) or c <= 0.0:
        raise InvalidPhysicsInputError("sound_speed_m_s", "must be finite and > 0 m/s.")
    nx, ny, nz = (float(normal_xyz[0]), float(normal_xyz[1]), float(normal_xyz[2]))
    vx, vy, vz = (float(wind_xyz[0]), float(wind_xyz[1]), float(wind_xyz[2]))
    ndotv_over_c = (nx * vx + ny * vy + nz * vz) / c
    v2_over_c2 = (vx * vx + vy * vy + vz * vz) / (c * c)
    term1 = 1.0 + ndotv_over_c
    term2 = 1.0 + 2.0 * ndotv_over_c + v2_over_c2
    if term1 <= 0.0 or term2 <= 0.0:
        raise AcousticSimulationError("Supersonic or singular moving-medium Blokhintzev state.")
    return float(c / (term1 * math.sqrt(term2)))


def ray_tube_pressure_ratio(
    area_ref_m2: float,
    area_receiver_m2: float,
    b_ref: float,
    b_receiver: float,
) -> float:
    """Amplitude spreading ratio p_receiver / p_ref from Blokhintzev invariant (corrected Eq. 13).

    Returns:
        Dimensionless pressure ratio alpha_spread = sqrt((A_ref / A_rec) * (B_rec / B_ref)).
    """
    if area_ref_m2 <= 0.0 or area_receiver_m2 <= 0.0:
        raise InvalidPhysicsInputError("area_m2", "ray-tube cross-sectional areas must be > 0.")
    if b_ref <= 0.0 or b_receiver <= 0.0:
        raise InvalidPhysicsInputError("blokhintzev_factor", "Blokhintzev factors must be > 0.")
    return float(math.sqrt((area_ref_m2 / area_receiver_m2) * (b_receiver / b_ref)))


def ray_tube_spreading_loss_db(
    area_ref_m2: float,
    area_receiver_m2: float,
    b_ref: float,
    b_receiver: float,
) -> float:
    """Spreading loss relative to 1 m reference [dB]: -20 * log10(p_receiver / p_ref)."""
    ratio = ray_tube_pressure_ratio(area_ref_m2, area_receiver_m2, b_ref, b_receiver)
    return float(-20.0 * math.log10(ratio))


class AtmosphericRayTracer:
    """3-D RK4 ray tracer for horizontally stratified moving atmospheres."""

    def __init__(self, atmosphere: StratifiedAtmosphere) -> None:
        self._atm = atmosphere

    @property
    def atmosphere(self) -> StratifiedAtmosphere:
        return self._atm

    def _rhs(
        self,
        z: float,
        sz: float,
        sx: float,
        sy: float,
    ) -> tuple[float, float, float, float]:
        """Evaluate Pierce slowness ODE RHS (dx/dt, dy/dt, dz/dt, dsz/dt)."""
        z_eval = z if z >= 0.0 else 0.0
        c, dc_dz, vx, vy, dvx_dz, dvy_dz = self._atm.eval_ray_state(z_eval)
        omega = 1.0 - (vx * sx + vy * sy)
        if omega <= 0.0:
            raise AcousticSimulationError(
                f"Non-positive intrinsic frequency factor Omega={omega:.4g} at z={z_eval:.2f} m "
                "(wind speed exceeds acoustic phase speed)."
            )
        c2_over_omega = (c * c) / omega
        dx_dt = c2_over_omega * sx + vx
        dy_dt = c2_over_omega * sy + vy
        dz_dt = c2_over_omega * sz
        dsz_dt = -(omega / c) * dc_dz - (sx * dvx_dz + sy * dvy_dz)
        return (dx_dt, dy_dt, dz_dt, dsz_dt)

    def _rk4_step(
        self,
        x: float,
        y: float,
        z: float,
        sz: float,
        sx: float,
        sy: float,
        dt: float,
    ) -> tuple[float, float, float, float]:
        """Single 4th-order Runge-Kutta step for state (x, y, z, sz)."""
        k1x, k1y, k1z, k1s = self._rhs(z, sz, sx, sy)
        half_dt = 0.5 * dt
        k2x, k2y, k2z, k2s = self._rhs(z + half_dt * k1z, sz + half_dt * k1s, sx, sy)
        k3x, k3y, k3z, k3s = self._rhs(z + half_dt * k2z, sz + half_dt * k2s, sx, sy)
        k4x, k4y, k4z, k4s = self._rhs(z + dt * k3z, sz + dt * k3s, sx, sy)

        inv6 = dt / 6.0
        return (
            x + inv6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
            y + inv6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
            z + inv6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
            sz + inv6 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s),
        )

    def _dispersion_error(self, z: float, sx: float, sy: float, sz: float) -> float:
        """Compute | ||s|| - Omega / c | as a numerical conservation diagnostic."""
        z_eval = z if z >= 0.0 else 0.0
        c, _, vx, vy, _, _ = self._atm.eval_ray_state(z_eval)
        omega = 1.0 - (vx * sx + vy * sy)
        s_norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        return abs(s_norm - omega / c)

    @staticmethod
    def _normal_from_slowness(sx: float, sy: float, sz: float) -> tuple[float, float, float]:
        """Recover unit wavefront normal n = s / ||s||."""
        norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        return (sx / norm, sy / norm, sz / norm)

    def trace_ray(
        self,
        source_xyz: tuple[float, float, float],
        launch_elevation_deg: float,
        launch_azimuth_deg: float = 0.0,
        config: RayTraceConfig | None = None,
    ) -> RayPath:
        """Trace a single 3-D ray from source_xyz through the stratified moving atmosphere.

        Args:
            source_xyz: Starting position (x, y, z) [m], z >= 0.
            launch_elevation_deg: Initial wavefront normal elevation angle [deg] in [-90, 90].
            launch_azimuth_deg: Initial wavefront normal azimuth angle [deg] (0° = +x, 90° = +y).
            config: Numerical step and termination settings.

        Returns:
            Immutable RayPath containing timestamps, 3-D coordinates, wavefront normals,
            reflection/turning-point counts, and dispersion error bound.
        """
        cfg = config if config is not None else RayTraceConfig()
        if len(source_xyz) != 3:
            raise InvalidPhysicsInputError("source_xyz", "must be a 3-tuple (x, y, z).")
        x0, y0, z0 = (float(source_xyz[0]), float(source_xyz[1]), float(source_xyz[2]))
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(z0)) or z0 < 0.0:
            raise InvalidPhysicsInputError("source_xyz", "coordinates must be finite with z >= 0 m.")

        elev = float(launch_elevation_deg)
        azim = float(launch_azimuth_deg)
        if not math.isfinite(elev) or not (-90.0 <= elev <= 90.0):
            raise InvalidPhysicsInputError("launch_elevation_deg", "must be finite and in [-90, 90] deg.")
        if not math.isfinite(azim):
            raise InvalidPhysicsInputError("launch_azimuth_deg", "must be finite.")

        th = math.radians(elev)
        ph = math.radians(azim)
        nx0 = math.cos(th) * math.cos(ph)
        ny0 = math.cos(th) * math.sin(ph)
        nz0 = math.sin(th)

        c0, _, vx0, vy0, _, _ = self._atm.eval_ray_state(z0)
        denom = c0 + nx0 * vx0 + ny0 * vy0
        if denom <= 0.0:
            raise AcousticSimulationError(
                f"Non-positive effective launch speed c + n·v = {denom:.4g} m/s."
            )

        sx = nx0 / denom
        sy = ny0 / denom
        sz = nz0 / denom

        t = 0.0
        x, y, z = x0, y0, z0
        ground_reflections = 0
        turning_points = 0
        terminated_on_ground = False
        max_disp_err = self._dispersion_error(z, sx, sy, sz)

        t_list: list[float] = [t]
        xyz_list: list[tuple[float, float, float]] = [(x, y, z)]
        nrm_list: list[tuple[float, float, float]] = [self._normal_from_slowness(sx, sy, sz)]

        # Edge case: source sits directly on the ground z = 0 and launches downward
        if z == 0.0 and sz < 0.0:
            if cfg.stop_on_ground or cfg.max_reflections == 0:
                terminated_on_ground = True
                return RayPath(
                    t_s=np.asarray(t_list, dtype=np.float64),
                    xyz_m=np.asarray(xyz_list, dtype=np.float64),
                    normal_xyz=np.asarray(nrm_list, dtype=np.float64),
                    launch_elevation_deg=elev,
                    launch_azimuth_deg=azim,
                    ground_reflections=ground_reflections,
                    turning_points=turning_points,
                    terminated_on_ground=terminated_on_ground,
                    max_dispersion_error=max_disp_err,
                )
            sz = -sz
            ground_reflections += 1
            nrm_list[0] = self._normal_from_slowness(sx, sy, sz)

        n_steps = int(math.ceil(cfg.max_time_s / cfg.dt_s))
        max_substeps = max(
            _MAX_SUBSTEPS_PER_STEP,
            int(math.ceil(cfg.dt_s / _MIN_ADAPTIVE_SUBSTEP_S)) + 32,
        )
        for _ in range(n_steps):
            rem_dt = min(cfg.dt_s, cfg.max_time_s - t)
            if rem_dt <= 1e-15:
                break

            sub_bounces = 0
            sub_iters = 0
            stopped = False
            while rem_dt > 1e-15 and sub_iters < max_substeps:
                sub_iters += 1
                sz_before = sz

                # Adaptive near-ground substepping prevents RK4 overshoot in steep log wind shear
                step_dt = rem_dt
                if z < _NEAR_GROUND_ADAPT_HEIGHT_M:
                    _, _, k1z_est, k1s_est = self._rhs(z, sz, sx, sy)
                    scale_z = z + 0.05
                    if k1z_est < 0.0 and abs(k1z_est) * step_dt > 0.35 * scale_z:
                        step_dt = min(
                            step_dt, max(0.35 * scale_z / abs(k1z_est), _MIN_ADAPTIVE_SUBSTEP_S)
                        )
                    sz_scale = max(abs(sz), 1e-4)
                    if abs(k1s_est) * step_dt > 0.35 * sz_scale:
                        step_dt = min(
                            step_dt, max(0.35 * sz_scale / abs(k1s_est), _MIN_ADAPTIVE_SUBSTEP_S)
                        )

                x_new, y_new, z_new, sz_new = self._rk4_step(x, y, z, sz, sx, sy, step_dt)

                if z_new < 0.0:
                    # Ground hit within this substep: locate exact alpha in [0, 1] where z = 0
                    if z <= _GROUND_TOL_M:
                        alpha = 0.0
                        x_hit, y_hit, z_hit, sz_hit = x, y, 0.0, sz
                    else:
                        def _z_at(frac: float) -> float:
                            return self._rk4_step(x, y, z, sz, sx, sy, frac * step_dt)[2]

                        alpha = float(brentq(_z_at, 0.0, 1.0, xtol=1e-12, rtol=1e-12))
                        x_hit, y_hit, _, sz_hit = self._rk4_step(
                            x, y, z, sz, sx, sy, alpha * step_dt
                        )
                        z_hit = 0.0

                    t_hit = t + alpha * step_dt
                    max_disp_err = max(max_disp_err, self._dispersion_error(0.0, sx, sy, sz_hit))

                    if cfg.stop_on_ground or ground_reflections >= cfg.max_reflections:
                        t, x, y, z, sz = t_hit, x_hit, y_hit, 0.0, sz_hit
                        t_list.append(t)
                        xyz_list.append((x, y, 0.0))
                        nrm_list.append(self._normal_from_slowness(sx, sy, sz))
                        terminated_on_ground = True
                        stopped = True
                        break

                    # Specular reflection at z = 0: flip vertical slowness sz -> -sz
                    ground_reflections += 1
                    sz_refl = abs(sz_hit)
                    t, x, y, z, sz = t_hit, x_hit, y_hit, 0.0, sz_refl
                    if t > t_list[-1] + 1e-15:
                        t_list.append(t)
                        xyz_list.append((x, y, 0.0))
                        nrm_list.append(self._normal_from_slowness(sx, sy, sz))

                    # Guard against trapped horizontal ray at z = 0 under downward refraction
                    if (sz <= 1e-12 and self._rhs(0.0, 0.0, sx, sy)[3] <= 0.0) or (
                        alpha == 0.0 and sub_bounces >= 2
                    ):
                        terminated_on_ground = True
                        stopped = True
                        break

                    rem_dt -= alpha * step_dt
                    sub_bounces += 1
                    if sub_bounces >= _MAX_SUB_BOUNCES_PER_STEP:
                        break
                    continue

                # Standard substep with no ground crossing
                if sz_before * sz_new < 0.0:
                    turning_points += 1
                t += step_dt
                x, y, z, sz = x_new, y_new, z_new, sz_new
                rem_dt -= step_dt

                max_disp_err = max(max_disp_err, self._dispersion_error(z, sx, sy, sz))
                t_list.append(t)
                xyz_list.append((x, y, z))
                nrm_list.append(self._normal_from_slowness(sx, sy, sz))

            if stopped:
                break

            if cfg.max_range_m is not None:
                horiz_r = math.hypot(x - x0, y - y0)
                if horiz_r >= cfg.max_range_m:
                    break
            if cfg.max_height_m is not None and z >= cfg.max_height_m:
                break

        return RayPath(
            t_s=np.asarray(t_list, dtype=np.float64),
            xyz_m=np.asarray(xyz_list, dtype=np.float64),
            normal_xyz=np.asarray(nrm_list, dtype=np.float64),
            launch_elevation_deg=elev,
            launch_azimuth_deg=azim,
            ground_reflections=ground_reflections,
            turning_points=turning_points,
            terminated_on_ground=terminated_on_ground,
            max_dispersion_error=max_disp_err,
        )

    def trace_ray_fan(
        self,
        source_xyz: tuple[float, float, float],
        launch_elevations_deg: ArrayLike,
        launch_azimuth_deg: float = 0.0,
        config: RayTraceConfig | None = None,
    ) -> tuple[RayPath, ...]:
        """Trace a fan of rays across multiple elevation angles along a fixed launch azimuth."""
        elevs = np.atleast_1d(np.asarray(launch_elevations_deg, dtype=np.float64)).ravel()
        if elevs.size == 0 or np.any(~np.isfinite(elevs)):
            raise InvalidPhysicsInputError(
                "launch_elevations_deg", "must be a non-empty array of finite elevation angles."
            )
        return tuple(
            self.trace_ray(source_xyz, float(el), launch_azimuth_deg=launch_azimuth_deg, config=config)
            for el in elevs
        )