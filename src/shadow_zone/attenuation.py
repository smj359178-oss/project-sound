"""Shadow-zone sound level attenuation models and unified receiver point-probing.

Implements three engineering estimation modes inside acoustic shadow zones:
1. "geometric": Pure geometric shadow detection (0 dB modeled excess loss).
2. "harmonoise_cap": Defrance et al. (2007, Sec. 2.3 & 4.4.4) 15 dB turbulence-scattering cap
   on excess attenuation (excluding air absorption).
3. "hofmann_2005": Hofmann & Heutschi (2005, Acta Acustica 91, 661-670, Eqs. 16-18 & Table I)
   spectral meteorological effect D_met,f [dB] from 50 Hz to 2000 Hz, calibrated against
   2-D FDTD simulations over 300 kPa*s/m^2 ground including turbulence scattering, with
   turbulence floor protection against extreme linear extrapolation far beyond 200 m.
"""

from __future__ import annotations

import math
import warnings
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.config.defaults import HARMONOISE_SHADOW_EXCESS_CAP_DB
from src.core.exceptions import InvalidPhysicsInputError, PhysicsValidityWarning
from src.core.schemas import ProbeResult, ShadowZoneSlice
from src.propagation.ground_effect import GroundImpedanceModel, two_ray_ground_effect_db
from src.shadow_zone.detector import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    compute_limiting_ray_geometry,
    is_in_shadow,
)
from src.source.air_absorption import (
    attenuation_coefficient_db_per_m,
    integrate_path_absorption_db,
)
from src.source.sound_source import PointSoundSource
from src.wind.atmosphere import StratifiedAtmosphere

ShadowAttenuationMode = Literal["geometric", "harmonoise_cap", "hofmann_2005"]

# ---------------------------------------------------------------------------
# Hofmann & Heutschi (2005), Table I: regression coefficients (50 Hz - 2000 Hz)
# ---------------------------------------------------------------------------
_HOFMANN_ALL_FREQS_HZ = np.array(
    [
        50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
        630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0,
    ],
    dtype=np.float64,
)
_HOFMANN_A0_DB = np.array(
    [
        -0.4, -0.3, -0.2, 0.0, 0.7, 1.7, 2.8, 4.3, 5.1, 3.3, -1.1,
        -3.8, -3.2, -2.1, -1.1, 0.2, -0.8,
    ],
    dtype=np.float64,
)
_HOFMANN_A1_DB = np.array(
    [
        -35.2, -44.6, -57.6, -72.1, -91.8, -112.4, -123.1, -119.9, -101.6, -65.9, -31.6,
        -53.4, -120.0, -157.4, -188.8, -264.5, -215.5,
    ],
    dtype=np.float64,
)

_HOFMANN_B0_DB = np.array(
    [-0.7, -0.6, -0.7, -0.6, 0.0, 0.7, 1.6, 3.1, 4.2, 3.0, -1.2],
    dtype=np.float64,
)
_HOFMANN_B1_DB_PER_M = np.array(
    [-0.0157, -0.0194, -0.0250, -0.0311, -0.0390, -0.0473, -0.0511, -0.0485, -0.0427, -0.0313, -0.0155],
    dtype=np.float64,
)
_HOFMANN_C0_DB = np.array(
    [-0.4, -0.8, -0.8, -1.0, -1.3, -1.4, -1.4, -1.0, 1.6, 4.6, 0.4],
    dtype=np.float64,
)
_HOFMANN_C2_DB = np.array(
    [-431.0, 208.0, 242.0, 647.0, 1895.0, 3192.0, 4520.0, 6288.0, 3918.0, -2435.0, -2495.0],
    dtype=np.float64,
)

_HOFMANN_LOG_ALL = np.log10(_HOFMANN_ALL_FREQS_HZ)


def hofmann_meteorological_effect_db(
    frequencies_hz: ArrayLike,
    dR_m: float,
    dX_m: float,
    lR_m: float,
    *,
    max_dr_dx_ratio: float = 0.10,
    max_attenuation_db: float = 30.0,
    warn_validity: bool = True,
) -> NDArray[np.float64]:
    """Compute spectral meteorological effect D_met,f [dB] inside a shadow zone.

    Sign convention (exact Hofmann & Heutschi 2005):
        - Negative values indicate attenuation relative to an isospeed atmosphere.
        - Small positive values can appear right near the shadow border below 500 Hz
          due to acoustic energy compression.
        - Clamped below at -max_attenuation_db (default -30 dB) to prevent unphysical
          linear extrapolation when dX >> 200 m or dR/lR >> 0.08 (turbulence floor).
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if f.ndim != 1 or f.size == 0 or np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise InvalidPhysicsInputError("frequencies_hz", "must be a non-empty 1-D array of > 0 Hz.")

    dr = float(dR_m)
    dx = float(dX_m)
    lr = float(lR_m)
    if not math.isfinite(dr) or dr < 0.0:
        raise InvalidPhysicsInputError("dR_m", "must be finite and >= 0 m.")
    if not math.isfinite(dx) or dx < 0.0:
        raise InvalidPhysicsInputError("dX_m", "must be finite and >= 0 m.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise InvalidPhysicsInputError("lR_m", "must be finite and > 0 m.")
    if not math.isfinite(max_dr_dx_ratio) or max_dr_dx_ratio <= 0.0:
        raise InvalidPhysicsInputError("max_dr_dx_ratio", "must be finite and > 0.")
    if not math.isfinite(max_attenuation_db) or max_attenuation_db <= 0.0:
        raise InvalidPhysicsInputError("max_attenuation_db", "must be finite and > 0 dB.")

    dr_over_lr = dr / lr
    if warn_validity:
        issues: list[str] = []
        if dx > 200.0:
            issues.append(f"dX={dx:.1f} m exceeds Hofmann & Heutschi (2005) 200 m FDTD fit range")
        if dr_over_lr > 0.09:
            issues.append(f"dR/lR={dr_over_lr:.3f} exceeds Hofmann & Heutschi (2005) calibrated envelope (~0.08)")
        if np.any(f < 50.0) or np.any(f > 2000.0):
            issues.append("frequency outside Table I range [50, 2000] Hz (clamped to endpoints)")
        if issues:
            warnings.warn(
                "Hofmann & Heutschi (2005) validity notice: " + "; ".join(issues),
                PhysicsValidityWarning,
                stacklevel=2,
            )

    table_dmet = np.empty(_HOFMANN_ALL_FREQS_HZ.size, dtype=np.float64)

    # Frequencies > 500 Hz (indices 11..16): Approach A (Eq. 16)
    table_dmet[11:] = _HOFMANN_A0_DB[11:] + _HOFMANN_A1_DB[11:] * dr_over_lr

    # Frequencies <= 500 Hz (indices 0..10): Approach B (Eq. 17), refined by Approach C (Eq. 18)
    d_b = _HOFMANN_B0_DB + _HOFMANN_B1_DB_PER_M * dx
    if dx > 0.0:
        ratio = min(dr / dx, max_dr_dx_ratio)
        d_c = _HOFMANN_C0_DB + _HOFMANN_B1_DB_PER_M * dx + _HOFMANN_C2_DB * (ratio ** 3)
        table_dmet[:11] = np.where(d_b > -5.0, d_c, d_b)
    else:
        table_dmet[:11] = d_b

    # Physical turbulence-scattering floor against extreme out-of-range linear extrapolation
    table_dmet = np.maximum(table_dmet, -float(max_attenuation_db))

    log_f = np.log10(np.clip(f, _HOFMANN_ALL_FREQS_HZ[0], _HOFMANN_ALL_FREQS_HZ[-1]))
    return np.asarray(np.interp(log_f, _HOFMANN_LOG_ALL, table_dmet), dtype=np.float64)


def shadow_excess_attenuation_db(
    frequencies_hz: ArrayLike,
    *,
    mode: ShadowAttenuationMode = "hofmann_2005",
    dR_m: float = 0.0,
    dX_m: float = 0.0,
    lR_m: float = 1.0,
    harmonoise_cap_db: float = HARMONOISE_SHADOW_EXCESS_CAP_DB,
    warn_validity: bool = True,
) -> NDArray[np.float64]:
    """Compute positive excess attenuation A_shadow [dB] inside a shadow zone.

    Positive values reduce SPL: L_p = L_p,free - A_atm + Delta_L_ground - A_shadow.
    """
    f = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    if mode == "geometric":
        return np.zeros(f.shape, dtype=np.float64)
    if mode == "harmonoise_cap":
        cap = float(harmonoise_cap_db)
        if not math.isfinite(cap) or cap < 0.0:
            raise InvalidPhysicsInputError("harmonoise_cap_db", "must be finite and >= 0 dB.")
        return np.full(f.shape, cap, dtype=np.float64)
    if mode == "hofmann_2005":
        d_met = hofmann_meteorological_effect_db(
            f, dR_m=dR_m, dX_m=dX_m, lR_m=lR_m, warn_validity=warn_validity
        )
        return np.asarray(-d_met, dtype=np.float64)
    raise InvalidPhysicsInputError(
        "mode", "must be one of 'geometric', 'harmonoise_cap', 'hofmann_2005'."
    )


def probe_receiver_point(
    source: PointSoundSource,
    atmosphere: StratifiedAtmosphere,
    receiver_xyz: tuple[float, float, float],
    *,
    shadow_model: ShadowAttenuationMode = "hofmann_2005",
    detector_config: ShadowZoneConfig | None = None,
    include_ground_effect: bool = True,
    ground_flow_resistivity_pa_s_m2: float = 300_000.0,
    ground_model: GroundImpedanceModel = "miki",
    precomputed_slice: ShadowZoneSlice | None = None,
) -> ProbeResult:
    """Inspect any 3-D receiver location for shadow-zone membership and estimated SPL.

    For non-constant temperature profiles with sz != rz, atmospheric absorption is integrated
    across 16 vertical segments along the source-to-receiver chord using T(z) and p(z).
    """
    if len(receiver_xyz) != 3:
        raise InvalidPhysicsInputError("receiver_xyz", "must be a 3-tuple (x, y, z).")
    rx, ry, rz = (float(receiver_xyz[0]), float(receiver_xyz[1]), float(receiver_xyz[2]))
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)) or rz < 0.0:
        raise InvalidPhysicsInputError("receiver_xyz", "coordinates must be finite with z >= 0 m.")

    sx, sy, sz = source.position_xyz
    dx, dy = rx - sx, ry - sy
    horiz_r = math.hypot(dx, dy)
    az_deg = math.degrees(math.atan2(dy, dx)) % 360.0 if horiz_r > 0.0 else 0.0

    dist_3d = source.distance_to((rx, ry, rz))
    if dist_3d == 0.0:
        raise InvalidPhysicsInputError("receiver_xyz", "receiver cannot coincide with the source.")

    collected_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PhysicsValidityWarning)

        free_spl = source.free_field_spl_db(dist_3d)
        if atmosphere.atmosphere_config.temp_profile_type == "constant":
            air_abs = source.air_absorption_loss_db(dist_3d, atmosphere.atmosphere_config)
        elif abs(rz - sz) < 1e-6:
            alpha_z = attenuation_coefficient_db_per_m(
                source.frequencies_hz,
                temperature_c=float(atmosphere.temperature_c(sz)),
                relative_humidity_pct=float(atmosphere.relative_humidity_pct(sz)),
                pressure_pa=float(atmosphere.pressure_pa(sz)),
                warn_validity=True,
            )
            air_abs = np.asarray(alpha_z, dtype=np.float64) * dist_3d
        else:
            n_seg = 16
            z_mids = np.linspace(sz, rz, n_seg + 1)
            z_mids = 0.5 * (z_mids[:-1] + z_mids[1:])
            seg_lens = np.full(n_seg, dist_3d / n_seg, dtype=np.float64)
            seg_temps = np.asarray(atmosphere.temperature_c(z_mids), dtype=np.float64)
            seg_rhs = np.asarray(atmosphere.relative_humidity_pct(z_mids), dtype=np.float64)
            seg_ps = np.asarray(atmosphere.pressure_pa(z_mids), dtype=np.float64)
            air_abs = integrate_path_absorption_db(
                source.frequencies_hz,
                seg_lens,
                seg_temps,
                seg_rhs,
                seg_ps,
                warn_validity=True,
            )

        if (
            atmosphere.wind_config.profile_type == "log_clamped"
            and sz <= atmosphere.wind_config.roughness_length_m
            and atmosphere.wind.speed_m_s(10.0, warn_validity=False) > 0.1
        ):
            warnings.warn(
                f"Source height z_s={sz:.2f} m is within the zero-wind clamped layer "
                f"(z <= z0={atmosphere.wind_config.roughness_length_m:.2f} m) of 'log_clamped'; "
                "use 'log_continuous' for realistic near-ground refraction.",
                PhysicsValidityWarning,
                stacklevel=2,
            )

        ground_db: NDArray[np.float64] | None = None
        if include_ground_effect and (horiz_r > 0.0 or (sz + rz) > 0.0):
            c0 = float(atmosphere.sound_speed_m_s(0.0))
            gr_res = two_ray_ground_effect_db(
                source.frequencies_hz,
                source_height_m=sz,
                receiver_height_m=rz,
                horizontal_distance_m=horiz_r,
                flow_resistivity_pa_s_m2=ground_flow_resistivity_pa_s_m2,
                model=ground_model,
                speed_of_sound_m_s=c0,
            )
            ground_db = gr_res.relative_level_db

        slice_origin_ok = True
        if precomputed_slice is not None and precomputed_slice.direct_rays:
            r0 = precomputed_slice.direct_rays[0].xyz_m[0]
            slice_origin_ok = (
                abs(float(r0[0]) - sx) <= 1e-6
                and abs(float(r0[1]) - sy) <= 1e-6
                and abs(float(r0[2]) - sz) <= 1e-6
            )

        use_precomputed = (
            precomputed_slice is not None
            and slice_origin_ok
            and precomputed_slice.ranges_m.size > 0
            and horiz_r <= float(precomputed_slice.ranges_m[-1])
            and (
                horiz_r == 0.0
                or abs(((precomputed_slice.azimuth_deg - az_deg + 180.0) % 360.0) - 180.0) <= 1e-3
            )
        )
        if use_precomputed:
            assert precomputed_slice is not None
            sl = precomputed_slice
        else:
            if detector_config is not None:
                cfg = detector_config
                if horiz_r > cfg.max_range_m:
                    cfg = ShadowZoneConfig(
                        max_range_m=horiz_r * 1.15,
                        n_range_samples=cfg.n_range_samples,
                        n_envelope_rays=cfg.n_envelope_rays,
                        dt_s=cfg.dt_s,
                        upper_elevation_deg=cfg.upper_elevation_deg,
                        cluster_power=cfg.cluster_power,
                    )
            else:
                cfg = ShadowZoneConfig(max_range_m=max(horiz_r * 1.25, 250.0))

            detector = ShadowZoneDetector(atmosphere)
            sl = detector.detect_slice(source.position_xyz, az_deg, config=cfg)

        in_sh, z_bound = is_in_shadow(sl, horiz_r, rz)

        lim_geom = (
            compute_limiting_ray_geometry(sl, (sx, sy), horiz_r, rz) if in_sh else None
        )

        base_spl = free_spl - air_abs + (ground_db if ground_db is not None else 0.0)
        if in_sh and lim_geom is not None:
            if shadow_model == "hofmann_2005" and (
                not include_ground_effect
                or not (150_000.0 <= ground_flow_resistivity_pa_s_m2 <= 600_000.0)
            ):
                warnings.warn(
                    "Hofmann & Heutschi (2005) D_met,f was calibrated over neutral soft field ground "
                    f"(300 kPa·s/m²); current setting uses include_ground_effect={include_ground_effect}, "
                    f"sigma_e={ground_flow_resistivity_pa_s_m2 / 1000.0:.0f} kPa·s/m².",
                    PhysicsValidityWarning,
                    stacklevel=2,
                )
            sh_excess = shadow_excess_attenuation_db(
                source.frequencies_hz,
                mode=shadow_model,
                dR_m=lim_geom.dR_m,
                dX_m=lim_geom.dX_m,
                lR_m=lim_geom.lR_m,
                warn_validity=True,
            )
            est_spl = base_spl - sh_excess
        else:
            if in_sh and lim_geom is None:
                warnings.warn(
                    "Receiver lies inside shadow boundary but limiting direct ray could not be resolved; "
                    "shadow excess attenuation was omitted.",
                    PhysicsValidityWarning,
                    stacklevel=2,
                )
            sh_excess = None
            est_spl = base_spl

        for w in caught:
            msg = str(w.message)
            if msg not in collected_warnings:
                collected_warnings.append(msg)

    return ProbeResult(
        point_xyz=(rx, ry, rz),
        horizontal_range_m=horiz_r,
        azimuth_deg=az_deg,
        in_shadow_zone=in_sh,
        shadow_boundary_height_m=z_bound,
        limiting_ray_dR_m=lim_geom.dR_m if lim_geom is not None else None,
        limiting_ray_dX_m=lim_geom.dX_m if lim_geom is not None else None,
        limiting_ray_lR_m=lim_geom.lR_m if lim_geom is not None else None,
        free_field_spl_db=free_spl,
        air_absorption_db=air_abs,
        shadow_excess_db=sh_excess,
        estimated_spl_db=est_spl,
        warnings=tuple(collected_warnings),
        ground_effect_db=ground_db,
    )