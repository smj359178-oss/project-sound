"""Meteorological uncertainty propagation & sensitivity analysis via Latin Hypercube Sampling (LHS).

Implements stratified Latin Hypercube Sampling (Wilson, Pettit & Ostashev 2015)
over uncertain atmospheric inputs (wind speed, wind direction, surface roughness,
and ground temperature) to quantify:
- Shadow-zone occurrence probability at any receiver point
- P10 / P50 / P90 confidence intervals for overall SPL, band SPL, and shadow boundary height
- Spearman rank sensitivity coefficients identifying which parameter drives SPL spread
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, qmc, spearmanr

from src.config.defaults import VON_KARMAN_K
from src.core.exceptions import AcousticSimulationError, InvalidPhysicsInputError
from src.propagation.ground_effect import GroundImpedanceModel
from src.shadow_zone.attenuation import ShadowAttenuationMode, probe_receiver_point
from src.shadow_zone.detector import (
    ShadowZoneConfig,
    ShadowZoneDetector,
    shadow_onset_range_at_height,
)
from src.source.sound_source import PointSoundSource, energetic_sum_db
from src.wind.atmosphere import StratifiedAtmosphere


@dataclass(frozen=True)
class UncertaintyConfig:
    """Standard deviations and sampling controls for LHS meteorological uncertainty."""

    n_samples: int = 32
    wind_speed_std_m_s: float = 1.0
    wind_direction_std_deg: float = 15.0
    roughness_rel_std: float = 0.20  # 20% log-normal spread on z0
    ground_temp_std_c: float = 1.5
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_samples < 8:
            raise InvalidPhysicsInputError("n_samples", "must be >= 8 for reliable percentiles.")
        for name in (
            "wind_speed_std_m_s",
            "wind_direction_std_deg",
            "roughness_rel_std",
            "ground_temp_std_c",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise InvalidPhysicsInputError(name, "must be finite and >= 0.")


@dataclass(frozen=True)
class UncertaintyResult:
    """Ensemble uncertainty & sensitivity diagnostics for a receiver location."""

    n_samples: int
    shadow_probability: float  # Fraction in [0, 1] of samples placing receiver in shadow
    overall_spl_samples_db: NDArray[np.float64]
    overall_spl_mean_db: float
    overall_spl_std_db: float
    overall_spl_p10_db: float
    overall_spl_p50_db: float
    overall_spl_p90_db: float
    band_spl_p10_db: NDArray[np.float64]
    band_spl_p50_db: NDArray[np.float64]
    band_spl_p90_db: NDArray[np.float64]
    onset_range_p10_m: float | None
    onset_range_p50_m: float | None
    onset_range_p90_m: float | None
    boundary_ranges_m: NDArray[np.float64]
    boundary_p10_m: NDArray[np.float64]
    boundary_p50_m: NDArray[np.float64]
    boundary_p90_m: NDArray[np.float64]
    sensitivity_spearman: dict[str, float]
    sample_wind_speed_10m_m_s: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    sample_wind_direction_deg: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    sample_roughness_m: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    sample_ground_temp_c: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    sample_in_shadow: NDArray[np.bool_] = field(default_factory=lambda: np.empty(0, dtype=bool))
    sample_onset_range_m: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    n_onset_samples: int = 0

    def __post_init__(self) -> None:
        for fname in (
            "overall_spl_samples_db",
            "band_spl_p10_db",
            "band_spl_p50_db",
            "band_spl_p90_db",
            "boundary_ranges_m",
            "boundary_p10_m",
            "boundary_p50_m",
            "boundary_p90_m",
            "sample_wind_speed_10m_m_s",
            "sample_wind_direction_deg",
            "sample_roughness_m",
            "sample_ground_temp_c",
            "sample_onset_range_m",
        ):
            arr = np.asarray(getattr(self, fname), dtype=np.float64).copy()
            arr.flags.writeable = False
            object.__setattr__(self, fname, arr)
        sh_arr = np.asarray(self.sample_in_shadow, dtype=bool).copy()
        sh_arr.flags.writeable = False
        object.__setattr__(self, "sample_in_shadow", sh_arr)


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return 0.0
    corr = spearmanr(x, y).statistic
    return 0.0 if not math.isfinite(float(corr)) else float(corr)


def _perturbed_atmosphere(
    base: StratifiedAtmosphere,
    dv_m_s: float,
    ddir_deg: float,
    z0_factor: float,
    dt_c: float,
) -> tuple[StratifiedAtmosphere, float, float, float, float]:
    """Create a physically valid perturbed StratifiedAtmosphere copy and realized deltas.

    Returns:
        (perturbed_atmosphere, eff_dv, eff_ddir, eff_z0, eff_dt) where inactive inputs
        for the chosen profile (e.g. wind='zero' or temp='isa') report exact zero spread
        to prevent spurious Spearman rank correlations.
    """
    w_cfg = base.wind_config
    a_cfg = base.atmosphere_config

    new_z0 = max(1e-4, w_cfg.roughness_length_m * z0_factor)
    new_atm_z0 = max(1e-4, a_cfg.roughness_length_m * z0_factor)
    new_dir = (w_cfg.direction_deg + ddir_deg) % 360.0

    base_v10 = float(base.wind.speed_m_s(10.0, warn_validity=False))
    eff_dv = 0.0
    eff_ddir = 0.0
    eff_z0 = 0.0

    if w_cfg.profile_type == "zero":
        new_w_cfg = w_cfg
    elif w_cfg.profile_type == "tabulated" and w_cfg.tabulated_speeds_m_s is not None:
        new_speeds = np.maximum(0.0, w_cfg.tabulated_speeds_m_s + dv_m_s)
        new_w_cfg = dataclasses.replace(
            w_cfg,
            tabulated_speeds_m_s=new_speeds,
            direction_deg=new_dir,
            roughness_length_m=new_z0,
        )
        eff_ddir = ddir_deg
        eff_z0 = 0.0
    elif w_cfg.profile_type == "linear" and w_cfg.linear_gradient_per_s != 0.0:
        new_grad = w_cfg.linear_gradient_per_s + dv_m_s / max(w_cfg.ref_height_m, 1.0)
        new_w_cfg = dataclasses.replace(
            w_cfg,
            linear_gradient_per_s=new_grad,
            direction_deg=new_dir,
            roughness_length_m=new_z0,
        )
        eff_ddir = ddir_deg
        eff_z0 = 0.0
    elif w_cfg.friction_velocity_m_s is not None:
        if w_cfg.profile_type == "log_clamped":
            new_z0 = min(new_z0, 0.9 * w_cfg.ref_height_m)
            denom = math.log(w_cfg.ref_height_m / new_z0)
        elif w_cfg.profile_type == "loglin":
            inv_l = 0.0 if w_cfg.monin_obukhov_length_m is None else 1.0 / w_cfg.monin_obukhov_length_m
            beta_m = 4.7 if w_cfg.is_night else 1.0
            z_cap = (
                0.5 * abs(w_cfg.monin_obukhov_length_m)
                if (not w_cfg.is_night and w_cfg.monin_obukhov_length_m is not None and w_cfg.monin_obukhov_length_m < 0.0)
                else math.inf
            )
            denom = math.log1p(w_cfg.ref_height_m / new_z0) + beta_m * inv_l * min(w_cfg.ref_height_m, z_cap)
        else:
            denom = math.log1p(w_cfg.ref_height_m / new_z0)
        du_star = dv_m_s * VON_KARMAN_K / max(denom, 1e-3)
        new_u_star = max(0.0, w_cfg.friction_velocity_m_s + du_star)
        new_w_cfg = dataclasses.replace(
            w_cfg,
            friction_velocity_m_s=new_u_star,
            direction_deg=new_dir,
            roughness_length_m=new_z0,
        )
        eff_ddir = ddir_deg
        eff_z0 = new_z0
    else:
        if w_cfg.profile_type == "log_clamped":
            new_z0 = min(new_z0, 0.9 * w_cfg.ref_height_m)
        new_speed = max(0.0, w_cfg.speed_ref_m_s + dv_m_s)
        new_w_cfg = dataclasses.replace(
            w_cfg,
            speed_ref_m_s=new_speed,
            direction_deg=new_dir,
            roughness_length_m=new_z0,
        )
        eff_ddir = ddir_deg
        eff_z0 = new_z0 if w_cfg.profile_type in ("log_continuous", "log_clamped", "loglin") else 0.0

    if a_cfg.temp_profile_type in ("isa", "tabulated"):
        new_a_cfg = a_cfg
        eff_dt = 0.0
    else:
        new_temp = max(-80.0, a_cfg.ground_temp_c + dt_c)
        new_a_cfg = dataclasses.replace(
            a_cfg,
            ground_temp_c=new_temp,
            roughness_length_m=new_atm_z0,
        )
        eff_dt = new_temp - a_cfg.ground_temp_c
        if a_cfg.temp_profile_type in ("loglin", "log_temp") and eff_z0 == 0.0:
            eff_z0 = new_atm_z0

    pert_atm = StratifiedAtmosphere(new_a_cfg, new_w_cfg)
    if w_cfg.profile_type != "zero":
        eff_dv = float(pert_atm.wind.speed_m_s(10.0, warn_validity=False)) - base_v10
    return (pert_atm, eff_dv, eff_ddir, eff_z0, eff_dt)


def analyze_probe_uncertainty(
    source: PointSoundSource,
    atmosphere: StratifiedAtmosphere,
    receiver_xyz: tuple[float, float, float],
    *,
    uncertainty_config: UncertaintyConfig | None = None,
    shadow_model: ShadowAttenuationMode = "hofmann_2005",
    include_ground_effect: bool = True,
    ground_flow_resistivity_pa_s_m2: float = 300_000.0,
    ground_model: GroundImpedanceModel = "miki",
    max_range_m: float | None = None,
) -> UncertaintyResult:
    """Propagate meteorological uncertainty to a receiver point via Latin Hypercube Sampling.

    Returns shadow probability, P10/P50/P90 SPL & boundary bands, and Spearman sensitivities.
    """
    u_cfg = uncertainty_config if uncertainty_config is not None else UncertaintyConfig()
    sx, sy, _ = source.position_xyz
    rx, ry, rz = (float(receiver_xyz[0]), float(receiver_xyz[1]), float(receiver_xyz[2]))
    horiz_r = math.hypot(rx - sx, ry - sy)
    az_deg = math.degrees(math.atan2(ry - sy, rx - sx)) % 360.0 if horiz_r > 0.0 else 0.0

    r_max = max(float(max_range_m) if max_range_m is not None else horiz_r * 1.35, horiz_r * 1.15, 200.0)
    det_cfg = ShadowZoneConfig(
        max_range_m=r_max, n_range_samples=120, n_envelope_rays=30, dt_s=0.03
    )

    sampler = qmc.LatinHypercube(d=4, seed=u_cfg.seed)
    u_pts = np.clip(sampler.random(n=u_cfg.n_samples), 0.005, 0.995)
    z_norm = norm.ppf(u_pts)

    dv_samples = u_cfg.wind_speed_std_m_s * z_norm[:, 0]
    ddir_samples = u_cfg.wind_direction_std_deg * z_norm[:, 1]
    z0_factors = np.exp(u_cfg.roughness_rel_std * z_norm[:, 2])
    dt_samples = u_cfg.ground_temp_std_c * z_norm[:, 3]

    overall_spl_list: list[float] = []
    band_spl_list: list[NDArray[np.float64]] = []
    in_shadow_list: list[bool] = []
    onset_samples: list[float] = []
    boundary_list: list[NDArray[np.float64]] = []
    valid_dv: list[float] = []
    valid_ddir: list[float] = []
    valid_z0: list[float] = []
    valid_dt: list[float] = []
    sample_v10_list: list[float] = []
    sample_dir_list: list[float] = []
    sample_z0_list: list[float] = []
    sample_temp_list: list[float] = []
    sample_onset_all: list[float] = []
    ranges_grid = np.linspace(0.0, r_max, det_cfg.n_range_samples, dtype=np.float64)

    for i in range(u_cfg.n_samples):
        try:
            pert_atm, eff_dv, eff_ddir, eff_z0, eff_dt = _perturbed_atmosphere(
                atmosphere,
                float(dv_samples[i]),
                float(ddir_samples[i]),
                float(z0_factors[i]),
                float(dt_samples[i]),
            )
            sl = ShadowZoneDetector(pert_atm).detect_slice(
                source.position_xyz, az_deg, config=det_cfg
            )
            probe = probe_receiver_point(
                source,
                pert_atm,
                (rx, ry, rz),
                shadow_model=shadow_model,
                detector_config=det_cfg,
                include_ground_effect=include_ground_effect,
                ground_flow_resistivity_pa_s_m2=ground_flow_resistivity_pa_s_m2,
                ground_model=ground_model,
                precomputed_slice=sl,
            )
        except AcousticSimulationError:
            # Skip unphysical extreme realizations (e.g. supersonic linear-wind tails)
            continue

        in_shadow_list.append(probe.in_shadow_zone)
        band_spl_list.append(probe.estimated_spl_db)
        overall_spl_list.append(energetic_sum_db(probe.estimated_spl_db))
        boundary_list.append(sl.boundary_heights_m)
        valid_dv.append(eff_dv)
        valid_ddir.append(eff_ddir)
        valid_z0.append(eff_z0)
        valid_dt.append(eff_dt)
        sample_v10_list.append(float(pert_atm.wind.speed_m_s(10.0, warn_validity=False)))
        sample_dir_list.append(float(pert_atm.wind.to_azimuth_deg))
        sample_z0_list.append(float(pert_atm.wind_config.roughness_length_m))
        sample_temp_list.append(float(pert_atm.temperature_c(0.0)))

        onset = shadow_onset_range_at_height(sl, rz)
        sample_onset_all.append(float(onset) if onset is not None else math.nan)
        if onset is not None:
            onset_samples.append(onset)

    n_valid = len(overall_spl_list)
    if n_valid < 2:
        raise AcousticSimulationError(
            "Insufficient physically valid LHS realizations (extreme wind/temperature regime)."
        )

    overall_spl = np.asarray(overall_spl_list, dtype=np.float64)
    band_spl = np.vstack(band_spl_list)
    in_shadow_flags = np.asarray(in_shadow_list, dtype=bool)
    boundary_stack = np.vstack(boundary_list)

    onset_p10 = float(np.percentile(onset_samples, 10)) if onset_samples else None
    onset_p50 = float(np.percentile(onset_samples, 50)) if onset_samples else None
    onset_p90 = float(np.percentile(onset_samples, 90)) if onset_samples else None

    sensitivities = {
        "Wind Speed": _safe_spearman(np.asarray(valid_dv, dtype=np.float64), overall_spl),
        "Wind Direction": _safe_spearman(np.asarray(valid_ddir, dtype=np.float64), overall_spl),
        "Surface Roughness (z0)": _safe_spearman(np.asarray(valid_z0, dtype=np.float64), overall_spl),
        "Ground Temperature": _safe_spearman(np.asarray(valid_dt, dtype=np.float64), overall_spl),
    }

    return UncertaintyResult(
        n_samples=n_valid,
        shadow_probability=float(np.mean(in_shadow_flags)),
        overall_spl_samples_db=overall_spl,
        overall_spl_mean_db=float(np.mean(overall_spl)),
        overall_spl_std_db=float(np.std(overall_spl, ddof=1)),
        overall_spl_p10_db=float(np.percentile(overall_spl, 10)),
        overall_spl_p50_db=float(np.percentile(overall_spl, 50)),
        overall_spl_p90_db=float(np.percentile(overall_spl, 90)),
        band_spl_p10_db=np.percentile(band_spl, 10, axis=0),
        band_spl_p50_db=np.percentile(band_spl, 50, axis=0),
        band_spl_p90_db=np.percentile(band_spl, 90, axis=0),
        onset_range_p10_m=onset_p10,
        onset_range_p50_m=onset_p50,
        onset_range_p90_m=onset_p90,
        boundary_ranges_m=ranges_grid,
        boundary_p10_m=np.percentile(boundary_stack, 10, axis=0),
        boundary_p50_m=np.percentile(boundary_stack, 50, axis=0),
        boundary_p90_m=np.percentile(boundary_stack, 90, axis=0),
        sensitivity_spearman=sensitivities,
        sample_wind_speed_10m_m_s=np.asarray(sample_v10_list, dtype=np.float64),
        sample_wind_direction_deg=np.asarray(sample_dir_list, dtype=np.float64),
        sample_roughness_m=np.asarray(sample_z0_list, dtype=np.float64),
        sample_ground_temp_c=np.asarray(sample_temp_list, dtype=np.float64),
        sample_in_shadow=in_shadow_flags,
        sample_onset_range_m=np.asarray(sample_onset_all, dtype=np.float64),
        n_onset_samples=len(onset_samples),
    )