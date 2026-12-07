"""Configuration schemas, explicit unit conversions, and load-time validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf


class ConfigValidationError(ValueError):
    """Raised when a configuration violates SwarmScope schema or physical invariants."""


_VALID_LENGTH_UNITS = {"units", "body_lengths"}
_TIME_SCALES = {"s": 1.0, "ms": 1.0e-3}
_ANGLE_SCALES = {"deg": math.pi / 180.0, "rad": 1.0}
_VALID_RADIUS_MODES = {"zone_width", "fixed_outer_radius"}
_VALID_NOISE_SAMPLERS = {"tangent_azimuth_signed_gaussian", "tangent_2d_gaussian"}
_VALID_BACKENDS = {"numpy", "jax"}
_VALID_STORAGE_POLICIES = {"representative_full", "sweep_compact"}


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigValidationError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ConfigValidationError(f"{name} must be finite, got {value!r}")
    return out


def _as_optional_finite_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _as_finite_float(value, name)


def _require_mapping(container: Any, name: str) -> dict[str, Any]:
    if not isinstance(container, dict):
        raise ConfigValidationError(f"{name} must be a mapping, got {type(container).__name__}")
    return container


@dataclass(frozen=True)
class UnitsConfig:
    length_unit: str
    length_scale: float
    time_unit: str
    time_scale: float
    angle_unit: str
    angle_scale: float
    noise_unit: str
    noise_angle_scale: float


@dataclass(frozen=True)
class ResolvedModelConfig:
    name: str
    N: int
    radius_mode: str
    r_r: float
    r_o: float
    r_a: float
    delta_r_o: float
    delta_r_a: float
    alpha_deg: float
    alpha_rad: float
    speed: float
    dt: float
    theta_rad_per_s: float
    sigma_rad: float
    noise_sampler: str
    units: UnitsConfig


@dataclass(frozen=True)
class ResolvedInitializationConfig:
    method: str
    sphere_radius: float
    max_attempts: int
    coincidence_tol: float
    candidate_radii: tuple[float, ...] = ()
    sensitivity_radii: tuple[float, ...] = ()
    frozen: bool = False


@dataclass(frozen=True)
class ResolvedBackendConfig:
    name: str
    precision: str
    device: str
    vmap_batch_size: int
    checkpoint_stride: int


@dataclass(frozen=True)
class ResolvedAnalysisConfig:
    diagnostic_radius: float
    steady_window_steps: int
    turnover_lag_steps: int
    turnover_knn: int
    fragmentation_threshold_frac: float
    stability: dict[str, float] = field(default_factory=dict)
    classification: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedOutputConfig:
    storage_policy: str
    metric_stride: int
    snapshot_interval_steps: int
    save_trajectories: bool
    compress_npz: bool


@dataclass(frozen=True)
class ResolvedExperimentConfig:
    name: str
    kind: str
    num_seeds: int
    steps: int
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedConfig:
    model: ResolvedModelConfig
    initialization: ResolvedInitializationConfig
    backend: ResolvedBackendConfig
    analysis: ResolvedAnalysisConfig
    output: ResolvedOutputConfig
    experiment: ResolvedExperimentConfig
    run_id: str | None
    pair_id: str | None
    master_seed: int
    output_dir: str
    raw_dict: dict[str, Any]


def _resolve_units(units_raw: dict[str, Any]) -> UnitsConfig:
    length_unit = str(units_raw.get("length_unit", "units"))
    if length_unit not in _VALID_LENGTH_UNITS:
        raise ConfigValidationError(
            f"model.units.length_unit must be one of {sorted(_VALID_LENGTH_UNITS)}, got {length_unit!r}"
        )
    length_scale = _as_finite_float(units_raw.get("length_scale", 1.0), "model.units.length_scale")
    if length_scale <= 0.0:
        raise ConfigValidationError(
            f"model.units.length_scale must be > 0, got {length_scale!r}"
        )

    time_unit = str(units_raw.get("time_unit", "s"))
    if time_unit not in _TIME_SCALES:
        raise ConfigValidationError(
            f"model.units.time_unit must be one of {sorted(_TIME_SCALES)}, got {time_unit!r}"
        )
    time_scale = _TIME_SCALES[time_unit]

    angle_unit = str(units_raw.get("angle_unit", "deg"))
    if angle_unit not in _ANGLE_SCALES:
        raise ConfigValidationError(
            f"model.units.angle_unit must be one of {sorted(_ANGLE_SCALES)}, got {angle_unit!r}"
        )
    angle_scale = _ANGLE_SCALES[angle_unit]

    noise_unit = str(units_raw.get("noise_unit", "rad"))
    if noise_unit not in _ANGLE_SCALES:
        raise ConfigValidationError(
            f"model.units.noise_unit must be one of {sorted(_ANGLE_SCALES)}, got {noise_unit!r}"
        )
    noise_angle_scale = _ANGLE_SCALES[noise_unit]

    return UnitsConfig(
        length_unit=length_unit,
        length_scale=length_scale,
        time_unit=time_unit,
        time_scale=time_scale,
        angle_unit=angle_unit,
        angle_scale=angle_scale,
        noise_unit=noise_unit,
        noise_angle_scale=noise_angle_scale,
    )


def _resolve_model(model_raw: dict[str, Any]) -> ResolvedModelConfig:
    units_raw = _require_mapping(model_raw.get("units", {}), "model.units")
    units = _resolve_units(units_raw)

    name = str(model_raw.get("name", "couzin2002"))
    N = _as_int(model_raw.get("N"), "model.N")
    if N < 1:
        raise ConfigValidationError(f"model.N must be >= 1, got {N}")

    radius_mode = model_raw.get("radius_mode")
    if radius_mode not in _VALID_RADIUS_MODES:
        raise ConfigValidationError(
            f"model.radius_mode must be one of {sorted(_VALID_RADIUS_MODES)}, got {radius_mode!r}"
        )

    r_r_cfg = _as_optional_finite_float(model_raw.get("r_r"), "model.r_r")
    r_o_cfg = _as_optional_finite_float(model_raw.get("r_o"), "model.r_o")
    r_a_cfg = _as_optional_finite_float(model_raw.get("r_a"), "model.r_a")
    delta_r_o_cfg = _as_optional_finite_float(model_raw.get("delta_r_o"), "model.delta_r_o")
    delta_r_a_cfg = _as_optional_finite_float(model_raw.get("delta_r_a"), "model.delta_r_a")

    if r_r_cfg is None:
        raise ConfigValidationError("model.r_r must not be null")

    ls = units.length_scale
    if radius_mode == "zone_width":
        if r_o_cfg is not None or r_a_cfg is not None:
            raise ConfigValidationError(
                "In radius_mode='zone_width', model.r_o and model.r_a must be null"
            )
        if delta_r_o_cfg is None or delta_r_a_cfg is None:
            raise ConfigValidationError(
                "In radius_mode='zone_width', model.delta_r_o and model.delta_r_a must be non-null"
            )
        if r_r_cfg < 0.0 or delta_r_o_cfg < 0.0 or delta_r_a_cfg < 0.0:
            raise ConfigValidationError(
                f"In radius_mode='zone_width', r_r, delta_r_o, delta_r_a must be >= 0; "
                f"got ({r_r_cfg}, {delta_r_o_cfg}, {delta_r_a_cfg})"
            )
        r_r = r_r_cfg * ls
        delta_r_o = delta_r_o_cfg * ls
        delta_r_a = delta_r_a_cfg * ls
        r_o = r_r + delta_r_o
        r_a = r_o + delta_r_a
    else:
        if delta_r_o_cfg is not None or delta_r_a_cfg is not None:
            raise ConfigValidationError(
                "In radius_mode='fixed_outer_radius', model.delta_r_o and model.delta_r_a must be null"
            )
        if r_o_cfg is None or r_a_cfg is None:
            raise ConfigValidationError(
                "In radius_mode='fixed_outer_radius', model.r_o and model.r_a must be non-null"
            )
        if r_r_cfg < 0.0 or r_o_cfg < r_r_cfg or r_a_cfg < r_o_cfg:
            raise ConfigValidationError(
                f"In radius_mode='fixed_outer_radius', must satisfy 0 <= r_r <= r_o <= r_a; "
                f"got ({r_r_cfg}, {r_o_cfg}, {r_a_cfg})"
            )
        r_r = r_r_cfg * ls
        r_o = r_o_cfg * ls
        r_a = r_a_cfg * ls
        delta_r_o = r_o - r_r
        delta_r_a = r_a - r_o

    alpha_cfg = _as_finite_float(model_raw.get("alpha"), "model.alpha")
    alpha_rad = alpha_cfg * units.angle_scale
    alpha_deg = math.degrees(alpha_rad)
    if not (0.0 <= alpha_deg <= 360.0):
        raise ConfigValidationError(
            f"model.alpha must satisfy 0 <= alpha_deg <= 360, got {alpha_deg!r} deg"
        )

    dt_cfg = _as_finite_float(model_raw.get("dt"), "model.dt")
    dt = dt_cfg * units.time_scale
    if dt <= 0.0:
        raise ConfigValidationError(f"model.dt must be > 0, got {dt!r}")

    speed_cfg = _as_finite_float(model_raw.get("speed"), "model.speed")
    speed = speed_cfg * units.length_scale / units.time_scale
    if speed < 0.0:
        raise ConfigValidationError(f"model.speed must be >= 0, got {speed!r}")

    theta_cfg = _as_finite_float(model_raw.get("theta"), "model.theta")
    theta_rad_per_s = theta_cfg * units.angle_scale / units.time_scale
    if theta_rad_per_s <= 0.0:
        raise ConfigValidationError(f"model.theta must be > 0, got {theta_rad_per_s!r} rad/s")

    sigma_cfg = _as_finite_float(model_raw.get("sigma"), "model.sigma")
    sigma_rad = sigma_cfg * units.noise_angle_scale
    if sigma_rad < 0.0:
        raise ConfigValidationError(f"model.sigma must be >= 0, got {sigma_rad!r} rad")

    noise_sampler = model_raw.get("noise_sampler", "tangent_azimuth_signed_gaussian")
    if noise_sampler not in _VALID_NOISE_SAMPLERS:
        raise ConfigValidationError(
            f"model.noise_sampler must be one of {sorted(_VALID_NOISE_SAMPLERS)}, got {noise_sampler!r}"
        )

    return ResolvedModelConfig(
        name=name,
        N=N,
        radius_mode=radius_mode,
        r_r=r_r,
        r_o=r_o,
        r_a=r_a,
        delta_r_o=delta_r_o,
        delta_r_a=delta_r_a,
        alpha_deg=alpha_deg,
        alpha_rad=alpha_rad,
        speed=speed,
        dt=dt,
        theta_rad_per_s=theta_rad_per_s,
        sigma_rad=sigma_rad,
        noise_sampler=str(noise_sampler),
        units=units,
    )


def _resolve_initialization(
    init_raw: dict[str, Any], length_scale: float
) -> ResolvedInitializationConfig:
    method = str(init_raw.get("method", "solid_sphere"))
    sphere_radius_cfg = _as_finite_float(
        init_raw.get("sphere_radius"), "initialization.sphere_radius"
    )
    sphere_radius = sphere_radius_cfg * length_scale
    if sphere_radius <= 0.0:
        raise ConfigValidationError(
            f"initialization.sphere_radius must be > 0, got {sphere_radius!r}"
        )

    max_attempts = _as_int(init_raw.get("max_attempts", 1000), "initialization.max_attempts")
    if max_attempts < 1:
        raise ConfigValidationError(
            f"initialization.max_attempts must be >= 1, got {max_attempts}"
        )

    coincidence_tol_cfg = _as_finite_float(
        init_raw.get("coincidence_tol", 1.0e-10), "initialization.coincidence_tol"
    )
    if coincidence_tol_cfg < 0.0:
        raise ConfigValidationError(
            f"initialization.coincidence_tol must be >= 0, got {coincidence_tol_cfg!r}"
        )
    coincidence_tol = coincidence_tol_cfg * length_scale

    cand_raw = init_raw.get("candidate_radii", []) or []
    candidate_radii = tuple(
        _as_finite_float(r, "initialization.candidate_radii[]") * length_scale for r in cand_raw
    )
    for r in candidate_radii:
        if r <= 0.0:
            raise ConfigValidationError(
                f"initialization.candidate_radii entries must be > 0, got {r!r}"
            )

    sens_raw = init_raw.get("sensitivity_radii", []) or []
    sensitivity_radii = tuple(
        _as_finite_float(r, "initialization.sensitivity_radii[]") * length_scale for r in sens_raw
    )
    for r in sensitivity_radii:
        if r <= 0.0:
            raise ConfigValidationError(
                f"initialization.sensitivity_radii entries must be > 0, got {r!r}"
            )

    frozen = bool(init_raw.get("frozen", False))
    return ResolvedInitializationConfig(
        method=method,
        sphere_radius=sphere_radius,
        max_attempts=max_attempts,
        coincidence_tol=coincidence_tol,
        candidate_radii=candidate_radii,
        sensitivity_radii=sensitivity_radii,
        frozen=frozen,
    )


def _resolve_backend(backend_raw: dict[str, Any]) -> ResolvedBackendConfig:
    name = backend_raw.get("name")
    if name not in _VALID_BACKENDS:
        raise ConfigValidationError(
            f"backend.name must be one of {sorted(_VALID_BACKENDS)}, got {name!r}"
        )
    precision = backend_raw.get("precision")
    if precision != "float64":
        raise ConfigValidationError(
            f"backend.precision must be 'float64', got {precision!r}"
        )
    device = str(backend_raw.get("device", "auto"))
    vmap_batch_size = _as_int(
        backend_raw.get("vmap_batch_size", 1), "backend.vmap_batch_size"
    )
    if vmap_batch_size < 1:
        raise ConfigValidationError(
            f"backend.vmap_batch_size must be >= 1, got {vmap_batch_size}"
        )
    checkpoint_stride = _as_int(
        backend_raw.get("checkpoint_stride", 1000), "backend.checkpoint_stride"
    )
    if checkpoint_stride < 1:
        raise ConfigValidationError(
            f"backend.checkpoint_stride must be >= 1, got {checkpoint_stride}"
        )
    return ResolvedBackendConfig(
        name=str(name),
        precision=str(precision),
        device=device,
        vmap_batch_size=vmap_batch_size,
        checkpoint_stride=checkpoint_stride,
    )


def _resolve_analysis(
    analysis_raw: dict[str, Any], length_scale: float
) -> ResolvedAnalysisConfig:
    diag_cfg = _as_finite_float(
        analysis_raw.get("diagnostic_radius"), "analysis.diagnostic_radius"
    )
    diagnostic_radius = diag_cfg * length_scale
    if diagnostic_radius <= 0.0:
        raise ConfigValidationError(
            f"analysis.diagnostic_radius must be > 0, got {diagnostic_radius!r}"
        )

    steady_window_steps = _as_int(
        analysis_raw.get("steady_window_steps"), "analysis.steady_window_steps"
    )
    if steady_window_steps < 1:
        raise ConfigValidationError(
            f"analysis.steady_window_steps must be >= 1, got {steady_window_steps}"
        )

    turnover_lag_steps = _as_int(
        analysis_raw.get("turnover_lag_steps"), "analysis.turnover_lag_steps"
    )
    if turnover_lag_steps < 1:
        raise ConfigValidationError(
            f"analysis.turnover_lag_steps must be >= 1, got {turnover_lag_steps}"
        )

    turnover_knn = _as_int(analysis_raw.get("turnover_knn"), "analysis.turnover_knn")
    if turnover_knn < 1:
        raise ConfigValidationError(
            f"analysis.turnover_knn must be >= 1, got {turnover_knn}"
        )

    frag_thresh = _as_finite_float(
        analysis_raw.get("fragmentation_threshold_frac", 0.5),
        "analysis.fragmentation_threshold_frac",
    )
    if not (0.0 <= frag_thresh <= 1.0):
        raise ConfigValidationError(
            f"analysis.fragmentation_threshold_frac must be in [0, 1], got {frag_thresh!r}"
        )

    stability_raw = _require_mapping(analysis_raw.get("stability", {}), "analysis.stability")
    stability = {
        str(k): _as_finite_float(v, f"analysis.stability.{k}") for k, v in stability_raw.items()
    }
    classification_raw = _require_mapping(
        analysis_raw.get("classification", {}), "analysis.classification"
    )
    classification = dict(classification_raw)

    return ResolvedAnalysisConfig(
        diagnostic_radius=diagnostic_radius,
        steady_window_steps=steady_window_steps,
        turnover_lag_steps=turnover_lag_steps,
        turnover_knn=turnover_knn,
        fragmentation_threshold_frac=frag_thresh,
        stability=stability,
        classification=classification,
    )


def _resolve_output(output_raw: dict[str, Any]) -> ResolvedOutputConfig:
    storage_policy = output_raw.get("storage_policy")
    if storage_policy not in _VALID_STORAGE_POLICIES:
        raise ConfigValidationError(
            f"output.storage_policy must be one of {sorted(_VALID_STORAGE_POLICIES)}, "
            f"got {storage_policy!r}"
        )
    metric_stride = _as_int(output_raw.get("metric_stride", 1), "output.metric_stride")
    if metric_stride < 1:
        raise ConfigValidationError(f"output.metric_stride must be >= 1, got {metric_stride}")

    snapshot_interval_steps = _as_int(
        output_raw.get("snapshot_interval_steps", 1000), "output.snapshot_interval_steps"
    )
    if snapshot_interval_steps < 1:
        raise ConfigValidationError(
            f"output.snapshot_interval_steps must be >= 1, got {snapshot_interval_steps}"
        )

    save_trajectories = bool(output_raw.get("save_trajectories", False))
    compress_npz = bool(output_raw.get("compress_npz", True))

    return ResolvedOutputConfig(
        storage_policy=str(storage_policy),
        metric_stride=metric_stride,
        snapshot_interval_steps=snapshot_interval_steps,
        save_trajectories=save_trajectories,
        compress_npz=compress_npz,
    )


def _resolve_experiment(exp_raw: dict[str, Any]) -> ResolvedExperimentConfig:
    name = str(exp_raw.get("name", "custom"))
    kind = str(exp_raw.get("kind", "single"))
    num_seeds = _as_int(exp_raw.get("num_seeds"), "experiment.num_seeds")
    if num_seeds < 1:
        raise ConfigValidationError(f"experiment.num_seeds must be >= 1, got {num_seeds}")

    steps = _as_int(exp_raw.get("steps"), "experiment.steps")
    if steps < 0:
        raise ConfigValidationError(f"experiment.steps must be >= 0, got {steps}")

    extra = {k: v for k, v in exp_raw.items() if k not in {"name", "kind", "num_seeds", "steps"}}
    return ResolvedExperimentConfig(
        name=name,
        kind=kind,
        num_seeds=num_seeds,
        steps=steps,
        extra=extra,
    )


def validate_and_resolve_config(cfg: DictConfig | dict[str, Any]) -> ResolvedConfig:
    """Validate a composed Hydra or plain dictionary config and resolve canonical units."""
    if isinstance(cfg, DictConfig):
        raw = OmegaConf.to_container(cfg, resolve=True)
    elif isinstance(cfg, dict):
        raw = cfg
    else:
        raise ConfigValidationError(
            f"Expected DictConfig or dict, got {type(cfg).__name__}"
        )

    raw_dict = _require_mapping(raw, "config")
    model_raw = _require_mapping(raw_dict.get("model"), "model")
    init_raw = _require_mapping(raw_dict.get("initialization"), "initialization")
    backend_raw = _require_mapping(raw_dict.get("backend"), "backend")
    analysis_raw = _require_mapping(raw_dict.get("analysis"), "analysis")
    output_raw = _require_mapping(raw_dict.get("output"), "output")
    exp_raw = _require_mapping(raw_dict.get("experiment"), "experiment")

    model = _resolve_model(model_raw)
    ls = model.units.length_scale
    initialization = _resolve_initialization(init_raw, ls)
    backend = _resolve_backend(backend_raw)
    analysis = _resolve_analysis(analysis_raw, ls)
    output = _resolve_output(output_raw)
    experiment = _resolve_experiment(exp_raw)

    run_id_val = raw_dict.get("run_id")
    run_id = None if run_id_val is None else str(run_id_val)
    pair_id_val = raw_dict.get("pair_id")
    pair_id = None if pair_id_val is None else str(pair_id_val)
    master_seed = _as_int(raw_dict.get("master_seed", 0), "master_seed")
    if master_seed < 0:
        raise ConfigValidationError(f"master_seed must be >= 0, got {master_seed}")
    output_dir = str(raw_dict.get("output_dir", "outputs"))

    return ResolvedConfig(
        model=model,
        initialization=initialization,
        backend=backend,
        analysis=analysis,
        output=output,
        experiment=experiment,
        run_id=run_id,
        pair_id=pair_id,
        master_seed=master_seed,
        output_dir=output_dir,
        raw_dict=dict(raw_dict),
    )
