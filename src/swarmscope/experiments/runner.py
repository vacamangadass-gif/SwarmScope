"""Single-run execution, checkpoint/resume orchestration, and Fig. 3 density pilot."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.config import ResolvedConfig, validate_and_resolve_config
from swarmscope.core.init import InitializationError, InitializationInfo, initialize_swarm
from swarmscope.core.integrator import RingBufferState, rollout_numpy
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import RunStats, SwarmState
from swarmscope.dynamics.base import DynamicsModel
from swarmscope.experiments.checkpoint import CheckpointData, CheckpointManager
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key
from swarmscope.experiments.storage import StorageManager, default_snapshot_steps
from swarmscope.metrics.evaluator import evaluate_frame, evaluate_window


def clone_config_with_updates(
    cfg: ResolvedConfig,
    *,
    model_updates: Mapping[str, Any] | None = None,
    init_updates: Mapping[str, Any] | None = None,
    backend_updates: Mapping[str, Any] | None = None,
    analysis_updates: Mapping[str, Any] | None = None,
    output_updates: Mapping[str, Any] | None = None,
    experiment_updates: Mapping[str, Any] | None = None,
    master_seed: int | None = None,
    run_id: str | None = None,
    pair_id: str | None = None,
    output_dir: str | None = None,
) -> ResolvedConfig:
    """Create a validated copy of `ResolvedConfig` with updated raw_dict fields."""
    raw = copy.deepcopy(cfg.raw_dict)
    if model_updates:
        raw["model"].update(model_updates)
    if init_updates:
        raw["initialization"].update(init_updates)
    if backend_updates:
        raw["backend"].update(backend_updates)
    if analysis_updates:
        raw["analysis"].update(analysis_updates)
    if output_updates:
        raw["output"].update(output_updates)
    if experiment_updates:
        raw["experiment"].update(experiment_updates)
    if master_seed is not None:
        raw["master_seed"] = int(master_seed)
    if run_id is not None:
        raw["run_id"] = run_id
    if pair_id is not None:
        raw["pair_id"] = pair_id
    if output_dir is not None:
        raw["output_dir"] = str(output_dir)
    return validate_and_resolve_config(raw)


def _merge_metric_dicts(
    prev: Mapping[str, NDArray[Any]] | None,
    curr: Mapping[str, NDArray[Any]] | None,
) -> dict[str, NDArray[Any]]:
    if not prev:
        return {k: np.asarray(v) for k, v in (curr or {}).items()}
    if not curr:
        return {k: np.asarray(v) for k, v in prev.items()}
    merged: dict[str, NDArray[Any]] = {}
    for k in prev:
        if k in curr:
            merged[k] = np.concatenate([np.asarray(prev[k]), np.asarray(curr[k])], axis=0)
        else:
            merged[k] = np.asarray(prev[k])
    return merged


def _pack_snapshots_extra(
    snapshots: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> dict[str, NDArray[Any]]:
    if not snapshots:
        return {}
    steps = sorted(int(s) for s in snapshots)
    return {
        "snapshot_steps": np.asarray(steps, dtype=np.int64),
        "snapshot_x": np.stack([np.asarray(snapshots[s][0], dtype=np.float64) for s in steps], axis=0),
        "snapshot_u": np.stack([np.asarray(snapshots[s][1], dtype=np.float64) for s in steps], axis=0),
    }


def _unpack_snapshots_extra(
    extra: Mapping[str, NDArray[Any]],
) -> dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    if "snapshot_steps" not in extra:
        return {}
    steps = extra["snapshot_steps"]
    snap_x = extra["snapshot_x"]
    snap_u = extra["snapshot_u"]
    out: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for idx, step_val in enumerate(steps):
        out[int(step_val)] = (
            np.asarray(snap_x[idx], dtype=np.float64).copy(),
            np.asarray(snap_u[idx], dtype=np.float64).copy(),
        )
    return out


def build_run_summary(
    cfg: ResolvedConfig,
    *,
    run_key: str,
    run_id: str,
    replicate_id: int,
    metrics: Mapping[str, NDArray[Any]] | pd.DataFrame,
    final_state: SwarmState,
    stats: RunStats,
    init_info: InitializationInfo | Mapping[str, Any] | None = None,
    x_traj: NDArray[np.float64] | None = None,
    u_traj: NDArray[np.float64] | None = None,
    pair_id: str | None = None,
    shared_stream_id: str | None = None,
    extra_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build flat run-level summary dictionary including steady-window metrics and classification."""
    win = evaluate_window(
        metrics,
        cfg.analysis,
        run_stats=stats,
        x_traj=x_traj,
        u_traj=u_traj,
        metric_stride=cfg.output.metric_stride,
    )
    end_scalars, _ = evaluate_frame(
        final_state, cfg.model, diag_radius=cfg.analysis.diagnostic_radius
    )

    if isinstance(init_info, InitializationInfo):
        init_dict = {
            "init_sphere_radius": float(init_info.init_sphere_radius),
            "init_density": float(init_info.init_density),
            "rejection_count": int(init_info.rejection_count),
            "K0": int(init_info.K0),
            "min_k_vis": int(init_info.min_k_vis),
        }
    elif isinstance(init_info, Mapping):
        init_dict = {
            "init_sphere_radius": float(init_info.get("init_sphere_radius", cfg.initialization.sphere_radius)),
            "init_density": float(init_info.get("init_density", float("nan"))),
            "rejection_count": int(init_info.get("rejection_count", 0)),
            "K0": int(init_info.get("K0", 1)),
            "min_k_vis": int(init_info.get("min_k_vis", 1)),
        }
    else:
        init_dict = {
            "init_sphere_radius": float(cfg.initialization.sphere_radius),
            "init_density": float(
                cfg.model.N / ((4.0 / 3.0) * math.pi * (cfg.initialization.sphere_radius ** 3))
            ),
            "rejection_count": 0,
            "K0": 1,
            "min_k_vis": 1,
        }

    summary: dict[str, Any] = {
        "run_key": str(run_key),
        "run_id": str(run_id),
        "replicate_id": int(replicate_id),
        "pair_id": pair_id if pair_id is not None else cfg.pair_id,
        "shared_stream_id": shared_stream_id,
        "master_seed": int(cfg.master_seed),
        "experiment_name": cfg.experiment.name,
        "experiment_kind": cfg.experiment.kind,
        "backend": cfg.backend.name,
        "storage_policy": cfg.output.storage_policy,
        "N": int(cfg.model.N),
        "radius_mode": cfg.model.radius_mode,
        "r_r": float(cfg.model.r_r),
        "r_o": float(cfg.model.r_o),
        "r_a": float(cfg.model.r_a),
        "delta_r_o": float(cfg.model.delta_r_o),
        "delta_r_a": float(cfg.model.delta_r_a),
        "alpha_deg": float(cfg.model.alpha_deg),
        "speed": float(cfg.model.speed),
        "dt": float(cfg.model.dt),
        "theta_rad_per_s": float(cfg.model.theta_rad_per_s),
        "sigma_rad": float(cfg.model.sigma_rad),
        "noise_sampler": cfg.model.noise_sampler,
        "steps": int(cfg.experiment.steps),
        "final_step": int(final_state.step),
        "total_coincidence_events": int(stats.total_coincidence_events),
        "P_end": float(end_scalars["P"]),
        "M_end": float(end_scalars["M"]),
        "M_raw_end": float(end_scalars["M_raw"]),
        "Rg_end": float(end_scalars["Rg"]),
        "K_end": int(end_scalars["K"]),
        "L_end": float(end_scalars["L"]),
        "rho_diag_mean_end": float(end_scalars["rho_diag_mean"]),
        "k_vis_mean_end": float(end_scalars["k_vis_mean"]),
        **init_dict,
        **win,
    }
    if extra_summary:
        for k, v in extra_summary.items():
            summary[str(k)] = v
    return summary


@dataclass(frozen=True)
class SingleRunResult:
    """Structured return object for `run_single`."""

    run_key: str
    run_id: str
    run_dir: Path
    skipped: bool
    summary: dict[str, Any]
    manifest: dict[str, Any]


def _run_numpy_chunked(
    cfg: ResolvedConfig,
    *,
    run_key: str,
    ckpt_mgr: CheckpointManager,
    state: SwarmState,
    rng: SwarmRNG,
    ring_buffer: RingBufferState | None,
    prior_metrics: Mapping[str, NDArray[Any]] | None,
    prior_snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]],
    dynamics_model: DynamicsModel | None,
    snapshot_steps: set[int],
    save_traj: bool,
    init_info_dict: dict[str, Any],
) -> tuple[
    SwarmState,
    RunStats,
    SwarmRNG,
    dict[str, NDArray[Any]],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]],
]:
    total_steps = int(cfg.experiment.steps)
    m_stride = int(cfg.output.metric_stride)
    c_stride = int(cfg.backend.checkpoint_stride)
    diag_r = float(cfg.analysis.diagnostic_radius)

    metric_rows: dict[str, list[Any]] = {
        "step": [],
        "P": [],
        "M": [],
        "M_raw": [],
        "Rg": [],
        "rho_diag_mean": [],
        "k_vis_mean": [],
        "K": [],
        "L": [],
    }
    if prior_metrics:
        for k, arr in prior_metrics.items():
            if k in metric_rows:
                metric_rows[k] = arr.tolist()

    def _append_frame_metric(st: SwarmState) -> None:
        sc, _ = evaluate_frame(st, cfg.model, diag_radius=diag_r)
        metric_rows["step"].append(int(st.step))
        metric_rows["P"].append(float(sc["P"]))
        metric_rows["M"].append(float(sc["M"]))
        metric_rows["M_raw"].append(float(sc["M_raw"]))
        metric_rows["Rg"].append(float(sc["Rg"]))
        metric_rows["rho_diag_mean"].append(float(sc["rho_diag_mean"]))
        metric_rows["k_vis_mean"].append(float(sc["k_vis_mean"]))
        metric_rows["K"].append(int(sc["K"]))
        metric_rows["L"].append(float(sc["L"]))

    if state.step == 0 and not metric_rows["step"]:
        _append_frame_metric(state)

    x_traj_parts: list[NDArray[np.float64]] = []
    u_traj_parts: list[NDArray[np.float64]] = []
    if save_traj and state.step == 0:
        x_traj_parts.append(state.x[None, :, :].copy())
        u_traj_parts.append(state.u[None, :, :].copy())

    snapshots = dict(prior_snapshots)
    if state.step in snapshot_steps and state.step not in snapshots:
        snapshots[state.step] = (state.x.copy(), state.u.copy())

    cur_state = state
    cur_rng = rng
    cur_rb = ring_buffer
    total_coinc = 0
    remaining = total_steps - cur_state.step

    if remaining == 0:
        # Already at target step (e.g. steps==0 or resumed at final step)
        if cur_rb is not None and cur_rb.turnover_count > 0 and cfg.analysis.steady_window_steps > cur_rb.lag_steps:
            t_win = cur_rb.turnover_sum / float(cur_rb.turnover_count)
            d_win = cur_rb.heading_drift_sum / float(cur_rb.turnover_count)
            t_valid = True
        else:
            t_win = float("nan")
            d_win = float("nan")
            t_valid = False
        stats = RunStats(
            steps_completed=total_steps,
            total_coincidence_events=0,
            turnover_win=t_win,
            heading_drift_win=d_win,
            turnover_valid=t_valid,
            turnover_count=0 if cur_rb is None else cur_rb.turnover_count,
            effective_knn=0 if cur_rb is None else cur_rb.effective_knn,
        )
        metrics_out = {
            k: np.asarray(v, dtype=np.int64 if k in {"step", "K"} else np.float64)
            for k, v in metric_rows.items()
        }
        x_traj = np.concatenate(x_traj_parts, axis=0) if (save_traj and x_traj_parts) else None
        u_traj = np.concatenate(u_traj_parts, axis=0) if (save_traj and u_traj_parts) else None
        return cur_state, stats, cur_rng, metrics_out, x_traj, u_traj, snapshots

    last_stats: RunStats | None = None
    while remaining > 0:
        chunk = min(c_stride, remaining)
        chunk_start = cur_state.step

        def _on_step(st: SwarmState, _diag: Any) -> None:
            if st.step == 0 and chunk_start == 0:
                return  # already recorded at step 0
            if (st.step % m_stride) == 0:
                _append_frame_metric(st)

        res = rollout_numpy(
            cur_state,
            cfg,
            steps=chunk,
            rng=cur_rng,
            dynamics_model=dynamics_model,
            save_trajectories=save_traj,
            snapshot_steps=snapshot_steps,
            metric_stride=m_stride,
            ring_buffer=cur_rb,
            total_target_step=total_steps,
            on_step=_on_step,
        )
        cur_state = res.final_state
        assert res.rng is not None
        cur_rng = res.rng
        cur_rb = res.ring_buffer
        last_stats = res.stats
        total_coinc += res.stats.total_coincidence_events
        snapshots.update(res.snapshots)

        if save_traj and res.x_traj is not None and res.u_traj is not None:
            if not x_traj_parts:
                x_traj_parts.append(res.x_traj)
                u_traj_parts.append(res.u_traj)
            else:
                x_traj_parts.append(res.x_traj[1:])
                u_traj_parts.append(res.u_traj[1:])

        remaining = total_steps - cur_state.step
        if remaining > 0:
            metrics_ckpt = {
                k: np.asarray(v, dtype=np.int64 if k in {"step", "K"} else np.float64)
                for k, v in metric_rows.items()
            }
            extra_arrs = {
                **_pack_snapshots_extra(snapshots),
                "init_sphere_radius": np.asarray(init_info_dict["init_sphere_radius"], dtype=np.float64),
                "init_density": np.asarray(init_info_dict["init_density"], dtype=np.float64),
                "rejection_count": np.asarray(init_info_dict["rejection_count"], dtype=np.int64),
                "K0": np.asarray(init_info_dict["K0"], dtype=np.int64),
                "min_k_vis": np.asarray(init_info_dict["min_k_vis"], dtype=np.int64),
            }
            if save_traj and x_traj_parts:
                extra_arrs["x_traj_part"] = np.concatenate(x_traj_parts, axis=0)
                extra_arrs["u_traj_part"] = np.concatenate(u_traj_parts, axis=0)
            ckpt_mgr.save_checkpoint(
                run_key,
                step=cur_state.step,
                x=cur_state.x,
                u=cur_state.u,
                speeds=cur_state.speeds,
                backend="numpy",
                rng_state=cur_rng,
                ring_buffer=cur_rb,
                metric_history=metrics_ckpt,
                extra_arrays=extra_arrs,
            )

    assert last_stats is not None
    final_stats = RunStats(
        steps_completed=total_steps,
        total_coincidence_events=total_coinc,
        turnover_win=last_stats.turnover_win,
        heading_drift_win=last_stats.heading_drift_win,
        turnover_valid=last_stats.turnover_valid,
        turnover_count=last_stats.turnover_count,
        effective_knn=last_stats.effective_knn,
    )
    metrics_out = {
        k: np.asarray(v, dtype=np.int64 if k in {"step", "K"} else np.float64)
        for k, v in metric_rows.items()
    }
    x_traj = np.concatenate(x_traj_parts, axis=0) if (save_traj and x_traj_parts) else None
    u_traj = np.concatenate(u_traj_parts, axis=0) if (save_traj and u_traj_parts) else None
    return cur_state, final_stats, cur_rng, metrics_out, x_traj, u_traj, snapshots


def run_single(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
    *,
    replicate_id: int = 0,
    extra_key: Any = None,
    initial_state: SwarmState | None = None,
    init_info: InitializationInfo | None = None,
    pair_id: str | None = None,
    shared_stream_id: str | None = None,
    dynamics_model: DynamicsModel | None = None,
    extra_summary: Mapping[str, Any] | None = None,
) -> SingleRunResult:
    """Execute a single simulation run using NumPy or JAX backend with atomic checkpointing."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    ckpt_mgr = CheckpointManager(root)
    storage = StorageManager(root)
    manifest_builder = ManifestBuilder()

    run_key = compute_run_key(
        cfg,
        replicate_id=replicate_id,
        extra_key=extra_key,
        source_snapshot_sha256=manifest_builder.source_snapshot_sha256,
        root=manifest_builder.root,
    )
    run_id = (
        cfg.run_id
        if cfg.run_id is not None
        else f"{cfg.experiment.name}_{run_key[:12]}"
    )

    status = ckpt_mgr.claim_or_skip(run_key)
    if status == "skip":
        rdir = ckpt_mgr.run_dir(run_key)
        import json

        manifest = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
        return SingleRunResult(
            run_key=run_key,
            run_id=str(manifest.get("run_id", run_id)),
            run_dir=rdir,
            skipped=True,
            summary=summary,
            manifest=manifest,
        )

    try:
        total_steps = int(cfg.experiment.steps)
        snapshot_steps = set(
            default_snapshot_steps(total_steps, cfg.output.snapshot_interval_steps)
        )
        save_traj = cfg.output.storage_policy == "representative_full"

        ckpt_data: CheckpointData | None = None
        if status == "resume":
            ckpt_data = ckpt_mgr.load_checkpoint(run_key)

        if ckpt_data is not None:
            cur_state = SwarmState(
                x=ckpt_data.x,
                u=ckpt_data.u,
                step=ckpt_data.step,
                speeds=ckpt_data.speeds,
            )
            prior_metrics = ckpt_data.metric_history
            snapshots = _unpack_snapshots_extra(ckpt_data.extra)
            if "init_sphere_radius" in ckpt_data.extra:
                init_info_dict = {
                    "init_sphere_radius": float(ckpt_data.extra["init_sphere_radius"].item()),
                    "init_density": float(ckpt_data.extra["init_density"].item()),
                    "rejection_count": int(ckpt_data.extra["rejection_count"].item()),
                    "K0": int(ckpt_data.extra["K0"].item()),
                    "min_k_vis": int(ckpt_data.extra["min_k_vis"].item()),
                }
            else:
                init_info_dict = {
                    "init_sphere_radius": float(cfg.initialization.sphere_radius),
                    "init_density": float(
                        cfg.model.N / ((4.0 / 3.0) * math.pi * (cfg.initialization.sphere_radius ** 3))
                    ),
                    "rejection_count": 0,
                    "K0": 1,
                    "min_k_vis": 1,
                }
            prior_rb = ckpt_data.ring_buffer
        else:
            if initial_state is not None:
                cur_state = initial_state.copy()
                cur_state.step = 0
                if init_info is not None:
                    init_info_dict = {
                        "init_sphere_radius": float(init_info.init_sphere_radius),
                        "init_density": float(init_info.init_density),
                        "rejection_count": int(init_info.rejection_count),
                        "K0": int(init_info.K0),
                        "min_k_vis": int(init_info.min_k_vis),
                    }
                else:
                    init_info_dict = {
                        "init_sphere_radius": float(cfg.initialization.sphere_radius),
                        "init_density": float(
                            cfg.model.N / ((4.0 / 3.0) * math.pi * (cfg.initialization.sphere_radius ** 3))
                        ),
                        "rejection_count": 0,
                        "K0": 1,
                        "min_k_vis": 1,
                    }
            else:
                init_rng_container = SwarmRNG(cfg.master_seed)
                cur_state, init_info_obj = initialize_swarm(
                    cfg.model, cfg.initialization, init_rng_container.init_rng
                )
                init_info_dict = {
                    "init_sphere_radius": float(init_info_obj.init_sphere_radius),
                    "init_density": float(init_info_obj.init_density),
                    "rejection_count": int(init_info_obj.rejection_count),
                    "K0": int(init_info_obj.K0),
                    "min_k_vis": int(init_info_obj.min_k_vis),
                }
            prior_metrics = None
            snapshots = {}
            prior_rb = None

        if cfg.backend.name == "numpy":
            if ckpt_data is not None and ckpt_data.rng is not None:
                rng = ckpt_data.rng
            else:
                rng = SwarmRNG(cfg.master_seed)
                # Advance init_rng identically if initialized fresh
                if initial_state is None and ckpt_data is None:
                    pass

            final_state, stats, final_rng, metrics_out, x_traj, u_traj, snapshots = _run_numpy_chunked(
                cfg,
                run_key=run_key,
                ckpt_mgr=ckpt_mgr,
                state=cur_state,
                rng=rng,
                ring_buffer=prior_rb,
                prior_metrics=prior_metrics,
                prior_snapshots=snapshots,
                dynamics_model=dynamics_model,
                snapshot_steps=snapshot_steps,
                save_traj=save_traj,
                init_info_dict=init_info_dict,
            )
            if ckpt_data is not None and save_traj and "x_traj_part" in ckpt_data.extra and x_traj is not None:
                x_prev = ckpt_data.extra["x_traj_part"]
                u_prev = ckpt_data.extra["u_traj_part"]
                x_traj = np.concatenate([x_prev, x_traj[1:]], axis=0)
                u_traj = np.concatenate([u_prev, u_traj[1:]], axis=0)
            rng_state_out: Any = final_rng
        else:
            if dynamics_model is not None:
                raise NotImplementedError(
                    "Custom Python DynamicsModel is only supported on the NumPy backend in v1.0.0"
                )
            from swarmscope.core.jax_backend import (
                derive_jax_keys,
                run_trajectory_jax,
                serialize_jax_key,
            )

            if ckpt_data is not None and ckpt_data.jax_key_data is not None:
                restored_keys = ckpt_data.restore_jax_keys()
                assert restored_keys is not None
                init_key, base_noise_key, ext_key = restored_keys
            else:
                init_key, base_noise_key, ext_key = derive_jax_keys(cfg.master_seed)

            remaining = total_steps - cur_state.step
            accumulated_metrics: dict[str, NDArray[Any]] = (
                {k: np.asarray(v) for k, v in prior_metrics.items()}
                if prior_metrics
                else {}
            )
            x_traj_acc: NDArray[np.float64] | None = (
                np.asarray(ckpt_data.extra["x_traj_part"], dtype=np.float64)
                if (ckpt_data is not None and save_traj and "x_traj_part" in ckpt_data.extra)
                else None
            )
            u_traj_acc: NDArray[np.float64] | None = (
                np.asarray(ckpt_data.extra["u_traj_part"], dtype=np.float64)
                if (ckpt_data is not None and save_traj and "u_traj_part" in ckpt_data.extra)
                else None
            )
            total_coinc_acc = (
                int(ckpt_data.extra["total_coinc"].item())
                if (ckpt_data is not None and "total_coinc" in ckpt_data.extra)
                else 0
            )
            cur_rb = prior_rb
            c_stride = int(cfg.backend.checkpoint_stride)
            last_jx_stats: RunStats | None = None

            if remaining == 0:
                if not accumulated_metrics:
                    sc0, _ = evaluate_frame(
                        cur_state, cfg.model, diag_radius=cfg.analysis.diagnostic_radius
                    )
                    accumulated_metrics = {
                        "step": np.asarray([cur_state.step], dtype=np.int64),
                        "P": np.asarray([float(sc0["P"])], dtype=np.float64),
                        "M": np.asarray([float(sc0["M"])], dtype=np.float64),
                        "M_raw": np.asarray([float(sc0["M_raw"])], dtype=np.float64),
                        "Rg": np.asarray([float(sc0["Rg"])], dtype=np.float64),
                        "rho_diag_mean": np.asarray([float(sc0["rho_diag_mean"])], dtype=np.float64),
                        "k_vis_mean": np.asarray([float(sc0["k_vis_mean"])], dtype=np.float64),
                        "K": np.asarray([int(sc0["K"])], dtype=np.int64),
                        "L": np.asarray([float(sc0["L"])], dtype=np.float64),
                    }
                if cur_state.step in snapshot_steps and cur_state.step not in snapshots:
                    snapshots[cur_state.step] = (cur_state.x.copy(), cur_state.u.copy())
                if save_traj and x_traj_acc is None:
                    x_traj_acc = cur_state.x[None, :, :].copy()
                    u_traj_acc = cur_state.u[None, :, :].copy()
            else:
                while remaining > 0:
                    c_steps = min(c_stride, remaining)
                    jx_res = run_trajectory_jax(
                        cur_state,
                        cfg,
                        base_noise_key=base_noise_key,
                        steps=c_steps,
                        save_trajectories=save_traj,
                        snapshot_steps=snapshot_steps,
                        checkpoint_stride=c_steps,
                        ring_buffer=cur_rb,
                        total_target_step=total_steps,
                    )
                    cur_state = jx_res.final_state
                    cur_rb = jx_res.ring_buffer
                    last_jx_stats = jx_res.stats
                    total_coinc_acc += int(jx_res.stats.total_coincidence_events)
                    accumulated_metrics = _merge_metric_dicts(accumulated_metrics, jx_res.metrics)
                    snapshots.update(jx_res.snapshots)

                    if save_traj and jx_res.x_traj is not None and jx_res.u_traj is not None:
                        if x_traj_acc is None:
                            x_traj_acc = jx_res.x_traj
                            u_traj_acc = jx_res.u_traj
                        else:
                            x_traj_acc = np.concatenate([x_traj_acc, jx_res.x_traj[1:]], axis=0)
                            u_traj_acc = np.concatenate([u_traj_acc, jx_res.u_traj[1:]], axis=0)

                    remaining = total_steps - cur_state.step
                    if remaining > 0:
                        extra_arrs = {
                            **_pack_snapshots_extra(snapshots),
                            "total_coinc": np.asarray(total_coinc_acc, dtype=np.int64),
                            "init_sphere_radius": np.asarray(
                                init_info_dict["init_sphere_radius"], dtype=np.float64
                            ),
                            "init_density": np.asarray(
                                init_info_dict["init_density"], dtype=np.float64
                            ),
                            "rejection_count": np.asarray(
                                init_info_dict["rejection_count"], dtype=np.int64
                            ),
                            "K0": np.asarray(init_info_dict["K0"], dtype=np.int64),
                            "min_k_vis": np.asarray(init_info_dict["min_k_vis"], dtype=np.int64),
                        }
                        if save_traj and x_traj_acc is not None and u_traj_acc is not None:
                            extra_arrs["x_traj_part"] = x_traj_acc
                            extra_arrs["u_traj_part"] = u_traj_acc
                        ckpt_mgr.save_checkpoint(
                            run_key,
                            step=cur_state.step,
                            x=cur_state.x,
                            u=cur_state.u,
                            speeds=cur_state.speeds,
                            backend="jax",
                            rng_state=(
                                serialize_jax_key(init_key),
                                serialize_jax_key(base_noise_key),
                                serialize_jax_key(ext_key),
                            ),
                            ring_buffer=cur_rb,
                            metric_history=accumulated_metrics,
                            extra_arrays=extra_arrs,
                        )

            final_state = cur_state
            if last_jx_stats is not None:
                stats = RunStats(
                    steps_completed=total_steps,
                    total_coincidence_events=total_coinc_acc,
                    turnover_win=last_jx_stats.turnover_win,
                    heading_drift_win=last_jx_stats.heading_drift_win,
                    turnover_valid=last_jx_stats.turnover_valid,
                    turnover_count=last_jx_stats.turnover_count,
                    effective_knn=last_jx_stats.effective_knn,
                )
            else:
                if (
                    cur_rb is not None
                    and cur_rb.turnover_count > 0
                    and cfg.analysis.steady_window_steps > cur_rb.lag_steps
                ):
                    t_win = cur_rb.turnover_sum / float(cur_rb.turnover_count)
                    d_win = cur_rb.heading_drift_sum / float(cur_rb.turnover_count)
                    t_valid = True
                else:
                    t_win = float("nan")
                    d_win = float("nan")
                    t_valid = False
                stats = RunStats(
                    steps_completed=total_steps,
                    total_coincidence_events=total_coinc_acc,
                    turnover_win=t_win,
                    heading_drift_win=d_win,
                    turnover_valid=t_valid,
                    turnover_count=0 if cur_rb is None else cur_rb.turnover_count,
                    effective_knn=0 if cur_rb is None else cur_rb.effective_knn,
                )
            metrics_out = accumulated_metrics
            x_traj = x_traj_acc
            u_traj = u_traj_acc
            rng_state_out = (
                serialize_jax_key(init_key),
                serialize_jax_key(base_noise_key),
                serialize_jax_key(ext_key),
            )

        manifest = manifest_builder.build(
            cfg,
            run_id=run_id,
            run_key=run_key,
            replicate_id=replicate_id,
            pair_id=pair_id,
            shared_stream_id=shared_stream_id,
            extra_key=extra_key,
            init_info=init_info_dict,
            extra=dict(extra_key) if isinstance(extra_key, Mapping) else None,
        )
        summary = build_run_summary(
            cfg,
            run_key=run_key,
            run_id=run_id,
            replicate_id=replicate_id,
            metrics=metrics_out,
            final_state=final_state,
            stats=stats,
            init_info=init_info_dict,
            x_traj=x_traj,
            u_traj=u_traj,
            pair_id=pair_id,
            shared_stream_id=shared_stream_id,
            extra_summary=extra_summary,
        )
        run_dir = storage.write_run(
            run_key=run_key,
            run_id=run_id,
            manifest=manifest,
            storage_policy=cfg.output.storage_policy,
            metrics=metrics_out,
            summary=summary,
            final_x=final_state.x,
            final_u=final_state.u,
            speeds=final_state.speeds,
            final_step=final_state.step,
            x_traj=x_traj,
            u_traj=u_traj,
            snapshots=snapshots,
            rng_state=rng_state_out,
            compress_npz=cfg.output.compress_npz,
        )
        return SingleRunResult(
            run_key=run_key,
            run_id=run_id,
            run_dir=run_dir,
            skipped=False,
            summary=summary,
            manifest=manifest,
        )
    finally:
        ckpt_mgr.release_lock(run_key)


def run_fig3_pilot(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run Fig. 3 initialization density pilot across candidate_radii and probe points.

    Explicitly catches InitializationError and logs failed rows (init_failed=True,
    rejection_count=max_attempts, K0=NaN) without crashing.
    """
    root = Path(cfg.output_dir if output_root is None else output_root)
    extra = cfg.experiment.extra
    raw_radii = extra.get("candidate_radii", cfg.initialization.candidate_radii)
    if not raw_radii:
        raw_radii = [2.5, 3.0, 5.0]
    candidate_radii = [float(r) for r in raw_radii]

    raw_points = extra.get(
        "probe_points",
        [[0.0, 0.0], [2.0, 11.0], [8.0, 7.0], [12.0, 3.0]],
    )
    probe_points = [(float(p[0]), float(p[1])) for p in raw_points]
    num_seeds = int(cfg.experiment.num_seeds)

    rows: list[dict[str, Any]] = []
    for radius in candidate_radii:
        for dro, dra in probe_points:
            for seed_idx in range(num_seeds):
                seed = int(cfg.master_seed) + seed_idx
                sub_cfg = clone_config_with_updates(
                    cfg,
                    model_updates={"delta_r_o": dro, "delta_r_a": dra},
                    init_updates={"sphere_radius": radius},
                    master_seed=seed,
                    output_dir=str(root),
                )
                init_rng = SwarmRNG(seed).init_rng
                try:
                    init_state, init_info = initialize_swarm(
                        sub_cfg.model, sub_cfg.initialization, init_rng
                    )
                except InitializationError as exc:
                    rows.append(
                        {
                            "candidate_radius": float(radius),
                            "init_density": float(
                                sub_cfg.model.N / ((4.0 / 3.0) * math.pi * (radius ** 3))
                            ),
                            "delta_r_o": float(dro),
                            "delta_r_a": float(dra),
                            "seed_idx": int(seed_idx),
                            "master_seed": int(seed),
                            "init_failed": True,
                            "error_message": str(exc),
                            "rejection_count": int(sub_cfg.initialization.max_attempts),
                            "K0": float("nan"),
                            "min_k_vis": 0,
                            "run_key": None,
                            "run_id": None,
                            "P_win": float("nan"),
                            "M_win": float("nan"),
                            "Rg_win": float("nan"),
                            "K_final": float("nan"),
                            "L_win": float("nan"),
                            "state_label": "init_failed",
                            "is_fragmented": False,
                            "is_stable": False,
                        }
                    )
                    continue

                res = run_single(
                    sub_cfg,
                    output_root=root,
                    replicate_id=seed_idx,
                    extra_key={
                        "pilot_radius": float(radius),
                        "delta_r_o": float(dro),
                        "delta_r_a": float(dra),
                    },
                    initial_state=init_state,
                    init_info=init_info,
                )
                s = res.summary
                rows.append(
                    {
                        "candidate_radius": float(radius),
                        "init_density": float(init_info.init_density),
                        "delta_r_o": float(dro),
                        "delta_r_a": float(dra),
                        "seed_idx": int(seed_idx),
                        "master_seed": int(seed),
                        "init_failed": False,
                        "error_message": "",
                        "rejection_count": int(init_info.rejection_count),
                        "K0": float(init_info.K0),
                        "min_k_vis": int(init_info.min_k_vis),
                        "run_key": res.run_key,
                        "run_id": res.run_id,
                        "P_win": float(s.get("P_win", float("nan"))),
                        "M_win": float(s.get("M_win", float("nan"))),
                        "Rg_win": float(s.get("Rg_win", float("nan"))),
                        "K_final": float(s.get("K_final", float("nan"))),
                        "L_win": float(s.get("L_win", float("nan"))),
                        "state_label": str(s.get("state_label", "unknown")),
                        "is_fragmented": bool(s.get("is_fragmented", False)),
                        "is_stable": bool(s.get("is_stable", False)),
                    }
                )

    df = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "pilot_summary.csv"
    parquet_path = root / "pilot_summary.parquet"
    json_path = root / "pilot_summary.json"

    tmp_csv = root / f".pilot_summary.csv.tmp.{os.getpid()}"
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, csv_path)

    tmp_pq = root / f".pilot_summary.parquet.tmp.{os.getpid()}"
    df.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, parquet_path)

    per_radius: list[dict[str, Any]] = []
    for radius in candidate_radii:
        sub = df[df["candidate_radius"] == float(radius)]
        n_tot = int(len(sub))
        n_fail = int(sub["init_failed"].sum())
        ok = sub[~sub["init_failed"]]
        per_radius.append(
            {
                "candidate_radius": float(radius),
                "init_density": float(cfg.model.N / ((4.0 / 3.0) * math.pi * (radius ** 3))),
                "total_trials": n_tot,
                "init_failed_count": n_fail,
                "init_success_count": int(n_tot - n_fail),
                "mean_rejection_count": float(sub["rejection_count"].mean()) if n_tot else float("nan"),
                "max_rejection_count": int(sub["rejection_count"].max()) if n_tot else 0,
                "mean_K0_valid": float(ok["K0"].mean()) if len(ok) else float("nan"),
            }
        )

    valid_radii = [r for r in per_radius if r["init_failed_count"] == 0]
    recommended_radius = (
        float(min(valid_radii, key=lambda r: (r["mean_rejection_count"], r["candidate_radius"]))["candidate_radius"])
        if valid_radii
        else None
    )

    payload = {
        "experiment": cfg.experiment.name,
        "recommended_radius": recommended_radius,
        "per_radius_summary": per_radius,
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }
    import json

    tmp_json = root / f".pilot_summary.json.tmp.{os.getpid()}"
    tmp_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, json_path)

    return {
        "experiment": cfg.experiment.name,
        "output_root": str(root),
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "json_path": str(json_path),
        "recommended_radius": recommended_radius,
        "per_radius_summary": per_radius,
        "summary_df": df,
        "total_trials": len(rows),
        "init_failed_count": int(df["init_failed"].sum()) if len(df) else 0,
    }
