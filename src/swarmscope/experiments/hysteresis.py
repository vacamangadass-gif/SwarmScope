"""Fig. 4 bidirectional hysteresis sweep with segment state/RNG inheritance and checkpointing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.config import ResolvedConfig
from swarmscope.core.init import InitializationInfo, initialize_swarm
from swarmscope.core.integrator import RingBufferState, rollout_numpy
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import RunStats, SwarmState
from swarmscope.experiments.checkpoint import CheckpointManager
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key
from swarmscope.experiments.runner import (
    _merge_metric_dicts,
    _pack_snapshots_extra,
    _unpack_snapshots_extra,
    build_run_summary,
    clone_config_with_updates,
)
from swarmscope.experiments.storage import (
    StorageManager,
    _atomic_write_csv,
    _atomic_write_parquet,
    load_completed_runs,
)
from swarmscope.metrics.evaluator import evaluate_frame


def build_hysteresis_schedule(
    r_o_min: float = 1.00,
    r_o_max: float = 4.00,
    r_o_step: float = 0.25,
) -> list[dict[str, Any]]:
    """Build bidirectional Fig. 4 schedule: increasing [1..4] + decreasing [3.75..1] (25 segments)."""
    if r_o_step <= 0.0:
        raise ValueError(f"r_o_step must be > 0, got {r_o_step}")
    n_inc = int(round((r_o_max - r_o_min) / r_o_step)) + 1
    inc_vals = [round(r_o_min + i * r_o_step, 10) for i in range(n_inc)]
    if abs(inc_vals[-1] - r_o_max) > 1.0e-6:
        raise ValueError(
            f"(r_o_max - r_o_min)={r_o_max - r_o_min} is not an integer multiple of r_o_step={r_o_step}"
        )
    inc_vals[-1] = round(r_o_max, 10)
    dec_vals = [round(r_o_max - i * r_o_step, 10) for i in range(1, n_inc)]
    dec_vals[-1] = round(r_o_min, 10)

    schedule: list[dict[str, Any]] = []
    idx = 0
    for j, r_o_val in enumerate(inc_vals):
        schedule.append(
            {
                "segment_idx": idx,
                "branch": "increasing",
                "r_o": float(r_o_val),
                "is_turnaround": (j == len(inc_vals) - 1),
            }
        )
        idx += 1
    for r_o_val in dec_vals:
        schedule.append(
            {
                "segment_idx": idx,
                "branch": "decreasing",
                "r_o": float(r_o_val),
                "is_turnaround": False,
            }
        )
        idx += 1
    return schedule


@dataclass
class _HysteresisPathState:
    path_id: int
    master_seed: int
    run_key: str
    run_id: str
    pair_id: str | None
    cfg: ResolvedConfig
    state: SwarmState
    init_info: dict[str, Any]
    next_seg_idx: int
    numpy_rng: SwarmRNG | None = None
    jax_keys: tuple[Any, Any, Any] | None = None
    ring_buffer: RingBufferState | None = None
    metrics: dict[str, NDArray[Any]] = field(default_factory=dict)
    snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = field(default_factory=dict)
    segment_rows: list[dict[str, Any]] = field(default_factory=list)
    total_coinc: int = 0


def _compute_segment_row(
    *,
    path_id: int,
    master_seed: int,
    run_key: str,
    run_id: str,
    seg: dict[str, Any],
    step_start: int,
    step_end: int,
    seg_metrics: dict[str, NDArray[Any]],
    steady_tail_steps: int,
    frag_thresh: float,
) -> dict[str, Any]:
    steps_arr = np.asarray(seg_metrics["step"], dtype=np.int64)
    tail_start = max(step_start, step_end - int(steady_tail_steps))
    tail_mask = steps_arr >= tail_start
    if not np.any(tail_mask):
        tail_mask = np.ones(steps_arr.shape[0], dtype=bool)

    p_arr = np.asarray(seg_metrics["P"], dtype=np.float64)
    m_arr = np.asarray(seg_metrics["M"], dtype=np.float64)
    mr_arr = np.asarray(seg_metrics["M_raw"], dtype=np.float64)
    rg_arr = np.asarray(seg_metrics["Rg"], dtype=np.float64)
    k_arr = np.asarray(seg_metrics["K"], dtype=np.int64)
    l_arr = np.asarray(seg_metrics["L"], dtype=np.float64)

    k_gt1_frac_tail = float(np.mean(k_arr[tail_mask] > 1))
    return {
        "path_id": int(path_id),
        "master_seed": int(master_seed),
        "run_key": str(run_key),
        "run_id": str(run_id),
        "branch": str(seg["branch"]),
        "segment_idx": int(seg["segment_idx"]),
        "r_o": float(seg["r_o"]),
        "is_turnaround": bool(seg["is_turnaround"]),
        "step_start": int(step_start),
        "step_end": int(step_end),
        "P_end": float(p_arr[-1]),
        "M_end": float(m_arr[-1]),
        "M_raw_end": float(mr_arr[-1]),
        "Rg_end": float(rg_arr[-1]),
        "K_end": int(k_arr[-1]),
        "L_end": float(l_arr[-1]),
        "P_tail": float(np.mean(p_arr[tail_mask])),
        "M_tail": float(np.mean(m_arr[tail_mask])),
        "M_raw_tail": float(np.mean(mr_arr[tail_mask])),
        "Rg_tail": float(np.mean(rg_arr[tail_mask])),
        "K_gt1_frac_tail": k_gt1_frac_tail,
        "L_tail": float(np.mean(l_arr[tail_mask])),
        "is_fragmented_tail": bool(k_gt1_frac_tail > frag_thresh),
    }


def _save_hysteresis_checkpoint(
    ckpt_mgr: CheckpointManager,
    ps: _HysteresisPathState,
    seg: dict[str, Any],
    backend: str,
) -> None:
    seg_bytes = np.frombuffer(
        json.dumps(ps.segment_rows, sort_keys=True).encode("utf-8"), dtype=np.uint8
    ).copy()
    extra_arrs = {
        **_pack_snapshots_extra(ps.snapshots),
        "segment_rows_json_bytes": seg_bytes,
        "total_coinc": np.asarray(ps.total_coinc, dtype=np.int64),
        "init_sphere_radius": np.asarray(ps.init_info["init_sphere_radius"], dtype=np.float64),
        "init_density": np.asarray(ps.init_info["init_density"], dtype=np.float64),
        "rejection_count": np.asarray(ps.init_info["rejection_count"], dtype=np.int64),
        "K0": np.asarray(ps.init_info["K0"], dtype=np.int64),
        "min_k_vis": np.asarray(ps.init_info["min_k_vis"], dtype=np.int64),
    }
    if backend == "numpy":
        rng_state: Any = ps.numpy_rng
    elif ps.jax_keys is not None:
        from swarmscope.core.jax_backend import serialize_jax_key

        rng_state = (
            serialize_jax_key(ps.jax_keys[0]),
            serialize_jax_key(ps.jax_keys[1]),
            serialize_jax_key(ps.jax_keys[2]),
        )
    else:
        rng_state = None
    ckpt_mgr.save_checkpoint(
        ps.run_key,
        step=ps.state.step,
        x=ps.state.x,
        u=ps.state.u,
        speeds=ps.state.speeds,
        backend=backend,
        rng_state=rng_state,
        ring_buffer=ps.ring_buffer,
        hysteresis_branch=str(seg["branch"]),
        hysteresis_index=int(seg["segment_idx"]),
        metric_history=ps.metrics,
        extra_arrays=extra_arrs,
    )


def run_hysteresis_sweep(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
    *,
    steps_per_segment_override: int | None = None,
    extra_key_prefix: dict[str, Any] | None = None,
    pair_id_prefix: str | None = None,
    experiment_name_override: str | None = None,
) -> dict[str, Any]:
    """Run Fig. 4 bidirectional hysteresis sweep across `num_paths` paths."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    extra = cfg.experiment.extra
    r_o_min = float(extra.get("r_o_min", 1.00))
    r_o_max = float(extra.get("r_o_max", 4.00))
    r_o_step = float(extra.get("r_o_step", 0.25))
    steps_per_seg = int(
        extra.get("steps_per_segment", 2000)
        if steps_per_segment_override is None
        else steps_per_segment_override
    )
    num_paths = int(extra.get("num_paths", cfg.experiment.num_seeds))
    steady_tail_steps = int(extra.get("steady_tail_steps", 500))
    exp_name = cfg.experiment.name if experiment_name_override is None else str(experiment_name_override)

    schedule = build_hysteresis_schedule(r_o_min=r_o_min, r_o_max=r_o_max, r_o_step=r_o_step)
    n_segments = len(schedule)
    total_steps = n_segments * steps_per_seg

    ckpt_mgr = CheckpointManager(root)
    storage = StorageManager(root)
    manifest_builder = ManifestBuilder()
    src_hash = manifest_builder.source_snapshot_sha256

    active_paths: list[_HysteresisPathState] = []
    run_keys_all: list[str] = []
    skipped_count = 0

    try:
        for p_idx in range(num_paths):
            seed = int(cfg.master_seed) + p_idx
            pair_id_val = f"{pair_id_prefix}_{p_idx}" if pair_id_prefix else cfg.pair_id
            exp_updates: dict[str, Any] = {
                "steps": total_steps,
                "steps_per_segment": steps_per_seg,
            }
            if experiment_name_override is not None:
                exp_updates["name"] = exp_name

            path_cfg = clone_config_with_updates(
                cfg,
                model_updates={
                    "radius_mode": "fixed_outer_radius",
                    "r_r": cfg.model.r_r,
                    "r_o": schedule[0]["r_o"],
                    "r_a": cfg.model.r_a,
                    "delta_r_o": None,
                    "delta_r_a": None,
                },
                experiment_updates=exp_updates,
                master_seed=seed,
                pair_id=pair_id_val,
                output_dir=str(root),
            )
            extra_key = {
                "hysteresis": True,
                "path_id": p_idx,
                "r_o_min": r_o_min,
                "r_o_max": r_o_max,
                "r_o_step": r_o_step,
                "steps_per_segment": steps_per_seg,
                **(extra_key_prefix or {}),
            }
            rk = compute_run_key(
                path_cfg,
                replicate_id=p_idx,
                extra_key=extra_key,
                source_snapshot_sha256=src_hash,
                root=manifest_builder.root,
            )
            run_keys_all.append(rk)
            rid = f"{exp_name}_path{p_idx:02d}_{rk[:10]}"

            status = ckpt_mgr.claim_or_skip(rk)
            if status == "skip":
                skipped_count += 1
                continue

            if status == "resume":
                ckpt = ckpt_mgr.load_checkpoint(rk)
                cur_state = SwarmState(
                    x=ckpt.x, u=ckpt.u, step=ckpt.step, speeds=ckpt.speeds
                )
                next_seg = 0 if ckpt.hysteresis_index is None else int(ckpt.hysteresis_index) + 1
                seg_rows: list[dict[str, Any]] = []
                if "segment_rows_json_bytes" in ckpt.extra:
                    seg_rows = json.loads(
                        bytes(ckpt.extra["segment_rows_json_bytes"].tobytes()).decode("utf-8")
                    )
                init_info_dict = {
                    "init_sphere_radius": float(ckpt.extra["init_sphere_radius"].item())
                    if "init_sphere_radius" in ckpt.extra
                    else float(path_cfg.initialization.sphere_radius),
                    "init_density": float(ckpt.extra["init_density"].item())
                    if "init_density" in ckpt.extra
                    else float(path_cfg.model.N / ((4.0 / 3.0) * math.pi * (path_cfg.initialization.sphere_radius ** 3))),
                    "rejection_count": int(ckpt.extra["rejection_count"].item())
                    if "rejection_count" in ckpt.extra
                    else 0,
                    "K0": int(ckpt.extra["K0"].item()) if "K0" in ckpt.extra else 1,
                    "min_k_vis": int(ckpt.extra["min_k_vis"].item()) if "min_k_vis" in ckpt.extra else 1,
                }
                total_coinc = int(ckpt.extra["total_coinc"].item()) if "total_coinc" in ckpt.extra else 0
                ps = _HysteresisPathState(
                    path_id=p_idx,
                    master_seed=seed,
                    run_key=rk,
                    run_id=rid,
                    pair_id=pair_id_val,
                    cfg=path_cfg,
                    state=cur_state,
                    init_info=init_info_dict,
                    next_seg_idx=next_seg,
                    numpy_rng=ckpt.rng if path_cfg.backend.name == "numpy" else None,
                    jax_keys=ckpt.restore_jax_keys() if path_cfg.backend.name == "jax" else None,
                    ring_buffer=ckpt.ring_buffer,
                    metrics=ckpt.metric_history or {},
                    snapshots=_unpack_snapshots_extra(ckpt.extra),
                    segment_rows=seg_rows,
                    total_coinc=total_coinc,
                )
            else:
                init_rng_obj = SwarmRNG(seed)
                init_state, init_info_obj = initialize_swarm(
                    path_cfg.model, path_cfg.initialization, init_rng_obj.init_rng
                )
                init_info_dict = {
                    "init_sphere_radius": float(init_info_obj.init_sphere_radius),
                    "init_density": float(init_info_obj.init_density),
                    "rejection_count": int(init_info_obj.rejection_count),
                    "K0": int(init_info_obj.K0),
                    "min_k_vis": int(init_info_obj.min_k_vis),
                }
                sc0, _ = evaluate_frame(
                    init_state, path_cfg.model, diag_radius=path_cfg.analysis.diagnostic_radius
                )
                metrics0 = {
                    "step": np.asarray([0], dtype=np.int64),
                    "P": np.asarray([float(sc0["P"])], dtype=np.float64),
                    "M": np.asarray([float(sc0["M"])], dtype=np.float64),
                    "M_raw": np.asarray([float(sc0["M_raw"])], dtype=np.float64),
                    "Rg": np.asarray([float(sc0["Rg"])], dtype=np.float64),
                    "rho_diag_mean": np.asarray([float(sc0["rho_diag_mean"])], dtype=np.float64),
                    "k_vis_mean": np.asarray([float(sc0["k_vis_mean"])], dtype=np.float64),
                    "K": np.asarray([int(sc0["K"])], dtype=np.int64),
                    "L": np.asarray([float(sc0["L"])], dtype=np.float64),
                }
                jax_keys_val = None
                if path_cfg.backend.name == "jax":
                    from swarmscope.core.jax_backend import derive_jax_keys

                    jax_keys_val = derive_jax_keys(seed)
                ps = _HysteresisPathState(
                    path_id=p_idx,
                    master_seed=seed,
                    run_key=rk,
                    run_id=rid,
                    pair_id=pair_id_val,
                    cfg=path_cfg,
                    state=init_state,
                    init_info=init_info_dict,
                    next_seg_idx=0,
                    numpy_rng=SwarmRNG(seed) if path_cfg.backend.name == "numpy" else None,
                    jax_keys=jax_keys_val,
                    ring_buffer=None,
                    metrics=metrics0,
                    snapshots={0: (init_state.x.copy(), init_state.u.copy())},
                    segment_rows=[],
                    total_coinc=0,
                )
            active_paths.append(ps)

        # Execute active paths segment by segment
        if active_paths:
            if cfg.backend.name == "numpy":
                for ps in active_paths:
                    while ps.next_seg_idx < n_segments:
                        seg = schedule[ps.next_seg_idx]
                        r_o_val = float(seg["r_o"])
                        seg_cfg = clone_config_with_updates(
                            ps.cfg,
                            model_updates={
                                "radius_mode": "fixed_outer_radius",
                                "r_r": ps.cfg.model.r_r,
                                "r_o": r_o_val,
                                "r_a": ps.cfg.model.r_a,
                                "delta_r_o": None,
                                "delta_r_a": None,
                            },
                        )
                        step_start = ps.state.step
                        step_end = step_start + steps_per_seg
                        m_stride = seg_cfg.output.metric_stride
                        seg_m: dict[str, list[Any]] = {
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

                        def _on_step(st: SwarmState, _diag: Any) -> None:
                            if st.step <= step_start:
                                return
                            if (st.step % m_stride) == 0 or st.step == step_end:
                                sc, _ = evaluate_frame(
                                    st, seg_cfg.model, diag_radius=seg_cfg.analysis.diagnostic_radius
                                )
                                seg_m["step"].append(int(st.step))
                                seg_m["P"].append(float(sc["P"]))
                                seg_m["M"].append(float(sc["M"]))
                                seg_m["M_raw"].append(float(sc["M_raw"]))
                                seg_m["Rg"].append(float(sc["Rg"]))
                                seg_m["rho_diag_mean"].append(float(sc["rho_diag_mean"]))
                                seg_m["k_vis_mean"].append(float(sc["k_vis_mean"]))
                                seg_m["K"].append(int(sc["K"]))
                                seg_m["L"].append(float(sc["L"]))

                        res = rollout_numpy(
                            ps.state,
                            seg_cfg,
                            steps=steps_per_seg,
                            rng=ps.numpy_rng,
                            ring_buffer=ps.ring_buffer,
                            total_target_step=total_steps,
                            on_step=_on_step,
                        )
                        ps.state = res.final_state
                        ps.numpy_rng = res.rng
                        ps.ring_buffer = res.ring_buffer
                        ps.total_coinc += res.stats.total_coincidence_events
                        ps.snapshots[step_end] = (ps.state.x.copy(), ps.state.u.copy())

                        seg_m_arr = {
                            k: np.asarray(v, dtype=np.int64 if k in {"step", "K"} else np.float64)
                            for k, v in seg_m.items()
                        }
                        ps.metrics = _merge_metric_dicts(ps.metrics, seg_m_arr)
                        row = _compute_segment_row(
                            path_id=ps.path_id,
                            master_seed=ps.master_seed,
                            run_key=ps.run_key,
                            run_id=ps.run_id,
                            seg=seg,
                            step_start=step_start,
                            step_end=step_end,
                            seg_metrics=seg_m_arr,
                            steady_tail_steps=steady_tail_steps,
                            frag_thresh=ps.cfg.analysis.fragmentation_threshold_frac,
                        )
                        ps.segment_rows.append(row)
                        ps.next_seg_idx += 1
                        if ps.next_seg_idx < n_segments:
                            _save_hysteresis_checkpoint(ckpt_mgr, ps, seg, "numpy")
            else:
                # JAX backend: group paths at matching next_seg_idx and vmap in batches
                import jax.numpy as jnp
                from swarmscope.core.jax_backend import derive_jax_keys, run_batch_jax

                batch_cap = int(cfg.backend.vmap_batch_size)
                while True:
                    by_seg: dict[int, list[_HysteresisPathState]] = defaultdict(list)
                    for ps in active_paths:
                        if ps.next_seg_idx < n_segments:
                            by_seg[ps.next_seg_idx].append(ps)
                    if not by_seg:
                        break
                    seg_idx = min(by_seg)
                    seg = schedule[seg_idx]
                    r_o_val = float(seg["r_o"])
                    r_r_val = float(cfg.model.r_r)
                    r_a_val = float(cfg.model.r_a)
                    dro_val = r_o_val - r_r_val
                    dra_val = r_a_val - r_o_val
                    seg_group = by_seg[seg_idx]

                    for b_start in range(0, len(seg_group), batch_cap):
                        batch = seg_group[b_start : b_start + batch_cap]
                        states_b = [ps.state for ps in batch]
                        step_start = states_b[0].step
                        step_end = step_start + steps_per_seg
                        noise_keys_b = jnp.stack(
                            [
                                ps.jax_keys[1] if ps.jax_keys is not None else derive_jax_keys(ps.master_seed)[1]
                                for ps in batch
                            ],
                            axis=0,
                        )
                        rbs_b = (
                            [ps.ring_buffer for ps in batch]
                            if all(ps.ring_buffer is not None for ps in batch)
                            else None
                        )
                        c_stride_seg = min(int(cfg.backend.checkpoint_stride), steps_per_seg)
                        jx_list = run_batch_jax(
                            states_b,
                            cfg,
                            base_noise_keys=noise_keys_b,
                            r_r=r_r_val,
                            r_o=r_o_val,
                            r_a=r_a_val,
                            delta_r_o=dro_val,
                            delta_r_a=dra_val,
                            start_step=step_start,
                            steps=steps_per_seg,
                            ring_buffers=rbs_b,  # type: ignore[arg-type]
                            total_target_step=total_steps,
                            checkpoint_stride=c_stride_seg,
                        )
                        for ps, jx_res in zip(batch, jx_list):
                            ps.state = jx_res.final_state
                            ps.ring_buffer = jx_res.ring_buffer
                            ps.total_coinc += jx_res.stats.total_coincidence_events
                            ps.snapshots[step_end] = (ps.state.x.copy(), ps.state.u.copy())
                            new_metrics = jx_res.metrics
                            if ps.metrics and "step" in ps.metrics and len(ps.metrics["step"]) > 0:
                                last_step = int(ps.metrics["step"][-1])
                                keep = np.asarray(new_metrics["step"], dtype=np.int64) > last_step
                                new_metrics_filtered = {
                                    k: np.asarray(v)[keep] for k, v in new_metrics.items()
                                }
                            else:
                                new_metrics_filtered = new_metrics
                            ps.metrics = _merge_metric_dicts(ps.metrics, new_metrics_filtered)
                            row = _compute_segment_row(
                                path_id=ps.path_id,
                                master_seed=ps.master_seed,
                                run_key=ps.run_key,
                                run_id=ps.run_id,
                                seg=seg,
                                step_start=step_start,
                                step_end=step_end,
                                seg_metrics=jx_res.metrics,
                                steady_tail_steps=steady_tail_steps,
                                frag_thresh=ps.cfg.analysis.fragmentation_threshold_frac,
                            )
                            ps.segment_rows.append(row)
                            ps.next_seg_idx += 1
                            if ps.next_seg_idx < n_segments:
                                _save_hysteresis_checkpoint(ckpt_mgr, ps, seg, "jax")

            # Commit completed runs for all active paths
            for ps in active_paths:
                rb = ps.ring_buffer
                if rb is not None and rb.turnover_count > 0 and ps.cfg.analysis.steady_window_steps > rb.lag_steps:
                    t_win = rb.turnover_sum / float(rb.turnover_count)
                    d_win = rb.heading_drift_sum / float(rb.turnover_count)
                    t_valid = True
                else:
                    t_win = float("nan")
                    d_win = float("nan")
                    t_valid = False
                stats = RunStats(
                    steps_completed=total_steps,
                    total_coincidence_events=ps.total_coinc,
                    turnover_win=t_win,
                    heading_drift_win=d_win,
                    turnover_valid=t_valid,
                    turnover_count=0 if rb is None else rb.turnover_count,
                    effective_knn=0 if rb is None else rb.effective_knn,
                )
                if ps.cfg.backend.name == "numpy":
                    rng_out: Any = ps.numpy_rng
                elif ps.jax_keys is not None:
                    from swarmscope.core.jax_backend import serialize_jax_key

                    rng_out = (
                        serialize_jax_key(ps.jax_keys[0]),
                        serialize_jax_key(ps.jax_keys[1]),
                        serialize_jax_key(ps.jax_keys[2]),
                    )
                else:
                    rng_out = None
                manifest = manifest_builder.build(
                    ps.cfg,
                    run_id=ps.run_id,
                    run_key=ps.run_key,
                    replicate_id=ps.path_id,
                    pair_id=ps.pair_id,
                    extra_key={
                        "hysteresis": True,
                        "path_id": ps.path_id,
                        "steps_per_segment": steps_per_seg,
                        **(extra_key_prefix or {}),
                    },
                    init_info=ps.init_info,
                )
                summary = build_run_summary(
                    ps.cfg,
                    run_key=ps.run_key,
                    run_id=ps.run_id,
                    replicate_id=ps.path_id,
                    metrics=ps.metrics,
                    final_state=ps.state,
                    stats=stats,
                    init_info=ps.init_info,
                    pair_id=ps.pair_id,
                )
                seg_df = pd.DataFrame(ps.segment_rows)
                storage.write_run(
                    run_key=ps.run_key,
                    run_id=ps.run_id,
                    manifest=manifest,
                    storage_policy="sweep_compact",
                    metrics=ps.metrics,
                    summary=summary,
                    final_x=ps.state.x,
                    final_u=ps.state.u,
                    speeds=ps.state.speeds,
                    final_step=ps.state.step,
                    snapshots=ps.snapshots,
                    rng_state=rng_out,
                    segment_summaries=seg_df,
                    compress_npz=ps.cfg.output.compress_npz,
                )
    finally:
        ckpt_mgr.release_all_locks()

    loaded = load_completed_runs(root, experiment_name=exp_name)
    key_set = set(run_keys_all)
    completed_recs = [r for r in loaded.completed if r.run_key in key_set]
    seg_frames = [pd.read_csv(r.segments_path) for r in completed_recs if r.segments_path is not None]
    segments_all_df = pd.concat(seg_frames, ignore_index=True) if seg_frames else pd.DataFrame()
    summary_df = (
        loaded.summary_df[loaded.summary_df["run_key"].isin(key_set)].reset_index(drop=True)
        if not loaded.summary_df.empty
        else pd.DataFrame()
    )

    sweep_dir = root / "sweeps" / exp_name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(sweep_dir / "summary.parquet", summary_df)
    _atomic_write_csv(sweep_dir / "summary.csv", summary_df)
    _atomic_write_parquet(sweep_dir / "segments_all.parquet", segments_all_df)
    _atomic_write_csv(sweep_dir / "segments_all.csv", segments_all_df)

    return {
        "experiment": exp_name,
        "output_root": str(root),
        "sweep_dir": str(sweep_dir),
        "requested": num_paths,
        "completed": len(completed_recs),
        "skipped": skipped_count,
        "incomplete": num_paths - len(completed_recs),
        "segments_per_path": n_segments,
        "steps_per_segment": steps_per_seg,
        "summary_df": summary_df,
        "segments_df": segments_all_df,
        "summary_parquet": str(sweep_dir / "summary.parquet"),
        "segments_parquet": str(sweep_dir / "segments_all.parquet"),
    }
