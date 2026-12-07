"""Grid sweeps, Phase 1 candidate sweeps, batched JAX execution, and summary aggregation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.config import ResolvedConfig
from swarmscope.core.init import InitializationInfo, initialize_swarm
from swarmscope.core.integrator import RingBufferState
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import RunStats, SwarmState
from swarmscope.experiments.checkpoint import (
    CheckpointData,
    CheckpointManager,
    group_for_vmap_resume,
)
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key
from swarmscope.experiments.runner import (
    _merge_metric_dicts,
    _pack_snapshots_extra,
    _unpack_snapshots_extra,
    build_run_summary,
    clone_config_with_updates,
    run_fig3_pilot,
    run_single,
)
from swarmscope.experiments.storage import (
    StorageManager,
    _atomic_write_csv,
    _atomic_write_parquet,
    default_snapshot_steps,
    load_completed_runs,
)


@dataclass
class SweepTask:
    """Single task descriptor compatible with `group_for_vmap_resume`."""

    cfg: ResolvedConfig
    run_key: str
    run_id: str
    replicate_id: int
    master_seed: int
    extra_key: Any
    steps: int
    chunk_steps: int
    pair_id: str | None = None
    shared_stream_id: str | None = None
    initial_state: SwarmState | None = None
    init_info: InitializationInfo | None = None
    extra_summary: dict[str, Any] = field(default_factory=dict)


def _init_info_to_dict(
    cfg: ResolvedConfig, info: InitializationInfo | None
) -> dict[str, Any]:
    if info is not None:
        return {
            "init_sphere_radius": float(info.init_sphere_radius),
            "init_density": float(info.init_density),
            "rejection_count": int(info.rejection_count),
            "K0": int(info.K0),
            "min_k_vis": int(info.min_k_vis),
        }
    return {
        "init_sphere_radius": float(cfg.initialization.sphere_radius),
        "init_density": float(
            cfg.model.N / ((4.0 / 3.0) * math.pi * (cfg.initialization.sphere_radius ** 3))
        ),
        "rejection_count": 0,
        "K0": 1,
        "min_k_vis": 1,
    }


def _execute_tasks_numpy(
    tasks: list[SweepTask],
    output_root: Path,
) -> tuple[int, int]:
    executed = 0
    skipped = 0
    for task in tasks:
        res = run_single(
            task.cfg,
            output_root=output_root,
            replicate_id=task.replicate_id,
            extra_key=task.extra_key,
            initial_state=task.initial_state,
            init_info=task.init_info,
            pair_id=task.pair_id,
            shared_stream_id=task.shared_stream_id,
            extra_summary=task.extra_summary or None,
        )
        if res.skipped:
            skipped += 1
        else:
            executed += 1
    return executed, skipped


def _execute_tasks_jax_batched(
    tasks: list[SweepTask],
    output_root: Path,
    *,
    vmap_batch_size: int,
    default_chunk_steps: int,
) -> tuple[int, int]:
    """Execute non-completed tasks using `group_for_vmap_resume` and `run_batch_jax`."""
    import jax.numpy as jnp
    from swarmscope.core.jax_backend import (
        derive_jax_keys,
        run_batch_jax,
        serialize_jax_key,
    )

    ckpt_mgr = CheckpointManager(output_root)
    storage = StorageManager(output_root)
    manifest_builder = ManifestBuilder()

    grouped = group_for_vmap_resume(
        tasks, ckpt_mgr, default_chunk_steps=default_chunk_steps
    )
    n_active_in_groups = sum(len(v) for v in grouped.values())
    skipped = len(tasks) - n_active_in_groups
    executed = 0

    try:
        for (ckpt_step, _next_chunk), group_items in grouped.items():
            # Sub-group by homogeneous static JAX compilation signature
            by_sig: dict[tuple[Any, ...], list[tuple[SweepTask, CheckpointData | None]]] = defaultdict(list)
            for task, ckpt in group_items:
                m = task.cfg.model
                sig = (
                    int(task.steps),
                    int(m.N),
                    str(m.noise_sampler),
                    float(m.alpha_rad),
                    float(m.speed),
                    float(m.theta_rad_per_s),
                    float(m.sigma_rad),
                    float(m.dt),
                    float(task.cfg.analysis.diagnostic_radius),
                    int(task.cfg.analysis.steady_window_steps),
                    int(task.cfg.analysis.turnover_lag_steps),
                    int(task.cfg.analysis.turnover_knn),
                    int(task.cfg.output.metric_stride),
                    int(task.cfg.output.snapshot_interval_steps),
                    str(task.cfg.output.storage_policy),
                )
                by_sig[sig].append((task, ckpt))

            for _sig, sub_items in by_sig.items():
                for b_start in range(0, len(sub_items), vmap_batch_size):
                    raw_batch = sub_items[b_start : b_start + vmap_batch_size]
                    active_batch: list[dict[str, Any]] = []
                    for task, ckpt in raw_batch:
                        status = ckpt_mgr.claim_or_skip(task.run_key)
                        if status == "skip":
                            skipped += 1
                            continue
                        if status == "resume" and ckpt is None:
                            ckpt = ckpt_mgr.load_checkpoint(task.run_key)

                        if ckpt is not None:
                            state = SwarmState(
                                x=ckpt.x, u=ckpt.u, step=ckpt.step, speeds=ckpt.speeds
                            )
                            keys = ckpt.restore_jax_keys()
                            if keys is None:
                                keys = derive_jax_keys(task.master_seed)
                            rb = ckpt.ring_buffer
                            metrics_acc = dict(ckpt.metric_history or {})
                            snapshots = _unpack_snapshots_extra(ckpt.extra)
                            init_info_dict = {
                                "init_sphere_radius": float(ckpt.extra["init_sphere_radius"].item())
                                if "init_sphere_radius" in ckpt.extra
                                else float(task.cfg.initialization.sphere_radius),
                                "init_density": float(ckpt.extra["init_density"].item())
                                if "init_density" in ckpt.extra
                                else float(
                                    task.cfg.model.N
                                    / ((4.0 / 3.0) * math.pi * (task.cfg.initialization.sphere_radius ** 3))
                                ),
                                "rejection_count": int(ckpt.extra["rejection_count"].item())
                                if "rejection_count" in ckpt.extra
                                else 0,
                                "K0": int(ckpt.extra["K0"].item()) if "K0" in ckpt.extra else 1,
                                "min_k_vis": int(ckpt.extra["min_k_vis"].item())
                                if "min_k_vis" in ckpt.extra
                                else 1,
                            }
                        else:
                            if task.initial_state is not None:
                                state = task.initial_state.copy()
                                state.step = 0
                                init_info_dict = _init_info_to_dict(task.cfg, task.init_info)
                            else:
                                init_rng = SwarmRNG(task.master_seed).init_rng
                                state, init_info_obj = initialize_swarm(
                                    task.cfg.model, task.cfg.initialization, init_rng
                                )
                                init_info_dict = _init_info_to_dict(task.cfg, init_info_obj)
                            keys = derive_jax_keys(task.master_seed)
                            rb = None
                            metrics_acc = {}
                            snapshots = {}

                        batch_entry: dict[str, Any] = {
                            "task": task,
                            "state": state,
                            "keys": keys,
                            "rb": rb,
                            "metrics": metrics_acc,
                            "snapshots": snapshots,
                            "init_info": init_info_dict,
                            "coinc": (
                                int(ckpt.extra["total_coinc"].item())
                                if (ckpt is not None and "total_coinc" in ckpt.extra)
                                else 0
                            ),
                        }
                        if ckpt is not None and "x_traj_part" in ckpt.extra and "u_traj_part" in ckpt.extra:
                            batch_entry["x_traj"] = np.asarray(ckpt.extra["x_traj_part"], dtype=np.float64)
                            batch_entry["u_traj"] = np.asarray(ckpt.extra["u_traj_part"], dtype=np.float64)
                        active_batch.append(batch_entry)

                    if not active_batch:
                        continue

                    ref_cfg = active_batch[0]["task"].cfg
                    total_steps = int(active_batch[0]["task"].steps)
                    c_stride = int(active_batch[0]["task"].chunk_steps)
                    save_traj = ref_cfg.output.storage_policy == "representative_full"
                    snap_steps = set(
                        default_snapshot_steps(
                            total_steps, ref_cfg.output.snapshot_interval_steps
                        )
                    )

                    cur_step = int(active_batch[0]["state"].step)
                    while cur_step < total_steps:
                        c_steps = min(c_stride, total_steps - cur_step)
                        states_b = [item["state"] for item in active_batch]
                        noise_keys_b = jnp.stack(
                            [item["keys"][1] for item in active_batch], axis=0
                        )
                        r_r_b = np.asarray(
                            [item["task"].cfg.model.r_r for item in active_batch], dtype=np.float64
                        )
                        r_o_b = np.asarray(
                            [item["task"].cfg.model.r_o for item in active_batch], dtype=np.float64
                        )
                        r_a_b = np.asarray(
                            [item["task"].cfg.model.r_a for item in active_batch], dtype=np.float64
                        )
                        dro_b = np.asarray(
                            [item["task"].cfg.model.delta_r_o for item in active_batch],
                            dtype=np.float64,
                        )
                        dra_b = np.asarray(
                            [item["task"].cfg.model.delta_r_a for item in active_batch],
                            dtype=np.float64,
                        )
                        rbs_b = (
                            [item["rb"] for item in active_batch]
                            if all(item["rb"] is not None for item in active_batch)
                            else None
                        )
                        jx_list = run_batch_jax(
                            states_b,
                            ref_cfg,
                            base_noise_keys=noise_keys_b,
                            r_r=r_r_b,
                            r_o=r_o_b,
                            r_a=r_a_b,
                            delta_r_o=dro_b,
                            delta_r_a=dra_b,
                            start_step=cur_step,
                            steps=c_steps,
                            ring_buffers=rbs_b,  # type: ignore[arg-type]
                            total_target_step=total_steps,
                            snapshot_steps=snap_steps,
                            save_trajectories=save_traj,
                            checkpoint_stride=c_steps,
                        )
                        cur_step += c_steps
                        for item, jx_res in zip(active_batch, jx_list):
                            item["state"] = jx_res.final_state
                            item["rb"] = jx_res.ring_buffer
                            item["coinc"] += jx_res.stats.total_coincidence_events
                            item["metrics"] = _merge_metric_dicts(item["metrics"], jx_res.metrics)
                            item["snapshots"].update(jx_res.snapshots)
                            if save_traj and jx_res.x_traj is not None and jx_res.u_traj is not None:
                                if "x_traj" not in item:
                                    item["x_traj"] = jx_res.x_traj
                                    item["u_traj"] = jx_res.u_traj
                                else:
                                    item["x_traj"] = np.concatenate(
                                        [item["x_traj"], jx_res.x_traj[1:]], axis=0
                                    )
                                    item["u_traj"] = np.concatenate(
                                        [item["u_traj"], jx_res.u_traj[1:]], axis=0
                                    )
                            item["last_stats"] = jx_res.stats

                            if cur_step < total_steps:
                                extra_arrs = {
                                    **_pack_snapshots_extra(item["snapshots"]),
                                    "total_coinc": np.asarray(item["coinc"], dtype=np.int64),
                                    "init_sphere_radius": np.asarray(
                                        item["init_info"]["init_sphere_radius"], dtype=np.float64
                                    ),
                                    "init_density": np.asarray(
                                        item["init_info"]["init_density"], dtype=np.float64
                                    ),
                                    "rejection_count": np.asarray(
                                        item["init_info"]["rejection_count"], dtype=np.int64
                                    ),
                                    "K0": np.asarray(item["init_info"]["K0"], dtype=np.int64),
                                    "min_k_vis": np.asarray(
                                        item["init_info"]["min_k_vis"], dtype=np.int64
                                    ),
                                }
                                if save_traj and "x_traj" in item and "u_traj" in item:
                                    extra_arrs["x_traj_part"] = item["x_traj"]
                                    extra_arrs["u_traj_part"] = item["u_traj"]
                                ckpt_mgr.save_checkpoint(
                                    item["task"].run_key,
                                    step=cur_step,
                                    x=item["state"].x,
                                    u=item["state"].u,
                                    speeds=item["state"].speeds,
                                    backend="jax",
                                    rng_state=(
                                        serialize_jax_key(item["keys"][0]),
                                        serialize_jax_key(item["keys"][1]),
                                        serialize_jax_key(item["keys"][2]),
                                    ),
                                    ring_buffer=item["rb"],
                                    metric_history=item["metrics"],
                                    extra_arrays=extra_arrs,
                                )

                    for item in active_batch:
                        task = item["task"]
                        rb = item["rb"]
                        last_stats = item.get("last_stats")
                        if (
                            rb is not None
                            and rb.turnover_count > 0
                            and task.cfg.analysis.steady_window_steps > rb.lag_steps
                        ):
                            t_win = rb.turnover_sum / float(rb.turnover_count)
                            d_win = rb.heading_drift_sum / float(rb.turnover_count)
                            t_valid = True
                        else:
                            t_win = float("nan")
                            d_win = float("nan")
                            t_valid = False
                        stats = RunStats(
                            steps_completed=total_steps,
                            total_coincidence_events=int(item["coinc"]),
                            turnover_win=t_win,
                            heading_drift_win=d_win,
                            turnover_valid=t_valid,
                            turnover_count=0 if rb is None else rb.turnover_count,
                            effective_knn=(
                                0
                                if rb is None
                                else (
                                    last_stats.effective_knn
                                    if last_stats is not None
                                    else rb.effective_knn
                                )
                            ),
                        )
                        rng_out = (
                            serialize_jax_key(item["keys"][0]),
                            serialize_jax_key(item["keys"][1]),
                            serialize_jax_key(item["keys"][2]),
                        )
                        manifest = manifest_builder.build(
                            task.cfg,
                            run_id=task.run_id,
                            run_key=task.run_key,
                            replicate_id=task.replicate_id,
                            pair_id=task.pair_id,
                            shared_stream_id=task.shared_stream_id,
                            extra_key=task.extra_key,
                            init_info=item["init_info"],
                            extra=dict(task.extra_key) if isinstance(task.extra_key, Mapping) else None,
                        )
                        summary = build_run_summary(
                            task.cfg,
                            run_key=task.run_key,
                            run_id=task.run_id,
                            replicate_id=task.replicate_id,
                            metrics=item["metrics"],
                            final_state=item["state"],
                            stats=stats,
                            init_info=item["init_info"],
                            x_traj=item.get("x_traj"),
                            u_traj=item.get("u_traj"),
                            pair_id=task.pair_id,
                            shared_stream_id=task.shared_stream_id,
                            extra_summary=task.extra_summary or None,
                        )
                        storage.write_run(
                            run_key=task.run_key,
                            run_id=task.run_id,
                            manifest=manifest,
                            storage_policy=task.cfg.output.storage_policy,
                            metrics=item["metrics"],
                            summary=summary,
                            final_x=item["state"].x,
                            final_u=item["state"].u,
                            speeds=item["state"].speeds,
                            final_step=item["state"].step,
                            x_traj=item.get("x_traj"),
                            u_traj=item.get("u_traj"),
                            snapshots=item["snapshots"],
                            rng_state=rng_out,
                            compress_npz=task.cfg.output.compress_npz,
                        )
                        executed += 1
    finally:
        ckpt_mgr.release_all_locks()

    return executed, skipped


def execute_sweep_tasks(
    tasks: list[SweepTask],
    cfg: ResolvedConfig,
    output_root: Path,
) -> tuple[int, int]:
    """Execute a list of SweepTasks via NumPy or batched JAX."""
    if not tasks:
        return 0, 0
    if cfg.backend.name == "numpy":
        return _execute_tasks_numpy(tasks, output_root)
    return _execute_tasks_jax_batched(
        tasks,
        output_root,
        vmap_batch_size=int(cfg.backend.vmap_batch_size),
        default_chunk_steps=int(cfg.backend.checkpoint_stride),
    )


def _aggregate_sweep_results(
    output_root: Path,
    exp_name: str,
    requested_keys: list[str],
    extra_metadata_by_key: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    loaded = load_completed_runs(output_root, experiment_name=exp_name)
    key_set = set(requested_keys)
    summary_df = loaded.summary_df
    if not summary_df.empty and "run_key" in summary_df.columns:
        summary_df = summary_df[summary_df["run_key"].isin(key_set)].reset_index(drop=True)

    if extra_metadata_by_key and not summary_df.empty:
        for col in sorted(
            {k for meta in extra_metadata_by_key.values() for k in meta}
        ):
            if col not in summary_df.columns:
                summary_df[col] = summary_df["run_key"].map(
                    lambda rk: extra_metadata_by_key.get(str(rk), {}).get(col)
                )

    completed_count = int(len(summary_df))
    requested_count = int(len(requested_keys))
    incomplete_count = int(requested_count - completed_count)
    unstable_count = (
        int((~summary_df["is_stable"].astype(bool)).sum())
        if (not summary_df.empty and "is_stable" in summary_df.columns)
        else 0
    )
    fragmented_count = (
        int(summary_df["is_fragmented"].astype(bool).sum())
        if (not summary_df.empty and "is_fragmented" in summary_df.columns)
        else 0
    )
    included_count = int(completed_count - fragmented_count)

    sweep_dir = output_root / "sweeps" / exp_name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = sweep_dir / "summary.parquet"
    csv_path = sweep_dir / "summary.csv"
    _atomic_write_parquet(parquet_path, summary_df)
    _atomic_write_csv(csv_path, summary_df)

    return {
        "experiment": exp_name,
        "output_root": str(output_root),
        "sweep_dir": str(sweep_dir),
        "requested": requested_count,
        "completed": completed_count,
        "incomplete_or_failed": incomplete_count,
        "unstable": unstable_count,
        "fragmented": fragmented_count,
        "included_non_fragmented": included_count,
        "summary_df": summary_df,
        "summary_parquet": str(parquet_path),
        "summary_csv": str(csv_path),
    }


def _run_grid_sweep(cfg: ResolvedConfig, root: Path) -> dict[str, Any]:
    extra = cfg.experiment.extra
    dro_vals = [float(v) for v in extra.get("delta_r_o_values", [cfg.model.delta_r_o])]
    dra_vals = [float(v) for v in extra.get("delta_r_a_values", [cfg.model.delta_r_a])]
    num_seeds = int(cfg.experiment.num_seeds)
    steps = int(cfg.experiment.steps)
    chunk_steps = int(cfg.backend.checkpoint_stride)

    mb = ManifestBuilder()
    src_hash = mb.source_snapshot_sha256

    tasks: list[SweepTask] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    for dro in dro_vals:
        for dra in dra_vals:
            for seed_idx in range(num_seeds):
                seed = int(cfg.master_seed) + seed_idx
                sub_cfg = clone_config_with_updates(
                    cfg,
                    model_updates={
                        "radius_mode": "zone_width",
                        "r_o": None,
                        "r_a": None,
                        "delta_r_o": dro,
                        "delta_r_a": dra,
                    },
                    master_seed=seed,
                    output_dir=str(root),
                )
                extra_key = {"grid": True, "delta_r_o": dro, "delta_r_a": dra}
                rk = compute_run_key(
                    sub_cfg,
                    replicate_id=seed_idx,
                    extra_key=extra_key,
                    source_snapshot_sha256=src_hash,
                    root=mb.root,
                )
                rid = f"{cfg.experiment.name}_dro{dro:g}_dra{dra:g}_s{seed}_{rk[:8]}"
                tasks.append(
                    SweepTask(
                        cfg=sub_cfg,
                        run_key=rk,
                        run_id=rid,
                        replicate_id=seed_idx,
                        master_seed=seed,
                        extra_key=extra_key,
                        steps=steps,
                        chunk_steps=chunk_steps,
                    )
                )
                meta_by_key[rk] = {"grid_delta_r_o": dro, "grid_delta_r_a": dra}

    executed, skipped = execute_sweep_tasks(tasks, cfg, root)
    agg = _aggregate_sweep_results(
        root, cfg.experiment.name, [t.run_key for t in tasks], meta_by_key
    )
    agg["executed"] = executed
    agg["skipped"] = skipped
    return agg


def _run_candidate_formal_sweep(cfg: ResolvedConfig, root: Path) -> dict[str, Any]:
    extra = cfg.experiment.extra
    candidates = extra.get("candidates", {})
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("phase1_formal requires non-empty experiment.candidates mapping")

    num_seeds = int(cfg.experiment.num_seeds)
    steps = int(cfg.experiment.steps)
    chunk_steps = int(cfg.backend.checkpoint_stride)

    extended_steps = int(extra.get("extended_steps", steps))
    run_extended = bool(extra.get("run_extended", steps >= 1000 and extended_steps > steps))
    extended_num_seeds = int(extra.get("extended_num_seeds", min(5, num_seeds)))

    mb = ManifestBuilder()
    src_hash = mb.source_snapshot_sha256

    tasks: list[SweepTask] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    for cand_name, pair in candidates.items():
        dro, dra = float(pair[0]), float(pair[1])
        for seed_idx in range(num_seeds):
            seed = int(cfg.master_seed) + seed_idx
            sub_cfg = clone_config_with_updates(
                cfg,
                model_updates={
                    "radius_mode": "zone_width",
                    "r_o": None,
                    "r_a": None,
                    "delta_r_o": dro,
                    "delta_r_a": dra,
                },
                master_seed=seed,
                output_dir=str(root),
            )
            extra_key = {
                "candidate_name": str(cand_name),
                "delta_r_o": dro,
                "delta_r_a": dra,
                "extended": False,
            }
            rk = compute_run_key(
                sub_cfg,
                replicate_id=seed_idx,
                extra_key=extra_key,
                source_snapshot_sha256=src_hash,
                root=mb.root,
            )
            rid = f"{cfg.experiment.name}_{cand_name}_s{seed}_{rk[:8]}"
            tasks.append(
                SweepTask(
                    cfg=sub_cfg,
                    run_key=rk,
                    run_id=rid,
                    replicate_id=seed_idx,
                    master_seed=seed,
                    extra_key=extra_key,
                    steps=steps,
                    chunk_steps=chunk_steps,
                    extra_summary={
                        "candidate_name": str(cand_name),
                        "is_extended": False,
                    },
                )
            )
            meta_by_key[rk] = {
                "candidate_name": str(cand_name),
                "is_extended": False,
            }

        if run_extended:
            for seed_idx in range(extended_num_seeds):
                seed = int(cfg.master_seed) + seed_idx
                ext_cfg = clone_config_with_updates(
                    cfg,
                    model_updates={
                        "radius_mode": "zone_width",
                        "r_o": None,
                        "r_a": None,
                        "delta_r_o": dro,
                        "delta_r_a": dra,
                    },
                    experiment_updates={"steps": extended_steps},
                    master_seed=seed,
                    output_dir=str(root),
                )
                extra_key_ext = {
                    "candidate_name": str(cand_name),
                    "delta_r_o": dro,
                    "delta_r_a": dra,
                    "extended": True,
                }
                rk_ext = compute_run_key(
                    ext_cfg,
                    replicate_id=seed_idx,
                    extra_key=extra_key_ext,
                    source_snapshot_sha256=src_hash,
                    root=mb.root,
                )
                rid_ext = f"{cfg.experiment.name}_{cand_name}_ext_s{seed}_{rk_ext[:8]}"
                tasks.append(
                    SweepTask(
                        cfg=ext_cfg,
                        run_key=rk_ext,
                        run_id=rid_ext,
                        replicate_id=seed_idx,
                        master_seed=seed,
                        extra_key=extra_key_ext,
                        steps=extended_steps,
                        chunk_steps=chunk_steps,
                        extra_summary={
                            "candidate_name": str(cand_name),
                            "is_extended": True,
                        },
                    )
                )
                meta_by_key[rk_ext] = {
                    "candidate_name": str(cand_name),
                    "is_extended": True,
                }

    executed, skipped = execute_sweep_tasks(tasks, cfg, root)
    agg = _aggregate_sweep_results(
        root, cfg.experiment.name, [t.run_key for t in tasks], meta_by_key
    )
    agg["executed"] = executed
    agg["skipped"] = skipped
    return agg


def run_sweep(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Dispatch experiment sweeps according to `cfg.experiment.kind` and `cfg.experiment.name`."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    kind = cfg.experiment.kind
    name = cfg.experiment.name

    if kind == "vision_controls" or name == "vision_controls":
        from swarmscope.experiments.controls import run_vision_controls

        return run_vision_controls(cfg, output_root=root)

    if kind == "hysteresis" or name == "fig4_hysteresis":
        from swarmscope.experiments.hysteresis import run_hysteresis_sweep

        return run_hysteresis_sweep(cfg, output_root=root)

    if kind == "path_controls" or name == "fig4_path_controls":
        from swarmscope.experiments.controls import run_fig4_path_controls

        return run_fig4_path_controls(cfg, output_root=root)

    if kind == "noise_compare" or name == "noise_boundary_compare":
        from swarmscope.experiments.controls import run_noise_boundary_compare

        return run_noise_boundary_compare(cfg, output_root=root)

    if kind == "pilot" or name == "fig3_pilot":
        return run_fig3_pilot(cfg, output_root=root)

    if kind == "grid_sweep" or name in {"phase1_coarse", "fig3_grid"}:
        return _run_grid_sweep(cfg, root)

    if kind == "candidate_formal" or name == "phase1_formal":
        return _run_candidate_formal_sweep(cfg, root)

    raise ValueError(
        f"Unsupported sweep experiment kind={kind!r}, name={name!r}"
    )
