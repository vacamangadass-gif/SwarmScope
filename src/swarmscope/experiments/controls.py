"""Path controls (independent restart, 2x dwell), paired noise comparison, and Phase 3 hook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from swarmscope.config import ResolvedConfig
from swarmscope.core.init import initialize_swarm
from swarmscope.core.rng import SwarmRNG
from swarmscope.experiments.hysteresis import run_hysteresis_sweep
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key
from swarmscope.experiments.runner import clone_config_with_updates
from swarmscope.experiments.storage import (
    _atomic_write_csv,
    _atomic_write_parquet,
    load_completed_runs,
)
from swarmscope.experiments.sweeps import SweepTask, execute_sweep_tasks


def run_vision_controls(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Phase 3 dynamic vision controls stub (out of scope for Phase 1-2 execution)."""
    _ = (cfg, output_root)
    raise NotImplementedError(
        "Phase 3 dynamic vision controls are out of scope for Phase 1-2 execution"
    )


def run_fig4_path_controls(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run Fig. 4 path controls: (1) independent restarts across r_o, (2) 2x dwell hysteresis."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    extra = cfg.experiment.extra
    r_o_min = float(extra.get("r_o_min", 1.00))
    r_o_max = float(extra.get("r_o_max", 4.00))
    r_o_step = float(extra.get("r_o_step", 0.25))
    steps_restart = int(extra.get("steps_per_segment", 2000))
    dwell_steps = int(extra.get("dwell_steps_per_segment", 4000))
    num_paths = int(extra.get("num_paths", cfg.experiment.num_seeds))
    chunk_steps = int(cfg.backend.checkpoint_stride)

    n_inc = int(round((r_o_max - r_o_min) / r_o_step)) + 1
    r_o_grid = [round(r_o_min + i * r_o_step, 10) for i in range(n_inc)]
    r_o_grid[-1] = round(r_o_max, 10)

    mb = ManifestBuilder()
    src_hash = mb.source_snapshot_sha256

    # 1. Independent-restart control at each r_o
    restart_tasks: list[SweepTask] = []
    for r_o_val in r_o_grid:
        for seed_idx in range(num_paths):
            seed = int(cfg.master_seed) + seed_idx
            pair_id = f"restart_ro{r_o_val:.2f}_s{seed}"
            sub_cfg = clone_config_with_updates(
                cfg,
                model_updates={
                    "radius_mode": "fixed_outer_radius",
                    "r_r": cfg.model.r_r,
                    "r_o": float(r_o_val),
                    "r_a": cfg.model.r_a,
                    "delta_r_o": None,
                    "delta_r_a": None,
                },
                experiment_updates={"steps": steps_restart},
                master_seed=seed,
                pair_id=pair_id,
                output_dir=str(root),
            )
            extra_key = {
                "control_type": "independent_restart",
                "r_o": float(r_o_val),
                "steps": steps_restart,
            }
            rk = compute_run_key(
                sub_cfg,
                replicate_id=seed_idx,
                extra_key=extra_key,
                source_snapshot_sha256=src_hash,
                root=mb.root,
            )
            rid = f"{cfg.experiment.name}_restart_ro{r_o_val:.2f}_s{seed}_{rk[:8]}"
            restart_tasks.append(
                SweepTask(
                    cfg=sub_cfg,
                    run_key=rk,
                    run_id=rid,
                    replicate_id=seed_idx,
                    master_seed=seed,
                    extra_key=extra_key,
                    steps=steps_restart,
                    chunk_steps=chunk_steps,
                    pair_id=pair_id,
                )
            )

    exec_restarts, skip_restarts = execute_sweep_tasks(restart_tasks, cfg, root)
    restart_keys = {t.run_key for t in restart_tasks}

    # 2. 2x dwell-time bidirectional hysteresis paired by master_seed with fig4_hysteresis
    dwell_res = run_hysteresis_sweep(
        cfg,
        output_root=root,
        steps_per_segment_override=dwell_steps,
        extra_key_prefix={"control_type": "dwell_2x"},
        pair_id_prefix="hyst_dwell2x_pair",
    )

    loaded = load_completed_runs(root, experiment_name=cfg.experiment.name)
    restarts_df = (
        loaded.summary_df[loaded.summary_df["run_key"].isin(restart_keys)].reset_index(drop=True)
        if not loaded.summary_df.empty
        else pd.DataFrame()
    )
    dwell_summary_df = dwell_res["summary_df"]
    dwell_segments_df = dwell_res["segments_df"]

    sweep_dir = root / "sweeps" / cfg.experiment.name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(sweep_dir / "restarts_summary.parquet", restarts_df)
    _atomic_write_csv(sweep_dir / "restarts_summary.csv", restarts_df)
    _atomic_write_parquet(sweep_dir / "dwell2x_summary.parquet", dwell_summary_df)
    _atomic_write_csv(sweep_dir / "dwell2x_summary.csv", dwell_summary_df)
    _atomic_write_parquet(sweep_dir / "dwell2x_segments.parquet", dwell_segments_df)
    _atomic_write_csv(sweep_dir / "dwell2x_segments.csv", dwell_segments_df)

    return {
        "experiment": cfg.experiment.name,
        "output_root": str(root),
        "sweep_dir": str(sweep_dir),
        "restarts_requested": len(restart_tasks),
        "restarts_completed": int(len(restarts_df)),
        "restarts_executed": exec_restarts,
        "restarts_skipped": skip_restarts,
        "dwell2x_requested": dwell_res["requested"],
        "dwell2x_completed": dwell_res["completed"],
        "dwell2x_steps_per_segment": dwell_steps,
        "restarts_df": restarts_df,
        "dwell2x_summary_df": dwell_summary_df,
        "dwell2x_segments_df": dwell_segments_df,
        "restarts_parquet": str(sweep_dir / "restarts_summary.parquet"),
        "dwell2x_segments_parquet": str(sweep_dir / "dwell2x_segments.parquet"),
    }


def run_noise_boundary_compare(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Paired comparison of noise samplers across Fig. 4 r_o boundary slice."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    extra = cfg.experiment.extra
    r_o_values = [
        float(v)
        for v in extra.get(
            "r_o_values",
            [1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75, 4.00],
        )
    ]
    samplers = [
        str(s)
        for s in extra.get(
            "samplers", ["tangent_azimuth_signed_gaussian", "tangent_2d_gaussian"]
        )
    ]
    num_seeds = int(cfg.experiment.num_seeds)
    steps = int(cfg.experiment.steps)
    chunk_steps = int(cfg.backend.checkpoint_stride)

    mb = ManifestBuilder()
    src_hash = mb.source_snapshot_sha256

    tasks: list[SweepTask] = []
    for r_o_val in r_o_values:
        for seed_idx in range(num_seeds):
            seed = int(cfg.master_seed) + seed_idx
            pair_id = f"noise_pair_ro{r_o_val:.2f}_s{seed}"
            shared_stream_id = f"init_seed_{seed}_ro{r_o_val:.2f}"

            base_sub_cfg = clone_config_with_updates(
                cfg,
                model_updates={
                    "radius_mode": "fixed_outer_radius",
                    "r_r": cfg.model.r_r,
                    "r_o": float(r_o_val),
                    "r_a": cfg.model.r_a,
                    "delta_r_o": None,
                    "delta_r_a": None,
                },
                master_seed=seed,
                pair_id=pair_id,
                output_dir=str(root),
            )
            init_rng = SwarmRNG(seed).init_rng
            shared_init_state, shared_init_info = initialize_swarm(
                base_sub_cfg.model, base_sub_cfg.initialization, init_rng
            )

            for sampler in samplers:
                sub_cfg = clone_config_with_updates(
                    base_sub_cfg,
                    model_updates={"noise_sampler": sampler},
                    pair_id=pair_id,
                )
                extra_key = {
                    "noise_compare": True,
                    "r_o": float(r_o_val),
                    "noise_sampler": sampler,
                    "pair_id": pair_id,
                }
                rk = compute_run_key(
                    sub_cfg,
                    replicate_id=seed_idx,
                    extra_key=extra_key,
                    source_snapshot_sha256=src_hash,
                    root=mb.root,
                )
                rid = f"{cfg.experiment.name}_{sampler[:10]}_ro{r_o_val:.2f}_s{seed}_{rk[:8]}"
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
                        pair_id=pair_id,
                        shared_stream_id=shared_stream_id,
                        initial_state=shared_init_state.copy(),
                        init_info=shared_init_info,
                    )
                )

    executed, skipped = execute_sweep_tasks(tasks, cfg, root)
    task_keys = {t.run_key for t in tasks}
    loaded = load_completed_runs(root, experiment_name=cfg.experiment.name)
    summary_df = (
        loaded.summary_df[loaded.summary_df["run_key"].isin(task_keys)].reset_index(drop=True)
        if not loaded.summary_df.empty
        else pd.DataFrame()
    )

    sweep_dir = root / "sweeps" / cfg.experiment.name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(sweep_dir / "summary.parquet", summary_df)
    _atomic_write_csv(sweep_dir / "summary.csv", summary_df)

    return {
        "experiment": cfg.experiment.name,
        "output_root": str(root),
        "sweep_dir": str(sweep_dir),
        "requested": len(tasks),
        "completed": int(len(summary_df)),
        "executed": executed,
        "skipped": skipped,
        "summary_df": summary_df,
        "summary_parquet": str(sweep_dir / "summary.parquet"),
        "summary_csv": str(sweep_dir / "summary.csv"),
    }
