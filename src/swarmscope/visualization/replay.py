"""Trajectory/snapshot loader and replay image/curve exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.config import validate_and_resolve_config
from swarmscope.experiments.checkpoint import resolve_run_id
from swarmscope.metrics.connectivity import compute_connectivity_metrics
from swarmscope.visualization.plots import plot_time_series
from swarmscope.visualization.pyvista_viewer import render_swarm_snapshot


def replay_run(
    run_id: str,
    *,
    output_root: Path | str = "outputs",
    output_dir: Path | str | None = None,
    step_index: int = -1,
    tail_length: int = 30,
    highlight_agent: int | None = 0,
    canonical_orientation: bool | str = "auto",
) -> dict[str, Any]:
    """Load an archived run by run_id and export PyVista 3D snapshot(s) + Matplotlib curves."""
    run_dir = resolve_run_id(output_root, run_id)
    if run_dir is None:
        raise FileNotFoundError(
            f"Could not resolve run_id={run_id!r} under output_root={str(output_root)!r}"
        )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    resolved_cfg = validate_and_resolve_config(manifest["config"])
    model_cfg = resolved_cfg.model
    metrics_df = pd.read_csv(run_dir / "metrics.csv")

    traj_path = run_dir / "trajectory.npz"
    snap_path = run_dir / "snapshots.npz"

    x_tails: NDArray[np.float64] | None = None
    x_init: NDArray[np.float64] | None = None
    u_init: NDArray[np.float64] | None = None
    init_step_val: int | None = None

    if traj_path.is_file():
        with np.load(traj_path, allow_pickle=False) as traj:
            x_all = np.asarray(traj["x"], dtype=np.float64)
            u_all = np.asarray(traj["u"], dtype=np.float64)
            steps_all = (
                np.asarray(traj["steps"], dtype=np.int64)
                if "steps" in traj.files
                else np.arange(x_all.shape[0], dtype=np.int64)
            )
        n_frames = x_all.shape[0]
        idx = n_frames + step_index if step_index < 0 else step_index
        idx = max(0, min(n_frames - 1, idx))
        x_frame = x_all[idx]
        u_frame = u_all[idx]
        frame_step = int(steps_all[idx])
        if tail_length > 1 and idx > 0:
            t0 = max(0, idx - int(tail_length) + 1)
            x_tails = x_all[t0 : idx + 1]
        if n_frames > 1:
            x_init = x_all[0]
            u_init = u_all[0]
            init_step_val = int(steps_all[0])
    elif snap_path.is_file():
        with np.load(snap_path, allow_pickle=False) as snap:
            snap_steps = np.asarray(snap["snapshot_steps"], dtype=np.int64)
            snap_x = np.asarray(snap["snapshot_x"], dtype=np.float64)
            snap_u = np.asarray(snap["snapshot_u"], dtype=np.float64)
            if snap_x.shape[0] > 0:
                n_frames = snap_x.shape[0]
                idx = n_frames + step_index if step_index < 0 else step_index
                idx = max(0, min(n_frames - 1, idx))
                x_frame = snap_x[idx]
                u_frame = snap_u[idx]
                frame_step = int(snap_steps[idx])
                if n_frames > 1:
                    x_init = snap_x[0]
                    u_init = snap_u[0]
                    init_step_val = int(snap_steps[0])
            else:
                x_frame = np.asarray(snap["x_final"], dtype=np.float64)
                u_frame = np.asarray(snap["u_final"], dtype=np.float64)
                frame_step = int(snap["final_step"].item())
    else:
        raise FileNotFoundError(
            f"Run {run_id!r} at {run_dir} contains neither trajectory.npz nor snapshots.npz"
        )

    replay_dir = Path(output_dir) if output_dir is not None else (run_dir / "replay")
    replay_dir.mkdir(parents=True, exist_ok=True)

    conn = compute_connectivity_metrics(x_frame, u_frame, model_cfg=model_cfg)
    snap_3d_path = replay_dir / "snapshot_3d.png"
    render_swarm_snapshot(
        x_frame,
        u_frame,
        output_path=snap_3d_path,
        component_labels=conn["component_labels"],
        x_tails=x_tails,
        highlight_agent=highlight_agent,
        model_cfg=model_cfg,
        title=f"run_id={run_id} | step={frame_step} | K={conn['K']} | L={conn['L']:.2f}",
        canonical_orientation=canonical_orientation,
    )

    exported_files = [str(snap_3d_path)]
    if x_init is not None and u_init is not None and init_step_val != frame_step:
        conn0 = compute_connectivity_metrics(x_init, u_init, model_cfg=model_cfg)
        snap_init_path = replay_dir / "snapshot_init.png"
        render_swarm_snapshot(
            x_init,
            u_init,
            output_path=snap_init_path,
            component_labels=conn0["component_labels"],
            highlight_agent=highlight_agent,
            model_cfg=model_cfg,
            title=f"run_id={run_id} | step={init_step_val} | K={conn0['K']}",
            canonical_orientation=canonical_orientation,
        )
        exported_files.append(str(snap_init_path))

    metrics_plot_path = replay_dir / "metrics_timeseries.png"
    plot_time_series(
        metrics_df,
        metrics_plot_path,
        steady_window_steps=resolved_cfg.analysis.steady_window_steps,
        title=f"SwarmScope Metrics: {run_id}",
    )
    exported_files.append(str(metrics_plot_path))

    return {
        "run_id": str(manifest.get("run_id", run_id)),
        "run_key": str(manifest.get("run_key", run_dir.name)),
        "run_dir": str(run_dir),
        "replay_dir": str(replay_dir),
        "snapshot_3d_path": str(snap_3d_path),
        "metrics_plot_path": str(metrics_plot_path),
        "exported_files": exported_files,
        "frame_step": frame_step,
        "K": int(conn["K"]),
        "L": float(conn["L"]),
    }
