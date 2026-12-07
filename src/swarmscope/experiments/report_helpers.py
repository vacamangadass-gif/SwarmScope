"""Shared helpers, constants, atomic writers, and archived data loaders for reports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swarmscope.config import validate_and_resolve_config
from swarmscope.experiments.storage import CompletedRunRecord, load_completed_runs
from swarmscope.metrics.connectivity import compute_connectivity_metrics
from swarmscope.visualization.collective_figure import RepresentativeFrame
from swarmscope.visualization.plots import plot_time_series
from swarmscope.visualization.pyvista_viewer import render_swarm_snapshot

# Digitized reference values from Couzin et al. (2002) J. Theor. Biol. 218, 1-11
COUZIN2002_REFERENCE: dict[str, Any] = {
    "fig3_regions": {
        "a": "Swarm (low P, low M; small delta_r_o, moderate-to-large delta_r_a)",
        "b": "Torus (low P, high M; intermediate delta_r_o ~ 1-3, large delta_r_a)",
        "c": "Dynamic parallel group (high P, low M; intermediate-to-large delta_r_o)",
        "d": "Highly parallel group (P -> 1, low M; large delta_r_o, small-to-moderate delta_r_a)",
        "e": "Fragmented (>50% split probability; very small delta_r_a and delta_r_o)",
    },
    "fig4_ro2": {
        "increasing": {"P_approx": 0.26, "M_approx": 0.95},
        "decreasing": {"P_approx": 0.92, "M_approx": 0.11},
    },
}


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def json_clean(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path values into strict JSON-serializable objects."""
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return json_clean(obj.where(pd.notna(obj), None).to_dict(orient="records"))
    if isinstance(obj, np.ndarray):
        return json_clean(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically serialize a cleaned JSON payload with deterministic key sorting."""
    atomic_write_text(path, json.dumps(json_clean(payload), indent=2, sort_keys=True) + "\n")


def relative_markdown_path(path: Path | str, base_dir: Path | str) -> str:
    """Return a clean POSIX path relative to ``base_dir`` for Markdown links/images."""
    p = Path(path)
    base = Path(base_dir)
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        try:
            return p.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            return Path(os.path.relpath(p.resolve(), base.resolve())).as_posix()


def read_representative_frame(rec: CompletedRunRecord) -> RepresentativeFrame | None:
    """Load the final state (and short trailing history if available) from an archived run."""
    history = None
    if rec.trajectory_path and rec.trajectory_path.is_file():
        with np.load(rec.trajectory_path, allow_pickle=False) as traj:
            # NPZ members decompress on access. Copy the short tail so that the
            # comparison figure does not retain the entire decoded trajectory.
            if "steps" in traj.files:
                steps = traj["steps"]
                start = int(np.searchsorted(steps, steps[-1] - 40))
                step = int(steps[-1])
            else:
                start = -41
                step = int(rec.summary.get("final_step", -1))
            history = traj["x"][start:].copy()
            x = history[-1]
            u = traj["u"][-1].copy()
    elif rec.snapshots_path and rec.snapshots_path.is_file():
        with np.load(rec.snapshots_path, allow_pickle=False) as snap:
            x, u = snap["x_final"], snap["u_final"]
            step = (
                int(snap["final_step"])
                if "final_step" in snap.files
                else int(rec.summary.get("final_step", -1))
            )
    else:
        return None
    turnover = rec.summary.get("turnover_win")
    return RepresentativeFrame(
        x,
        u,
        history,
        step,
        float(turnover) if turnover is not None else np.nan,
    )


def render_representative_record(
    rec: CompletedRunRecord,
    fig_dir: Path,
    prefix: str,
    frame: RepresentativeFrame | None,
) -> dict[str, str]:
    """Render the time-series plot and 3D PyVista snapshot for one representative run."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    ts_path = fig_dir / f"{prefix}_timeseries.png"
    view_path = fig_dir / f"{prefix}_3d.png"
    metrics_df = pd.read_csv(rec.metrics_path)
    cfg = validate_and_resolve_config(rec.manifest["config"])
    plot_time_series(
        metrics_df,
        ts_path,
        steady_window_steps=cfg.analysis.steady_window_steps,
        title=f"{prefix} ({rec.run_id})",
    )
    if frame is None:
        return {"timeseries": str(ts_path)}
    x_f, u_f = frame.x, frame.u
    x_tails = frame.history[-30:] if frame.history is not None else None
    conn = compute_connectivity_metrics(x_f, u_f, model_cfg=cfg.model)
    render_swarm_snapshot(
        x_f,
        u_f,
        output_path=view_path,
        component_labels=conn["component_labels"],
        x_tails=x_tails,
        highlight_agent=None,
        model_cfg=cfg.model,
        title=f"{prefix} | P={rec.summary.get('P_win', 0.0):.2f} M={rec.summary.get('M_win', 0.0):.2f}",
    )
    return {"timeseries": str(ts_path), "snapshot_3d": str(view_path)}


def is_extended_record(rec: CompletedRunRecord) -> bool:
    """Return True if a completed record belongs to an extended-duration stationarity run."""
    if bool(rec.summary.get("is_extended", False)):
        return True
    extra = rec.manifest.get("extra")
    if isinstance(extra, dict) and bool(extra.get("extended", False)):
        return True
    return False


def load_segments_for_experiment(
    root: Path, experiment_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Load archived hysteresis segment CSVs and restart summaries for an experiment."""
    loaded = load_completed_runs(root, experiment_name=experiment_name)
    seg_frames: list[pd.DataFrame] = []
    restart_rows: list[dict[str, Any]] = []
    for rec in loaded.completed:
        if rec.segments_path is not None and rec.segments_path.is_file():
            seg_frames.append(pd.read_csv(rec.segments_path))
        else:
            restart_rows.append(dict(rec.summary))
    seg_df = pd.concat(seg_frames, ignore_index=True) if seg_frames else pd.DataFrame()
    restart_df = pd.DataFrame(restart_rows) if restart_rows else pd.DataFrame()
    return seg_df, restart_df, loaded.completed_count, loaded.incomplete_count


# Backwards-compatible private aliases
_atomic_write_text = atomic_write_text
_json_clean = json_clean
_atomic_write_json = atomic_write_json
_read_representative_frame = read_representative_frame
_render_representative_record = render_representative_record
_is_extended_record = is_extended_record
_load_segments_for_experiment = load_segments_for_experiment

__all__ = [
    "COUZIN2002_REFERENCE",
    "atomic_write_json",
    "atomic_write_text",
    "is_extended_record",
    "json_clean",
    "load_segments_for_experiment",
    "read_representative_frame",
    "relative_markdown_path",
    "render_representative_record",
    "_atomic_write_json",
    "_atomic_write_text",
    "_is_extended_record",
    "_json_clean",
    "_load_segments_for_experiment",
    "_read_representative_frame",
    "_render_representative_record",
]
