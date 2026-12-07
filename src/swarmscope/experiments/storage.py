"""Run artifact storage policies (representative_full, sweep_compact) and completed-run loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.core.rng import SwarmRNG
from swarmscope.experiments.checkpoint import CheckpointManager, _atomic_write_json


def _atomic_write_npz(
    path: Path, arrays: dict[str, NDArray[Any]], *, compress: bool = True
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .npz suffix on tmp filename so np.savez* does not append an extra .npz
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    if compress:
        np.savez_compressed(tmp, **arrays)
    else:
        np.savez(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as verify:
        _ = verify.files
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def default_snapshot_steps(total_steps: int, interval_steps: int = 1000) -> list[int]:
    """Return sorted snapshot steps [0, interval, ..., total_steps] including 0 and final step."""
    total = max(0, int(total_steps))
    interval = max(1, int(interval_steps))
    steps = set(range(0, total + 1, interval))
    steps.add(0)
    steps.add(total)
    return sorted(steps)


def _json_safe_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in summary.items():
        if isinstance(v, np.integer):
            out[str(k)] = int(v)
        elif isinstance(v, np.floating):
            fval = float(v)
            out[str(k)] = fval if np.isfinite(fval) else None
        elif isinstance(v, float):
            out[str(k)] = v if np.isfinite(v) else None
        elif isinstance(v, np.bool_):
            out[str(k)] = bool(v)
        elif isinstance(v, np.ndarray):
            out[str(k)] = v.tolist()
        elif isinstance(v, Path):
            out[str(k)] = str(v)
        else:
            out[str(k)] = v
    return out


def _metrics_to_dataframe(metrics: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(metrics, pd.DataFrame):
        return metrics.copy()
    return pd.DataFrame({k: np.asarray(v) for k, v in metrics.items()})


@dataclass(frozen=True)
class CompletedRunRecord:
    """Metadata and file pointers for a verified COMPLETED run."""

    run_key: str
    run_id: str
    run_dir: Path
    storage_policy: str
    manifest: dict[str, Any]
    summary: dict[str, Any]
    metrics_path: Path
    trajectory_path: Path | None
    snapshots_path: Path | None
    segments_path: Path | None


@dataclass(frozen=True)
class IncompleteRunRecord:
    """Diagnostic record for an uncompleted or checksum-invalid run directory."""

    run_key: str
    run_dir: Path
    reason: str
    manifest: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoadedRunsResult:
    """Separated completed vs incomplete runs loaded from an output directory."""

    completed: list[CompletedRunRecord]
    incomplete: list[IncompleteRunRecord]
    completed_count: int
    incomplete_count: int
    summary_df: pd.DataFrame


def load_completed_runs(
    output_root: Path | str,
    experiment_name: str | None = None,
) -> LoadedRunsResult:
    """Scan `<output_root>/runs/*`, strictly validate COMPLETED markers, and separate incomplete runs."""
    root = Path(output_root)
    runs_dir = root / "runs"
    ckpt_mgr = CheckpointManager(root)

    completed: list[CompletedRunRecord] = []
    incomplete: list[IncompleteRunRecord] = []
    summary_rows: list[dict[str, Any]] = []

    if not runs_dir.is_dir():
        return LoadedRunsResult(
            completed=[],
            incomplete=[],
            completed_count=0,
            incomplete_count=0,
            summary_df=pd.DataFrame(),
        )

    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        run_key = run_dir.name
        manifest_path = run_dir / "manifest.json"
        manifest: dict[str, Any] | None = None
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = None

        if experiment_name is not None and manifest is not None:
            exp_cfg_name = (
                manifest.get("config", {}).get("experiment", {}).get("name")
            )
            if exp_cfg_name != experiment_name:
                continue

        if not ckpt_mgr.is_completed_valid(run_key):
            if not (run_dir / "COMPLETED").is_file():
                reason = "missing_COMPLETED"
            elif manifest is None:
                reason = "invalid_or_missing_manifest"
            else:
                reason = "checksum_or_marker_mismatch"
            incomplete.append(
                IncompleteRunRecord(
                    run_key=run_key,
                    run_dir=run_dir,
                    reason=reason,
                    manifest=manifest,
                )
            )
            continue

        assert manifest is not None
        if experiment_name is not None:
            exp_cfg_name = manifest.get("config", {}).get("experiment", {}).get("name")
            if exp_cfg_name != experiment_name:
                continue

        summary_path = run_dir / "summary.json"
        summary: dict[str, Any] = {}
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = {}

        storage_policy = str(
            manifest.get("config", {})
            .get("output", {})
            .get("storage_policy", "sweep_compact")
        )
        traj_path = run_dir / "trajectory.npz"
        snap_path = run_dir / "snapshots.npz"
        seg_path = run_dir / "segments.csv"
        metrics_path = run_dir / "metrics.csv"

        rec = CompletedRunRecord(
            run_key=run_key,
            run_id=str(manifest.get("run_id", run_key)),
            run_dir=run_dir,
            storage_policy=storage_policy,
            manifest=manifest,
            summary=summary,
            metrics_path=metrics_path,
            trajectory_path=traj_path if traj_path.is_file() else None,
            snapshots_path=snap_path if snap_path.is_file() else None,
            segments_path=seg_path if seg_path.is_file() else None,
        )
        completed.append(rec)

        row = dict(summary)
        row.setdefault("run_key", rec.run_key)
        row.setdefault("run_id", rec.run_id)
        row.setdefault("master_seed", manifest.get("master_seed"))
        row.setdefault("backend", manifest.get("backend"))
        row.setdefault("storage_policy", storage_policy)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame()
    return LoadedRunsResult(
        completed=completed,
        incomplete=incomplete,
        completed_count=len(completed),
        incomplete_count=len(incomplete),
        summary_df=summary_df,
    )


class StorageManager:
    """Writes simulation outputs atomically according to representative_full / sweep_compact policies."""

    def __init__(self, output_root: Path | str) -> None:
        self.output_root = Path(output_root)
        self.checkpoint_manager = CheckpointManager(self.output_root)

    def write_run(
        self,
        *,
        run_key: str,
        run_id: str,
        manifest: dict[str, Any],
        storage_policy: str,
        metrics: pd.DataFrame | Mapping[str, Any],
        summary: Mapping[str, Any],
        final_x: NDArray[np.float64],
        final_u: NDArray[np.float64],
        speeds: NDArray[np.float64],
        final_step: int,
        x_traj: NDArray[np.float64] | None = None,
        u_traj: NDArray[np.float64] | None = None,
        snapshots: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
        rng_state: SwarmRNG
        | tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]]
        | None = None,
        segment_summaries: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
        compress_npz: bool = True,
    ) -> Path:
        """Atomically persist run artifacts under `<output_root>/runs/<run_key>/` and commit COMPLETED."""
        if storage_policy not in {"representative_full", "sweep_compact"}:
            raise ValueError(
                f"storage_policy must be 'representative_full' or 'sweep_compact', got {storage_policy!r}"
            )

        run_dir = self.checkpoint_manager.run_dir(run_key)
        run_dir.mkdir(parents=True, exist_ok=True)
        required_files: list[str] = []

        metrics_df = _metrics_to_dataframe(metrics)
        metrics_csv = run_dir / "metrics.csv"
        _atomic_write_csv(metrics_csv, metrics_df)
        required_files.append("metrics.csv")

        summary_clean = _json_safe_summary(summary)
        summary_clean.setdefault("run_key", str(run_key))
        summary_clean.setdefault("run_id", str(run_id))
        summary_json = run_dir / "summary.json"
        _atomic_write_json(summary_json, summary_clean)
        required_files.append("summary.json")

        summary_parquet = run_dir / "summary.parquet"
        _atomic_write_parquet(summary_parquet, pd.DataFrame([summary_clean]))
        required_files.append("summary.parquet")

        rng_arrays: dict[str, NDArray[Any]] = {}
        if isinstance(rng_state, SwarmRNG):
            rng_arrays["numpy_rng_json_bytes"] = np.frombuffer(
                rng_state.to_json_str().encode("utf-8"), dtype=np.uint8
            ).copy()
        elif isinstance(rng_state, tuple) and len(rng_state) == 3:
            rng_arrays["jax_init_key_data"] = np.asarray(rng_state[0], dtype=np.uint32)
            rng_arrays["jax_base_noise_key_data"] = np.asarray(rng_state[1], dtype=np.uint32)
            rng_arrays["jax_ext_key_data"] = np.asarray(rng_state[2], dtype=np.uint32)

        if storage_policy == "representative_full":
            metrics_parquet = run_dir / "metrics.parquet"
            _atomic_write_parquet(metrics_parquet, metrics_df)
            required_files.append("metrics.parquet")

            if x_traj is None or u_traj is None:
                raise ValueError(
                    "representative_full storage policy requires non-null x_traj and u_traj"
                )
            x_traj_arr = np.asarray(x_traj, dtype=np.float64)
            u_traj_arr = np.asarray(u_traj, dtype=np.float64)
            steps_arr = np.arange(x_traj_arr.shape[0], dtype=np.int64)
            traj_payload: dict[str, NDArray[Any]] = {
                "x": x_traj_arr,
                "u": u_traj_arr,
                "speeds": np.asarray(speeds, dtype=np.float64),
                "steps": steps_arr,
                **rng_arrays,
            }
            traj_path = run_dir / "trajectory.npz"
            _atomic_write_npz(traj_path, traj_payload, compress=compress_npz)
            required_files.append("trajectory.npz")

            if snapshots:
                sorted_steps = sorted(int(s) for s in snapshots)
                snap_payload: dict[str, NDArray[Any]] = {
                    "x_final": np.asarray(final_x, dtype=np.float64),
                    "u_final": np.asarray(final_u, dtype=np.float64),
                    "speeds": np.asarray(speeds, dtype=np.float64),
                    "final_step": np.asarray(int(final_step), dtype=np.int64),
                    "snapshot_steps": np.asarray(sorted_steps, dtype=np.int64),
                    "snapshot_x": np.stack(
                        [np.asarray(snapshots[s][0], dtype=np.float64) for s in sorted_steps],
                        axis=0,
                    ),
                    "snapshot_u": np.stack(
                        [np.asarray(snapshots[s][1], dtype=np.float64) for s in sorted_steps],
                        axis=0,
                    ),
                    **rng_arrays,
                }
                _atomic_write_npz(run_dir / "snapshots.npz", snap_payload, compress=compress_npz)
                required_files.append("snapshots.npz")
        else:
            sorted_steps = sorted(int(s) for s in snapshots) if snapshots else []
            n_agents = int(np.asarray(final_x).shape[0])
            if sorted_steps and snapshots is not None:
                snap_x = np.stack(
                    [np.asarray(snapshots[s][0], dtype=np.float64) for s in sorted_steps],
                    axis=0,
                )
                snap_u = np.stack(
                    [np.asarray(snapshots[s][1], dtype=np.float64) for s in sorted_steps],
                    axis=0,
                )
            else:
                snap_x = np.zeros((0, n_agents, 3), dtype=np.float64)
                snap_u = np.zeros((0, n_agents, 3), dtype=np.float64)

            snap_payload = {
                "x_final": np.asarray(final_x, dtype=np.float64),
                "u_final": np.asarray(final_u, dtype=np.float64),
                "speeds": np.asarray(speeds, dtype=np.float64),
                "final_step": np.asarray(int(final_step), dtype=np.int64),
                "snapshot_steps": np.asarray(sorted_steps, dtype=np.int64),
                "snapshot_x": snap_x,
                "snapshot_u": snap_u,
                **rng_arrays,
            }
            snap_path = run_dir / "snapshots.npz"
            _atomic_write_npz(snap_path, snap_payload, compress=compress_npz)
            required_files.append("snapshots.npz")

        if segment_summaries is not None:
            seg_df = (
                segment_summaries.copy()
                if isinstance(segment_summaries, pd.DataFrame)
                else pd.DataFrame(list(segment_summaries))
            )
            _atomic_write_csv(run_dir / "segments.csv", seg_df)
            _atomic_write_parquet(run_dir / "segments.parquet", seg_df)
            required_files.extend(["segments.csv", "segments.parquet"])

        self.checkpoint_manager.commit_completed(
            run_key=run_key,
            run_id=run_id,
            manifest=manifest,
            required_files=required_files,
        )
        return run_dir

    def load_completed_runs(self, experiment_name: str | None = None) -> LoadedRunsResult:
        return load_completed_runs(self.output_root, experiment_name=experiment_name)
