"""Run-key deduplication, file locking, pickle-free atomic checkpointing, and _index."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from swarmscope.core.integrator import RingBufferState
from swarmscope.core.rng import SwarmRNG


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _encode_utf8_bytes(text: str) -> NDArray[np.uint8]:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()


def _decode_utf8_bytes(arr: NDArray[np.uint8]) -> str:
    return bytes(np.asarray(arr, dtype=np.uint8).tobytes()).decode("utf-8")


@dataclass
class CheckpointData:
    """Deserialized pickle-free checkpoint payload."""

    run_key: str
    step: int
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    speeds: NDArray[np.float64]
    backend: str
    rng: SwarmRNG | None = None
    jax_key_data: tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]] | None = None
    ring_buffer: RingBufferState | None = None
    hysteresis_branch: str | None = None
    hysteresis_index: int | None = None
    metric_history: dict[str, NDArray[Any]] | None = None
    extra: dict[str, NDArray[Any]] = field(default_factory=dict)

    def restore_jax_keys(self) -> tuple[Any, Any, Any] | None:
        if self.jax_key_data is None:
            return None
        from swarmscope.core.jax_backend import deserialize_jax_key

        return (
            deserialize_jax_key(self.jax_key_data[0]),
            deserialize_jax_key(self.jax_key_data[1]),
            deserialize_jax_key(self.jax_key_data[2]),
        )


def resolve_run_id(output_root: Path | str, run_id: str) -> Path | None:
    """Resolve a run_id via outputs/_index/<run_id>.json, falling back to manifest.json scan."""
    root = Path(output_root)
    index_path = root / "_index" / f"{run_id}.json"
    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            run_dir_raw = data.get("run_dir")
            if run_dir_raw:
                candidate = Path(run_dir_raw)
                if candidate.is_dir():
                    return candidate
            run_key = data.get("run_key")
            if run_key:
                candidate2 = root / "runs" / str(run_key)
                if candidate2.is_dir():
                    return candidate2
        except (OSError, json.JSONDecodeError):
            pass

    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return None
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("run_id") == run_id:
                return manifest_path.parent
        except (OSError, json.JSONDecodeError):
            continue
    return None


class CheckpointManager:
    """Manages per-run_key locking, pickle-free atomic checkpoints, and COMPLETED commits."""

    def __init__(self, output_root: Path | str) -> None:
        self.output_root = Path(output_root)
        self.runs_dir = self.output_root / "runs"
        self.index_dir = self.output_root / "_index"
        self._locks: dict[str, Any] = {}

    def run_dir(self, run_key: str) -> Path:
        return self.runs_dir / str(run_key)

    def checkpoint_path(self, run_key: str) -> Path:
        return self.run_dir(run_key) / "checkpoint.npz"

    def completed_path(self, run_key: str) -> Path:
        return self.run_dir(run_key) / "COMPLETED"

    def manifest_path(self, run_key: str) -> Path:
        return self.run_dir(run_key) / "manifest.json"

    def is_completed_valid(self, run_key: str) -> bool:
        """Return True iff COMPLETED marker exists and all recorded checksums + manifest match."""
        rdir = self.run_dir(run_key)
        comp_file = rdir / "COMPLETED"
        manifest_file = rdir / "manifest.json"
        if not comp_file.is_file() or not manifest_file.is_file():
            return False
        try:
            marker = json.loads(comp_file.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        if marker.get("run_key") != run_key or manifest.get("run_key") != run_key:
            return False
        checksums = marker.get("checksums")
        if not isinstance(checksums, dict) or "manifest.json" not in checksums:
            return False
        for rel_path, expected_hash in checksums.items():
            target = rdir / str(rel_path)
            if not target.is_file():
                return False
            if _sha256_file(target) != str(expected_hash):
                return False
        return True

    def _has_valid_checkpoint(self, run_key: str) -> bool:
        ckpt_file = self.checkpoint_path(run_key)
        if not ckpt_file.is_file():
            return False
        try:
            with np.load(ckpt_file, allow_pickle=False) as data:
                for req in ("step", "x", "u", "speeds"):
                    if req not in data.files:
                        return False
                _ = int(data["step"].item())
        except Exception:
            return False
        return True

    def peek_status(self, run_key: str) -> str:
        """Inspect status ('skip', 'resume', or 'run') without acquiring a lock."""
        if self.is_completed_valid(run_key):
            return "skip"
        if self._has_valid_checkpoint(run_key):
            return "resume"
        return "run"

    def acquire_lock(self, run_key: str) -> None:
        """Acquire exclusive fcntl.flock on <run_dir>/.lock for this run_key."""
        if run_key in self._locks:
            return
        rdir = self.run_dir(run_key)
        rdir.mkdir(parents=True, exist_ok=True)
        lock_file = rdir / ".lock"
        fp = lock_file.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        except Exception:
            fp.close()
            raise
        self._locks[run_key] = fp

    def release_lock(self, run_key: str) -> None:
        """Release fcntl.flock held for `run_key`, if any."""
        fp = self._locks.pop(run_key, None)
        if fp is not None:
            try:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            finally:
                fp.close()

    def release_all_locks(self) -> None:
        for rk in list(self._locks):
            self.release_lock(rk)

    def claim_or_skip(self, run_key: str) -> str:
        """Return 'skip' if valid COMPLETED exists; else acquire lock and return 'resume' or 'run'."""
        if self.is_completed_valid(run_key):
            return "skip"
        self.acquire_lock(run_key)
        if self.is_completed_valid(run_key):
            self.release_lock(run_key)
            return "skip"
        if self._has_valid_checkpoint(run_key):
            return "resume"
        return "run"

    def save_checkpoint(
        self,
        run_key: str,
        *,
        step: int,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
        speeds: NDArray[np.float64],
        backend: str = "numpy",
        rng_state: SwarmRNG
        | tuple[Any, Any, Any]
        | dict[str, Any]
        | None = None,
        ring_buffer: RingBufferState | Any | None = None,
        hysteresis_branch: str | None = None,
        hysteresis_index: int | None = None,
        metric_history: dict[str, Sequence[Any] | NDArray[Any]] | None = None,
        extra_arrays: dict[str, NDArray[Any]] | None = None,
    ) -> Path:
        """Save a pickle-free atomic checkpoint via checkpoint.tmp.npz + load check + os.replace."""
        rdir = self.run_dir(run_key)
        rdir.mkdir(parents=True, exist_ok=True)
        ckpt_path = rdir / "checkpoint.npz"
        tmp_path = rdir / "checkpoint.tmp.npz"

        payload: dict[str, NDArray[Any]] = {
            "step": np.asarray(int(step), dtype=np.int64),
            "x": np.asarray(x, dtype=np.float64),
            "u": np.asarray(u, dtype=np.float64),
            "speeds": np.asarray(speeds, dtype=np.float64),
            "backend_bytes": _encode_utf8_bytes(str(backend)),
            "hysteresis_index": np.asarray(
                -1 if hysteresis_index is None else int(hysteresis_index), dtype=np.int64
            ),
        }
        if hysteresis_branch is not None:
            payload["hysteresis_branch_bytes"] = _encode_utf8_bytes(str(hysteresis_branch))

        if isinstance(rng_state, SwarmRNG):
            payload["numpy_rng_json_bytes"] = _encode_utf8_bytes(rng_state.to_json_str())
        elif isinstance(rng_state, tuple) and len(rng_state) == 3:
            from swarmscope.core.jax_backend import serialize_jax_key

            def _as_u32(val: Any) -> NDArray[np.uint32]:
                if isinstance(val, np.ndarray) and val.dtype == np.uint32:
                    return val
                return serialize_jax_key(val)

            payload["jax_init_key_data"] = _as_u32(rng_state[0])
            payload["jax_base_noise_key_data"] = _as_u32(rng_state[1])
            payload["jax_ext_key_data"] = _as_u32(rng_state[2])
        elif isinstance(rng_state, dict):
            if "numpy_rng" in rng_state and isinstance(rng_state["numpy_rng"], SwarmRNG):
                payload["numpy_rng_json_bytes"] = _encode_utf8_bytes(
                    rng_state["numpy_rng"].to_json_str()
                )
            elif "streams" in rng_state and "master_seed" in rng_state:
                payload["numpy_rng_json_bytes"] = _encode_utf8_bytes(
                    json.dumps(rng_state, sort_keys=True, separators=(",", ":"))
                )
            if all(k in rng_state for k in ("init_key", "base_noise_key", "ext_key")):
                from swarmscope.core.jax_backend import serialize_jax_key

                payload["jax_init_key_data"] = serialize_jax_key(rng_state["init_key"])
                payload["jax_base_noise_key_data"] = serialize_jax_key(
                    rng_state["base_noise_key"]
                )
                payload["jax_ext_key_data"] = serialize_jax_key(rng_state["ext_key"])

        if ring_buffer is not None:
            if isinstance(ring_buffer, RingBufferState):
                rb = ring_buffer
            else:
                from swarmscope.core.jax_backend import ring_buffer_to_numpy

                lag_s = int(ring_buffer.x_hist.shape[0])
                n_ag = int(ring_buffer.x_hist.shape[1])
                rb = ring_buffer_to_numpy(ring_buffer, lag_s, n_ag, n_ag)

            payload["rb_lag_steps"] = np.asarray(rb.lag_steps, dtype=np.int64)
            payload["rb_x_hist"] = np.asarray(rb.x_hist, dtype=np.float64)
            payload["rb_d_group_hat_hist"] = np.asarray(rb.d_group_hat_hist, dtype=np.float64)
            payload["rb_valid_mask"] = np.asarray(rb.valid_mask, dtype=bool)
            payload["rb_turnover_sum"] = np.asarray(rb.turnover_sum, dtype=np.float64)
            payload["rb_heading_drift_sum"] = np.asarray(rb.heading_drift_sum, dtype=np.float64)
            payload["rb_turnover_count"] = np.asarray(rb.turnover_count, dtype=np.int64)
            payload["rb_effective_knn"] = np.asarray(rb.effective_knn, dtype=np.int64)

        if metric_history is not None:
            cols = list(metric_history.keys())
            payload["metric_columns_json_bytes"] = _encode_utf8_bytes(json.dumps(cols))
            for col in cols:
                arr = np.asarray(metric_history[col])
                if arr.dtype == object or arr.dtype.kind in {"U", "S"}:
                    payload[f"metric_col_json__{col}"] = _encode_utf8_bytes(
                        json.dumps([str(v) for v in arr.tolist()])
                    )
                else:
                    payload[f"metric_col__{col}"] = arr

        if extra_arrays is not None:
            for k, v in extra_arrays.items():
                payload[f"extra__{k}"] = np.asarray(v)

        np.savez_compressed(tmp_path, **payload)
        # Integrity check (pickle-free) before atomic rename
        with np.load(tmp_path, allow_pickle=False) as verify:
            for req in ("step", "x", "u", "speeds"):
                if req not in verify.files:
                    raise IOError(f"Checkpoint integrity check failed: missing {req}")
            _ = int(verify["step"].item())
            _ = verify["x"].shape
            _ = verify["u"].shape

        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, run_key: str) -> CheckpointData:
        """Load a pickle-free checkpoint from `<output_root>/runs/<run_key>/checkpoint.npz`."""
        ckpt_path = self.checkpoint_path(run_key)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for run_key={run_key}: {ckpt_path}")

        with np.load(ckpt_path, allow_pickle=False) as data:
            step = int(data["step"].item())
            x = np.asarray(data["x"], dtype=np.float64).copy()
            u = np.asarray(data["u"], dtype=np.float64).copy()
            speeds = np.asarray(data["speeds"], dtype=np.float64).copy()
            backend = (
                _decode_utf8_bytes(data["backend_bytes"])
                if "backend_bytes" in data.files
                else "numpy"
            )

            rng_obj: SwarmRNG | None = None
            if "numpy_rng_json_bytes" in data.files:
                rng_obj = SwarmRNG.from_json_str(
                    _decode_utf8_bytes(data["numpy_rng_json_bytes"])
                )

            jax_key_data: tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]] | None = None
            if all(
                k in data.files
                for k in (
                    "jax_init_key_data",
                    "jax_base_noise_key_data",
                    "jax_ext_key_data",
                )
            ):
                jax_key_data = (
                    np.asarray(data["jax_init_key_data"], dtype=np.uint32).copy(),
                    np.asarray(data["jax_base_noise_key_data"], dtype=np.uint32).copy(),
                    np.asarray(data["jax_ext_key_data"], dtype=np.uint32).copy(),
                )

            rb: RingBufferState | None = None
            if "rb_lag_steps" in data.files:
                rb = RingBufferState(
                    lag_steps=int(data["rb_lag_steps"].item()),
                    x_hist=np.asarray(data["rb_x_hist"], dtype=np.float64).copy(),
                    d_group_hat_hist=np.asarray(
                        data["rb_d_group_hat_hist"], dtype=np.float64
                    ).copy(),
                    valid_mask=np.asarray(data["rb_valid_mask"], dtype=bool).copy(),
                    turnover_sum=float(data["rb_turnover_sum"].item()),
                    heading_drift_sum=float(data["rb_heading_drift_sum"].item()),
                    turnover_count=int(data["rb_turnover_count"].item()),
                    effective_knn=int(data["rb_effective_knn"].item()),
                )

            hyst_branch: str | None = (
                _decode_utf8_bytes(data["hysteresis_branch_bytes"])
                if "hysteresis_branch_bytes" in data.files
                else None
            )
            hyst_idx_raw = (
                int(data["hysteresis_index"].item())
                if "hysteresis_index" in data.files
                else -1
            )
            hyst_idx = None if hyst_idx_raw < 0 else hyst_idx_raw

            metric_history: dict[str, NDArray[Any]] | None = None
            if "metric_columns_json_bytes" in data.files:
                cols = json.loads(_decode_utf8_bytes(data["metric_columns_json_bytes"]))
                metric_history = {}
                for col in cols:
                    raw_key = f"metric_col__{col}"
                    json_key = f"metric_col_json__{col}"
                    if raw_key in data.files:
                        metric_history[col] = np.asarray(data[raw_key]).copy()
                    elif json_key in data.files:
                        metric_history[col] = np.asarray(
                            json.loads(_decode_utf8_bytes(data[json_key]))
                        )

            extra: dict[str, NDArray[Any]] = {}
            for key in data.files:
                if key.startswith("extra__"):
                    extra[key[len("extra__") :]] = np.asarray(data[key]).copy()

        return CheckpointData(
            run_key=run_key,
            step=step,
            x=x,
            u=u,
            speeds=speeds,
            backend=backend,
            rng=rng_obj,
            jax_key_data=jax_key_data,
            ring_buffer=rb,
            hysteresis_branch=hyst_branch,
            hysteresis_index=hyst_idx,
            metric_history=metric_history,
            extra=extra,
        )

    def commit_completed(
        self,
        run_key: str,
        run_id: str,
        manifest: dict[str, Any],
        required_files: Sequence[str | Path] = (),
    ) -> Path:
        """Atomically write manifest.json, verify checksums, commit COMPLETED, and write _index/<run_id>.json."""
        rdir = self.run_dir(run_key)
        rdir.mkdir(parents=True, exist_ok=True)
        manifest_file = rdir / "manifest.json"
        _atomic_write_json(manifest_file, manifest)

        checksums: dict[str, str] = {"manifest.json": _sha256_file(manifest_file)}
        for rel in required_files:
            rel_str = Path(rel).as_posix()
            target = rdir / rel_str
            if not target.is_file():
                raise FileNotFoundError(
                    f"Cannot commit COMPLETED for {run_key}: missing required file {target}"
                )
            checksums[rel_str] = _sha256_file(target)

        marker = {
            "protocol_version": manifest.get("protocol_version", "1.0.0"),
            "run_id": str(run_id),
            "run_key": str(run_key),
            "checksums": checksums,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        comp_file = rdir / "COMPLETED"
        _atomic_write_json(comp_file, marker)

        # Lock-free atomic per-run index file
        self.index_dir.mkdir(parents=True, exist_ok=True)
        index_file = self.index_dir / f"{run_id}.json"
        _atomic_write_json(
            index_file,
            {
                "run_id": str(run_id),
                "run_key": str(run_key),
                "run_dir": str(rdir),
            },
        )
        self.release_lock(run_key)
        return comp_file

    def resolve_run_id(self, run_id: str) -> Path | None:
        return resolve_run_id(self.output_root, run_id)


def _extract_task_attr(task: Any, key: str, default: Any = None) -> Any:
    if isinstance(task, dict):
        return task.get(key, default)
    return getattr(task, key, default)


def group_for_vmap_resume(
    tasks: Iterable[Any],
    checkpoint_manager: CheckpointManager,
    *,
    default_chunk_steps: int = 1000,
) -> dict[tuple[int, int], list[tuple[Any, CheckpointData | None]]]:
    """Filter out COMPLETED tasks and group remaining tasks by (checkpoint_step, chunk_steps)."""
    grouped: dict[tuple[int, int], list[tuple[Any, CheckpointData | None]]] = defaultdict(list)

    for task in tasks:
        run_key = str(_extract_task_attr(task, "run_key"))
        total_steps = int(_extract_task_attr(task, "steps"))
        task_chunk = _extract_task_attr(task, "chunk_steps", None)
        stride = int(default_chunk_steps if task_chunk is None else task_chunk)

        status = checkpoint_manager.peek_status(run_key)
        if status == "skip":
            continue

        if status == "resume":
            ckpt = checkpoint_manager.load_checkpoint(run_key)
            ckpt_step = int(ckpt.step)
        else:
            ckpt = None
            ckpt_step = 0

        remaining = total_steps - ckpt_step
        if remaining <= 0:
            grouped[(ckpt_step, 0)].append((task, ckpt))
            continue

        next_chunk = min(stride, remaining)
        grouped[(ckpt_step, next_chunk)].append((task, ckpt))

    return dict(sorted(grouped.items(), key=lambda kv: kv[0]))
