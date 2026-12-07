"""Run manifest schema, lockfile/source snapshot hashes, and deterministic run_key."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from swarmscope.config import ResolvedConfig, validate_and_resolve_config

PROTOCOL_VERSION = "1.0.0"


def find_project_root(start: Path | str | None = None) -> Path:
    """Locate the SwarmScope repository root containing pyproject.toml/uv.lock."""
    cur = Path(__file__).resolve().parent if start is None else Path(start).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    return Path.cwd().resolve()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _to_plain_json_value(obj: Any) -> Any:
    if isinstance(obj, DictConfig):
        return _to_plain_json_value(OmegaConf.to_container(obj, resolve=True))
    if isinstance(obj, dict):
        return {str(k): _to_plain_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_json_value(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def compute_uv_lock_sha256(root: Path | str | None = None) -> str:
    """Compute SHA-256 hex digest of uv.lock at the repository root."""
    repo_root = find_project_root(root)
    lock_path = repo_root / "uv.lock"
    if not lock_path.is_file():
        raise FileNotFoundError(f"uv.lock not found at {lock_path}")
    h = hashlib.sha256()
    with lock_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_source_snapshot_sha256(root: Path | str | None = None) -> str:
    """Compute deterministic SHA-256 over all sorted .py and .yaml files in src/ and configs/."""
    repo_root = find_project_root(root)
    files: list[Path] = []
    for sub in ("src", "configs"):
        sub_dir = repo_root / sub
        if not sub_dir.is_dir():
            continue
        for p in sub_dir.rglob("*"):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts:
                continue
            if p.suffix in {".py", ".yaml"}:
                files.append(p)

    files.sort(key=lambda p: p.relative_to(repo_root).as_posix())
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(repo_root).as_posix().encode("utf-8")
        data = p.read_bytes()
        h.update(rel)
        h.update(b"\x00")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\x00")
        h.update(data)
    return h.hexdigest()


def _extract_resolved_and_raw(
    cfg: ResolvedConfig | DictConfig | dict[str, Any],
) -> tuple[ResolvedConfig, dict[str, Any]]:
    if isinstance(cfg, ResolvedConfig):
        return cfg, _to_plain_json_value(cfg.raw_dict)
    resolved = validate_and_resolve_config(cfg)
    return resolved, _to_plain_json_value(resolved.raw_dict)


def compute_run_key(
    cfg: ResolvedConfig | DictConfig | dict[str, Any],
    *,
    replicate_id: int = 0,
    extra_key: Any = None,
    source_snapshot_sha256: str | None = None,
    root: Path | str | None = None,
) -> str:
    """Compute deterministic SHA-256 run_key from canonical config, protocol, seed/replicate, backend, and source hash."""
    resolved, raw_dict = _extract_resolved_and_raw(cfg)
    src_hash = (
        compute_source_snapshot_sha256(root)
        if source_snapshot_sha256 is None
        else str(source_snapshot_sha256)
    )
    canonical_cfg = {
        k: v
        for k, v in raw_dict.items()
        if k not in {"run_id", "output_dir"}
    }
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "config": canonical_cfg,
        "replicate_id": int(replicate_id),
        "backend": resolved.backend.name,
        "source_snapshot_sha256": src_hash,
        "extra_key": _to_plain_json_value(extra_key),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _detect_device_description(backend_name: str, requested_device: str) -> tuple[str, str]:
    import jax

    jax_version = str(jax.__version__)
    if backend_name == "numpy":
        return f"cpu:{platform.processor() or platform.machine()}", jax_version

    try:
        from swarmscope.core.jax_backend import resolve_jax_device

        dev = resolve_jax_device(requested_device)
        desc = f"{dev.platform}:{getattr(dev, 'device_kind', str(dev))}"
    except Exception as exc:  # pragma: no cover - fallback when device probe fails
        desc = f"{requested_device}(unavailable:{exc})"
    return desc, jax_version


class ManifestBuilder:
    """Builds canonical SwarmScope run manifests conforming to protocol v1.0.0."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = find_project_root(root)
        self._uv_lock_sha256: str | None = None
        self._source_snapshot_sha256: str | None = None

    @property
    def uv_lock_sha256(self) -> str:
        if self._uv_lock_sha256 is None:
            self._uv_lock_sha256 = compute_uv_lock_sha256(self.root)
        return self._uv_lock_sha256

    @property
    def source_snapshot_sha256(self) -> str:
        if self._source_snapshot_sha256 is None:
            self._source_snapshot_sha256 = compute_source_snapshot_sha256(self.root)
        return self._source_snapshot_sha256

    def build(
        self,
        cfg: ResolvedConfig | DictConfig | dict[str, Any],
        *,
        run_id: str | None = None,
        run_key: str | None = None,
        replicate_id: int = 0,
        pair_id: str | None = None,
        shared_stream_id: str | None = None,
        extra_key: Any = None,
        rng_streams: dict[str, Any] | None = None,
        device_description: str | None = None,
        init_info: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved, raw_dict = _extract_resolved_and_raw(cfg)
        src_hash = self.source_snapshot_sha256
        lock_hash = self.uv_lock_sha256

        resolved_run_key = (
            compute_run_key(
                resolved,
                replicate_id=replicate_id,
                extra_key=extra_key,
                source_snapshot_sha256=src_hash,
                root=self.root,
            )
            if run_key is None
            else str(run_key)
        )
        resolved_run_id = (
            run_id
            if run_id is not None
            else (
                resolved.run_id
                if resolved.run_id is not None
                else f"{resolved.experiment.name}_{resolved_run_key[:12]}"
            )
        )
        resolved_pair_id = pair_id if pair_id is not None else resolved.pair_id

        dev_desc, jax_ver = _detect_device_description(
            resolved.backend.name, resolved.backend.device
        )
        if device_description is not None:
            dev_desc = str(device_description)

        if rng_streams is None:
            rng_streams_payload: dict[str, Any] = {
                "init_rng": f"seed:{resolved.master_seed}:stream0:init_rng",
                "noise_rng": f"seed:{resolved.master_seed}:stream1:noise_rng",
                "extension_rng": f"seed:{resolved.master_seed}:stream2:extension_rng",
            }
        else:
            rng_streams_payload = _to_plain_json_value(rng_streams)

        manifest: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "run_id": str(resolved_run_id),
            "run_key": str(resolved_run_key),
            "pair_id": resolved_pair_id,
            "shared_stream_id": shared_stream_id,
            "replicate_id": int(replicate_id),
            "config": raw_dict,
            "noise_sampler": resolved.model.noise_sampler,
            "units": asdict(resolved.model.units),
            "zone_widths": {
                "r_r": resolved.model.r_r,
                "delta_r_o": resolved.model.delta_r_o,
                "delta_r_a": resolved.model.delta_r_a,
            },
            "outer_radii": {
                "r_r": resolved.model.r_r,
                "r_o": resolved.model.r_o,
                "r_a": resolved.model.r_a,
            },
            "master_seed": int(resolved.master_seed),
            "rng_streams": rng_streams_payload,
            "backend": resolved.backend.name,
            "precision": resolved.backend.precision,
            "device": dev_desc,
            "jax_version": jax_ver,
            "numpy_version": str(np.__version__),
            "uv_lock_sha256": lock_hash,
            "source_snapshot_sha256": src_hash,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if init_info is not None:
            manifest["initialization_info"] = _to_plain_json_value(init_info)
        if extra is not None:
            manifest["extra"] = _to_plain_json_value(extra)
        return manifest
