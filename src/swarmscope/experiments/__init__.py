"""Experiment manifests, storage, atomic checkpointing, and benchmarks."""

from __future__ import annotations

from typing import Any

from swarmscope.experiments.checkpoint import (
    CheckpointData,
    CheckpointManager,
    group_for_vmap_resume,
    resolve_run_id,
)
from swarmscope.experiments.manifest import (
    PROTOCOL_VERSION,
    ManifestBuilder,
    compute_run_key,
    compute_source_snapshot_sha256,
    compute_uv_lock_sha256,
)
from swarmscope.experiments.storage import (
    CompletedRunRecord,
    IncompleteRunRecord,
    LoadedRunsResult,
    StorageManager,
    default_snapshot_steps,
    load_completed_runs,
)


_REPORT_EXPORTS = {
    "COUZIN2002_REFERENCE",
    "generate_report",
    "report_fig3_grid",
    "report_fig4_diagnostic_ro5",
    "report_fig4_hysteresis",
    "report_noise_boundary_compare",
}


def __getattr__(name: str) -> Any:
    if name in {"run_gate2_consistency", "run_gate4_benchmark"}:
        from swarmscope.experiments import benchmark

        return getattr(benchmark, name)
    if name in _REPORT_EXPORTS:
        from swarmscope.experiments import reports

        return getattr(reports, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "COUZIN2002_REFERENCE",
    "CheckpointData",
    "CheckpointManager",
    "CompletedRunRecord",
    "IncompleteRunRecord",
    "LoadedRunsResult",
    "ManifestBuilder",
    "PROTOCOL_VERSION",
    "StorageManager",
    "compute_run_key",
    "compute_source_snapshot_sha256",
    "compute_uv_lock_sha256",
    "default_snapshot_steps",
    "generate_report",
    "group_for_vmap_resume",
    "load_completed_runs",
    "report_fig3_grid",
    "report_fig4_diagnostic_ro5",
    "report_fig4_hysteresis",
    "report_noise_boundary_compare",
    "resolve_run_id",
    "run_gate2_consistency",
    "run_gate4_benchmark",
]
