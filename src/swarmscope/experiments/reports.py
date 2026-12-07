"""Facade for automated Markdown, JSON, and figure report generators (Gates 2/4 & Phases 1-2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from swarmscope.config import ResolvedConfig
from swarmscope.experiments.report_helpers import (
    COUZIN2002_REFERENCE,
    _atomic_write_json,
    _atomic_write_text,
    _is_extended_record,
    _json_clean,
    _load_segments_for_experiment,
    _read_representative_frame,
    _render_representative_record,
)
from swarmscope.experiments.report_phase1 import report_phase1
from swarmscope.experiments.report_phase2 import (
    report_fig3_grid,
    report_fig4_diagnostic_ro5,
    report_fig4_hysteresis,
    report_noise_boundary_compare,
    report_phase2,
)


def generate_report(
    cfg: ResolvedConfig,
    output_root: Path | str | None = None,
    reports_dir: Path | str = "reports",
) -> dict[str, Any]:
    """Dispatch report generation according to `cfg.experiment.name` / `cfg.experiment.kind`."""
    root = Path(cfg.output_dir if output_root is None else output_root)
    rep_dir = Path(reports_dir)
    name = cfg.experiment.name

    if name == "gate2_backend_consistency":
        from swarmscope.experiments.benchmark import run_gate2_consistency

        return run_gate2_consistency(
            output_report_path=rep_dir / "gate2_backend_consistency.md",
            seed=cfg.master_seed,
        )

    if name == "gate4_benchmark":
        from swarmscope.experiments.benchmark import run_gate4_benchmark

        return run_gate4_benchmark(
            output_report_path=rep_dir / "gate4_benchmark.md",
            seed=cfg.master_seed,
        )

    if name in {"phase1_coarse", "phase1_formal", "phase1"}:
        return report_phase1(output_root=root, reports_dir=rep_dir)

    if name == "fig3_grid":
        return report_fig3_grid(output_root=root, reports_dir=rep_dir)

    if name in {"fig4_hysteresis", "fig4_path_controls"}:
        return report_fig4_hysteresis(output_root=root, reports_dir=rep_dir)

    if name == "noise_boundary_compare":
        return report_noise_boundary_compare(output_root=root, reports_dir=rep_dir)

    if name == "phase2":
        return report_phase2(output_root=root, reports_dir=rep_dir)

    raise ValueError(f"Unsupported report target experiment.name={name!r}")


__all__ = [
    "COUZIN2002_REFERENCE",
    "generate_report",
    "report_fig3_grid",
    "report_fig4_diagnostic_ro5",
    "report_fig4_hysteresis",
    "report_noise_boundary_compare",
    "report_phase1",
    "report_phase2",
    "_atomic_write_json",
    "_atomic_write_text",
    "_is_extended_record",
    "_json_clean",
    "_load_segments_for_experiment",
    "_read_representative_frame",
    "_render_representative_record",
]
