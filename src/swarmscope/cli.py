"""SwarmScope command-line interface (run, sweep, compare, report, replay)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

os.environ.setdefault("MPLBACKEND", "Agg")

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from swarmscope.config import ResolvedConfig, validate_and_resolve_config
from swarmscope.experiments.manifest import find_project_root

_VALID_SUBCOMMANDS = ("run", "sweep", "compare", "report", "replay")
_VIRTUAL_EXPERIMENTS = {
    "gate2_backend_consistency",
    "gate4_benchmark",
    "phase1",
    "phase2",
    "vision_controls",
}


def _json_print(payload: Any) -> None:
    def _default(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        try:
            import numpy as np
            import pandas as pd

            if isinstance(obj, pd.DataFrame):
                return {"rows": int(len(obj)), "columns": list(obj.columns)}
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                v = float(obj)
                return v if np.isfinite(v) else None
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except Exception:
            pass
        return str(obj)

    print(json.dumps(payload, indent=2, default=_default))


def _compose_config(
    overrides: Sequence[str],
    *,
    config_dir: Path | None = None,
) -> tuple[ResolvedConfig, str | None]:
    root = find_project_root()
    cfg_dir = (root / "configs").resolve() if config_dir is None else Path(config_dir).resolve()

    filtered_overrides: list[str] = []
    virtual_exp: str | None = None
    reports_dir_override: str | None = None

    for ov in overrides:
        if ov.startswith("experiment="):
            exp_val = ov.split("=", 1)[1].strip()
            yaml_candidate = cfg_dir / "experiment" / f"{exp_val}.yaml"
            if not yaml_candidate.is_file() and exp_val in _VIRTUAL_EXPERIMENTS:
                virtual_exp = exp_val
                continue
        if ov.startswith("reports_dir=") or ov.startswith("+reports_dir="):
            reports_dir_override = ov.split("=", 1)[1].strip()
            continue
        filtered_overrides.append(ov)

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(cfg_dir)):
        dict_cfg = compose(config_name="config", overrides=filtered_overrides)

    raw = OmegaConf.to_container(dict_cfg, resolve=True)
    assert isinstance(raw, dict)
    if virtual_exp is not None:
        raw["experiment"]["name"] = virtual_exp
        raw["experiment"]["kind"] = virtual_exp

    resolved = validate_and_resolve_config(raw)
    return resolved, reports_dir_override


def _handle_run(cfg: ResolvedConfig) -> int:
    from swarmscope.experiments.runner import run_fig3_pilot, run_single

    if cfg.experiment.kind == "pilot" and cfg.run_id is None:
        pilot_res = run_fig3_pilot(cfg)
        df = pilot_res["summary_df"]
        valid_rows = df[~df["init_failed"]] if not df.empty else df
        first_run_id = str(valid_rows.iloc[0]["run_id"]) if len(valid_rows) else None
        first_run_key = str(valid_rows.iloc[0]["run_key"]) if len(valid_rows) else None
        first_run_dir = (
            str(Path(cfg.output_dir) / "runs" / first_run_key)
            if first_run_key is not None
            else None
        )
        _json_print(
            {
                "command": "run",
                "experiment": cfg.experiment.name,
                "run_id": first_run_id,
                "run_key": first_run_key,
                "run_dir": first_run_dir,
                "recommended_radius": pilot_res["recommended_radius"],
                "total_trials": pilot_res["total_trials"],
                "init_failed_count": pilot_res["init_failed_count"],
                "pilot_summary_csv": pilot_res["csv_path"],
                "pilot_summary_json": pilot_res["json_path"],
            }
        )
        return 0

    res = run_single(cfg)
    _json_print(
        {
            "command": "run",
            "experiment": cfg.experiment.name,
            "run_id": res.run_id,
            "run_key": res.run_key,
            "run_dir": str(res.run_dir),
            "skipped": res.skipped,
            "summary": res.summary,
        }
    )
    return 0


def _handle_sweep(cfg: ResolvedConfig) -> int:
    from swarmscope.experiments.sweeps import run_sweep

    res = run_sweep(cfg)
    printable = {k: v for k, v in res.items() if k not in {"summary_df", "segments_df", "restarts_df", "dwell2x_summary_df", "dwell2x_segments_df"}}
    printable["command"] = "sweep"
    _json_print(printable)
    return 0


def _handle_compare(cfg: ResolvedConfig) -> int:
    from swarmscope.experiments.controls import (
        run_fig4_path_controls,
        run_noise_boundary_compare,
        run_vision_controls,
    )

    name = cfg.experiment.name
    kind = cfg.experiment.kind
    if kind == "vision_controls" or name == "vision_controls":
        run_vision_controls(cfg)
        return 0
    if kind == "noise_compare" or name == "noise_boundary_compare":
        res = run_noise_boundary_compare(cfg)
    elif kind == "path_controls" or name == "fig4_path_controls":
        res = run_fig4_path_controls(cfg)
    else:
        raise ValueError(
            f"Unsupported compare target experiment.name={name!r}, kind={kind!r}"
        )

    printable = {
        k: v
        for k, v in res.items()
        if k
        not in {
            "summary_df",
            "restarts_df",
            "dwell2x_summary_df",
            "dwell2x_segments_df",
        }
    }
    printable["command"] = "compare"
    _json_print(printable)
    return 0


def _handle_report(cfg: ResolvedConfig, reports_dir: str) -> int:
    from swarmscope.experiments.reports import generate_report

    res = generate_report(cfg, reports_dir=reports_dir)
    printable = {
        k: v
        for k, v in res.items()
        if not isinstance(v, dict) or k in {"totals", "figures", "statistical_check"}
    }
    for k in ("report_path", "summary_json_path", "passed", "max_abs_err"):
        if k in res:
            printable[k] = res[k]
    printable["command"] = "report"
    printable["experiment"] = cfg.experiment.name
    _json_print(printable)
    return 0


def _handle_replay(cfg: ResolvedConfig) -> int:
    from swarmscope.visualization.replay import replay_run

    if not cfg.run_id:
        raise ValueError("`swarmscope replay` requires `run_id=<RUN_ID>`")
    res = replay_run(cfg.run_id, output_root=cfg.output_dir)
    res["command"] = "replay"
    _json_print(res)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(
            "Usage: swarmscope <run|sweep|compare|report|replay> [hydra_overrides...]",
            file=sys.stdout,
        )
        return 0 if args else 2

    subcommand = args[0]
    if subcommand not in _VALID_SUBCOMMANDS:
        print(
            f"Unknown subcommand {subcommand!r}. Expected one of {_VALID_SUBCOMMANDS}.",
            file=sys.stderr,
        )
        return 2

    overrides = args[1:]
    cfg, reports_dir_override = _compose_config(overrides)
    reports_dir = "reports" if reports_dir_override is None else reports_dir_override

    if subcommand == "run":
        return _handle_run(cfg)
    if subcommand == "sweep":
        return _handle_sweep(cfg)
    if subcommand == "compare":
        return _handle_compare(cfg)
    if subcommand == "report":
        return _handle_report(cfg, reports_dir=reports_dir)
    if subcommand == "replay":
        return _handle_replay(cfg)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
