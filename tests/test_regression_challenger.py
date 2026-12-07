"""Regression tests authored by Gate 2 Challenger for uncovered bugs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from swarmscope import cli


class TestChallengerRegressions:
    def test_hysteresis_jax_metrics_has_unique_step_zero_no_duplicate(
        self, tmp_path: Path, capsys
    ) -> None:
        """Regression: JAX fig4_hysteresis must not duplicate step=0 in metrics.csv."""
        out_dir = tmp_path / "hyst_jax"
        rc = cli.main(
            [
                "sweep",
                "experiment=fig4_hysteresis",
                "backend=jax",
                "model.N=10",
                "experiment.steps_per_segment=10",
                "experiment.num_paths=1",
                "experiment.r_o_step=1.5",
                "experiment.steady_tail_steps=5",
                "analysis.steady_window_steps=20",
                "analysis.turnover_lag_steps=5",
                "analysis.turnover_knn=4",
                f"output_dir={out_dir}",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        # 5 segments ([1.0, 2.5, 4.0, 2.5, 1.0]) * 10 steps = 50 steps -> 51 rows (0..50)
        expected_steps = payload["segments_per_path"] * payload["steps_per_segment"]
        summary_df = pd.read_parquet(payload["summary_parquet"])
        rk = str(summary_df["run_key"].iloc[0])
        metrics_df = pd.read_csv(out_dir / "runs" / rk / "metrics.csv")

        assert metrics_df["step"].is_unique, (
            f"Duplicate step indices in JAX hysteresis metrics.csv: "
            f"{metrics_df['step'].value_counts().head(3).to_dict()}"
        )
        assert len(metrics_df) == expected_steps + 1

    def test_numpy_backend_cli_does_not_initialize_jax_cuda(self, tmp_path: Path) -> None:
        """Regression: backend=numpy must not eagerly initialize JAX/CUDA on startup."""
        out_dir = tmp_path / "np_only"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["DISPLAY"] = ""
        env["MPLBACKEND"] = "Agg"
        env["CUDA_VISIBLE_DEVICES"] = ""

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "swarmscope.cli",
                "run",
                "backend=numpy",
                "output=sweep_compact",
                "model.N=8",
                "experiment.steps=5",
                "run_id=np_no_jax_cuda",
                f"output_dir={out_dir}",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
        assert "Jax plugin configuration error" not in proc.stderr
        assert "CUDA_ERROR" not in proc.stderr
