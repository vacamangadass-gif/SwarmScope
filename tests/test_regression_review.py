"""Permanent regression tests for Gate 2 Reviewer findings."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swarmscope import cli
from swarmscope.core.integrator import compute_lag_turnover_and_drift, rollout_numpy
from swarmscope.experiments.analysis import analyze_phase1_formal
from swarmscope.experiments.storage import CompletedRunRecord
from swarmscope.metrics.evaluator import evaluate_window
from swarmscope.metrics.turnover import compute_lag_turnover, compute_turnover_series
from tests.conftest import make_model_cfg, make_state


class TestReviewerRegressions:
    def test_rollout_numpy_without_on_step_accumulates_coincidence_events(self) -> None:
        """Regression 1: FixedParamsDynamics without on_step must still log coincidence_events."""
        cfg = make_model_cfg(N=2, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, speed=3.0, sigma_rad=0.0)
        state = make_state(
            [[0.0, 0.0, 0.0], [1.0e-15, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            normalize_u=False,
        )
        res = rollout_numpy(state, cfg, steps=4, on_step=None)
        assert res.stats.steps_completed == 4
        assert res.stats.total_coincidence_events == 4

    def test_compute_lag_turnover_n_le_1_zero_norm_headings_returns_zero_drift(self) -> None:
        """Regression 2: n <= 1 with zero-norm group headings must return drift 0.0, not pi/2."""
        x1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        zero = np.zeros(3, dtype=np.float64)
        unit_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        unit_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        for dp, dc in ((zero, zero), (zero, unit_x), (unit_x, zero)):
            t, d, k_eff = compute_lag_turnover_and_drift(x1, x1, dp, dc, knn=6)
            assert (t, d, k_eff) == (0.0, 0.0, 0)
            t2, d2, k2 = compute_lag_turnover(x1, x1, dp, dc, knn=6)
            assert (t2, d2, k2) == (0.0, 0.0, 0)

        t_ortho, d_ortho, k_ortho = compute_lag_turnover_and_drift(x1, x1, unit_x, unit_y, knn=6)
        assert t_ortho == 0.0 and k_ortho == 0
        assert d_ortho == pytest.approx(0.5 * math.pi, abs=1e-13)

    def test_evaluate_window_without_step_column_scales_steady_start_by_stride(self) -> None:
        """Regression 3: evaluate_window without 'step' column must use steady_start_idx * stride."""
        rng = np.random.default_rng(2026)
        n_steps = 24
        n_agents = 8
        stride = 2
        x_traj = np.cumsum(rng.normal(0.0, 0.5, size=(n_steps + 1, n_agents, 3)), axis=0)
        g = rng.normal(size=(n_steps + 1, n_agents, 3))
        u_traj = g / np.linalg.norm(g, axis=-1, keepdims=True)

        steps_sub = np.arange(0, n_steps + 1, stride, dtype=np.int64)
        n_frames = len(steps_sub)
        df_with_step = pd.DataFrame(
            {
                "step": steps_sub,
                "P": np.linspace(0.2, 0.9, n_frames),
                "M": np.linspace(0.1, 0.3, n_frames),
                "Rg": np.full(n_frames, 2.0),
                "K": np.ones(n_frames, dtype=np.int64),
                "L": np.ones(n_frames),
            }
        )
        df_no_step = df_with_step.drop(columns=["step"])
        analysis_cfg = {
            "steady_window_steps": 12,
            "turnover_lag_steps": 4,
            "turnover_knn": 4,
            "fragmentation_threshold_frac": 0.5,
        }

        res_no_step = evaluate_window(
            df_no_step, analysis_cfg, x_traj=x_traj, u_traj=u_traj, metric_stride=stride
        )
        # n_frames=13, n_win=12//2=6 -> steady_start_idx=7 -> steady_start_step = 7 * 2 = 14
        expected = compute_turnover_series(
            x_traj, u_traj=u_traj, lag_steps=4, knn=4, steady_start=7 * stride, stride=stride
        )
        unscaled_bug = compute_turnover_series(
            x_traj, u_traj=u_traj, lag_steps=4, knn=4, steady_start=7, stride=stride
        )
        assert res_no_step["turnover_valid"] is True
        assert res_no_step["turnover_count"] == expected["turnover_count"] == 4
        assert res_no_step["turnover_count"] != unscaled_bug["turnover_count"]
        assert res_no_step["turnover_win"] == pytest.approx(expected["turnover_win"], abs=1e-13)
        assert res_no_step["heading_drift_win"] == pytest.approx(
            expected["heading_drift_win"], abs=1e-13
        )

    def test_analyze_phase1_formal_excludes_extended_runs_from_torus_profile(
        self, tmp_path: Path
    ) -> None:
        """Regression 4: analyze_phase1_formal must exclude is_extended=True from torus_radial_profile."""
        n = 20
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
        u_ring = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n)])

        records: list[CompletedRunRecord] = []
        summary_rows: list[dict[str, object]] = []
        specs = [
            ("rk_std_1", False, 2.0),
            ("rk_std_2", False, 2.0),
            ("rk_ext_1", True, 4.0),
        ]
        for rk, is_ext, radius in specs:
            rdir = tmp_path / rk
            rdir.mkdir(parents=True, exist_ok=True)
            x_ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(n)])
            snap_path = rdir / "snapshots.npz"
            np.savez_compressed(snap_path, x_final=x_ring, u_final=u_ring)

            summary = {
                "run_key": rk,
                "candidate_name": "torus",
                "delta_r_o": 2.0,
                "delta_r_a": 12.0,
                "r_r": 1.0,
                "state_label": "torus",
                "is_stable": True,
                "is_extended": is_ext,
                "P_win": 0.1,
                "M_win": 0.9,
                "Rg_win": radius,
                "Rg_cv_win": 0.01,
                "turnover_win": 0.5,
                "heading_drift_win": 0.02,
                "L_win": 1.0,
            }
            summary_rows.append(summary)
            records.append(
                CompletedRunRecord(
                    run_key=rk,
                    run_id=rk,
                    run_dir=rdir,
                    storage_policy="sweep_compact",
                    manifest={"extra": {"extended": is_ext, "candidate_name": "torus"}},
                    summary=summary,
                    metrics_path=rdir / "metrics.csv",
                    trajectory_path=None,
                    snapshots_path=snap_path,
                    segments_path=None,
                )
            )

        res = analyze_phase1_formal(pd.DataFrame(summary_rows), completed_records=records)
        prof = res["torus_radial_profile"]
        assert prof["valid"] is True
        assert prof["n_torus_frames"] == 2
        assert prof["median"] == pytest.approx(2.0, abs=1e-12)

    def test_cli_report_experiment_phase1_virtual_routing(self, tmp_path: Path, capsys) -> None:
        """Regression 5: swarmscope report experiment=phase1 routes without Hydra config error."""
        out_dir = tmp_path / "outputs"
        rep_dir = tmp_path / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg, reports_override = cli._compose_config(
            ["experiment=phase1", f"output_dir={out_dir}", f"reports_dir={rep_dir}"]
        )
        assert cfg.experiment.name == "phase1"
        assert cfg.experiment.kind == "phase1"
        assert reports_override == str(rep_dir)

        rc = cli.main(["report", "experiment=phase1", f"output_dir={out_dir}", f"reports_dir={rep_dir}"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["command"] == "report"
        assert payload["experiment"] == "phase1"
        assert (rep_dir / "phase1_report.md").is_file()
        assert (rep_dir / "phase1_summary.json").is_file()
