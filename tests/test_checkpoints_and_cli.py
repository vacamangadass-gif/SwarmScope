"""End-to-end CLI smoke tests, headless replay, pilot failure handling, resume, and task-order invariance."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from swarmscope import cli
from swarmscope.experiments.checkpoint import CheckpointManager
from swarmscope.experiments.manifest import compute_run_key
from swarmscope.experiments.runner import clone_config_with_updates, run_single
from swarmscope.experiments.storage import StorageManager, load_completed_runs
from swarmscope.experiments.sweeps import SweepTask, execute_sweep_tasks
from tests.conftest import compose_resolved


def _clean_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["DISPLAY"] = ""
    env["MPLBACKEND"] = "Agg"
    return env


class TestCLISmokeAndReplay:
    def test_cli_run_numpy_and_headless_replay(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "outputs"
        run_id = "smoke_np_001"
        cmd_run = [
            sys.executable,
            "-m",
            "swarmscope.cli",
            "run",
            "backend=numpy",
            "output=representative",
            "model.N=10",
            "experiment.steps=20",
            f"run_id={run_id}",
            f"output_dir={out_dir}",
        ]
        proc_run = subprocess.run(
            cmd_run,
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_run.returncode == 0, f"stderr:\n{proc_run.stderr}\nstdout:\n{proc_run.stdout}"
        run_payload = json.loads(proc_run.stdout)
        assert run_payload["command"] == "run"
        assert run_payload["run_id"] == run_id
        run_key = run_payload["run_key"]
        run_dir = Path(run_payload["run_dir"])
        assert run_dir.is_dir()

        ckpt_mgr = CheckpointManager(out_dir)
        assert ckpt_mgr.is_completed_valid(run_key)
        assert (run_dir / "COMPLETED").is_file()
        assert (run_dir / "metrics.csv").is_file()
        assert (run_dir / "trajectory.npz").is_file()

        # Verify manifest fields
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["protocol_version"] == "1.0.0"
        assert len(manifest["uv_lock_sha256"]) == 64
        assert len(manifest["source_snapshot_sha256"]) == 64
        assert manifest["run_key"] == run_key
        assert manifest["noise_sampler"] == "tangent_azimuth_signed_gaussian"
        assert set(manifest["zone_widths"].keys()) == {"r_r", "delta_r_o", "delta_r_a"}
        assert set(manifest["outer_radii"].keys()) == {"r_r", "r_o", "r_a"}
        assert set(manifest["rng_streams"].keys()) == {"init_rng", "noise_rng", "extension_rng"}
        assert manifest["precision"] == "float64"

        with np.load(run_dir / "trajectory.npz", allow_pickle=False) as traj:
            assert traj["x"].shape == (21, 10, 3)
            assert traj["u"].shape == (21, 10, 3)

        metrics_df = pd.read_csv(run_dir / "metrics.csv")
        assert len(metrics_df) == 21

        # Verify _index/<run_id>.json
        index_file = out_dir / "_index" / f"{run_id}.json"
        assert index_file.is_file()
        idx_data = json.loads(index_file.read_text(encoding="utf-8"))
        assert idx_data["run_id"] == run_id
        assert idx_data["run_key"] == run_key

        # Headless replay with DISPLAY=""
        cmd_replay = [
            sys.executable,
            "-m",
            "swarmscope.cli",
            "replay",
            f"run_id={run_id}",
            f"output_dir={out_dir}",
        ]
        proc_replay = subprocess.run(
            cmd_replay,
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_replay.returncode == 0, f"stderr:\n{proc_replay.stderr}\nstdout:\n{proc_replay.stdout}"
        replay_payload = json.loads(proc_replay.stdout)
        snap_3d = Path(replay_payload["snapshot_3d_path"])
        ts_plot = Path(replay_payload["metrics_plot_path"])
        assert snap_3d.is_file() and snap_3d.stat().st_size > 1000
        assert ts_plot.is_file() and ts_plot.stat().st_size > 1000

    def test_cli_sweep_jax_compact_and_deduplication(self, tmp_path: Path, capsys) -> None:
        out_dir = tmp_path / "sweep_out"
        args = [
            "sweep",
            "experiment=phase1_coarse",
            "backend=jax",
            "model.N=20",
            "initialization.sphere_radius=1.4",
            "experiment.steps=20",
            "experiment.num_seeds=2",
            "experiment.delta_r_o_values=[0.0,2.0]",
            "experiment.delta_r_a_values=[0.0,11.0]",
            f"output_dir={out_dir}",
        ]
        rc1 = cli.main(args)
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["executed"] == 8
        assert out1["skipped"] == 0
        assert out1["completed"] == 8

        summary_pq = Path(out1["summary_parquet"])
        assert summary_pq.is_file()
        assert len(pd.read_parquet(summary_pq)) == 8

        loaded = load_completed_runs(out_dir, experiment_name="phase1_coarse")
        assert loaded.completed_count == 8
        for rec in loaded.completed:
            assert rec.storage_policy == "sweep_compact"
            assert rec.snapshots_path is not None and rec.snapshots_path.is_file()
            assert rec.trajectory_path is None

        # Second invocation deduplicates all 8 runs
        rc2 = cli.main(args)
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["executed"] == 0
        assert out2["skipped"] == 8
        assert out2["completed"] == 8

    def test_cli_hysteresis_tiny_sweep_and_report(self, tmp_path: Path, capsys) -> None:
        out_dir = tmp_path / "hyst_out"
        rep_dir = tmp_path / "hyst_reports"
        sweep_args = [
            "sweep",
            "experiment=fig4_hysteresis",
            "backend=jax",
            "model.N=12",
            "experiment.steps_per_segment=20",
            "experiment.num_paths=2",
            "experiment.r_o_step=1.0",
            "experiment.steady_tail_steps=10",
            f"output_dir={out_dir}",
        ]
        rc_sweep = cli.main(sweep_args)
        assert rc_sweep == 0
        sweep_out = json.loads(capsys.readouterr().out)
        # r_o in [1,2,3,4] + [3,2,1] = 7 segments per path
        assert sweep_out["segments_per_path"] == 7
        assert sweep_out["completed"] == 2

        seg_df = pd.read_parquet(sweep_out["segments_parquet"])
        assert len(seg_df) == 14
        for _, grp in seg_df.groupby("path_id"):
            grp_s = grp.sort_values("segment_idx").reset_index(drop=True)
            assert list(grp_s["r_o"]) == [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]
            assert list(grp_s["branch"]) == [
                "increasing",
                "increasing",
                "increasing",
                "increasing",
                "decreasing",
                "decreasing",
                "decreasing",
            ]
            # Shared turnaround point at r_o=4.0 appears once
            assert int(grp_s["is_turnaround"].sum()) == 1
            assert float(grp_s.loc[grp_s["is_turnaround"], "r_o"].iloc[0]) == pytest.approx(4.0)
            # Continuous step inheritance across segments
            assert int(grp_s.iloc[0]["step_start"]) == 0
            assert int(grp_s.iloc[-1]["step_end"]) == 140
            for idx in range(1, len(grp_s)):
                assert int(grp_s.iloc[idx]["step_start"]) == int(grp_s.iloc[idx - 1]["step_end"])

        # Generate fig4_hysteresis report from archived outputs
        rc_rep = cli.main(
            [
                "report",
                "experiment=fig4_hysteresis",
                f"output_dir={out_dir}",
                f"reports_dir={rep_dir}",
            ]
        )
        assert rc_rep == 0
        rep_out = json.loads(capsys.readouterr().out)
        summary_json = Path(rep_out["summary_json_path"])
        fig_path = Path(rep_out["figures"]["fig4_hysteresis"])
        assert summary_json.is_file()
        assert fig_path.is_file() and fig_path.stat().st_size > 1000

    def test_cli_pilot_logs_initialization_error_without_crashing(
        self, tmp_path: Path, capsys
    ) -> None:
        out_dir = tmp_path / "pilot_out"
        rc = cli.main(
            [
                "run",
                "experiment=fig3_pilot",
                "backend=numpy",
                "model.N=50",
                "experiment.steps=10",
                "experiment.num_seeds=1",
                "experiment.candidate_radii=[2.5,5.0]",
                "experiment.probe_points=[[0.0,0.0],[2.0,11.0]]",
                "initialization.max_attempts=5",
                f"output_dir={out_dir}",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["init_failed_count"] >= 1
        csv_path = Path(payload["pilot_summary_csv"])
        assert csv_path.is_file()

        df = pd.read_csv(csv_path)
        fail_rows = df[(df["candidate_radius"] == 5.0) & (df["delta_r_o"] == 0.0) & (df["delta_r_a"] == 0.0)]
        assert len(fail_rows) == 1
        assert bool(fail_rows.iloc[0]["init_failed"]) is True
        assert int(fail_rows.iloc[0]["rejection_count"]) == 5

        ok_rows = df[(df["candidate_radius"] == 2.5) & (df["delta_r_o"] == 2.0)]
        assert len(ok_rows) == 1
        assert bool(ok_rows.iloc[0]["init_failed"]) is False

    def test_cli_vision_controls_exits_cleanly_noting_out_of_scope(self) -> None:
        with pytest.raises(NotImplementedError, match="Phase 3"):
            cli.main(["compare", "experiment=vision_controls"])

        proc = subprocess.run(
            [sys.executable, "-m", "swarmscope.cli", "compare", "experiment=vision_controls"],
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "Phase 3" in proc.stderr and "out of scope" in proc.stderr


class TestRunnerResumeAndOrderInvariance:
    @pytest.mark.parametrize("backend_name", ["numpy", "jax"])
    def test_runner_mid_run_checkpoint_resume_matches_uninterrupted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str
    ) -> None:
        base_cfg = compose_resolved(
            [
                f"backend={backend_name}",
                "output=representative",
                "model.N=12",
                "experiment.steps=20",
                "backend.checkpoint_stride=20",
                "analysis.steady_window_steps=12",
                "analysis.turnover_lag_steps=4",
                "analysis.turnover_knn=4",
            ]
        )
        out_ref = tmp_path / f"ref_{backend_name}"
        cfg_ref = clone_config_with_updates(base_cfg, master_seed=42, output_dir=str(out_ref))
        res_ref = run_single(cfg_ref)
        assert not res_ref.skipped

        # Chunked run interrupted right before final storage commit (after step-10 checkpoint)
        out_resumed = tmp_path / f"resumed_{backend_name}"
        cfg_chunked = clone_config_with_updates(
            base_cfg,
            backend_updates={"checkpoint_stride": 10},
            master_seed=42,
            output_dir=str(out_resumed),
        )

        orig_write_run = StorageManager.write_run

        def _crash_on_commit(self, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("Simulated mid-run crash after checkpoint")

        monkeypatch.setattr(StorageManager, "write_run", _crash_on_commit)
        with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
            run_single(cfg_chunked)

        ckpt_mgr = CheckpointManager(out_resumed)
        rk = compute_run_key(cfg_chunked, replicate_id=0)
        assert ckpt_mgr.peek_status(rk) == "resume"
        ckpt_loaded = ckpt_mgr.load_checkpoint(rk)
        assert ckpt_loaded.step == 10

        # Restore StorageManager.write_run and resume cleanly
        monkeypatch.setattr(StorageManager, "write_run", orig_write_run)
        res_resumed = run_single(cfg_chunked)
        assert not res_resumed.skipped
        assert res_resumed.run_key == rk
        assert ckpt_mgr.is_completed_valid(rk)

        for key in ("P_end", "M_end", "M_raw_end", "Rg_end", "P_win", "M_win", "turnover_win"):
            assert res_resumed.summary[key] == pytest.approx(res_ref.summary[key], abs=1e-13)

        with np.load(res_ref.run_dir / "trajectory.npz", allow_pickle=False) as t_ref, np.load(
            res_resumed.run_dir / "trajectory.npz", allow_pickle=False
        ) as t_res:
            np.testing.assert_array_equal(t_res["x"], t_ref["x"])
            np.testing.assert_array_equal(t_res["u"], t_ref["u"])

    @pytest.mark.parametrize("backend_name", ["numpy", "jax"])
    def test_task_submission_order_invariance(self, tmp_path: Path, backend_name: str) -> None:
        base_cfg = compose_resolved(
            [
                "experiment=phase1_coarse",
                f"backend={backend_name}",
                "model.N=12",
                "experiment.steps=15",
                "backend.vmap_batch_size=3",
                "analysis.steady_window_steps=10",
                "analysis.turnover_lag_steps=3",
                "analysis.turnover_knn=4",
            ]
        )
        tasks_fwd: list[SweepTask] = []
        for dro in (0.0, 2.0):
            for seed_idx in range(3):
                seed = 100 + seed_idx
                sub_cfg = clone_config_with_updates(
                    base_cfg,
                    model_updates={"delta_r_o": dro, "delta_r_a": 11.0},
                    master_seed=seed,
                )
                extra_key = {"dro": dro, "dra": 11.0}
                rk = compute_run_key(sub_cfg, replicate_id=seed_idx, extra_key=extra_key)
                tasks_fwd.append(
                    SweepTask(
                        cfg=sub_cfg,
                        run_key=rk,
                        run_id=f"order_{backend_name}_{dro}_{seed}_{rk[:8]}",
                        replicate_id=seed_idx,
                        master_seed=seed,
                        extra_key=extra_key,
                        steps=15,
                        chunk_steps=15,
                    )
                )

        out_fwd = tmp_path / f"fwd_{backend_name}"
        out_rev = tmp_path / f"rev_{backend_name}"

        tasks_shuf = [tasks_fwd[i] for i in (4, 1, 5, 0, 3, 2)]
        ex1, sk1 = execute_sweep_tasks(tasks_fwd, base_cfg, out_fwd)
        ex2, sk2 = execute_sweep_tasks(tasks_shuf, base_cfg, out_rev)
        assert (ex1, sk1) == (6, 0)
        assert (ex2, sk2) == (6, 0)

        loaded_fwd = load_completed_runs(out_fwd)
        loaded_rev = load_completed_runs(out_rev)
        assert loaded_fwd.completed_count == 6
        assert loaded_rev.completed_count == 6

        by_key_fwd = {r.run_key: r for r in loaded_fwd.completed}
        by_key_rev = {r.run_key: r for r in loaded_rev.completed}
        assert set(by_key_fwd) == set(by_key_rev)

        for rk, rec_f in by_key_fwd.items():
            rec_r = by_key_rev[rk]
            for metric_key in ("P_end", "M_end", "Rg_end", "P_win", "M_win", "turnover_win"):
                assert rec_r.summary[metric_key] == pytest.approx(
                    rec_f.summary[metric_key], abs=1e-13
                )
            df_f = pd.read_csv(rec_f.metrics_path)
            df_r = pd.read_csv(rec_r.metrics_path)
            pd.testing.assert_frame_equal(df_f, df_r)
