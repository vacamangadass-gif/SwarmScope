"""Black-box NumPy vs JAX float64 consistency, chunked resume, and checkpointing tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.behavior.noise import sample_noise_params
from swarmscope.config import ResolvedInitializationConfig
from swarmscope.core.init import initialize_swarm
from swarmscope.core.integrator import rollout_numpy
from swarmscope.core.jax_backend import (
    derive_jax_keys,
    run_batch_jax,
    run_trajectory_jax,
    step_couzin2002_jax,
    step_metrics_jax,
)
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import StepParams, SwarmState
from swarmscope.experiments.checkpoint import CheckpointManager, resolve_run_id
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key
from swarmscope.experiments.storage import StorageManager, load_completed_runs
from swarmscope.metrics.evaluator import evaluate_frame
from tests.conftest import compose_resolved, make_model_cfg, make_state


def _make_nondegenerate_state(n: int, seed: int) -> SwarmState:
    if n == 1:
        return make_state([[0.0, 0.0, 0.0]], [[0.6, -0.8, 0.0]], speed=3.0)
    if n == 2:
        return make_state(
            [[0.0, 0.0, 0.0], [1.4, 0.3, -0.2]],
            [[1.0, 0.0, 0.0], [0.2, 0.9, -0.3]],
            speed=3.0,
        )
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=(n, 3))
    g = rng.normal(0.0, 1.0, size=(n, 3))
    u = g / np.linalg.norm(g, axis=-1, keepdims=True)
    return SwarmState(x=x, u=u, step=0, speeds=np.full(n, 3.0, dtype=np.float64))


class TestSingleStepBackendConsistency:
    @pytest.mark.parametrize("n_agents", [1, 2, 20, 100])
    @pytest.mark.parametrize(
        "sampler",
        ["tangent_azimuth_signed_gaussian", "tangent_2d_gaussian"],
    )
    @pytest.mark.parametrize("regime", [(0.0, 0.0), (2.0, 11.0), (8.0, 7.0)])
    def test_one_step_numpy_vs_jax_float64_consistency(
        self,
        n_agents: int,
        sampler: str,
        regime: tuple[float, float],
    ) -> None:
        dro, dra = regime
        cfg = make_model_cfg(
            N=n_agents,
            r_r=1.0,
            delta_r_o=dro,
            delta_r_a=dra,
            alpha_deg=270.0,
            sigma_rad=0.05,
            noise_sampler=sampler,
        )
        rng = SwarmRNG.from_seed(1000 + n_agents + int(dro * 10 + dra))
        if n_agents == 100:
            init_cfg = ResolvedInitializationConfig(
                method="solid_sphere",
                sphere_radius=2.5,
                max_attempts=200,
                coincidence_tol=1.0e-10,
            )
            state, _ = initialize_swarm(cfg, init_cfg, rng.init_rng)
        else:
            state = _make_nondegenerate_state(n_agents, seed=500 + n_agents + int(dro))

        params = StepParams.from_model_config(cfg, n_agents=n_agents)
        noise_a, noise_b = sample_noise_params(n_agents, params.sigma_rad, sampler, rng.noise_rng)
        noise_samples = (noise_a, noise_b)

        np_next, np_diag = step_couzin2002(
            state, cfg, noise_samples=noise_samples, return_diagnostics=True
        )
        jx_x, jx_u, jx_diag = step_couzin2002_jax(
            state.x,
            state.u,
            r_r=params.r_r,
            r_o=params.r_o,
            r_a=params.r_a,
            delta_r_o=params.delta_r_o,
            delta_r_a=params.delta_r_a,
            alpha_rad=params.alpha_rad,
            speed=params.speed,
            theta_rad_per_s=params.theta_rad_per_s,
            sigma_rad=params.sigma_rad,
            dt=cfg.dt,
            noise_sampler=sampler,
            noise_samples=noise_samples,
            return_diagnostics=True,
        )

        assert jx_x.dtype == np.float64
        assert jx_u.dtype == np.float64

        np.testing.assert_array_equal(np_diag.M_r, np.asarray(jx_diag["M_r"]))
        np.testing.assert_array_equal(np_diag.M_o, np.asarray(jx_diag["M_o"]))
        np.testing.assert_array_equal(np_diag.M_a, np.asarray(jx_diag["M_a"]))
        np.testing.assert_array_equal(np_diag.visible_mask, np.asarray(jx_diag["visible_mask"]))
        np.testing.assert_array_equal(np_diag.clamped_mask, np.asarray(jx_diag["clamped_mask"]))

        assert float(np.max(np.abs(np_diag.d_desired - np.asarray(jx_diag["d_desired"])))) < 1e-10
        assert float(np.max(np.abs(np_diag.d_noisy - np.asarray(jx_diag["d_noisy"])))) < 1e-10
        assert float(np.max(np.abs(np_next.u - np.asarray(jx_u)))) < 1e-10
        assert float(np.max(np.abs(np_next.x - np.asarray(jx_x)))) < 1e-10


class TestMetricsAndRolloutEquivalence:
    @pytest.mark.parametrize("n_agents", [1, 2, 20, 100])
    def test_step_metrics_jax_matches_evaluate_frame(self, n_agents: int) -> None:
        cfg = make_model_cfg(N=n_agents, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0)
        state = _make_nondegenerate_state(n_agents, seed=77 + n_agents)
        if n_agents == 20:
            # Split into 2 clusters to verify K > 1 consistency as well
            x_split = state.x.copy()
            x_split[10:] += np.array([50.0, 0.0, 0.0])
            state = SwarmState(x=x_split, u=state.u, step=0, speeds=state.speeds)

        sc_np, _ = evaluate_frame(state, cfg, diag_radius=2.0)
        jx_vals = step_metrics_jax(
            state.x,
            state.u,
            cfg.r_r,
            cfg.r_o,
            cfg.r_a,
            cfg.alpha_rad,
            cfg.delta_r_o,
            cfg.delta_r_a,
            diag_radius=2.0,
        )
        names = ("P", "M", "M_raw", "Rg", "rho_diag_mean", "k_vis_mean", "K", "L")
        sc_jx = {name: float(val) for name, val in zip(names, jx_vals)}

        assert int(sc_np["K"]) == int(round(sc_jx["K"]))
        for k in ("P", "M", "M_raw", "Rg", "rho_diag_mean", "k_vis_mean", "L"):
            assert abs(float(sc_np[k]) - sc_jx[k]) < 1e-11

    def test_zero_noise_20_step_rollout_and_batch_equivalence(self) -> None:
        n = 20
        cfg = make_model_cfg(N=n, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, sigma_rad=0.0)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere", sphere_radius=2.5, max_attempts=100, coincidence_tol=1.0e-10
        )
        rng = SwarmRNG.from_seed(404)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng.init_rng)

        steps = 20
        res_np = rollout_numpy(
            init_state,
            cfg,
            steps=steps,
            save_trajectories=True,
            steady_window_steps=15,
            turnover_lag_steps=5,
            turnover_knn=6,
        )
        res_jx = run_trajectory_jax(
            init_state,
            cfg,
            master_seed=404,
            steps=steps,
            save_trajectories=True,
            steady_window_steps=15,
            turnover_lag_steps=5,
            turnover_knn=6,
            checkpoint_stride=20,
        )

        assert res_np.x_traj is not None and res_jx.x_traj is not None
        assert res_np.u_traj is not None and res_jx.u_traj is not None
        assert float(np.max(np.abs(res_np.x_traj - res_jx.x_traj))) < 1e-10
        assert float(np.max(np.abs(res_np.u_traj - res_jx.u_traj))) < 1e-10
        assert float(np.max(np.abs(res_np.final_state.x - res_jx.final_state.x))) < 1e-10
        assert float(np.max(np.abs(res_np.final_state.u - res_jx.final_state.u))) < 1e-10
        assert res_np.stats.turnover_win == pytest.approx(res_jx.stats.turnover_win, abs=1e-10)
        assert res_np.stats.heading_drift_win == pytest.approx(res_jx.stats.heading_drift_win, abs=1e-10)

        # run_batch_jax matches single run_trajectory_jax bit-for-bit
        states_b = [_make_nondegenerate_state(n, seed=10 + i) for i in range(3)]
        seeds_b = [11, 22, 33]
        cfg_noisy = make_model_cfg(N=n, sigma_rad=0.05)
        batch_res = run_batch_jax(
            states_b,
            cfg_noisy,
            master_seeds=seeds_b,
            steps=steps,
            steady_window_steps=15,
            turnover_lag_steps=5,
            turnover_knn=6,
            checkpoint_stride=20,
        )
        for st, sd, b_res in zip(states_b, seeds_b, batch_res):
            single_res = run_trajectory_jax(
                st,
                cfg_noisy,
                master_seed=sd,
                steps=steps,
                steady_window_steps=15,
                turnover_lag_steps=5,
                turnover_knn=6,
                checkpoint_stride=20,
            )
            np.testing.assert_allclose(b_res.final_state.x, single_res.final_state.x, atol=1e-13, rtol=0.0)
            np.testing.assert_allclose(b_res.final_state.u, single_res.final_state.u, atol=1e-13, rtol=0.0)
            assert b_res.stats.turnover_win == pytest.approx(single_res.stats.turnover_win, abs=1e-13)


class TestChunkedCheckpointResumeAndDeduplication:
    def test_jax_chunked_checkpoint_resume_bit_identical(self, tmp_path: Path) -> None:
        n = 16
        cfg = make_model_cfg(N=n, sigma_rad=0.05)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere", sphere_radius=2.5, max_attempts=100, coincidence_tol=1.0e-10
        )
        rng_init = SwarmRNG.from_seed(808)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng_init.init_rng)

        total_steps = 120
        steady_win = 60
        lag_steps = 15
        knn = 6
        master_seed = 777

        full = run_trajectory_jax(
            init_state,
            cfg,
            master_seed=master_seed,
            steps=total_steps,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            checkpoint_stride=total_steps,
        )

        # Part 1: 40 steps -> save pickle-free checkpoint
        part1 = run_trajectory_jax(
            init_state,
            cfg,
            master_seed=master_seed,
            steps=40,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            checkpoint_stride=40,
            total_target_step=total_steps,
        )
        ckpt_mgr = CheckpointManager(tmp_path)
        rk = "jax_resume_test_key"
        ckpt_path = ckpt_mgr.save_checkpoint(
            rk,
            step=part1.final_state.step,
            x=part1.final_state.x,
            u=part1.final_state.u,
            speeds=part1.final_state.speeds,
            backend="jax",
            rng_state=part1.keys,
            ring_buffer=part1.ring_buffer,
        )
        with np.load(ckpt_path, allow_pickle=False) as raw_npz:
            assert "jax_base_noise_key_data" in raw_npz.files

        ckpt = ckpt_mgr.load_checkpoint(rk)
        assert ckpt.step == 40
        restored_keys = ckpt.restore_jax_keys()
        assert restored_keys is not None

        resumed_state = SwarmState(
            x=ckpt.x, u=ckpt.u, step=ckpt.step, speeds=ckpt.speeds
        )
        part2 = run_trajectory_jax(
            resumed_state,
            cfg,
            base_noise_key=restored_keys[1],
            steps=total_steps - ckpt.step,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            checkpoint_stride=40,
            ring_buffer=ckpt.ring_buffer,
            total_target_step=total_steps,
        )

        np.testing.assert_array_equal(part2.final_state.x, full.final_state.x)
        np.testing.assert_array_equal(part2.final_state.u, full.final_state.u)
        assert part2.stats.turnover_count == full.stats.turnover_count
        assert part2.stats.turnover_win == full.stats.turnover_win
        assert part2.stats.heading_drift_win == full.stats.heading_drift_win

    def test_numpy_checkpoint_resume_bit_identical(self, tmp_path: Path) -> None:
        n = 16
        cfg = make_model_cfg(N=n, sigma_rad=0.05)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere", sphere_radius=2.5, max_attempts=100, coincidence_tol=1.0e-10
        )
        rng_full = SwarmRNG.from_seed(909)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng_full.init_rng)

        total_steps = 120
        steady_win = 60
        lag_steps = 15
        knn = 6

        full = rollout_numpy(
            init_state,
            cfg,
            steps=total_steps,
            rng=rng_full,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
        )

        # Part 1: 40 steps with fresh clone of initial RNG state
        rng_split = SwarmRNG.from_seed(909)
        _ = initialize_swarm(cfg, init_cfg, rng_split.init_rng)
        part1 = rollout_numpy(
            init_state,
            cfg,
            steps=40,
            rng=rng_split,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            total_target_step=total_steps,
        )
        ckpt_mgr = CheckpointManager(tmp_path)
        rk = "numpy_resume_test_key"
        ckpt_mgr.save_checkpoint(
            rk,
            step=part1.final_state.step,
            x=part1.final_state.x,
            u=part1.final_state.u,
            speeds=part1.final_state.speeds,
            backend="numpy",
            rng_state=part1.rng,
            ring_buffer=part1.ring_buffer,
        )
        ckpt = ckpt_mgr.load_checkpoint(rk)
        assert ckpt.rng is not None
        resumed_state = SwarmState(
            x=ckpt.x, u=ckpt.u, step=ckpt.step, speeds=ckpt.speeds
        )
        part2 = rollout_numpy(
            resumed_state,
            cfg,
            steps=total_steps - ckpt.step,
            rng=ckpt.rng,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            ring_buffer=ckpt.ring_buffer,
            total_target_step=total_steps,
        )

        np.testing.assert_array_equal(part2.final_state.x, full.final_state.x)
        np.testing.assert_array_equal(part2.final_state.u, full.final_state.u)
        assert part2.stats.turnover_count == full.stats.turnover_count
        assert part2.stats.turnover_win == full.stats.turnover_win
        assert part2.stats.heading_drift_win == full.stats.heading_drift_win

    def test_checkpoint_deduplication_resolve_run_id_and_completed_separation(
        self, tmp_path: Path
    ) -> None:
        resolved = compose_resolved(["experiment=fig3_pilot", "output=sweep_compact"])
        builder = ManifestBuilder()
        storage = StorageManager(tmp_path)
        ckpt_mgr = CheckpointManager(tmp_path)

        rk_done = compute_run_key(resolved, replicate_id=0)
        rid_done = "pilot_done_001"
        manifest_done = builder.build(resolved, run_id=rid_done, run_key=rk_done, replicate_id=0)

        n = 4
        x = np.zeros((n, 3), dtype=np.float64)
        u = np.tile([1.0, 0.0, 0.0], (n, 1))
        speeds = np.full(n, 3.0, dtype=np.float64)
        metrics = {"step": [0, 1], "P": [1.0, 1.0], "M": [0.0, 0.0]}
        summary = {"P_win": 1.0, "M_win": 0.0, "state_label": "highly_parallel"}

        assert ckpt_mgr.claim_or_skip(rk_done) == "run"
        storage.write_run(
            run_key=rk_done,
            run_id=rid_done,
            manifest=manifest_done,
            storage_policy="sweep_compact",
            metrics=metrics,
            summary=summary,
            final_x=x,
            final_u=u,
            speeds=speeds,
            final_step=1,
            snapshots={0: (x, u), 1: (x, u)},
            rng_state=SwarmRNG.from_seed(1),
        )
        # Subsequent claim_or_skip deduplicates
        assert ckpt_mgr.claim_or_skip(rk_done) == "skip"

        # resolve_run_id via _index/<run_id>.json and via manifest.json fallback
        resolved_dir = resolve_run_id(tmp_path, rid_done)
        assert resolved_dir == ckpt_mgr.run_dir(rk_done)
        index_file = tmp_path / "_index" / f"{rid_done}.json"
        assert index_file.is_file()
        index_file.unlink()
        assert resolve_run_id(tmp_path, rid_done) == ckpt_mgr.run_dir(rk_done)

        # Incomplete run 1: checkpoint only (no COMPLETED)
        rk_ckpt = compute_run_key(resolved, replicate_id=1)
        ckpt_mgr.save_checkpoint(rk_ckpt, step=10, x=x, u=u, speeds=speeds, backend="numpy")
        assert ckpt_mgr.claim_or_skip(rk_ckpt) == "resume"
        ckpt_mgr.release_lock(rk_ckpt)

        # Incomplete run 2: tampered summary.json breaks COMPLETED checksum validation
        rk_bad = compute_run_key(resolved, replicate_id=2)
        rid_bad = "pilot_tampered_002"
        manifest_bad = builder.build(resolved, run_id=rid_bad, run_key=rk_bad, replicate_id=2)
        bad_dir = storage.write_run(
            run_key=rk_bad,
            run_id=rid_bad,
            manifest=manifest_bad,
            storage_policy="sweep_compact",
            metrics=metrics,
            summary=summary,
            final_x=x,
            final_u=u,
            speeds=speeds,
            final_step=1,
        )
        (bad_dir / "summary.json").write_text('{"tampered": true}\n', encoding="utf-8")
        assert not ckpt_mgr.is_completed_valid(rk_bad)

        loaded = load_completed_runs(tmp_path)
        assert loaded.completed_count == 1
        assert loaded.incomplete_count == 2
        assert loaded.completed[0].run_key == rk_done
        reasons = {rec.run_key: rec.reason for rec in loaded.incomplete}
        assert reasons[rk_ckpt] == "missing_COMPLETED"
        assert reasons[rk_bad] == "checksum_or_marker_mismatch"
