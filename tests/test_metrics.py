"""Black-box unit tests for SwarmScope metrics: order, spatial, connectivity, turnover, classification, and evaluator."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from swarmscope.config import ResolvedInitializationConfig
from swarmscope.core.init import initialize_swarm
from swarmscope.core.integrator import rollout_numpy
from swarmscope.core.rng import SwarmRNG
from swarmscope.metrics import (
    VALID_COLLECTIVE_STATES,
    assess_fragmentation,
    assess_stability,
    classify_collective_state,
    compute_angular_momentum,
    compute_centroid,
    compute_connected_components,
    compute_connectivity_metrics,
    compute_lag_turnover,
    compute_local_diagnostic_density,
    compute_order_parameters,
    compute_polarization,
    compute_radius_of_gyration,
    compute_rg_fluctuation,
    compute_torus_radial_density,
    compute_turnover_series,
    evaluate_frame,
    evaluate_window,
)
from tests.conftest import compose_resolved, make_model_cfg, make_state


class TestOrderMetrics:
    def test_parallel_straight_flock(self) -> None:
        # Symmetric +/- positions around centroid with identical heading -> P=1, M=0, M_raw=0
        pts = np.array(
            [
                [1.0, 2.0, 3.0],
                [-1.0, -2.0, -3.0],
                [2.0, -1.0, 0.5],
                [-2.0, 1.0, -0.5],
            ],
            dtype=np.float64,
        )
        u0 = np.array([0.6, -0.8, 0.0], dtype=np.float64)
        u = np.tile(u0, (pts.shape[0], 1))

        p_val = compute_polarization(u)
        m_norm, m_raw, omega = compute_angular_momentum(pts, u)
        order_dict = compute_order_parameters(pts, u)

        assert p_val == pytest.approx(1.0, abs=1e-13)
        assert m_norm == pytest.approx(0.0, abs=1e-13)
        assert m_raw == pytest.approx(0.0, abs=1e-13)
        np.testing.assert_allclose(omega, 0.0, atol=1e-13)
        assert order_dict["P"] == pytest.approx(1.0, abs=1e-13)
        assert order_dict["M"] == pytest.approx(0.0, abs=1e-13)
        assert order_dict["M_raw"] == pytest.approx(0.0, abs=1e-13)

    @pytest.mark.parametrize("radius", [1.0, 2.0])
    def test_ideal_rings_order_parameters(self, radius: float) -> None:
        n = 40
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
        x = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(n)])
        u = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n)])

        order_dict = compute_order_parameters(x, u)
        m_norm, m_raw, omega = compute_angular_momentum(x, u)
        assert order_dict["P"] == pytest.approx(0.0, abs=1e-12)
        assert order_dict["M"] == pytest.approx(1.0, abs=1e-12)
        assert order_dict["M_raw"] == pytest.approx(radius, abs=1e-12)
        assert m_norm == pytest.approx(1.0, abs=1e-12)
        assert m_raw == pytest.approx(radius, abs=1e-12)
        np.testing.assert_allclose(omega / np.linalg.norm(omega), [0.0, 0.0, 1.0], atol=1e-12)

    def test_centroid_coincident_agent_contributes_zero_to_m(self) -> None:
        # 2 opposing agents on circle R=2 + 1 agent right at centroid (within 1e-13)
        x = np.array(
            [
                [2.0, 0.0, 0.0],
                [-2.0, 0.0, 0.0],
                [0.0, 1.0e-13, 0.0],
            ],
            dtype=np.float64,
        )
        u = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        m_norm, m_raw, _ = compute_angular_momentum(x, u)
        # Only the 2 outer agents contribute +z each -> ||sum(q_hat x u)|| / 3 = 2/3
        assert m_norm == pytest.approx(2.0 / 3.0, abs=1e-12)
        assert m_raw == pytest.approx(4.0 / 3.0, abs=1e-12)


class TestSpatialMetrics:
    def test_analytical_centroid_and_radius_of_gyration(self) -> None:
        # Symmetric +/- (3, 4, 0) pairs shifted by t = (10, -5, 2) -> Rg = 5.0
        shift = np.array([10.0, -5.0, 2.0], dtype=np.float64)
        offsets = np.array(
            [
                [3.0, 4.0, 0.0],
                [-3.0, -4.0, 0.0],
                [-3.0, 4.0, 0.0],
                [3.0, -4.0, 0.0],
            ],
            dtype=np.float64,
        )
        x = offsets + shift[None, :]
        np.testing.assert_allclose(compute_centroid(x), shift, atol=1e-14)
        assert compute_radius_of_gyration(x) == pytest.approx(5.0, abs=1e-13)

    def test_local_diagnostic_density_exact_counts_and_quantiles(self) -> None:
        # diag_radius = 2.0 (inclusive d <= 2.0)
        x = np.array(
            [
                [0.0, 0.0, 0.0],   # sees idx 1 (d=2.0 inclusive) -> count 1
                [2.0, 0.0, 0.0],   # sees idx 0 (d=2.0) -> count 1
                [10.0, 0.0, 0.0],  # sees idx 3 (d=1.5) -> count 1
                [11.5, 0.0, 0.0],  # sees idx 2 (1.5), idx 4 (1.0) -> count 2
                [12.5, 0.0, 0.0],  # sees idx 3 (1.0) -> count 1
            ],
            dtype=np.float64,
        )
        r_diag = 2.0
        vol = (4.0 / 3.0) * math.pi * (r_diag ** 3)
        res = compute_local_diagnostic_density(x, diag_radius=r_diag)

        expected_counts = np.array([1, 1, 1, 2, 1], dtype=np.int64)
        expected_rho = expected_counts.astype(np.float64) / vol
        np.testing.assert_array_equal(res["n_diag"], expected_counts)
        np.testing.assert_allclose(res["rho_diag"], expected_rho, atol=1e-14)
        assert res["rho_diag_mean"] == pytest.approx(float(np.mean(expected_rho)), abs=1e-14)
        assert res["rho_diag_std"] == pytest.approx(float(np.std(expected_rho)), abs=1e-14)
        assert res["rho_diag_median"] == pytest.approx(float(np.median(expected_rho)), abs=1e-14)
        assert res["rho_diag_q25"] == pytest.approx(float(np.percentile(expected_rho, 25)), abs=1e-14)
        assert res["rho_diag_q75"] == pytest.approx(float(np.percentile(expected_rho, 75)), abs=1e-14)
        assert res["rho_diag_max"] == pytest.approx(2.0 / vol, abs=1e-14)

    def test_torus_radial_density_hollow_vs_filled_and_invalid_omega(self) -> None:
        # 1) Ideal radius-2 ring: valid=True, core_emptiness_frac=0.0, median=2.0
        n = 50
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
        x_ring = np.column_stack([2.0 * np.cos(angles), 2.0 * np.sin(angles), np.zeros(n)])
        u_ring = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n)])
        prof_ring = compute_torus_radial_density(x_ring, u_ring, r_r=1.0)

        assert prof_ring["valid"] is True
        assert prof_ring["core_emptiness_frac"] == pytest.approx(0.0, abs=1e-14)
        assert prof_ring["median"] == pytest.approx(2.0, abs=1e-12)
        assert prof_ring["q05"] == pytest.approx(2.0, abs=1e-12)
        assert prof_ring["q75"] == pytest.approx(2.0, abs=1e-12)
        assert prof_ring["max"] == pytest.approx(2.0, abs=1e-12)
        assert int(np.sum(prof_ring["counts"])) == n
        assert float(np.sum(prof_ring["density_pdf"]) * prof_ring["bin_width"]) == pytest.approx(1.0, abs=1e-13)

        # 2) Core-populated rotating disk (radii 0.25 and 2.0 with r_core = 0.5) -> core_emptiness_frac > 0
        x_core = np.column_stack([0.25 * np.cos(angles), 0.25 * np.sin(angles), np.zeros(n)])
        u_core = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n)])
        x_filled = np.vstack([x_ring, x_core])
        u_filled = np.vstack([u_ring, u_core])
        prof_filled = compute_torus_radial_density(x_filled, u_filled, r_r=1.0)
        assert prof_filled["valid"] is True
        assert prof_filled["core_emptiness_frac"] == pytest.approx(0.5, abs=1e-13)

        # 3) Zero angular momentum (||Omega|| <= 1e-12) -> valid=False
        x_sym = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        u_par = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        prof_invalid = compute_torus_radial_density(x_sym, u_par, r_r=1.0)
        assert prof_invalid["valid"] is False
        assert prof_invalid["counts"].size == 0


class TestConnectivityMetrics:
    def test_disconnected_two_cluster_swarm(self) -> None:
        cfg = make_model_cfg(N=5, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=360.0)
        # Cluster A: 3 agents near origin; Cluster B: 2 agents at x=100
        x = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [0.0, 1.5, 0.0],
                [100.0, 0.0, 0.0],
                [101.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        u = np.tile([1.0, 0.0, 0.0], (5, 1))
        conn = compute_connectivity_metrics(x, u, model_cfg=cfg)
        assert conn["K"] == 2
        assert conn["L"] == pytest.approx(0.6, abs=1e-14)
        assert sorted(conn["component_sizes"].tolist()) == [2, 3]

    def test_directed_asymmetric_detection_creates_weak_link(self) -> None:
        cfg = make_model_cfg(N=2, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0)
        # Agent 0 at origin heading +x; agent 1 at [-2.0, 0, 0] heading +x.
        # Agent 0 cannot see agent 1 (blind zone), but agent 1 sees agent 0!
        x = np.array([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float64)
        u = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        conn = compute_connectivity_metrics(x, u, model_cfg=cfg)
        assert list(conn["k_vis"]) == [0, 1]
        assert conn["k_vis_min"] == 0
        assert conn["k_vis_max"] == 1
        assert conn["K"] == 1
        assert conn["L"] == pytest.approx(1.0, abs=1e-14)

    def test_single_agent_connectivity(self) -> None:
        cfg = make_model_cfg(N=1)
        x = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        u = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        conn = compute_connectivity_metrics(x, u, model_cfg=cfg)
        assert conn["K"] == 1
        assert conn["L"] == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_array_equal(conn["k_vis"], [0])

        k, l_frac, labels, sizes = compute_connected_components(np.array([[False]]))
        assert k == 1 and l_frac == 1.0
        np.testing.assert_array_equal(labels, [0])
        np.testing.assert_array_equal(sizes, [1])


class TestTurnoverMetrics:
    def test_identical_frames_and_shuffled_neighbors(self) -> None:
        x_prev = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        t_same, drift_same, k_eff = compute_lag_turnover(x_prev, x_prev, u_dir, u_dir, knn=1)
        assert k_eff == 1
        assert t_same == pytest.approx(0.0, abs=1e-14)
        assert drift_same == pytest.approx(0.0, abs=1e-14)

        # Swap indices 1 and 2 in x_curr -> every agent's 1-NN changes (turnover == 1.0)
        x_curr = x_prev[[0, 2, 1, 3]]
        u_rot = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t_swap, drift_rot, _ = compute_lag_turnover(x_prev, x_curr, u_dir, u_rot, knn=1)
        assert t_swap == pytest.approx(1.0, abs=1e-14)
        assert drift_rot == pytest.approx(0.5 * math.pi, abs=1e-13)

    def test_turnover_edge_cases_n1_small_n_and_short_window(self) -> None:
        # N=1
        x1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        t1, d1, k1 = compute_lag_turnover(x1, x1, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), knn=6)
        assert t1 == 0.0 and k1 == 0
        assert d1 == pytest.approx(0.5 * math.pi, abs=1e-13)

        # 1 < N <= knn clamping (N=4, knn=6 -> k_eff=3, turnover=0.0 even when positions scramble)
        rng = np.random.default_rng(7)
        x4_a = rng.normal(size=(4, 3))
        x4_b = rng.normal(size=(4, 3))
        t4, _, k4 = compute_lag_turnover(x4_a, x4_b, knn=6)
        assert k4 == 3
        assert t4 == pytest.approx(0.0, abs=1e-14)

        # window_steps <= lag_steps -> turnover_valid=False, NaN
        x_traj = rng.normal(size=(21, 10, 3))  # 20 steps total
        res_eq = compute_turnover_series(x_traj, lag_steps=20, knn=6, steady_start=0)
        assert res_eq["turnover_valid"] is False
        assert math.isnan(res_eq["turnover_win"])
        assert math.isnan(res_eq["heading_drift_win"])

        res_gt = compute_turnover_series(x_traj, lag_steps=25, knn=6, steady_start=0)
        assert res_gt["turnover_valid"] is False
        assert math.isnan(res_gt["turnover_win"])

    @pytest.mark.parametrize("metric_stride", [1, 5])
    def test_rollout_ring_buffer_matches_compute_turnover_series(self, metric_stride: int) -> None:
        n = 16
        cfg = make_model_cfg(N=n, sigma_rad=0.08)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere", sphere_radius=2.5, max_attempts=100, coincidence_tol=1.0e-10
        )
        rng = SwarmRNG.from_seed(55)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng.init_rng)

        total_steps = 60
        steady_win = 35
        lag_steps = 10
        knn = 6
        res = rollout_numpy(
            init_state,
            cfg,
            steps=total_steps,
            rng=rng,
            save_trajectories=True,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            metric_stride=metric_stride,
        )
        assert res.x_traj is not None and res.u_traj is not None
        series_res = compute_turnover_series(
            res.x_traj,
            u_traj=res.u_traj,
            lag_steps=lag_steps,
            knn=knn,
            steady_start=total_steps - steady_win,
            stride=metric_stride,
        )
        assert res.stats.turnover_valid is True
        assert series_res["turnover_valid"] is True
        assert res.stats.turnover_count == series_res["turnover_count"]
        assert res.stats.effective_knn == series_res["effective_knn"]
        assert res.stats.turnover_win == pytest.approx(series_res["turnover_win"], abs=1e-13)
        assert res.stats.heading_drift_win == pytest.approx(series_res["heading_drift_win"], abs=1e-13)

        rg_fluct = compute_rg_fluctuation([2.0, 2.0, 2.0])
        assert rg_fluct["rg_mean"] == pytest.approx(2.0)
        assert rg_fluct["rg_cv"] == pytest.approx(0.0)


class TestClassificationAndEvaluator:
    def test_assess_fragmentation_rules(self) -> None:
        # Exactly 50% -> NOT fragmented (requires strictly > 0.5)
        f50 = assess_fragmentation([1, 1, 2, 2], threshold_frac=0.5)
        assert f50["k_gt1_frac"] == pytest.approx(0.5)
        assert f50["is_fragmented"] is False
        assert f50["k_final_gt1"] is True
        assert f50["transient_split_any"] is True

        # >50% -> fragmented
        f75 = assess_fragmentation([1, 2, 2, 2], threshold_frac=0.5)
        assert f75["is_fragmented"] is True

        # Transient split only
        f_trans = assess_fragmentation([2, 1, 1, 1], threshold_frac=0.5)
        assert f_trans["is_fragmented"] is False
        assert f_trans["k_final_gt1"] is False
        assert f_trans["transient_split_any"] is True

    def test_assess_stability_all_tolerances(self) -> None:
        tol = {"eps_P": 0.10, "eps_M": 0.10, "eps_Rg": 0.15, "eps_L": 0.05}
        ok = assess_stability(0.50, 0.55, 0.20, 0.25, 2.0, 2.1, 1.0, 1.0, tol)
        assert ok["is_stable"] is True

        # Violate each tolerance independently
        assert assess_stability(0.50, 0.65, 0.20, 0.20, 2.0, 2.0, 1.0, 1.0, tol)["is_stable"] is False
        assert assess_stability(0.50, 0.50, 0.20, 0.35, 2.0, 2.0, 1.0, 1.0, tol)["is_stable"] is False
        assert assess_stability(0.50, 0.50, 0.20, 0.20, 1.0, 2.0, 1.0, 1.0, tol)["is_stable"] is False
        assert assess_stability(0.50, 0.50, 0.20, 0.20, 2.0, 2.0, 0.90, 1.0, tol)["is_stable"] is False
        assert assess_stability(float("nan"), 0.5, 0.2, 0.2, 2.0, 2.0, 1.0, 1.0, tol)["is_stable"] is False

    def test_classify_all_six_collective_states(self) -> None:
        resolved = compose_resolved(["experiment=fig3_pilot"])
        acfg = resolved.analysis

        assert classify_collective_state(0.95, 0.05, 0.01, 0.01, True, acfg) == "fragmented"
        assert classify_collective_state(0.15, 0.10, 0.50, 0.10, False, acfg) == "swarm"
        assert classify_collective_state(0.10, 0.85, 0.30, 0.04, False, acfg) == "torus"
        assert classify_collective_state(0.95, 0.05, 0.05, 0.02, False, acfg) == "highly_parallel"
        assert classify_collective_state(0.85, 0.10, 0.30, 0.08, False, acfg) == "dynamic_parallel"
        assert classify_collective_state(0.55, 0.50, 0.20, 0.05, False, acfg) == "transitional_undetermined"
        assert classify_collective_state(float("nan"), 0.1, 0.1, 0.01, False, acfg) == "transitional_undetermined"

    def test_evaluate_frame_and_evaluate_window_end_to_end(self) -> None:
        resolved = compose_resolved(["experiment=fig3_pilot"])
        cfg = make_model_cfg(N=16, sigma_rad=0.05)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere", sphere_radius=2.5, max_attempts=100, coincidence_tol=1.0e-10
        )
        rng = SwarmRNG.from_seed(321)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng.init_rng)

        frames: list[dict[str, float]] = []
        sc0, arr0 = evaluate_frame(init_state, cfg, diag_radius=2.0)
        assert {"P", "M", "M_raw", "Rg", "rho_diag_mean", "k_vis_mean", "K", "L"}.issubset(sc0)
        assert arr0["n_r"].shape == (16,)
        frames.append({"step": 0, **sc0})

        def _collect(st, _diag):
            if st.step == 0:
                return
            sc, _ = evaluate_frame(st, cfg, diag_radius=2.0)
            frames.append({"step": st.step, **sc})

        res = rollout_numpy(
            init_state,
            cfg,
            steps=60,
            rng=rng,
            save_trajectories=True,
            steady_window_steps=30,
            turnover_lag_steps=10,
            turnover_knn=6,
            on_step=_collect,
        )
        df = pd.DataFrame(frames)
        analysis_cfg = resolved.analysis
        from dataclasses import replace
        short_analysis = replace(
            analysis_cfg,
            steady_window_steps=30,
            turnover_lag_steps=10,
            turnover_knn=6,
        )

        win_from_stats = evaluate_window(df, short_analysis, run_stats=res.stats)
        win_from_traj = evaluate_window(
            df, short_analysis, x_traj=res.x_traj, u_traj=res.u_traj
        )
        assert win_from_stats["state_label"] in VALID_COLLECTIVE_STATES
        assert win_from_stats["stability_valid"] is True
        assert win_from_stats["turnover_valid"] is True
        assert win_from_stats["turnover_win"] == pytest.approx(win_from_traj["turnover_win"], abs=1e-13)
        assert win_from_stats["heading_drift_win"] == pytest.approx(win_from_traj["heading_drift_win"], abs=1e-13)
        assert win_from_stats["state_label"] == win_from_traj["state_label"]
