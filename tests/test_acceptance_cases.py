"""Black-box acceptance tests for Couzin (2002) rules, analytical rings, and replay."""

from __future__ import annotations

import math
import numpy as np
import pytest

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.config import ResolvedInitializationConfig
from swarmscope.core.init import initialize_swarm
from swarmscope.core.integrator import rollout_numpy
from swarmscope.core.rng import SwarmRNG
from swarmscope.metrics.order import compute_order_parameters
from tests.conftest import make_model_cfg, make_state


class TestAcceptanceCase1FrontBackRuleSwitching:
    def test_two_agent_front_back_switching_across_r_r_and_blind_zone(self) -> None:
        cfg = make_model_cfg(
            N=2,
            r_r=1.0,
            delta_r_o=2.0,
            delta_r_a=11.0,
            alpha_deg=270.0,
            speed=3.0,
            dt=0.1,
            theta_deg_per_s=40.0,
            sigma_rad=0.0,
        )

        # 1) Rear neighbor inside r_r (d=0.8 < 1.0), in blind zone -> repulsion (+x desired)
        state_repel = make_state(
            [[0.0, 0.0, 0.0], [-0.8, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        next_repel, diag_repel = step_couzin2002(state_repel, cfg, return_diagnostics=True)
        assert diag_repel.M_r[0, 1]
        assert not diag_repel.visible_mask[0, 1]
        assert diag_repel.n_r[0] == 1
        np.testing.assert_allclose(diag_repel.d_desired[0], [1.0, 0.0, 0.0], atol=1e-14)
        np.testing.assert_allclose(next_repel.u[0], [1.0, 0.0, 0.0], atol=1e-14)

        # 2) Rear neighbor outside r_r (d=1.5, r_r <= d < r_o), in blind zone -> zero social neighbors, keeps u_0
        state_blind = make_state(
            [[0.0, 0.0, 0.0], [-1.5, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        next_blind, diag_blind = step_couzin2002(state_blind, cfg, return_diagnostics=True)
        assert not diag_blind.M_r[0, 1]
        assert not diag_blind.M_o[0, 1]
        assert not diag_blind.M_a[0, 1]
        assert not diag_blind.visible_mask[0, 1]
        assert diag_blind.n_r[0] == 0 and diag_blind.n_o[0] == 0 and diag_blind.n_a[0] == 0
        np.testing.assert_allclose(diag_blind.d_desired[0], [1.0, 0.0, 0.0], atol=1e-14)
        np.testing.assert_allclose(next_blind.u[0], [1.0, 0.0, 0.0], atol=1e-14)

        # 3) Front neighbor at d=1.5 (+x, visible) with u_1 = +y -> alignment with u_1
        state_align = make_state(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        next_align, diag_align = step_couzin2002(state_align, cfg, return_diagnostics=True)
        assert not diag_align.M_r[0, 1]
        assert diag_align.visible_mask[0, 1]
        assert diag_align.M_o[0, 1]
        assert diag_align.n_o[0] == 1
        np.testing.assert_allclose(diag_align.d_desired[0], [0.0, 1.0, 0.0], atol=1e-14)
        expected_turn = math.radians(40.0) * 0.1
        np.testing.assert_allclose(
            next_align.u[0],
            [math.cos(expected_turn), math.sin(expected_turn), 0.0],
            atol=1e-14,
        )


class TestAcceptanceCase2IdealTorusOrderParameters:
    @pytest.mark.parametrize("n_agents", [20, 100])
    @pytest.mark.parametrize("radius", [2.0, 1.0])
    def test_ideal_tangential_ring_analytical_metrics(self, n_agents: int, radius: float) -> None:
        angles = np.linspace(0.0, 2.0 * np.pi, n_agents, endpoint=False, dtype=np.float64)
        x = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_agents)])
        u = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n_agents)])

        metrics = compute_order_parameters(x, u)
        assert metrics["P"] == pytest.approx(0.0, abs=1e-12)
        assert metrics["M"] == pytest.approx(1.0, abs=1e-12)
        assert metrics["M_raw"] == pytest.approx(radius, abs=1e-12)


class TestAcceptanceCase3DeterministicRolloutAndReplay:
    def test_ten_step_zero_noise_synchronous_update_and_exact_replay(self) -> None:
        n = 16
        cfg = make_model_cfg(
            N=n,
            r_r=1.0,
            delta_r_o=2.0,
            delta_r_a=11.0,
            alpha_deg=270.0,
            speed=3.0,
            dt=0.1,
            theta_deg_per_s=40.0,
            sigma_rad=0.0,
        )
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere",
            sphere_radius=2.5,
            max_attempts=100,
            coincidence_tol=1.0e-10,
        )
        rng_init = SwarmRNG.from_seed(123)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng_init.init_rng)

        res_a = rollout_numpy(init_state, cfg, steps=10, save_trajectories=True)
        res_b = rollout_numpy(init_state, cfg, steps=10, save_trajectories=True)

        assert res_a.x_traj is not None and res_b.x_traj is not None
        assert res_a.u_traj is not None and res_b.u_traj is not None
        assert res_a.x_traj.shape == (11, n, 3)
        assert res_a.u_traj.shape == (11, n, 3)

        # Bit-identical replay
        np.testing.assert_array_equal(res_a.x_traj, res_b.x_traj)
        np.testing.assert_array_equal(res_a.u_traj, res_b.u_traj)
        np.testing.assert_array_equal(res_a.final_state.x, res_b.final_state.x)
        np.testing.assert_array_equal(res_a.final_state.u, res_b.final_state.u)

        # Verify synchronous update x_i(t+dt) = x_i(t) + s * dt * u_i(t+dt)
        disp_scale = (init_state.speeds * cfg.dt)[:, None]
        any_heading_changed = False
        for t in range(10):
            expected_x_next = res_a.x_traj[t] + disp_scale * res_a.u_traj[t + 1]
            np.testing.assert_allclose(res_a.x_traj[t + 1], expected_x_next, atol=1e-14, rtol=0.0)
            if not np.allclose(res_a.u_traj[t + 1], res_a.u_traj[t], atol=1e-12):
                any_heading_changed = True
                old_heading_x_next = res_a.x_traj[t] + disp_scale * res_a.u_traj[t]
                assert not np.allclose(res_a.x_traj[t + 1], old_heading_x_next, atol=1e-12)
        assert any_heading_changed

    def test_noisy_rollout_exact_seed_and_json_resume_replay(self) -> None:
        n = 12
        cfg = make_model_cfg(N=n, sigma_rad=0.05)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere",
            sphere_radius=2.5,
            max_attempts=100,
            coincidence_tol=1.0e-10,
        )
        rng1 = SwarmRNG.from_seed(999)
        rng2 = SwarmRNG.from_seed(999)
        init_state, _ = initialize_swarm(cfg, init_cfg, rng1.init_rng)
        # Advance rng2.init_rng identically (or reuse init_state; noise_rng is independent)
        full = rollout_numpy(init_state, cfg, steps=10, rng=rng1, save_trajectories=True)
        full_replay = rollout_numpy(init_state, cfg, steps=10, rng=rng2, save_trajectories=True)

        assert full.x_traj is not None and full_replay.x_traj is not None
        assert full.u_traj is not None and full_replay.u_traj is not None
        np.testing.assert_array_equal(full.x_traj, full_replay.x_traj)
        np.testing.assert_array_equal(full.u_traj, full_replay.u_traj)

        # Mid-rollout JSON RNG state resume (5 + 5 steps) must match 10-step rollout bit-for-bit
        rng_split = SwarmRNG.from_seed(999)
        part1 = rollout_numpy(init_state, cfg, steps=5, rng=rng_split, save_trajectories=True)
        restored_rng = SwarmRNG.from_json_str(rng_split.to_json_str())
        part2 = rollout_numpy(part1.final_state, cfg, steps=5, rng=restored_rng, save_trajectories=True)
        assert part2.x_traj is not None and part2.u_traj is not None
        np.testing.assert_array_equal(part2.x_traj[-1], full.x_traj[-1])
        np.testing.assert_array_equal(part2.u_traj[-1], full.u_traj[-1])
