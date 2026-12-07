"""Black-box geometry, zone boundary, weighting, edge-case, and init failure tests."""

from __future__ import annotations

import math
import numpy as np
import pytest

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.config import ResolvedInitializationConfig
from swarmscope.core.init import InitializationError, initialize_swarm
from swarmscope.core.state import StepParams
from tests.conftest import make_model_cfg, make_state


class TestZoneBoundariesAndVisibility:
    def test_exact_radial_zone_boundaries(self) -> None:
        # Agent 0 at origin heading +x; place 6 visible probes along +x at boundary distances
        r_r, delta_r_o, delta_r_a = 1.0, 2.0, 5.0
        r_o = r_r + delta_r_o  # 3.0
        r_a = r_o + delta_r_a  # 8.0
        eps = 1.0e-9

        probe_distances = [
            r_r - eps,   # idx 1: strictly < r_r -> M_r
            r_r,         # idx 2: == r_r -> M_o (r_r <= d < r_o)
            r_o - eps,   # idx 3: < r_o -> M_o
            r_o,         # idx 4: == r_o -> M_a (r_o <= d <= r_a)
            r_a,         # idx 5: == r_a -> M_a (inclusive upper bound)
            r_a + eps,   # idx 6: > r_a -> none
        ]
        x = np.zeros((1 + len(probe_distances), 3), dtype=np.float64)
        for idx, dist in enumerate(probe_distances, start=1):
            x[idx, 0] = dist
        u = np.tile([1.0, 0.0, 0.0], (x.shape[0], 1))

        geom = compute_pairwise_geometry(
            x,
            u,
            r_r=r_r,
            r_o=r_o,
            r_a=r_a,
            alpha_rad=math.radians(270.0),
            delta_r_o=delta_r_o,
            delta_r_a=delta_r_a,
        )

        # Self excluded
        assert not geom.M_r[0, 0]
        assert not geom.M_o[0, 0]
        assert not geom.M_a[0, 0]

        assert list(geom.M_r[0, 1:]) == [True, False, False, False, False, False]
        assert list(geom.M_o[0, 1:]) == [False, True, True, False, False, False]
        assert list(geom.M_a[0, 1:]) == [False, False, False, True, True, False]

    def test_blind_zone_cone_boundary_and_extreme_alpha(self) -> None:
        alpha_rad = math.radians(270.0)
        half_alpha = 0.5 * alpha_rad
        eps = 1.0e-7

        # Agent 0 at origin heading +x; neighbors at distance 2.0 (inside zoo)
        # at angles: half_alpha - eps (visible), half_alpha + eps (blind)
        x = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0 * math.cos(half_alpha - eps), 2.0 * math.sin(half_alpha - eps), 0.0],
                [2.0 * math.cos(half_alpha + eps), 2.0 * math.sin(half_alpha + eps), 0.0],
            ],
            dtype=np.float64,
        )
        u = np.tile([1.0, 0.0, 0.0], (3, 1))
        geom = compute_pairwise_geometry(x, u, r_r=1.0, r_o=3.0, r_a=14.0, alpha_rad=alpha_rad)
        assert geom.visible_mask[0, 1]
        assert not geom.visible_mask[0, 2]
        assert geom.M_o[0, 1]
        assert not geom.M_o[0, 2]

        # Exact equality u_i . e_ij == cos(alpha/2) with alpha=360 deg (cos(pi) == -1.0)
        # even directly behind neighbor must be visible
        x_rear = np.array([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float64)
        u_rear = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        geom_360 = compute_pairwise_geometry(
            x_rear, u_rear, r_r=1.0, r_o=3.0, r_a=14.0, alpha_rad=2.0 * math.pi
        )
        assert geom_360.visible_mask[0, 1]
        assert geom_360.M_o[0, 1]

        # Exact equality u_i . e_ij == cos(alpha/2) with alpha=120 deg -> c = cos(pi/3)
        c = math.cos(math.pi / 3.0)
        s = math.sqrt(1.0 - c * c)
        x_exact = np.array([[0.0, 0.0, 0.0], [2.0 * c, 2.0 * s, 0.0]], dtype=np.float64)
        u_exact = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        geom_120 = compute_pairwise_geometry(
            x_exact, u_exact, r_r=1.0, r_o=3.0, r_a=14.0, alpha_rad=2.0 * math.pi / 3.0
        )
        assert geom_120.visible_mask[0, 1]

    def test_blind_zone_filters_alignment_and_attraction_but_not_repulsion(self) -> None:
        # Agent 0 heading +x, neighbors directly behind (-x) at d=0.5 (zor), d=2.0 (zoo), d=5.0 (zoa)
        cfg = make_model_cfg(N=4, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        x = np.array(
            [
                [0.0, 0.0, 0.0],
                [-0.5, 0.0, 0.0],
                [-2.0, 0.0, 0.0],
                [-5.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        u = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        state = make_state(x, u)
        _, diag = step_couzin2002(state, cfg, return_diagnostics=True)

        assert diag.M_r[0, 1] and not diag.visible_mask[0, 1]
        assert not diag.M_o[0, 2]
        assert not diag.M_a[0, 3]
        assert diag.n_r[0] == 1
        assert diag.n_o[0] == 0
        assert diag.n_a[0] == 0
        np.testing.assert_allclose(diag.d_desired[0], [1.0, 0.0, 0.0], atol=1e-14)

        # Remove repulsion neighbor: rear zoo and zoa neighbors must still yield 0 social neighbors
        cfg3 = make_model_cfg(N=3, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        state3 = make_state(x[[0, 2, 3]], u[[0, 2, 3]])
        _, diag3 = step_couzin2002(state3, cfg3, return_diagnostics=True)
        assert diag3.n_r[0] == 0
        assert diag3.n_o[0] == 0
        assert diag3.n_a[0] == 0
        np.testing.assert_allclose(diag3.d_social[0], [0.0, 0.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(diag3.d_desired[0], [1.0, 0.0, 0.0], atol=1e-14)

    def test_repulsion_priority_overrides_alignment_and_attraction(self) -> None:
        # Agent 0 has 1 neighbor in zor (-y), 1 in zoo (+y heading +z), 1 in zoa (+x)
        cfg = make_model_cfg(N=4, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        state = make_state(
            [[0.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 2.0, 0.0], [5.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        )
        _, diag = step_couzin2002(state, cfg, return_diagnostics=True)
        assert diag.n_r[0] == 1
        assert diag.n_o[0] == 1
        assert diag.n_a[0] == 1
        np.testing.assert_allclose(diag.d_social[0], [0.0, 1.0, 0.0], atol=1e-14)
        np.testing.assert_allclose(diag.d_desired[0], [0.0, 1.0, 0.0], atol=1e-14)


class TestZeroWidthAndWeighting:
    def test_zero_width_zone_empty_set_handling(self) -> None:
        # Case A: delta_r_o = 0.0 -> r_o == r_r = 1.0, delta_r_a = 5.0 -> r_a = 6.0
        # Neighbor at exact d == r_r = 1.0 must NOT be in M_o; it must be in M_a.
        x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        u = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        geom_no_o = compute_pairwise_geometry(
            x, u, r_r=1.0, r_o=1.0, r_a=6.0, alpha_rad=math.radians(270.0), delta_r_o=0.0, delta_r_a=5.0
        )
        assert not np.any(geom_no_o.M_r)
        assert not np.any(geom_no_o.M_o)
        assert geom_no_o.M_a[0, 1]

        # Case B: delta_r_a = 0.0 -> r_a == r_o = 3.0, delta_r_o = 2.0
        # Neighbor at exact d == r_o = 3.0 must NOT be in M_a (nor M_o since d < r_o is strict)
        x_ro = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
        geom_no_a = compute_pairwise_geometry(
            x_ro, u, r_r=1.0, r_o=3.0, r_a=3.0, alpha_rad=math.radians(270.0), delta_r_o=2.0, delta_r_a=0.0
        )
        assert not np.any(geom_no_a.M_o)
        assert not np.any(geom_no_a.M_a)

        # Case C: both delta_r_o = 0 and delta_r_a = 0 at d == r_r
        geom_both_zero = compute_pairwise_geometry(
            x, u, r_r=1.0, r_o=1.0, r_a=1.0, alpha_rad=math.radians(270.0), delta_r_o=0.0, delta_r_a=0.0
        )
        assert not np.any(geom_both_zero.M_r)
        assert not np.any(geom_both_zero.M_o)
        assert not np.any(geom_both_zero.M_a)

    def test_unequal_zone_count_weighting(self) -> None:
        # Agent 0 at origin heading +x.
        # n_o = 3 visible alignment neighbors in zoo (d=2.0) all heading +y.
        # n_a = 1 visible attraction neighbor in zoa (d=5.0) at +z (heading +x).
        # Unnormalized sums: O = [0, 3, 0], A = [0, 0, 1] -> d_social = 0.5*(O + A) = [0, 1.5, 0.5]
        # Normalized desired = [0, 3, 1] / sqrt(10) != [0, 1, 1] / sqrt(2)
        cfg_3_1 = make_model_cfg(N=5, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        x_3_1 = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.8, 0.8, 0.0],
                [1.8, -0.8, 0.0],
                [0.0, 0.0, 5.0],
            ],
            dtype=np.float64,
        )
        u_3_1 = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        _, diag_3_1 = step_couzin2002(make_state(x_3_1, u_3_1), cfg_3_1, return_diagnostics=True)
        assert diag_3_1.n_o[0] == 3
        assert diag_3_1.n_a[0] == 1
        np.testing.assert_allclose(diag_3_1.O[0], [0.0, 3.0, 0.0], atol=1e-14)
        np.testing.assert_allclose(diag_3_1.A[0], [0.0, 0.0, 1.0], atol=1e-14)
        np.testing.assert_allclose(diag_3_1.d_social[0], [0.0, 1.5, 0.5], atol=1e-14)
        expected_3_1 = np.array([0.0, 3.0, 1.0]) / math.sqrt(10.0)
        np.testing.assert_allclose(diag_3_1.d_desired[0], expected_3_1, atol=1e-14)

        # Compare against n_o = 1, n_a = 1: weighting must shift cleanly
        cfg_1_1 = make_model_cfg(N=3, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        _, diag_1_1 = step_couzin2002(
            make_state(x_3_1[[0, 1, 4]], u_3_1[[0, 1, 4]]), cfg_1_1, return_diagnostics=True
        )
        assert diag_1_1.n_o[0] == 1
        assert diag_1_1.n_a[0] == 1
        expected_1_1 = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
        np.testing.assert_allclose(diag_1_1.d_desired[0], expected_1_1, atol=1e-14)
        assert diag_3_1.d_desired[0, 1] > diag_1_1.d_desired[0, 1]


class TestEdgeCasesAndTurning:
    def test_zero_vector_cancellation_fallback(self) -> None:
        # 1) Opposite repulsion neighbors cancel d_r -> fallback to u_0
        cfg3 = make_model_cfg(N=3, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, alpha_deg=270.0, sigma_rad=0.0)
        u0 = np.array([1.0, 2.0, -0.5])
        u0 = u0 / np.linalg.norm(u0)
        s_rep = make_state(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
            [u0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            normalize_u=False,
        )
        _, diag_rep = step_couzin2002(s_rep, cfg3, return_diagnostics=True)
        assert diag_rep.n_r[0] == 2
        np.testing.assert_allclose(diag_rep.d_r[0], 0.0, atol=1e-15)
        np.testing.assert_allclose(diag_rep.d_desired[0], u0, atol=1e-14)

        # 2) Opposite alignment headings cancel O -> fallback to u_0
        s_align = make_state(
            [[0.0, 0.0, 0.0], [2.0, 0.5, 0.0], [2.0, -0.5, 0.0]],
            [u0, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
            normalize_u=False,
        )
        _, diag_align = step_couzin2002(s_align, cfg3, return_diagnostics=True)
        assert diag_align.n_o[0] == 2
        np.testing.assert_allclose(diag_align.O[0], 0.0, atol=1e-15)
        np.testing.assert_allclose(diag_align.d_desired[0], u0, atol=1e-14)

        # 3) Symmetric visible attraction neighbors cancel A -> fallback to u_0
        # Place both orthogonal to u0 so both are visible (dot == 0 >= cos(135 deg))
        perp = np.array([-u0[1], u0[0], 0.0])
        perp = perp / np.linalg.norm(perp)
        s_attr = make_state(
            [np.zeros(3), 5.0 * perp, -5.0 * perp],
            [u0, u0, u0],
            normalize_u=False,
        )
        _, diag_attr = step_couzin2002(s_attr, cfg3, return_diagnostics=True)
        assert diag_attr.n_a[0] == 2
        np.testing.assert_allclose(diag_attr.A[0], 0.0, atol=1e-15)
        np.testing.assert_allclose(diag_attr.d_desired[0], u0, atol=1e-14)

    def test_single_agent_step(self) -> None:
        cfg = make_model_cfg(N=1, speed=3.0, dt=0.1, sigma_rad=0.0)
        u0 = np.array([[0.0, 0.6, 0.8]], dtype=np.float64)
        state = make_state([[1.0, -2.0, 3.0]], u0)
        next_state, diag = step_couzin2002(state, cfg, return_diagnostics=True)

        assert next_state.step == 1
        assert diag.coincidence_events == 0
        assert diag.n_r[0] == 0 and diag.n_o[0] == 0 and diag.n_a[0] == 0
        np.testing.assert_allclose(diag.d_desired[0], u0[0], atol=1e-15)
        np.testing.assert_allclose(next_state.u[0], u0[0], atol=1e-15)
        np.testing.assert_allclose(next_state.x[0], state.x[0] + 0.3 * u0[0], atol=1e-15)
        assert np.all(np.isfinite(next_state.x))
        assert np.all(np.isfinite(next_state.u))

    @pytest.mark.parametrize(
        "u0_raw",
        [
            [1.0, 0.0, 0.0],
            [0.3, -0.7, 0.64],
        ],
    )
    def test_exact_180_turn_deterministic_axis_and_clamping(self, u0_raw: list[float]) -> None:
        # Agent 0 heading u0; agent 1 directly ahead inside zor -> d_desired = -u0 (180 deg turn)
        theta_deg = 40.0
        dt = 0.1
        psi_max = math.radians(theta_deg) * dt
        cfg = make_model_cfg(N=2, r_r=1.0, speed=3.0, dt=dt, theta_deg_per_s=theta_deg, sigma_rad=0.0)
        u0 = np.array(u0_raw, dtype=np.float64)
        u0 = u0 / np.linalg.norm(u0)
        state = make_state([np.zeros(3), 0.5 * u0], [u0, u0], normalize_u=False)

        next_1, diag_1 = step_couzin2002(state, cfg, return_diagnostics=True)
        next_2, _ = step_couzin2002(state, cfg, return_diagnostics=True)

        assert diag_1.clamped_mask[0]
        assert diag_1.turn_angles[0] == pytest.approx(math.pi, abs=1e-12)
        np.testing.assert_allclose(np.linalg.norm(next_1.u[0]), 1.0, atol=1e-14)
        actual_angle = math.acos(float(np.clip(np.dot(u0, next_1.u[0]), -1.0, 1.0)))
        assert actual_angle == pytest.approx(psi_max, abs=1e-12)
        # Deterministic perpendicular axis yields identical output across runs
        np.testing.assert_array_equal(next_1.u[0], next_2.u[0])
        np.testing.assert_array_equal(next_1.x[0], next_2.x[0])

    def test_turn_rate_clamping_non_degenerate(self) -> None:
        # 90-degree turn clamped to theta * dt = 4 deg when theta=40 deg/s, dt=0.1
        cfg = make_model_cfg(N=2, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, theta_deg_per_s=40.0, dt=0.1, sigma_rad=0.0)
        state = make_state([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        next_state, diag = step_couzin2002(state, cfg, return_diagnostics=True)

        psi_max = math.radians(40.0) * 0.1
        assert diag.clamped_mask[0]
        assert diag.turn_angles[0] == pytest.approx(0.5 * math.pi, abs=1e-12)
        actual_angle = math.acos(float(np.clip(np.dot(state.u[0], next_state.u[0]), -1.0, 1.0)))
        assert actual_angle == pytest.approx(psi_max, abs=1e-12)

        # Unclamped 2-degree turn (< 4 deg max): u_next equals d_desired
        small_ang = math.radians(2.0)
        u1_small = [math.cos(small_ang), math.sin(small_ang), 0.0]
        state_small = make_state([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], u1_small])
        next_small, diag_small = step_couzin2002(state_small, cfg, return_diagnostics=True)
        assert not diag_small.clamped_mask[0]
        assert diag_small.turn_angles[0] == pytest.approx(small_ang, abs=1e-12)
        np.testing.assert_allclose(next_small.u[0], u1_small, atol=1e-14)

    def test_runtime_coincidence_guard_logs_and_stays_finite(self) -> None:
        # Agents 0 and 1 at exact same position; agent 2 in zor of both
        cfg = make_model_cfg(N=3, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, sigma_rad=0.0)
        state = make_state(
            [[0.0, 0.0, 0.0], [1.0e-15, 0.0, 0.0], [0.0, 0.5, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        next_state, diag = step_couzin2002(state, cfg, return_diagnostics=True)

        assert diag.coincidence_events == 1
        assert diag.coincident_mask[0, 1] and diag.coincident_mask[1, 0]
        assert not diag.coincident_mask[0, 0]
        assert np.all(np.isfinite(next_state.x))
        assert np.all(np.isfinite(next_state.u))
        assert np.all(np.isfinite(diag.d_r))
        assert np.all(np.isfinite(diag.d_desired))
        # Agent 2 repels from both coincident agents along +y
        np.testing.assert_allclose(diag.d_desired[2], [0.0, 1.0, 0.0], atol=1e-12)
        # Agent 0 still repels from non-coincident agent 2 along -y
        np.testing.assert_allclose(diag.d_desired[0], [0.0, -1.0, 0.0], atol=1e-12)

    def test_initialization_error_when_connectivity_impossible(self) -> None:
        # At (delta_r_o, delta_r_a) = (0, 0) with r_r=1.0 and R_init=5.0, N=100 is practically disconnected
        model_cfg = make_model_cfg(N=100, r_r=1.0, delta_r_o=0.0, delta_r_a=0.0, sigma_rad=0.05)
        init_cfg = ResolvedInitializationConfig(
            method="solid_sphere",
            sphere_radius=5.0,
            max_attempts=5,
            coincidence_tol=1.0e-10,
        )
        rng = np.random.default_rng(12345)
        with pytest.raises(InitializationError):
            initialize_swarm(model_cfg, init_cfg, rng)

        # Single agent N=1 can never have min_k_vis >= 1
        model_cfg_1 = make_model_cfg(N=1, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0)
        init_cfg_1 = ResolvedInitializationConfig(
            method="solid_sphere",
            sphere_radius=1.0,
            max_attempts=3,
            coincidence_tol=1.0e-10,
        )
        with pytest.raises(InitializationError):
            initialize_swarm(model_cfg_1, init_cfg_1, rng)
