"""Black-box symmetry, equivariance, and state immutability tests."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.behavior.turning import apply_turn_rate_clamping
from swarmscope.core.integrator import rollout_numpy
from swarmscope.core.state import StepParams, SwarmState
from tests.conftest import make_model_cfg, make_state


def _non_degenerate_swarm(n: int = 12, seed: int = 101) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a non-degenerate 3D configuration covering zor, zoo, and zoa without 180-deg ties."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, size=(n, 3))
    g = rng.normal(0.0, 1.0, size=(n, 3))
    u = g / np.linalg.norm(g, axis=-1, keepdims=True)
    speeds = rng.uniform(1.5, 4.5, size=n)
    return x.astype(np.float64), u.astype(np.float64), speeds.astype(np.float64)


class TestSymmetriesAndImmutability:
    def test_permutation_equivariance_with_injected_noise(self) -> None:
        n = 12
        x, u, speeds = _non_degenerate_swarm(n=n, seed=11)
        cfg = make_model_cfg(N=n, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, sigma_rad=0.1)
        params = StepParams(
            r_r=np.full(n, cfg.r_r),
            r_o=np.full(n, cfg.r_o),
            r_a=np.full(n, cfg.r_a),
            delta_r_o=np.full(n, cfg.delta_r_o),
            delta_r_a=np.full(n, cfg.delta_r_a),
            alpha_rad=np.full(n, cfg.alpha_rad),
            speed=speeds,
            theta_rad_per_s=np.full(n, cfg.theta_rad_per_s),
            sigma_rad=np.full(n, cfg.sigma_rad),
        )

        rng = np.random.default_rng(202)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
        delta = rng.normal(0.0, 0.1, size=n)

        state = SwarmState(x=x, u=u, step=0, speeds=speeds)
        next_orig, diag_orig = step_couzin2002(
            state,
            params,
            dt=cfg.dt,
            noise_sampler=cfg.noise_sampler,
            noise_samples=(phi, delta),
            return_diagnostics=True,
        )

        perm = rng.permutation(n)
        params_perm = StepParams(
            r_r=params.r_r[perm],
            r_o=params.r_o[perm],
            r_a=params.r_a[perm],
            delta_r_o=params.delta_r_o[perm],
            delta_r_a=params.delta_r_a[perm],
            alpha_rad=params.alpha_rad[perm],
            speed=params.speed[perm],
            theta_rad_per_s=params.theta_rad_per_s[perm],
            sigma_rad=params.sigma_rad[perm],
        )
        state_perm = SwarmState(x=x[perm], u=u[perm], step=0, speeds=speeds[perm])
        next_perm, diag_perm = step_couzin2002(
            state_perm,
            params_perm,
            dt=cfg.dt,
            noise_sampler=cfg.noise_sampler,
            noise_samples=(phi[perm], delta[perm]),
            return_diagnostics=True,
        )

        np.testing.assert_allclose(next_perm.x, next_orig.x[perm], atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(next_perm.u, next_orig.u[perm], atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(diag_perm.d_desired, diag_orig.d_desired[perm], atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(diag_perm.d_noisy, diag_orig.d_noisy[perm], atol=1e-13, rtol=0.0)
        np.testing.assert_array_equal(diag_perm.n_r, diag_orig.n_r[perm])
        np.testing.assert_array_equal(diag_perm.n_o, diag_orig.n_o[perm])
        np.testing.assert_array_equal(diag_perm.n_a, diag_orig.n_a[perm])

    def test_rigid_translation_equivariance(self) -> None:
        n = 12
        x, u, speeds = _non_degenerate_swarm(n=n, seed=22)
        cfg = make_model_cfg(N=n, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, sigma_rad=0.05)

        rng = np.random.default_rng(303)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
        delta = rng.normal(0.0, 0.05, size=n)

        shift = np.array([123.45, -67.89, 42.125], dtype=np.float64)
        state = make_state(x, u, speed=speeds, normalize_u=False)
        state_shifted = make_state(x + shift[None, :], u, speed=speeds, normalize_u=False)

        next_orig, diag_orig = step_couzin2002(
            state, cfg, noise_samples=(phi, delta), return_diagnostics=True
        )
        next_shifted, diag_shifted = step_couzin2002(
            state_shifted, cfg, noise_samples=(phi, delta), return_diagnostics=True
        )

        np.testing.assert_allclose(next_shifted.x, next_orig.x + shift[None, :], atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(next_shifted.u, next_orig.u, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(diag_shifted.d_desired, diag_orig.d_desired, atol=1e-13, rtol=0.0)

    def test_so3_rotation_equivariance_zero_noise_and_equivariant_noisy_turn(self) -> None:
        n = 12
        x, u, _ = _non_degenerate_swarm(n=n, seed=33)
        cfg = make_model_cfg(N=n, r_r=1.0, delta_r_o=2.0, delta_r_a=11.0, sigma_rad=0.0)

        # Arbitrary non-axis-aligned proper rotation in SO(3)
        rot = Rotation.from_euler("zyx", [0.73, -0.41, 1.19]).as_matrix()
        assert np.linalg.det(rot) > 0.999999999999
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-14)

        state = make_state(x, u, speed=3.0, normalize_u=False)
        state_rot = make_state(x @ rot.T, u @ rot.T, speed=3.0, normalize_u=False)

        # Single-step zero-noise SO(3) equivariance
        next_orig, diag_orig = step_couzin2002(state, cfg, return_diagnostics=True)
        next_rot, diag_rot = step_couzin2002(state_rot, cfg, return_diagnostics=True)

        assert not np.any(diag_orig.turn_angles > np.pi - 1e-6)
        np.testing.assert_allclose(diag_rot.d_desired, diag_orig.d_desired @ rot.T, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(next_rot.u, next_orig.u @ rot.T, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(next_rot.x, next_orig.x @ rot.T, atol=1e-12, rtol=0.0)

        # Multi-step (5 steps) zero-noise SO(3) equivariance
        res_orig = rollout_numpy(state, cfg, steps=5, save_trajectories=True)
        res_rot = rollout_numpy(state_rot, cfg, steps=5, save_trajectories=True)
        assert res_orig.x_traj is not None and res_rot.x_traj is not None
        assert res_orig.u_traj is not None and res_rot.u_traj is not None
        np.testing.assert_allclose(res_rot.x_traj, res_orig.x_traj @ rot.T, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(res_rot.u_traj, res_orig.u_traj @ rot.T, atol=1e-12, rtol=0.0)

        # Equivariantly transformed d_noisy also preserves turn-rate clamping SO(3) equivariance
        rng = np.random.default_rng(404)
        d_noisy_raw = u + rng.normal(0.0, 0.25, size=(n, 3))
        d_noisy = d_noisy_raw / np.linalg.norm(d_noisy_raw, axis=-1, keepdims=True)
        u_next_a, _, _ = apply_turn_rate_clamping(u, d_noisy, cfg.theta_rad_per_s, cfg.dt)
        u_next_b, _, _ = apply_turn_rate_clamping(
            u @ rot.T, d_noisy @ rot.T, cfg.theta_rad_per_s, cfg.dt
        )
        np.testing.assert_allclose(u_next_b, u_next_a @ rot.T, atol=1e-12, rtol=0.0)

    def test_old_state_immutability_across_step_and_rollout(self) -> None:
        n = 8
        x, u, speeds = _non_degenerate_swarm(n=n, seed=44)
        state = SwarmState(x=x.copy(), u=u.copy(), step=3, speeds=speeds.copy())
        x_snap = state.x.copy()
        u_snap = state.u.copy()
        speeds_snap = state.speeds.copy()

        cfg = make_model_cfg(N=n, sigma_rad=0.05)
        rng = np.random.default_rng(505)
        next_state = step_couzin2002(state, cfg, noise_rng=rng)

        assert state.step == 3
        np.testing.assert_array_equal(state.x, x_snap)
        np.testing.assert_array_equal(state.u, u_snap)
        np.testing.assert_array_equal(state.speeds, speeds_snap)
        assert not np.shares_memory(state.x, next_state.x)
        assert not np.shares_memory(state.u, next_state.u)
        assert not np.shares_memory(state.speeds, next_state.speeds)

        # Rollout also leaves initial state untouched
        cfg0 = make_model_cfg(N=n, sigma_rad=0.0)
        res = rollout_numpy(state, cfg0, steps=4)
        assert state.step == 3
        assert res.final_state.step == 7
        np.testing.assert_array_equal(state.x, x_snap)
        np.testing.assert_array_equal(state.u, u_snap)
        np.testing.assert_array_equal(state.speeds, speeds_snap)
