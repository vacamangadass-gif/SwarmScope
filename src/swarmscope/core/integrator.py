"""Synchronous discrete-time NumPy integrator and lag ring-buffer turnover tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from numpy.typing import NDArray

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.config import ResolvedConfig, ResolvedModelConfig
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import RunStats, StepDiagnostics, SwarmState
from swarmscope.dynamics.base import DynamicsModel
from swarmscope.dynamics.fixed import FixedParamsDynamics


@dataclass
class RingBufferState:
    """In-rollout ring buffer state for fixed-lag turnover and group heading drift."""

    lag_steps: int
    x_hist: NDArray[np.float64]
    d_group_hat_hist: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]
    turnover_sum: float = 0.0
    heading_drift_sum: float = 0.0
    turnover_count: int = 0
    effective_knn: int = 0

    @classmethod
    def create(cls, lag_steps: int, n_agents: int, knn: int) -> RingBufferState:
        eff_knn = 0 if n_agents <= 1 else min(int(knn), n_agents - 1)
        return cls(
            lag_steps=int(lag_steps),
            x_hist=np.zeros((int(lag_steps), n_agents, 3), dtype=np.float64),
            d_group_hat_hist=np.zeros((int(lag_steps), 3), dtype=np.float64),
            valid_mask=np.zeros(int(lag_steps), dtype=bool),
            effective_knn=eff_knn,
        )

    def copy(self) -> RingBufferState:
        return RingBufferState(
            lag_steps=self.lag_steps,
            x_hist=self.x_hist.copy(),
            d_group_hat_hist=self.d_group_hat_hist.copy(),
            valid_mask=self.valid_mask.copy(),
            turnover_sum=self.turnover_sum,
            heading_drift_sum=self.heading_drift_sum,
            turnover_count=self.turnover_count,
            effective_knn=self.effective_knn,
        )


@dataclass(frozen=True)
class RolloutResult:
    """Outputs of a NumPy reference simulation rollout."""

    final_state: SwarmState
    stats: RunStats
    rng: SwarmRNG | None
    ring_buffer: RingBufferState | None
    x_traj: NDArray[np.float64] | None = None
    u_traj: NDArray[np.float64] | None = None
    snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = field(
        default_factory=dict
    )


def _group_heading_unit(u: NDArray[np.float64]) -> NDArray[np.float64]:
    u_sum = np.sum(u, axis=0)
    norm = float(np.linalg.norm(u_sum))
    if norm > 1.0e-12:
        return (u_sum / norm).astype(np.float64)
    return np.zeros(3, dtype=np.float64)


def compute_lag_turnover_and_drift(
    x_prev: NDArray[np.float64],
    x_curr: NDArray[np.float64],
    d_group_prev: NDArray[np.float64],
    d_group_curr: NDArray[np.float64],
    knn: int,
) -> tuple[float, float, int]:
    """Compute k-NN neighbor turnover and group heading drift between two frames."""
    prev_norm = float(np.linalg.norm(d_group_prev))
    curr_norm = float(np.linalg.norm(d_group_curr))
    if prev_norm > 1.0e-12 and curr_norm > 1.0e-12:
        cos_ang = float(np.clip(np.dot(d_group_prev, d_group_curr), -1.0, 1.0))
        drift = float(np.arccos(cos_ang))
    else:
        drift = 0.0

    n = x_curr.shape[0]
    if n <= 1:
        return 0.0, drift, 0

    k_eff = min(int(knn), n - 1)
    dx_prev = x_prev[None, :, :] - x_prev[:, None, :]
    d_prev = np.linalg.norm(dx_prev, axis=-1)
    np.fill_diagonal(d_prev, np.inf)
    nn_prev = np.argsort(d_prev, axis=1, kind="mergesort")[:, :k_eff]

    dx_curr = x_curr[None, :, :] - x_curr[:, None, :]
    d_curr = np.linalg.norm(dx_curr, axis=-1)
    np.fill_diagonal(d_curr, np.inf)
    nn_curr = np.argsort(d_curr, axis=1, kind="mergesort")[:, :k_eff]

    matches = np.sum(nn_prev[:, :, None] == nn_curr[:, None, :], axis=(1, 2))
    turnover = float(np.mean(1.0 - (matches / float(k_eff))))

    return turnover, drift, k_eff


def step_simulation(
    state: SwarmState,
    model_cfg: ResolvedModelConfig,
    *,
    dynamics_model: DynamicsModel | None = None,
    prev_obs: StepDiagnostics | None = None,
    noise_rng: np.random.Generator | None = None,
    noise_samples: object = None,
    return_diagnostics: bool = False,
) -> SwarmState | tuple[SwarmState, StepDiagnostics]:
    """Execute one step by resolving StepParams via DynamicsModel and stepping Couzin (2002)."""
    dyn = FixedParamsDynamics() if dynamics_model is None else dynamics_model
    step_params = dyn.compute_step_params(state, prev_obs, model_cfg)
    return step_couzin2002(
        state,
        step_params,
        dt=model_cfg.dt,
        noise_sampler=model_cfg.noise_sampler,
        noise_rng=noise_rng,
        noise_samples=noise_samples,
        return_diagnostics=return_diagnostics,
    )


def rollout_numpy(
    initial_state: SwarmState,
    cfg: ResolvedConfig | ResolvedModelConfig,
    *,
    steps: int | None = None,
    rng: SwarmRNG | None = None,
    dynamics_model: DynamicsModel | None = None,
    save_trajectories: bool = False,
    snapshot_steps: set[int] | None = None,
    steady_window_steps: int | None = None,
    turnover_lag_steps: int | None = None,
    turnover_knn: int | None = None,
    metric_stride: int = 1,
    ring_buffer: RingBufferState | None = None,
    total_target_step: int | None = None,
    on_step: Callable[[SwarmState, StepDiagnostics | None], None] | None = None,
) -> RolloutResult:
    """Run a synchronous float64 NumPy rollout with optional trajectory, snapshots, and turnover ring buffer."""
    if isinstance(cfg, ResolvedConfig):
        model_cfg = cfg.model
        n_steps = cfg.experiment.steps if steps is None else int(steps)
        steady_win = (
            cfg.analysis.steady_window_steps
            if steady_window_steps is None
            else int(steady_window_steps)
        )
        lag_steps = (
            cfg.analysis.turnover_lag_steps
            if turnover_lag_steps is None
            else int(turnover_lag_steps)
        )
        knn = cfg.analysis.turnover_knn if turnover_knn is None else int(turnover_knn)
    else:
        model_cfg = cfg
        if steps is None:
            raise ValueError("steps must be provided when passing ResolvedModelConfig")
        n_steps = int(steps)
        steady_win = 1000 if steady_window_steps is None else int(steady_window_steps)
        lag_steps = 100 if turnover_lag_steps is None else int(turnover_lag_steps)
        knn = 6 if turnover_knn is None else int(turnover_knn)

    dyn = FixedParamsDynamics() if dynamics_model is None else dynamics_model
    state = initial_state.copy()
    n_agents = state.n_agents
    start_step = state.step
    end_step = start_step + n_steps if total_target_step is None else int(total_target_step)
    steady_start = max(0, end_step - steady_win)

    rb = (
        RingBufferState.create(lag_steps=lag_steps, n_agents=n_agents, knn=knn)
        if ring_buffer is None
        else ring_buffer.copy()
    )

    x_traj = np.zeros((n_steps + 1, n_agents, 3), dtype=np.float64) if save_trajectories else None
    u_traj = np.zeros((n_steps + 1, n_agents, 3), dtype=np.float64) if save_trajectories else None
    snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}

    if x_traj is not None and u_traj is not None:
        x_traj[0] = state.x
        u_traj[0] = state.u

    if snapshot_steps is not None and state.step in snapshot_steps:
        snapshots[state.step] = (state.x.copy(), state.u.copy())

    # Record initial state in ring buffer only if this is the start of the rollout (not resumed after already recording it)
    slot0 = state.step % rb.lag_steps
    if not rb.valid_mask[slot0]:
        rb.x_hist[slot0] = state.x
        rb.d_group_hat_hist[slot0] = _group_heading_unit(state.u)
        rb.valid_mask[slot0] = True

    if on_step is not None and start_step == 0:
        on_step(state, None)

    prev_obs: StepDiagnostics | None = None
    total_coincidence_events = 0
    noise_rng = None if rng is None else rng.noise_rng

    for local_step in range(1, n_steps + 1):
        step_result = step_simulation(
            state,
            model_cfg,
            dynamics_model=dyn,
            prev_obs=prev_obs,
            noise_rng=noise_rng,
            return_diagnostics=True,
        )
        state, diag = step_result  # type: ignore[misc]
        total_coincidence_events += diag.coincidence_events
        prev_obs = diag

        if x_traj is not None and u_traj is not None:
            x_traj[local_step] = state.x
            u_traj[local_step] = state.u

        if snapshot_steps is not None and state.step in snapshot_steps:
            snapshots[state.step] = (state.x.copy(), state.u.copy())

        cur_t = state.step
        prev_t = cur_t - rb.lag_steps
        prev_slot = prev_t % rb.lag_steps
        if (
            steady_win > rb.lag_steps
            and cur_t >= steady_start + rb.lag_steps
            and prev_t >= 0
            and rb.valid_mask[prev_slot]
            and ((cur_t - steady_start) % metric_stride == 0)
        ):
            d_curr = _group_heading_unit(state.u)
            turnover_val, drift_val, eff_knn = compute_lag_turnover_and_drift(
                rb.x_hist[prev_slot],
                state.x,
                rb.d_group_hat_hist[prev_slot],
                d_curr,
                knn,
            )
            rb.turnover_sum += turnover_val
            rb.heading_drift_sum += drift_val
            rb.turnover_count += 1
            rb.effective_knn = eff_knn
            cur_slot = cur_t % rb.lag_steps
            rb.x_hist[cur_slot] = state.x
            rb.d_group_hat_hist[cur_slot] = d_curr
            rb.valid_mask[cur_slot] = True
        else:
            cur_slot = cur_t % rb.lag_steps
            rb.x_hist[cur_slot] = state.x
            rb.d_group_hat_hist[cur_slot] = _group_heading_unit(state.u)
            rb.valid_mask[cur_slot] = True

        if on_step is not None:
            on_step(state, diag)

    if rb.turnover_count > 0 and steady_win > rb.lag_steps:
        turnover_win = rb.turnover_sum / float(rb.turnover_count)
        heading_drift_win = rb.heading_drift_sum / float(rb.turnover_count)
        turnover_valid = True
    else:
        turnover_win = float("nan")
        heading_drift_win = float("nan")
        turnover_valid = False

    stats = RunStats(
        steps_completed=n_steps,
        total_coincidence_events=total_coincidence_events,
        turnover_win=turnover_win,
        heading_drift_win=heading_drift_win,
        turnover_valid=turnover_valid,
        turnover_count=rb.turnover_count,
        effective_knn=rb.effective_knn,
    )
    return RolloutResult(
        final_state=state,
        stats=stats,
        rng=rng,
        ring_buffer=rb,
        x_traj=x_traj,
        u_traj=u_traj,
        snapshots=snapshots,
    )
