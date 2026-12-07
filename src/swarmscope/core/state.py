"""Core simulation state, per-step parameters, and diagnostic containers."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from swarmscope.config import ResolvedModelConfig


@dataclass
class SwarmState:
    """Synchronous 3D swarm state at discrete step index `step`."""

    x: NDArray[np.float64]
    u: NDArray[np.float64]
    step: int
    speeds: NDArray[np.float64]

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.u = np.asarray(self.u, dtype=np.float64)
        self.speeds = np.asarray(self.speeds, dtype=np.float64)
        self.step = int(self.step)

        if self.x.ndim != 2 or self.x.shape[1] != 3:
            raise ValueError(f"SwarmState.x must have shape (N, 3), got {self.x.shape}")
        n = self.x.shape[0]
        if self.u.shape != (n, 3):
            raise ValueError(f"SwarmState.u must have shape ({n}, 3), got {self.u.shape}")
        if self.speeds.shape != (n,):
            raise ValueError(
                f"SwarmState.speeds must have shape ({n},), got {self.speeds.shape}"
            )
        if n < 1:
            raise ValueError("SwarmState must contain at least N >= 1 agent")

    @property
    def n_agents(self) -> int:
        return int(self.x.shape[0])

    def copy(self) -> SwarmState:
        return SwarmState(
            x=self.x.copy(),
            u=self.u.copy(),
            step=self.step,
            speeds=self.speeds.copy(),
        )


@dataclass(frozen=True)
class StepParams:
    """Per-agent float64[N] behavioral parameters passed into a single simulation step."""

    r_r: NDArray[np.float64]
    r_o: NDArray[np.float64]
    r_a: NDArray[np.float64]
    delta_r_o: NDArray[np.float64]
    delta_r_a: NDArray[np.float64]
    alpha_rad: NDArray[np.float64]
    speed: NDArray[np.float64]
    theta_rad_per_s: NDArray[np.float64]
    sigma_rad: NDArray[np.float64]

    @classmethod
    def from_model_config(
        cls, model_cfg: ResolvedModelConfig, n_agents: int | None = None
    ) -> StepParams:
        n = model_cfg.N if n_agents is None else int(n_agents)
        return cls(
            r_r=np.full(n, model_cfg.r_r, dtype=np.float64),
            r_o=np.full(n, model_cfg.r_o, dtype=np.float64),
            r_a=np.full(n, model_cfg.r_a, dtype=np.float64),
            delta_r_o=np.full(n, model_cfg.delta_r_o, dtype=np.float64),
            delta_r_a=np.full(n, model_cfg.delta_r_a, dtype=np.float64),
            alpha_rad=np.full(n, model_cfg.alpha_rad, dtype=np.float64),
            speed=np.full(n, model_cfg.speed, dtype=np.float64),
            theta_rad_per_s=np.full(n, model_cfg.theta_rad_per_s, dtype=np.float64),
            sigma_rad=np.full(n, model_cfg.sigma_rad, dtype=np.float64),
        )


@dataclass(frozen=True)
class StepDiagnostics:
    """Intermediate per-step diagnostic vectors, masks, and counts."""

    d_r: NDArray[np.float64]
    O: NDArray[np.float64]
    A: NDArray[np.float64]
    d_social: NDArray[np.float64]
    d_desired: NDArray[np.float64]
    d_noisy: NDArray[np.float64]
    M_r: NDArray[np.bool_]
    M_o: NDArray[np.bool_]
    M_a: NDArray[np.bool_]
    visible_mask: NDArray[np.bool_]
    n_r: NDArray[np.int64]
    n_o: NDArray[np.int64]
    n_a: NDArray[np.int64]
    coincident_mask: NDArray[np.bool_]
    coincidence_events: int
    turn_angles: NDArray[np.float64]
    clamped_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class RunStats:
    """Rollout-level diagnostics and in-rollout steady-window turnover statistics."""

    steps_completed: int
    total_coincidence_events: int
    turnover_win: float
    heading_drift_win: float
    turnover_valid: bool
    turnover_count: int
    effective_knn: int
