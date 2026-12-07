"""Reference 6-step synchronous Couzin (2002) NumPy step function."""

from __future__ import annotations

from typing import Any, overload, Literal
import numpy as np

from swarmscope.behavior.noise import apply_spherical_noise
from swarmscope.behavior.perception import compute_desired_directions
from swarmscope.behavior.turning import apply_turn_rate_clamping
from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.config import ResolvedConfig, ResolvedModelConfig
from swarmscope.core.state import StepDiagnostics, StepParams, SwarmState


@overload
def step_couzin2002(
    state: SwarmState,
    step_params_or_cfg: StepParams | ResolvedModelConfig | ResolvedConfig,
    *,
    dt: float | None = None,
    noise_sampler: str | None = None,
    noise_rng: np.random.Generator | None = None,
    noise_samples: Any = None,
    return_diagnostics: Literal[False] = False,
) -> SwarmState: ...


@overload
def step_couzin2002(
    state: SwarmState,
    step_params_or_cfg: StepParams | ResolvedModelConfig | ResolvedConfig,
    *,
    dt: float | None = None,
    noise_sampler: str | None = None,
    noise_rng: np.random.Generator | None = None,
    noise_samples: Any = None,
    return_diagnostics: Literal[True],
) -> tuple[SwarmState, StepDiagnostics]: ...


def step_couzin2002(
    state: SwarmState,
    step_params_or_cfg: StepParams | ResolvedModelConfig | ResolvedConfig,
    *,
    dt: float | None = None,
    noise_sampler: str | None = None,
    noise_rng: np.random.Generator | None = None,
    noise_samples: Any = None,
    return_diagnostics: bool = False,
) -> SwarmState | tuple[SwarmState, StepDiagnostics]:
    """Execute one synchronous 6-step Couzin et al. (2002) update in float64."""
    n = state.n_agents
    if isinstance(step_params_or_cfg, ResolvedConfig):
        model_cfg = step_params_or_cfg.model
        params = StepParams.from_model_config(model_cfg, n_agents=n)
        dt_val = model_cfg.dt if dt is None else float(dt)
        sampler_val = model_cfg.noise_sampler if noise_sampler is None else str(noise_sampler)
    elif isinstance(step_params_or_cfg, ResolvedModelConfig):
        params = StepParams.from_model_config(step_params_or_cfg, n_agents=n)
        dt_val = step_params_or_cfg.dt if dt is None else float(dt)
        sampler_val = (
            step_params_or_cfg.noise_sampler
            if noise_sampler is None
            else str(noise_sampler)
        )
    elif isinstance(step_params_or_cfg, StepParams):
        params = step_params_or_cfg
        dt_val = 0.1 if dt is None else float(dt)
        sampler_val = (
            "tangent_azimuth_signed_gaussian"
            if noise_sampler is None
            else str(noise_sampler)
        )
    else:
        raise TypeError(
            "step_params_or_cfg must be StepParams, ResolvedModelConfig, or ResolvedConfig"
        )

    geom = compute_pairwise_geometry(
        state.x,
        state.u,
        r_r=params.r_r,
        r_o=params.r_o,
        r_a=params.r_a,
        alpha_rad=params.alpha_rad,
        delta_r_o=params.delta_r_o,
        delta_r_a=params.delta_r_a,
    )
    perc = compute_desired_directions(state.u, geom)
    d_noisy = apply_spherical_noise(
        perc.d_desired,
        sigma_rad=params.sigma_rad,
        noise_sampler=sampler_val,
        rng=noise_rng,
        noise_samples=noise_samples,
    )
    u_next, turn_angles, clamped_mask = apply_turn_rate_clamping(
        state.u,
        d_noisy,
        theta_rad_per_s=params.theta_rad_per_s,
        dt=dt_val,
    )
    x_next = state.x + (params.speed * dt_val)[:, None] * u_next
    next_state = SwarmState(
        x=x_next,
        u=u_next,
        step=state.step + 1,
        speeds=params.speed.copy(),
    )

    if not return_diagnostics:
        return next_state

    diagnostics = StepDiagnostics(
        d_r=perc.d_r,
        O=perc.O,
        A=perc.A,
        d_social=perc.d_social,
        d_desired=perc.d_desired,
        d_noisy=d_noisy,
        M_r=geom.M_r,
        M_o=geom.M_o,
        M_a=geom.M_a,
        visible_mask=geom.visible_mask,
        n_r=perc.n_r,
        n_o=perc.n_o,
        n_a=perc.n_a,
        coincident_mask=geom.coincident_mask,
        coincidence_events=geom.coincidence_events,
        turn_angles=turn_angles,
        clamped_mask=clamped_mask,
    )
    return next_state, diagnostics
