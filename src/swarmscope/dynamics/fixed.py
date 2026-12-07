"""Fixed-parameter dynamics for the Couzin (2002) baseline model."""

from __future__ import annotations

from swarmscope.config import ResolvedModelConfig
from swarmscope.core.state import StepDiagnostics, StepParams, SwarmState


class FixedParamsDynamics:
    """Baseline dynamics broadcasting constant model parameters to all agents."""

    def compute_step_params(
        self,
        state: SwarmState,
        obs: StepDiagnostics | None,
        model_cfg: ResolvedModelConfig,
    ) -> StepParams:
        del obs
        return StepParams.from_model_config(model_cfg, n_agents=state.n_agents)
