"""Abstract dynamics interface for generating per-step agent behavioral parameters."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from swarmscope.config import ResolvedModelConfig
from swarmscope.core.state import StepDiagnostics, StepParams, SwarmState


@runtime_checkable
class DynamicsModel(Protocol):
    """Protocol for computing per-agent StepParams at each simulation step."""

    def compute_step_params(
        self,
        state: SwarmState,
        obs: StepDiagnostics | None,
        model_cfg: ResolvedModelConfig,
    ) -> StepParams:
        """Return per-agent StepParams for the upcoming step."""
        ...
