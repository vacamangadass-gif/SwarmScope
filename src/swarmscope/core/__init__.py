"""Core simulation data structures, RNG streams, initialization, and integrators."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "InitializationError": ("swarmscope.core.init", "InitializationError"),
    "InitializationInfo": ("swarmscope.core.init", "InitializationInfo"),
    "initialize_swarm": ("swarmscope.core.init", "initialize_swarm"),
    "RingBufferState": ("swarmscope.core.integrator", "RingBufferState"),
    "RolloutResult": ("swarmscope.core.integrator", "RolloutResult"),
    "compute_lag_turnover_and_drift": (
        "swarmscope.core.integrator",
        "compute_lag_turnover_and_drift",
    ),
    "rollout_numpy": ("swarmscope.core.integrator", "rollout_numpy"),
    "step_simulation": ("swarmscope.core.integrator", "step_simulation"),
    "SwarmRNG": ("swarmscope.core.rng", "SwarmRNG"),
    "RunStats": ("swarmscope.core.state", "RunStats"),
    "StepDiagnostics": ("swarmscope.core.state", "StepDiagnostics"),
    "StepParams": ("swarmscope.core.state", "StepParams"),
    "SwarmState": ("swarmscope.core.state", "SwarmState"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
