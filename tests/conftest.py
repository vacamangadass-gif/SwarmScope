"""Shared fixtures and helpers for SwarmScope black-box verification tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
import numpy as np
import pytest

from swarmscope.config import (
    ResolvedConfig,
    ResolvedModelConfig,
    validate_and_resolve_config,
)
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import StepParams, SwarmState

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def compose_raw_dict(overrides: list[str] | None = None) -> dict[str, Any]:
    """Compose the root Hydra config with optional overrides into a plain resolved dict."""
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
            cfg = compose(config_name="config", overrides=overrides or [])
            raw = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(raw, dict)
            return raw  # type: ignore[return-value]
    finally:
        GlobalHydra.instance().clear()


def compose_resolved(overrides: list[str] | None = None) -> ResolvedConfig:
    """Compose and validate the Hydra config with optional overrides."""
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
            cfg = compose(config_name="config", overrides=overrides or [])
            return validate_and_resolve_config(cfg)
    finally:
        GlobalHydra.instance().clear()


def make_model_cfg(
    *,
    N: int = 2,
    r_r: float = 1.0,
    delta_r_o: float = 2.0,
    delta_r_a: float = 11.0,
    alpha_deg: float = 270.0,
    speed: float = 3.0,
    dt: float = 0.1,
    theta_deg_per_s: float = 40.0,
    sigma_rad: float = 0.0,
    noise_sampler: str = "tangent_azimuth_signed_gaussian",
) -> ResolvedModelConfig:
    """Construct a ResolvedModelConfig via the public config validator."""
    raw = compose_raw_dict()
    raw["model"].update(
        {
            "N": N,
            "radius_mode": "zone_width",
            "r_r": r_r,
            "delta_r_o": delta_r_o,
            "delta_r_a": delta_r_a,
            "r_o": None,
            "r_a": None,
            "alpha": alpha_deg,
            "speed": speed,
            "dt": dt,
            "theta": theta_deg_per_s,
            "sigma": sigma_rad,
            "noise_sampler": noise_sampler,
        }
    )
    return validate_and_resolve_config(raw).model


def make_state(
    x: np.ndarray | list[list[float]],
    u: np.ndarray | list[list[float]],
    *,
    speed: float | np.ndarray | list[float] = 3.0,
    step: int = 0,
    normalize_u: bool = True,
) -> SwarmState:
    """Construct a float64 SwarmState with optional unit-normalization of headings."""
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    if normalize_u:
        norms = np.linalg.norm(u_arr, axis=-1, keepdims=True)
        u_arr = u_arr / norms
    n = x_arr.shape[0]
    if np.ndim(speed) == 0:
        speeds_arr = np.full(n, float(speed), dtype=np.float64)
    else:
        speeds_arr = np.asarray(speed, dtype=np.float64)
    return SwarmState(x=x_arr, u=u_arr, step=step, speeds=speeds_arr)


@pytest.fixture
def baseline_raw_config() -> dict[str, Any]:
    """Fresh mutable copy of the resolved baseline configuration dict."""
    return deepcopy(compose_raw_dict())


@pytest.fixture
def baseline_resolved_config() -> ResolvedConfig:
    """Validated baseline ResolvedConfig (couzin2002 + fig3_pilot)."""
    return compose_resolved()


@pytest.fixture
def rng_factory():
    """Factory creating deterministic SwarmRNG instances."""
    return lambda seed=0: SwarmRNG.from_seed(seed)


@pytest.fixture
def make_step_params():
    """Helper building StepParams from ResolvedModelConfig."""
    return lambda model_cfg, n=None: StepParams.from_model_config(model_cfg, n_agents=n)
