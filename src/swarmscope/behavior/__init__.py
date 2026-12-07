"""Behavioral rules for Couzin (2002) 3D collective motion."""

from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.behavior.noise import (
    apply_spherical_noise,
    build_tangent_basis,
    sample_noise_params,
)
from swarmscope.behavior.perception import PerceptionResult, compute_desired_directions
from swarmscope.behavior.turning import apply_turn_rate_clamping
from swarmscope.behavior.zones import PairwiseGeometry, compute_pairwise_geometry

__all__ = [
    "PairwiseGeometry",
    "PerceptionResult",
    "apply_spherical_noise",
    "apply_turn_rate_clamping",
    "build_tangent_basis",
    "compute_desired_directions",
    "compute_pairwise_geometry",
    "sample_noise_params",
    "step_couzin2002",
]
