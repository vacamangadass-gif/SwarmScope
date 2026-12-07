"""Uniform solid-sphere position & unit-sphere heading initialization with connectivity checks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.config import ResolvedInitializationConfig, ResolvedModelConfig
from swarmscope.core.state import StepParams, SwarmState


class InitializationError(RuntimeError):
    """Raised when valid connected initial states cannot be drawn within `max_attempts`."""


@dataclass(frozen=True)
class InitializationInfo:
    """Diagnostic metadata recorded for each initialization."""

    init_sphere_radius: float
    init_density: float
    rejection_count: int
    K0: int
    min_k_vis: int


def _sample_unit_vectors(n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    g = rng.normal(0.0, 1.0, size=(n, 3))
    norms = np.linalg.norm(g, axis=-1)
    bad = norms < 1.0e-12
    while np.any(bad):
        k = int(np.sum(bad))
        g[bad] = rng.normal(0.0, 1.0, size=(k, 3))
        norms = np.linalg.norm(g, axis=-1)
        bad = norms < 1.0e-12
    return (g / norms[:, None]).astype(np.float64)


def _sample_solid_sphere_positions(
    n: int,
    radius: float,
    rng: np.random.Generator,
    coincidence_tol: float,
    max_coincidence_retries: int = 1000,
) -> NDArray[np.float64]:
    w_hat = _sample_unit_vectors(n, rng)
    v = rng.uniform(0.0, 1.0, size=n)
    x = (radius * np.cbrt(v)[:, None] * w_hat).astype(np.float64)
    if n <= 1 or coincidence_tol <= 0.0:
        return x

    for _ in range(max_coincidence_retries):
        dx = x[None, :, :] - x[:, None, :]
        d = np.linalg.norm(dx, axis=-1)
        np.fill_diagonal(d, np.inf)
        too_close = d < coincidence_tol
        if not np.any(too_close):
            return x
        # Resample colliding agents (upper-triangle column indices)
        upper_rows, upper_cols = np.where(np.triu(too_close, k=1))
        del upper_rows
        colliding = np.unique(upper_cols)
        k = int(colliding.shape[0])
        w_new = _sample_unit_vectors(k, rng)
        v_new = rng.uniform(0.0, 1.0, size=k)
        x[colliding] = radius * np.cbrt(v_new)[:, None] * w_new

    raise InitializationError(
        f"Failed to sample {n} non-coincident positions within {max_coincidence_retries} retries"
    )


def _count_connected_components(adj: NDArray[np.bool_]) -> int:
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    components = 0
    for start in range(n):
        if visited[start]:
            continue
        components += 1
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            cur = queue.popleft()
            neighbors = np.flatnonzero(adj[cur] & ~visited)
            for nb in neighbors:
                visited[nb] = True
                queue.append(int(nb))
    return components


def initialize_swarm(
    model_cfg: ResolvedModelConfig,
    init_cfg: ResolvedInitializationConfig,
    init_rng: np.random.Generator,
    *,
    step_params: StepParams | None = None,
    sphere_radius: float | None = None,
) -> tuple[SwarmState, InitializationInfo]:
    """Sample initial positions and headings and verify actual-perception connectivity."""
    n = model_cfg.N
    radius = init_cfg.sphere_radius if sphere_radius is None else float(sphere_radius)
    if radius <= 0.0 or not math.isfinite(radius):
        raise ValueError(f"sphere_radius must be finite and > 0, got {radius!r}")

    if step_params is None:
        r_r: float | NDArray[np.float64] = model_cfg.r_r
        r_o: float | NDArray[np.float64] = model_cfg.r_o
        r_a: float | NDArray[np.float64] = model_cfg.r_a
        alpha_rad: float | NDArray[np.float64] = model_cfg.alpha_rad
        delta_r_o: float | NDArray[np.float64] = model_cfg.delta_r_o
        delta_r_a: float | NDArray[np.float64] = model_cfg.delta_r_a
        speeds = np.full(n, model_cfg.speed, dtype=np.float64)
    else:
        r_r = step_params.r_r
        r_o = step_params.r_o
        r_a = step_params.r_a
        alpha_rad = step_params.alpha_rad
        delta_r_o = step_params.delta_r_o
        delta_r_a = step_params.delta_r_a
        speeds = step_params.speed.copy()

    init_density = float(n) / ((4.0 / 3.0) * math.pi * (radius ** 3))

    for attempt in range(init_cfg.max_attempts):
        u = _sample_unit_vectors(n, init_rng)
        x = _sample_solid_sphere_positions(
            n, radius, init_rng, coincidence_tol=init_cfg.coincidence_tol
        )
        geom = compute_pairwise_geometry(
            x,
            u,
            r_r=r_r,
            r_o=r_o,
            r_a=r_a,
            alpha_rad=alpha_rad,
            delta_r_o=delta_r_o,
            delta_r_a=delta_r_a,
        )
        detected = geom.M_r | geom.M_o | geom.M_a
        k_vis = np.sum(detected, axis=1)
        min_k_vis = int(np.min(k_vis))
        if min_k_vis >= 1:
            sym_adj = detected | detected.T
            k0 = _count_connected_components(sym_adj)
            state = SwarmState(x=x, u=u, step=0, speeds=speeds)
            info = InitializationInfo(
                init_sphere_radius=radius,
                init_density=init_density,
                rejection_count=attempt,
                K0=k0,
                min_k_vis=min_k_vis,
            )
            return state, info

    raise InitializationError(
        f"Failed to initialize connected swarm (min_k_vis >= 1) within "
        f"{init_cfg.max_attempts} attempts (N={n}, sphere_radius={radius}, "
        f"r_r={model_cfg.r_r}, r_o={model_cfg.r_o}, r_a={model_cfg.r_a})"
    )
