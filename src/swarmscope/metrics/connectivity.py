"""Perception graph neighbor counts and weakly connected component metrics."""

from __future__ import annotations

from collections import deque
from typing import Any
import numpy as np
from numpy.typing import NDArray

from swarmscope.behavior.zones import PairwiseGeometry, compute_pairwise_geometry
from swarmscope.config import ResolvedModelConfig


def compute_connected_components(
    adj: NDArray[np.bool_],
) -> tuple[int, float, NDArray[np.int64], NDArray[np.int64]]:
    """Compute weakly connected components via BFS on undirected adjacency matrix.

    Returns (K, L, component_labels, component_sizes) where:
      - K: number of connected components (int >= 1)
      - L: largest component fraction max_c |C_c| / N (float)
      - component_labels: int64[N] component ID per agent in 0..K-1
      - component_sizes: int64[K] number of agents in each component
    """
    adj_arr = np.asarray(adj, dtype=bool)
    if adj_arr.ndim != 2 or adj_arr.shape[0] != adj_arr.shape[1] or adj_arr.shape[0] < 1:
        raise ValueError(
            f"Expected square boolean adjacency matrix (N, N) with N >= 1, got {adj_arr.shape}"
        )

    n = adj_arr.shape[0]
    sym_adj = adj_arr | adj_arr.T

    labels = np.full(n, -1, dtype=np.int64)
    sizes_list: list[int] = []
    comp_id = 0

    for start in range(n):
        if labels[start] != -1:
            continue
        queue: deque[int] = deque([start])
        labels[start] = comp_id
        comp_size = 0
        while queue:
            cur = queue.popleft()
            comp_size += 1
            neighbors = np.flatnonzero(sym_adj[cur] & (labels == -1))
            for nb in neighbors:
                labels[nb] = comp_id
                queue.append(int(nb))
        sizes_list.append(comp_size)
        comp_id += 1

    component_sizes = np.asarray(sizes_list, dtype=np.int64)
    k_count = int(comp_id)
    largest_frac = float(np.max(component_sizes)) / float(n)
    return k_count, largest_frac, labels, component_sizes


def compute_connectivity_metrics(
    x: NDArray[np.float64] | PairwiseGeometry | None = None,
    u: NDArray[np.float64] | None = None,
    *,
    model_cfg: ResolvedModelConfig | None = None,
    geom: PairwiseGeometry | None = None,
    r_r: float | NDArray[np.float64] | None = None,
    r_o: float | NDArray[np.float64] | None = None,
    r_a: float | NDArray[np.float64] | None = None,
    alpha_rad: float | NDArray[np.float64] | None = None,
    delta_r_o: float | NDArray[np.float64] | None = None,
    delta_r_a: float | NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Compute directed perception neighbor counts and undirected weak connectivity metrics."""
    if isinstance(x, PairwiseGeometry):
        resolved_geom = x
    elif geom is not None:
        resolved_geom = geom
    else:
        if x is None or u is None:
            raise ValueError("Must provide either PairwiseGeometry `geom` or both `x` and `u`")
        if model_cfg is not None:
            r_r_val: float | NDArray[np.float64] = model_cfg.r_r if r_r is None else r_r
            r_o_val: float | NDArray[np.float64] = model_cfg.r_o if r_o is None else r_o
            r_a_val: float | NDArray[np.float64] = model_cfg.r_a if r_a is None else r_a
            alpha_val: float | NDArray[np.float64] = (
                model_cfg.alpha_rad if alpha_rad is None else alpha_rad
            )
            dro_val = model_cfg.delta_r_o if delta_r_o is None else delta_r_o
            dra_val = model_cfg.delta_r_a if delta_r_a is None else delta_r_a
        else:
            if r_r is None or r_o is None or r_a is None or alpha_rad is None:
                raise ValueError(
                    "Must provide model_cfg or explicit (r_r, r_o, r_a, alpha_rad) when geom is None"
                )
            r_r_val = r_r
            r_o_val = r_o
            r_a_val = r_a
            alpha_val = alpha_rad
            dro_val = delta_r_o
            dra_val = delta_r_a

        resolved_geom = compute_pairwise_geometry(
            x,
            u,
            r_r=r_r_val,
            r_o=r_o_val,
            r_a=r_a_val,
            alpha_rad=alpha_val,
            delta_r_o=dro_val,
            delta_r_a=dra_val,
        )

    detect_ij = resolved_geom.M_r | resolved_geom.M_o | resolved_geom.M_a
    n_r = np.sum(resolved_geom.M_r, axis=1, dtype=np.int64)
    n_o = np.sum(resolved_geom.M_o, axis=1, dtype=np.int64)
    n_a = np.sum(resolved_geom.M_a, axis=1, dtype=np.int64)
    k_vis = np.sum(detect_ij, axis=1, dtype=np.int64)

    sym_adj = detect_ij | detect_ij.T
    k_count, largest_frac, component_labels, component_sizes = compute_connected_components(
        sym_adj
    )

    return {
        "detect_matrix": detect_ij,
        "adjacency_matrix": sym_adj,
        "n_r": n_r,
        "n_o": n_o,
        "n_a": n_a,
        "k_vis": k_vis,
        "k_vis_mean": float(np.mean(k_vis)),
        "k_vis_min": int(np.min(k_vis)),
        "k_vis_max": int(np.max(k_vis)),
        "n_r_mean": float(np.mean(n_r)),
        "n_o_mean": float(np.mean(n_o)),
        "n_a_mean": float(np.mean(n_a)),
        "K": k_count,
        "L": largest_frac,
        "component_labels": component_labels,
        "component_sizes": component_sizes,
    }
