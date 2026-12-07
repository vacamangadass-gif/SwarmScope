"""Pairwise geometry, blind-zone visibility, and Couzin (2002) interaction zone masks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairwiseGeometry:
    """Pairwise displacements, distances, unit directions, and interaction masks."""

    dx: NDArray[np.float64]
    d: NDArray[np.float64]
    e: NDArray[np.float64]
    coincident_mask: NDArray[np.bool_]
    coincidence_events: int
    visible_mask: NDArray[np.bool_]
    M_r: NDArray[np.bool_]
    M_o: NDArray[np.bool_]
    M_a: NDArray[np.bool_]


def compute_pairwise_geometry(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    r_r: float | NDArray[np.float64],
    r_o: float | NDArray[np.float64],
    r_a: float | NDArray[np.float64],
    alpha_rad: float | NDArray[np.float64],
    delta_r_o: float | NDArray[np.float64] | None = None,
    delta_r_a: float | NDArray[np.float64] | None = None,
) -> PairwiseGeometry:
    """Compute pairwise distances, unit directions, blind-zone visibility, and zor/zoo/zoa masks."""
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    n = x_arr.shape[0]
    if x_arr.shape != (n, 3) or u_arr.shape != (n, 3):
        raise ValueError(f"Expected x, u of shape (N, 3), got {x_arr.shape} and {u_arr.shape}")

    r_r_arr = np.broadcast_to(np.asarray(r_r, dtype=np.float64), (n,))
    r_o_arr = np.broadcast_to(np.asarray(r_o, dtype=np.float64), (n,))
    r_a_arr = np.broadcast_to(np.asarray(r_a, dtype=np.float64), (n,))
    alpha_arr = np.broadcast_to(np.asarray(alpha_rad, dtype=np.float64), (n,))

    if delta_r_o is None:
        delta_r_o_arr = r_o_arr - r_r_arr
    else:
        delta_r_o_arr = np.broadcast_to(np.asarray(delta_r_o, dtype=np.float64), (n,))

    if delta_r_a is None:
        delta_r_a_arr = r_a_arr - r_o_arr
    else:
        delta_r_a_arr = np.broadcast_to(np.asarray(delta_r_a, dtype=np.float64), (n,))

    dx = x_arr[None, :, :] - x_arr[:, None, :]
    d = np.linalg.norm(dx, axis=-1)

    non_self = ~np.eye(n, dtype=bool)
    coincident_mask = non_self & (d < 1.0e-12)
    valid_dir = non_self & (d >= 1.0e-12)
    safe_d = np.where(valid_dir, d, 1.0)
    e = np.where(valid_dir[:, :, None], dx / safe_d[:, :, None], 0.0)
    coincidence_events = int(np.sum(coincident_mask) // 2)

    dot = np.clip(np.einsum("ik,ijk->ij", u_arr, e), -1.0, 1.0)
    cos_half_alpha = np.cos(0.5 * alpha_arr)[:, None]
    visible_mask = valid_dir & (dot >= cos_half_alpha)

    r_r_col = r_r_arr[:, None]
    r_o_col = r_o_arr[:, None]
    r_a_col = r_a_arr[:, None]
    dro_col = delta_r_o_arr[:, None]
    dra_col = delta_r_a_arr[:, None]

    M_r = non_self & (d < r_r_col)
    M_o = visible_mask & (dro_col > 0.0) & (d >= r_r_col) & (d < r_o_col)
    M_a = visible_mask & (dra_col > 0.0) & (d >= r_o_col) & (d <= r_a_col)

    return PairwiseGeometry(
        dx=dx,
        d=d,
        e=e,
        coincident_mask=coincident_mask,
        coincidence_events=coincidence_events,
        visible_mask=visible_mask,
        M_r=M_r,
        M_o=M_o,
        M_a=M_a,
    )
