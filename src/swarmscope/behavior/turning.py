"""Max turn-rate clamping with deterministic 180-degree perpendicular rotation axis."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def apply_turn_rate_clamping(
    u: NDArray[np.float64],
    d_noisy: NDArray[np.float64],
    theta_rad_per_s: float | NDArray[np.float64],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Rotate `u` toward `d_noisy` along the shortest spherical arc up to `theta * dt`."""
    u_arr = np.asarray(u, dtype=np.float64)
    d_arr = np.asarray(d_noisy, dtype=np.float64)
    n = u_arr.shape[0]
    theta_arr = np.broadcast_to(np.asarray(theta_rad_per_s, dtype=np.float64), (n,))
    psi_max = theta_arr * float(dt)

    cross_vec = np.cross(u_arr, d_arr)
    cross_norm = np.linalg.norm(cross_vec, axis=-1)
    dot = np.clip(np.einsum("ik,ik->i", u_arr, d_arr), -1.0, 1.0)
    psi = np.arctan2(cross_norm, dot)

    clamped_mask = psi > psi_max

    min_idx = np.argmin(np.abs(u_arr), axis=-1)
    e_min = np.zeros_like(u_arr)
    e_min[np.arange(n), min_idx] = 1.0
    perp_raw = np.cross(u_arr, e_min)
    perp_norm = np.linalg.norm(perp_raw, axis=-1)
    perp_axis = perp_raw / np.where(perp_norm > 1.0e-15, perp_norm, 1.0)[:, None]

    has_cross = cross_norm > 1.0e-12
    safe_cross_norm = np.where(has_cross, cross_norm, 1.0)
    a_hat = np.where(has_cross[:, None], cross_vec / safe_cross_norm[:, None], perp_axis)

    psi_max_col = psi_max[:, None]
    rotated_raw = np.cos(psi_max_col) * u_arr + np.sin(psi_max_col) * np.cross(a_hat, u_arr)
    rot_norm = np.linalg.norm(rotated_raw, axis=-1)
    rotated = rotated_raw / np.where(rot_norm > 1.0e-15, rot_norm, 1.0)[:, None]

    u_next = np.where(clamped_mask[:, None], rotated, d_arr)
    u_next_norm = np.linalg.norm(u_next, axis=-1)
    u_next = u_next / np.where(u_next_norm > 1.0e-15, u_next_norm, 1.0)[:, None]
    return u_next, psi, clamped_mask
