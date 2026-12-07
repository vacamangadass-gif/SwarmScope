"""Collective order parameters: polarization P, normalized M, and literal M_raw."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _validate_positions_and_headings(
    x: NDArray[np.float64] | None, u: NDArray[np.float64]
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64]]:
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim != 2 or u_arr.shape[1] != 3 or u_arr.shape[0] < 1:
        raise ValueError(f"Expected u of shape (N, 3) with N >= 1, got {u_arr.shape}")

    if x is None:
        return None, u_arr

    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.shape != u_arr.shape:
        raise ValueError(
            f"Expected x and u to have identical shape (N, 3), got {x_arr.shape} and {u_arr.shape}"
        )
    return x_arr, u_arr


def compute_polarization(u: NDArray[np.float64]) -> float:
    """Compute collective polarization P = ||sum u_i|| / N in [0, 1]."""
    _, u_arr = _validate_positions_and_headings(None, u)
    n = u_arr.shape[0]
    p_val = float(np.linalg.norm(np.sum(u_arr, axis=0)) / float(n))
    return float(np.clip(p_val, 0.0, 1.0))


def compute_angular_momentum(
    x: NDArray[np.float64], u: NDArray[np.float64]
) -> tuple[float, float, NDArray[np.float64]]:
    """Compute normalized angular momentum M, literal Eq. (5) M_raw, and rotation vector Omega.

    Let c = mean(x), q_i = x_i - c, and q_hat_i = q_i / ||q_i|| if ||q_i|| > 1e-12 else 0.
    Returns (M, M_raw, Omega) where:
      - M = ||sum(q_hat_i x u_i)|| / N in [0, 1]
      - M_raw = ||sum(q_i x u_i)|| / N
      - Omega = sum(q_hat_i x u_i) with shape (3,)
    """
    x_arr, u_arr = _validate_positions_and_headings(x, u)
    assert x_arr is not None
    n = x_arr.shape[0]

    centroid = np.mean(x_arr, axis=0)
    q = x_arr - centroid
    q_norms = np.linalg.norm(q, axis=-1)
    valid = q_norms > 1.0e-12
    safe_norms = np.where(valid, q_norms, 1.0)
    q_hat = np.where(valid[:, None], q / safe_norms[:, None], 0.0)

    omega = np.sum(np.cross(q_hat, u_arr), axis=0).astype(np.float64)
    m_norm = float(np.clip(np.linalg.norm(omega) / float(n), 0.0, 1.0))
    m_raw = float(np.linalg.norm(np.sum(np.cross(q, u_arr), axis=0)) / float(n))
    return m_norm, m_raw, omega


def compute_order_parameters(
    x: NDArray[np.float64], u: NDArray[np.float64]
) -> dict[str, float]:
    """Compute dictionary of frame order parameters {'P', 'M', 'M_raw'}."""
    p_val = compute_polarization(u)
    m_norm, m_raw, _ = compute_angular_momentum(x, u)
    return {
        "P": p_val,
        "M": m_norm,
        "M_raw": m_raw,
    }
