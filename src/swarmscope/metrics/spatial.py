"""Spatial metrics: centroid, radius of gyration, local diagnostic density, and torus radial profile."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from numpy.typing import NDArray

from swarmscope.metrics.order import compute_angular_momentum


def _validate_positions(x: NDArray[np.float64]) -> NDArray[np.float64]:
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != 3 or x_arr.shape[0] < 1:
        raise ValueError(f"Expected x of shape (N, 3) with N >= 1, got {x_arr.shape}")
    return x_arr


def compute_centroid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute group centroid c = mean(x, axis=0)."""
    x_arr = _validate_positions(x)
    return np.mean(x_arr, axis=0).astype(np.float64)


def compute_radius_of_gyration(x: NDArray[np.float64]) -> float:
    """Compute radius of gyration Rg = sqrt(mean(||x_i - c||^2))."""
    x_arr = _validate_positions(x)
    q = x_arr - np.mean(x_arr, axis=0)
    return float(np.sqrt(np.mean(np.sum(q * q, axis=-1))))


def compute_local_diagnostic_density(
    x: NDArray[np.float64],
    diag_radius: float,
    *,
    pairwise_distances: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Compute fixed-radius local neighbor count and spherical number density statistics."""
    x_arr = _validate_positions(x)
    radius = float(diag_radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"diag_radius must be finite and > 0, got {diag_radius!r}")

    n = x_arr.shape[0]
    if pairwise_distances is None:
        dx = x_arr[None, :, :] - x_arr[:, None, :]
        d = np.linalg.norm(dx, axis=-1)
    else:
        d = np.asarray(pairwise_distances, dtype=np.float64)
        if d.shape != (n, n):
            raise ValueError(
                f"Expected pairwise_distances of shape ({n}, {n}), got {d.shape}"
            )

    non_self = ~np.eye(n, dtype=bool)
    n_diag = np.sum(non_self & (d <= radius), axis=1, dtype=np.int64)
    sphere_vol = (4.0 / 3.0) * math.pi * (radius ** 3)
    rho_diag = (n_diag.astype(np.float64) / sphere_vol).astype(np.float64)

    return {
        "rho_diag_mean": float(np.mean(rho_diag)),
        "rho_diag_std": float(np.std(rho_diag)),
        "rho_diag_median": float(np.median(rho_diag)),
        "rho_diag_q25": float(np.percentile(rho_diag, 25)),
        "rho_diag_q75": float(np.percentile(rho_diag, 75)),
        "rho_diag_max": float(np.max(rho_diag)),
        "n_diag": n_diag,
        "rho_diag": rho_diag,
    }


def compute_torus_radial_density(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    r_r: float = 1.0,
    bin_width: float | None = None,
) -> dict[str, Any]:
    """Project positions onto plane perpendicular to rotation axis Omega and summarize radial profile."""
    x_arr = _validate_positions(x)
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.shape != x_arr.shape:
        raise ValueError(
            f"Expected u of shape {x_arr.shape}, got {u_arr.shape}"
        )

    r_r_val = float(r_r)
    if not math.isfinite(r_r_val) or r_r_val <= 0.0:
        raise ValueError(f"r_r must be finite and > 0, got {r_r!r}")

    bw = 0.5 * r_r_val if bin_width is None else float(bin_width)
    if not math.isfinite(bw) or bw <= 0.0:
        raise ValueError(f"bin_width must be finite and > 0, got {bin_width!r}")

    r_core = 0.5 * r_r_val
    _, _, omega = compute_angular_momentum(x_arr, u_arr)
    omega_norm = float(np.linalg.norm(omega))

    if omega_norm <= 1.0e-12:
        return {
            "valid": False,
            "omega_hat": np.zeros(3, dtype=np.float64),
            "omega_norm": omega_norm,
            "r_core": r_core,
            "bin_width": bw,
            "core_emptiness_frac": 0.0,
            "bin_edges": np.zeros(0, dtype=np.float64),
            "bin_centers": np.zeros(0, dtype=np.float64),
            "counts": np.zeros(0, dtype=np.int64),
            "density_pdf": np.zeros(0, dtype=np.float64),
            "r_perp": np.zeros(0, dtype=np.float64),
            "q05": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "q75": 0.0,
            "max": 0.0,
        }

    omega_hat = (omega / omega_norm).astype(np.float64)
    q = x_arr - np.mean(x_arr, axis=0)
    q_parallel = np.sum(q * omega_hat[None, :], axis=-1, keepdims=True) * omega_hat[None, :]
    q_perp = q - q_parallel
    r_perp = np.linalg.norm(q_perp, axis=-1).astype(np.float64)

    core_emptiness_frac = float(np.mean(r_perp < r_core))

    max_r = float(np.max(r_perp))
    n_bins = max(1, int(math.floor(max_r / bw)) + 1)
    bin_edges = (np.arange(n_bins + 1, dtype=np.float64) * bw).astype(np.float64)
    bin_centers = (0.5 * (bin_edges[:-1] + bin_edges[1:])).astype(np.float64)
    counts, _ = np.histogram(r_perp, bins=bin_edges)
    counts_i64 = counts.astype(np.int64)
    density_pdf = (counts_i64.astype(np.float64) / (float(x_arr.shape[0]) * bw)).astype(
        np.float64
    )

    return {
        "valid": True,
        "omega_hat": omega_hat,
        "omega_norm": omega_norm,
        "r_core": r_core,
        "bin_width": bw,
        "core_emptiness_frac": core_emptiness_frac,
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "counts": counts_i64,
        "density_pdf": density_pdf,
        "r_perp": r_perp,
        "q05": float(np.percentile(r_perp, 5)),
        "q25": float(np.percentile(r_perp, 25)),
        "median": float(np.median(r_perp)),
        "q75": float(np.percentile(r_perp, 75)),
        "max": max_r,
    }
