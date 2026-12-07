"""Internal rearrangement metrics: fixed-lag k-NN turnover, group heading drift, and Rg CV."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from numpy.typing import NDArray

from swarmscope.core.integrator import compute_lag_turnover_and_drift


def _group_heading_unit(u: NDArray[np.float64]) -> NDArray[np.float64]:
    u_sum = np.sum(u, axis=0)
    norm = float(np.linalg.norm(u_sum))
    if norm > 1.0e-12:
        return (u_sum / norm).astype(np.float64)
    return np.zeros(3, dtype=np.float64)


def compute_lag_turnover(
    x_prev: NDArray[np.float64],
    x_curr: NDArray[np.float64],
    d_group_prev: NDArray[np.float64] | None = None,
    d_group_curr: NDArray[np.float64] | None = None,
    knn: int = 6,
) -> tuple[float, float, int]:
    """Compute fixed-lag k-NN neighbor turnover and group heading drift between two frames.

    Delegates core turnover/drift calculation to `integrator.compute_lag_turnover_and_drift`
    while handling N <= 1, 1 < N <= knn clamping (k_eff = N - 1), and optional headings.
    """
    x_prev_arr = np.asarray(x_prev, dtype=np.float64)
    x_curr_arr = np.asarray(x_curr, dtype=np.float64)
    if (
        x_prev_arr.ndim != 2
        or x_prev_arr.shape[1] != 3
        or x_prev_arr.shape[0] < 1
        or x_curr_arr.shape != x_prev_arr.shape
    ):
        raise ValueError(
            f"Expected x_prev and x_curr of identical shape (N, 3) with N >= 1, "
            f"got {x_prev_arr.shape} and {x_curr_arr.shape}"
        )

    knn_int = int(knn)
    if knn_int < 1:
        raise ValueError(f"knn must be >= 1, got {knn}")

    n = x_curr_arr.shape[0]
    if d_group_prev is None or d_group_curr is None:
        dp = np.zeros(3, dtype=np.float64)
        dc = np.zeros(3, dtype=np.float64)
    else:
        dp = np.asarray(d_group_prev, dtype=np.float64)
        dc = np.asarray(d_group_curr, dtype=np.float64)
        if dp.shape != (3,) or dc.shape != (3,):
            raise ValueError(
                f"Expected d_group_prev and d_group_curr of shape (3,), got {dp.shape} and {dc.shape}"
            )
        dp_norm = float(np.linalg.norm(dp))
        dc_norm = float(np.linalg.norm(dc))
        dp = (dp / dp_norm).astype(np.float64) if dp_norm > 1.0e-12 else np.zeros(3, dtype=np.float64)
        dc = (dc / dc_norm).astype(np.float64) if dc_norm > 1.0e-12 else np.zeros(3, dtype=np.float64)

    if n <= 1:
        dp_norm = float(np.linalg.norm(dp))
        dc_norm = float(np.linalg.norm(dc))
        if dp_norm > 1.0e-12 and dc_norm > 1.0e-12:
            drift = float(np.arccos(np.clip(np.dot(dp, dc), -1.0, 1.0)))
        else:
            drift = 0.0
        return 0.0, drift, 0

    return compute_lag_turnover_and_drift(x_prev_arr, x_curr_arr, dp, dc, knn_int)


def compute_turnover_series(
    x_traj: NDArray[np.float64],
    u_traj: NDArray[np.float64] | None = None,
    lag_steps: int = 100,
    knn: int = 6,
    steady_start: int = 0,
    stride: int = 1,
) -> dict[str, Any]:
    """Evaluate fixed-lag k-NN turnover and heading drift over a trajectory steady window."""
    x_arr = np.asarray(x_traj, dtype=np.float64)
    if x_arr.ndim != 3 or x_arr.shape[2] != 3 or x_arr.shape[0] < 1 or x_arr.shape[1] < 1:
        raise ValueError(
            f"Expected x_traj of shape (T, N, 3) with T >= 1, N >= 1, got {x_arr.shape}"
        )

    u_arr: NDArray[np.float64] | None = None
    if u_traj is not None:
        u_arr = np.asarray(u_traj, dtype=np.float64)
        if u_arr.shape != x_arr.shape:
            raise ValueError(
                f"Expected u_traj of shape {x_arr.shape}, got {u_arr.shape}"
            )

    lag = int(lag_steps)
    knn_int = int(knn)
    start = int(steady_start)
    step_stride = int(stride)
    if lag < 1:
        raise ValueError(f"lag_steps must be >= 1, got {lag_steps}")
    if knn_int < 1:
        raise ValueError(f"knn must be >= 1, got {knn}")
    if start < 0:
        raise ValueError(f"steady_start must be >= 0, got {steady_start}")
    if step_stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    n_frames, n_agents, _ = x_arr.shape
    eff_knn = 0 if n_agents <= 1 else min(knn_int, n_agents - 1)
    window_steps = (n_frames - 1) - start

    if window_steps <= lag:
        return {
            "turnover_win": float("nan"),
            "heading_drift_win": float("nan"),
            "turnover_valid": False,
            "turnover_count": 0,
            "effective_knn": eff_knn,
            "series": np.zeros(0, dtype=np.float64),
            "heading_drift_series": np.zeros(0, dtype=np.float64),
        }

    turnovers: list[float] = []
    drifts: list[float] = []

    if u_arr is not None:
        d_headings = np.asarray([_group_heading_unit(u_arr[t]) for t in range(n_frames)], dtype=np.float64)
    else:
        d_headings = None

    for cur_t in range(start + lag, n_frames):
        if (cur_t - start) % step_stride != 0:
            continue
        prev_t = cur_t - lag
        if prev_t < 0:
            continue
        if d_headings is not None:
            t_val, d_val, eff_knn = compute_lag_turnover(
                x_arr[prev_t],
                x_arr[cur_t],
                d_headings[prev_t],
                d_headings[cur_t],
                knn=knn_int,
            )
            drifts.append(d_val)
        else:
            t_val, _, eff_knn = compute_lag_turnover(
                x_arr[prev_t],
                x_arr[cur_t],
                None,
                None,
                knn=knn_int,
            )
        turnovers.append(t_val)

    count = len(turnovers)
    if count == 0:
        return {
            "turnover_win": float("nan"),
            "heading_drift_win": float("nan"),
            "turnover_valid": False,
            "turnover_count": 0,
            "effective_knn": eff_knn,
            "series": np.zeros(0, dtype=np.float64),
            "heading_drift_series": np.zeros(0, dtype=np.float64),
        }

    series_arr = np.asarray(turnovers, dtype=np.float64)
    if d_headings is not None:
        drift_arr = np.asarray(drifts, dtype=np.float64)
        drift_win = float(np.mean(drift_arr))
    else:
        drift_arr = np.full(count, float("nan"), dtype=np.float64)
        drift_win = float("nan")

    return {
        "turnover_win": float(np.mean(series_arr)),
        "heading_drift_win": drift_win,
        "turnover_valid": True,
        "turnover_count": count,
        "effective_knn": eff_knn,
        "series": series_arr,
        "heading_drift_series": drift_arr,
    }


def compute_rg_fluctuation(rg_series: Sequence[float] | NDArray[np.float64]) -> dict[str, float]:
    """Compute temporal mean, standard deviation, and coefficient of variation of Rg."""
    arr = np.asarray(rg_series, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"Expected non-empty 1D rg_series, got shape {arr.shape}")

    rg_mean = float(np.mean(arr))
    rg_std = float(np.std(arr))
    rg_cv = float(rg_std / rg_mean) if rg_mean > 1.0e-12 else 0.0
    return {
        "rg_mean": rg_mean,
        "rg_std": rg_std,
        "rg_cv": rg_cv,
    }
