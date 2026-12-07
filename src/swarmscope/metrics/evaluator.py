"""Unified per-frame and steady-window metric evaluation."""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.config import ResolvedAnalysisConfig, ResolvedConfig, ResolvedModelConfig
from swarmscope.core.state import RunStats, SwarmState
from swarmscope.metrics.classification import (
    assess_fragmentation,
    assess_stability,
    classify_collective_state,
)
from swarmscope.metrics.connectivity import compute_connectivity_metrics
from swarmscope.metrics.order import compute_angular_momentum, compute_polarization
from swarmscope.metrics.spatial import (
    compute_local_diagnostic_density,
    compute_radius_of_gyration,
)
from swarmscope.metrics.turnover import compute_rg_fluctuation, compute_turnover_series


def evaluate_frame(
    state: SwarmState,
    model_cfg: ResolvedModelConfig | ResolvedConfig,
    diag_radius: float = 2.0,
) -> tuple[dict[str, float], dict[str, NDArray]]:
    """Compute all frame-level scalar metrics and per-agent arrays in float64."""
    resolved_model = model_cfg.model if isinstance(model_cfg, ResolvedConfig) else model_cfg

    p_val = compute_polarization(state.u)
    m_norm, m_raw, _ = compute_angular_momentum(state.x, state.u)
    rg_val = compute_radius_of_gyration(state.x)

    geom = compute_pairwise_geometry(
        state.x,
        state.u,
        r_r=resolved_model.r_r,
        r_o=resolved_model.r_o,
        r_a=resolved_model.r_a,
        alpha_rad=resolved_model.alpha_rad,
        delta_r_o=resolved_model.delta_r_o,
        delta_r_a=resolved_model.delta_r_a,
    )
    density = compute_local_diagnostic_density(
        state.x, diag_radius, pairwise_distances=geom.d
    )
    conn = compute_connectivity_metrics(geom=geom)

    scalars: dict[str, float] = {
        "P": p_val,
        "M": m_norm,
        "M_raw": m_raw,
        "Rg": rg_val,
        "rho_diag_mean": density["rho_diag_mean"],
        "rho_diag_std": density["rho_diag_std"],
        "rho_diag_median": density["rho_diag_median"],
        "rho_diag_q25": density["rho_diag_q25"],
        "rho_diag_q75": density["rho_diag_q75"],
        "rho_diag_max": density["rho_diag_max"],
        "k_vis_mean": conn["k_vis_mean"],
        "k_vis_min": conn["k_vis_min"],
        "k_vis_max": conn["k_vis_max"],
        "n_r_mean": conn["n_r_mean"],
        "n_o_mean": conn["n_o_mean"],
        "n_a_mean": conn["n_a_mean"],
        "K": conn["K"],
        "L": conn["L"],
    }

    arrays: dict[str, NDArray] = {
        "n_r": conn["n_r"],
        "n_o": conn["n_o"],
        "n_a": conn["n_a"],
        "k_vis": conn["k_vis"],
        "n_diag": density["n_diag"],
        "rho_diag": density["rho_diag"],
        "component_labels": conn["component_labels"],
    }
    return scalars, arrays


def _extract_column(
    frame_metrics: pd.DataFrame | Mapping[str, Any], key: str
) -> NDArray[np.float64]:
    if isinstance(frame_metrics, pd.DataFrame):
        return frame_metrics[key].to_numpy(dtype=np.float64)
    return np.asarray(frame_metrics[key], dtype=np.float64)


def _has_column(frame_metrics: pd.DataFrame | Mapping[str, Any], key: str) -> bool:
    if isinstance(frame_metrics, pd.DataFrame):
        return key in frame_metrics.columns
    return key in frame_metrics


def _resolve_analysis_params(
    analysis_cfg: ResolvedAnalysisConfig | Mapping[str, Any],
) -> tuple[int, int, int, float, Mapping[str, float], ResolvedAnalysisConfig | Mapping[str, Any]]:
    if isinstance(analysis_cfg, ResolvedAnalysisConfig):
        return (
            analysis_cfg.steady_window_steps,
            analysis_cfg.turnover_lag_steps,
            analysis_cfg.turnover_knn,
            analysis_cfg.fragmentation_threshold_frac,
            analysis_cfg.stability,
            analysis_cfg,
        )
    return (
        int(analysis_cfg.get("steady_window_steps", 1000)),
        int(analysis_cfg.get("turnover_lag_steps", 100)),
        int(analysis_cfg.get("turnover_knn", 6)),
        float(analysis_cfg.get("fragmentation_threshold_frac", 0.5)),
        analysis_cfg.get("stability", {}),
        analysis_cfg,
    )


def evaluate_window(
    frame_metrics_df_or_dict: pd.DataFrame | Mapping[str, Any],
    analysis_cfg: ResolvedAnalysisConfig | Mapping[str, Any],
    run_stats: RunStats | Mapping[str, Any] | None = None,
    *,
    x_traj: NDArray[np.float64] | None = None,
    u_traj: NDArray[np.float64] | None = None,
    metric_stride: int = 1,
) -> dict[str, Any]:
    """Compute steady-window summary metrics, stability, fragmentation, and 5-way state label."""
    p_arr = _extract_column(frame_metrics_df_or_dict, "P")
    m_arr = _extract_column(frame_metrics_df_or_dict, "M")
    rg_arr = _extract_column(frame_metrics_df_or_dict, "Rg")
    k_arr = np.asarray(
        frame_metrics_df_or_dict["K"].to_numpy()
        if isinstance(frame_metrics_df_or_dict, pd.DataFrame)
        else frame_metrics_df_or_dict["K"],
        dtype=np.int64,
    )
    l_arr = _extract_column(frame_metrics_df_or_dict, "L")

    n_frames = p_arr.shape[0]
    if n_frames < 1:
        raise ValueError("frame_metrics must contain at least 1 frame")

    (
        steady_win_steps,
        lag_steps,
        knn,
        frag_thresh,
        stab_tol,
        cfg_for_cls,
    ) = _resolve_analysis_params(analysis_cfg)
    stride = max(1, int(metric_stride))

    if _has_column(frame_metrics_df_or_dict, "step"):
        step_arr = np.asarray(
            frame_metrics_df_or_dict["step"].to_numpy()
            if isinstance(frame_metrics_df_or_dict, pd.DataFrame)
            else frame_metrics_df_or_dict["step"],
            dtype=np.int64,
        )
        max_step = int(step_arr[-1])
        steady_start_step = max(0, max_step - steady_win_steps)
        prev_start_step = max(0, steady_start_step - steady_win_steps)
        steady_mask = step_arr >= steady_start_step
        prev_mask = (step_arr >= prev_start_step) & (step_arr < steady_start_step)
        steady_idx = np.flatnonzero(steady_mask)
        prev_idx = np.flatnonzero(prev_mask)
    else:
        n_win = max(1, steady_win_steps // stride)
        steady_start_idx = max(0, n_frames - n_win)
        prev_start_idx = max(0, steady_start_idx - n_win)
        steady_idx = np.arange(steady_start_idx, n_frames, dtype=np.int64)
        prev_idx = np.arange(prev_start_idx, steady_start_idx, dtype=np.int64)
        steady_start_step = int(steady_start_idx) * stride

    p_win = float(np.mean(p_arr[steady_idx]))
    m_win = float(np.mean(m_arr[steady_idx]))
    rg_fluct = compute_rg_fluctuation(rg_arr[steady_idx])
    rg_win = rg_fluct["rg_mean"]
    rg_std_win = rg_fluct["rg_std"]
    rg_cv_win = rg_fluct["rg_cv"]
    l_win = float(np.mean(l_arr[steady_idx]))
    k_mean_win = float(np.mean(k_arr[steady_idx]))
    k_final = int(k_arr[steady_idx[-1]])
    l_final = float(l_arr[steady_idx[-1]])

    if _has_column(frame_metrics_df_or_dict, "M_raw"):
        m_raw_arr = _extract_column(frame_metrics_df_or_dict, "M_raw")
        m_raw_win = float(np.mean(m_raw_arr[steady_idx]))
    else:
        m_raw_win = float("nan")

    frag = assess_fragmentation(k_arr[steady_idx], threshold_frac=frag_thresh)

    if prev_idx.size > 0:
        p_prev = float(np.mean(p_arr[prev_idx]))
        m_prev = float(np.mean(m_arr[prev_idx]))
        rg_prev = float(np.mean(rg_arr[prev_idx]))
        l_prev = float(np.mean(l_arr[prev_idx]))
        stab = assess_stability(
            p_prev=p_prev,
            p_curr=p_win,
            m_prev=m_prev,
            m_curr=m_win,
            rg_prev=rg_prev,
            rg_curr=rg_win,
            l_prev=l_prev,
            l_curr=l_win,
            tolerances=stab_tol,
        )
        stability_valid = True
    else:
        p_prev = float("nan")
        m_prev = float("nan")
        rg_prev = float("nan")
        l_prev = float("nan")
        stab = {
            "delta_P": float("nan"),
            "delta_M": float("nan"),
            "rel_delta_Rg": float("nan"),
            "delta_L": float("nan"),
            "is_stable": False,
        }
        stability_valid = False

    if run_stats is not None:
        if isinstance(run_stats, RunStats):
            turnover_win = float(run_stats.turnover_win)
            heading_drift_win = float(run_stats.heading_drift_win)
            turnover_valid = bool(run_stats.turnover_valid)
            turnover_count = int(run_stats.turnover_count)
            effective_knn = int(run_stats.effective_knn)
        else:
            turnover_win = float(run_stats.get("turnover_win", float("nan")))
            heading_drift_win = float(run_stats.get("heading_drift_win", float("nan")))
            turnover_valid = bool(run_stats.get("turnover_valid", False))
            turnover_count = int(run_stats.get("turnover_count", 0))
            effective_knn = int(run_stats.get("effective_knn", 0))
    elif x_traj is not None:
        t_res = compute_turnover_series(
            x_traj,
            u_traj=u_traj,
            lag_steps=lag_steps,
            knn=knn,
            steady_start=steady_start_step,
            stride=stride,
        )
        turnover_win = float(t_res["turnover_win"])
        heading_drift_win = float(t_res["heading_drift_win"])
        turnover_valid = bool(t_res["turnover_valid"])
        turnover_count = int(t_res["turnover_count"])
        effective_knn = int(t_res["effective_knn"])
    else:
        turnover_win = float("nan")
        heading_drift_win = float("nan")
        turnover_valid = False
        turnover_count = 0
        effective_knn = 0

    state_label = classify_collective_state(
        P_win=p_win,
        M_win=m_win,
        turnover_win=turnover_win,
        rg_cv_win=rg_cv_win,
        is_fragmented=frag["is_fragmented"],
        analysis_cfg_or_thresholds=cfg_for_cls,
    )

    out: dict[str, Any] = {
        "P_win": p_win,
        "M_win": m_win,
        "M_raw_win": m_raw_win,
        "Rg_win": rg_win,
        "Rg_std_win": rg_std_win,
        "Rg_cv_win": rg_cv_win,
        "K_mean_win": k_mean_win,
        "K_final": k_final,
        "L_win": l_win,
        "L_final": l_final,
        "P_prev": p_prev,
        "M_prev": m_prev,
        "Rg_prev": rg_prev,
        "L_prev": l_prev,
        "turnover_win": turnover_win,
        "heading_drift_win": heading_drift_win,
        "turnover_valid": turnover_valid,
        "turnover_count": turnover_count,
        "effective_knn": effective_knn,
        "steady_window_frames": int(steady_idx.size),
        "prev_window_frames": int(prev_idx.size),
        "stability_valid": stability_valid,
        **frag,
        **stab,
        "state_label": state_label,
    }

    for extra_col in (
        "rho_diag_mean",
        "k_vis_mean",
        "n_r_mean",
        "n_o_mean",
        "n_a_mean",
    ):
        if _has_column(frame_metrics_df_or_dict, extra_col):
            col_arr = _extract_column(frame_metrics_df_or_dict, extra_col)
            out[f"{extra_col}_win"] = float(np.mean(col_arr[steady_idx]))

    return out
