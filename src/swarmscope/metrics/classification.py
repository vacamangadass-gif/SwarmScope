"""Fragmentation assessment, dynamic stability checks, and collective state classification."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray

from swarmscope.config import ResolvedAnalysisConfig

VALID_COLLECTIVE_STATES = frozenset(
    {
        "fragmented",
        "swarm",
        "torus",
        "dynamic_parallel",
        "highly_parallel",
        "transitional_undetermined",
    }
)


def assess_fragmentation(
    k_series_window: Sequence[int] | NDArray[np.integer],
    threshold_frac: float = 0.5,
) -> dict[str, Any]:
    """Assess swarm fragmentation over a steady-state window from component counts K."""
    k_arr = np.asarray(k_series_window, dtype=np.int64)
    if k_arr.ndim != 1 or k_arr.shape[0] < 1:
        raise ValueError(f"Expected non-empty 1D k_series_window, got shape {k_arr.shape}")

    thresh = float(threshold_frac)
    if not math.isfinite(thresh) or not (0.0 <= thresh <= 1.0):
        raise ValueError(f"threshold_frac must be in [0, 1], got {threshold_frac!r}")

    gt1 = k_arr > 1
    k_gt1_frac = float(np.mean(gt1))
    return {
        "k_gt1_frac": k_gt1_frac,
        "is_fragmented": bool(k_gt1_frac > thresh),
        "k_final_gt1": bool(int(k_arr[-1]) > 1),
        "transient_split_any": bool(np.any(gt1)),
    }


def assess_stability(
    p_prev: float,
    p_curr: float,
    m_prev: float,
    m_curr: float,
    rg_prev: float,
    rg_curr: float,
    l_prev: float,
    l_curr: float,
    tolerances: Mapping[str, float] | ResolvedAnalysisConfig,
) -> dict[str, Any]:
    """Compare steady-state window against preceding equal-length window for stability."""
    if isinstance(tolerances, ResolvedAnalysisConfig):
        tol_map = tolerances.stability
    else:
        tol_map = tolerances

    eps_p = float(tol_map.get("eps_P", 0.10))
    eps_m = float(tol_map.get("eps_M", 0.10))
    eps_rg = float(tol_map.get("eps_Rg", 0.15))
    eps_l = float(tol_map.get("eps_L", 0.05))

    p_prev_f, p_curr_f = float(p_prev), float(p_curr)
    m_prev_f, m_curr_f = float(m_prev), float(m_curr)
    rg_prev_f, rg_curr_f = float(rg_prev), float(rg_curr)
    l_prev_f, l_curr_f = float(l_prev), float(l_curr)

    delta_p = abs(p_curr_f - p_prev_f)
    delta_m = abs(m_curr_f - m_prev_f)
    delta_l = abs(l_curr_f - l_prev_f)

    if not (math.isfinite(rg_prev_f) and math.isfinite(rg_curr_f)):
        rel_delta_rg = float("nan")
    elif abs(rg_curr_f) > 1.0e-12:
        rel_delta_rg = abs(rg_curr_f - rg_prev_f) / abs(rg_curr_f)
    elif abs(rg_prev_f) <= 1.0e-12:
        rel_delta_rg = 0.0
    else:
        rel_delta_rg = float("inf")

    is_stable = bool(
        math.isfinite(delta_p)
        and math.isfinite(delta_m)
        and math.isfinite(rel_delta_rg)
        and math.isfinite(delta_l)
        and delta_p <= eps_p
        and delta_m <= eps_m
        and rel_delta_rg <= eps_rg
        and delta_l <= eps_l
    )

    return {
        "delta_P": delta_p,
        "delta_M": delta_m,
        "rel_delta_Rg": rel_delta_rg,
        "delta_L": delta_l,
        "is_stable": is_stable,
    }


def _extract_classification_thresholds(
    analysis_cfg_or_thresholds: ResolvedAnalysisConfig | Mapping[str, Any],
) -> dict[str, float]:
    if isinstance(analysis_cfg_or_thresholds, ResolvedAnalysisConfig):
        raw = analysis_cfg_or_thresholds.classification
    elif "classification" in analysis_cfg_or_thresholds and isinstance(
        analysis_cfg_or_thresholds["classification"], Mapping
    ):
        raw = analysis_cfg_or_thresholds["classification"]
    else:
        raw = analysis_cfg_or_thresholds

    return {
        "P_high": float(raw.get("P_high", 0.70)),
        "P_low": float(raw.get("P_low", 0.35)),
        "M_high": float(raw.get("M_high", 0.65)),
        "M_low": float(raw.get("M_low", 0.35)),
        "P_highly_parallel": float(raw.get("P_highly_parallel", 0.90)),
        "turnover_highly_parallel_max": float(raw.get("turnover_highly_parallel_max", 0.15)),
        "Rg_cv_highly_parallel_max": float(raw.get("Rg_cv_highly_parallel_max", 0.05)),
    }


def classify_collective_state(
    P_win: float,
    M_win: float,
    turnover_win: float,
    rg_cv_win: float,
    is_fragmented: bool,
    analysis_cfg_or_thresholds: ResolvedAnalysisConfig | Mapping[str, Any],
) -> str:
    """Classify steady-state collective regime into 5-way state label plus fragmented."""
    if bool(is_fragmented):
        return "fragmented"

    p_val = float(P_win)
    m_val = float(M_win)
    t_val = float(turnover_win)
    cv_val = float(rg_cv_win)

    if not (math.isfinite(p_val) and math.isfinite(m_val) and math.isfinite(cv_val)):
        return "transitional_undetermined"

    th = _extract_classification_thresholds(analysis_cfg_or_thresholds)

    if p_val <= th["P_low"] and m_val <= th["M_low"]:
        return "swarm"

    if p_val <= th["P_low"] and m_val >= th["M_high"]:
        return "torus"

    if p_val >= th["P_high"] and m_val <= th["M_low"]:
        if (
            p_val >= th["P_highly_parallel"]
            and math.isfinite(t_val)
            and t_val <= th["turnover_highly_parallel_max"]
            and cv_val <= th["Rg_cv_highly_parallel_max"]
        ):
            return "highly_parallel"
        return "dynamic_parallel"

    return "transitional_undetermined"
