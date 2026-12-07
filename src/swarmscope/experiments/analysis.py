"""Statistical aggregation for Phase 1, Fig. 3 grid, Fig. 4 hysteresis/controls, and noise comparison."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from swarmscope.experiments.storage import CompletedRunRecord
from swarmscope.metrics.spatial import compute_torus_radial_density

_STATE_NAMES = (
    "swarm",
    "torus",
    "dynamic_parallel",
    "highly_parallel",
    "transitional_undetermined",
    "fragmented",
)


def _trapezoid(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


def wilson_ci(
    k: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float, float]:
    """Compute proportion and 95% Wilson score confidence interval (prop, low, high)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(
    values: Sequence[float] | NDArray[np.float64],
    stat_fn: Callable[[NDArray[np.float64]], float] = np.mean,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Compute point estimate and percentile bootstrap CI over finite values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(stat_fn(arr))
    if n == 1:
        return est, est, est

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    samples = arr[idx]
    if stat_fn is np.mean:
        boot_stats = np.mean(samples, axis=1)
    else:
        boot_stats = np.asarray([stat_fn(row) for row in samples], dtype=np.float64)
    low = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    return est, low, high


def _mean_se_ci(
    values: NDArray[np.float64], *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean, lo, hi = bootstrap_ci(arr, np.mean, n_boot=n_boot, seed=seed)
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se, lo, hi


def analyze_fig4_hysteresis(
    segments_df: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    use_tail: bool = False,
) -> dict[str, Any]:
    """Compute Fig. 4 branch means, SE, path-level 95% CIs, loop area, and paired r_o=2 checks."""
    if segments_df.empty:
        return {
            "n_paths": 0,
            "branch_curve_df": pd.DataFrame(),
            "loop_area": {},
            "paired_at_ro2": {},
        }

    df = segments_df.copy()
    path_col = "path_id" if "path_id" in df.columns else "master_seed"
    suffix = "tail" if use_tail else "end"
    p_col = f"P_{suffix}"
    m_col = f"M_{suffix}"
    mr_col = f"M_raw_{suffix}"
    rg_col = f"Rg_{suffix}"
    l_col = f"L_{suffix}"
    k_col = "K_gt1_frac_tail" if "K_gt1_frac_tail" in df.columns else "K_end"

    path_ids = sorted(df[path_col].unique().tolist())
    n_paths = len(path_ids)
    r_o_grid = sorted(float(v) for v in df["r_o"].unique())
    r_o_arr = np.asarray(r_o_grid, dtype=np.float64)
    n_ro = len(r_o_grid)

    # Build path-aligned matrices (n_paths, n_ro) for both branches (turnaround shared on decreasing)
    ro_to_idx = {r: i for i, r in enumerate(r_o_grid)}
    inc_P = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_P = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    inc_M = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_M = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    inc_Mr = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_Mr = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    inc_Rg = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_Rg = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    inc_L = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_L = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    inc_K = np.full((n_paths, n_ro), np.nan, dtype=np.float64)
    dec_K = np.full((n_paths, n_ro), np.nan, dtype=np.float64)

    pid_to_row = {pid: i for i, pid in enumerate(path_ids)}
    for _, row in df.iterrows():
        pi = pid_to_row[row[path_col]]
        ri = ro_to_idx[float(row["r_o"])]
        br = str(row["branch"])
        is_turn = bool(row.get("is_turnaround", False))
        k_val = float(row[k_col]) if k_col == "K_gt1_frac_tail" else float(int(row[k_col]) > 1)
        if br == "increasing":
            inc_P[pi, ri] = float(row[p_col])
            inc_M[pi, ri] = float(row[m_col])
            inc_Mr[pi, ri] = float(row[mr_col])
            inc_Rg[pi, ri] = float(row[rg_col])
            inc_L[pi, ri] = float(row[l_col])
            inc_K[pi, ri] = k_val
            if is_turn:
                dec_P[pi, ri] = float(row[p_col])
                dec_M[pi, ri] = float(row[m_col])
                dec_Mr[pi, ri] = float(row[mr_col])
                dec_Rg[pi, ri] = float(row[rg_col])
                dec_L[pi, ri] = float(row[l_col])
                dec_K[pi, ri] = k_val
        elif br == "decreasing":
            dec_P[pi, ri] = float(row[p_col])
            dec_M[pi, ri] = float(row[m_col])
            dec_Mr[pi, ri] = float(row[mr_col])
            dec_Rg[pi, ri] = float(row[rg_col])
            dec_L[pi, ri] = float(row[l_col])
            dec_K[pi, ri] = k_val

    curve_rows: list[dict[str, Any]] = []
    for br_name, mat_P, mat_M, mat_Mr, mat_Rg, mat_L, mat_K in (
        ("increasing", inc_P, inc_M, inc_Mr, inc_Rg, inc_L, inc_K),
        ("decreasing", dec_P, dec_M, dec_Mr, dec_Rg, dec_L, dec_K),
    ):
        for ri, ro_val in enumerate(r_o_grid):
            p_m, p_se, p_lo, p_hi = _mean_se_ci(mat_P[:, ri], n_boot=n_boot, seed=seed + ri)
            m_m, m_se, m_lo, m_hi = _mean_se_ci(mat_M[:, ri], n_boot=n_boot, seed=seed + 100 + ri)
            mr_m, mr_se, _, _ = _mean_se_ci(mat_Mr[:, ri], n_boot=n_boot, seed=seed + 200 + ri)
            rg_m, rg_se, _, _ = _mean_se_ci(mat_Rg[:, ri], n_boot=n_boot, seed=seed + 300 + ri)
            l_m, l_se, _, _ = _mean_se_ci(mat_L[:, ri], n_boot=n_boot, seed=seed + 400 + ri)
            k_m = float(np.nanmean(mat_K[:, ri])) if np.any(np.isfinite(mat_K[:, ri])) else float("nan")
            n_valid = int(np.sum(np.isfinite(mat_P[:, ri])))
            curve_rows.append(
                {
                    "branch": br_name,
                    "r_o": float(ro_val),
                    "n_paths": n_valid,
                    "P_mean": p_m,
                    "P_se": p_se,
                    "P_ci_low": p_lo,
                    "P_ci_high": p_hi,
                    "M_mean": m_m,
                    "M_se": m_se,
                    "M_ci_low": m_lo,
                    "M_ci_high": m_hi,
                    "M_raw_mean": mr_m,
                    "M_raw_se": mr_se,
                    "Rg_mean": rg_m,
                    "Rg_se": rg_se,
                    "L_mean": l_m,
                    "L_se": l_se,
                    "K_gt1_frac_mean": k_m,
                }
            )

    # Whole-path signed loop areas: integral(inc - dec) dr_o
    area_P_paths = np.asarray(
        [_trapezoid(inc_P[i] - dec_P[i], r_o_arr) for i in range(n_paths)],
        dtype=np.float64,
    )
    area_M_paths = np.asarray(
        [_trapezoid(inc_M[i] - dec_M[i], r_o_arr) for i in range(n_paths)],
        dtype=np.float64,
    )
    ap_m, ap_se, ap_lo, ap_hi = _mean_se_ci(area_P_paths, n_boot=n_boot, seed=seed + 500)
    am_m, am_se, am_lo, am_hi = _mean_se_ci(area_M_paths, n_boot=n_boot, seed=seed + 501)

    # Pre-specified paired check at r_o = 2.00 (or nearest grid point)
    target_ro = 2.0
    nearest_idx = int(np.argmin(np.abs(r_o_arr - target_ro)))
    ro_check = float(r_o_arr[nearest_idx])
    dP_at_2 = dec_P[:, nearest_idx] - inc_P[:, nearest_idx]
    dM_at_2 = inc_M[:, nearest_idx] - dec_M[:, nearest_idx]
    dp2_m, dp2_se, dp2_lo, dp2_hi = _mean_se_ci(dP_at_2, n_boot=n_boot, seed=seed + 600)
    dm2_m, dm2_se, dm2_lo, dm2_hi = _mean_se_ci(dM_at_2, n_boot=n_boot, seed=seed + 601)

    return {
        "n_paths": n_paths,
        "metric_suffix": suffix,
        "r_o_grid": r_o_grid,
        "branch_curve_df": pd.DataFrame(curve_rows),
        "path_ids": path_ids,
        "path_loop_areas_P": area_P_paths.tolist(),
        "path_loop_areas_M": area_M_paths.tolist(),
        "loop_area": {
            "P_signed_mean": ap_m,
            "P_signed_se": ap_se,
            "P_signed_ci_low": ap_lo,
            "P_signed_ci_high": ap_hi,
            "M_signed_mean": am_m,
            "M_signed_se": am_se,
            "M_signed_ci_low": am_lo,
            "M_signed_ci_high": am_hi,
        },
        "paired_at_ro2": {
            "r_o_evaluated": ro_check,
            "delta_P_dec_minus_inc_mean": dp2_m,
            "delta_P_dec_minus_inc_se": dp2_se,
            "delta_P_dec_minus_inc_ci_low": dp2_lo,
            "delta_P_dec_minus_inc_ci_high": dp2_hi,
            "delta_P_gt_zero": bool(dp2_m > 0.0 and dp2_lo > 0.0),
            "delta_M_inc_minus_dec_mean": dm2_m,
            "delta_M_inc_minus_dec_se": dm2_se,
            "delta_M_inc_minus_dec_ci_low": dm2_lo,
            "delta_M_inc_minus_dec_ci_high": dm2_hi,
            "delta_M_gt_zero": bool(dm2_m > 0.0 and dm2_lo > 0.0),
        },
    }


def analyze_fig4_controls(
    hyst_segments_df: pd.DataFrame,
    restarts_df: pd.DataFrame | None = None,
    dwell2x_segments_df: pd.DataFrame | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Analyze Fig. 4 independent-restart and 2x dwell-time path controls."""
    base_res = analyze_fig4_hysteresis(hyst_segments_df, n_boot=n_boot, seed=seed)

    restart_rows: list[dict[str, Any]] = []
    if restarts_df is not None and not restarts_df.empty:
        p_col = "P_end" if "P_end" in restarts_df.columns else "P_win"
        m_col = "M_end" if "M_end" in restarts_df.columns else "M_win"
        rg_col = "Rg_end" if "Rg_end" in restarts_df.columns else "Rg_win"
        for ro_val, grp in restarts_df.groupby("r_o", sort=True):
            pm, pse, plo, phi = _mean_se_ci(grp[p_col].to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed)
            mm, mse, mlo, mhi = _mean_se_ci(grp[m_col].to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed + 1)
            rgm, rgse, _, _ = _mean_se_ci(grp[rg_col].to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed + 2)
            restart_rows.append(
                {
                    "r_o": float(ro_val),
                    "n_seeds": int(len(grp)),
                    "P_mean": pm,
                    "P_se": pse,
                    "P_ci_low": plo,
                    "P_ci_high": phi,
                    "M_mean": mm,
                    "M_se": mse,
                    "M_ci_low": mlo,
                    "M_ci_high": mhi,
                    "Rg_mean": rgm,
                    "Rg_se": rgse,
                }
            )

    dwell_res: dict[str, Any] = {}
    paired_dwell_diff: dict[str, Any] = {}
    if dwell2x_segments_df is not None and not dwell2x_segments_df.empty:
        dwell_res = analyze_fig4_hysteresis(dwell2x_segments_df, n_boot=n_boot, seed=seed + 1000)
        base_p = np.asarray(base_res.get("path_loop_areas_P", []), dtype=np.float64)
        base_m = np.asarray(base_res.get("path_loop_areas_M", []), dtype=np.float64)
        dw_p = np.asarray(dwell_res.get("path_loop_areas_P", []), dtype=np.float64)
        dw_m = np.asarray(dwell_res.get("path_loop_areas_M", []), dtype=np.float64)
        n_pair = min(len(base_p), len(dw_p))
        if n_pair > 0:
            # Shrinkage in |loop area| = |area_base| - |area_dwell2x|
            shrink_p = np.abs(base_p[:n_pair]) - np.abs(dw_p[:n_pair])
            shrink_m = np.abs(base_m[:n_pair]) - np.abs(dw_m[:n_pair])
            sp_m, sp_se, sp_lo, sp_hi = _mean_se_ci(shrink_p, n_boot=n_boot, seed=seed + 2000)
            sm_m, sm_se, sm_lo, sm_hi = _mean_se_ci(shrink_m, n_boot=n_boot, seed=seed + 2001)
            paired_dwell_diff = {
                "n_paired_paths": int(n_pair),
                "abs_area_P_shrinkage_mean": sp_m,
                "abs_area_P_shrinkage_se": sp_se,
                "abs_area_P_shrinkage_ci_low": sp_lo,
                "abs_area_P_shrinkage_ci_high": sp_hi,
                "abs_area_M_shrinkage_mean": sm_m,
                "abs_area_M_shrinkage_se": sm_se,
                "abs_area_M_shrinkage_ci_low": sm_lo,
                "abs_area_M_shrinkage_ci_high": sm_hi,
            }

    return {
        "baseline": base_res,
        "restarts_df": pd.DataFrame(restart_rows),
        "dwell2x": dwell_res,
        "paired_dwell_comparison": paired_dwell_diff,
    }


def analyze_fig3_grid(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate Fig. 3 (delta_r_o, delta_r_a) grid into conditional & unconditional tables."""
    if summary_df.empty:
        return {
            "grid_df": pd.DataFrame(),
            "totals": {
                "completed": 0,
                "unstable": 0,
                "fragmented": 0,
                "included_non_fragmented": 0,
            },
        }

    df = summary_df.copy()
    rows: list[dict[str, Any]] = []
    for (dro, dra), grp in df.groupby(["delta_r_o", "delta_r_a"], sort=True):
        n_total = int(len(grp))
        is_frag = grp["is_fragmented"].astype(bool)
        is_stable = grp["is_stable"].astype(bool)
        non_frag = grp[~is_frag]
        n_frag = int(is_frag.sum())
        n_non_frag = int(len(non_frag))
        n_unstable = int((~is_stable).sum())
        split_prob = float(n_frag / n_total) if n_total > 0 else float("nan")

        def _cond_mean(col: str) -> float:
            if n_non_frag == 0 or col not in non_frag.columns:
                return float("nan")
            vals = non_frag[col].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            return float(np.mean(vals)) if vals.size > 0 else float("nan")

        def _uncond_mean(col: str) -> float:
            if n_total == 0 or col not in grp.columns:
                return float("nan")
            vals = grp[col].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            return float(np.mean(vals)) if vals.size > 0 else float("nan")

        state_counts = {
            f"count_{st}": int((grp["state_label"] == st).sum()) if "state_label" in grp.columns else 0
            for st in _STATE_NAMES
        }
        dom_state = (
            str(grp["state_label"].value_counts().idxmax())
            if ("state_label" in grp.columns and n_total > 0)
            else "unknown"
        )

        rows.append(
            {
                "delta_r_o": float(dro),
                "delta_r_a": float(dra),
                "n_completed": n_total,
                "n_frag": n_frag,
                "n_non_frag": n_non_frag,
                "n_unstable": n_unstable,
                "split_probability": split_prob,
                "split_mask_gt50": bool(split_prob > 0.5),
                "P_cond": _cond_mean("P_win"),
                "M_cond": _cond_mean("M_win"),
                "M_raw_cond": _cond_mean("M_raw_win"),
                "Rg_cond": _cond_mean("Rg_win"),
                "L_cond": _cond_mean("L_win"),
                "turnover_cond": _cond_mean("turnover_win"),
                "Rg_cv_cond": _cond_mean("Rg_cv_win"),
                "P_uncond": _uncond_mean("P_win"),
                "M_uncond": _uncond_mean("M_win"),
                "M_raw_uncond": _uncond_mean("M_raw_win"),
                "Rg_uncond": _uncond_mean("Rg_win"),
                "L_uncond": _uncond_mean("L_win"),
                "dominant_state": dom_state,
                **state_counts,
            }
        )

    grid_df = pd.DataFrame(rows).sort_values(["delta_r_o", "delta_r_a"]).reset_index(drop=True)
    n_comp = int(len(df))
    n_frag_tot = int(df["is_fragmented"].astype(bool).sum())
    n_unstab_tot = int((~df["is_stable"].astype(bool)).sum())
    return {
        "grid_df": grid_df,
        "totals": {
            "completed": n_comp,
            "unstable": n_unstab_tot,
            "fragmented": n_frag_tot,
            "included_non_fragmented": n_comp - n_frag_tot,
        },
    }


def analyze_phase1_coarse(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate Phase 1 coarse grid state proportions and Wilson 95% intervals."""
    grid_res = analyze_fig3_grid(summary_df)
    grid_df = grid_res["grid_df"]
    if grid_df.empty:
        return {**grid_res, "overall_state_table": pd.DataFrame()}

    overall_rows: list[dict[str, Any]] = []
    n_tot = int(len(summary_df))
    for st in _STATE_NAMES:
        k = int((summary_df["state_label"] == st).sum()) if "state_label" in summary_df.columns else 0
        prop, lo, hi = wilson_ci(k, n_tot)
        overall_rows.append(
            {
                "state_label": st,
                "count": k,
                "total": n_tot,
                "proportion": prop,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return {
        **grid_res,
        "overall_state_table": pd.DataFrame(overall_rows),
    }


def select_phase1_candidates(coarse_grid_df: pd.DataFrame) -> dict[str, list[float]]:
    """Deterministically select 1 interior point per state + 1 fragmented split control."""
    if coarse_grid_df.empty:
        return {}

    dro_min, dro_max = float(coarse_grid_df["delta_r_o"].min()), float(coarse_grid_df["delta_r_o"].max())
    dra_min, dra_max = float(coarse_grid_df["delta_r_a"].min()), float(coarse_grid_df["delta_r_a"].max())
    is_interior = (
        (coarse_grid_df["delta_r_o"] > dro_min)
        & (coarse_grid_df["delta_r_o"] < dro_max)
        & (coarse_grid_df["delta_r_a"] > dra_min)
        & (coarse_grid_df["delta_r_a"] < dra_max)
    )

    selected: dict[str, list[float]] = {}
    used_points: set[tuple[float, float]] = set()

    for st in ("swarm", "torus", "dynamic_parallel", "highly_parallel", "fragmented"):
        col = f"count_{st}"
        if col not in coarse_grid_df.columns:
            continue
        pool = coarse_grid_df.copy()
        if st != "fragmented" and is_interior.any():
            interior_pool = pool[is_interior & (pool[col] > 0)]
            if not interior_pool.empty:
                pool = interior_pool
        pool = pool.sort_values(
            [col, "n_unstable", "delta_r_o", "delta_r_a"],
            ascending=[False, True, True, True],
        )
        for _, row in pool.iterrows():
            pt = (float(row["delta_r_o"]), float(row["delta_r_a"]))
            if pt not in used_points:
                selected[st] = [pt[0], pt[1]]
                used_points.add(pt)
                break
    return selected


def analyze_phase1_formal(
    summary_df: pd.DataFrame,
    completed_records: Sequence[CompletedRunRecord] | None = None,
) -> dict[str, Any]:
    """Analyze Phase 1 formal candidate verification, parallel comparison, and torus radial density."""
    if summary_df.empty:
        return {
            "candidate_summary_df": pd.DataFrame(),
            "parallel_comparison": {},
            "torus_radial_profile": {"valid": False},
        }

    df = summary_df.copy()
    if "is_extended" in df.columns:
        base_df = df[~df["is_extended"].astype(bool)].copy()
        ext_df = df[df["is_extended"].astype(bool)].copy()
    else:
        base_df = df
        ext_df = pd.DataFrame()

    cand_col = (
        "candidate_name"
        if ("candidate_name" in base_df.columns and base_df["candidate_name"].notna().any())
        else None
    )
    group_cols = [cand_col] if cand_col else ["delta_r_o", "delta_r_a"]

    cand_rows: list[dict[str, Any]] = []
    for key_vals, grp in base_df.groupby(group_cols, sort=True):
        key_scalar = key_vals[0] if isinstance(key_vals, tuple) else key_vals
        cand_label = (
            str(key_scalar)
            if cand_col
            else f"dro{key_vals[0]:g}_dra{key_vals[1]:g}"
        )
        n = int(len(grp))
        n_unstab = int((~grp["is_stable"].astype(bool)).sum())
        dom_state = str(grp["state_label"].value_counts().idxmax())
        row: dict[str, Any] = {
            "candidate_name": cand_label,
            "delta_r_o": float(grp["delta_r_o"].iloc[0]),
            "delta_r_a": float(grp["delta_r_a"].iloc[0]),
            "n_runs": n,
            "dominant_state": dom_state,
            "n_unstable": n_unstab,
            "unstable_frac": float(n_unstab / n),
            "P_mean": float(grp["P_win"].mean()),
            "P_se": float(grp["P_win"].std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "M_mean": float(grp["M_win"].mean()),
            "M_se": float(grp["M_win"].std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "Rg_mean": float(grp["Rg_win"].mean()),
            "Rg_cv_mean": float(grp["Rg_cv_win"].mean()),
            "turnover_mean": float(grp["turnover_win"].mean()),
            "L_mean": float(grp["L_win"].mean()),
        }
        for st in _STATE_NAMES:
            k = int((grp["state_label"] == st).sum())
            prop, lo, hi = wilson_ci(k, n)
            row[f"count_{st}"] = k
            row[f"prop_{st}"] = prop
            row[f"ci_low_{st}"] = lo
            row[f"ci_high_{st}"] = hi
        cand_rows.append(row)

    cand_df = pd.DataFrame(cand_rows)

    # Parallel state comparison (dynamic_parallel vs highly_parallel)
    parallel_comp: dict[str, Any] = {}
    for label in ("dynamic_parallel", "highly_parallel"):
        if cand_col:
            sub = base_df[base_df[cand_col] == label]
        else:
            sub = base_df[base_df["state_label"] == label]
        if not sub.empty:
            n_sub = int(len(sub))
            parallel_comp[label] = {
                "n": n_sub,
                "P_mean": float(sub["P_win"].mean()),
                "turnover_mean": float(sub["turnover_win"].mean()),
                "turnover_se": float(sub["turnover_win"].std(ddof=1) / math.sqrt(n_sub)) if n_sub > 1 else 0.0,
                "Rg_cv_mean": float(sub["Rg_cv_win"].mean()),
                "Rg_cv_se": float(sub["Rg_cv_win"].std(ddof=1) / math.sqrt(n_sub)) if n_sub > 1 else 0.0,
                "heading_drift_mean": float(sub["heading_drift_win"].mean()),
            }

    # Torus radial density aggregation from final states of torus runs
    torus_profile: dict[str, Any] = {"valid": False}
    if completed_records:
        torus_r_perp: list[NDArray[np.float64]] = []
        core_fracs: list[float] = []
        r_r_val = 1.0
        for rec in completed_records:
            is_ext = bool(rec.summary.get("is_extended", False)) or bool(
                (rec.manifest.get("extra") or {}).get("extended", False)
                if isinstance(rec.manifest.get("extra"), dict)
                else False
            )
            if is_ext:
                continue
            st_lbl = rec.summary.get("state_label")
            cand = rec.summary.get("candidate_name")
            if st_lbl != "torus" and cand != "torus":
                continue
            r_r_val = float(rec.summary.get("r_r", 1.0))
            if rec.snapshots_path and rec.snapshots_path.is_file():
                with np.load(rec.snapshots_path, allow_pickle=False) as snap:
                    x_f = np.asarray(snap["x_final"], dtype=np.float64)
                    u_f = np.asarray(snap["u_final"], dtype=np.float64)
            elif rec.trajectory_path and rec.trajectory_path.is_file():
                with np.load(rec.trajectory_path, allow_pickle=False) as traj:
                    x_f = np.asarray(traj["x"][-1], dtype=np.float64)
                    u_f = np.asarray(traj["u"][-1], dtype=np.float64)
            else:
                continue
            prof = compute_torus_radial_density(x_f, u_f, r_r=r_r_val)
            if prof["valid"]:
                torus_r_perp.append(prof["r_perp"])
                core_fracs.append(float(prof["core_emptiness_frac"]))

        if torus_r_perp:
            all_rp = np.concatenate(torus_r_perp, axis=0)
            bw = 0.5 * r_r_val
            max_r = float(np.max(all_rp))
            n_bins = max(1, int(math.floor(max_r / bw)) + 1)
            edges = (np.arange(n_bins + 1, dtype=np.float64) * bw).astype(np.float64)
            centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float64)
            counts, _ = np.histogram(all_rp, bins=edges)
            pdf = counts.astype(np.float64) / (float(all_rp.shape[0]) * bw)
            torus_profile = {
                "valid": True,
                "n_torus_frames": len(torus_r_perp),
                "r_core": 0.5 * r_r_val,
                "bin_width": bw,
                "core_emptiness_frac_mean": float(np.mean(core_fracs)),
                "bin_edges": edges,
                "bin_centers": centers,
                "counts": counts,
                "density_pdf": pdf,
                "q05": float(np.percentile(all_rp, 5)),
                "q25": float(np.percentile(all_rp, 25)),
                "median": float(np.median(all_rp)),
                "q75": float(np.percentile(all_rp, 75)),
            }

    return {
        "candidate_summary_df": cand_df,
        "extended_summary_df": ext_df,
        "parallel_comparison": parallel_comp,
        "torus_radial_profile": torus_profile,
    }


def analyze_noise_boundary_compare(
    summary_df: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired statistical comparison of tangent_azimuth_signed_gaussian vs tangent_2d_gaussian."""
    if summary_df.empty:
        return {"comparison_df": pd.DataFrame()}

    az_name = "tangent_azimuth_signed_gaussian"
    td_name = "tangent_2d_gaussian"
    df = summary_df.copy()

    rows: list[dict[str, Any]] = []
    for ro_val, grp in df.groupby("r_o", sort=True):
        az = grp[grp["noise_sampler"] == az_name].set_index("master_seed")
        td = grp[grp["noise_sampler"] == td_name].set_index("master_seed")
        common_seeds = sorted(set(az.index).intersection(set(td.index)))
        if not common_seeds:
            continue
        az_c = az.loc[common_seeds]
        td_c = td.loc[common_seeds]

        dP = td_c["P_win"].to_numpy(dtype=np.float64) - az_c["P_win"].to_numpy(dtype=np.float64)
        dM = td_c["M_win"].to_numpy(dtype=np.float64) - az_c["M_win"].to_numpy(dtype=np.float64)
        dSplit = (
            td_c["is_fragmented"].astype(float).to_numpy(dtype=np.float64)
            - az_c["is_fragmented"].astype(float).to_numpy(dtype=np.float64)
        )

        dp_m, dp_se, dp_lo, dp_hi = _mean_se_ci(dP, n_boot=n_boot, seed=seed)
        dm_m, dm_se, dm_lo, dm_hi = _mean_se_ci(dM, n_boot=n_boot, seed=seed + 1)
        ds_m, ds_se, ds_lo, ds_hi = _mean_se_ci(dSplit, n_boot=n_boot, seed=seed + 2)

        rows.append(
            {
                "r_o": float(ro_val),
                "n_pairs": len(common_seeds),
                "P_azimuth_mean": float(az_c["P_win"].mean()),
                "P_2d_mean": float(td_c["P_win"].mean()),
                "Delta_P_mean": dp_m,
                "Delta_P_se": dp_se,
                "Delta_P_ci_low": dp_lo,
                "Delta_P_ci_high": dp_hi,
                "M_azimuth_mean": float(az_c["M_win"].mean()),
                "M_2d_mean": float(td_c["M_win"].mean()),
                "Delta_M_mean": dm_m,
                "Delta_M_se": dm_se,
                "Delta_M_ci_low": dm_lo,
                "Delta_M_ci_high": dm_hi,
                "split_azimuth_prob": float(az_c["is_fragmented"].astype(bool).mean()),
                "split_2d_prob": float(td_c["is_fragmented"].astype(bool).mean()),
                "Delta_split_prob_mean": ds_m,
                "Delta_split_prob_se": ds_se,
                "Delta_split_prob_ci_low": ds_lo,
                "Delta_split_prob_ci_high": ds_hi,
            }
        )

    return {"comparison_df": pd.DataFrame(rows).sort_values("r_o").reset_index(drop=True)}
