"""Headless Matplotlib publication-grade figures for SwarmScope."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from swarmscope.visualization.paper_fig3_fig4 import plot_fig4_paper

# Unified publication styling tokens (colorblind-safe muted palette)
_SANS_FONT = ["DejaVu Sans", "Liberation Sans", "Nimbus Sans", "sans-serif"]
_INK = "#111827"
_SPINE_GREY = "#4b5563"
_GRID_GREY = "#d1d5db"
_NAVY = "#1f3a5f"
_VERMILION = "#b8432e"
_TEAL = "#0f766e"
_AMBER = "#d97706"
_PLUM = "#6d28d9"
_SLATE_BLUE = "#3b6998"
_TERRACOTTA = "#c26a3d"
_STEADY_SHADE = "#dbeafe"

_PUB_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": _SANS_FONT,
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": _SPINE_GREY,
    "axes.linewidth": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def _save_fig(fig: plt.Figure, output_path: Path | str, dpi: int = 200) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _despine(ax: plt.Axes, *, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    else:
        ax.spines["right"].set_color(_SPINE_GREY)
        ax.spines["right"].set_linewidth(0.85)
    ax.spines["left"].set_color(_SPINE_GREY)
    ax.spines["bottom"].set_color(_SPINE_GREY)
    ax.tick_params(colors=_INK, labelsize=8.8)


def plot_time_series(
    metrics_df: pd.DataFrame | Mapping[str, Any],
    output_path: Path | str,
    *,
    steady_window_steps: int = 1000,
    title: str | None = None,
) -> Path:
    """Plot P, M/M_raw, Rg, and K/L time series with steady-state window shading."""
    df = metrics_df if isinstance(metrics_df, pd.DataFrame) else pd.DataFrame(metrics_df)
    steps = (
        df["step"].to_numpy(dtype=np.float64)
        if "step" in df.columns
        else np.arange(len(df), dtype=np.float64)
    )
    max_step = float(steps[-1]) if len(steps) else 0.0
    win_start = max(0.0, max_step - float(steady_window_steps))

    with plt.rc_context(_PUB_RC):
        fig, axes = plt.subplots(4, 1, figsize=(9.4, 9.2), sharex=True, facecolor="white")

        for idx, ax in enumerate(axes):
            ax.axvspan(
                win_start,
                max_step,
                color=_STEADY_SHADE,
                alpha=0.55,
                zorder=0,
                label="Steady window" if idx == 0 else None,
            )
            ax.grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75, zorder=0)

        # Panel 0: Polarization P (top headroom keeps legend clear even when P -> 1.0)
        axes[0].plot(steps, df["P"], color=_NAVY, linewidth=1.45, label=r"Polarization $p_{\mathrm{group}}$")
        axes[0].set_ylabel(r"$p_{\mathrm{group}}$", fontsize=10.5, fontweight="bold", color=_INK)
        axes[0].set_ylim(-0.03, 1.22)
        axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        _despine(axes[0])
        axes[0].legend(
            loc="upper right",
            ncol=2,
            fontsize=8.3,
            frameon=True,
            facecolor="white",
            edgecolor=_GRID_GREY,
            framealpha=0.95,
        )

        # Panel 1: Normalized M & literal M_raw (combined legend handles + top headroom)
        h_m = axes[1].plot(
            steps,
            df["M"],
            color=_VERMILION,
            linewidth=1.45,
            label=r"Normalized $m_{\mathrm{group}}$",
        )
        axes[1].set_ylabel(r"$m_{\mathrm{group}}$", fontsize=10.5, fontweight="bold", color=_VERMILION)
        axes[1].set_ylim(-0.03, 1.22)
        axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        handles_1 = list(h_m)
        if "M_raw" in df.columns:
            ax1_r = axes[1].twinx()
            mr_vals = df["M_raw"].to_numpy(dtype=np.float64)
            h_mr = ax1_r.plot(
                steps,
                mr_vals,
                color=_AMBER,
                linewidth=1.1,
                alpha=0.85,
                linestyle="--",
                label=r"Literal $m_{\mathrm{raw}}$",
            )
            mr_max = float(np.nanmax(mr_vals)) if len(mr_vals) and np.any(np.isfinite(mr_vals)) else 1.0
            ax1_r.set_ylim(bottom=-0.03 * max(1.0, mr_max), top=max(1.0, mr_max) * 1.24)
            ax1_r.set_ylabel(r"$m_{\mathrm{raw}}$", fontsize=10.0, fontweight="bold", color="#b45309")
            ax1_r.spines["top"].set_visible(False)
            ax1_r.spines["right"].set_color("#b45309")
            ax1_r.tick_params(axis="y", colors="#b45309", labelsize=8.6)
            _despine(axes[1], keep_right=True)
            handles_1.extend(h_mr)
        else:
            _despine(axes[1])
        axes[1].legend(
            handles=handles_1,
            labels=[h.get_label() for h in handles_1],
            loc="upper left",
            ncol=len(handles_1),
            fontsize=8.3,
            frameon=True,
            facecolor="white",
            edgecolor=_GRID_GREY,
            framealpha=0.95,
        )

        # Panel 2: Radius of gyration Rg
        rg_vals = df["Rg"].to_numpy(dtype=np.float64)
        axes[2].plot(steps, rg_vals, color=_TEAL, linewidth=1.45, label=r"Radius of gyration $R_g$")
        if len(rg_vals) and np.any(np.isfinite(rg_vals)):
            rg_lo, rg_hi = float(np.nanmin(rg_vals)), float(np.nanmax(rg_vals))
            rg_span = max(0.5, rg_hi - rg_lo)
            axes[2].set_ylim(max(0.0, rg_lo - 0.08 * rg_span), rg_hi + 0.26 * rg_span)
        axes[2].set_ylabel(r"$R_g$", fontsize=10.5, fontweight="bold", color=_INK)
        _despine(axes[2])
        axes[2].legend(
            loc="upper right",
            fontsize=8.3,
            frameon=True,
            facecolor="white",
            edgecolor=_GRID_GREY,
            framealpha=0.95,
        )

        # Panel 3: Components K (clean integer axis) & Largest component fraction L
        k_vals = df["K"].to_numpy(dtype=np.float64) if "K" in df.columns else np.ones(len(steps))
        h_k = axes[3].plot(steps, k_vals, color=_PLUM, linewidth=1.45, label=r"Components $K$")
        k_max = float(np.nanmax(k_vals)) if len(k_vals) and np.any(np.isfinite(k_vals)) else 1.0
        axes[3].set_ylim(0.5, max(2.5, k_max + 0.8))
        axes[3].yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        axes[3].set_ylabel(r"$K$", fontsize=10.5, fontweight="bold", color=_PLUM)
        axes[3].set_xlabel("Simulation Step", fontsize=10.0, color=_INK)

        ax3_r = axes[3].twinx()
        h_l = ax3_r.plot(
            steps,
            df["L"],
            color=_TEAL,
            linewidth=1.25,
            linestyle="--",
            label=r"Largest fraction $L$",
        )
        ax3_r.set_ylabel(r"$L$", fontsize=10.5, fontweight="bold", color=_TEAL)
        ax3_r.set_ylim(-0.04, 1.15)
        ax3_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax3_r.spines["top"].set_visible(False)
        ax3_r.spines["right"].set_color(_TEAL)
        ax3_r.tick_params(axis="y", colors=_TEAL, labelsize=8.6)
        _despine(axes[3], keep_right=True)

        handles_3 = list(h_k) + list(h_l)
        axes[3].legend(
            handles=handles_3,
            labels=[h.get_label() for h in handles_3],
            loc="lower left",
            ncol=2,
            fontsize=8.3,
            frameon=True,
            facecolor="white",
            edgecolor=_GRID_GREY,
            framealpha=0.92,
        )

        if title:
            fig.suptitle(title, fontsize=11.8, fontweight="bold", color=_INK, y=0.992)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.972))
        else:
            fig.tight_layout()
        return _save_fig(fig, output_path)


def _grid_matrix(
    grid_df: pd.DataFrame, value_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dro_vals = np.sort(grid_df["delta_r_o"].unique())
    dra_vals = np.sort(grid_df["delta_r_a"].unique())
    piv = grid_df.pivot(index="delta_r_a", columns="delta_r_o", values=value_col).reindex(
        index=dra_vals, columns=dro_vals
    )
    mask_piv = (
        grid_df.pivot(index="delta_r_a", columns="delta_r_o", values="split_mask_gt50")
        .reindex(index=dra_vals, columns=dro_vals)
        .fillna(False)
        .to_numpy(dtype=bool)
        if "split_mask_gt50" in grid_df.columns
        else np.zeros((len(dra_vals), len(dro_vals)), dtype=bool)
    )
    return dro_vals, dra_vals, piv.to_numpy(dtype=np.float64), mask_piv


def _draw_heatmap(
    ax: plt.Axes,
    dro_vals: np.ndarray,
    dra_vals: np.ndarray,
    mat: np.ndarray,
    mask_gt50: np.ndarray | None,
    *,
    title: str,
    cbar_label: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    overlay_split_hatch: bool = True,
) -> None:
    cmap_obj = matplotlib.colormaps.get_cmap(cmap).with_extremes(bad="#e5e7eb")
    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(
        masked,
        origin="lower",
        aspect="equal",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    if overlay_split_hatch and mask_gt50 is not None and np.any(mask_gt50):
        n_y, n_x = mask_gt50.shape
        for iy in range(n_y):
            for ix in range(n_x):
                if mask_gt50[iy, ix]:
                    rect = plt.Rectangle(
                        (ix - 0.5, iy - 0.5),
                        1.0,
                        1.0,
                        facecolor="none",
                        edgecolor="#374151",
                        hatch="///",
                        linewidth=0.45,
                    )
                    ax.add_patch(rect)

    ax.set_xticks(np.arange(len(dro_vals)))
    ax.set_xticklabels([f"{v:g}" for v in dro_vals], fontsize=7.6, color=_INK)
    ax.set_yticks(np.arange(len(dra_vals)))
    ax.set_yticklabels([f"{v:g}" for v in dra_vals], fontsize=7.6, color=_INK)
    ax.set_xlabel(r"$\Delta r_o$", fontsize=10.0, fontweight="bold", color=_INK)
    ax.set_ylabel(r"$\Delta r_a$", fontsize=10.0, fontweight="bold", color=_INK)
    ax.set_title(title, fontsize=10.4, fontweight="bold", color=_INK, pad=7)
    ax.tick_params(length=2.8, width=0.75, colors=_INK)
    for sp in ax.spines.values():
        sp.set_color(_SPINE_GREY)
        sp.set_linewidth(0.8)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=9.2, color=_INK)
    cbar.ax.tick_params(labelsize=8.2, colors=_INK)
    cbar.outline.set_edgecolor(_SPINE_GREY)
    cbar.outline.set_linewidth(0.75)


def plot_fig3_heatmaps(
    grid_df: pd.DataFrame,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Generate Fig. 3 2D heatmaps (P, M, M_raw, split_probability, n_non_frag, overview)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    specs = [
        (
            "fig3_P.png",
            "P_cond",
            r"Polarization $p_{\mathrm{group}}$ (Non-Fragmented)",
            r"$p_{\mathrm{group}}$",
            "viridis",
            0.0,
            1.0,
            True,
        ),
        (
            "fig3_M.png",
            "M_cond",
            r"Angular Momentum $m_{\mathrm{group}}$ (Non-Fragmented)",
            r"$m_{\mathrm{group}}$",
            "magma",
            0.0,
            1.0,
            True,
        ),
        (
            "fig3_M_raw.png",
            "M_raw_cond",
            r"Literal Angular Momentum $m_{\mathrm{raw}}$ (Non-Fragmented)",
            r"$m_{\mathrm{raw}}$",
            "plasma",
            0.0,
            None,
            True,
        ),
        (
            "fig3_split_prob.png",
            "split_probability",
            "Fragmentation / Split Probability",
            r"$P(\mathrm{frag})$",
            "Reds",
            0.0,
            1.0,
            True,
        ),
        (
            "fig3_n_non_frag.png",
            "n_non_frag",
            "Effective Non-Fragmented Replicate Count",
            r"$n_{\mathrm{non\text{-}frag}}$",
            "Blues",
            0.0,
            None,
            False,
        ),
    ]

    hatch_handle = Patch(
        facecolor="#e5e7eb",
        edgecolor="#374151",
        hatch="///",
        linewidth=0.6,
        label=r"$>50\%$ split probability (region e)",
    )

    with plt.rc_context(_PUB_RC):
        for fname, col, title, label, cmap, vmin, vmax, hatch in specs:
            if col not in grid_df.columns:
                continue
            dro, dra, mat, mask = _grid_matrix(grid_df, col)
            fig, ax = plt.subplots(figsize=(6.6, 5.8), facecolor="white")
            _draw_heatmap(
                ax,
                dro,
                dra,
                mat,
                mask,
                title=title,
                cbar_label=label,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                overlay_split_hatch=hatch,
            )
            if hatch and np.any(mask):
                fig.legend(
                    handles=[hatch_handle],
                    loc="lower center",
                    bbox_to_anchor=(0.48, -0.02),
                    frameon=True,
                    facecolor="white",
                    edgecolor=_GRID_GREY,
                    fontsize=8.4,
                )
                fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
            else:
                fig.tight_layout()
            paths[fname] = _save_fig(fig, out_dir / fname, dpi=220)

        # Combined 2x2 overview with dedicated bottom hatch legend and zero colorbar overlap
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.6), facecolor="white")
        any_masked = False
        overview_specs = [
            ("(A) Polarization $p_{\\mathrm{group}}$ (Cond.)", "P_cond", r"$p_{\mathrm{group}}$", "viridis", 0.0, 1.0, True),
            ("(B) Angular Momentum $m_{\\mathrm{group}}$ (Cond.)", "M_cond", r"$m_{\mathrm{group}}$", "magma", 0.0, 1.0, True),
            ("(C) Fragmentation / Split Probability", "split_probability", r"$P(\mathrm{frag})$", "Reds", 0.0, 1.0, True),
            ("(D) Non-Fragmented Replicate Count", "n_non_frag", r"$n_{\mathrm{non\text{-}frag}}$", "Blues", 0.0, None, False),
        ]
        for ax, (title, col, label, cmap, vmin, vmax, hatch) in zip(axes.ravel(), overview_specs):
            if col in grid_df.columns:
                dro, dra, mat, mask = _grid_matrix(grid_df, col)
                if hatch and np.any(mask):
                    any_masked = True
                _draw_heatmap(
                    ax,
                    dro,
                    dra,
                    mat,
                    mask,
                    title=title,
                    cbar_label=label,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    overlay_split_hatch=hatch,
                )
        fig.suptitle(
            "Fig. 3 2D Phase Diagram Overview (16 × 16 Grid, 30 Replicates/Cell)",
            fontsize=12.8,
            fontweight="bold",
            color=_INK,
            y=0.985,
        )
        if any_masked:
            fig.legend(
                handles=[hatch_handle],
                loc="lower center",
                bbox_to_anchor=(0.5, 0.008),
                frameon=True,
                facecolor="white",
                edgecolor=_GRID_GREY,
                fontsize=9.2,
            )
            fig.subplots_adjust(left=0.06, right=0.94, top=0.925, bottom=0.075, wspace=0.28, hspace=0.28)
        else:
            fig.subplots_adjust(left=0.06, right=0.94, top=0.925, bottom=0.05, wspace=0.28, hspace=0.28)
        paths["fig3_overview.png"] = _save_fig(fig, out_dir / "fig3_overview.png", dpi=220)
    return paths


def plot_fig4_hysteresis(
    fig4_stats: Mapping[str, Any],
    output_path: Path | str,
    *,
    controls_stats: Mapping[str, Any] | None = None,
) -> Path:
    """Plot clean stacked Couzin Fig. 4(A)-(B) monochrome hysteresis curves.

    Note: `controls_stats` is accepted for backwards compatibility; use
    `swarmscope.visualization.paper_fig3_fig4.plot_fig4_controls_panel` for the
    separate path-controls companion figure so Fig. 4 remains uncluttered.
    """
    _ = controls_stats
    return plot_fig4_paper(fig4_stats, output_path)


def plot_torus_radial_density(
    radial_profile: Mapping[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot torus radial density PDF vs r_perp showing empty core."""
    with plt.rc_context(_PUB_RC):
        fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor="white")
        if not radial_profile.get("valid", False):
            ax.text(0.5, 0.5, "No valid torus frames available", ha="center", va="center", color=_SPINE_GREY)
            _despine(ax)
            return _save_fig(fig, output_path)

        centers = np.asarray(radial_profile["bin_centers"], dtype=np.float64)
        pdf = np.asarray(radial_profile["density_pdf"], dtype=np.float64)
        bw = float(radial_profile["bin_width"])
        r_core = float(radial_profile["r_core"])
        core_frac = float(
            radial_profile.get("core_emptiness_frac_mean", radial_profile.get("core_emptiness_frac", 0.0))
        )

        ax.bar(
            centers,
            pdf,
            width=bw * 0.88,
            color=_SLATE_BLUE,
            alpha=0.82,
            edgecolor=_NAVY,
            linewidth=0.75,
            zorder=3,
        )
        ax.axvline(
            r_core,
            color=_VERMILION,
            linestyle="--",
            linewidth=1.7,
            zorder=4,
            label=rf"Core radius $0.5\,r_r = {r_core:.2f}$",
        )
        ax.set_xlabel(r"Perpendicular radial distance $r_\perp$", fontsize=10.2, color=_INK)
        ax.set_ylabel("Radial probability density", fontsize=10.2, color=_INK)
        ax.set_title(
            rf"Torus Radial Density Profile ($P(r_\perp < {r_core:.2f}) = {core_frac:.4f}$)",
            fontsize=11.0,
            fontweight="bold",
            color=_INK,
            pad=8,
        )
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0, top=float(np.max(pdf)) * 1.14 if len(pdf) else 1.0)
        ax.grid(True, axis="y", linestyle=":", color=_GRID_GREY, linewidth=0.8, zorder=0)
        _despine(ax)
        ax.legend(
            loc="upper right",
            fontsize=8.8,
            frameon=True,
            facecolor="white",
            edgecolor=_GRID_GREY,
            framealpha=0.95,
        )
        fig.tight_layout()
        return _save_fig(fig, output_path, dpi=220)


def plot_parallel_comparison(
    parallel_data: Mapping[str, Any] | pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Compare neighbor turnover and Rg CV between dynamic_parallel and highly_parallel."""
    labels = ["dynamic_parallel", "highly_parallel"]

    if isinstance(parallel_data, pd.DataFrame):
        turn_m, turn_se, cv_m, cv_se = [], [], [], []
        key_col = "candidate_name" if "candidate_name" in parallel_data.columns else "state_label"
        for lbl in labels:
            sub = parallel_data[parallel_data[key_col] == lbl] if key_col in parallel_data.columns else pd.DataFrame()
            if sub.empty:
                turn_m.append(0.0)
                turn_se.append(0.0)
                cv_m.append(0.0)
                cv_se.append(0.0)
            else:
                n = len(sub)
                turn_m.append(float(sub["turnover_win"].mean()))
                turn_se.append(float(sub["turnover_win"].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0)
                cv_m.append(float(sub["Rg_cv_win"].mean()))
                cv_se.append(float(sub["Rg_cv_win"].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0)
    else:
        turn_m = [float(parallel_data.get(lbl, {}).get("turnover_mean", 0.0)) for lbl in labels]
        turn_se = [float(parallel_data.get(lbl, {}).get("turnover_se", 0.0)) for lbl in labels]
        cv_m = [float(parallel_data.get(lbl, {}).get("Rg_cv_mean", 0.0)) for lbl in labels]
        cv_se = [float(parallel_data.get(lbl, {}).get("Rg_cv_se", 0.0)) for lbl in labels]

    with plt.rc_context(_PUB_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5), facecolor="white")
        colors = [_TERRACOTTA, _SLATE_BLUE]
        x = np.arange(len(labels))
        tick_labels = ["Dynamic Parallel", "Highly Parallel"]

        panel_cfg = (
            (axes[0], turn_m, turn_se, "Matched k-NN Turnover", "(A)  Internal Neighbor Turnover", "{:.3f}"),
            (axes[1], cv_m, cv_se, r"$R_g$ Coefficient of Variation", r"(B)  Group Size Fluctuation ($R_g$ CV)", "{:.4f}"),
        )
        for ax, means, ses, ylabel, ptitle, fmt in panel_cfg:
            bars = ax.bar(
                x,
                means,
                yerr=ses,
                width=0.56,
                color=colors,
                edgecolor=_INK,
                linewidth=0.7,
                capsize=4.5,
                error_kw={"elinewidth": 1.1, "ecolor": _INK, "capthick": 1.1},
                alpha=0.90,
                zorder=3,
            )
            tops = [m + s for m, s in zip(means, ses)]
            y_max = max(tops) if tops and max(tops) > 0 else 1.0
            ax.set_ylim(0.0, y_max * 1.24)
            for bar, mean, se in zip(bars, means, ses):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mean + se + 0.03 * y_max,
                    fmt.format(mean),
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=_INK,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(tick_labels, fontsize=9.5, color=_INK)
            ax.set_ylabel(ylabel, fontsize=10.0, color=_INK)
            ax.set_title(ptitle, fontsize=10.4, fontweight="bold", color=_INK, loc="left", pad=8)
            ax.grid(True, axis="y", linestyle=":", color=_GRID_GREY, linewidth=0.8, zorder=0)
            _despine(ax)

        fig.suptitle(
            "Parallel-State Internal Rearrangement Comparison (Mean ± SE)",
            fontsize=11.8,
            fontweight="bold",
            color=_INK,
            y=0.985,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
        return _save_fig(fig, output_path, dpi=220)


def plot_noise_boundary_compare(
    compare_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Plot paired comparison of tangent_azimuth_signed_gaussian vs tangent_2d_gaussian."""
    with plt.rc_context(_PUB_RC):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True, facecolor="white")
        if compare_df.empty:
            axes[0, 0].text(0.5, 0.5, "No noise comparison data", ha="center", va="center", color=_SPINE_GREY)
            return _save_fig(fig, output_path)

        r_o = compare_df["r_o"].to_numpy(dtype=np.float64)

        (h_az,) = axes[0, 0].plot(
            r_o,
            compare_df["P_azimuth_mean"],
            "o-",
            color=_NAVY,
            linewidth=1.6,
            markersize=5.0,
            label="Azimuth signed Gaussian",
        )
        (h_2d,) = axes[0, 0].plot(
            r_o,
            compare_df["P_2d_mean"],
            "s--",
            color=_VERMILION,
            linewidth=1.5,
            markersize=4.8,
            label="Tangent 2D Gaussian",
        )
        axes[0, 0].set_ylabel(r"$p_{\mathrm{group}}$", fontsize=10.8, fontweight="bold", color=_INK)
        axes[0, 0].set_title(r"(A)  Polarization $p_{\mathrm{group}}$ Across Slice", fontsize=10.4, fontweight="bold", color=_INK, loc="left", pad=7)
        axes[0, 0].grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75)
        _despine(axes[0, 0])

        axes[0, 1].plot(
            r_o,
            compare_df["M_azimuth_mean"],
            "o-",
            color=_NAVY,
            linewidth=1.6,
            markersize=5.0,
        )
        axes[0, 1].plot(
            r_o,
            compare_df["M_2d_mean"],
            "s--",
            color=_VERMILION,
            linewidth=1.5,
            markersize=4.8,
        )
        axes[0, 1].set_ylabel(r"$m_{\mathrm{group}}$", fontsize=10.8, fontweight="bold", color=_INK)
        axes[0, 1].set_title(r"(B)  Angular Momentum $m_{\mathrm{group}}$ Across Slice", fontsize=10.4, fontweight="bold", color=_INK, loc="left", pad=7)
        axes[0, 1].grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75)
        _despine(axes[0, 1])

        dp = compare_df["Delta_P_mean"].to_numpy(dtype=np.float64)
        dp_lo = np.maximum(0.0, dp - compare_df["Delta_P_ci_low"].to_numpy(dtype=np.float64))
        dp_hi = np.maximum(0.0, compare_df["Delta_P_ci_high"].to_numpy(dtype=np.float64) - dp)
        axes[1, 0].axhline(0.0, color=_SPINE_GREY, linewidth=0.95, linestyle="--", zorder=1)
        axes[1, 0].errorbar(
            r_o,
            dp,
            yerr=[dp_lo, dp_hi],
            fmt="o-",
            color=_PLUM,
            linewidth=1.45,
            markersize=4.8,
            capsize=3.0,
            elinewidth=1.0,
            zorder=3,
        )
        axes[1, 0].set_xlabel(r"$r_o$", fontsize=10.5, fontweight="bold", color=_INK)
        axes[1, 0].set_ylabel(r"$\Delta p_{\mathrm{group}}$ (2D $-$ Azimuth)", fontsize=10.0, color=_INK)
        axes[1, 0].set_title(r"(C)  Paired $\Delta p_{\mathrm{group}}$ (95% Bootstrap CI)", fontsize=10.4, fontweight="bold", color=_INK, loc="left", pad=7)
        axes[1, 0].grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75)
        _despine(axes[1, 0])

        dm = compare_df["Delta_M_mean"].to_numpy(dtype=np.float64)
        dm_lo = np.maximum(0.0, dm - compare_df["Delta_M_ci_low"].to_numpy(dtype=np.float64))
        dm_hi = np.maximum(0.0, compare_df["Delta_M_ci_high"].to_numpy(dtype=np.float64) - dm)
        axes[1, 1].axhline(0.0, color=_SPINE_GREY, linewidth=0.95, linestyle="--", zorder=1)
        axes[1, 1].errorbar(
            r_o,
            dm,
            yerr=[dm_lo, dm_hi],
            fmt="s-",
            color=_TEAL,
            linewidth=1.45,
            markersize=4.8,
            capsize=3.0,
            elinewidth=1.0,
            zorder=3,
        )
        axes[1, 1].set_xlabel(r"$r_o$", fontsize=10.5, fontweight="bold", color=_INK)
        axes[1, 1].set_ylabel(r"$\Delta m_{\mathrm{group}}$ (2D $-$ Azimuth)", fontsize=10.0, color=_INK)
        axes[1, 1].set_title(r"(D)  Paired $\Delta m_{\mathrm{group}}$ (95% Bootstrap CI)", fontsize=10.4, fontweight="bold", color=_INK, loc="left", pad=7)
        axes[1, 1].grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75)
        _despine(axes[1, 1])

        fig.suptitle(
            "Spherical Noise Sampler Boundary Comparison",
            fontsize=12.4,
            fontweight="bold",
            color=_INK,
            y=0.985,
        )
        fig.legend(
            handles=[h_az, h_2d],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=2,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor=_GRID_GREY,
            fontsize=9.2,
            columnspacing=2.0,
            handlelength=2.6,
        )
        fig.subplots_adjust(left=0.09, right=0.97, top=0.865, bottom=0.08, wspace=0.24, hspace=0.26)
        return _save_fig(fig, output_path, dpi=220)
