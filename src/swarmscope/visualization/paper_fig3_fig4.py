"""Faithful Couzin et al. (2002) Fig. 3(E-F), Fig. 4(A-B), controls, and full-plate compositor.

References:
    Couzin, I. D., Krause, J., James, R., Ruxton, G. D., & Franks, N. R. (2002).
    Collective memory and spatial sorting in animal groups.
    Journal of Theoretical Biology, 218(1), 1-11. (Pages 6-7: Figs. 3 and 4.)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3d projection
import numpy as np
import pandas as pd
from PIL import Image

# Clean publication styling tokens matching Couzin et al. (2002)
_SERIF_FONT = ["Liberation Serif", "DejaVu Serif", "STIXGeneral", "serif"]
_SANS_FONT = ["DejaVu Sans", "Liberation Sans", "Nimbus Sans", "sans-serif"]

_INK = "#111111"
_SPINE_GREY = "#4b5563"
_GRID_GREY = "#cbd5e1"
_MESH_FACE_LIGHT = "#f8fafc"
_MESH_FACE_ZERO = "#ffffff"

# Muted publication palette for the companion controls panel (colorblind-safe)
_CTRL_INC_COLOR = "#1f3a5f"     # deep navy
_CTRL_DEC_COLOR = "#b8432e"     # muted vermilion
_CTRL_RESTART_COLOR = "#0f766e" # dark teal
_CTRL_DWELL_INC = "#64748b"     # slate
_CTRL_DWELL_DEC = "#d97706"     # muted amber


def _save_figure(fig: plt.Figure, output_path: Path | str, dpi: int = 240) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _format_clean_tick(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:g}"


def _extract_surface_grid(
    grid_df: pd.DataFrame,
    value_col: str,
    fallback_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot grid_df to (dro_vals, dra_vals, Z_dra_x_dro, split_mask_dra_x_dro).

    Cells with >50% split probability (`split_mask_gt50`) or NaN are set to 0.0,
    matching region (e) in Couzin et al. (2002) Fig. 3(E)-(F).
    """
    col = value_col if value_col in grid_df.columns else fallback_col
    if col is None or col not in grid_df.columns:
        raise ValueError(f"Column {value_col!r} (fallback {fallback_col!r}) not found in grid_df")

    dro_vals = np.sort(grid_df["delta_r_o"].astype(float).unique())
    dra_vals = np.sort(grid_df["delta_r_a"].astype(float).unique())

    piv = (
        grid_df.pivot(index="delta_r_a", columns="delta_r_o", values=col)
        .reindex(index=dra_vals, columns=dro_vals)
        .to_numpy(dtype=np.float64)
    )
    if "split_mask_gt50" in grid_df.columns:
        mask = (
            grid_df.pivot(index="delta_r_a", columns="delta_r_o", values="split_mask_gt50")
            .reindex(index=dra_vals, columns=dro_vals)
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    else:
        mask = np.zeros_like(piv, dtype=bool)

    z = np.where(mask | ~np.isfinite(piv), 0.0, np.clip(piv, 0.0, 1.0))
    return dro_vals, dra_vals, z, mask


def _interp_surface_z(
    dro_vals: np.ndarray,
    dra_vals: np.ndarray,
    z_mat: np.ndarray,
    dro: float,
    dra: float,
) -> float:
    """Nearest-grid height lookup for positioning 3D regime labels cleanly above the surface."""
    ix = int(np.argmin(np.abs(dro_vals - dro)))
    iy = int(np.argmin(np.abs(dra_vals - dra)))
    return float(z_mat[iy, ix])


def _compute_regime_label_coords(
    grid_df: pd.DataFrame,
    dro_vals: np.ndarray,
    dra_vals: np.ndarray,
    z_mat: np.ndarray,
    *,
    is_momentum: bool,
) -> dict[str, tuple[float, float, float]]:
    """Compute observed (dro, dra, z) anchor points for regions a, b, c, d, e."""
    dro_min, dro_max = float(dro_vals.min()), float(dro_vals.max())
    dra_min, dra_max = float(dra_vals.min()), float(dra_vals.max())

    def _clamp(v: float, lo: float, hi: float) -> float:
        return float(min(max(v, lo), hi))

    has_state = "dominant_state" in grid_df.columns
    has_mask = "split_mask_gt50" in grid_df.columns

    # Default coordinates anchored to typical Couzin / SwarmScope layout
    anchors: dict[str, tuple[float, float]] = {
        "a": (dro_min + 0.02 * (dro_max - dro_min), dra_min + 0.80 * (dra_max - dra_min)),
        "b": (dro_min + 0.16 * (dro_max - dro_min), dra_min + 0.80 * (dra_max - dra_min)),
        "c": (dro_min + 0.36 * (dro_max - dro_min), dra_min + 0.72 * (dra_max - dra_min)),
        "d": (dro_min + 0.74 * (dro_max - dro_min), dra_min + 0.50 * (dra_max - dra_min)),
        "e": (dro_min + 0.14 * (dro_max - dro_min), dra_min + 0.18 * (dra_max - dra_min)),
    }

    if has_mask:
        frag_sub = grid_df[grid_df["split_mask_gt50"].astype(bool)]
        if not frag_sub.empty:
            anchors["e"] = (
                _clamp(float(frag_sub["delta_r_o"].median()), dro_min + 0.5, dro_max - 1.0),
                _clamp(float(frag_sub["delta_r_a"].median()), dra_min + 0.5, dra_max - 1.0),
            )

    if has_state:
        non_frag = (
            grid_df[~grid_df["split_mask_gt50"].astype(bool)]
            if has_mask
            else grid_df
        )
        state_map = {
            "a": "swarm",
            "b": "torus",
            "c": "dynamic_parallel",
            "d": "highly_parallel",
        }
        for key, st_name in state_map.items():
            sub = non_frag[non_frag["dominant_state"] == st_name]
            if sub.empty:
                continue
            if key == "b" and "M_cond" in sub.columns and sub["M_cond"].notna().any():
                # Anchor torus label near the top of the M ridge for clear readability
                top_b = sub.nlargest(min(5, len(sub)), "M_cond")
                dro_c = float(top_b["delta_r_o"].mean())
                dra_c = float(top_b["delta_r_a"].mean())
            elif key == "c":
                if is_momentum:
                    # Place 'c' in the unobstructed lower-Δr_a / higher-Δr_o band of dynamic_parallel
                    # so the tall foreground torus ridge does not visually occlude it in 3D projection.
                    q_o = float(sub["delta_r_o"].quantile(0.70))
                    q_a_lo = float(sub["delta_r_a"].quantile(0.15))
                    q_a_hi = float(sub["delta_r_a"].quantile(0.50))
                    target_c = sub[
                        (sub["delta_r_o"] >= q_o)
                        & (sub["delta_r_a"] >= q_a_lo)
                        & (sub["delta_r_a"] <= q_a_hi)
                    ]
                else:
                    target_c = sub[
                        (sub["delta_r_a"] >= float(sub["delta_r_a"].median()))
                        & (sub["delta_r_o"] >= float(sub["delta_r_o"].quantile(0.60)))
                    ]
                if target_c.empty:
                    target_c = sub
                dro_c = float(target_c["delta_r_o"].mean())
                dra_c = float(target_c["delta_r_a"].mean())
            else:
                dro_c = float(sub["delta_r_o"].mean())
                dra_c = float(sub["delta_r_a"].mean())
            anchors[key] = (dro_c, dra_c)

    # Slight visual separation so 'a' (dro~0) and 'b' (dro~2.3) never touch in 3D projection
    a_dro, a_dra = anchors["a"]
    b_dro, b_dra = anchors["b"]
    if abs(b_dro - a_dro) < 2.6 and abs(b_dra - a_dra) < 2.5:
        a_dra = _clamp(a_dra - 0.6, dra_min + 1.0, dra_max - 0.5)
        b_dra = _clamp(b_dra + 1.2, dra_min + 1.0, dra_max - 0.5)
        anchors["a"] = (a_dro, a_dra)
        anchors["b"] = (b_dro, b_dra)

    # Lift labels gently above the local mesh height so the letter never clips into the surface
    result: dict[str, tuple[float, float, float]] = {}
    for key, (dro_c, dra_c) in anchors.items():
        z_local = _interp_surface_z(dro_vals, dra_vals, z_mat, dro_c, dra_c)
        if key == "e":
            z_pos = 0.03
        elif is_momentum and key == "b":
            z_pos = min(0.98, z_local + 0.11)
        elif not is_momentum and key in ("c", "d"):
            z_pos = min(1.04, z_local + 0.03)
        elif not is_momentum and key == "b":
            z_pos = min(0.95, z_local + 0.10)
        elif key == "a":
            z_pos = min(0.95, z_local + 0.08)
        else:
            z_pos = min(0.98, z_local + 0.07)
        result[key] = (dro_c, dra_c, z_pos)
    return result


def _render_fig3_surface_axes(
    ax: Axes3D,
    grid_df: pd.DataFrame,
    *,
    value_col: str,
    fallback_col: str,
    z_label: str,
    panel_tag: str,
    is_momentum: bool,
    elev: float = 37.0,
    azim: float = -135.0,
) -> None:
    """Render one isometric Couzin Fig. 3(E)/(F) 3D wireframe surface onto `ax`."""
    dro_vals, dra_vals, z_mat, mask = _extract_surface_grid(
        grid_df, value_col, fallback_col=fallback_col
    )
    # Orient axes so (0, 0) is the front-bottom vertex, Δr_o increases up-left (Y),
    # and Δr_a increases up-right (X) when viewed from azim ≈ -134°.
    X_dra, Y_dro = np.meshgrid(dra_vals, dro_vals, indexing="ij")

    # Subtle per-quad light-grey shading (white on zero floor, faint warm-grey on elevated surface)
    # keeps Couzin's iconic crisp black-wireframe-on-white aesthetic while enhancing 3D relief.
    n_y, n_x = z_mat.shape
    facecolors = np.empty((max(1, n_y - 1), max(1, n_x - 1), 4), dtype=np.float64)
    for iy in range(n_y - 1):
        for ix in range(n_x - 1):
            quad_z = 0.25 * (
                z_mat[iy, ix]
                + z_mat[iy + 1, ix]
                + z_mat[iy, ix + 1]
                + z_mat[iy + 1, ix + 1]
            )
            quad_mask = (
                mask[iy, ix]
                and mask[iy + 1, ix]
                and mask[iy, ix + 1]
                and mask[iy + 1, ix + 1]
            )
            if quad_mask or quad_z <= 1e-4:
                # Pure crisp white floor for region (e)
                shade = 1.0
            else:
                # Crisp white-to-light-silver gradient (0.98 down to 0.90)
                shade = 0.985 - 0.085 * float(np.clip(quad_z, 0.0, 1.0))
            facecolors[iy, ix] = (shade, shade, min(1.0, shade + 0.008), 1.0)

    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)

    ax.plot_surface(
        X_dra,
        Y_dro,
        z_mat,
        rstride=1,
        cstride=1,
        facecolors=facecolors,
        edgecolor=_INK,
        linewidth=0.58,
        antialiased=True,
        shade=False,
        zorder=2,
    )

    dro_min, dro_max = float(dro_vals.min()), float(dro_vals.max())
    dra_min, dra_max = float(dra_vals.min()), float(dra_vals.max())
    ax.set_xlim(dra_min, dra_max)
    ax.set_ylim(dro_min, dro_max)
    ax.set_zlim(0.0, 1.0)
    ax.set_box_aspect((1.0, 1.0, 0.78))

    # Even ticks 0, 2, 4, ..., 14 matching couzin02a.pdf p. 6
    x_ticks = [t for t in range(0, int(np.floor(dra_max)) + 1, 2) if t >= dra_min - 1e-9]
    y_ticks = [t for t in range(0, int(np.floor(dro_max)) + 1, 2) if t >= dro_min - 1e-9]
    if not x_ticks:
        x_ticks = [float(v) for v in dra_vals]
    if not y_ticks:
        y_ticks = [float(v) for v in dro_vals]
    z_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([_format_clean_tick(v) for v in x_ticks], fontsize=8.5, color=_INK)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([_format_clean_tick(v) for v in y_ticks], fontsize=8.5, color=_INK)
    ax.set_zticks(z_ticks)
    ax.set_zticklabels([_format_clean_tick(v) for v in z_ticks], fontsize=8.5, color=_INK)

    # Put vertical Z axis on the LEFT outer vertical edge (matching Couzin Fig. 3E & 3F)
    ax.zaxis.set_ticks_position("upper")
    ax.zaxis.set_label_position("upper")

    # Clean pure white panes with crisp dark grey wall gridlines (matching Couzin p. 6)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#222222")
        axis.pane.set_linewidth(0.85)
        axis._axinfo["grid"]["color"] = (0.35, 0.35, 0.35, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.50
        axis._axinfo["grid"]["linestyle"] = "-"
        axis._axinfo["tick"]["inward_factor"] = 0.0
        axis._axinfo["tick"]["outward_factor"] = 0.22
        axis.line.set_color(_INK)
        axis.line.set_linewidth(0.95)

    ax.tick_params(axis="x", which="major", pad=1.5, labelsize=8.5, colors=_INK)
    ax.tick_params(axis="y", which="major", pad=1.5, labelsize=8.5, colors=_INK)
    ax.tick_params(axis="z", which="major", pad=3.5, labelsize=8.5, colors=_INK)

    ax.set_xlabel(r"$\Delta r_a$", fontsize=11.5, fontweight="bold", labelpad=7, color=_INK)
    ax.set_ylabel(r"$\Delta r_o$", fontsize=11.5, fontweight="bold", labelpad=7, color=_INK)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(
        z_label,
        fontsize=11.5,
        fontweight="bold",
        labelpad=13,
        color=_INK,
        rotation=0,
    )

    # Crisp region annotations (a), (b), (c), (d), (e) over observed coordinates
    coords = _compute_regime_label_coords(
        grid_df, dro_vals, dra_vals, z_mat, is_momentum=is_momentum
    )
    halo = [pe.withStroke(linewidth=3.0, foreground="white", alpha=0.95)]
    for letter in ("a", "b", "c", "d", "e"):
        dro_c, dra_c, z_c = coords[letter]
        ax.text(
            dra_c,
            dro_c,
            z_c,
            letter,
            fontsize=13.5,
            fontweight="bold",
            color=_INK,
            ha="center",
            va="center",
            zorder=20,
            path_effects=halo,
        )

    # Panel identifier (E) / (F) in clean serif at lower-left, matching couzin02a.pdf p. 6
    ax.text2D(
        0.05,
        0.04,
        panel_tag,
        transform=ax.transAxes,
        fontsize=12.5,
        family="serif",
        color=_INK,
        ha="left",
        va="bottom",
    )


def plot_fig3_surfaces(
    grid_df: pd.DataFrame,
    output_dir: Path | str,
    *,
    elev: float = 37.0,
    azim: float = -135.0,
    dpi: int = 240,
) -> dict[str, Path]:
    """Generate Couzin et al. (2002) Fig. 3(E) & 3(F) 3D wireframe surface plots.

    Outputs:
        - `fig3_E_surface_P.png`: Group polarization p_group vs (Δr_o, Δr_a).
        - `fig3_F_surface_M.png`: Group angular momentum m_group vs (Δr_o, Δr_a).
        - `fig3_surfaces_ef.png`: Side-by-side combined (E) and (F) plate.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": _SANS_FONT,
        "font.serif": _SERIF_FONT,
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": _INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    specs = (
        ("fig3_E_surface_P.png", "P_cond", "P_uncond", r"$\mathbf{\mathit{p}_{group}}$", "(E)", False),
        ("fig3_F_surface_M.png", "M_cond", "M_uncond", r"$\mathbf{\mathit{m}_{group}}$", "(F)", True),
    )

    with plt.rc_context(rc):
        for fname, col, fb, zlbl, tag, is_m in specs:
            fig = plt.figure(figsize=(6.1, 5.2), facecolor="white")
            ax = fig.add_subplot(111, projection="3d")
            _render_fig3_surface_axes(
                ax,
                grid_df,
                value_col=col,
                fallback_col=fb,
                z_label=zlbl,
                panel_tag=tag,
                is_momentum=is_m,
                elev=elev,
                azim=azim,
            )
            fig.subplots_adjust(left=0.14, right=0.97, bottom=0.05, top=0.97)
            paths[fname] = _save_figure(fig, out_dir / fname, dpi=dpi)

        # Combined side-by-side (E) and (F) figure
        fig = plt.figure(figsize=(12.2, 5.3), facecolor="white")
        for idx, (_, col, fb, zlbl, tag, is_m) in enumerate(specs, start=1):
            ax = fig.add_subplot(1, 2, idx, projection="3d")
            _render_fig3_surface_axes(
                ax,
                grid_df,
                value_col=col,
                fallback_col=fb,
                z_label=zlbl,
                panel_tag=tag,
                is_momentum=is_m,
                elev=elev,
                azim=azim,
            )
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.05, top=0.97, wspace=0.16)
        paths["fig3_surfaces_ef.png"] = _save_figure(
            fig, out_dir / "fig3_surfaces_ef.png", dpi=dpi
        )

    return paths


def _extract_branch_df(hyst_stats: Mapping[str, Any]) -> pd.DataFrame:
    """Support both DataFrame (`branch_curve_df`) and JSON record list (`branch_curve`)."""
    raw = hyst_stats.get("branch_curve_df")
    if isinstance(raw, pd.DataFrame):
        return raw.copy()
    raw_list = hyst_stats.get("branch_curve")
    if isinstance(raw_list, list) and raw_list:
        return pd.DataFrame(raw_list)
    if "end_metrics" in hyst_stats and isinstance(hyst_stats["end_metrics"], Mapping):
        return _extract_branch_df(hyst_stats["end_metrics"])
    return pd.DataFrame()


def plot_fig4_paper(
    hyst_stats: Mapping[str, Any],
    output_path: Path | str,
    *,
    title: str | None = None,
    ro_ticks: Sequence[float] | None = None,
    dpi: int = 240,
) -> Path:
    """Faithful Couzin et al. (2002) Fig. 4(A)-(B) vertically stacked monochrome plot.

    Panels:
        (A) Group polarization `p_group` vs `r_o` (top).
        (B) Group angular momentum `m_group` vs `r_o` (bottom).
    Style:
        Bold solid black line with filled circles for `increasing`;
        dashed/dotted black line with filled circles for `decreasing`;
        standard error (SE) error bars with caps; clean boxed bottom legend;
        y-axis 0..1 in steps of 0.1.
    """
    curve_df = _extract_branch_df(hyst_stats)

    if ro_ticks is not None:
        xticks = [float(v) for v in ro_ticks]
        xmin, xmax = min(xticks), max(xticks)
    elif not curve_df.empty:
        ro_max = float(curve_df["r_o"].max())
        x_end = max(4.5, float(np.ceil((ro_max + 0.25) * 2.0) / 2.0))
        xticks = list(np.arange(0.0, x_end + 1e-9, 0.5))
        xmin, xmax = 0.0, x_end
    else:
        xticks = list(np.arange(0.0, 4.5 + 1e-9, 0.5))
        xmin, xmax = 0.0, 4.5

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": _SANS_FONT,
        "font.serif": _SERIF_FONT,
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": _SPINE_GREY,
        "axes.linewidth": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    with plt.rc_context(rc):
        fig_h = 8.4 if title else 8.0
        fig, axes = plt.subplots(2, 1, figsize=(5.8, fig_h), facecolor="white")
        yticks = np.round(np.arange(0.0, 1.01, 0.1), 1)

        panel_specs = (
            (axes[0], "P", r"$\mathbf{\mathit{p}_{group}}$", "(A)"),
            (axes[1], "M", r"$\mathbf{\mathit{m}_{group}}$", "(B)"),
        )

        for ax, metric, ylabel, tag in panel_specs:
            if not curve_df.empty:
                # Increasing branch: bold solid black line + filled circles + SE error bars
                inc = curve_df[curve_df["branch"] == "increasing"].sort_values("r_o")
                if not inc.empty:
                    ax.errorbar(
                        inc["r_o"].to_numpy(dtype=np.float64),
                        inc[f"{metric}_mean"].to_numpy(dtype=np.float64),
                        yerr=inc[f"{metric}_se"].to_numpy(dtype=np.float64),
                        color=_INK,
                        linestyle="-",
                        linewidth=1.75,
                        marker="o",
                        markersize=5.6,
                        markerfacecolor=_INK,
                        markeredgecolor=_INK,
                        markeredgewidth=0.6,
                        elinewidth=0.95,
                        capsize=2.6,
                        capthick=0.95,
                        zorder=4,
                    )

                # Decreasing branch: crisp dashed/dotted black line + filled circles + SE error bars
                dec = curve_df[curve_df["branch"] == "decreasing"].sort_values("r_o")
                if not dec.empty:
                    ax.errorbar(
                        dec["r_o"].to_numpy(dtype=np.float64),
                        dec[f"{metric}_mean"].to_numpy(dtype=np.float64),
                        yerr=dec[f"{metric}_se"].to_numpy(dtype=np.float64),
                        color=_INK,
                        linestyle=(0, (2.2, 3.2)),
                        linewidth=1.55,
                        marker="o",
                        markersize=5.6,
                        markerfacecolor=_INK,
                        markeredgecolor=_INK,
                        markeredgewidth=0.6,
                        elinewidth=0.95,
                        capsize=2.6,
                        capthick=0.95,
                        zorder=3,
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No hysteresis branch data",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=_SPINE_GREY,
                    transform=ax.transAxes,
                )

            ax.set_xlim(xmin, xmax)
            # Slight vertical breathing room keeps markers near 0.0 or 1.0 completely unclipped
            ax.set_ylim(-0.025, 1.035)
            ax.set_xticks(xticks)
            ax.set_xticklabels([_format_clean_tick(v) for v in xticks], fontsize=9.5, fontweight="bold", color=_INK)
            ax.set_yticks(yticks)
            ax.set_yticklabels([_format_clean_tick(v) for v in yticks], fontsize=9.5, fontweight="bold", color=_INK)

            ax.tick_params(
                axis="both",
                which="major",
                direction="out",
                length=4.0,
                width=0.85,
                colors=_INK,
                top=False,
                right=False,
            )
            ax.spines["left"].set_color(_INK)
            ax.spines["bottom"].set_color(_INK)
            ax.spines["top"].set_color("#888888")
            ax.spines["right"].set_color("#888888")
            ax.spines["left"].set_linewidth(0.95)
            ax.spines["bottom"].set_linewidth(0.95)
            ax.spines["top"].set_linewidth(0.65)
            ax.spines["right"].set_linewidth(0.65)

            ax.set_ylabel(ylabel, fontsize=13.0, fontweight="bold", labelpad=8, color=_INK)
            ax.set_xlabel(r"$\mathbf{\mathit{r}_{o}}$", fontsize=12.5, fontweight="bold", labelpad=5, color=_INK)

            # Panel label (A) / (B) positioned cleanly below-left, matching couzin02a.pdf p. 7
            ax.text(
                -0.14,
                -0.165,
                tag,
                transform=ax.transAxes,
                fontsize=11.5,
                family="serif",
                color=_INK,
                ha="left",
                va="top",
            )

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color=_INK, y=0.985)
            top_pad = 0.935
        else:
            top_pad = 0.97

        fig.subplots_adjust(left=0.16, right=0.96, top=top_pad, bottom=0.135, hspace=0.30)

        # Crisp boxed monochrome legend centered at bottom, matching Couzin Fig. 4
        legend_handles = [
            Line2D(
                [0],
                [0],
                color=_INK,
                linestyle="-",
                linewidth=1.8,
                marker="o",
                markersize=6.2,
                markerfacecolor=_INK,
                markeredgecolor=_INK,
                label="increasing",
            ),
            Line2D(
                [0],
                [0],
                color=_INK,
                linestyle=(0, (3.2, 3.0)),
                linewidth=1.65,
                marker="o",
                markersize=6.2,
                markerfacecolor=_INK,
                markeredgecolor=_INK,
                label="decreasing",
            ),
        ]
        leg = fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.56, 0.015),
            ncol=2,
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            edgecolor=_INK,
            facecolor="white",
            handlelength=3.3,
            handletextpad=0.8,
            columnspacing=2.2,
            borderpad=0.65,
            prop={"size": 10.5, "weight": "bold"},
        )
        leg.get_frame().set_linewidth(0.95)

        return _save_figure(fig, output_path, dpi=dpi)


def _extract_restarts_df(controls_stats: Mapping[str, Any] | None) -> pd.DataFrame:
    if not controls_stats:
        return pd.DataFrame()
    raw = controls_stats.get("restarts_df")
    if isinstance(raw, pd.DataFrame):
        return raw.copy()
    raw_list = controls_stats.get("restarts")
    if isinstance(raw_list, list) and raw_list:
        return pd.DataFrame(raw_list)
    return pd.DataFrame()


def _plot_ci_forest(
    ax: plt.Axes,
    entries: list[tuple[str, float, float, float, str]],
    *,
    xlabel: str,
    title: str,
    panel_tag: str,
) -> None:
    """Render a clean horizontal point-and-95%-CI summary forest panel."""
    ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.9, zorder=1)
    if not entries:
        ax.text(0.5, 0.5, "No summary metrics", ha="center", va="center", color=_SPINE_GREY, transform=ax.transAxes)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=_INK, pad=7)
        return

    y_pos = np.arange(len(entries))[::-1]
    all_vals: list[float] = [0.0]
    for y, (lbl, mean, lo, hi, color) in zip(y_pos, entries):
        if not np.isfinite(mean):
            continue
        lo_v = lo if np.isfinite(lo) else mean
        hi_v = hi if np.isfinite(hi) else mean
        all_vals.extend([mean, lo_v, hi_v])
        ax.plot([lo_v, hi_v], [y, y], color=color, linewidth=2.2, solid_capstyle="round", zorder=3)
        ax.plot([lo_v, lo_v], [y - 0.12, y + 0.12], color=color, linewidth=1.2, zorder=3)
        ax.plot([hi_v, hi_v], [y - 0.12, y + 0.12], color=color, linewidth=1.2, zorder=3)
        ax.scatter([mean], [y], color=color, s=42, zorder=4, edgecolor="white", linewidth=0.6)

    v_min, v_max = min(all_vals), max(all_vals)
    span = max(0.08, v_max - v_min)
    # Reserve the right ~44% of the subplot strictly inside axes limits for CI annotations
    x_lo = v_min - 0.14 * span
    x_hi = v_max + 1.05 * span
    ax.set_xlim(x_lo, x_hi)

    for y, (_, mean, lo, hi, _) in zip(y_pos, entries):
        if np.isfinite(mean):
            lo_s = f"{lo:+.3f}" if np.isfinite(lo) else "n/a"
            hi_s = f"{hi:+.3f}" if np.isfinite(hi) else "n/a"
            ax.text(
                0.98,
                y,
                f"{mean:+.3f} [{lo_s}, {hi_s}]",
                va="center",
                ha="right",
                fontsize=8.2,
                color=_INK,
                family="monospace",
                transform=ax.get_yaxis_transform(),
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.8, color=_INK)
    ax.set_ylim(-0.65, len(entries) - 0.35)
    ax.set_xlabel(xlabel, fontsize=9.5, color=_INK)
    ax.set_title(f"{panel_tag}  {title}", fontsize=10.2, fontweight="bold", color=_INK, loc="left", pad=7)
    ax.grid(True, axis="x", linestyle=":", color=_GRID_GREY, linewidth=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_SPINE_GREY)
    ax.spines["bottom"].set_color(_SPINE_GREY)
    ax.tick_params(colors=_INK, labelsize=8.5)


def plot_fig4_controls_panel(
    hyst_stats: Mapping[str, Any],
    controls_stats: Mapping[str, Any] | None,
    output_path: Path | str,
    *,
    dpi: int = 220,
) -> Path:
    """Clean 2x2 companion figure for Fig. 4 path controls & quantitative summaries.

    Separates independent restarts, 2x dwell-time curves, signed loop areas, and paired
    r_o=2 / dwell-shrinkage checks from the monochrome Couzin Fig. 4 reproduction.
    """
    curve_df = _extract_branch_df(hyst_stats)
    restarts_df = _extract_restarts_df(controls_stats)

    dwell_dict = controls_stats.get("dwell2x", {}) if isinstance(controls_stats, Mapping) else {}
    dwell_df = _extract_branch_df(dwell_dict) if isinstance(dwell_dict, Mapping) else pd.DataFrame()
    dwell_loop = (
        dwell_dict.get("loop_area", {})
        if isinstance(dwell_dict, Mapping) and dwell_dict.get("loop_area")
        else (controls_stats.get("dwell2x_loop_area", {}) if isinstance(controls_stats, Mapping) else {})
    )
    paired_dwell = (
        controls_stats.get("paired_dwell_comparison", {})
        if isinstance(controls_stats, Mapping)
        else {}
    )

    loop_area = hyst_stats.get("loop_area")
    if not loop_area and isinstance(hyst_stats.get("end_metrics"), Mapping):
        loop_area = hyst_stats["end_metrics"].get("loop_area", {})
    loop_area = loop_area or {}

    paired_ro2 = hyst_stats.get("paired_at_ro2")
    if not paired_ro2 and isinstance(hyst_stats.get("end_metrics"), Mapping):
        paired_ro2 = hyst_stats["end_metrics"].get("paired_at_ro2", {})
    paired_ro2 = paired_ro2 or {}

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": _SANS_FONT,
        "mathtext.fontset": "stixsans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(12.2, 7.8), facecolor="white")
        gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.40)
        gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.22)
        gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.42)
        ax_p = fig.add_subplot(gs_top[0, 0])
        ax_m = fig.add_subplot(gs_top[0, 1])
        ax_loop = fig.add_subplot(gs_bot[0, 0])
        ax_pair = fig.add_subplot(gs_bot[0, 1])

        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        for ax, metric, ylabel, title_txt, tag in (
            (ax_p, "P", r"$p_{\mathrm{group}}$", "Polarization: Baseline vs. Controls", "(A)"),
            (ax_m, "M", r"$m_{\mathrm{group}}$", "Angular Momentum: Baseline vs. Controls", "(B)"),
        ):
            if not curve_df.empty:
                for br, col, marker, ls, lbl in (
                    ("increasing", _CTRL_INC_COLOR, "o", "-", "Baseline increasing (2k steps)"),
                    ("decreasing", _CTRL_DEC_COLOR, "s", "--", "Baseline decreasing (2k steps)"),
                ):
                    sub = curve_df[curve_df["branch"] == br].sort_values("r_o")
                    if sub.empty:
                        continue
                    x = sub["r_o"].to_numpy(dtype=np.float64)
                    y = sub[f"{metric}_mean"].to_numpy(dtype=np.float64)
                    se = sub[f"{metric}_se"].to_numpy(dtype=np.float64)
                    if f"{metric}_ci_low" in sub.columns and f"{metric}_ci_high" in sub.columns:
                        ax.fill_between(
                            x,
                            sub[f"{metric}_ci_low"].to_numpy(dtype=np.float64),
                            sub[f"{metric}_ci_high"].to_numpy(dtype=np.float64),
                            color=col,
                            alpha=0.11,
                            zorder=1,
                        )
                    h = ax.errorbar(
                        x,
                        y,
                        yerr=se,
                        color=col,
                        marker=marker,
                        linestyle=ls,
                        linewidth=1.6,
                        markersize=4.6,
                        capsize=2.6,
                        elinewidth=0.9,
                        zorder=4,
                    )
                    if metric == "P":
                        legend_handles.append(h)
                        legend_labels.append(lbl)

            if not restarts_df.empty:
                rsub = restarts_df.sort_values("r_o")
                h = ax.errorbar(
                    rsub["r_o"].to_numpy(dtype=np.float64),
                    rsub[f"{metric}_mean"].to_numpy(dtype=np.float64),
                    yerr=rsub[f"{metric}_se"].to_numpy(dtype=np.float64),
                    color=_CTRL_RESTART_COLOR,
                    marker="^",
                    linestyle=":",
                    linewidth=1.5,
                    markersize=5.2,
                    capsize=2.6,
                    elinewidth=0.9,
                    zorder=5,
                )
                if metric == "P":
                    legend_handles.append(h)
                    legend_labels.append("Independent restarts (15 seeds)")

            if not dwell_df.empty:
                for br, col, ls, lbl in (
                    ("increasing", _CTRL_DWELL_INC, "-.", "2x dwell increasing (4k steps)"),
                    ("decreasing", _CTRL_DWELL_DEC, "-.", "2x dwell decreasing (4k steps)"),
                ):
                    dsub = dwell_df[dwell_df["branch"] == br].sort_values("r_o")
                    if dsub.empty:
                        continue
                    (h,) = ax.plot(
                        dsub["r_o"].to_numpy(dtype=np.float64),
                        dsub[f"{metric}_mean"].to_numpy(dtype=np.float64),
                        color=col,
                        linestyle=ls,
                        linewidth=1.35,
                        alpha=0.9,
                        zorder=3,
                    )
                    if metric == "P":
                        legend_handles.append(h)
                        legend_labels.append(lbl)

            ax.set_xlabel(r"$r_o$  (fixed $r_r=1.0$, $r_a=14.0$)", fontsize=9.5, color=_INK)
            ax.set_ylabel(ylabel, fontsize=11.0, fontweight="bold", color=_INK)
            ax.set_ylim(-0.03, 1.04)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.grid(True, linestyle=":", color=_GRID_GREY, linewidth=0.75)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(_SPINE_GREY)
            ax.spines["bottom"].set_color(_SPINE_GREY)
            ax.tick_params(colors=_INK, labelsize=8.8)
            ax.set_title(f"{tag}  {title_txt}", fontsize=10.5, fontweight="bold", color=_INK, loc="left", pad=7)

        # Panel (C): Signed loop areas (95% bootstrap CI)
        loop_entries: list[tuple[str, float, float, float, str]] = []
        if loop_area:
            loop_entries.append(
                (
                    "P loop (baseline)",
                    float(loop_area.get("P_signed_mean", np.nan)),
                    float(loop_area.get("P_signed_ci_low", np.nan)),
                    float(loop_area.get("P_signed_ci_high", np.nan)),
                    _CTRL_INC_COLOR,
                )
            )
            loop_entries.append(
                (
                    "M loop (baseline)",
                    float(loop_area.get("M_signed_mean", np.nan)),
                    float(loop_area.get("M_signed_ci_low", np.nan)),
                    float(loop_area.get("M_signed_ci_high", np.nan)),
                    _CTRL_DEC_COLOR,
                )
            )
        if dwell_loop:
            loop_entries.append(
                (
                    "P loop (2x dwell)",
                    float(dwell_loop.get("P_signed_mean", np.nan)),
                    float(dwell_loop.get("P_signed_ci_low", np.nan)),
                    float(dwell_loop.get("P_signed_ci_high", np.nan)),
                    _CTRL_DWELL_INC,
                )
            )
            loop_entries.append(
                (
                    "M loop (2x dwell)",
                    float(dwell_loop.get("M_signed_mean", np.nan)),
                    float(dwell_loop.get("M_signed_ci_low", np.nan)),
                    float(dwell_loop.get("M_signed_ci_high", np.nan)),
                    _CTRL_DWELL_DEC,
                )
            )

        _plot_ci_forest(
            ax_loop,
            loop_entries,
            xlabel=r"Signed loop area $\int (\mathrm{inc} - \mathrm{dec})\,dr_o$ (95% CI)",
            title="Hysteresis Loop Area Summary",
            panel_tag="(C)",
        )

        # Panel (D): Paired r_o=2 checks & dwell-time shrinkage (95% CI)
        pair_entries: list[tuple[str, float, float, float, str]] = []
        if paired_ro2:
            ro_eval = float(paired_ro2.get("r_o_evaluated", 2.0))
            pair_entries.append(
                (
                    rf"$\Delta P\ (r_o={ro_eval:g})$",
                    float(paired_ro2.get("delta_P_dec_minus_inc_mean", np.nan)),
                    float(paired_ro2.get("delta_P_dec_minus_inc_ci_low", np.nan)),
                    float(paired_ro2.get("delta_P_dec_minus_inc_ci_high", np.nan)),
                    _CTRL_INC_COLOR,
                )
            )
            pair_entries.append(
                (
                    rf"$\Delta M\ (r_o={ro_eval:g})$",
                    float(paired_ro2.get("delta_M_inc_minus_dec_mean", np.nan)),
                    float(paired_ro2.get("delta_M_inc_minus_dec_ci_low", np.nan)),
                    float(paired_ro2.get("delta_M_inc_minus_dec_ci_high", np.nan)),
                    _CTRL_DEC_COLOR,
                )
            )
        if paired_dwell:
            pair_entries.append(
                (
                    r"$\Delta |\mathrm{Area}_P|$ (dwell)",
                    float(paired_dwell.get("abs_area_P_shrinkage_mean", np.nan)),
                    float(paired_dwell.get("abs_area_P_shrinkage_ci_low", np.nan)),
                    float(paired_dwell.get("abs_area_P_shrinkage_ci_high", np.nan)),
                    _CTRL_RESTART_COLOR,
                )
            )
            pair_entries.append(
                (
                    r"$\Delta |\mathrm{Area}_M|$ (dwell)",
                    float(paired_dwell.get("abs_area_M_shrinkage_mean", np.nan)),
                    float(paired_dwell.get("abs_area_M_shrinkage_ci_low", np.nan)),
                    float(paired_dwell.get("abs_area_M_shrinkage_ci_high", np.nan)),
                    _CTRL_DWELL_DEC,
                )
            )

        _plot_ci_forest(
            ax_pair,
            pair_entries,
            xlabel="Paired difference (Mean & 95% Bootstrap CI)",
            title=r"Paired $r_o=2$ & Dwell-Time Controls",
            panel_tag="(D)",
        )

        fig.suptitle(
            "Fig. 4 Path Controls: Independent Restarts, 2x Dwell Time, and Paired Summaries",
            fontsize=12.0,
            fontweight="bold",
            color=_INK,
            y=0.98,
        )
        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=min(3, len(legend_handles)),
                frameon=True,
                facecolor="#f8fafc",
                edgecolor="#cbd5e1",
                fontsize=8.6,
                columnspacing=1.5,
                handlelength=2.4,
            )

        fig.subplots_adjust(left=0.14, right=0.97, top=0.825, bottom=0.08)
        return _save_figure(fig, output_path, dpi=dpi)


def _trim_white_border(img: Image.Image, *, tol: int = 248, pad: int = 12) -> Image.Image:
    """Trim excess pure-white outer border while keeping a clean uniform margin."""
    arr = np.asarray(img.convert("RGB"))
    non_white = np.any(arr < tol, axis=2)
    if not np.any(non_white):
        return img
    ys, xs = np.where(non_white)
    h, w = arr.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return img.crop((x0, y0, x1, y1))


def compose_fig3_full_plate(
    fig3_ad_path: Path | str,
    fig3_e_path: Path | str,
    fig3_f_path: Path | str,
    output_path: Path | str,
    *,
    outer_margin: int = 44,
    row_gap: int = 38,
    col_gap: int = 32,
) -> Path:
    """Compose unified Couzin Fig. 3(A-F) publication plate matching couzin02a.pdf p. 6.

    Places PyVista Fig. 3(A-D) 2x2 collective states on top and the isometric 3D
    surfaces Fig. 3(E) (p_group) and Fig. 3(F) (m_group) side-by-side below.
    """
    ad_img = _trim_white_border(Image.open(Path(fig3_ad_path)).convert("RGB"), pad=16)
    e_img = _trim_white_border(Image.open(Path(fig3_e_path)).convert("RGB"), pad=12)
    f_img = _trim_white_border(Image.open(Path(fig3_f_path)).convert("RGB"), pad=12)

    target_w = ad_img.width

    # Equalize heights of (E) and (F), then scale the pair to align cleanly beneath (A-D)
    base_h = max(e_img.height, f_img.height)
    e_eq_w = max(1, int(round(e_img.width * (base_h / e_img.height))))
    f_eq_w = max(1, int(round(f_img.width * (base_h / f_img.height))))
    e_eq = e_img.resize((e_eq_w, base_h), Image.Resampling.LANCZOS)
    f_eq = f_img.resize((f_eq_w, base_h), Image.Resampling.LANCZOS)

    avail_w = max(2, target_w - col_gap)
    pair_scale = avail_w / float(e_eq.width + f_eq.width)
    e_final_w = max(1, int(round(e_eq.width * pair_scale)))
    f_final_w = max(1, int(round(f_eq.width * pair_scale)))
    ef_final_h = max(1, int(round(base_h * pair_scale)))

    e_resized = e_eq.resize((e_final_w, ef_final_h), Image.Resampling.LANCZOS)
    f_resized = f_eq.resize((f_final_w, ef_final_h), Image.Resampling.LANCZOS)

    canvas_w = target_w + 2 * outer_margin
    canvas_h = ad_img.height + row_gap + ef_final_h + 2 * outer_margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    canvas.paste(ad_img, (outer_margin, outer_margin))
    bottom_y = outer_margin + ad_img.height + row_gap
    pair_total_w = e_final_w + col_gap + f_final_w
    left_x = outer_margin + (target_w - pair_total_w) // 2
    canvas.paste(e_resized, (left_x, bottom_y))
    canvas.paste(f_resized, (left_x + e_final_w + col_gap, bottom_y))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG", dpi=(240, 240))
    return out
