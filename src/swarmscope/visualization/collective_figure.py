"""Orthographic views of archived group motion for the Phase 1 report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import MaxNLocator

from swarmscope.metrics.order import compute_order_parameters
from swarmscope.visualization.paper_style import (
    ACCENT_RUST as ACCENT,
    GRID_LIGHT,
    INK,
    MUTED,
    PAPER_BG,
    SUBTLE,
    ZONE_STYLE,
    available_font_names,
    paper_style_context,
    save_paper_figure,
)


@dataclass
class RepresentativeFrame:
    x: np.ndarray
    u: np.ndarray
    history: np.ndarray | None
    step: int
    turnover: float


STATE_TITLES = {
    "swarm": ("松散聚集", "Swarm"),
    "torus": ("环状旋转", "Torus"),
    "dynamic_parallel": ("动态平行", "Dynamic parallel"),
    "highly_parallel": ("高度平行", "Highly parallel"),
}


def _perception_diagram(ax: plt.Axes, chinese: bool) -> None:
    """Draw the three behavioural zones and the projected rim of a rear 90-degree cone."""
    radii = (0.265, 0.61, 1.0)
    zor_fill = ZONE_STYLE["zor"]["fill"]
    zor_hatch_col = ZONE_STYLE["zor"]["hatch_color"]
    zoo_fill = ZONE_STYLE["zoo"]["fill"]
    zoa_fill = ZONE_STYLE["zoa"]["fill"]
    blind_wall = ZONE_STYLE["blind"]["wall"]

    # Outer zoa and middle zoo concentric shells
    ax.add_patch(Circle((0, 0), radii[2], facecolor=zoa_fill, edgecolor=INK, lw=1.35, zorder=1))
    ax.add_patch(Circle((0, 0), radii[1], facecolor=zoo_fill, edgecolor=INK, lw=1.25, zorder=1.5))

    # Orthographic projection looking obliquely into the rear 90-degree blind cone.
    # Each point on the unit rim lies 45° from the rear axis.
    rear = np.array([-0.87, 0.33, 0.37], dtype=np.float64)
    rear /= np.linalg.norm(rear)
    lateral = np.cross(rear, [0.0, 0.0, 1.0])
    lateral /= np.linalg.norm(lateral)
    vertical = np.cross(rear, lateral)
    t = np.linspace(0.0, 2.0 * np.pi, 241)
    rim = (rear + np.cos(t[:, None]) * lateral + np.sin(t[:, None]) * vertical) / np.sqrt(2.0)
    bearing = np.arctan2(rim[:, 1], -rim[:, 0])
    idx_lo, idx_hi = int(np.argmin(bearing)), int(np.argmax(bearing))
    tangents = rim[[idx_lo, idx_hi], :2]

    # Carve out rear blind cone sector cleanly with subtle recessed mouth tint
    n_pts = len(rim) - 1
    if idx_lo <= idx_hi:
        arc1 = rim[idx_lo : idx_hi + 1, :2]
        arc2 = np.vstack([rim[idx_hi:n_pts, :2], rim[0 : idx_lo + 1, :2]])
    else:
        arc1 = rim[idx_hi : idx_lo + 1, :2][::-1]
        arc2 = np.vstack([rim[idx_lo:n_pts, :2], rim[0 : idx_hi + 1, :2]])[::-1]
    rear_2d = rear[:2] / np.linalg.norm(rear[:2])
    far_arc = arc1 if float(np.mean(arc1 @ rear_2d)) > float(np.mean(arc2 @ rear_2d)) else arc2
    ax.add_patch(Polygon(np.vstack([np.zeros((1, 2)), far_arc]), closed=True, facecolor=PAPER_BG, edgecolor="none", zorder=2.0))
    ax.add_patch(Polygon(rim[:, :2], closed=True, facecolor=blind_wall, edgecolor="none", alpha=0.55, zorder=2.2))

    # Solid front / dashed back cone rims at zoo and zoa
    for r in radii[1:]:
        ax.plot(*(r * rim[:, :2]).T, color=MUTED, lw=0.85, ls="--", zorder=3.0)
        front = rim.copy()
        front[rim[:, 2] < rear[2] / np.sqrt(2.0)] = np.nan
        ax.plot(*(r * front[:, :2]).T, color=INK, lw=1.1, zorder=3.1)
    for direction in tangents:
        ax.plot(*np.outer([radii[0], 1.0], direction).T, color=INK, lw=1.05, zorder=3.2)

    # Re-stroke outer circle cleanly above cone edges
    ax.add_patch(Circle((0, 0), radii[2], facecolor="none", edgecolor=INK, lw=1.35, zorder=3.4))

    # Inner zor sphere on top (full 360° repulsion, hatched to match paper Fig. 1)
    ax.add_patch(Circle((0, 0), radii[0], facecolor=zor_fill, edgecolor="none", zorder=4.0))
    ax.add_patch(
        Circle(
            (0, 0),
            radii[0],
            facecolor="none",
            edgecolor=zor_hatch_col,
            hatch=ZONE_STYLE["zor"]["hatch"],
            lw=0.0,
            alpha=0.55,
            zorder=4.1,
        )
    )
    ax.add_patch(Circle((0, 0), radii[0], facecolor="none", edgecolor=INK, lw=1.3, zorder=4.3))

    # Heading vector along forward direction
    ax.annotate(
        "",
        xy=(1.17, -0.44),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=INK, lw=1.25),
        zorder=5.0,
    )
    ax.text(1.13, -0.58, "航向" if chinese else "Heading", color=INK, size=9.2, ha="center", va="top", zorder=6.0)

    # Zone labels cleanly positioned inside each shell
    labels = ("排斥", "对齐", "吸引") if chinese else ("ZOR", "ZOO", "ZOA")
    ax.text(
        0.04,
        0.095,
        labels[0],
        size=8.6,
        weight="bold",
        ha="center",
        va="center",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=zor_fill, edgecolor="none", alpha=0.90),
        zorder=6.0,
    )
    ax.text(0.20, 0.45, labels[1], size=9.2, weight="bold", ha="center", va="center", color=INK, zorder=6.0)
    ax.text(0.32, 0.77, labels[2], size=9.2, weight="bold", ha="center", va="center", color=INK, zorder=6.0)

    # Clean rear blind-angle callout pointing to upper outer rim without crossing ellipse interior
    upper_rim_pt = rim[int(np.argmax(rim[:, 1])), :2]
    ax.annotate(
        "后方盲区  90°" if chinese else "Rear blind angle  90°",
        xy=(upper_rim_pt[0], upper_rim_pt[1]),
        xytext=(-1.20, 1.13),
        fontsize=9.0,
        color=MUTED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.85, shrinkA=2, shrinkB=2),
        zorder=6.0,
    )
    ax.set(xlim=(-1.26, 1.38), ylim=(-1.10, 1.28), aspect="equal")
    ax.axis("off")


def plot_collective_figure(frames: dict[str, RepresentativeFrame], output: Path | str) -> Path:
    """Compare final frames in one world orientation at a common physical scale."""
    chinese = "Noto Sans CJK SC" in available_font_names()

    def label(zh: str, en: str) -> str:
        return zh if chinese else en

    # Shared orthonormal camera basis. Project positions, trails and headings
    # through the same transform so the angle and length foreshorten together.
    camera = np.array([-0.49, 0.26, -0.83], dtype=np.float64)
    camera /= np.linalg.norm(camera)
    right = np.cross([0.0, 1.0, 0.0], camera)
    right /= np.linalg.norm(right)
    view = np.column_stack([right, np.cross(camera, right)])

    centres = {state: frame.x.mean(axis=0) for state, frame in frames.items()}
    histories = {}
    extent = np.zeros(3)
    bound = np.zeros(2)
    for state, frame in frames.items():
        ids = np.linspace(0, len(frame.x) - 1, min(5, len(frame.x)), dtype=int)
        history = frame.history[:, ids] if frame.history is not None else frame.x[None, ids]
        histories[state] = history - centres[state]
        extent = np.maximum(extent, np.abs(frame.x - centres[state]).max(axis=0))
        display_xy = np.vstack([(frame.x - centres[state]) @ view, (histories[state] @ view).reshape(-1, 2)])
        bound = np.maximum(bound, np.abs(display_xy).max(axis=0))

    spacing = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(0, max(1.0, 2.0 * extent.max()))
    pitch = spacing[1] - spacing[0]
    extent = np.maximum(extent + 1.0, pitch)

    # Grid three far faces of a box following the final centroid in each panel.
    grid = []
    for normal in range(3):
        for across in sorted({0, 1, 2} - {normal}):
            along = 3 - normal - across
            n_ticks = int(np.floor(extent[across] / pitch))
            marks = np.r_[-extent[across], np.arange(-n_ticks, n_ticks + 1) * pitch, extent[across]]
            for mark in marks:
                ends = np.zeros((2, 3))
                ends[:, normal] = -np.sign(camera[normal]) * extent[normal]
                ends[:, across] = mark
                ends[:, along] = [-extent[along], extent[along]]
                grid.append(ends @ view)
    bound += 1.4

    with paper_style_context(prefer_serif=False, font_size=10.0, require_cjk=chinese):
        fig = plt.figure(figsize=(13.2, 7.6), facecolor=PAPER_BG)
        layout = fig.add_gridspec(
            2,
            3,
            left=0.028,
            right=0.985,
            bottom=0.085,
            top=0.938,
            width_ratios=(0.79, 1.0, 1.0),
            wspace=0.12,
            hspace=0.22,
        )
        column = fig.add_subplot(layout[:, 0])
        column.axis("off")
        column.text(
            0.04,
            0.966,
            "(a)  " + label("个体的感知范围", "Local perception"),
            fontsize=14.5,
            weight="bold",
            color=INK,
            transform=column.transAxes,
        )
        diagram = column.inset_axes([0.01, 0.44, 0.98, 0.48])
        _perception_diagram(diagram, chinese)
        column.text(
            0.055,
            0.365,
            label(
                "排斥区覆盖个体四周。\n对齐和吸引受后方盲区限制。",
                "Repulsion acts in all directions.\nOrientation and attraction have a rear blind zone.",
            ),
            fontsize=10.0,
            color=INK,
            linespacing=1.65,
            transform=column.transAxes,
        )
        column.text(
            0.055,
            0.275,
            label("示意视野 270°，三区宽度为示意比例。", "Illustrative zone widths, 270° field of view."),
            fontsize=9.0,
            color=MUTED,
            transform=column.transAxes,
        )
        column.text(
            0.055,
            0.12,
            label(
                "P 为极化程度，M 为旋转序参量。\n近邻更替率取该次运行的稳态均值。",
                "P is polarization, M is rotational order.\nTurnover is the steady-window mean.",
            ),
            fontsize=9.0,
            color=MUTED,
            linespacing=1.6,
            transform=column.transAxes,
        )

        for i, (state, names) in enumerate(STATE_TITLES.items()):
            frame = frames[state]
            ax = fig.add_subplot(layout[i // 2, 1 + i % 2])
            coords = frame.x - centres[state]
            order = np.argsort(coords @ camera)
            xy = coords[order] @ view
            headings = frame.u[order] @ view
            ax.add_collection(LineCollection(grid, colors=GRID_LIGHT, linewidths=0.58, zorder=0))
            if frame.history is not None and len(frame.history) > 1:
                recent = (frame.history[-7:] - centres[state]).transpose(1, 0, 2) @ view
                ax.add_collection(LineCollection(recent, colors=SUBTLE, linewidths=0.45, zorder=1))
            trails = histories[state].transpose(1, 0, 2) @ view
            if len(trails[0]) > 1:
                ax.add_collection(LineCollection(trails, colors=ACCENT, linewidths=1.28, zorder=2))
            ax.quiver(
                *xy.T,
                *headings.T,
                angles="xy",
                scale_units="xy",
                scale=1.0 / 1.20,
                units="xy",
                width=0.14,
                headwidth=3.5,
                headlength=4.0,
                headaxislength=3.5,
                color=INK,
                pivot="mid",
                zorder=3,
            )
            ax.set(xlim=(-bound[0], bound[0]), ylim=(-bound[1], bound[1]), aspect="equal")
            ax.axis("off")
            ax.set_title(
                f"({chr(98 + i)})  {label(*names)}",
                fontsize=14.5,
                weight="bold",
                color=INK,
                loc="left",
                pad=4,
            )
            obs = compute_order_parameters(frame.x, frame.u)
            stats = f"P {obs['P']:.3f}    M {obs['M']:.3f}"
            if np.isfinite(frame.turnover):
                stats += "    " + label("近邻更替", "Turnover") + f" {frame.turnover:.1%}"
            ax.text(0.0, -0.045, stats, transform=ax.transAxes, color=MUTED, fontsize=9.6)

        steps = sorted({frame.step for frame in frames.values()})
        if len(steps) == 1 and steps[0] >= 0:
            stamp = label(f"第 {steps[0]} 步", f"Step {steps[0]}")
        else:
            stamp = label("归档末帧", "Final archived frames")
        caption = label(
            "共同视角与尺度，位置相对各自质心。箭头表示航向。",
            "Shared view and scale, relative to each centroid. Arrows show headings.",
        )
        if any(len(trail) > 1 for trail in histories.values()):
            caption += label("赭色线追踪固定编号的个体。", " Rust lines track fixed agent IDs.")
        fig.text(
            0.04,
            0.028,
            f"{stamp}     " + label("网格间距", "Grid spacing") + f"  {pitch:g}     " + caption,
            color=MUTED,
            fontsize=9.3,
        )
        return save_paper_figure(fig, output, dpi=220)


__all__ = [
    "ACCENT",
    "INK",
    "MUTED",
    "RepresentativeFrame",
    "STATE_TITLES",
    "plot_collective_figure",
]
