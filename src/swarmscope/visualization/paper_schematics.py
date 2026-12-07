"""Publication schematics forked from Couzin et al. (2002) Fig. 1 and Fig. 2."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Patch, Polygon

from swarmscope.visualization.paper_style import (
    INK,
    INK_PURE,
    MUTED,
    PAPER_BG,
    PLANE_EDGE,
    PLANE_GRAY,
    SUBTLE,
    ZONE_STYLE,
    paper_style_context,
    save_paper_figure,
)


def _rotation_y(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotation_x(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _fig1_camera_basis(yaw_deg: float = -40.0, elev_deg: float = 23.0) -> np.ndarray:
    """Return 3x3 rotation mapping world (x, y, z) to camera (X, Y, Z_out).

    Matches Couzin et al. (2002) Fig. 1 orientation:
    +y points strictly upward, +x (individual heading) points down-right,
    +z points down-left, and -x (rear blind cone axis) points up-left into page.
    """
    return _rotation_x(elev_deg) @ _rotation_y(yaw_deg)


def _cone_rim_3d(
    axis_cam: np.ndarray,
    radius: float,
    half_angle_rad: float,
    n_pts: int = 361,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D circle where a cone around `axis_cam` meets sphere of `radius`.

    Returns (rim_3d, tangent_u, tangent_v) in camera coordinates (X, Y, Z_out).
    """
    b = axis_cam / np.linalg.norm(axis_cam)
    ref = np.array([0.0, 1.0, 0.0]) if abs(b[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(b, ref)
    u /= np.linalg.norm(u)
    v = np.cross(b, u)
    v /= np.linalg.norm(v)

    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    center = radius * np.cos(half_angle_rad) * b
    ring_r = radius * np.sin(half_angle_rad)
    rim = center[None, :] + ring_r * (np.cos(t)[:, None] * u[None, :] + np.sin(t)[:, None] * v[None, :])
    return rim, u, v


def _cone_tangent_indices(rim_2d: np.ndarray, axis_2d: np.ndarray) -> tuple[int, int]:
    """Find the two indices on a projected cone rim that form silhouette tangents."""
    axis_ang = np.arctan2(axis_2d[1], axis_2d[0])
    rel_ang = np.arctan2(rim_2d[:, 1], rim_2d[:, 0]) - axis_ang
    rel_ang = (rel_ang + np.pi) % (2.0 * np.pi) - np.pi
    idx_min = int(np.argmin(rel_ang))
    idx_max = int(np.argmax(rel_ang))
    return idx_min, idx_max


def plot_paper_fig1(
    output_path: Path | str,
    *,
    r_r: float = 0.25,
    r_o: float = 0.66,
    r_a: float = 1.00,
    alpha_deg: float = 308.0,
    dpi: int = 300,
    show_legend: bool = True,
    monochrome: bool = False,
) -> Path:
    """Render a high-resolution fork of Couzin et al. (2002) Fig. 1 (p. 3).

    Shows an individual centered at the origin heading along +x with three
    concentric behavioural zones (`zor` full 360° repulsion sphere, `zoo`
    orientation shell, `zoa` attraction shell), the rear blind volume cone
    with interior angle `(360 - α)°`, the perception field arc `α°`, and
    the 3D coordinate axes `x, y, z`.
    """
    if not (0.0 < r_r < r_o < r_a):
        raise ValueError(f"Expected 0 < r_r < r_o < r_a, got ({r_r}, {r_o}, {r_a})")
    if not (180.0 < alpha_deg < 360.0):
        raise ValueError(f"Expected 180 < alpha_deg < 360, got {alpha_deg}")

    # Normalize radii to r_a = 1.0 for clean canvas scaling
    scale = 1.0 / float(r_a)
    rr = float(r_r) * scale
    ro = float(r_o) * scale
    ra = 1.0

    blind_deg = 360.0 - float(alpha_deg)
    half_angle_rad = np.deg2rad(blind_deg / 2.0)

    # Ensure camera tilt keeps the cone side-view clear even for wide blind angles
    rot = _fig1_camera_basis(yaw_deg=-40.0, elev_deg=23.0)
    x_cam = rot @ np.array([1.0, 0.0, 0.0])
    y_cam = rot @ np.array([0.0, 1.0, 0.0])
    z_cam = rot @ np.array([0.0, 0.0, 1.0])
    rear_cam = -x_cam
    if np.sin(half_angle_rad) >= 0.88 * np.hypot(rear_cam[0], rear_cam[1]):
        rot = _fig1_camera_basis(yaw_deg=-24.0, elev_deg=17.0)
        x_cam = rot @ np.array([1.0, 0.0, 0.0])
        y_cam = rot @ np.array([0.0, 1.0, 0.0])
        z_cam = rot @ np.array([0.0, 0.0, 1.0])
        rear_cam = -x_cam

    zor_fill = ZONE_STYLE["zor"]["fill_mono"] if monochrome else ZONE_STYLE["zor"]["fill"]
    zor_hatch_col = ZONE_STYLE["zor"]["hatch_color_mono"] if monochrome else ZONE_STYLE["zor"]["hatch_color"]
    zoo_fill = ZONE_STYLE["zoo"]["fill_mono"] if monochrome else ZONE_STYLE["zoo"]["fill"]
    zoa_fill = ZONE_STYLE["zoa"]["fill_mono"] if monochrome else ZONE_STYLE["zoa"]["fill"]
    blind_wall = ZONE_STYLE["blind"]["wall"]

    # True 3D cone rim on outer zoa sphere (r=ra)
    rim_a, cone_u, cone_v = _cone_rim_3d(rear_cam, ra, half_angle_rad)
    idx_min, idx_max = _cone_tangent_indices(rim_a[:, :2], rear_cam[:2])
    t_lo = rim_a[idx_min, :2]
    t_hi = rim_a[idx_max, :2]
    ang_lo = float(np.rad2deg(np.arctan2(t_lo[1], t_lo[0])))
    ang_hi = float(np.rad2deg(np.arctan2(t_hi[1], t_hi[0])))

    rear_ang = float(np.rad2deg(np.arctan2(rear_cam[1], rear_cam[0])))

    def _wrap_near(a: float, ref: float) -> float:
        return ref + ((a - ref + 180.0) % 360.0 - 180.0)

    ang_lo = _wrap_near(ang_lo, rear_ang)
    ang_hi = _wrap_near(ang_hi, rear_ang)
    if ang_lo > ang_hi:
        ang_lo, ang_hi = ang_hi, ang_lo
        t_lo, t_hi = t_hi, t_lo
        idx_min, idx_max = idx_max, idx_min

    # Cone silhouette polygon (from origin out to the far arc of outer rim)
    n_pts = len(rim_a) - 1
    if idx_min <= idx_max:
        path1 = rim_a[idx_min : idx_max + 1, :2]
        path2 = np.vstack([rim_a[idx_max:n_pts, :2], rim_a[0 : idx_min + 1, :2]])
    else:
        path1 = rim_a[idx_max : idx_min + 1, :2][::-1]
        path2 = np.vstack([rim_a[idx_min:n_pts, :2], rim_a[0 : idx_max + 1, :2]])[::-1]
    rear_2d_unit = rear_cam[:2] / np.linalg.norm(rear_cam[:2])
    far_arc = path1 if float(np.mean(path1 @ rear_2d_unit)) > float(np.mean(path2 @ rear_2d_unit)) else path2
    cone_poly = np.vstack([np.zeros((1, 2)), far_arc])

    fig_h = 6.5 if show_legend else 5.8
    with paper_style_context(prefer_serif=False, font_size=10.5):
        fig = plt.figure(figsize=(6.4, fig_h), facecolor=PAPER_BG)
        if show_legend:
            ax = fig.add_axes([0.04, 0.145, 0.92, 0.83])
        else:
            ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.set_facecolor(PAPER_BG)

        # 1. Outer zoa and middle zoo spheres
        ax.add_patch(Circle((0, 0), ra, facecolor=zoa_fill, edgecolor=INK_PURE, lw=1.65, zorder=1))
        ax.add_patch(Circle((0, 0), ro, facecolor=zoo_fill, edgecolor=INK_PURE, lw=1.40, zorder=2))

        # 2. Rear blind volume cutaway carving through zoo and zoa
        ax.add_patch(Polygon(cone_poly, closed=True, facecolor=PAPER_BG, edgecolor="none", zorder=3))
        # Subtle recessed shading inside the cone mouth ellipse on outer zoa sphere
        ax.add_patch(
            Polygon(
                rim_a[:, :2],
                closed=True,
                facecolor=blind_wall,
                edgecolor="none",
                alpha=0.55,
                zorder=3.2,
            )
        )

        # Outer cone rim ellipse on zoa sphere (solid front, dashed rear)
        z_a_mid = float(ra * np.cos(half_angle_rad) * rear_cam[2])
        front_a = rim_a.copy()
        front_a[rim_a[:, 2] < z_a_mid] = np.nan
        ax.plot(rim_a[:, 0], rim_a[:, 1], color=MUTED, lw=1.0, ls="--", zorder=3.7)
        ax.plot(front_a[:, 0], front_a[:, 1], color=INK_PURE, lw=1.30, ls="-", zorder=3.8)

        # Cone base diameter line and perpendicular right-angle mark (faithful to Couzin Fig. 1)
        base_center_3d = ra * np.cos(half_angle_rad) * rear_cam
        v_dir = cone_v if abs(cone_v[1]) >= abs(cone_u[1]) else cone_u
        if v_dir[1] < 0:
            v_dir = -v_dir
        ring_r = ra * np.sin(half_angle_rad)
        d_top = (base_center_3d + ring_r * v_dir)[:2]
        d_bot = (base_center_3d - ring_r * v_dir)[:2]
        ax.plot([d_bot[0], d_top[0]], [d_bot[1], d_top[1]], color=MUTED, lw=0.9, zorder=3.85)
        # Right-angle square placed cleanly on the lower-inward side of the -x axis
        sq = 0.068
        p1 = (base_center_3d - sq * rear_cam)[:2]
        p2 = (base_center_3d - sq * rear_cam - sq * v_dir)[:2]
        p3 = (base_center_3d - sq * v_dir)[:2]
        ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=MUTED, lw=0.9, zorder=3.9)

        # Cone tangent generator rays: crisp solid outside zor, subtle dotted apex guide inside zor
        for tip in (t_lo, t_hi):
            unit = tip / np.linalg.norm(tip)
            ax.plot([rr * unit[0], tip[0]], [rr * unit[1], tip[1]], color=INK_PURE, lw=1.30, zorder=4.0)
            ax.plot([0.0, rr * unit[0]], [0.0, rr * unit[1]], color=MUTED, lw=0.75, ls=":", zorder=6.2)

        # Re-stroke outer sphere perimeter crisply on top of cutaway edges
        ax.add_patch(Circle((0, 0), ra, facecolor="none", edgecolor=INK_PURE, lw=1.65, zorder=4.2))
        # Re-stroke zoo perimeter cleanly outside the blind sector
        ax.add_patch(
            Arc(
                (0, 0),
                2 * ro,
                2 * ro,
                angle=0.0,
                theta1=ang_hi,
                theta2=ang_lo + 360.0,
                edgecolor=INK_PURE,
                lw=1.40,
                zorder=4.3,
            )
        )

        # 3. Inner zor sphere drawn ON TOP of blind cone -> unmistakably full 360 deg
        ax.add_patch(Circle((0, 0), rr, facecolor=zor_fill, edgecolor="none", zorder=5.0))
        ax.add_patch(
            Circle(
                (0, 0),
                rr,
                facecolor="none",
                edgecolor=zor_hatch_col,
                hatch=ZONE_STYLE["zor"]["hatch"],
                lw=0.0,
                alpha=0.58,
                zorder=5.2,
            )
        )
        ax.add_patch(Circle((0, 0), rr, facecolor="none", edgecolor=INK_PURE, lw=1.55, zorder=5.5))

        # 4. Dotted 3D coordinate axes x, y, z with crisp arrowheads
        axis_extent = 1.24
        axis_specs = [
            (y_cam[:2], "y", (0.0, 0.085), -1.14, axis_extent),
            (x_cam[:2], "x", (0.085, -0.025), -1.19, axis_extent),
            (z_cam[:2], "z", (-0.085, -0.03), -1.17, axis_extent),
        ]
        for vec_2d, lbl, offset, neg_ext, pos_ext in axis_specs:
            u2 = vec_2d / np.linalg.norm(vec_2d)
            start = neg_ext * u2
            end = pos_ext * u2
            ax.plot(
                [start[0], (pos_ext - 0.06) * u2[0]],
                [start[1], (pos_ext - 0.06) * u2[1]],
                color=INK_PURE,
                lw=1.35,
                ls=(0, (1.2, 2.3)),
                zorder=6.0,
            )
            ax.add_patch(
                FancyArrowPatch(
                    (pos_ext - 0.09) * u2,
                    end,
                    arrowstyle="-|>,head_length=6.5,head_width=3.8",
                    color=INK_PURE,
                    lw=0.9,
                    mutation_scale=1.0,
                    zorder=6.5,
                )
            )
            ax.text(
                end[0] + offset[0],
                end[1] + offset[1],
                lbl,
                fontsize=13,
                fontweight="bold",
                color=INK_PURE,
                ha="center",
                va="center",
                zorder=8.0,
            )

        # 5. Focal individual dart at origin pointing along +x (heading)
        x_u2 = x_cam[:2] / np.linalg.norm(x_cam[:2])
        ax.add_patch(
            FancyArrowPatch(
                -0.055 * x_u2,
                0.145 * x_u2,
                arrowstyle="-|>,head_length=8.0,head_width=5.0",
                color=INK_PURE,
                lw=2.2,
                mutation_scale=1.0,
                zorder=7.2,
            )
        )

        # 6. Perception field arc (α°) sweeping outside zor around the front
        r_alpha = rr + 0.115
        ax.add_patch(
            Arc(
                (0, 0),
                2 * r_alpha,
                2 * r_alpha,
                angle=0.0,
                theta1=ang_hi,
                theta2=ang_lo + 360.0,
                edgecolor=INK_PURE,
                lw=1.35,
                zorder=6.8,
            )
        )
        # Leader line to α° (lower-right, matching Couzin Fig. 1)
        alpha_pt_ang = np.deg2rad(-56.0)
        alpha_start = np.array([r_alpha * np.cos(alpha_pt_ang), r_alpha * np.sin(alpha_pt_ang)])
        alpha_end = np.array([0.74, -1.12])
        ax.plot([alpha_start[0], alpha_end[0]], [alpha_start[1], alpha_end[1]], color=INK_PURE, lw=1.15, zorder=7.0)
        ax.text(
            alpha_end[0] + 0.04,
            alpha_end[1] - 0.03,
            r"$\mathbf{\alpha^{\circ}}$",
            fontsize=13.5,
            color=INK_PURE,
            ha="left",
            va="top",
            zorder=8.0,
        )

        # 7. Blind cone interior angle arc (360 - α)° cleanly inside the rear cone
        r_blind_arc = rr + 0.175
        ax.add_patch(
            Arc(
                (0, 0),
                2 * r_blind_arc,
                2 * r_blind_arc,
                angle=0.0,
                theta1=ang_lo,
                theta2=ang_hi,
                edgecolor=INK_PURE,
                lw=1.30,
                zorder=6.8,
            )
        )
        blind_attach_rad = np.deg2rad(0.5 * (ang_lo + ang_hi) - 16.0)
        blind_start = np.array([r_blind_arc * np.cos(blind_attach_rad), r_blind_arc * np.sin(blind_attach_rad)])
        blind_end = np.array([-0.78, 1.07])
        ax.plot([blind_start[0], blind_end[0]], [blind_start[1], blind_end[1]], color=INK_PURE, lw=1.15, zorder=7.0)
        ax.text(
            blind_end[0] - 0.02,
            blind_end[1] + 0.03,
            r"$\mathbf{(360 - \alpha)^{\circ}}$",
            fontsize=13.0,
            color=INK_PURE,
            ha="center",
            va="bottom",
            zorder=8.0,
        )

        # 8. Crisp zone labels (zor, zoo, zoa) cleanly positioned away from dotted axes
        ax.text(
            0.095,
            0.13,
            "zor",
            fontsize=11.5,
            fontweight="bold",
            color=INK_PURE,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=zor_fill, edgecolor="none", alpha=0.88),
            zorder=8.5,
        )
        ax.text(
            0.29,
            0.44,
            "zoo",
            fontsize=12.5,
            fontweight="bold",
            color=INK_PURE,
            ha="center",
            va="center",
            zorder=8.5,
        )
        ax.text(
            0.45,
            0.71,
            "zoa",
            fontsize=12.5,
            fontweight="bold",
            color=INK_PURE,
            ha="center",
            va="center",
            zorder=8.5,
        )

        ax.set_xlim(-1.38, 1.38)
        ax.set_ylim(-1.26, 1.36)
        ax.set_aspect("equal")
        ax.axis("off")

        if show_legend:
            handles = [
                Patch(
                    facecolor=zor_fill,
                    edgecolor=INK_PURE,
                    hatch=ZONE_STYLE["zor"]["hatch"],
                    linewidth=1.0,
                    label=r"$\mathbf{zor}$: repulsion ($r_r$, full $360^\circ$)",
                ),
                Patch(
                    facecolor=zoo_fill,
                    edgecolor=INK_PURE,
                    linewidth=1.0,
                    label=r"$\mathbf{zoo}$: orientation ($\Delta r_o = r_o - r_r$)",
                ),
                Patch(
                    facecolor=zoa_fill,
                    edgecolor=INK_PURE,
                    linewidth=1.0,
                    label=r"$\mathbf{zoa}$: attraction ($\Delta r_a = r_a - r_o$)",
                ),
                Patch(
                    facecolor=blind_wall,
                    edgecolor=INK_PURE,
                    linestyle="--",
                    linewidth=0.95,
                    label=r"Blind volume: $(360 - \alpha)^\circ$ ($\alpha$ = perception)",
                ),
            ]
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.018),
                ncol=2,
                frameon=True,
                facecolor=PAPER_BG,
                edgecolor=PLANE_EDGE,
                fontsize=9.2,
                handlelength=1.8,
                handleheight=1.15,
                columnspacing=1.4,
                labelspacing=0.55,
            )

        return save_paper_figure(fig, output_path, dpi=dpi)


def _fig2_project(
    points_duv: np.ndarray,
    *,
    azimuth_deg: float = 38.0,
    elev_deg: float = 29.0,
) -> np.ndarray:
    """Orthographically project 3D (d, u, v) coordinates onto 2D screen (X, Y).

    d = unit group direction (normal to plane, projects down-left)
    u = horizontal axis within perpendicular plane (projects down-right)
    v = vertical axis within perpendicular plane (projects strictly upward)
    """
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elev_deg)
    e_x = np.array([-np.sin(az), np.cos(az), 0.0], dtype=np.float64)
    e_y = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)], dtype=np.float64)
    basis = np.column_stack([e_x, e_y])
    return np.asarray(points_duv, dtype=np.float64) @ basis


def plot_paper_fig2(
    output_path: Path | str,
    *,
    individuals_duv: Iterable[tuple[float, float, float]] | None = None,
    dpi: int = 300,
    show_legend: bool = True,
) -> Path:
    """Render a high-resolution fork of Couzin et al. (2002) Fig. 2 (p. 5).

    Illustrates measuring front-to-back order of four individuals (1–4)
    relative to group centre `c_group`, group direction `d_group`, and the
    perpendicular grey plane passing through `c_group`. Front-half shortest
    projection segments are solid; rear-half segments are dotted; all segments
    are strictly parallel to `d_group`.
    """
    if individuals_duv is None:
        # Exact 3D coordinates (s along d_group, u across plane, v up plane)
        # Strictly ranked front-to-rear: s1 > s2 > 0 > s3 > s4
        pts = np.array(
            [
                [1.46, 0.28, -0.34],   # 1: front-most (long solid segment)
                [0.58, -0.56, 0.24],   # 2: second from front (shorter solid segment)
                [-0.44, -0.14, 0.44],  # 3: third, slightly behind plane (short dotted)
                [-1.30, 0.40, -0.02],  # 4: rear-most, farthest behind plane (long dotted)
            ],
            dtype=np.float64,
        )
    else:
        pts = np.asarray(list(individuals_duv), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            raise ValueError("individuals_duv must be an (N, 3) sequence of (s, u, v) coordinates")
        # Rank descending by signed projection s along d_group
        pts = pts[np.argsort(-pts[:, 0])]

    plane_u = 1.24
    plane_v = 1.16
    plane_corners_3d = np.array(
        [
            [0.0, -plane_u, -plane_v],
            [0.0, plane_u, -plane_v],
            [0.0, plane_u, plane_v],
            [0.0, -plane_u, plane_v],
        ],
        dtype=np.float64,
    )
    plane_2d = _fig2_project(plane_corners_3d)
    c_2d = _fig2_project(np.array([[0.0, 0.0, 0.0]]))[0]
    d_tip_2d = _fig2_project(np.array([[1.72, 0.0, 0.0]]))[0]

    # Crisp 3D right-angle indicator at c_group in the (d, u) plane, cleanly outside dot
    sq = 0.24
    ra_3d = np.array([[sq, 0.0, 0.0], [sq, sq, 0.0], [0.0, sq, 0.0]], dtype=np.float64)
    ra_2d = _fig2_project(ra_3d)

    pts_2d = _fig2_project(pts)
    feet_3d = np.column_stack([np.zeros(len(pts)), pts[:, 1], pts[:, 2]])
    feet_2d = _fig2_project(feet_3d)

    fig_h = 6.0 if show_legend else 5.4
    with paper_style_context(prefer_serif=False, font_size=10.5):
        fig = plt.figure(figsize=(6.2, fig_h), facecolor=PAPER_BG)
        if show_legend:
            ax = fig.add_axes([0.04, 0.14, 0.92, 0.83])
        else:
            ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.set_facecolor(PAPER_BG)

        # 1. Grey perpendicular plane through c_group
        ax.add_patch(
            Polygon(
                plane_2d,
                closed=True,
                facecolor=PLANE_GRAY,
                edgecolor=PLANE_EDGE,
                linewidth=0.95,
                alpha=0.88,
                zorder=1,
            )
        )

        # Crisp right-angle indicator confirming grey plane ⊥ d_group
        ax.plot(ra_2d[:, 0], ra_2d[:, 1], color=MUTED, lw=1.0, zorder=2.2)

        # 2. Projection segments (solid for front s >= 0, dotted for rear s < 0)
        for pt_3d, p2, f2 in zip(pts, pts_2d, feet_2d):
            is_front = float(pt_3d[0]) >= 0.0
            if is_front:
                ax.plot(
                    [f2[0], p2[0]],
                    [f2[1], p2[1]],
                    color=INK_PURE,
                    lw=1.80,
                    ls="-",
                    zorder=4.0,
                )
            else:
                ax.plot(
                    [f2[0], p2[0]],
                    [f2[1], p2[1]],
                    color=INK_PURE,
                    lw=1.70,
                    ls=(0, (1.1, 2.2)),
                    zorder=3.2,
                )
            ax.scatter(
                [f2[0]],
                [f2[1]],
                s=16,
                color=MUTED,
                edgecolors="none",
                zorder=3.5,
            )

        # 3. Group direction vector d_group extending from c_group
        ax.add_patch(
            FancyArrowPatch(
                c_2d,
                d_tip_2d,
                arrowstyle="-|>,head_length=11.0,head_width=6.2",
                color=INK_PURE,
                lw=2.6,
                mutation_scale=1.0,
                zorder=5.0,
            )
        )

        # 4. Group centre c_group (solid black filled circle)
        ax.add_patch(
            Circle(
                (c_2d[0], c_2d[1]),
                radius=0.095,
                facecolor=INK_PURE,
                edgecolor=INK_PURE,
                lw=1.0,
                zorder=6.0,
            )
        )

        # 5. Ranked individuals 1–N (crisp open white circles with bold black edge)
        node_r = 0.078
        for rank_idx, p2 in enumerate(pts_2d, start=1):
            ax.add_patch(
                Circle(
                    (p2[0], p2[1]),
                    radius=node_r,
                    facecolor=PAPER_BG,
                    edgecolor=INK_PURE,
                    lw=1.85,
                    zorder=7.0,
                )
            )
            # Position label cleanly above node (rank 1 slightly above-left to clear plane bottom edge)
            dx = -0.02 if rank_idx == 1 else 0.0
            dy = node_r + 0.125 if rank_idx == 1 else node_r + 0.09
            ax.text(
                p2[0] + dx,
                p2[1] + dy,
                str(rank_idx),
                fontsize=13.5,
                fontweight="bold",
                color=INK_PURE,
                ha="center",
                va="bottom",
                zorder=8.0,
            )

        # 6. Bold serif mathematical labels c_group and d_group (matching Couzin Fig. 2)
        ax.text(
            c_2d[0] + 0.06,
            c_2d[1] + 0.145,
            r"$\mathbf{c}_{\mathit{group}}$",
            fontsize=15.0,
            color=INK_PURE,
            ha="left",
            va="bottom",
            zorder=8.0,
        )
        # Place d_group cleanly to the left of the grey plane edge above the arrow shaft
        plane_left_x = float(plane_2d[:, 0].min())
        ax.text(
            plane_left_x - 0.06,
            0.52 * d_tip_2d[1] + 0.04,
            r"$\mathbf{d}_{\mathit{group}}$",
            fontsize=15.0,
            color=INK_PURE,
            ha="right",
            va="center",
            zorder=8.0,
        )

        all_xy = np.vstack([plane_2d, pts_2d, d_tip_2d[None, :]])
        xmin, ymin = all_xy.min(axis=0)
        xmax, ymax = all_xy.max(axis=0)
        ax.set_xlim(xmin - 0.42, xmax + 0.30)
        ax.set_ylim(ymin - 0.14, ymax + 0.22)
        ax.set_aspect("equal")
        ax.axis("off")

        if show_legend:
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=INK_PURE,
                    markeredgecolor=INK_PURE,
                    markersize=7.5,
                    label=r"$\mathbf{c}_{\mathit{group}}$: group centre",
                ),
                Line2D(
                    [0],
                    [0],
                    color=INK_PURE,
                    lw=1.8,
                    ls="-",
                    label="Front half (solid, parallel to " + r"$\mathbf{d}_{\mathit{group}}$)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=PAPER_BG,
                    markeredgecolor=INK_PURE,
                    markeredgewidth=1.6,
                    markersize=7.5,
                    label="Individuals ranked 1–4 (front to rear)",
                ),
                Line2D(
                    [0],
                    [0],
                    color=INK_PURE,
                    lw=1.7,
                    ls=":",
                    label="Rear half (dotted, parallel to " + r"$\mathbf{d}_{\mathit{group}}$)",
                ),
            ]
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.018),
                ncol=2,
                frameon=True,
                facecolor=PAPER_BG,
                edgecolor=PLANE_EDGE,
                fontsize=8.9,
                handlelength=2.0,
                columnspacing=1.2,
                labelspacing=0.55,
            )

        return save_paper_figure(fig, output_path, dpi=dpi)


__all__ = [
    "plot_paper_fig1",
    "plot_paper_fig2",
]
