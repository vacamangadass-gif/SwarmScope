"""Headless PyVista/VTK 3D snapshot renderer (Couzin Fig. 3 plates, agents, zones, tails)."""

from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.config import ResolvedModelConfig

if TYPE_CHECKING:
    from swarmscope.visualization.collective_figure import RepresentativeFrame


_XVFB_PROC: subprocess.Popen[bytes] | None = None

# Publication palette for live 3D perception-zone highlighting.
ZONE_COLORS: dict[str, str] = {
    "focal": "#f5b800",
    "zor": "#d6362c",
    "zoo": "#e08e1b",
    "zoa": "#1f8a96",
    "blind": "#9aa4b0",
    "blind_outline": "#586574",
}

# Y is up as in Couzin et al. (2002) Fig. 1 & Fig. 3. The viewpoint looks into the open corner.
_EYE = np.array([-2.33, 1.55, -3.20], dtype=np.float64)
_UP = (0.0, 1.0, 0.0)

_EYE_HAT = _EYE / np.linalg.norm(_EYE)
_VIEW_DIR = -_EYE_HAT
_CAM_RIGHT = np.cross(_VIEW_DIR, np.array(_UP, dtype=np.float64))
_CAM_RIGHT /= np.linalg.norm(_CAM_RIGHT)
_CAM_UP = np.cross(_CAM_RIGHT, _VIEW_DIR)
_CAM_UP /= np.linalg.norm(_CAM_UP)


def _cleanup_xvfb() -> None:
    global _XVFB_PROC
    if _XVFB_PROC is not None and _XVFB_PROC.poll() is None:
        try:
            _XVFB_PROC.terminate()
            _XVFB_PROC.wait(timeout=3)
        except Exception:
            try:
                _XVFB_PROC.kill()
            except Exception:
                pass
    _XVFB_PROC = None


atexit.register(_cleanup_xvfb)


def _ensure_xvfb_display() -> str | None:
    global _XVFB_PROC
    if os.environ.get("DISPLAY"):
        return os.environ["DISPLAY"]
    xvfb_bin = shutil.which("Xvfb")
    if not xvfb_bin:
        return None
    if _XVFB_PROC is None or _XVFB_PROC.poll() is not None:
        display_num = 90 + (os.getpid() % 50)
        display_str = f":{display_num}"
        _XVFB_PROC = subprocess.Popen(
            [xvfb_bin, display_str, "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.35)
        os.environ["DISPLAY"] = display_str
    return os.environ.get("DISPLAY")


def _configure_headless_pyvista() -> Any:
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    import pyvista as pv

    pv.OFF_SCREEN = True
    return pv


def _safe_unit(vec: NDArray[np.float64], fallback: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = float(np.linalg.norm(vec))
    if norm > 1.0e-12 and np.isfinite(norm):
        return vec / norm
    fb_norm = float(np.linalg.norm(fallback))
    return fallback / max(fb_norm, 1.0e-12)


def _right_handed_basis(
    primary: NDArray[np.float64],
    secondary: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build a right-handed 3x3 row-orthonormal basis (det == +1) from two vectors."""
    e1 = _safe_unit(np.asarray(primary, dtype=np.float64), np.array([1.0, 0.0, 0.0]))
    sec = np.asarray(secondary, dtype=np.float64)
    proj = sec - float(sec @ e1) * e1
    if float(np.linalg.norm(proj)) <= 1.0e-9:
        cardinal = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(e1)))]
        proj = np.cross(e1, cardinal)
    e2 = proj / float(np.linalg.norm(proj))
    e3 = np.cross(e1, e2)
    e3 /= float(np.linalg.norm(e3))
    return np.vstack([e1, e2, e3])


def _pca_axes(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 3x3 right-handed principal axes of centered points (rows = v0, v1, v2)."""
    if len(points) < 2:
        return np.eye(3, dtype=np.float64)
    centered = points - points.mean(axis=0)
    if float(np.max(np.abs(centered))) <= 1.0e-12:
        return np.eye(3, dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] < 3:
        return _right_handed_basis(vt[0], vt[1] if vt.shape[0] > 1 else np.array([0.0, 1.0, 0.0]))
    if float(np.linalg.det(vt)) < 0.0:
        vt = vt.copy()
        vt[2] = -vt[2]
    return vt


def _principal_transverse_axis(
    centered: NDArray[np.float64],
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Widest spread direction of points projected orthogonal to unit ``axis``."""
    perp = centered - np.outer(centered @ axis, axis)
    if len(perp) < 2 or float(np.max(np.abs(perp))) <= 1.0e-12:
        cardinal = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(axis)))]
        cand = np.cross(axis, cardinal)
        return cand / float(np.linalg.norm(cand))
    _, _, vt = np.linalg.svd(perp, full_matrices=False)
    cand = vt[0] - float(vt[0] @ axis) * axis
    if float(np.linalg.norm(cand)) <= 1.0e-9:
        cardinal = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(axis)))]
        cand = np.cross(axis, cardinal)
    return cand / float(np.linalg.norm(cand))


def compute_canonical_rotation(
    positions: NDArray[np.float64],
    headings: NDArray[np.float64],
    *,
    state_hint: bool | str | None = "auto",
    focal_agent: int | None = None,
) -> NDArray[np.float64]:
    """Compute a rigid SO(3) rotation (det=+1) for clear 3D framing without distorting physics.

    Because the Couzin (2002) model is strictly SO(3)-isotropic, any proper rotation preserves
    all pairwise distances, bearing angles, visibility masks, P, M, and Rg exactly.
    """
    if state_hint is False or state_hint is None:
        return np.eye(3, dtype=np.float64)
    mode = "auto" if state_hint is True else str(state_hint).strip().lower()
    if mode in {"none", "raw", "identity"}:
        return np.eye(3, dtype=np.float64)

    x_arr = np.asarray(positions, dtype=np.float64)
    u_arr = np.asarray(headings, dtype=np.float64)
    if len(x_arr) < 2:
        return np.eye(3, dtype=np.float64)

    centered = x_arr - x_arr.mean(axis=0)
    u_norms = np.linalg.norm(u_arr, axis=1, keepdims=True)
    u_unit = np.where(u_norms > 1.0e-12, u_arr / np.maximum(u_norms, 1.0e-12), 0.0)
    u_mean = u_unit.mean(axis=0)
    p_val = float(np.linalg.norm(u_mean))

    r_norms = np.linalg.norm(centered, axis=1, keepdims=True)
    r_hat = np.where(r_norms > 1.0e-12, centered / np.maximum(r_norms, 1.0e-12), 0.0)
    ang_mom = np.cross(r_hat, u_unit).mean(axis=0)
    m_val = float(np.linalg.norm(ang_mom))

    if mode == "auto":
        if focal_agent is not None and 0 <= focal_agent < len(x_arr):
            mode = "focal"
        elif m_val >= 0.45 and p_val < 0.65:
            mode = "torus"
        elif p_val >= 0.65:
            mode = "parallel"
        else:
            mode = "swarm"

    if mode == "focal" and focal_agent is not None and 0 <= focal_agent < len(x_arr):
        src_primary = _safe_unit(u_unit[focal_agent], np.array([1.0, 0.0, 0.0]))
        offsets = x_arr - x_arr[focal_agent]
        src_secondary = _principal_transverse_axis(offsets, src_primary)
        # Orient focal heading toward right-back-slightly-down so the rear blind cone opens
        # cleanly toward the left-front viewer (matching Couzin 2002 Fig. 1 perspective).
        dst_primary = _safe_unit(
            0.90 * _CAM_RIGHT - 0.08 * _CAM_UP - 0.43 * _EYE_HAT,
            _CAM_RIGHT,
        )
        dst_secondary = _CAM_UP
    elif mode == "torus":
        if m_val > 1.0e-6:
            src_primary = ang_mom / m_val
        else:
            src_primary = _pca_axes(centered)[2]
        src_secondary = _principal_transverse_axis(centered, src_primary)
        # Canonical sign: place the denser half of the milling ring cleanly above the floor.
        inplane_up = np.cross(src_primary, src_secondary)
        if float(np.median(centered @ inplane_up)) < 0.0:
            src_secondary = -src_secondary
        # Tilt the ring normal ~18 deg from camera eye toward +UP with major axis horizontal
        # so the ring spreads across the 10x10 room box with an unmistakable open milling core.
        dst_primary = _safe_unit(0.30 * _CAM_UP + 0.954 * _EYE_HAT, _EYE_HAT)
        dst_secondary = _CAM_RIGHT
    elif mode in {"parallel", "dynamic_parallel", "highly_parallel"}:
        src_primary = _safe_unit(u_mean, _pca_axes(centered)[0])
        src_secondary = _principal_transverse_axis(centered, src_primary)
        # Sweep cleanly broadside (3/4 profile) across the 10x10 room box parallel to the floor
        # so arrow shafts and tips read crisply and never crush head-on or crowd the back corner.
        dst_primary = _safe_unit(
            0.96 * _CAM_RIGHT + 0.06 * _CAM_UP + 0.27 * _EYE_HAT,
            _CAM_RIGHT,
        )
        dst_secondary = _CAM_UP
    else:
        # Swarm / fragmented: orient widest two PCA axes parallel to screen right/up.
        axes = _pca_axes(centered)
        src_primary = axes[0]
        src_secondary = axes[1]
        dst_primary = _CAM_RIGHT
        dst_secondary = _CAM_UP

    b_src = _right_handed_basis(src_primary, src_secondary)
    b_dst = _right_handed_basis(dst_primary, dst_secondary)
    rot = b_dst.T @ b_src
    # Numerical safety: guarantee det(R) = +1.
    if float(np.linalg.det(rot)) < 0.0:
        b_dst_fix = b_dst.copy()
        b_dst_fix[2] = -b_dst_fix[2]
        rot = b_dst_fix.T @ b_src
    return np.asarray(rot, dtype=np.float64)


def align_frame_canonically(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    *,
    x_tails: NDArray[np.float64] | None = None,
    state_hint: bool | str | None = "auto",
    focal_agent: int | None = None,
    center_mode: str = "midpoint",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64],
]:
    """Rigidly translate and SO(3)-rotate a snapshot (and optional tails) into canonical framing."""
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    rot = compute_canonical_rotation(
        x_arr,
        u_arr,
        state_hint=state_hint,
        focal_agent=focal_agent,
    )
    centroid = x_arr.mean(axis=0)
    x_rot = (x_arr - centroid) @ rot.T
    u_rot = u_arr @ rot.T

    tails_rot: NDArray[np.float64] | None = None
    if x_tails is not None and x_tails.ndim == 3 and len(x_tails) >= 2:
        tails_rot = (np.asarray(x_tails, dtype=np.float64) - centroid) @ rot.T

    if center_mode == "midpoint":
        pts = x_rot if tails_rot is None else np.vstack([x_rot, tails_rot.reshape(-1, 3)])
        shift = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        x_rot = x_rot - shift
        if tails_rot is not None:
            tails_rot = tails_rot - shift
    elif center_mode != "centroid":
        raise ValueError(f"Unsupported center_mode={center_mode!r}; expected 'midpoint' or 'centroid'")

    return x_rot, u_rot, tails_rot, rot


def classify_focal_zones(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    focal_agent: int,
    radii: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Classify all neighbors around ``focal_agent`` using exact Couzin pairwise geometry."""
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    n = len(x_arr)
    if not (0 <= focal_agent < n):
        raise ValueError(f"focal_agent={focal_agent} out of range for N={n}")

    r_r, r_o, r_a, alpha_rad = radii
    geom = compute_pairwise_geometry(x_arr, u_arr, r_r, r_o, r_a, alpha_rad)

    is_focal = np.zeros(n, dtype=bool)
    is_focal[focal_agent] = True
    in_zor = np.asarray(geom.M_r[focal_agent], dtype=bool)
    in_zoo = np.asarray(geom.M_o[focal_agent], dtype=bool)
    in_zoa = np.asarray(geom.M_a[focal_agent], dtype=bool)
    d_row = np.asarray(geom.d[focal_agent], dtype=np.float64)
    vis_row = np.asarray(geom.visible_mask[focal_agent], dtype=bool)

    in_blind = (~is_focal) & (~in_zor) & (~vis_row) & (d_row <= r_a)
    outside = (~is_focal) & (~in_zor) & (~in_zoo) & (~in_zoa) & (~in_blind)

    # Category code: 0=focal, 1=zor, 2=zoo, 3=zoa, 4=blind/outside
    category = np.full(n, 4, dtype=np.int64)
    category[in_zoa] = 3
    category[in_zoo] = 2
    category[in_zor] = 1
    category[is_focal] = 0

    return {
        "focal": is_focal,
        "zor": in_zor,
        "zoo": in_zoo,
        "zoa": in_zoa,
        "blind": in_blind,
        "outside": outside,
        "blind_or_outside": in_blind | outside,
        "category": category,
        "counts": {
            "zor": int(in_zor.sum()),
            "zoo": int(in_zoo.sum()),
            "zoa": int(in_zoa.sum()),
            "blind": int(in_blind.sum()),
            "outside": int(outside.sum()),
        },
    }


def select_showcase_focal_agent(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    radii: tuple[float, float, float, float],
) -> int:
    """Deterministically pick an interior focal agent that exhibits ZOR, ZOO, ZOA, and blind neighbors."""
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    r_r, r_o, r_a, alpha_rad = radii
    geom = compute_pairwise_geometry(x_arr, u_arr, r_r, r_o, r_a, alpha_rad)

    n = len(x_arr)
    non_self = ~np.eye(n, dtype=bool)
    nr = geom.M_r.sum(axis=1)
    no = geom.M_o.sum(axis=1)
    na = geom.M_a.sum(axis=1)
    nb = (non_self & (~geom.M_r) & (~geom.visible_mask) & (geom.d <= r_a)).sum(axis=1)
    dist_c = np.linalg.norm(x_arr - x_arr.mean(axis=0), axis=1)
    max_dist = max(float(dist_c.max()), 1.0)

    has_all = np.where((nr > 0) & (no > 0) & (na > 0) & (nb > 0))[0]
    candidates = has_all if len(has_all) > 0 else np.arange(n)

    # Reward populated zones (especially visible ZOR + balanced ZOO/ZOA/Blind) and interior location.
    score = (
        6.0 * np.minimum(nr, 3)
        + 1.5 * np.minimum(no, 25)
        + 1.5 * np.minimum(na, 25)
        + 2.5 * np.minimum(nb, 20)
        - 8.0 * (dist_c / max_dist)
    )
    return int(candidates[int(np.argmax(score[candidates]))])


def _zone_outlines(
    center: NDArray[np.float64],
    heading: NDArray[np.float64],
    radii: tuple[float, float, float, float],
) -> list[tuple[str, NDArray[np.float64]]]:
    """Meridians, field-of-view rims and the boundary of the rear blind volume."""
    r_r, r_o, r_a, alpha = radii
    forward = heading / np.linalg.norm(heading)
    side = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
    side /= np.linalg.norm(side)
    up = np.cross(forward, side)
    half_angle = alpha / 2.0
    azimuth = np.linspace(0.0, 2.0 * np.pi, 193)
    circle = np.outer(np.cos(azimuth), side) + np.outer(np.sin(azimuth), up)
    rim = np.cos(half_angle) * forward + np.sin(half_angle) * circle
    outlines: list[tuple[str, NDArray[np.float64]]] = []
    zones = [
        (0.0, r_r, np.pi, ZONE_COLORS["zor"]),
        (r_r, r_o, half_angle, ZONE_COLORS["zoo"]),
        (r_o, r_a, half_angle, ZONE_COLORS["zoa"]),
    ]
    for inner, outer, angle, color in zones:
        if outer <= inner or angle <= 0.0:
            continue
        arc = np.linspace(-angle, angle, 241)
        for transverse in (side, up):
            meridian = np.outer(np.cos(arc), forward) + np.outer(np.sin(arc), transverse)
            outlines.append((color, center + outer * meridian))
        if angle < np.pi:
            outlines.append((color, center + outer * rim))
    if r_a > r_r and half_angle == 0.0:
        outlines.append((ZONE_COLORS["blind_outline"], center + np.outer([r_r, r_a], forward)))
    if r_a > r_r and 0.0 < half_angle < np.pi:
        step = (len(rim) - 1) // 4
        for direction in rim[:-1:step]:
            outlines.append((ZONE_COLORS["blind_outline"], center + np.outer([r_r, r_a], direction)))
    return outlines


def _room_grid(pv: Any, half_side: float) -> Any:
    """Ten cells along each edge of the floor and the two far walls."""
    planes = []
    for axis in np.eye(3):
        far_normal = -np.sign(_EYE @ axis) * axis
        planes.append(
            pv.Plane(
                center=half_side * far_normal,
                direction=far_normal,
                i_size=2.0 * half_side,
                j_size=2.0 * half_side,
                i_resolution=10,
                j_resolution=10,
            )
        )
    return pv.merge(planes).extract_all_edges()


def _configure_camera(
    plotter: Any,
    half_side: float,
    *,
    right_margin: bool = False,
    top_margin: bool = False,
) -> None:
    """Position the perspective camera so the 10x10 room box never clips or overlaps annotations."""
    focal = np.array([0.0, -0.30 * half_side, 0.0], dtype=np.float64)
    if right_margin:
        # Shift focal point toward screen-right so the 3D box moves cleanly into the left ~72%
        # of the viewport, leaving a dedicated right-hand margin for a colorbar or zone legend.
        focal = focal + 0.44 * half_side * _CAM_RIGHT
    if top_margin:
        focal = focal + 0.08 * half_side * _CAM_UP

    eye_pos = _EYE * half_side + (focal - np.array([0.0, -0.30 * half_side, 0.0]))
    plotter.camera_position = (tuple(eye_pos), tuple(focal), _UP)

    width, height = plotter.renderer.GetSize()
    aspect = width / max(height, 1) if width else 1.0
    base_fov = 25.0 if right_margin else 22.8
    if top_margin and not right_margin:
        base_fov = 23.8
    plotter.camera.view_angle = float(
        np.degrees(2.0 * np.arctan(np.tan(np.radians(base_fov)) / min(aspect, 1.0)))
    )


def _format_vtk_title(title: str) -> str:
    """Sanitize characters (notably '|') that VTK's built-in FreeType fonts drop."""
    return title.replace(" | ", "  /  ").replace("|", "/")


def _add_2d_rect(
    plotter: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    fill_rgb: tuple[float, float, float] | None = None,
    fill_opacity: float = 1.0,
    edge_rgb: tuple[float, float, float] | None = None,
    edge_width: float = 1.0,
) -> None:
    """Draw a crisp 2D rectangle in normalized viewport coordinates [0, 1]^2."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

    coord = vtkCoordinate()
    coord.SetCoordinateSystemToNormalizedViewport()

    if fill_rgb is not None:
        pts = vtkPoints()
        pts.InsertNextPoint(x0, y0, 0.0)
        pts.InsertNextPoint(x1, y0, 0.0)
        pts.InsertNextPoint(x1, y1, 0.0)
        pts.InsertNextPoint(x0, y1, 0.0)
        polys = vtkCellArray()
        polys.InsertNextCell(4)
        for idx in range(4):
            polys.InsertCellPoint(idx)
        poly = vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(polys)
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coord)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*fill_rgb)
        prop.SetOpacity(fill_opacity)
        plotter.renderer.AddViewProp(actor)

    if edge_rgb is not None:
        pts_e = vtkPoints()
        pts_e.InsertNextPoint(x0, y0, 0.0)
        pts_e.InsertNextPoint(x1, y0, 0.0)
        pts_e.InsertNextPoint(x1, y1, 0.0)
        pts_e.InsertNextPoint(x0, y1, 0.0)
        pts_e.InsertNextPoint(x0, y0, 0.0)
        lines = vtkCellArray()
        lines.InsertNextCell(5)
        for idx in range(5):
            lines.InsertCellPoint(idx)
        poly_e = vtkPolyData()
        poly_e.SetPoints(pts_e)
        poly_e.SetLines(lines)
        mapper_e = vtkPolyDataMapper2D()
        mapper_e.SetInputData(poly_e)
        mapper_e.SetTransformCoordinate(coord)
        actor_e = vtkActor2D()
        actor_e.SetMapper(mapper_e)
        prop_e = actor_e.GetProperty()
        prop_e.SetColor(*edge_rgb)
        prop_e.SetLineWidth(edge_width)
        plotter.renderer.AddViewProp(actor_e)


def _hex_to_rgb_float(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _add_zone_legend_card(
    plotter: Any,
    *,
    highlight_agent: int,
    radii: tuple[float, float, float, float],
    counts: Mapping[str, int],
) -> None:
    """Draw a publication-grade dark-text zone legend card cleanly in the right margin."""
    r_r, r_o, r_a, alpha_rad = radii
    blind_deg = max(0.0, 360.0 - float(np.degrees(alpha_rad)))
    blind_total = int(counts["blind"]) + int(counts["outside"])
    blind_label = (
        f"Blind / out ({blind_total})"
        if counts["outside"] > 0
        else f"Blind {blind_deg:.0f} deg ({counts['blind']})"
    )

    rows = [
        (ZONE_COLORS["focal"], f"Focal (#{highlight_agent})"),
        (ZONE_COLORS["zor"], f"ZOR  d<{r_r:g} ({counts['zor']})"),
        (ZONE_COLORS["zoo"], f"ZOO  {r_r:g}-{r_o:g} ({counts['zoo']})"),
        (ZONE_COLORS["zoa"], f"ZOA  {r_o:g}-{r_a:g} ({counts['zoa']})"),
        (ZONE_COLORS["blind"], blind_label),
    ]

    x0, x1 = 0.742, 0.978
    y1 = 0.855
    row_step = 0.048
    header_h = 0.056
    pad_b = 0.022
    y0 = y1 - header_h - len(rows) * row_step - pad_b

    win_w, win_h = plotter.renderer.GetSize()
    scale_dim = min(win_w if win_w else 1280, int((win_h if win_h else 960) * 1.35))
    body_font = max(7, min(10, int(round(scale_dim / 135.0))))
    header_font = body_font + 1

    _add_2d_rect(
        plotter,
        x0,
        y0,
        x1,
        y1,
        fill_rgb=(0.985, 0.988, 0.992),
        fill_opacity=0.98,
        edge_rgb=(0.74, 0.77, 0.81),
        edge_width=1.25,
    )
    plotter.add_text(
        "Behavioural Zones",
        position=(x0 + 0.014, y1 - 0.040),
        viewport=True,
        font="times",
        font_size=header_font,
        color="#111111",
    )

    sw_w = 0.016
    sw_h = 0.020
    for idx, (hex_col, label) in enumerate(rows):
        row_y = y1 - header_h - (idx + 1) * row_step + 0.010
        _add_2d_rect(
            plotter,
            x0 + 0.014,
            row_y,
            x0 + 0.014 + sw_w,
            row_y + sw_h,
            fill_rgb=_hex_to_rgb_float(hex_col),
            edge_rgb=(0.15, 0.15, 0.15),
            edge_width=1.0,
        )
        plotter.add_text(
            label,
            position=(x0 + 0.014 + sw_w + 0.010, row_y - 0.001),
            viewport=True,
            font="times",
            font_size=body_font,
            color="#181818",
        )


def _add_shaded_arrows_with_silhouettes(
    pv: Any,
    plotter: Any,
    positions: NDArray[np.float64],
    headings: NDArray[np.float64],
    half_side: float,
    *,
    color: str | None = None,
    scalars: NDArray[Any] | None = None,
    scalar_name: str = "component",
    cmap: str = "tab10",
    rgb_colors: NDArray[np.uint8] | None = None,
    scalar_bar_args: dict[str, Any] | None = None,
    arrow_scale: float = 0.116,
    silhouette_radius_factor: float = 0.0046,
    silhouette_color: str = "#141414",
) -> None:
    """Render softly shaded 3D heading arrows with physical-width black silhouettes."""
    from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

    if len(positions) == 0:
        return

    source = pv.Arrow(
        start=(-0.5, 0.0, 0.0),
        tip_length=0.47,
        tip_radius=0.175,
        shaft_radius=0.068,
        tip_resolution=24,
        shaft_resolution=18,
    ).clean()

    points = pv.PolyData(positions)
    points["heading"] = headings
    if rgb_colors is not None:
        points["rgb_color"] = np.asarray(rgb_colors, dtype=np.uint8)
    elif scalars is not None:
        points[scalar_name] = np.asarray(scalars, dtype=float)

    arrows = points.glyph(
        orient="heading",
        scale=False,
        factor=arrow_scale * half_side,
        geom=source,
    )

    shading_kwargs: dict[str, Any] = {
        "lighting": True,
        "ambient": 0.68,
        "diffuse": 0.34,
        "specular": 0.08,
        "specular_power": 18.0,
        "smooth_shading": True,
        "reset_camera": False,
    }

    if rgb_colors is not None:
        plotter.add_mesh(arrows, scalars="rgb_color", rgb=True, **shading_kwargs)
    elif scalars is not None:
        n_unique = int(np.unique(scalars).size)
        plotter.add_mesh(
            arrows,
            scalars=scalar_name,
            cmap=cmap,
            n_colors=min(max(n_unique, 2), 10),
            scalar_bar_args=scalar_bar_args,
            **shading_kwargs,
        )
    else:
        plotter.add_mesh(arrows, color=color or "#f8f9fb", **shading_kwargs)

    # Physical-width contour tubes prevent broken OpenGL silhouette lines on headless drivers.
    contour = vtkPolyDataSilhouette()
    contour.SetInputData(arrows)
    contour.SetCamera(plotter.camera)
    contour.SetDirectionToCameraOrigin()
    contour.SetEnableFeatureAngle(False)
    contour.Update()
    sil_poly = pv.wrap(contour.GetOutput())
    if sil_poly.n_points > 0 and sil_poly.n_lines > 0:
        outlines = sil_poly.strip().tube(radius=silhouette_radius_factor * half_side, n_sides=8)
        plotter.add_mesh(outlines, color=silhouette_color, lighting=False, reset_camera=False)


def _hex_to_rgb_uint8(hex_color: str) -> NDArray[np.uint8]:
    h = hex_color.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.uint8)


def _draw_group(
    pv: Any,
    plotter: Any,
    positions: np.ndarray,
    headings: np.ndarray,
    half_side: float,
    labels: np.ndarray | None = None,
    *,
    right_margin: bool = False,
    top_margin: bool = False,
    draw_arrows: bool = True,
) -> None:
    """Draw the 10x10 room grid and opaque softly-shaded heading glyphs with silhouettes."""
    plotter.set_background("white")
    plotter.add_mesh(
        _room_grid(pv, half_side),
        color="#363636",
        lighting=False,
        line_width=1.25,
        reset_camera=False,
    )
    separate_components = draw_arrows and labels is not None and np.unique(labels).size > 1
    _configure_camera(
        plotter,
        half_side,
        right_margin=right_margin or separate_components,
        top_margin=top_margin,
    )

    if draw_arrows:
        if separate_components and labels is not None:
            n_unique = int(np.unique(labels).size)
            scalar_bar_args = {
                "title": "Component\n",
                "vertical": True,
                "position_x": 0.865,
                "position_y": 0.16,
                "width": 0.032,
                "height": 0.64,
                "fmt": "%.0f",
                "n_labels": min(5, n_unique),
                "color": "#181818",
                "title_font_size": 14,
                "label_font_size": 12,
                "font_family": "arial",
                "shadow": False,
            }
            _add_shaded_arrows_with_silhouettes(
                pv,
                plotter,
                positions,
                headings,
                half_side,
                scalars=np.asarray(labels, dtype=float),
                scalar_name="component",
                cmap="tab10",
                scalar_bar_args=scalar_bar_args,
            )
        else:
            _add_shaded_arrows_with_silhouettes(
                pv,
                plotter,
                positions,
                headings,
                half_side,
                color="#f8f9fb",
            )
    plotter.reset_camera_clipping_range()


def _render_offscreen(
    draw: Callable[[Any, Any], None],
    window_size: tuple[int, int],
    output_path: Path | str | None,
    shape: tuple[int, int] = (1, 1),
) -> NDArray[np.uint8]:
    pv = _configure_headless_pyvista()

    def _render_once() -> NDArray[np.uint8]:
        plotter = pv.Plotter(off_screen=True, window_size=window_size, shape=shape, border=False)
        try:
            plotter.enable_anti_aliasing("msaa", multi_samples=8)
            draw(pv, plotter)
            if output_path is not None:
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                img = plotter.screenshot(str(out), return_img=True)
            else:
                img = plotter.screenshot(return_img=True)
            return np.asarray(img, dtype=np.uint8)
        finally:
            plotter.close()

    try:
        return _render_once()
    except Exception:
        # Fallback to managed internal Xvfb if EGL/direct offscreen fails.
        previous_display = os.environ.get("DISPLAY")
        prev_win = os.environ.pop("VTK_DEFAULT_OPENGL_WINDOW", None)
        disp = _ensure_xvfb_display()
        if disp is None:
            if prev_win is not None:
                os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = prev_win
            raise
        try:
            return _render_once()
        finally:
            _cleanup_xvfb()
            if previous_display is None:
                os.environ.pop("DISPLAY", None)
            if prev_win is not None:
                os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = prev_win


def render_collective_plate(
    frames: Mapping[str, RepresentativeFrame],
    output: Path,
    *,
    canonical_orientation: bool = True,
    shared_scale: bool = False,
    window_size: tuple[int, int] = (1640, 1520),
) -> Path:
    """Reconstruct Couzin (2002) Fig. 3A–D with four VTK perspective cameras in 10x10 room boxes.

    By default applies rigid SO(3) orientation alignment (preserving all distances, angles, P, M,
    and Rg exactly) and balanced per-panel framing so the Torus core is unmistakably open and
    Dynamic/Highly parallel groups sweep cleanly through their boxes.
    """
    from swarmscope.visualization.collective_figure import STATE_TITLES

    aligned_pos: dict[str, NDArray[np.float64]] = {}
    aligned_dir: dict[str, NDArray[np.float64]] = {}
    panel_extents: dict[str, float] = {}

    for key in STATE_TITLES:
        frame = frames[key]
        if canonical_orientation:
            pos, head, _, _ = align_frame_canonically(
                frame.x,
                frame.u,
                state_hint=key,
                center_mode="midpoint",
            )
        else:
            pos = np.asarray(frame.x, dtype=np.float64) - np.asarray(frame.x, dtype=np.float64).mean(axis=0)
            head = np.asarray(frame.u, dtype=np.float64)
        aligned_pos[key] = pos
        aligned_dir[key] = head
        panel_extents[key] = float(np.abs(pos).max()) if len(pos) else 1.0

    shared_half = max(1.0, 1.10 * max(panel_extents.values()))

    def draw(pv: Any, plotter: Any) -> None:
        for i, (key, (_, title)) in enumerate(STATE_TITLES.items()):
            plotter.subplot(*divmod(i, 2))
            half_side = shared_half if shared_scale else max(1.0, 1.12 * panel_extents[key])
            _draw_group(pv, plotter, aligned_pos[key], aligned_dir[key], half_side)
            plotter.add_text(
                f"({chr(65 + i)})  {title}",
                position=(0.032, 0.025),
                viewport=True,
                font="times",
                font_size=15,
                color="black",
            )

    _render_offscreen(draw, window_size, output, shape=(2, 2))
    return output


def render_swarm_snapshot(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    *,
    output_path: Path | str | None = None,
    component_labels: NDArray[np.int64] | None = None,
    x_tails: NDArray[np.float64] | None = None,
    highlight_agent: int | None = None,
    model_cfg: ResolvedModelConfig | None = None,
    zone_radii: tuple[float, float, float, float] | None = None,
    title: str | None = None,
    window_size: tuple[int, int] = (1280, 960),
    canonical_orientation: bool | str = "auto",
    show_legend: bool = True,
    zone_outline_width: float = 2.4,
) -> NDArray[np.uint8]:
    """Render a 3D PyVista snapshot headlessly (EGL first, automatic internal Xvfb fallback).

    When ``highlight_agent`` and zone radii (or ``model_cfg``) are provided, switches into
    perception-zone mode: neighbors are color-coded by their exact Couzin behavioural zone
    (red=ZOR, amber=ZOO, teal=ZOA, light grey=blind/outside), high-resolution zone arcs and
    rear blind-cone boundaries are drawn (strictly within ``r_a``), and a crisp corner legend
    is placed outside the 3D grid.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)

    radii = zone_radii
    if radii is None and model_cfg is not None:
        radii = (model_cfg.r_r, model_cfg.r_o, model_cfg.r_a, model_cfg.alpha_rad)
    selected = highlight_agent is not None and 0 <= highlight_agent < len(x_arr) and radii is not None

    positions, u_rot, tails, _ = align_frame_canonically(
        x_arr,
        u_arr,
        x_tails=x_tails,
        state_hint=canonical_orientation,
        focal_agent=highlight_agent if selected else None,
        center_mode="midpoint",
    )

    # Re-center bounding box to include focal perception sphere if needed so nothing clips.
    if selected and highlight_agent is not None and radii is not None:
        focus_tmp = positions[highlight_agent]
        r_a = float(radii[2])
        box_min = np.minimum(positions.min(axis=0), focus_tmp - r_a)
        box_max = np.maximum(positions.max(axis=0), focus_tmp + r_a)
        if tails is not None:
            flat_t = tails.reshape(-1, 3)
            box_min = np.minimum(box_min, flat_t.min(axis=0))
            box_max = np.maximum(box_max, flat_t.max(axis=0))
        shift = 0.5 * (box_min + box_max)
        positions = positions - shift
        if tails is not None:
            tails = tails - shift
        extent = float(np.maximum(np.abs(box_min - shift), np.abs(box_max - shift)).max())
    else:
        extent = float(np.abs(positions).max()) if len(positions) else 1.0
        if tails is not None:
            extent = max(extent, float(np.abs(tails).max()))

    half_side = max(1.0, 1.10 * extent)

    zone_info: dict[str, Any] | None = None
    if selected and highlight_agent is not None and radii is not None:
        zone_info = classify_focal_zones(positions, u_rot, highlight_agent, radii)

    def draw(pv: Any, plotter: Any) -> None:
        use_right_margin = bool(
            (selected and show_legend)
            or (
                not selected
                and component_labels is not None
                and np.unique(component_labels).size > 1
            )
        )
        _draw_group(
            pv,
            plotter,
            positions,
            u_rot,
            half_side,
            labels=None if selected else component_labels,
            right_margin=use_right_margin,
            top_margin=bool(title),
            draw_arrows=not selected,
        )

        if tails is not None:
            length, count, _ = tails.shape
            lines = np.column_stack(
                (np.full(count, length), np.arange(count * length).reshape(count, length))
            )
            mesh = pv.PolyData(tails.transpose(1, 0, 2).reshape(-1, 3), lines=lines.ravel())
            plotter.add_mesh(
                mesh,
                color="#8a969e",
                line_width=1.0,
                opacity=0.65,
                lighting=False,
                reset_camera=False,
            )

        if selected and highlight_agent is not None and radii is not None and zone_info is not None:
            focus = positions[highlight_agent]
            focus_u = u_rot[highlight_agent]

            # Color-code all non-focal neighbors by exact Couzin behavioural zone.
            non_focal_idx = np.where(~zone_info["focal"])[0]
            if len(non_focal_idx) > 0:
                cat = zone_info["category"][non_focal_idx]
                palette_rgb = {
                    1: _hex_to_rgb_uint8(ZONE_COLORS["zor"]),
                    2: _hex_to_rgb_uint8(ZONE_COLORS["zoo"]),
                    3: _hex_to_rgb_uint8(ZONE_COLORS["zoa"]),
                    4: _hex_to_rgb_uint8(ZONE_COLORS["blind"]),
                }
                rgb = np.vstack([palette_rgb[int(c)] for c in cat])
                _add_shaded_arrows_with_silhouettes(
                    pv,
                    plotter,
                    positions[non_focal_idx],
                    u_rot[non_focal_idx],
                    half_side,
                    rgb_colors=rgb,
                    arrow_scale=0.112,
                    silhouette_radius_factor=0.0044,
                )

            # Draw focal agent slightly larger in vivid gold with bold outline + origin marker.
            _add_shaded_arrows_with_silhouettes(
                pv,
                plotter,
                focus[None, :],
                focus_u[None, :],
                half_side,
                color=ZONE_COLORS["focal"],
                arrow_scale=0.145,
                silhouette_radius_factor=0.0056,
                silhouette_color="#000000",
            )
            plotter.add_mesh(
                pv.Sphere(radius=0.015 * half_side, center=focus),
                color="#111111",
                lighting=False,
                reset_camera=False,
            )

            # High-resolution zone meridians, FOV rims, and blind-cone boundary rays (never > r_a).
            for color, curve in _zone_outlines(focus, focus_u, radii):
                is_blind = color == ZONE_COLORS["blind_outline"]
                is_zor = color == ZONE_COLORS["zor"]
                lw = zone_outline_width * (0.95 if is_blind else (1.15 if is_zor else 1.0))
                plotter.add_mesh(
                    pv.lines_from_points(curve),
                    color=color,
                    line_width=lw,
                    lighting=False,
                    reset_camera=False,
                )

            if show_legend:
                _add_zone_legend_card(
                    plotter,
                    highlight_agent=highlight_agent,
                    radii=radii,
                    counts=zone_info["counts"],
                )

        if title:
            win_w, _ = plotter.renderer.GetSize()
            title_font = max(9, min(13, int(round((win_w if win_w else 1280) / 108.0))))
            plotter.add_text(
                _format_vtk_title(title),
                position=(0.025, 0.942),
                viewport=True,
                font="times",
                font_size=title_font,
                color="#141414",
            )
        plotter.reset_camera_clipping_range()

    return _render_offscreen(draw, window_size, output_path)


def render_perception_zones_showcase(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    output_path: Path | str,
    *,
    model_cfg: ResolvedModelConfig | None = None,
    zone_radii: tuple[float, float, float, float] | None = None,
    highlight_agent: int | None = None,
    x_tails: NDArray[np.float64] | None = None,
    title: str | None = None,
    window_size: tuple[int, int] = (1440, 1020),
) -> Path:
    """Render a publication-grade live 3D perception-zone view (ZOR/ZOO/ZOA/Blind) from simulation data."""
    radii = zone_radii
    if radii is None and model_cfg is not None:
        radii = (model_cfg.r_r, model_cfg.r_o, model_cfg.r_a, model_cfg.alpha_rad)
    if radii is None:
        raise ValueError("Either model_cfg or zone_radii must be provided")

    idx = (
        int(highlight_agent)
        if highlight_agent is not None
        else select_showcase_focal_agent(x, u, radii)
    )
    r_r, r_o, r_a, alpha_rad = radii
    alpha_deg = float(np.degrees(alpha_rad))
    default_title = (
        f"Live 3D Behavioural Zones (agent #{idx} | "
        f"r_r={r_r:g}, r_o={r_o:g}, r_a={r_a:g}, alpha={alpha_deg:.0f} deg)"
    )
    out = Path(output_path)
    render_swarm_snapshot(
        x,
        u,
        output_path=out,
        x_tails=x_tails,
        highlight_agent=idx,
        zone_radii=radii,
        title=title or default_title,
        window_size=window_size,
        canonical_orientation="focal",
        show_legend=True,
    )
    return out
