"""Tests for canonical SO(3) framing, zone classification, scalar bar placement, and PyVista rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import swarmscope.visualization as vis
from swarmscope.behavior.zones import compute_pairwise_geometry
from swarmscope.metrics.order import compute_order_parameters
from swarmscope.visualization.collective_figure import RepresentativeFrame, STATE_TITLES
from swarmscope.visualization.pyvista_viewer import (
    ZONE_COLORS,
    _CAM_RIGHT,
    _EYE_HAT,
    align_frame_canonically,
    classify_focal_zones,
    compute_canonical_rotation,
    render_collective_plate,
    render_perception_zones_showcase,
    render_swarm_snapshot,
    select_showcase_focal_agent,
)


def _synthetic_torus(n: int = 36, radius: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    # Tilted arbitrarily in 3D so raw orientation is oblique.
    x0 = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), 0.35 * np.sin(3.0 * angles)])
    u0 = np.column_stack([-np.sin(angles), np.cos(angles), np.zeros(n)])
    u0 /= np.linalg.norm(u0, axis=1, keepdims=True)
    # Apply an arbitrary SO(3) rotation.
    q, r = np.linalg.qr(np.array([[0.3, -1.2, 0.7], [1.1, 0.4, -0.8], [-0.5, 0.9, 1.3]]))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 2] *= -1.0
    return x0 @ q.T, u0 @ q.T


def _synthetic_parallel(n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    # Swimming directly toward the camera eye ray to test anti-foreshortening alignment.
    heading = _EYE_HAT.copy()
    perp1 = np.cross(heading, np.array([0.0, 1.0, 0.0]))
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(heading, perp1)
    x = (
        np.outer(rng.uniform(-8.0, 4.0, size=n), heading)
        + np.outer(rng.normal(0.0, 1.8, size=n), perp1)
        + np.outer(rng.normal(0.0, 1.2, size=n), perp2)
    )
    u = np.tile(heading, (n, 1)) + rng.normal(0.0, 0.03, size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return x, u


def _synthetic_swarm(n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 3.0, size=(n, 3))
    u = rng.normal(0.0, 1.0, size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return x, u


class TestCanonicalSO3Alignment:
    @pytest.mark.parametrize("state_hint", ["auto", "torus", "parallel", "swarm", "focal"])
    def test_rotation_is_proper_so3_and_preserves_physics(self, state_hint: str) -> None:
        if state_hint == "torus":
            x, u = _synthetic_torus()
        elif state_hint == "parallel":
            x, u = _synthetic_parallel()
        else:
            x, u = _synthetic_swarm()

        focal = 0 if state_hint == "focal" else None
        tails = np.stack([x - 0.5 * u, x], axis=0)
        x_rot, u_rot, tails_rot, rot = align_frame_canonically(
            x, u, x_tails=tails, state_hint=state_hint, focal_agent=focal
        )

        # Proper orthogonal matrix: R^T R = I and det(R) = +1.
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1.0e-12)
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1.0e-12)

        # Exact pairwise distance preservation.
        d_before = np.linalg.norm(x[None, :, :] - x[:, None, :], axis=-1)
        d_after = np.linalg.norm(x_rot[None, :, :] - x_rot[:, None, :], axis=-1)
        np.testing.assert_allclose(d_after, d_before, atol=1.0e-11)

        # Exact order-parameter preservation (P, M, M_raw, Rg).
        obs_before = compute_order_parameters(x, u)
        obs_after = compute_order_parameters(x_rot, u_rot)
        for key in ("P", "M", "M_raw"):
            assert obs_after[key] == pytest.approx(obs_before[key], abs=1.0e-11)
        rg_before = float(np.sqrt(np.mean(np.sum((x - x.mean(axis=0)) ** 2, axis=1))))
        rg_after = float(np.sqrt(np.mean(np.sum((x_rot - x_rot.mean(axis=0)) ** 2, axis=1))))
        assert rg_after == pytest.approx(rg_before, abs=1.0e-11)

        # Exact Couzin interaction-zone mask preservation.
        g_before = compute_pairwise_geometry(x, u, 1.0, 3.0, 12.0, np.deg2rad(270.0))
        g_after = compute_pairwise_geometry(x_rot, u_rot, 1.0, 3.0, 12.0, np.deg2rad(270.0))
        np.testing.assert_array_equal(g_after.M_r, g_before.M_r)
        np.testing.assert_array_equal(g_after.M_o, g_before.M_o)
        np.testing.assert_array_equal(g_after.M_a, g_before.M_a)
        np.testing.assert_array_equal(g_after.visible_mask, g_before.visible_mask)

        # Tails stay rigidly locked to positions.
        assert tails_rot is not None
        np.testing.assert_allclose(tails_rot[-1], x_rot, atol=1.0e-12)

    def test_identity_when_disabled(self) -> None:
        x, u = _synthetic_torus()
        for hint in (False, None, "none", "raw"):
            rot = compute_canonical_rotation(x, u, state_hint=hint)
            np.testing.assert_allclose(rot, np.eye(3), atol=1.0e-12)

    def test_torus_opens_ring_plane_toward_camera(self) -> None:
        x, u = _synthetic_torus()
        x_rot, u_rot, _, _ = align_frame_canonically(x, u, state_hint="auto")
        xc = x_rot - x_rot.mean(axis=0)
        r_hat = xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1.0e-12)
        l_vec = np.cross(r_hat, u_rot).mean(axis=0)
        l_hat = l_vec / np.linalg.norm(l_vec)
        assert float(l_hat @ _EYE_HAT) > 0.85

    def test_parallel_sweeps_broadside_across_box(self) -> None:
        x, u = _synthetic_parallel()
        _, u_rot, _, _ = align_frame_canonically(x, u, state_hint="auto")
        u_mean = u_rot.mean(axis=0)
        u_mean /= np.linalg.norm(u_mean)
        assert float(u_mean @ _CAM_RIGHT) > 0.90

    def test_focal_heading_exposes_rear_blind_cone(self) -> None:
        x, u = _synthetic_swarm()
        _, u_rot, _, _ = align_frame_canonically(x, u, state_hint="auto", focal_agent=3)
        u_f = u_rot[3] / np.linalg.norm(u_rot[3])
        assert float(u_f @ _CAM_RIGHT) > 0.80
        assert float(u_f @ _EYE_HAT) < -0.25


class TestFocalZoneClassification:
    def test_exact_zor_zoo_zoa_blind_and_outside_masks(self) -> None:
        # Agent 0 at origin facing +X, FOV=270 deg (rear 90 deg cone around -X).
        x = np.array(
            [
                [0.0, 0.0, 0.0],   # 0: focal
                [0.5, 0.0, 0.0],   # 1: ZOR front (d=0.5 < 1.0)
                [-0.6, 0.0, 0.0],  # 2: ZOR rear (full 360 deg sphere, NOT blind!)
                [2.0, 0.0, 0.0],   # 3: ZOO front (1.0 <= d=2.0 < 3.0)
                [0.0, 2.5, 0.0],   # 4: ZOO side (angle=90 deg <= 135 deg)
                [6.0, 0.0, 0.0],   # 5: ZOA front (3.0 <= d=6.0 <= 10.0)
                [-4.0, 0.2, 0.0],  # 6: Blind cone (d=4.0 <= 10.0, behind focal)
                [12.0, 0.0, 0.0],  # 7: Outside r_a (d=12.0 > 10.0)
            ],
            dtype=np.float64,
        )
        u = np.tile(np.array([1.0, 0.0, 0.0]), (len(x), 1))
        radii = (1.0, 3.0, 10.0, float(np.deg2rad(270.0)))

        info = classify_focal_zones(x, u, 0, radii)
        assert info["counts"] == {"zor": 2, "zoo": 2, "zoa": 1, "blind": 1, "outside": 1}
        assert list(np.where(info["zor"])[0]) == [1, 2]
        assert list(np.where(info["zoo"])[0]) == [3, 4]
        assert list(np.where(info["zoa"])[0]) == [5]
        assert list(np.where(info["blind"])[0]) == [6]
        assert list(np.where(info["outside"])[0]) == [7]
        assert list(info["category"]) == [0, 1, 1, 2, 2, 3, 4, 4]

        best = select_showcase_focal_agent(x, u, radii)
        assert best == 0


class TestHeadlessPyVistaRendering:
    def test_render_collective_plate_produces_valid_2x2_png(self, tmp_path: Path) -> None:
        frames = {}
        for key in STATE_TITLES:
            if key == "torus":
                x, u = _synthetic_torus(28)
            elif "parallel" in key:
                x, u = _synthetic_parallel(28)
            else:
                x, u = _synthetic_swarm(28)
            frames[key] = RepresentativeFrame(x=x, u=u, history=None, step=5000, turnover=0.1)

        out = tmp_path / "plate.png"
        returned = render_collective_plate(frames, out, window_size=(960, 900))
        assert returned == out
        assert out.is_file() and out.stat().st_size > 10_000

    def test_fragmented_scalar_bar_sits_in_right_margin_without_bottom_overlap(
        self, tmp_path: Path
    ) -> None:
        x, u = _synthetic_swarm(40)
        labels = np.arange(len(x), dtype=np.int64)
        out = tmp_path / "frag.png"
        img = render_swarm_snapshot(
            x,
            u,
            output_path=out,
            component_labels=labels,
            title="rep_fragmented | P=0.09 M=0.07",
            window_size=(960, 720),
        )
        assert out.is_file() and out.stat().st_size > 10_000
        assert img.ndim == 3 and img.shape[0] == 720 and img.shape[1] == 960

        # Vertical colorbar must occupy the right-hand strip (x > 84% of width).
        right_strip = img[120:600, int(0.84 * img.shape[1]) :, :3]
        non_white_right = int(np.any(right_strip < 240, axis=-1).sum())
        assert non_white_right > 1000

        # Bottom-center strip below the room floor corner must stay clean (no horizontal colorbar).
        bottom_strip = img[int(0.95 * img.shape[0]) :, int(0.30 * img.shape[1]) : int(0.75 * img.shape[1]), :3]
        colorful_bottom = int(((bottom_strip.max(axis=-1) - bottom_strip.min(axis=-1)) > 25).sum())
        assert colorful_bottom == 0

    def test_perception_zone_mode_renders_zone_colors_and_legend_card(
        self, tmp_path: Path
    ) -> None:
        x, u = _synthetic_torus(40, radius=4.5)
        # Ensure at least one neighbor is strictly inside ZOR of agent 0.
        x[1] = x[0] + 0.55 * u[0]
        radii = (1.0, 3.0, 10.0, float(np.deg2rad(270.0)))
        labels = np.arange(len(x), dtype=np.int64)  # Ensure highlight_agent wins over component bar.

        out = tmp_path / "zones.png"
        img = render_swarm_snapshot(
            x,
            u,
            output_path=out,
            component_labels=labels,
            highlight_agent=0,
            zone_radii=radii,
            title="Live 3D Zones | agent #0",
            window_size=(1024, 768),
        )
        assert out.is_file() and out.stat().st_size > 10_000
        # Legend card sits cleanly in right margin x in [0.74, 0.98], y top half.
        legend_region = img[100:360, int(0.74 * img.shape[1]) : int(0.98 * img.shape[1]), :3]
        assert int(np.any(legend_region < 245, axis=-1).sum()) > 500

        showcase_out = tmp_path / "showcase.png"
        res = render_perception_zones_showcase(
            x, u, showcase_out, zone_radii=radii, window_size=(960, 720)
        )
        assert res == showcase_out
        assert showcase_out.is_file() and showcase_out.stat().st_size > 10_000

    def test_visualization_package_exports(self) -> None:
        for symbol in (
            "ZONE_COLORS",
            "align_frame_canonically",
            "classify_focal_zones",
            "compute_canonical_rotation",
            "render_collective_plate",
            "render_perception_zones_showcase",
            "render_swarm_snapshot",
            "select_showcase_focal_agent",
            "replay_run",
            "plot_fig3_heatmaps",
            "plot_fig4_hysteresis",
            "plot_time_series",
        ):
            assert hasattr(vis, symbol), f"Missing export {symbol}"
        assert set(ZONE_COLORS) >= {"focal", "zor", "zoo", "zoa", "blind", "blind_outline"}
