"""The replay wireframe must respect radial and angular perception bounds."""

import numpy as np
import pytest

from swarmscope.visualization.pyvista_viewer import _zone_outlines


@pytest.mark.parametrize("fov_deg", [60, 180, 270])
def test_blind_boundary_stays_between_repulsion_and_attraction(fov_deg):
    origin = np.array([2., -5., .4])
    heading = np.array([2., 1., -3.]) / np.sqrt(14.)
    fov = np.deg2rad(fov_deg)
    curves = _zone_outlines(origin, heading, (1., 13., 15., fov))
    for _, points in curves:
        assert np.linalg.norm(points - origin, axis=1).max() <= 15. + 1.e-10
    rays = [points - origin for _, points in curves if len(points) == 2]
    assert len(rays) == 4
    for ray in rays:
        np.testing.assert_allclose(np.linalg.norm(ray, axis=1), [1., 15.])
        np.testing.assert_allclose(ray @ heading / [1., 15.], np.cos(fov / 2), atol=1.e-12)


def test_full_sphere_and_zero_width_zones():
    origin, heading = np.zeros(3), np.array([1., 0., 0.])
    curves = _zone_outlines(origin, heading, (1., 1., 1., 2 * np.pi))
    assert len(curves) == 2
    for _, points in curves:
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.)
        assert np.min(points @ heading) == pytest.approx(-1.)


def test_room_grid_has_only_floor_and_far_walls():
    import pyvista as pv
    from swarmscope.visualization.pyvista_viewer import _room_grid

    grid = _room_grid(pv, half_side=5.)
    # Three 10x10 faces share three edges of ten segments each.
    assert grid.n_lines == 3 * 220 - 30
    segments = grid.points[grid.lines.reshape(-1, 3)[:, 1:]]
    np.testing.assert_allclose(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1), 1.)
    midpoints = segments.mean(axis=1)
    x, y, z = midpoints.T
    assert np.all(np.isclose(x, 5.) | np.isclose(y, -5.) | np.isclose(z, 5.))
