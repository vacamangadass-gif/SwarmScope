"""Unit tests for Couzin (2002) paper styling, Fig. 1 & Fig. 2 schematics, and collective figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from swarmscope.visualization.collective_figure import RepresentativeFrame, plot_collective_figure
from swarmscope.visualization.paper_schematics import _fig2_project, plot_paper_fig1, plot_paper_fig2
from swarmscope.visualization.paper_style import (
    INK,
    MUTED,
    PAPER_BG,
    PAPER_PALETTE,
    ZONE_STYLE,
    paper_rc_params,
    paper_style_context,
    save_paper_figure,
    select_paper_font,
    style_axes,
)


def _assert_valid_nonblank_png(path: Path, *, min_width: int = 300, min_height: int = 300) -> None:
    assert path.exists(), f"Expected PNG to exist: {path}"
    assert path.stat().st_size > 2_000, f"PNG suspiciously small ({path.stat().st_size} bytes): {path}"
    with Image.open(path) as img:
        assert img.format == "PNG"
        width, height = img.size
        assert width >= min_width and height >= min_height, f"Unexpected size: {(width, height)}"
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    # Must contain genuine drawn content (not a solid blank canvas)
    non_white_frac = float(np.mean(np.any(arr < 245, axis=-1)))
    assert non_white_frac > 0.02, f"Image appears nearly blank ({non_white_frac:.4f} non-white): {path}"
    assert float(arr.std()) > 5.0, f"Image lacks contrast (std={arr.std():.2f}): {path}"


def test_paper_style_tokens_and_helpers(tmp_path: Path) -> None:
    assert PAPER_BG == "#ffffff"
    assert INK.startswith("#") and MUTED.startswith("#")
    assert {"zor", "zoo", "zoa", "blind"}.issubset(ZONE_STYLE.keys())
    assert {"bg", "ink", "muted", "grid", "plane_gray"}.issubset(PAPER_PALETTE.keys())

    sans = select_paper_font(prefer_serif=False)
    serif = select_paper_font(prefer_serif=True)
    assert isinstance(sans, str) and len(sans) > 0
    assert isinstance(serif, str) and len(serif) > 0

    rc = paper_rc_params(prefer_serif=True, font_size=11.0)
    assert rc["mathtext.fontset"] == "stix"
    assert rc["font.size"] == 11.0

    out = tmp_path / "styled_sample.png"
    with paper_style_context(prefer_serif=False, font_size=10.0):
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        x = np.linspace(0.0, 4.0, 50)
        ax.plot(x, np.sin(x), color=INK, lw=1.6)
        style_axes(ax, grid=True, despine=True)
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
        saved = save_paper_figure(fig, out, dpi=150)

    assert saved == out
    _assert_valid_nonblank_png(out, min_width=300, min_height=200)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"alpha_deg": 270.0},
        {"monochrome": True, "show_legend": False},
        {"r_r": 1.0, "r_o": 4.0, "r_a": 10.0, "alpha_deg": 295.0, "dpi": 180},
    ],
)
def test_plot_paper_fig1_variants(tmp_path: Path, kwargs: dict) -> None:
    out = tmp_path / "fig1.png"
    result = plot_paper_fig1(out, **kwargs)
    assert result == out
    _assert_valid_nonblank_png(out, min_width=500, min_height=500)


def test_plot_paper_fig1_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="r_r < r_o < r_a"):
        plot_paper_fig1(tmp_path / "bad_r.png", r_r=0.5, r_o=0.5, r_a=1.0)
    with pytest.raises(ValueError, match="alpha_deg"):
        plot_paper_fig1(tmp_path / "bad_a.png", alpha_deg=360.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"show_legend": False, "dpi": 180},
        {"individuals_duv": [(-0.8, 0.3, 0.1), (1.1, -0.2, -0.3), (0.4, -0.4, 0.2), (-0.2, 0.1, 0.4)]},
    ],
)
def test_plot_paper_fig2_variants(tmp_path: Path, kwargs: dict) -> None:
    out = tmp_path / "fig2.png"
    result = plot_paper_fig2(out, **kwargs)
    assert result == out
    _assert_valid_nonblank_png(out, min_width=500, min_height=500)


def test_plot_paper_fig2_geometry_parallel_to_d_group() -> None:
    d_vec = _fig2_project(np.array([[1.0, 0.0, 0.0]]))[0]
    pts = np.array([[1.4, 0.2, -0.3], [0.5, -0.5, 0.2], [-0.4, -0.1, 0.4], [-1.2, 0.4, 0.0]])
    feet = np.column_stack([np.zeros(len(pts)), pts[:, 1], pts[:, 2]])
    segs = _fig2_project(pts) - _fig2_project(feet)
    # Every 2D projected segment must be strictly parallel to projected d_group
    cross = segs[:, 0] * d_vec[1] - segs[:, 1] * d_vec[0]
    assert np.allclose(cross, 0.0, atol=1e-12)
    # Signed projection ratio must match exact 3D coordinate s
    ratios = (segs @ d_vec) / float(np.dot(d_vec, d_vec))
    assert np.allclose(ratios, pts[:, 0], atol=1e-12)


def test_plot_paper_fig2_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="individuals_duv"):
        plot_paper_fig2(tmp_path / "bad.png", individuals_duv=[])


def test_plot_collective_figure_with_shared_style(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    frames: dict[str, RepresentativeFrame] = {}
    for state in ("swarm", "torus", "dynamic_parallel", "highly_parallel"):
        x = rng.normal(scale=2.0, size=(24, 3))
        u = rng.normal(size=(24, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        hist = np.stack([x - 0.1 * k * u for k in range(10, 0, -1)], axis=0)
        frames[state] = RepresentativeFrame(x=x, u=u, history=hist, step=5000, turnover=0.25)

    out = tmp_path / "collective.png"
    saved = plot_collective_figure(frames, out)
    assert saved == out
    _assert_valid_nonblank_png(out, min_width=800, min_height=500)
