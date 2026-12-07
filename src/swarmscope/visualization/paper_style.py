"""Unified Couzin et al. (2002) publication styling tokens and Matplotlib helpers."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

if matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps", "cairo"}:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

# ---------------------------------------------------------------------------
# Core Couzin-inspired publication palette (monochrome ink + muted accents)
# ---------------------------------------------------------------------------
PAPER_BG = "#ffffff"
INK = "#141c24"
INK_PURE = "#000000"
MUTED = "#4e5d6c"
SUBTLE = "#8a98a6"
GRID_LIGHT = "#d5dde4"
PLANE_GRAY = "#dfe4e9"
PLANE_EDGE = "#a8b4bf"

ACCENT_RUST = "#a64522"
ACCENT_CRIMSON = "#b03a2e"
ACCENT_AMBER = "#b57614"
ACCENT_TEAL = "#1f6f78"
ACCENT_BLUE = "#24527a"
ACCENT_SLATE = "#4b5e71"

# Harmonized behavioural zone tokens (high-contrast even in grayscale)
ZONE_STYLE: dict[str, dict[str, str]] = {
    "zor": {
        "fill": "#e6bfb6",
        "fill_mono": "#c5ccd3",
        "edge": INK_PURE,
        "accent": ACCENT_CRIMSON,
        "hatch": "///",
        "hatch_color": "#7f2d24",
        "hatch_color_mono": "#4b5563",
        "label": "zor — zone of repulsion (full 360°)",
    },
    "zoo": {
        "fill": "#efe6d2",
        "fill_mono": "#e3e7eb",
        "edge": INK_PURE,
        "accent": ACCENT_AMBER,
        "label": "zoo — zone of orientation",
    },
    "zoa": {
        "fill": "#f5fafa",
        "fill_mono": "#ffffff",
        "edge": INK_PURE,
        "accent": ACCENT_TEAL,
        "label": "zoa — zone of attraction",
    },
    "blind": {
        "fill": "#ffffff",
        "wall": "#dce2e8",
        "edge": INK_PURE,
        "muted": "#667482",
        "label": "Blind volume — (360 − α)°",
    },
}

PAPER_PALETTE: dict[str, str] = {
    "bg": PAPER_BG,
    "ink": INK,
    "ink_pure": INK_PURE,
    "muted": MUTED,
    "subtle": SUBTLE,
    "grid": GRID_LIGHT,
    "plane_gray": PLANE_GRAY,
    "plane_edge": PLANE_EDGE,
    "rust": ACCENT_RUST,
    "crimson": ACCENT_CRIMSON,
    "amber": ACCENT_AMBER,
    "teal": ACCENT_TEAL,
    "blue": ACCENT_BLUE,
    "slate": ACCENT_SLATE,
}

_SERIF_PREFERENCE = ("Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif")
_SANS_PREFERENCE = ("Liberation Sans", "Nimbus Sans", "DejaVu Sans")
_CJK_PREFERENCE = ("Noto Sans CJK SC", "Noto Serif CJK SC", "Droid Sans Fallback", "DejaVu Sans")


def available_font_names() -> set[str]:
    """Return the set of installed Matplotlib font family names."""
    return {entry.name for entry in fontManager.ttflist}


def select_paper_font(*, prefer_serif: bool = False, require_cjk: bool = False) -> str:
    """Pick the best available publication font family on the current machine."""
    installed = available_font_names()
    if require_cjk:
        for name in _CJK_PREFERENCE:
            if name in installed:
                return name
        return "DejaVu Sans"

    candidates = _SERIF_PREFERENCE if prefer_serif else _SANS_PREFERENCE
    for name in candidates:
        if name in installed:
            return name
    return "DejaVu Serif" if prefer_serif else "DejaVu Sans"


def paper_rc_params(
    *,
    prefer_serif: bool = False,
    font_size: float = 10.0,
    require_cjk: bool = False,
) -> dict[str, Any]:
    """Build Matplotlib rcParams for crisp publication figures."""
    family = select_paper_font(prefer_serif=prefer_serif, require_cjk=require_cjk)
    return {
        "figure.facecolor": PAPER_BG,
        "axes.facecolor": PAPER_BG,
        "savefig.facecolor": PAPER_BG,
        "savefig.edgecolor": PAPER_BG,
        "font.family": [family, "DejaVu Sans"],
        "font.size": font_size,
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "axes.titlesize": font_size + 1.5,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": font_size - 1.0,
        "ytick.labelsize": font_size - 1.0,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.8,
        "ytick.major.size": 3.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": GRID_LIGHT,
        "grid.linewidth": 0.65,
        "grid.linestyle": ":",
        "legend.frameon": True,
        "legend.facecolor": PAPER_BG,
        "legend.edgecolor": PLANE_EDGE,
        "legend.framealpha": 0.96,
        "legend.fontsize": font_size - 1.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "patch.antialiased": True,
    }


@contextmanager
def paper_style_context(
    *,
    prefer_serif: bool = False,
    font_size: float = 10.0,
    require_cjk: bool = False,
) -> Iterator[None]:
    """Context manager applying unified SwarmScope publication styling."""
    with plt.rc_context(
        paper_rc_params(
            prefer_serif=prefer_serif,
            font_size=font_size,
            require_cjk=require_cjk,
        )
    ):
        yield


def style_axes(
    ax: plt.Axes,
    *,
    grid: bool = False,
    grid_axis: str = "both",
    despine: bool = True,
) -> plt.Axes:
    """Apply crisp publication spines, tick styling, and optional subtle grid."""
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.9)
    ax.tick_params(colors=INK, width=0.85, length=3.8, direction="out")
    if grid:
        ax.grid(True, axis=grid_axis, color=GRID_LIGHT, linestyle=":", linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)
    return ax


def save_paper_figure(
    fig: plt.Figure,
    output_path: Path | str,
    *,
    dpi: int = 300,
    pad_inches: float = 0.08,
    facecolor: str = PAPER_BG,
    close: bool = True,
) -> Path:
    """Save a Matplotlib figure cleanly to disk with tight publication margins."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor=facecolor,
    )
    if close:
        plt.close(fig)
    return out


__all__ = [
    "ACCENT_AMBER",
    "ACCENT_BLUE",
    "ACCENT_CRIMSON",
    "ACCENT_RUST",
    "ACCENT_SLATE",
    "ACCENT_TEAL",
    "GRID_LIGHT",
    "INK",
    "INK_PURE",
    "MUTED",
    "PAPER_BG",
    "PAPER_PALETTE",
    "PLANE_EDGE",
    "PLANE_GRAY",
    "SUBTLE",
    "ZONE_STYLE",
    "available_font_names",
    "paper_rc_params",
    "paper_style_context",
    "save_paper_figure",
    "select_paper_font",
    "style_axes",
]
