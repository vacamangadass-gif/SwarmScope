"""Headless Matplotlib plotting, paper schematics, PyVista 3D rendering, and trajectory replay."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from swarmscope.visualization.plots import (
    plot_fig3_heatmaps,
    plot_fig4_hysteresis,
    plot_noise_boundary_compare,
    plot_parallel_comparison,
    plot_time_series,
    plot_torus_radial_density,
)
from swarmscope.visualization.pyvista_viewer import (
    ZONE_COLORS,
    align_frame_canonically,
    classify_focal_zones,
    compute_canonical_rotation,
    render_collective_plate,
    render_perception_zones_showcase,
    render_swarm_snapshot,
    select_showcase_focal_agent,
)
from swarmscope.visualization.replay import replay_run

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "RepresentativeFrame": ("swarmscope.visualization.collective_figure", "RepresentativeFrame"),
    "STATE_TITLES": ("swarmscope.visualization.collective_figure", "STATE_TITLES"),
    "plot_collective_figure": ("swarmscope.visualization.collective_figure", "plot_collective_figure"),
    "PAPER_PALETTE": ("swarmscope.visualization.paper_style", "PAPER_PALETTE"),
    "ZONE_STYLE": ("swarmscope.visualization.paper_style", "ZONE_STYLE"),
    "paper_rc_params": ("swarmscope.visualization.paper_style", "paper_rc_params"),
    "paper_style_context": ("swarmscope.visualization.paper_style", "paper_style_context"),
    "save_paper_figure": ("swarmscope.visualization.paper_style", "save_paper_figure"),
    "style_axes": ("swarmscope.visualization.paper_style", "style_axes"),
    "plot_paper_fig1": ("swarmscope.visualization.paper_schematics", "plot_paper_fig1"),
    "plot_paper_fig2": ("swarmscope.visualization.paper_schematics", "plot_paper_fig2"),
    "plot_fig3_surfaces": ("swarmscope.visualization.paper_fig3_fig4", "plot_fig3_surfaces"),
    "plot_fig4_paper": ("swarmscope.visualization.paper_fig3_fig4", "plot_fig4_paper"),
    "plot_fig4_controls_panel": ("swarmscope.visualization.paper_fig3_fig4", "plot_fig4_controls_panel"),
    "compose_fig3_full_plate": ("swarmscope.visualization.paper_fig3_fig4", "compose_fig3_full_plate"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = [
    "PAPER_PALETTE",
    "RepresentativeFrame",
    "STATE_TITLES",
    "ZONE_COLORS",
    "ZONE_STYLE",
    "align_frame_canonically",
    "classify_focal_zones",
    "compose_fig3_full_plate",
    "compute_canonical_rotation",
    "paper_rc_params",
    "paper_style_context",
    "plot_collective_figure",
    "plot_fig3_heatmaps",
    "plot_fig3_surfaces",
    "plot_fig4_controls_panel",
    "plot_fig4_hysteresis",
    "plot_fig4_paper",
    "plot_noise_boundary_compare",
    "plot_paper_fig1",
    "plot_paper_fig2",
    "plot_parallel_comparison",
    "plot_time_series",
    "plot_torus_radial_density",
    "render_collective_plate",
    "render_perception_zones_showcase",
    "render_swarm_snapshot",
    "replay_run",
    "save_paper_figure",
    "select_showcase_focal_agent",
    "style_axes",
]
