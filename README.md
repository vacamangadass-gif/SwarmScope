# SwarmScope

SwarmScope is a 3D collective-motion simulation, verification, and scientific reproduction framework implementing the unbounded 3D Couzin et al. (2002) baseline model with dual float64 NumPy and JAX backends, Hydra configuration validation, reproducible RNG streams, atomic checkpointing, and headless Matplotlib + PyVista/VTK publication visualization.

## Environment Setup

```bash
uv sync --locked
uv run pytest
```

For CPU-only JAX execution:

```bash
JAX_PLATFORMS=cpu uv run pytest
```

If ROS is sourced in your shell (`PYTHONPATH` pointing to `/opt/ros/...`), run pytest without external plugin autoloading to avoid ROS `pytest11` plugin conflicts:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
# or: PYTHONPATH="" uv run pytest
```

## CLI Commands

```bash
# Single run / pilot
uv run swarmscope run experiment=fig3_pilot backend=numpy

# Parameter sweeps & comparisons
uv run swarmscope sweep experiment=phase1_coarse backend=jax
uv run swarmscope sweep experiment=fig3_grid backend=jax
uv run swarmscope sweep experiment=fig4_hysteresis backend=jax
uv run swarmscope compare experiment=noise_boundary_compare backend=jax

# Regenerate Markdown reports & paper-forked figures from archived outputs/
uv run swarmscope report experiment=phase1_formal
uv run swarmscope report experiment=phase2
uv run swarmscope report experiment=fig3_grid
uv run swarmscope report experiment=fig4_hysteresis

# Headless 3D replay of an archived run
uv run swarmscope replay "run_id=<RUN_ID>"
```

## Couzin et al. (2002) Paper-Forked Figure Gallery & Reports

SwarmScope reproduces and forks the visual language of Couzin et al. (2002) (*J. Theor. Biol.* 218, 1–11) directly from archived simulation runs in `outputs/`, embedding every figure inline inside the generated Markdown reports:

| Paper Reference | SwarmScope Figure | Embedded Report | Description |
|---|---|---|---|
| **Fig. 1** (p. 3) | `reports/figures/paper/fig1_behavioural_zones.png` | `reports/phase1_report.md` | 3D behavioural zones (`zor`, `zoo`, `zoa`), rear blind cone `(360 - α)°`, and perceptual field `α°` |
| **Fig. 1 (Live 3D)** | `reports/figures/paper/fig1_3d_zones_live.png` | `reports/phase1_report.md` | Live PyVista 3D snapshot around a focal archived agent with neighbours coloured by `ZOR / ZOO / ZOA / Blind` |
| **Fig. 2** (p. 5) | `reports/figures/paper/fig2_front_ranking.png` | `reports/phase1_report.md` | Front-to-back individual spatial ranking relative to `c_group`, `d_group`, and the perpendicular plane |
| **Fig. 3(A–D)** (p. 6) | `reports/figures/phase1/phase1_collective_states.png` | `reports/phase1_report.md` | 4-panel PyVista 3D renderings of archived Swarm, Torus, Dynamic parallel, and Highly parallel states |
| **Perception & Motion** | `reports/figures/phase1/phase1_perception_and_motion.png` | `reports/phase1_report.md` | Local perception schematic paired with shared-scale orthographic trajectories and order parameters |
| **Fig. 3(A–F) Plate** (p. 6) | `reports/figures/paper/fig3_full_plate.png` | `reports/phase2_reproduction_report.md` | Unified publication plate combining PyVista Fig. 3(A–D) snapshots with 3D order-parameter surfaces (E–F) |
| **Fig. 3(E–F) Surfaces** (p. 6) | `reports/figures/paper/fig3_surfaces_ef.png` | `reports/phase2_reproduction_report.md` | 3D isometric surfaces of conditional `p_group` (E) and `m_group` (F) with `>50%` split cells masked to zero (`e`) |
| **Fig. 3 Heatmaps** | `reports/figures/fig3/fig3_overview.png` | `reports/phase2_reproduction_report.md` | 2D phase-diagram heatmaps (`P`, `M`, split probability, non-fragmented counts) over `{0..15}²` |
| **Fig. 4(A–B) Frozen** (p. 7) | `reports/figures/paper/fig4_paper_ro4.png` | `reports/phase2_reproduction_report.md` | Monochrome stacked `p_group` / `m_group` hysteresis curves on frozen `r_o ∈ [1.0, 4.0]` |
| **Fig. 4(A–B) Diagnostic** (p. 7) | `reports/figures/paper/fig4_paper_ro5.png` | `reports/phase2_reproduction_report.md` | Diagnostic `r_o ∈ [1.0, 5.0]` curves recovering the full torus-to-parallel hysteresis loop |
| **Fig. 4 Path Controls** | `reports/figures/fig4_path_controls.png` | `reports/phase2_reproduction_report.md` | Independent restarts (`15` seeds/`r_o`) and `2x` dwell-time (`4,000` steps/segment) controls |
| **Noise Boundary Compare** | `reports/figures/fig_noise_boundary_compare.png` | `reports/phase2_reproduction_report.md` | Paired comparison of `tangent_azimuth_signed_gaussian` vs. `tangent_2d_gaussian` across `r_o ∈ [1, 4]` |

## Repository Structure

- `configs/`: Hydra configuration groups (`model`, `initialization`, `experiment`, `backend`, `analysis`, `output`)
- `src/swarmscope/core/`: State containers, independent RNG streams, sphere initialization, NumPy integrator, JAX backend
- `src/swarmscope/behavior/`: Couzin (2002) pairwise geometry, perception, spherical noise samplers, turning clamp
- `src/swarmscope/dynamics/`: Per-step parameter dynamics interface (`DynamicsModel`, `FixedParamsDynamics`)
- `src/swarmscope/metrics/`: Order parameters, spatial/radial density, connectivity, turnover, state classification
- `src/swarmscope/experiments/`: Manifests, storage policies, atomic checkpoints, benchmarks, sweep/hysteresis runners, and modular report builders:
  - `report_helpers.py`: Shared atomic JSON/text writers, archived trajectory/segment loaders, relative Markdown path helpers, and Couzin (2002) reference tables
  - `report_phase1.py`: Phase 1 coarse/formal reconciliation, representative replay rendering, and paper schematic wiring
  - `report_phase2.py`: Phase 2 Fig. 3 grid, Fig. 4 hysteresis & path controls, diagnostic `r_o <= 5` hysteresis, and noise boundary comparison builders
  - `reports.py`: Backwards-compatible report facade and CLI `generate_report` dispatcher
- `src/swarmscope/visualization/`: Headless publication Matplotlib & PyVista/VTK rendering:
  - `paper_style.py`: Unified monochrome/muted-accent publication styling tokens and atomic figure saving
  - `paper_schematics.py`: Couzin (2002) Fig. 1 behavioural zones and Fig. 2 front-ranking schematics
  - `paper_fig3_fig4.py`: Couzin (2002) Fig. 3(E–F) 3D wireframe surfaces, unified Fig. 3(A–F) plate compositor, Fig. 4(A–B) stacked monochrome curves, and path controls panel
  - `collective_figure.py`: Local perception diagram and shared-scale orthographic collective motion overview
  - `plots.py`: Time series, torus radial density, parallel rearrangement, Fig. 3 heatmaps, Fig. 4 hysteresis, and noise comparison plots
  - `pyvista_viewer.py` & `replay.py`: Headless VTK/PyVista 3D snapshots, live perception-zone views, canonical Fig. 3(A–D) plates, and run replays
- `tests/`: Automated unit, geometry, symmetry, consistency, checkpoint, visualization, report refactor, and CLI tests
- web/:Web interaction unit

## Scientific & Implementation Note

Where Couzin et al. (2002) leaves implementation details unspecified (e.g., initial solid-sphere radius, spherical wrapped Gaussian sampling algorithm, normalized vs. unnormalized angular momentum, steady-state classification thresholds, and phase-diagram grid spacing), SwarmScope documents each design choice explicitly in configuration and reports rather than claiming exact source-code equivalence with the original 2002 implementation.
