# Phase 1 Verification Report: Four Collective States

- **Generated (UTC):** 2026-12-04T04:26:13.584914+00:00
- **Coarse sweep completed runs:** `245` (incomplete: `0`)
- **Formal sweep completed runs:** `175` (incomplete: `0`)

## Model Geometry & Paper-Forked Schematics (Couzin et al., 2002)

![Couzin et al. (2002) Fig. 1 behavioural zones schematic](figures/paper/fig1_behavioural_zones.png)

**Couzin et al. (2002), Fig. 1 fork:** Spherical behavioural zones centred on an individual (`zor` repulsion inner sphere, `zoo` orientation shell, `zoa` attraction shell) with rear blind volume cone `(360 - α)°` and perceptual field `α°`.

![Live 3D behavioural zones around a focal archived agent](figures/paper/fig1_3d_zones_live.png)

**Live 3D perception zones (PyVista):** Archived simulation frame centred on a focal individual, colour-coding neighbours by actual occupied zone (`ZOR`, `ZOO`, `ZOA`, `Blind/Outside`) alongside zone arcs and rear blind-cone meridians.

![Couzin et al. (2002) Fig. 2 front-to-back spatial ranking schematic](figures/paper/fig2_front_ranking.png)

**Couzin et al. (2002), Fig. 2 fork:** Measuring front-to-back spatial order of individuals 1–4 relative to group centroid `c_group` and direction `d_group` across the perpendicular mid-plane.

## Four Archived Collective States (Couzin et al., 2002, Fig. 3A–D)

![Four archived group states rendered in PyVista](figures/phase1/phase1_collective_states.png)

The PyVista views follow Couzin et al. (2002), Fig. 3A–D. Each outlined arrow follows an individual's heading in the final archived frame, canonically oriented by rigid SO(3) rotation (preserving all distances, angles, P, M, and Rg). Run IDs are listed in Section 6.

![Perception diagram, orthographic trajectories, and order parameters](figures/phase1/phase1_perception_and_motion.png)

**Perception & orthographic motion overview:** Local perception diagram alongside shared-scale trajectories and order parameters (`P` and `M` at the final frame; turnover is the steady-window mean).

## 1. Initialization Density Pilot Summary

- **Recommended solid-sphere radius:** `2.5` (frozen in `configs/initialization/couzin2002_sphere.yaml`)

| Candidate Radius | Density | Trials | Init Failed | Mean Rejections | Mean K0 (valid) |
|---:|---:|---:|---:|---:|---:|
| 2.50 | 1.528 | 12 | 0 | 0.92 | 1.00 |
| 3.00 | 0.884 | 12 | 1 | 138.33 | 1.82 |
| 5.00 | 0.191 | 12 | 3 | 250.00 | 1.00 |

## 2. Coarse Sweep & Candidate Selection Reconciliation

- **Pre-calibration coarse labels auto-select (`select_phase1_candidates`):** `{"swarm": [0.0, 12.0], "torus": [2.0, 12.0], "dynamic_parallel": [2.0, 15.0], "highly_parallel": [4.0, 8.0], "fragmented": [0.0, 1.0]}`
- **Calibrated `classification.yaml` re-evaluation auto-select:** `{"swarm": [0.0, 12.0], "torus": [2.0, 12.0], "dynamic_parallel": [4.0, 8.0], "highly_parallel": [8.0, 2.0], "fragmented": [0.0, 1.0]}`
- **Frozen `configs/experiment/phase1_formal.yaml` candidates:** `{"swarm": [0.0, 12.0], "torus": [2.0, 12.0], "dynamic_parallel": [4.0, 12.0], "highly_parallel": [12.0, 2.0], "fragmented": [0.0, 0.0]}` (selected `[4.0, 12.0]` over `[4.0, 8.0]` for stronger dynamic-parallel `Rg` CV, `[12.0, 2.0]` deeper in the highly-parallel interior, and `[0.0, 0.0]` as the canonical split control).

| Coarse State (Calibrated Thresholds) | Count / 245 | Proportion | 95% Wilson CI |
|---|---:|---:|---:|
| `swarm` | 12 | 0.049 | [0.028, 0.084] |
| `torus` | 11 | 0.045 | [0.025, 0.079] |
| `dynamic_parallel` | 25 | 0.102 | [0.070, 0.146] |
| `highly_parallel` | 98 | 0.400 | [0.341, 0.462] |
| `transitional_undetermined` | 9 | 0.037 | [0.019, 0.068] |
| `fragmented` | 90 | 0.367 | [0.309, 0.429] |

## 3. Formal Verification Summary (30 Independent Seeds per Point)

| Candidate | `(dro, dra)` | `n` | Dominant State | Target State Prop [95% Wilson CI] | Unstable | P Mean ± SE | M Mean ± SE | Turnover | Rg CV |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `dynamic_parallel` | `(4.0, 12.0)` | 30 | `dynamic_parallel` | 1.000 [0.886, 1.000] | 0/30 | 0.998 ± 0.000 | 0.011 ± 0.000 | 0.083 | 0.0140 |
| `fragmented` | `(0.0, 0.0)` | 30 | `fragmented` | 1.000 [0.886, 1.000] | 22/30 | 0.088 ± 0.005 | 0.065 ± 0.004 | 0.065 | 0.0417 |
| `highly_parallel` | `(12.0, 2.0)` | 30 | `highly_parallel` | 1.000 [0.886, 1.000] | 0/30 | 0.999 ± 0.000 | 0.041 ± 0.004 | 0.041 | 0.0013 |
| `swarm` | `(0.0, 12.0)` | 30 | `swarm` | 0.967 [0.833, 0.994] | 3/30 | 0.172 ± 0.003 | 0.199 ± 0.010 | 0.847 | 0.0372 |
| `torus` | `(2.0, 12.0)` | 30 | `torus` | 1.000 [0.886, 1.000] | 3/30 | 0.184 ± 0.007 | 0.706 ± 0.004 | 0.830 | 0.0515 |

### 3.1 Extended-Duration Stationarity Check (`10,000` steps)

| Candidate | `n` | Stable | Fragmented | P Mean | M Mean | Turnover | Rg CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_parallel` | 5 | 5/5 | 0/5 | 0.998 | 0.013 | 0.078 | 0.0113 |
| `fragmented` | 5 | 5/5 | 5/5 | 0.098 | 0.082 | 0.045 | 0.0164 |
| `highly_parallel` | 5 | 5/5 | 0/5 | 0.999 | 0.040 | 0.041 | 0.0015 |
| `swarm` | 5 | 4/5 | 0/5 | 0.183 | 0.236 | 0.847 | 0.0381 |
| `torus` | 5 | 5/5 | 0/5 | 0.175 | 0.710 | 0.829 | 0.0512 |

### 3.2 Initial-Density Sensitivity Check (`R_init in {2.0, 3.0}`, 10 seeds/point)

| `R_init` | Candidate | `n` | Dominant State (Match) | P Mean | M Mean | Turnover | Rg CV |
|---|---|---:|---|---:|---:|---:|---:|
| `R_init = 2.0` | `dynamic_parallel` | 10 | `dynamic_parallel` (10/10) | 0.998 | 0.012 | 0.083 | 0.0150 |
| `R_init = 2.0` | `highly_parallel` | 10 | `highly_parallel` (10/10) | 0.999 | 0.043 | 0.040 | 0.0015 |
| `R_init = 2.0` | `swarm` | 10 | `swarm` (10/10) | 0.174 | 0.184 | 0.850 | 0.0397 |
| `R_init = 2.0` | `torus` | 10 | `torus` (10/10) | 0.199 | 0.706 | 0.831 | 0.0498 |
| `R_init = 3.0` | `dynamic_parallel` | 10 | `dynamic_parallel` (10/10) | 0.998 | 0.011 | 0.083 | 0.0143 |
| `R_init = 3.0` | `highly_parallel` | 10 | `highly_parallel` (10/10) | 0.999 | 0.037 | 0.042 | 0.0013 |
| `R_init = 3.0` | `swarm` | 10 | `swarm` (10/10) | 0.176 | 0.175 | 0.848 | 0.0382 |
| `R_init = 3.0` | `torus` | 10 | `torus` (10/10) | 0.204 | 0.702 | 0.834 | 0.0473 |

## 4. Torus Radial Density Evidence

- **Frames analyzed:** `30` (30 formal 5,000-step torus replicates)
- **Core emptiness fraction** `P(r_perp < 0.5 r_r)`: `0.0017`
- **Radial quantiles (`Q05 / Q25 / median / Q75`):** `1.802 / 3.865 / 5.418 / 7.142`

![Torus radial density distribution](figures/phase1/phase1_torus_radial_density.png)

## 5. Parallel-State Internal Rearrangement Comparison

| Regime | `n` | P Mean | Turnover Mean ± SE | Rg CV Mean ± SE | Heading Drift |
|---|---:|---:|---:|---:|---:|
| `dynamic_parallel` | 30 | 0.998 | 0.0833 ± 0.0014 | 0.0140 ± 0.0008 | 0.0386 |
| `highly_parallel` | 30 | 0.999 | 0.0407 ± 0.0007 | 0.0013 ± 0.0001 | 0.0373 |

![Dynamic vs. highly parallel rearrangement comparison](figures/phase1/phase1_parallel_comparison.png)

## 6. Representative Full Trajectories & 3D Replays

| Regime | `run_id` | Full Trajectory | 3D Snapshot | Time Series |
|---|---|---|---|---|
| `swarm` | `rep_swarm_s13` | `True` | [rep_swarm_3d.png](figures/phase1/rep_swarm_3d.png) | [rep_swarm_timeseries.png](figures/phase1/rep_swarm_timeseries.png) |
| `torus` | `rep_torus_s6` | `True` | [rep_torus_3d.png](figures/phase1/rep_torus_3d.png) | [rep_torus_timeseries.png](figures/phase1/rep_torus_timeseries.png) |
| `dynamic_parallel` | `rep_dynamic_parallel_s13` | `True` | [rep_dynamic_parallel_3d.png](figures/phase1/rep_dynamic_parallel_3d.png) | [rep_dynamic_parallel_timeseries.png](figures/phase1/rep_dynamic_parallel_timeseries.png) |
| `highly_parallel` | `rep_highly_parallel_s5` | `True` | [rep_highly_parallel_3d.png](figures/phase1/rep_highly_parallel_3d.png) | [rep_highly_parallel_timeseries.png](figures/phase1/rep_highly_parallel_timeseries.png) |
| `fragmented` | `rep_fragmented_s26` | `True` | [rep_fragmented_3d.png](figures/phase1/rep_fragmented_3d.png) | [rep_fragmented_timeseries.png](figures/phase1/rep_fragmented_timeseries.png) |
| `off_class_diagnostic` | `rep_offclass_swarm_s14` | `True` | [rep_off_class_3d.png](figures/phase1/rep_off_class_3d.png) | [rep_off_class_timeseries.png](figures/phase1/rep_off_class_timeseries.png) |
