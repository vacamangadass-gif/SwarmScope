# Phase 2 Scientific Reproduction Report: Couzin et al. (2002)

- **Generated (UTC):** 2026-12-04T04:29:00.711845+00:00

## 1. Paper-Specified Rules vs. SwarmScope Implementation Choices

| Aspect | Paper Specification (`couzin02a.pdf`) | SwarmScope Choice (Frozen in Config) |
|---|---|---|
| Motion & zones | Synchronous 6-step update, `N=100`, `r_r=1`, `alpha=270 deg`, `s=3`, `dt=0.1`, `theta=40 deg/s`, `sigma=0.05 rad` | Identical canonical float64 rules; zero-width zones treated as empty sets (`delta_r > 0`) |
| Initial density | Solid sphere with min 1 detected neighbor | Calibrated `sphere_radius = 2.5` frozen in `configs/initialization/couzin2002_sphere.yaml` |
| Angular momentum | Eq. (5) uses `q_i`, text bounds `M in [0, 1]` | Primary `M` uses `q_hat_i`; literal `M_raw` archived alongside |
| Spherical noise | Spherical wrapped Gaussian | Primary `tangent_azimuth_signed_gaussian`; boundary compared against `tangent_2d_gaussian` |
| Fig. 3 grid spacing | Continuous 2D schematic `(delta_r_o, delta_r_a) in [0, 15]^2` | Unit grid `{0..15}^2 x 30` seeds; conditional stats exclude fragmented (`>50% K>1`) replicates |
| Steady-state classifier | Qualitative regime boundaries | Calibrated & frozen in `configs/analysis/classification.yaml` (`M_high=0.60`, `turnover_max=0.065`, `Rg_cv_max=0.006`) |

## 2. Fig. 3 2D Phase Diagram Summary

- **Completed runs:** `7680` (incomplete: `0`)
- **Counts:** non-fragmented=`6323`, fragmented=`1357`, unstable=`1501`
- **Grid cells:** `256` (`16 x 16`); cells with `>50%` split probability (`region e`): `43`; cells with `n_non_frag == 0` (`NaN` conditional stats): `28`.

Digitized `couzin02a.pdf` Fig. 3 regions:
- **Region (a):** Swarm (low P, low M; small delta_r_o, moderate-to-large delta_r_a)
- **Region (b):** Torus (low P, high M; intermediate delta_r_o ~ 1-3, large delta_r_a)
- **Region (c):** Dynamic parallel group (high P, low M; intermediate-to-large delta_r_o)
- **Region (d):** Highly parallel group (P -> 1, low M; large delta_r_o, small-to-moderate delta_r_a)
- **Region (e):** Fragmented (>50% split probability; very small delta_r_a and delta_r_o)

![Unified Couzin et al. (2002) Fig. 3(A–F) reproduction plate](figures/paper/fig3_full_plate.png)

**Unified Fig. 3(A–F) full plate:** PyVista 3D representative states `(A–D)` paired with archived 3D order-parameter surfaces `p_group` `(E)` and `m_group` `(F)`.

![Fig. 3(E–F) 3D surfaces for p_group and m_group](figures/paper/fig3_surfaces_ef.png)

**Fig. 3(E–F) 3D wireframe surfaces:** Conditional `p_group` (E) and `m_group` (F) over `(delta_r_o, delta_r_a) in {0..15}^2`, with `>50%` split cells masked to zero (`region e`).

![Fig. 3 2D phase-diagram heatmaps](figures/fig3/fig3_overview.png)

**Fig. 3 2D heatmaps:** Conditional polarization `P`, angular momentum `M`, split probability, and non-fragmented sample counts across the 256-cell sweep.

### 2.1 Observed SwarmScope Fig. 3 Regions & Transition Ordering

| Dominant Regime | Cells / 256 | `delta_r_o` Range | `delta_r_a` Range | Cond. `P` Mean | Cond. `M` Mean | Cond. `M_raw` Mean | Unstable Runs |
|---|---:|---|---|---:|---:|---:|---:|
| `swarm` | 7 | `[0, 0]` | `[9, 15]` | 0.176 | 0.205 | 1.223 | 34 |
| `torus` | 15 | `[2, 3]` | `[7, 15]` | 0.326 | 0.641 | 3.832 | 84 |
| `dynamic_parallel` | 44 | `[3, 7]` | `[3, 15]` | 0.990 | 0.023 | 0.087 | 32 |
| `highly_parallel` | 135 | `[6, 15]` | `[0, 15]` | 0.999 | 0.057 | 0.026 | 49 |
| `transitional_undetermined` | 7 | `[1, 1]` | `[9, 15]` | 0.209 | 0.390 | 2.450 | 80 |
| `fragmented` | 48 | `[0, 7]` | `[0, 8]` | 0.920 | 0.067 | 0.394 | 1222 |

### 2.2 Unstable Grid Cell Breakdown & Figures

- **Unstable replicates in `>50%` split (`region e`) cells:** `1161` / `1501` total unstable runs.
- **Unstable replicates in `<50%` split cells:** `340` across `55` cells (concentrated along the swarm/torus/fragmentation transition bands).
- **Top unstable non-split cells:** `(1,9)`: 18/30 (transitional_undetermined), `(3,11)`: 14/30 (torus), `(7,0)`: 14/30 (fragmented), `(4,5)`: 13/30 (fragmented), `(5,2)`: 13/30 (fragmented), `(1,10)`: 12/30 (transitional_undetermined), `(3,9)`: 12/30 (torus), `(1,11)`: 11/30 (transitional_undetermined)
- **Fig. 3 figure files:** [fig3_E_surface_P.png](figures/paper/fig3_E_surface_P.png), [fig3_F_surface_M.png](figures/paper/fig3_F_surface_M.png), [fig3_M.png](figures/fig3/fig3_M.png), [fig3_M_raw.png](figures/fig3/fig3_M_raw.png), [fig3_P.png](figures/fig3/fig3_P.png), [fig3_full_plate.png](figures/paper/fig3_full_plate.png), [fig3_n_non_frag.png](figures/fig3/fig3_n_non_frag.png), [fig3_overview.png](figures/fig3/fig3_overview.png), [fig3_split_prob.png](figures/fig3/fig3_split_prob.png), [fig3_surfaces_ef.png](figures/paper/fig3_surfaces_ef.png)

## 3. Fig. 4 Hysteresis & Path Controls

- **Completed paths:** `15` (incomplete: `0`)
- **Signed loop area `P` `int(inc - dec) dr_o` (segment-end):** `0.0078` (SE `0.0256`, 95% CI `[-0.0413, 0.0553]`)
- **Signed loop area `M` `int(inc - dec) dr_o` (segment-end):** `0.0042` (SE `0.0236`, 95% CI `[-0.0442, 0.0444]`)
- **Pre-specified `r_o = 2.00` paired check (segment-end):** `P_dec - P_inc = -0.0107` (CI `[-0.0623, 0.0418]`), `M_inc - M_dec = 0.0426` (CI `[-0.0404, 0.1253]`)
- **500-step steady-tail sensitivity (`steady_tail_steps=500`):** `loop_area_P = 0.0175` `[-0.0137, 0.0448]`, `loop_area_M = 0.0078` `[-0.0314, 0.0408]`, `dP(r_o=2) = -0.0093`, `dM(r_o=2) = 0.0105`
- **Couzin (2002) Fig. 4 reference at `r_o = 2`:** increasing `P ≈ 0.26, M ≈ 0.95`; decreasing `P ≈ 0.92, M ≈ 0.11`.
- **2x Dwell-time (`4,000` steps/segment) loop areas:** `P_signed_mean = -0.0061` `[-0.1241, 0.0771]`, `M_signed_mean = 0.0639` `[-0.0137, 0.1867]`
- **2x Dwell-time loop shrinkage (`|area_base| - |area_2x|`, paired `n=15`):** `Delta |area_P| = -0.0231` `[-0.1300, 0.0643]`, `Delta |area_M| = -0.0571` `[-0.1461, 0.0107]`

![Fig. 4(A–B) paper-forked hysteresis curves on frozen r_o 1.0 to 4.0](figures/paper/fig4_paper_ro4.png)

**Fig. 4(A–B) paper-forked schedule (`r_o ∈ [1.0, 4.0]`):** Monochrome stacked `p_group` (A) and `m_group` (B) curves for increasing vs. decreasing branches under the frozen protocol.

![Fig. 4 path controls: independent restarts and 2x dwell time](figures/fig4_path_controls.png)

**Fig. 4 path controls:** Independent restarts (`15` seeds per `r_o`) and `2x` dwell-time (`4,000` steps/segment) controls separating collective-memory effects from transient relaxation.

### 3.1 Independent-Restart Path Control (`15` seeds × `2,000` steps per `r_o`)

| `r_o` | `P` Mean ± SE | `M` Mean ± SE | `Rg` Mean ± SE |
|---:|---:|---:|---:|
| 1.00 | 0.164 ± 0.013 | 0.188 ± 0.024 | 6.186 ± 0.051 |
| 1.25 | 0.180 ± 0.012 | 0.260 ± 0.027 | 6.114 ± 0.045 |
| 1.50 | 0.177 ± 0.012 | 0.296 ± 0.034 | 6.232 ± 0.084 |
| 1.75 | 0.231 ± 0.013 | 0.314 ± 0.027 | 6.270 ± 0.076 |
| 2.00 | 0.182 ± 0.014 | 0.404 ± 0.020 | 6.219 ± 0.083 |
| 2.25 | 0.208 ± 0.015 | 0.476 ± 0.020 | 6.377 ± 0.143 |
| 2.50 | 0.227 ± 0.021 | 0.560 ± 0.023 | 6.380 ± 0.090 |
| 2.75 | 0.240 ± 0.017 | 0.626 ± 0.028 | 6.441 ± 0.075 |
| 3.00 | 0.203 ± 0.020 | 0.695 ± 0.013 | 6.327 ± 0.069 |
| 3.25 | 0.184 ± 0.016 | 0.742 ± 0.009 | 6.283 ± 0.067 |
| 3.50 | 0.197 ± 0.012 | 0.757 ± 0.007 | 6.242 ± 0.072 |
| 3.75 | 0.240 ± 0.022 | 0.753 ± 0.010 | 6.071 ± 0.093 |
| 4.00 | 0.451 ± 0.090 | 0.564 ± 0.089 | 5.770 ± 0.175 |

## 4. Spherical Noise Sampler Boundary Comparison

- **Completed runs:** `780` (incomplete: `0`)

![Spherical noise sampler boundary comparison](figures/fig_noise_boundary_compare.png)

| `r_o` | `P` (Azimuth) | `P` (2D) | `Delta P` (95% CI) | `M` (Azimuth) | `M` (2D) | `Delta M` (95% CI) | `Delta Split` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.178 | 0.172 | -0.006 [-0.016, +0.004] | 0.200 | 0.186 | -0.013 [-0.035, +0.009] | +0.000 |
| 1.25 | 0.181 | 0.177 | -0.004 [-0.015, +0.009] | 0.229 | 0.221 | -0.008 [-0.032, +0.016] | +0.000 |
| 1.50 | 0.182 | 0.183 | +0.001 [-0.009, +0.011] | 0.260 | 0.251 | -0.010 [-0.036, +0.020] | +0.000 |
| 1.75 | 0.190 | 0.193 | +0.003 [-0.009, +0.016] | 0.300 | 0.301 | +0.001 [-0.032, +0.036] | +0.000 |
| 2.00 | 0.195 | 0.192 | -0.003 [-0.017, +0.011] | 0.381 | 0.395 | +0.013 [-0.020, +0.045] | +0.000 |
| 2.25 | 0.200 | 0.190 | -0.010 [-0.024, +0.004] | 0.460 | 0.476 | +0.016 [-0.008, +0.039] | +0.000 |
| 2.50 | 0.191 | 0.179 | -0.012 [-0.026, +0.002] | 0.567 | 0.580 | +0.013 [-0.016, +0.040] | +0.000 |
| 2.75 | 0.179 | 0.170 | -0.009 [-0.025, +0.006] | 0.661 | 0.683 | +0.021 [-0.001, +0.046] | +0.000 |
| 3.00 | 0.183 | 0.170 | -0.014 [-0.026, -0.001] | 0.719 | 0.712 | -0.007 [-0.022, +0.006] | +0.000 |
| 3.25 | 0.196 | 0.183 | -0.013 [-0.034, +0.008] | 0.738 | 0.745 | +0.007 [-0.004, +0.019] | +0.000 |
| 3.50 | 0.209 | 0.213 | +0.004 [-0.016, +0.023] | 0.760 | 0.758 | -0.001 [-0.010, +0.008] | +0.000 |
| 3.75 | 0.238 | 0.234 | -0.004 [-0.048, +0.053] | 0.761 | 0.749 | -0.013 [-0.067, +0.020] | +0.000 |
| 4.00 | 0.578 | 0.596 | +0.018 [-0.102, +0.138] | 0.464 | 0.438 | -0.026 [-0.147, +0.094] | +0.000 |

## 5. Discrepancy Diagnosis & Open Epistemic Notes (`Fig. 4` Transition Threshold)

- **Observed discrepancy under frozen `[1.00, 4.00]` schedule:** In `couzin02a.pdf` Fig. 4, the increasing branch transitions from torus (`M ≈ 0.95`) to parallel (`P ≈ 0.92`) around `r_o ≈ 2.75–3.25` (`delta_r_o ≈ 1.75–2.25`), so reversing at `r_o = 4.00` produces strong hysteresis at `r_o = 2.00`. Under SwarmScope's frozen baseline rules (`tangent_azimuth_signed_gaussian`, unnormalized `(O+A)/2`, `r_a = 14.0`), independent restarts at `r_o = 4.00` only partially cross (`P = 0.451, M = 0.564`), and paths starting inside the torus basin remain trapped in the torus through `r_o = 4.00`, yielding near-zero loop area over `[1.00, 4.00]`.
- **Archived root-cause verification (`fig4_diagnostic_ro5`, `r_o_max = 5.00`, `5` completed paths):** Extending `r_o_max` to `5.00` crosses the torus-to-parallel bifurcation around `r_o ≈ 4.25–4.50` and persists in the parallel basin down to `r_o ≈ 2.50` on the decreasing branch, recovering strong collective-memory hysteresis: `loop_area_P = -2.094` (95% CI `[-2.385, -1.809]`), `loop_area_M = 1.513` (95% CI `[1.354, 1.671]`).

![Fig. 4(A–B) diagnostic hysteresis loop on r_o 1.0 to 5.0](figures/paper/fig4_paper_ro5.png)

**Diagnostic Fig. 4(A–B) (`r_o ∈ [1.0, 5.0]`):** Full torus-to-parallel bifurcation and collective-memory hysteresis loop recovered once `r_o_max` exceeds `4.5`.

| `r_o` | `P` (Inc) | `P` (Dec) | `M` (Inc) | `M` (Dec) |
|---:|---:|---:|---:|---:|
| 1.00 | 0.154 | 0.150 | 0.231 | 0.260 |
| 1.25 | 0.219 | 0.477 | 0.252 | 0.206 |
| 1.50 | 0.184 | 0.666 | 0.342 | 0.148 |
| 1.75 | 0.184 | 0.687 | 0.312 | 0.177 |
| 2.00 | 0.176 | 0.852 | 0.353 | 0.107 |
| 2.25 | 0.222 | 0.995 | 0.449 | 0.039 |
| 2.50 | 0.196 | 0.996 | 0.534 | 0.031 |
| 2.75 | 0.202 | 0.996 | 0.681 | 0.039 |
| 3.00 | 0.234 | 0.997 | 0.686 | 0.019 |
| 3.25 | 0.196 | 0.997 | 0.724 | 0.027 |
| 3.50 | 0.194 | 0.997 | 0.775 | 0.015 |
| 3.75 | 0.230 | 0.998 | 0.770 | 0.018 |
| 4.00 | 0.252 | 0.998 | 0.753 | 0.015 |
| 4.25 | 0.786 | 0.998 | 0.288 | 0.017 |
| 4.50 | 0.998 | 0.998 | 0.013 | 0.011 |
| 4.75 | 0.998 | 0.998 | 0.009 | 0.008 |
| 5.00 | 0.998 | 0.998 | 0.010 | 0.010 |
