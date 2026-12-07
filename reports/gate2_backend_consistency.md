# Gate 2: NumPy vs. JAX `float64` Backend Consistency Report

- **Generated (UTC):** 2026-12-03T15:48:46.624302+00:00
- **JAX version:** `0.12.1` (x64 enabled: `True`)
- **NumPy version:** `2.5.5`
- **JAX device:** `cuda:0`
- **Tolerance:** `1.0e-10`
- **Overall max absolute error:** `4.441e-16`
- **Result:** `PASS`

## 1. Single-Step Deterministic Consistency (Shared Initial State & Injected Noise)

| Sampler | `delta_r_o` | `delta_r_a` | Mask Mismatches | Max `|err|` (`d_desired/d_noisy/u/x/metrics`) | Status |
|---|---:|---:|---:|---:|---|
| `tangent_azimuth_signed_gaussian` | 0.0 | 0.0 | 0 | `2.220e-16` | PASS |
| `tangent_azimuth_signed_gaussian` | 2.0 | 11.0 | 0 | `3.331e-16` | PASS |
| `tangent_azimuth_signed_gaussian` | 8.0 | 7.0 | 0 | `4.441e-16` | PASS |
| `tangent_azimuth_signed_gaussian` | 12.0 | 3.0 | 0 | `2.220e-16` | PASS |
| `tangent_2d_gaussian` | 0.0 | 0.0 | 0 | `2.776e-16` | PASS |
| `tangent_2d_gaussian` | 2.0 | 11.0 | 0 | `3.331e-16` | PASS |
| `tangent_2d_gaussian` | 8.0 | 7.0 | 0 | `2.220e-16` | PASS |
| `tangent_2d_gaussian` | 12.0 | 3.0 | 0 | `2.220e-16` | PASS |

## 2. Multi-Seed Statistical Check (10 seeds x 100 steps, `(delta_r_o=2, delta_r_a=11)`)

| Metric | NumPy Mean ± SE | JAX Mean ± SE | `|Mean Diff|` |
|---|---:|---:|---:|
| `P` | 0.2034 ± 0.0242 | 0.2000 ± 0.0258 | 0.0034 |
| `M` | 0.0721 ± 0.0139 | 0.0796 ± 0.0119 | 0.0075 |
| `Rg` | 3.6594 ± 0.1278 | 3.6894 ± 0.1048 | 0.0301 |
| `K` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 |
| `L` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 |
