# Gate 4: Hardware Runtime, Memory, Compilation & Disk I/O Benchmark Report

- **Generated (UTC):** 2026-12-03T15:49:22.722806+00:00
- **Host:** `host` (`x86_64`, CPU `x86_64`)
- **JAX:** `0.12.1` on `cuda:0` (`float64`)
- **NumPy:** `2.5.5` (`float64`)
- **Peak Host RSS:** `1740.1 MiB`
- **GPU VRAM (peak / limit):** `180.1 MiB / 7696.0 MiB`

## 1. Simulation Throughput (`N=100`, `500` steps/run)

- **NumPy reference (`batch=1`):** `823.9 swarm-steps/s` (0.607 s)

| Backend & Batch | Cold+Run (s) | Est. JIT Compile (s) | Warm Run (s) | Throughput (swarm-steps/s) | Speedup vs NumPy | Extrap. Fig. 3 (`38.4M` steps) |
|---|---:|---:|---:|---:|---:|---:|
| JAX `batch=1` | 4.159 | 4.040 | 0.118 | 4,230.8 | 5.1x | 2.52 h (151.3 min) |
| JAX `batch=16` | 4.307 | 3.767 | 0.540 | 14,815.3 | 18.0x | 0.72 h (43.2 min) |
| JAX `batch=30` | 4.653 | 3.751 | 0.901 | 16,640.7 | 20.2x | 0.64 h (38.5 min) |
| JAX `batch=64` | 5.626 | 3.856 | 1.770 | 18,076.8 | 21.9x | 0.59 h (35.4 min) |

## 2. Storage Footprint & Write Speed (`N=100`, `5,000` steps)

| Storage Policy | Per-Run Size | Write Time (s) | Write Speed (MiB/s) | Extrap. 7,680 Runs |
|---|---:|---:|---:|---:|
| `representative_full` | 22.688 MiB | 0.703 | 32.3 | 170.16 GiB |
| `sweep_compact` | 0.580 MiB | 0.039 | 14.7 | 4.35 GiB |

## 3. Recommended Phase 2 Configuration

- **Recommended `vmap_batch_size`:** `30` (throughput `16,640.7 swarm-steps/s`, extrapolated Fig. 3 wall-time ~`38.5 min`).
- **Peak throughput `vmap_batch_size`:** `64` (`18,076.8 swarm-steps/s`, ~`35.4 min`).
- **Mandatory Fig. 3 storage policy:** `sweep_compact` (`4.35 GiB` vs `170.16 GiB` for `representative_full`).
