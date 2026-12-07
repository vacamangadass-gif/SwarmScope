"""Gate 2 (NumPy vs JAX float64 consistency) and Gate 4 (hardware/I/O) benchmarks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time
from typing import Any

import jax
import numpy as np
from omegaconf import OmegaConf

from swarmscope.config import ResolvedConfig, validate_and_resolve_config
from swarmscope.core.init import initialize_swarm
from swarmscope.core.integrator import rollout_numpy
from swarmscope.core.jax_backend import (
    resolve_jax_device,
    run_batch_jax,
    run_trajectory_jax,
    step_couzin2002_jax,
    step_metrics_jax,
)
from swarmscope.core.rng import SwarmRNG
from swarmscope.core.state import StepParams, SwarmState
from swarmscope.behavior.couzin2002 import step_couzin2002
from swarmscope.behavior.noise import sample_noise_params
from swarmscope.experiments.manifest import ManifestBuilder, compute_run_key, find_project_root
from swarmscope.experiments.storage import StorageManager, default_snapshot_steps
from swarmscope.metrics.evaluator import evaluate_frame


def _atomic_write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_baseline_config(
    *,
    delta_r_o: float = 2.0,
    delta_r_a: float = 11.0,
    noise_sampler: str = "tangent_azimuth_signed_gaussian",
    steps: int = 100,
    master_seed: int = 42,
    backend_name: str = "numpy",
    storage_policy: str = "sweep_compact",
    sphere_radius: float = 2.5,
) -> ResolvedConfig:
    root = find_project_root()
    model_cfg = OmegaConf.load(root / "configs" / "model" / "couzin2002.yaml")
    init_cfg = OmegaConf.load(root / "configs" / "initialization" / "couzin2002_sphere.yaml")
    backend_cfg = OmegaConf.load(root / "configs" / "backend" / f"{backend_name}.yaml")
    analysis_cfg = OmegaConf.load(root / "configs" / "analysis" / "default.yaml")
    output_cfg = OmegaConf.load(root / "configs" / "output" / (
        "representative.yaml" if storage_policy == "representative_full" else "sweep_compact.yaml"
    ))

    raw = {
        "model": OmegaConf.to_container(model_cfg, resolve=True),
        "initialization": OmegaConf.to_container(init_cfg, resolve=True),
        "backend": OmegaConf.to_container(backend_cfg, resolve=True),
        "analysis": OmegaConf.to_container(analysis_cfg, resolve=True),
        "output": OmegaConf.to_container(output_cfg, resolve=True),
        "experiment": {
            "name": "benchmark",
            "kind": "benchmark",
            "num_seeds": 1,
            "steps": int(steps),
        },
        "run_id": None,
        "pair_id": None,
        "master_seed": int(master_seed),
        "output_dir": "outputs",
    }
    raw["model"]["delta_r_o"] = float(delta_r_o)
    raw["model"]["delta_r_a"] = float(delta_r_a)
    raw["model"]["noise_sampler"] = str(noise_sampler)
    raw["initialization"]["sphere_radius"] = float(sphere_radius)
    return validate_and_resolve_config(raw)


def run_gate2_consistency(
    output_report_path: Path | str = "reports/gate2_backend_consistency.md",
    seed: int = 42,
    tol: float = 1.0e-10,
) -> dict[str, Any]:
    """Run Gate 2 NumPy vs JAX float64 1-step exactness + 100-step multi-seed check."""
    regimes = [(0.0, 0.0), (2.0, 11.0), (8.0, 7.0), (12.0, 3.0)]
    samplers = ["tangent_azimuth_signed_gaussian", "tangent_2d_gaussian"]

    case_results: list[dict[str, Any]] = []
    global_max_err = 0.0
    all_passed = True

    for case_idx, sampler in enumerate(samplers):
        for reg_idx, (dro, dra) in enumerate(regimes):
            case_seed = int(seed) + case_idx * 100 + reg_idx
            cfg = _load_baseline_config(
                delta_r_o=dro,
                delta_r_a=dra,
                noise_sampler=sampler,
                steps=10,
                master_seed=case_seed,
            )
            rng = SwarmRNG(case_seed)
            init_state, init_info = initialize_swarm(cfg.model, cfg.initialization, rng.init_rng)
            params = StepParams.from_model_config(cfg.model)
            noise_a, noise_b = sample_noise_params(
                cfg.model.N, params.sigma_rad, sampler, rng.noise_rng
            )
            noise_samples = (noise_a, noise_b)

            np_next, np_diag = step_couzin2002(
                init_state,
                cfg.model,
                noise_samples=noise_samples,
                return_diagnostics=True,
            )
            np_scalars, _ = evaluate_frame(
                np_next, cfg.model, diag_radius=cfg.analysis.diagnostic_radius
            )

            jx_x, jx_u, jx_diag = step_couzin2002_jax(
                init_state.x,
                init_state.u,
                r_r=params.r_r,
                r_o=params.r_o,
                r_a=params.r_a,
                delta_r_o=params.delta_r_o,
                delta_r_a=params.delta_r_a,
                alpha_rad=params.alpha_rad,
                speed=params.speed,
                theta_rad_per_s=params.theta_rad_per_s,
                sigma_rad=params.sigma_rad,
                dt=cfg.model.dt,
                noise_sampler=sampler,
                noise_samples=noise_samples,
                return_diagnostics=True,
            )
            jx_metrics = step_metrics_jax(
                jx_x,
                jx_u,
                params.r_r,
                params.r_o,
                params.r_a,
                params.alpha_rad,
                params.delta_r_o,
                params.delta_r_a,
                cfg.analysis.diagnostic_radius,
            )
            jx_names = ("P", "M", "M_raw", "Rg", "rho_diag_mean", "k_vis_mean", "K", "L")
            jx_scalars = {name: float(val) for name, val in zip(jx_names, jx_metrics)}

            mask_mismatches = {
                "M_r": int(np.sum(np_diag.M_r != np.asarray(jx_diag["M_r"]))),
                "M_o": int(np.sum(np_diag.M_o != np.asarray(jx_diag["M_o"]))),
                "M_a": int(np.sum(np_diag.M_a != np.asarray(jx_diag["M_a"]))),
                "visible_mask": int(
                    np.sum(np_diag.visible_mask != np.asarray(jx_diag["visible_mask"]))
                ),
                "K": int(int(np_scalars["K"]) != int(round(jx_scalars["K"]))),
            }
            errs = {
                "d_desired": float(
                    np.max(np.abs(np_diag.d_desired - np.asarray(jx_diag["d_desired"])))
                ),
                "d_noisy": float(
                    np.max(np.abs(np_diag.d_noisy - np.asarray(jx_diag["d_noisy"])))
                ),
                "u_next": float(np.max(np.abs(np_next.u - np.asarray(jx_u)))),
                "x_next": float(np.max(np.abs(np_next.x - np.asarray(jx_x)))),
                "P": abs(float(np_scalars["P"]) - jx_scalars["P"]),
                "M": abs(float(np_scalars["M"]) - jx_scalars["M"]),
                "M_raw": abs(float(np_scalars["M_raw"]) - jx_scalars["M_raw"]),
                "Rg": abs(float(np_scalars["Rg"]) - jx_scalars["Rg"]),
                "rho_diag_mean": abs(
                    float(np_scalars["rho_diag_mean"]) - jx_scalars["rho_diag_mean"]
                ),
                "k_vis_mean": abs(
                    float(np_scalars["k_vis_mean"]) - jx_scalars["k_vis_mean"]
                ),
                "L": abs(float(np_scalars["L"]) - jx_scalars["L"]),
            }
            case_max_err = max(errs.values())
            total_mask_mismatches = sum(mask_mismatches.values())
            passed = (case_max_err < tol) and (total_mask_mismatches == 0)
            global_max_err = max(global_max_err, case_max_err)
            all_passed = all_passed and passed

            case_results.append(
                {
                    "sampler": sampler,
                    "delta_r_o": dro,
                    "delta_r_a": dra,
                    "K0": init_info.K0,
                    "max_abs_err": case_max_err,
                    "mask_mismatches": total_mask_mismatches,
                    "errs": errs,
                    "passed": passed,
                }
            )

    # Multi-seed 100-step statistical equivalence check
    stat_seeds = [int(seed) + 1000 + i for i in range(10)]
    stat_steps = 100
    cfg_stat = _load_baseline_config(delta_r_o=2.0, delta_r_a=11.0, steps=stat_steps)
    np_vals: dict[str, list[float]] = {k: [] for k in ("P", "M", "Rg", "K", "L")}
    jx_vals: dict[str, list[float]] = {k: [] for k in ("P", "M", "Rg", "K", "L")}

    init_states_stat: list[SwarmState] = []
    for s in stat_seeds:
        rng_np = SwarmRNG(s)
        init_s, _ = initialize_swarm(cfg_stat.model, cfg_stat.initialization, rng_np.init_rng)
        init_states_stat.append(init_s)
        res_np = rollout_numpy(init_s, cfg_stat, steps=stat_steps, rng=rng_np)
        sc_np, _ = evaluate_frame(res_np.final_state, cfg_stat.model, cfg_stat.analysis.diagnostic_radius)
        for k in np_vals:
            np_vals[k].append(float(sc_np[k]))

    res_jx_list = run_batch_jax(
        init_states_stat,
        cfg_stat,
        master_seeds=stat_seeds,
        steps=stat_steps,
    )
    for res_jx in res_jx_list:
        for k in jx_vals:
            jx_vals[k].append(float(res_jx.metrics[k][-1]))

    stat_summary: dict[str, dict[str, float]] = {}
    for k in ("P", "M", "Rg", "K", "L"):
        np_arr = np.asarray(np_vals[k], dtype=np.float64)
        jx_arr = np.asarray(jx_vals[k], dtype=np.float64)
        stat_summary[k] = {
            "numpy_mean": float(np.mean(np_arr)),
            "numpy_se": float(np.std(np_arr, ddof=1) / np.sqrt(len(np_arr))),
            "jax_mean": float(np.mean(jx_arr)),
            "jax_se": float(np.std(jx_arr, ddof=1) / np.sqrt(len(jx_arr))),
            "abs_mean_diff": abs(float(np.mean(np_arr)) - float(np.mean(jx_arr))),
        }

    dev = resolve_jax_device("auto")
    lines = [
        "# Gate 2: NumPy vs. JAX `float64` Backend Consistency Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **JAX version:** `{jax.__version__}` (x64 enabled: `{jax.config.jax_enable_x64}`)",
        f"- **NumPy version:** `{np.__version__}`",
        f"- **JAX device:** `{dev}`",
        f"- **Tolerance:** `{tol:.1e}`",
        f"- **Overall max absolute error:** `{global_max_err:.3e}`",
        f"- **Result:** `{'PASS' if all_passed else 'FAIL'}`",
        "",
        "## 1. Single-Step Deterministic Consistency (Shared Initial State & Injected Noise)",
        "",
        "| Sampler | `delta_r_o` | `delta_r_a` | Mask Mismatches | Max `|err|` (`d_desired/d_noisy/u/x/metrics`) | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c in case_results:
        status = "PASS" if c["passed"] else "FAIL"
        lines.append(
            f"| `{c['sampler']}` | {c['delta_r_o']:.1f} | {c['delta_r_a']:.1f} | "
            f"{c['mask_mismatches']} | `{c['max_abs_err']:.3e}` | {status} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Multi-Seed Statistical Check ({len(stat_seeds)} seeds x {stat_steps} steps, `(delta_r_o=2, delta_r_a=11)`)",
            "",
            "| Metric | NumPy Mean ± SE | JAX Mean ± SE | `|Mean Diff|` |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, vals in stat_summary.items():
        lines.append(
            f"| `{k}` | {vals['numpy_mean']:.4f} ± {vals['numpy_se']:.4f} | "
            f"{vals['jax_mean']:.4f} ± {vals['jax_se']:.4f} | {vals['abs_mean_diff']:.4f} |"
        )

    report_path = Path(output_report_path)
    _atomic_write_report(report_path, "\n".join(lines) + "\n")

    return {
        "passed": all_passed,
        "max_abs_err": global_max_err,
        "cases": case_results,
        "statistical_check": stat_summary,
        "report_path": str(report_path),
    }


def _query_gpu_memory_mib() -> dict[str, float] | None:
    try:
        gpu_devs = jax.devices("gpu")
        if gpu_devs:
            stats = gpu_devs[0].memory_stats()
            if isinstance(stats, dict) and stats:
                peak = stats.get("peak_bytes_in_use", stats.get("bytes_in_use", 0))
                cur = stats.get("bytes_in_use", 0)
                limit = stats.get("bytes_limit", 0)
                return {
                    "peak_mib": float(peak) / (1024.0 ** 2),
                    "current_mib": float(cur) / (1024.0 ** 2),
                    "limit_mib": float(limit) / (1024.0 ** 2),
                }
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                return {
                    "peak_mib": float(parts[1]),
                    "current_mib": float(parts[1]),
                    "limit_mib": float(parts[2]),
                }
    except Exception:
        pass
    return None


def run_gate4_benchmark(
    output_report_path: Path | str = "reports/gate4_benchmark.md",
    *,
    bench_steps: int = 500,
    batch_sizes: tuple[int, ...] = (1, 16, 30, 64),
    seed: int = 123,
) -> dict[str, Any]:
    """Run Gate 4 hardware compilation, throughput, RSS/VRAM, and disk I/O benchmarks."""
    cfg_np = _load_baseline_config(
        delta_r_o=2.0, delta_r_a=11.0, steps=bench_steps, master_seed=seed, backend_name="numpy"
    )
    cfg_jx = _load_baseline_config(
        delta_r_o=2.0, delta_r_a=11.0, steps=bench_steps, master_seed=seed, backend_name="jax"
    )
    rng_init = SwarmRNG(seed)
    base_state, _ = initialize_swarm(cfg_np.model, cfg_np.initialization, rng_init.init_rng)

    # 1. NumPy baseline throughput (batch=1)
    t0 = time.perf_counter()
    _ = rollout_numpy(base_state, cfg_np, steps=bench_steps, rng=SwarmRNG(seed))
    t_np = time.perf_counter() - t0
    np_sps = float(bench_steps) / max(t_np, 1.0e-9)

    # 2. JAX cold JIT + post-warmup throughput across batch sizes
    target_dev = resolve_jax_device("auto")
    jax_results: list[dict[str, Any]] = []
    for bs in batch_sizes:
        states_b = [base_state.copy() for _ in range(bs)]
        seeds_b = [seed + i for i in range(bs)]

        t_cold0 = time.perf_counter()
        out_cold = run_batch_jax(
            states_b,
            cfg_jx,
            master_seeds=seeds_b,
            steps=bench_steps,
            checkpoint_stride=bench_steps,
            device=str(target_dev.platform),
        )
        # Ensure device sync
        _ = float(out_cold[0].final_state.x[0, 0])
        t_cold = time.perf_counter() - t_cold0

        t_warm0 = time.perf_counter()
        out_warm = run_batch_jax(
            states_b,
            cfg_jx,
            master_seeds=seeds_b,
            steps=bench_steps,
            checkpoint_stride=bench_steps,
            device=str(target_dev.platform),
        )
        _ = float(out_warm[0].final_state.x[0, 0])
        t_warm = time.perf_counter() - t_warm0

        swarm_steps = bs * bench_steps
        warm_sps = float(swarm_steps) / max(t_warm, 1.0e-9)
        fig3_total_swarm_steps = 7680.0 * 5000.0
        extrap_hours = (fig3_total_swarm_steps / warm_sps) / 3600.0
        jax_results.append(
            {
                "batch_size": bs,
                "cold_plus_exec_s": t_cold,
                "jit_compile_est_s": max(0.0, t_cold - t_warm),
                "warm_exec_s": t_warm,
                "swarm_steps_per_s": warm_sps,
                "speedup_vs_numpy": warm_sps / np_sps,
                "fig3_extrap_hours": extrap_hours,
            }
        )

    # 3. Peak host RSS & GPU VRAM
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mib = rss_kb / 1024.0
    gpu_mem = _query_gpu_memory_mib()

    # 4. Disk write speed & per-run footprint for full 5,000-step run policies
    full_steps = 5000
    cfg_full = _load_baseline_config(
        delta_r_o=2.0,
        delta_r_a=11.0,
        steps=full_steps,
        master_seed=seed,
        backend_name="jax",
        storage_policy="representative_full",
    )
    cfg_compact = _load_baseline_config(
        delta_r_o=2.0,
        delta_r_a=11.0,
        steps=full_steps,
        master_seed=seed,
        backend_name="jax",
        storage_policy="sweep_compact",
    )
    res_5k = run_trajectory_jax(
        base_state,
        cfg_full,
        master_seed=seed,
        steps=full_steps,
        save_trajectories=True,
        snapshot_steps=set(default_snapshot_steps(full_steps, 1000)),
        checkpoint_stride=1000,
    )

    builder = ManifestBuilder()
    summary_mock = {
        "P_win": float(np.mean(res_5k.metrics["P"][-1000:])),
        "M_win": float(np.mean(res_5k.metrics["M"][-1000:])),
        "Rg_win": float(np.mean(res_5k.metrics["Rg"][-1000:])),
        "turnover_win": float(res_5k.stats.turnover_win),
        "heading_drift_win": float(res_5k.stats.heading_drift_win),
    }

    io_stats: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        storage = StorageManager(tmpdir)

        for policy, cfg_p in (
            ("representative_full", cfg_full),
            ("sweep_compact", cfg_compact),
        ):
            rk = compute_run_key(cfg_p, extra_key={"bench_policy": policy})
            rid = f"bench_{policy}"
            manifest = builder.build(cfg_p, run_id=rid, run_key=rk)
            t_w0 = time.perf_counter()
            run_dir = storage.write_run(
                run_key=rk,
                run_id=rid,
                manifest=manifest,
                storage_policy=policy,
                metrics=res_5k.metrics,
                summary=summary_mock,
                final_x=res_5k.final_state.x,
                final_u=res_5k.final_state.u,
                speeds=res_5k.final_state.speeds,
                final_step=res_5k.final_state.step,
                x_traj=res_5k.x_traj if policy == "representative_full" else None,
                u_traj=res_5k.u_traj if policy == "representative_full" else None,
                snapshots=res_5k.snapshots,
                rng_state=res_5k.keys,
            )
            t_w = time.perf_counter() - t_w0
            total_bytes = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
            mb = total_bytes / (1024.0 ** 2)
            io_stats[policy] = {
                "total_bytes": float(total_bytes),
                "size_mib": mb,
                "write_time_s": t_w,
                "write_mib_per_s": mb / max(t_w, 1.0e-9),
                "fig3_total_gib": (mb * 7680.0) / 1024.0,
            }

    best_batch = max(jax_results, key=lambda r: r["swarm_steps_per_s"])
    chosen_batch = next((r for r in jax_results if r["batch_size"] == 30), best_batch)

    lines = [
        "# Gate 4: Hardware Runtime, Memory, Compilation & Disk I/O Benchmark Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Host:** `{platform.node()}` (`{platform.machine()}`, CPU `{platform.processor() or 'x86_64'}`)",
        f"- **JAX:** `{jax.__version__}` on `{target_dev}` (`float64`)",
        f"- **NumPy:** `{np.__version__}` (`float64`)",
        f"- **Peak Host RSS:** `{peak_rss_mib:.1f} MiB`",
    ]
    if gpu_mem is not None:
        lines.append(
            f"- **GPU VRAM (peak / limit):** `{gpu_mem['peak_mib']:.1f} MiB / {gpu_mem['limit_mib']:.1f} MiB`"
        )
    lines.extend(
        [
            "",
            f"## 1. Simulation Throughput (`N=100`, `{bench_steps}` steps/run)",
            "",
            f"- **NumPy reference (`batch=1`):** `{np_sps:,.1f} swarm-steps/s` ({t_np:.3f} s)",
            "",
            "| Backend & Batch | Cold+Run (s) | Est. JIT Compile (s) | Warm Run (s) | Throughput (swarm-steps/s) | Speedup vs NumPy | Extrap. Fig. 3 (`38.4M` steps) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in jax_results:
        lines.append(
            f"| JAX `batch={r['batch_size']}` | {r['cold_plus_exec_s']:.3f} | "
            f"{r['jit_compile_est_s']:.3f} | {r['warm_exec_s']:.3f} | "
            f"{r['swarm_steps_per_s']:,.1f} | {r['speedup_vs_numpy']:.1f}x | "
            f"{r['fig3_extrap_hours']:.2f} h ({r['fig3_extrap_hours']*60.0:.1f} min) |"
        )

    lines.extend(
        [
            "",
            "## 2. Storage Footprint & Write Speed (`N=100`, `5,000` steps)",
            "",
            "| Storage Policy | Per-Run Size | Write Time (s) | Write Speed (MiB/s) | Extrap. 7,680 Runs |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for policy in ("representative_full", "sweep_compact"):
        st = io_stats[policy]
        lines.append(
            f"| `{policy}` | {st['size_mib']:.3f} MiB | {st['write_time_s']:.3f} | "
            f"{st['write_mib_per_s']:.1f} | {st['fig3_total_gib']:.2f} GiB |"
        )

    lines.extend(
        [
            "",
            "## 3. Recommended Phase 2 Configuration",
            "",
            f"- **Recommended `vmap_batch_size`:** `{chosen_batch['batch_size']}` "
            f"(throughput `{chosen_batch['swarm_steps_per_s']:,.1f} swarm-steps/s`, "
            f"extrapolated Fig. 3 wall-time ~`{chosen_batch['fig3_extrap_hours']*60.0:.1f} min`).",
            f"- **Peak throughput `vmap_batch_size`:** `{best_batch['batch_size']}` "
            f"(`{best_batch['swarm_steps_per_s']:,.1f} swarm-steps/s`, "
            f"~`{best_batch['fig3_extrap_hours']*60.0:.1f} min`).",
            f"- **Mandatory Fig. 3 storage policy:** `sweep_compact` "
            f"(`{io_stats['sweep_compact']['fig3_total_gib']:.2f} GiB` vs "
            f"`{io_stats['representative_full']['fig3_total_gib']:.2f} GiB` for `representative_full`).",
        ]
    )

    report_path = Path(output_report_path)
    _atomic_write_report(report_path, "\n".join(lines) + "\n")

    return {
        "numpy_swarm_steps_per_s": np_sps,
        "jax_benchmarks": jax_results,
        "peak_rss_mib": peak_rss_mib,
        "gpu_memory_mib": gpu_mem,
        "io_stats": io_stats,
        "report_path": str(report_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SwarmScope Gate 2 consistency and/or Gate 4 hardware benchmarks."
    )
    parser.add_argument("--gate2", action="store_true", help="Run Gate 2 NumPy vs JAX consistency check.")
    parser.add_argument("--gate4", action="store_true", help="Run Gate 4 hardware & I/O benchmark.")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for Gate 2 check.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output Markdown path (when running a single gate).",
    )
    args = parser.parse_args(argv)

    if not args.gate2 and not args.gate4:
        parser.error("Specify --gate2 and/or --gate4")

    if args.gate2:
        out2 = args.output if (args.output and not args.gate4) else "reports/gate2_backend_consistency.md"
        res2 = run_gate2_consistency(output_report_path=out2, seed=args.seed)
        print(
            f"[Gate 2] passed={res2['passed']} max_abs_err={res2['max_abs_err']:.3e} "
            f"report={res2['report_path']}"
        )
        if not res2["passed"]:
            return 1

    if args.gate4:
        out4 = args.output if (args.output and not args.gate2) else "reports/gate4_benchmark.md"
        res4 = run_gate4_benchmark(output_report_path=out4, seed=args.seed)
        print(
            f"[Gate 4] numpy={res4['numpy_swarm_steps_per_s']:,.1f} sps "
            f"report={res4['report_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
