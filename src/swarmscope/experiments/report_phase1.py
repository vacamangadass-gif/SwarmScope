"""Phase 1 verification report builder and figure wiring."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swarmscope.config import validate_and_resolve_config
from swarmscope.experiments.analysis import (
    analyze_phase1_coarse,
    analyze_phase1_formal,
    select_phase1_candidates,
)
from swarmscope.experiments.manifest import find_project_root
from swarmscope.experiments.report_helpers import (
    atomic_write_json,
    atomic_write_text,
    is_extended_record,
    read_representative_frame,
    relative_markdown_path,
    render_representative_record,
)
from swarmscope.experiments.storage import CompletedRunRecord, LoadedRunsResult, load_completed_runs
from swarmscope.metrics.classification import classify_collective_state
from swarmscope.visualization.collective_figure import (
    STATE_TITLES,
    RepresentativeFrame,
    plot_collective_figure,
)
from swarmscope.visualization.paper_schematics import plot_paper_fig1, plot_paper_fig2
from swarmscope.visualization.plots import plot_parallel_comparison, plot_torus_radial_density
from swarmscope.visualization.pyvista_viewer import (
    render_collective_plate,
    render_perception_zones_showcase,
    select_showcase_focal_agent,
)


def _enrich_formal_candidate_names(formal_loaded: LoadedRunsResult) -> None:
    if not formal_loaded.summary_df.empty and "candidate_name" not in formal_loaded.summary_df.columns:
        cand_map = {
            r.run_key: (r.manifest.get("extra") or {}).get("candidate_name")
            for r in formal_loaded.completed
        }
        formal_loaded.summary_df["candidate_name"] = formal_loaded.summary_df["run_key"].map(cand_map)


def _reconcile_coarse_candidates(
    coarse_df: pd.DataFrame,
    proj_root: Path,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[float]], pd.DataFrame, dict[str, list[float]]]:
    from omegaconf import OmegaConf

    coarse_analysis = analyze_phase1_coarse(coarse_df)
    candidates_archived = select_phase1_candidates(coarse_analysis["grid_df"])

    cls_yaml_path = proj_root / "configs" / "analysis" / "classification.yaml"
    candidates_reclassified: dict[str, list[float]] = {}
    coarse_reclassified_table = pd.DataFrame()
    if not coarse_df.empty and cls_yaml_path.is_file():
        cls_cfg = OmegaConf.to_container(OmegaConf.load(cls_yaml_path), resolve=True)
        assert isinstance(cls_cfg, dict)
        reclass_df = coarse_df.copy()
        reclass_df["state_label"] = [
            classify_collective_state(
                r["P_win"],
                r["M_win"],
                r["turnover_win"],
                r["Rg_cv_win"],
                bool(r["is_fragmented"]),
                cls_cfg,
            )
            for _, r in reclass_df.iterrows()
        ]
        reclass_analysis = analyze_phase1_coarse(reclass_df)
        candidates_reclassified = select_phase1_candidates(reclass_analysis["grid_df"])
        coarse_reclassified_table = reclass_analysis["overall_state_table"]

    formal_yaml_path = proj_root / "configs" / "experiment" / "phase1_formal.yaml"
    frozen_formal_candidates: dict[str, list[float]] = {}
    if formal_yaml_path.is_file():
        f_raw = OmegaConf.to_container(OmegaConf.load(formal_yaml_path), resolve=True)
        if isinstance(f_raw, dict):
            c_raw = f_raw.get("experiment", {}).get("candidates", {})
            if isinstance(c_raw, dict):
                frozen_formal_candidates = {
                    str(k): [float(v[0]), float(v[1])] for k, v in c_raw.items()
                }

    return (
        coarse_analysis,
        candidates_archived,
        candidates_reclassified,
        coarse_reclassified_table,
        frozen_formal_candidates,
    )


def select_representative_records(
    reps_loaded: LoadedRunsResult,
    formal_loaded: LoadedRunsResult,
) -> tuple[dict[str, CompletedRunRecord], CompletedRunRecord | None]:
    """Choose archived representative runs per state (preferring full-trajectory archives)."""
    rep_by_state: dict[str, CompletedRunRecord] = {}
    rep_offclass: CompletedRunRecord | None = None
    for rec in sorted(reps_loaded.completed, key=lambda r: (str(r.run_id), r.run_key)):
        st = str(rec.summary.get("state_label", "unknown"))
        if rec.run_id.startswith("rep_offclass_") or st == "transitional_undetermined":
            if rep_offclass is None:
                rep_offclass = rec
        elif st in {"swarm", "torus", "dynamic_parallel", "highly_parallel", "fragmented"}:
            if st not in rep_by_state:
                rep_by_state[st] = rec

    by_state_formal: dict[str, list[CompletedRunRecord]] = {}
    off_class_formal: CompletedRunRecord | None = None
    for rec in formal_loaded.completed:
        if is_extended_record(rec):
            continue
        st = str(rec.summary.get("state_label", "unknown"))
        by_state_formal.setdefault(st, []).append(rec)
        cand_name = rec.summary.get("candidate_name") or (
            rec.manifest.get("extra", {}).get("candidate_name")
            if isinstance(rec.manifest.get("extra"), dict)
            else None
        )
        if cand_name and st != str(cand_name) and off_class_formal is None:
            off_class_formal = rec

    chosen_by_state: dict[str, CompletedRunRecord] = {}
    for st in (*STATE_TITLES, "fragmented"):
        chosen: CompletedRunRecord | None = rep_by_state.get(st)
        if chosen is None:
            recs = by_state_formal.get(st, [])
            if recs:
                chosen = sorted(
                    recs, key=lambda r: (int(r.manifest.get("master_seed", 0)), r.run_key)
                )[0]
        if chosen is not None:
            chosen_by_state[st] = chosen

    chosen_off = rep_offclass if rep_offclass is not None else off_class_formal
    return chosen_by_state, chosen_off


def _render_live_3d_zones_figure(
    chosen_by_state: dict[str, CompletedRunRecord],
    frames: dict[str, RepresentativeFrame],
    paper_dir: Path,
) -> Path | None:
    """Render live 3D ZOR/ZOO/ZOA/Blind perception zones from an archived representative state."""
    for state_key in ("torus", "dynamic_parallel", "highly_parallel", "swarm"):
        rec = chosen_by_state.get(state_key)
        frame = frames.get(state_key)
        if rec is None or frame is None:
            continue
        cfg = validate_and_resolve_config(rec.manifest["config"])
        radii = (cfg.model.r_r, cfg.model.r_o, cfg.model.r_a, cfg.model.alpha_rad)
        focal_idx = select_showcase_focal_agent(frame.x, frame.u, radii)
        state_en = STATE_TITLES[state_key][1]
        alpha_deg = float(np.degrees(cfg.model.alpha_rad))
        title = (
            f"Live 3D Behavioural Zones ({state_en} step {frame.step} / "
            f"agent #{focal_idx} / r_r={cfg.model.r_r:g}, r_o={cfg.model.r_o:g}, "
            f"r_a={cfg.model.r_a:g}, alpha={alpha_deg:.0f} deg)"
        )
        return render_perception_zones_showcase(
            frame.x,
            frame.u,
            paper_dir / "fig1_3d_zones_live.png",
            model_cfg=cfg.model,
            highlight_agent=focal_idx,
            title=title,
        )
    return None


def _render_representatives_and_plates(
    chosen_by_state: dict[str, CompletedRunRecord],
    chosen_off: CompletedRunRecord | None,
    fig_dir: Path,
    paper_dir: Path,
) -> tuple[dict[str, Any], dict[str, RepresentativeFrame], dict[str, str]]:
    reps: dict[str, Any] = {}
    frames: dict[str, RepresentativeFrame] = {}
    figures: dict[str, str] = {}

    for st in (*STATE_TITLES, "fragmented"):
        chosen = chosen_by_state.get(st)
        if chosen is None:
            continue
        frame = read_representative_frame(chosen)
        if st in STATE_TITLES and frame is not None:
            frames[st] = frame
        rendered = render_representative_record(chosen, fig_dir, f"rep_{st}", frame)
        reps[st] = {
            "run_id": chosen.run_id,
            "run_key": chosen.run_key,
            "storage_policy": chosen.storage_policy,
            "has_trajectory": chosen.trajectory_path is not None,
            **rendered,
        }

    if frames.keys() == STATE_TITLES.keys():
        plate = render_collective_plate(frames, fig_dir / "phase1_collective_states.png")
        diagram = plot_collective_figure(frames, fig_dir / "phase1_perception_and_motion.png")
        figures["perception_and_motion"] = str(diagram)
        figures["collective_states"] = str(plate)

    live_zones = _render_live_3d_zones_figure(chosen_by_state, frames, paper_dir)
    if live_zones is not None:
        figures["paper_fig1_3d_zones_live"] = str(live_zones)

    if chosen_off is not None:
        rendered_off = render_representative_record(
            chosen_off,
            fig_dir,
            "rep_off_class",
            read_representative_frame(chosen_off),
        )
        reps["off_class_diagnostic"] = {
            "run_id": chosen_off.run_id,
            "run_key": chosen_off.run_key,
            "state_label": chosen_off.summary.get("state_label"),
            "storage_policy": chosen_off.storage_policy,
            "has_trajectory": chosen_off.trajectory_path is not None,
            **rendered_off,
        }

    return reps, frames, figures


def _build_phase1_markdown(
    *,
    rep_dir: Path,
    coarse_loaded: LoadedRunsResult,
    formal_loaded: LoadedRunsResult,
    sens_r20_loaded: LoadedRunsResult,
    sens_r30_loaded: LoadedRunsResult,
    pilot_data: dict[str, Any] | None,
    candidates_archived: dict[str, list[float]],
    candidates_reclassified: dict[str, list[float]],
    frozen_formal_candidates: dict[str, list[float]],
    coarse_reclassified_table: pd.DataFrame,
    formal_analysis: dict[str, Any],
    figures: dict[str, str],
    reps: dict[str, Any],
) -> str:
    cand_df = formal_analysis["candidate_summary_df"]
    ext_df = formal_analysis.get("extended_summary_df", pd.DataFrame())
    torus_prof = formal_analysis.get("torus_radial_profile", {})
    parallel_comp = formal_analysis.get("parallel_comparison", {})

    lines = [
        "# Phase 1 Verification Report: Four Collective States",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Coarse sweep completed runs:** `{coarse_loaded.completed_count}` (incomplete: `{coarse_loaded.incomplete_count}`)",
        f"- **Formal sweep completed runs:** `{formal_loaded.completed_count}` (incomplete: `{formal_loaded.incomplete_count}`)",
        "",
    ]

    # Paper-forked schematics and live 3D zone highlight (when available)
    if any(k in figures for k in ("paper_fig1", "paper_fig1_3d_zones_live", "paper_fig2")):
        lines.extend(["## Model Geometry & Paper-Forked Schematics (Couzin et al., 2002)", ""])
        if "paper_fig1" in figures:
            rel_f1 = relative_markdown_path(figures["paper_fig1"], rep_dir)
            lines.extend(
                [
                    f"![Couzin et al. (2002) Fig. 1 behavioural zones schematic]({rel_f1})",
                    "",
                    "**Couzin et al. (2002), Fig. 1 fork:** Spherical behavioural zones centred on an individual "
                    "(`zor` repulsion inner sphere, `zoo` orientation shell, `zoa` attraction shell) with rear blind volume "
                    "cone `(360 - α)°` and perceptual field `α°`.",
                    "",
                ]
            )
        if "paper_fig1_3d_zones_live" in figures:
            rel_f1_live = relative_markdown_path(figures["paper_fig1_3d_zones_live"], rep_dir)
            lines.extend(
                [
                    f"![Live 3D behavioural zones around a focal archived agent]({rel_f1_live})",
                    "",
                    "**Live 3D perception zones (PyVista):** Archived simulation frame centred on a focal individual, "
                    "colour-coding neighbours by actual occupied zone (`ZOR`, `ZOO`, `ZOA`, `Blind/Outside`) alongside zone "
                    "arcs and rear blind-cone meridians.",
                    "",
                ]
            )
        if "paper_fig2" in figures:
            rel_f2 = relative_markdown_path(figures["paper_fig2"], rep_dir)
            lines.extend(
                [
                    f"![Couzin et al. (2002) Fig. 2 front-to-back spatial ranking schematic]({rel_f2})",
                    "",
                    "**Couzin et al. (2002), Fig. 2 fork:** Measuring front-to-back spatial order of individuals 1–4 "
                    "relative to group centroid `c_group` and direction `d_group` across the perpendicular mid-plane.",
                    "",
                ]
            )

    if "collective_states" in figures:
        rel_states = relative_markdown_path(figures["collective_states"], rep_dir)
        lines.extend(
            [
                "## Four Archived Collective States (Couzin et al., 2002, Fig. 3A–D)",
                "",
                f"![Four archived group states rendered in PyVista]({rel_states})",
                "",
                "The PyVista views follow Couzin et al. (2002), Fig. 3A–D. Each outlined arrow follows "
                "an individual's heading in the final archived frame, canonically oriented by rigid SO(3) rotation "
                "(preserving all distances, angles, P, M, and Rg). Run IDs are listed in Section 6.",
                "",
            ]
        )
    if "perception_and_motion" in figures:
        rel_detail = relative_markdown_path(figures["perception_and_motion"], rep_dir)
        lines.extend(
            [
                f"![Perception diagram, orthographic trajectories, and order parameters]({rel_detail})",
                "",
                "**Perception & orthographic motion overview:** Local perception diagram alongside shared-scale "
                "trajectories and order parameters (`P` and `M` at the final frame; turnover is the steady-window mean).",
                "",
            ]
        )

    if pilot_data is not None:
        lines.extend(
            [
                "## 1. Initialization Density Pilot Summary",
                "",
                f"- **Recommended solid-sphere radius:** `{pilot_data.get('recommended_radius')}` (frozen in `configs/initialization/couzin2002_sphere.yaml`)",
                "",
                "| Candidate Radius | Density | Trials | Init Failed | Mean Rejections | Mean K0 (valid) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pr in pilot_data.get("per_radius_summary", []):
            k0_val = pr.get("mean_K0_valid")
            k0_str = f"{k0_val:.2f}" if isinstance(k0_val, (int, float)) else str(k0_val)
            lines.append(
                f"| {pr['candidate_radius']:.2f} | {pr['init_density']:.3f} | {pr['total_trials']} | "
                f"{pr['init_failed_count']} | {pr['mean_rejection_count']:.2f} | {k0_str} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Coarse Sweep & Candidate Selection Reconciliation",
            "",
            f"- **Pre-calibration coarse labels auto-select (`select_phase1_candidates`):** `{json.dumps(candidates_archived)}`",
        ]
    )
    if candidates_reclassified:
        lines.append(
            f"- **Calibrated `classification.yaml` re-evaluation auto-select:** `{json.dumps(candidates_reclassified)}`"
        )
    if frozen_formal_candidates:
        lines.append(
            f"- **Frozen `configs/experiment/phase1_formal.yaml` candidates:** `{json.dumps(frozen_formal_candidates)}` "
            "(selected `[4.0, 12.0]` over `[4.0, 8.0]` for stronger dynamic-parallel `Rg` CV, `[12.0, 2.0]` deeper in the highly-parallel interior, and `[0.0, 0.0]` as the canonical split control)."
        )
    if not coarse_reclassified_table.empty:
        lines.extend(
            [
                "",
                "| Coarse State (Calibrated Thresholds) | Count / 245 | Proportion | 95% Wilson CI |",
                "|---|---:|---:|---:|",
            ]
        )
        for _, cr in coarse_reclassified_table.iterrows():
            lines.append(
                f"| `{cr['state_label']}` | {int(cr['count'])} | {cr['proportion']:.3f} | "
                f"[{cr['ci_low']:.3f}, {cr['ci_high']:.3f}] |"
            )

    lines.extend(
        [
            "",
            "## 3. Formal Verification Summary (30 Independent Seeds per Point)",
            "",
        ]
    )
    if not cand_df.empty:
        lines.append(
            "| Candidate | `(dro, dra)` | `n` | Dominant State | Target State Prop [95% Wilson CI] | Unstable | P Mean ± SE | M Mean ± SE | Turnover | Rg CV |"
        )
        lines.append("|---|---|---:|---|---|---:|---:|---:|---:|---:|")
        for _, r in cand_df.iterrows():
            dom = str(r["dominant_state"])
            prop = float(r.get(f"prop_{dom}", float("nan")))
            lo = float(r.get(f"ci_low_{dom}", float("nan")))
            hi = float(r.get(f"ci_high_{dom}", float("nan")))
            lines.append(
                f"| `{r['candidate_name']}` | `({r['delta_r_o']:.1f}, {r['delta_r_a']:.1f})` | "
                f"{int(r['n_runs'])} | `{dom}` | {prop:.3f} [{lo:.3f}, {hi:.3f}] | "
                f"{int(r['n_unstable'])}/{int(r['n_runs'])} | "
                f"{r['P_mean']:.3f} ± {r['P_se']:.3f} | {r['M_mean']:.3f} ± {r['M_se']:.3f} | "
                f"{r['turnover_mean']:.3f} | {r['Rg_cv_mean']:.4f} |"
            )
    else:
        lines.append("_No formal Phase 1 completed runs found._")

    if not ext_df.empty:
        lines.extend(
            [
                "",
                "### 3.1 Extended-Duration Stationarity Check (`10,000` steps)",
                "",
                "| Candidate | `n` | Stable | Fragmented | P Mean | M Mean | Turnover | Rg CV |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        grp_col = (
            "candidate_name"
            if ("candidate_name" in ext_df.columns and ext_df["candidate_name"].notna().any())
            else "delta_r_o"
        )
        for cname, grp in ext_df.groupby(grp_col, sort=True):
            lines.append(
                f"| `{cname}` | {len(grp)} | {int(grp['is_stable'].astype(bool).sum())}/{len(grp)} | "
                f"{int(grp['is_fragmented'].astype(bool).sum())}/{len(grp)} | "
                f"{grp['P_win'].mean():.3f} | {grp['M_win'].mean():.3f} | "
                f"{grp['turnover_win'].mean():.3f} | {grp['Rg_cv_win'].mean():.4f} |"
            )

    sens_sections: list[tuple[str, pd.DataFrame]] = []
    if not sens_r20_loaded.summary_df.empty:
        sens_sections.append(("R_init = 2.0", sens_r20_loaded.summary_df))
    if not sens_r30_loaded.summary_df.empty:
        sens_sections.append(("R_init = 3.0", sens_r30_loaded.summary_df))
    if sens_sections:
        lines.extend(
            [
                "",
                "### 3.2 Initial-Density Sensitivity Check (`R_init in {2.0, 3.0}`, 10 seeds/point)",
                "",
                "| `R_init` | Candidate | `n` | Dominant State (Match) | P Mean | M Mean | Turnover | Rg CV |",
                "|---|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for r_lbl, sdf in sens_sections:
            if "candidate_name" in sdf.columns:
                for cname, grp in sdf.groupby("candidate_name", sort=True):
                    if str(cname) == "fragmented" and r_lbl == "R_init = 2.0":
                        continue
                    dom = str(grp["state_label"].value_counts().idxmax())
                    cnt = int((grp["state_label"] == dom).sum())
                    lines.append(
                        f"| `{r_lbl}` | `{cname}` | {len(grp)} | `{dom}` ({cnt}/{len(grp)}) | "
                        f"{grp['P_win'].mean():.3f} | {grp['M_win'].mean():.3f} | "
                        f"{grp['turnover_win'].mean():.3f} | {grp['Rg_cv_win'].mean():.4f} |"
                    )

    if torus_prof.get("valid", False):
        lines.extend(
            [
                "",
                "## 4. Torus Radial Density Evidence",
                "",
                f"- **Frames analyzed:** `{torus_prof.get('n_torus_frames')}` (30 formal 5,000-step torus replicates)",
                f"- **Core emptiness fraction** `P(r_perp < 0.5 r_r)`: `{torus_prof.get('core_emptiness_frac_mean', 0.0):.4f}`",
                f"- **Radial quantiles (`Q05 / Q25 / median / Q75`):** "
                f"`{torus_prof.get('q05', 0.0):.3f} / {torus_prof.get('q25', 0.0):.3f} / {torus_prof.get('median', 0.0):.3f} / {torus_prof.get('q75', 0.0):.3f}`",
            ]
        )
        if "torus_radial_density" in figures:
            rel_torus = relative_markdown_path(figures["torus_radial_density"], rep_dir)
            lines.extend(["", f"![Torus radial density distribution]({rel_torus})"])

    if parallel_comp:
        lines.extend(
            [
                "",
                "## 5. Parallel-State Internal Rearrangement Comparison",
                "",
                "| Regime | `n` | P Mean | Turnover Mean ± SE | Rg CV Mean ± SE | Heading Drift |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for lbl, vals in parallel_comp.items():
            lines.append(
                f"| `{lbl}` | {vals['n']} | {vals['P_mean']:.3f} | "
                f"{vals['turnover_mean']:.4f} ± {vals['turnover_se']:.4f} | "
                f"{vals['Rg_cv_mean']:.4f} ± {vals['Rg_cv_se']:.4f} | "
                f"{vals['heading_drift_mean']:.4f} |"
            )
        if "parallel_comparison" in figures:
            rel_par = relative_markdown_path(figures["parallel_comparison"], rep_dir)
            lines.extend(["", f"![Dynamic vs. highly parallel rearrangement comparison]({rel_par})"])

    if reps:
        lines.extend(
            [
                "",
                "## 6. Representative Full Trajectories & 3D Replays",
                "",
                "| Regime | `run_id` | Full Trajectory | 3D Snapshot | Time Series |",
                "|---|---|---|---|---|",
            ]
        )
        for rname, rinfo in reps.items():
            snap_cell = (
                f"[{Path(rinfo['snapshot_3d']).name}]({relative_markdown_path(rinfo['snapshot_3d'], rep_dir)})"
                if rinfo.get("snapshot_3d")
                else ""
            )
            ts_cell = (
                f"[{Path(rinfo['timeseries']).name}]({relative_markdown_path(rinfo['timeseries'], rep_dir)})"
                if rinfo.get("timeseries")
                else ""
            )
            lines.append(
                f"| `{rname}` | `{rinfo.get('run_id')}` | `{rinfo.get('has_trajectory')}` | "
                f"{snap_cell} | {ts_cell} |"
            )

    return "\n".join(lines) + "\n"


def report_phase1(
    output_root: Path | str = "outputs",
    reports_dir: Path | str = "reports",
) -> dict[str, Any]:
    """Generate Phase 1 report (Markdown, JSON, paper schematics, and representative snapshots)."""
    root = Path(output_root)
    rep_dir = Path(reports_dir)
    fig_dir = rep_dir / "figures" / "phase1"
    paper_dir = rep_dir / "figures" / "paper"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    proj_root = find_project_root()

    coarse_loaded = load_completed_runs(root, experiment_name="phase1_coarse")
    formal_loaded = load_completed_runs(root, experiment_name="phase1_formal")
    reps_loaded = load_completed_runs(root, experiment_name="phase1_representatives")
    sens_r20_loaded = load_completed_runs(root, experiment_name="phase1_density_sens")
    sens_r30_loaded = load_completed_runs(root, experiment_name="phase1_density_sens_r3")

    _enrich_formal_candidate_names(formal_loaded)

    (
        coarse_analysis,
        candidates_archived,
        candidates_reclassified,
        coarse_reclassified_table,
        frozen_formal_candidates,
    ) = _reconcile_coarse_candidates(coarse_loaded.summary_df, proj_root)

    formal_analysis = analyze_phase1_formal(
        formal_loaded.summary_df, completed_records=formal_loaded.completed
    )

    figures: dict[str, str] = {}
    p_fig1 = plot_paper_fig1(paper_dir / "fig1_behavioural_zones.png")
    p_fig2 = plot_paper_fig2(paper_dir / "fig2_front_ranking.png")
    figures["paper_fig1"] = str(p_fig1)
    figures["paper_fig2"] = str(p_fig2)
    torus_prof = formal_analysis.get("torus_radial_profile", {})
    if torus_prof.get("valid", False):
        p_torus = fig_dir / "phase1_torus_radial_density.png"
        plot_torus_radial_density(torus_prof, p_torus)
        figures["torus_radial_density"] = str(p_torus)

    parallel_comp = formal_analysis.get("parallel_comparison", {})
    if parallel_comp:
        p_par = fig_dir / "phase1_parallel_comparison.png"
        plot_parallel_comparison(parallel_comp, p_par)
        figures["parallel_comparison"] = str(p_par)

    chosen_by_state, chosen_off = select_representative_records(reps_loaded, formal_loaded)
    reps, _frames, rep_figures = _render_representatives_and_plates(
        chosen_by_state, chosen_off, fig_dir, paper_dir
    )
    figures.update(rep_figures)

    pilot_json = root / "pilot_summary.json"
    pilot_data = json.loads(pilot_json.read_text(encoding="utf-8")) if pilot_json.is_file() else None

    md_text = _build_phase1_markdown(
        rep_dir=rep_dir,
        coarse_loaded=coarse_loaded,
        formal_loaded=formal_loaded,
        sens_r20_loaded=sens_r20_loaded,
        sens_r30_loaded=sens_r30_loaded,
        pilot_data=pilot_data,
        candidates_archived=candidates_archived,
        candidates_reclassified=candidates_reclassified,
        frozen_formal_candidates=frozen_formal_candidates,
        coarse_reclassified_table=coarse_reclassified_table,
        formal_analysis=formal_analysis,
        figures=figures,
        reps=reps,
    )

    md_path = rep_dir / "phase1_report.md"
    json_path = rep_dir / "phase1_summary.json"
    atomic_write_text(md_path, md_text)

    summary_payload = {
        "coarse_totals": coarse_analysis["totals"],
        "selected_candidates": candidates_archived,
        "selected_candidates_reclassified": candidates_reclassified,
        "frozen_formal_candidates": frozen_formal_candidates,
        "formal_candidates": formal_analysis["candidate_summary_df"],
        "extended_summary": formal_analysis.get("extended_summary_df", pd.DataFrame()),
        "parallel_comparison": parallel_comp,
        "torus_radial_profile": torus_prof,
        "representatives": reps,
        "figures": figures,
        "report_path": str(md_path),
    }
    atomic_write_json(json_path, summary_payload)
    return {
        "report_path": str(md_path),
        "summary_json_path": str(json_path),
        **summary_payload,
    }


__all__ = ["report_phase1", "select_representative_records"]
