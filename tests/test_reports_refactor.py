"""Tests for modular report builders, backwards-compatible facade, paper figures, and Markdown links."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from swarmscope.experiments import (
    COUZIN2002_REFERENCE as EXP_REF,
    generate_report as EXP_GENERATE_REPORT,
    report_fig3_grid as EXP_REPORT_FIG3,
    report_fig4_hysteresis as EXP_REPORT_FIG4,
    report_noise_boundary_compare as EXP_REPORT_NOISE,
)
from swarmscope.experiments import report_helpers, report_phase1, report_phase2, reports
from swarmscope.experiments.manifest import find_project_root
from swarmscope.experiments.storage import CompletedRunRecord, LoadedRunsResult

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_MD_LINK_RE = re.compile(r"(?<!\!)\[[^\]]+\]\(([^)]+)\)")


def _extract_markdown_image_paths(md_path: Path) -> list[str]:
    return _MD_IMAGE_RE.findall(md_path.read_text(encoding="utf-8"))


def _extract_markdown_link_paths(md_path: Path) -> list[str]:
    return _MD_LINK_RE.findall(md_path.read_text(encoding="utf-8"))


class TestReportsFacadeBackwardsCompatibility:
    def test_public_symbols_reexported_consistently(self) -> None:
        assert reports.COUZIN2002_REFERENCE is report_helpers.COUZIN2002_REFERENCE
        assert EXP_REF is reports.COUZIN2002_REFERENCE
        assert reports.report_phase1 is report_phase1.report_phase1
        assert reports.report_fig3_grid is report_phase2.report_fig3_grid
        assert EXP_REPORT_FIG3 is report_phase2.report_fig3_grid
        assert reports.report_fig4_hysteresis is report_phase2.report_fig4_hysteresis
        assert EXP_REPORT_FIG4 is report_phase2.report_fig4_hysteresis
        assert reports.report_fig4_diagnostic_ro5 is report_phase2.report_fig4_diagnostic_ro5
        assert reports.report_noise_boundary_compare is report_phase2.report_noise_boundary_compare
        assert EXP_REPORT_NOISE is report_phase2.report_noise_boundary_compare
        assert reports.report_phase2 is report_phase2.report_phase2
        assert EXP_GENERATE_REPORT is reports.generate_report

    def test_private_helper_aliases_preserved(self) -> None:
        for alias in (
            "_atomic_write_text",
            "_json_clean",
            "_atomic_write_json",
            "_read_representative_frame",
            "_render_representative_record",
            "_is_extended_record",
            "_load_segments_for_experiment",
        ):
            assert hasattr(reports, alias), f"Missing backwards-compatible alias {alias}"
            assert getattr(reports, alias) is getattr(report_helpers, alias)


class TestReportHelpers:
    def test_json_clean_and_atomic_write_json(self, tmp_path: Path) -> None:
        payload = {
            "int_val": np.int64(7),
            "float_val": np.float64(1.25),
            "nan_val": float("nan"),
            "inf_val": np.float64(np.inf),
            "bool_val": np.bool_(True),
            "path_val": tmp_path / "demo.png",
            "arr_val": np.array([1.0, np.nan]),
            "df_val": pd.DataFrame({"a": [1, 2], "b": [0.5, np.nan]}),
        }
        out = tmp_path / "nested" / "clean.json"
        report_helpers.atomic_write_json(out, payload)
        assert out.is_file()
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["int_val"] == 7
        assert loaded["float_val"] == pytest.approx(1.25)
        assert loaded["nan_val"] is None
        assert loaded["inf_val"] is None
        assert loaded["bool_val"] is True
        assert loaded["arr_val"] == [1.0, None]
        assert loaded["df_val"] == [{"a": 1, "b": 0.5}, {"a": 2, "b": None}]

    def test_relative_markdown_path(self, tmp_path: Path) -> None:
        rep_dir = tmp_path / "reports"
        fig_path = rep_dir / "figures" / "paper" / "fig1_behavioural_zones.png"
        assert (
            report_helpers.relative_markdown_path(fig_path, rep_dir)
            == "figures/paper/fig1_behavioural_zones.png"
        )
        assert (
            report_helpers.relative_markdown_path(str(fig_path), str(rep_dir))
            == "figures/paper/fig1_behavioural_zones.png"
        )


class TestModularReportsGeneration:
    def test_report_phase1_empty_outputs_generates_paper_schematics_and_valid_links(
        self, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "empty_outputs"
        rep_dir = tmp_path / "reports"
        out_dir.mkdir()
        res = report_phase1.report_phase1(output_root=out_dir, reports_dir=rep_dir)
        md_path = Path(res["report_path"])
        json_path = Path(res["summary_json_path"])
        assert md_path.is_file()
        assert json_path.is_file()

        embedded = _extract_markdown_image_paths(md_path)
        assert "figures/paper/fig1_behavioural_zones.png" in embedded
        assert "figures/paper/fig2_front_ranking.png" in embedded
        for rel_img in embedded:
            assert not Path(rel_img).is_absolute()
            img_file = rep_dir / rel_img
            assert img_file.is_file() and img_file.stat().st_size > 1000

    def test_report_phase2_empty_outputs_generates_valid_markdown_and_json(
        self, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "empty_outputs"
        rep_dir = tmp_path / "reports"
        out_dir.mkdir()
        res = report_phase2.report_phase2(output_root=out_dir, reports_dir=rep_dir)
        md_path = Path(res["report_path"])
        assert md_path.is_file()
        assert Path(res["fig3"]["summary_json_path"]).is_file()
        assert Path(res["fig4"]["summary_json_path"]).is_file()
        assert Path(res["noise_compare"]["summary_json_path"]).is_file()
        for rel_img in _extract_markdown_image_paths(md_path):
            assert not Path(rel_img).is_absolute()
            assert (rep_dir / rel_img).is_file()

    def test_report_phase2_synthetic_pipeline_generates_and_embeds_all_paper_figures(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PIL import Image

        out_dir = tmp_path / "outputs"
        rep_dir = tmp_path / "reports"
        out_dir.mkdir()

        # Pre-seed a synthetic Fig. 3(A-D) plate so compose_fig3_full_plate runs cleanly
        ad_plate = rep_dir / "figures" / "phase1" / "phase1_collective_states.png"
        ad_plate.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (600, 540), (240, 240, 240)).save(ad_plate)

        # Synthetic 3x3 Fig. 3 grid runs
        fig3_rows: list[dict[str, Any]] = []
        for dro in (0.0, 2.0, 6.0):
            for dra in (0.0, 6.0, 12.0):
                frag = dro == 0.0 and dra == 0.0
                for seed in range(2):
                    fig3_rows.append(
                        {
                            "run_key": f"f3_{dro}_{dra}_{seed}",
                            "delta_r_o": dro,
                            "delta_r_a": dra,
                            "P_win": 0.15 if dro < 3.0 else 0.98,
                            "M_win": 0.72 if (dro == 2.0 and dra >= 6.0) else 0.08,
                            "M_raw_win": 2.5 if (dro == 2.0 and dra >= 6.0) else 0.2,
                            "Rg_win": 5.0,
                            "Rg_cv_win": 0.01,
                            "turnover_win": 0.2,
                            "L_win": 0.4 if frag else 1.0,
                            "is_fragmented": frag,
                            "is_stable": not frag,
                            "state_label": (
                                "fragmented"
                                if frag
                                else ("torus" if dro == 2.0 else ("swarm" if dro == 0.0 else "highly_parallel"))
                            ),
                        }
                    )
        fig3_df = pd.DataFrame(fig3_rows)

        # Synthetic Fig. 4 segments (frozen [1..4] and diagnostic [1..5])
        def _make_segments(ro_max: float) -> pd.DataFrame:
            ro_inc = list(np.arange(1.0, ro_max + 1e-9, 1.0))
            ro_dec = list(reversed(ro_inc[:-1]))
            rows: list[dict[str, Any]] = []
            for pid in range(2):
                seg_idx = 0
                for ro in ro_inc:
                    is_par = ro >= 4.5
                    m_val = 0.02 if is_par else min(0.75, 0.2 + 0.15 * (ro - 1.0))
                    rows.append(
                        {
                            "path_id": pid,
                            "segment_idx": seg_idx,
                            "branch": "increasing",
                            "is_turnaround": ro == ro_max,
                            "r_o": ro,
                            "P_end": 0.98 if is_par else 0.18 + 0.01 * pid,
                            "M_end": m_val,
                            "M_raw_end": 4.0 * m_val,
                            "P_tail": 0.98 if is_par else 0.18,
                            "M_tail": m_val,
                            "M_raw_tail": 4.0 * m_val,
                            "Rg_end": 5.5,
                            "Rg_tail": 5.5,
                            "L_end": 1.0,
                            "L_tail": 1.0,
                            "K_end": 1,
                            "K_gt1_frac_tail": 0.0,
                        }
                    )
                    seg_idx += 1
                for ro in ro_dec:
                    is_par = ro_max >= 5.0 and ro >= 2.0
                    m_val = 0.03 if is_par else min(0.74, 0.2 + 0.15 * (ro - 1.0))
                    rows.append(
                        {
                            "path_id": pid,
                            "segment_idx": seg_idx,
                            "branch": "decreasing",
                            "is_turnaround": False,
                            "r_o": ro,
                            "P_end": 0.97 if is_par else 0.19 + 0.01 * pid,
                            "M_end": m_val,
                            "M_raw_end": 4.0 * m_val,
                            "P_tail": 0.97 if is_par else 0.19,
                            "M_tail": m_val,
                            "M_raw_tail": 4.0 * m_val,
                            "Rg_end": 5.5,
                            "Rg_tail": 5.5,
                            "L_end": 1.0,
                            "L_tail": 1.0,
                            "K_end": 1,
                            "K_gt1_frac_tail": 0.0,
                        }
                    )
                    seg_idx += 1
            return pd.DataFrame(rows)

        seg_ro4 = _make_segments(4.0)
        seg_ro5 = _make_segments(5.0)
        restarts_raw = pd.DataFrame(
            [
                {
                    "r_o": ro,
                    "P_win": 0.20 + 0.05 * (ro - 1.0),
                    "M_win": 0.30 + 0.10 * (ro - 1.0),
                    "Rg_win": 6.0,
                }
                for ro in (1.0, 2.0, 3.0, 4.0)
                for _ in range(2)
            ]
        )

        # Synthetic noise comparison runs
        noise_rows: list[dict[str, Any]] = []
        for ro in (1.0, 2.0, 3.0, 4.0):
            for pair_id in range(2):
                for sampler, dp in (
                    ("tangent_azimuth_signed_gaussian", 0.0),
                    ("tangent_2d_gaussian", 0.01),
                ):
                    noise_rows.append(
                        {
                            "pair_id": f"p_{ro}_{pair_id}",
                            "master_seed": 100 + pair_id,
                            "r_o": ro,
                            "noise_sampler": sampler,
                            "P_win": 0.2 + 0.1 * (ro - 1.0) + dp,
                            "M_win": 0.5 - 0.05 * (ro - 1.0),
                            "is_fragmented": False,
                        }
                    )
        noise_df = pd.DataFrame(noise_rows)

        def _fake_load_completed(root: Path, experiment_name: str | None = None) -> LoadedRunsResult:
            if experiment_name == "fig3_grid":
                return LoadedRunsResult(
                    completed=[],
                    incomplete=[],
                    completed_count=len(fig3_df),
                    incomplete_count=0,
                    summary_df=fig3_df,
                )
            if experiment_name == "noise_boundary_compare":
                return LoadedRunsResult(
                    completed=[],
                    incomplete=[],
                    completed_count=len(noise_df),
                    incomplete_count=0,
                    summary_df=noise_df,
                )
            return LoadedRunsResult(
                completed=[],
                incomplete=[],
                completed_count=0,
                incomplete_count=0,
                summary_df=pd.DataFrame(),
            )

        def _fake_load_segments(
            root: Path, experiment_name: str
        ) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
            if experiment_name == "fig4_hysteresis":
                return seg_ro4, pd.DataFrame(), 2, 0
            if experiment_name == "fig4_path_controls":
                return seg_ro4, restarts_raw, 10, 0
            if experiment_name == "fig4_diagnostic_ro5":
                return seg_ro5, pd.DataFrame(), 2, 0
            return pd.DataFrame(), pd.DataFrame(), 0, 0

        monkeypatch.setattr(report_phase2, "load_completed_runs", _fake_load_completed)
        monkeypatch.setattr(report_phase2, "load_segments_for_experiment", _fake_load_segments)

        res = report_phase2.report_phase2(output_root=out_dir, reports_dir=rep_dir)
        md_path = Path(res["report_path"])
        assert md_path.is_file()

        embedded = _extract_markdown_image_paths(md_path)
        expected_embedded = [
            "figures/paper/fig3_full_plate.png",
            "figures/paper/fig3_surfaces_ef.png",
            "figures/fig3/fig3_overview.png",
            "figures/paper/fig4_paper_ro4.png",
            "figures/fig4_path_controls.png",
            "figures/fig_noise_boundary_compare.png",
            "figures/paper/fig4_paper_ro5.png",
        ]
        for rel_img in expected_embedded:
            assert rel_img in embedded, f"Expected {rel_img} embedded in phase2 report; got {embedded}"
            img_file = rep_dir / rel_img
            assert img_file.is_file() and img_file.stat().st_size > 1000


class TestArchivedReportsIntegrity:
    def test_regenerated_phase1_and_phase2_reports_embed_all_required_figures(self) -> None:
        proj_root = find_project_root()
        rep_dir = proj_root / "reports"
        p1_md = rep_dir / "phase1_report.md"
        p2_md = rep_dir / "phase2_reproduction_report.md"
        if not (p1_md.is_file() and p2_md.is_file()):
            pytest.skip("Archived reports not present in workspace")

        # Phase 1 embedded figures
        p1_imgs = _extract_markdown_image_paths(p1_md)
        for required in (
            "figures/paper/fig1_behavioural_zones.png",
            "figures/paper/fig1_3d_zones_live.png",
            "figures/paper/fig2_front_ranking.png",
            "figures/phase1/phase1_collective_states.png",
            "figures/phase1/phase1_perception_and_motion.png",
        ):
            assert required in p1_imgs, f"Missing {required} in {p1_md}"
        for rel in (*p1_imgs, *_extract_markdown_link_paths(p1_md)):
            if rel.startswith(("http://", "https://", "#")):
                continue
            target = rep_dir / rel
            assert target.is_file() and target.stat().st_size > 1000, f"Broken link in {p1_md}: {rel}"

        # Phase 2 embedded figures
        p2_imgs = _extract_markdown_image_paths(p2_md)
        for required in (
            "figures/paper/fig3_full_plate.png",
            "figures/paper/fig3_surfaces_ef.png",
            "figures/fig3/fig3_overview.png",
            "figures/paper/fig4_paper_ro4.png",
            "figures/paper/fig4_paper_ro5.png",
            "figures/fig4_path_controls.png",
            "figures/fig_noise_boundary_compare.png",
        ):
            assert required in p2_imgs, f"Missing {required} in {p2_md}"
        for rel in (*p2_imgs, *_extract_markdown_link_paths(p2_md)):
            if rel.startswith(("http://", "https://", "#")):
                continue
            target = rep_dir / rel
            assert target.is_file() and target.stat().st_size > 1000, f"Broken link in {p2_md}: {rel}"

        # Ensure orphaned preview file stays removed
        assert not (
            rep_dir / "figures" / "phase1" / "rep_highly_parallel_perception_preview.png"
        ).exists()
