"""Unit tests for Couzin (2002) Fig. 3(E-F), Fig. 4(A-B), controls panel, compositor, and plots.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from swarmscope.visualization.paper_fig3_fig4 import (
    _compute_regime_label_coords,
    _extract_surface_grid,
    compose_fig3_full_plate,
    plot_fig3_surfaces,
    plot_fig4_controls_panel,
    plot_fig4_paper,
)
from swarmscope.visualization.plots import (
    plot_fig3_heatmaps,
    plot_fig4_hysteresis,
    plot_noise_boundary_compare,
    plot_parallel_comparison,
    plot_time_series,
    plot_torus_radial_density,
)


def _assert_nonblank_png(path: Path) -> Image.Image:
    assert path.is_file(), f"Missing output PNG: {path}"
    assert path.stat().st_size > 2000, f"PNG suspiciously small: {path} ({path.stat().st_size} bytes)"
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)
    assert arr.std() > 5.0, f"PNG appears blank or uniform: {path}"
    return img


def _make_synthetic_fig3_grid() -> pd.DataFrame:
    rows = []
    for dro in range(0, 16):
        for dra in range(0, 16):
            split_prob = 0.9 if (dro + dra) <= 6 else 0.05
            split_gt50 = split_prob > 0.5
            if split_gt50:
                state = "fragmented"
                p_val, m_val = np.nan, np.nan
            elif dro == 0:
                state = "swarm"
                p_val, m_val = 0.18, 0.20
            elif dro in (2, 3) and dra >= 8:
                state = "torus"
                p_val, m_val = 0.22, 0.72
            elif dro <= 6:
                state = "dynamic_parallel"
                p_val, m_val = 0.98, 0.02
            else:
                state = "highly_parallel"
                p_val, m_val = 0.995, 0.06
            rows.append(
                {
                    "delta_r_o": float(dro),
                    "delta_r_a": float(dra),
                    "split_probability": split_prob,
                    "split_mask_gt50": split_gt50,
                    "n_non_frag": 0 if split_gt50 else 28,
                    "P_cond": p_val,
                    "M_cond": m_val,
                    "M_raw_cond": (m_val * 6.0) if np.isfinite(m_val) else np.nan,
                    "P_uncond": 0.1 if split_gt50 else p_val,
                    "M_uncond": 0.1 if split_gt50 else m_val,
                    "dominant_state": state,
                }
            )
    return pd.DataFrame(rows)


def _make_synthetic_fig4_stats(ro_max: float = 5.0) -> tuple[dict, dict]:
    ro_vals = np.arange(1.0, ro_max + 1e-9, 0.5)
    rows = []
    for ro in ro_vals:
        p_inc = 0.20 if ro < 4.0 else (0.75 if ro == 4.0 else 0.99)
        m_inc = 0.20 + 0.18 * (ro - 1.0) if ro < 4.0 else (0.30 if ro == 4.0 else 0.01)
        m_inc = min(m_inc, 0.78)
        rows.append(
            {
                "branch": "increasing",
                "r_o": float(ro),
                "n_paths": 5,
                "P_mean": p_inc,
                "P_se": 0.03,
                "P_ci_low": max(0.0, p_inc - 0.06),
                "P_ci_high": min(1.0, p_inc + 0.06),
                "M_mean": m_inc,
                "M_se": 0.03,
                "M_ci_low": max(0.0, m_inc - 0.06),
                "M_ci_high": min(1.0, m_inc + 0.06),
            }
        )
        p_dec = 0.18 if ro <= 1.0 else (0.85 if ro == 1.5 else 0.99)
        m_dec = 0.22 if ro <= 1.0 else (0.12 if ro == 1.5 else 0.02)
        rows.append(
            {
                "branch": "decreasing",
                "r_o": float(ro),
                "n_paths": 5,
                "P_mean": p_dec,
                "P_se": 0.03,
                "P_ci_low": max(0.0, p_dec - 0.06),
                "P_ci_high": min(1.0, p_dec + 0.06),
                "M_mean": m_dec,
                "M_se": 0.02,
                "M_ci_low": max(0.0, m_dec - 0.04),
                "M_ci_high": min(1.0, m_dec + 0.04),
            }
        )
    curve_df = pd.DataFrame(rows)
    hyst_stats = {
        "n_paths": 5,
        "branch_curve_df": curve_df,
        "loop_area": {
            "P_signed_mean": -1.85,
            "P_signed_se": 0.14,
            "P_signed_ci_low": -2.10,
            "P_signed_ci_high": -1.60,
            "M_signed_mean": 1.42,
            "M_signed_se": 0.11,
            "M_signed_ci_low": 1.20,
            "M_signed_ci_high": 1.65,
        },
        "paired_at_ro2": {
            "r_o_evaluated": 2.0,
            "delta_P_dec_minus_inc_mean": 0.79,
            "delta_P_dec_minus_inc_ci_low": 0.65,
            "delta_P_dec_minus_inc_ci_high": 0.90,
            "delta_M_inc_minus_dec_mean": 0.36,
            "delta_M_inc_minus_dec_ci_low": 0.22,
            "delta_M_inc_minus_dec_ci_high": 0.48,
        },
    }
    restarts_df = pd.DataFrame(
        [
            {
                "r_o": float(ro),
                "P_mean": 0.22 if ro < 3.5 else 0.70,
                "P_se": 0.04,
                "M_mean": 0.55 if ro < 3.5 else 0.25,
                "M_se": 0.04,
            }
            for ro in ro_vals
        ]
    )
    controls_stats = {
        "restarts_df": restarts_df,
        "dwell2x": {
            "branch_curve_df": curve_df.copy(),
            "loop_area": {
                "P_signed_mean": -1.70,
                "P_signed_ci_low": -1.95,
                "P_signed_ci_high": -1.45,
                "M_signed_mean": 1.35,
                "M_signed_ci_low": 1.12,
                "M_signed_ci_high": 1.58,
            },
        },
        "paired_dwell_comparison": {
            "n_paired_paths": 5,
            "abs_area_P_shrinkage_mean": 0.15,
            "abs_area_P_shrinkage_ci_low": -0.05,
            "abs_area_P_shrinkage_ci_high": 0.35,
            "abs_area_M_shrinkage_mean": 0.07,
            "abs_area_M_shrinkage_ci_low": -0.10,
            "abs_area_M_shrinkage_ci_high": 0.24,
        },
    }
    return hyst_stats, controls_stats


class TestPaperFig3Surfaces:
    def test_extract_surface_grid_zeros_split_gt50_cells(self) -> None:
        grid_df = _make_synthetic_fig3_grid()
        # Even if a split cell has a finite P_cond value, >50% split must be set to 0.0
        grid_df.loc[(grid_df["delta_r_o"] == 1.0) & (grid_df["delta_r_a"] == 1.0), "P_cond"] = 0.88
        dro, dra, z_mat, mask = _extract_surface_grid(grid_df, "P_cond")
        assert dro.shape == (16,)
        assert dra.shape == (16,)
        assert z_mat.shape == (16, 16)
        assert mask.sum() > 0
        np.testing.assert_array_equal(z_mat[mask], np.zeros(int(mask.sum())))
        assert z_mat[12, 12] == pytest.approx(0.995)

    def test_plot_fig3_surfaces_generates_individual_and_combined_pngs(self, tmp_path: Path) -> None:
        grid_df = _make_synthetic_fig3_grid()
        out = plot_fig3_surfaces(grid_df, tmp_path, dpi=140)
        assert set(out.keys()) == {
            "fig3_E_surface_P.png",
            "fig3_F_surface_M.png",
            "fig3_surfaces_ef.png",
        }
        img_e = _assert_nonblank_png(out["fig3_E_surface_P.png"])
        img_f = _assert_nonblank_png(out["fig3_F_surface_M.png"])
        img_ef = _assert_nonblank_png(out["fig3_surfaces_ef.png"])
        assert img_ef.width > img_ef.height
        assert img_ef.width > img_e.width
        assert img_ef.width > img_f.width

    def test_regime_label_coords_handles_missing_dominant_state(self) -> None:
        grid_df = _make_synthetic_fig3_grid().drop(columns=["dominant_state"])
        dro, dra, z_mat, _ = _extract_surface_grid(grid_df, "M_cond")
        coords = _compute_regime_label_coords(grid_df, dro, dra, z_mat, is_momentum=True)
        assert set(coords.keys()) == {"a", "b", "c", "d", "e"}
        for dro_c, dra_c, z_c in coords.values():
            assert 0.0 <= dro_c <= 15.0
            assert 0.0 <= dra_c <= 15.0
            assert 0.0 <= z_c <= 1.1


class TestPaperFig4AndControls:
    def test_plot_fig4_paper_stacked_monochrome_and_custom_ticks(self, tmp_path: Path) -> None:
        hyst_stats, _ = _make_synthetic_fig4_stats(ro_max=5.0)
        out_path = tmp_path / "fig4_paper.png"
        returned = plot_fig4_paper(
            hyst_stats,
            out_path,
            title="Couzin Fig. 4 Reproduction",
            ro_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5],
            dpi=150,
        )
        assert returned == out_path
        img = _assert_nonblank_png(out_path)
        # Stacked (A) over (B) must be portrait
        assert img.height > img.width
        # Strictly monochrome (R == G == B within antialiasing tolerance)
        arr = np.asarray(img, dtype=np.int16)
        chroma = np.maximum(np.abs(arr[:, :, 0] - arr[:, :, 1]), np.abs(arr[:, :, 1] - arr[:, :, 2]))
        assert int(chroma.max()) <= 5

    def test_plot_fig4_paper_accepts_json_records_and_empty_stats(self, tmp_path: Path) -> None:
        hyst_stats, _ = _make_synthetic_fig4_stats(ro_max=4.0)
        json_like = {
            "branch_curve": hyst_stats["branch_curve_df"].to_dict(orient="records"),
        }
        p_json = plot_fig4_paper(json_like, tmp_path / "fig4_from_json.png", dpi=120)
        _assert_nonblank_png(p_json)

        p_empty = plot_fig4_paper({}, tmp_path / "fig4_empty.png", dpi=120)
        _assert_nonblank_png(p_empty)

    def test_plot_fig4_controls_panel_with_and_without_controls(self, tmp_path: Path) -> None:
        hyst_stats, controls_stats = _make_synthetic_fig4_stats(ro_max=4.0)
        p_full = plot_fig4_controls_panel(
            hyst_stats, controls_stats, tmp_path / "fig4_controls.png", dpi=140
        )
        img = _assert_nonblank_png(p_full)
        assert img.width > img.height

        p_none = plot_fig4_controls_panel(
            hyst_stats, None, tmp_path / "fig4_controls_none.png", dpi=120
        )
        _assert_nonblank_png(p_none)


class TestFig3FullPlateCompositor:
    def test_compose_fig3_full_plate_stacks_ad_over_ef(self, tmp_path: Path) -> None:
        grid_df = _make_synthetic_fig3_grid()
        surfs = plot_fig3_surfaces(grid_df, tmp_path / "surfs", dpi=120)

        # Create a synthetic non-blank (A-D) top plate image
        ad_path = tmp_path / "mock_ad.png"
        ad_arr = np.full((620, 760, 3), 255, dtype=np.uint8)
        ad_arr[40:580, 40:720] = 220
        ad_arr[80:260, 80:340] = 40
        ad_arr[80:260, 420:680] = 60
        ad_arr[320:540, 80:340] = 80
        ad_arr[320:540, 420:680] = 100
        Image.fromarray(ad_arr).save(ad_path)

        out_path = tmp_path / "fig3_full_plate.png"
        res = compose_fig3_full_plate(
            ad_path,
            surfs["fig3_E_surface_P.png"],
            surfs["fig3_F_surface_M.png"],
            out_path,
        )
        assert res == out_path
        plate = _assert_nonblank_png(out_path)
        assert plate.height > 620
        assert plate.width >= 760
        # Both top half (A-D) and bottom band (E-F) must contain non-white ink
        arr = np.asarray(plate)
        top_ink = (arr[: plate.height // 2] < 240).mean()
        bot_ink = (arr[plate.height // 2 :] < 240).mean()
        assert top_ink > 0.05
        assert bot_ink > 0.02


class TestPlotsBackwardsCompatibility:
    def test_all_refactored_plots_functions_generate_valid_pngs(self, tmp_path: Path) -> None:
        grid_df = _make_synthetic_fig3_grid()
        hm = plot_fig3_heatmaps(grid_df, tmp_path / "fig3")
        assert set(hm.keys()) == {
            "fig3_P.png",
            "fig3_M.png",
            "fig3_M_raw.png",
            "fig3_split_prob.png",
            "fig3_n_non_frag.png",
            "fig3_overview.png",
        }
        for p in hm.values():
            _assert_nonblank_png(p)

        hyst_stats, controls_stats = _make_synthetic_fig4_stats(ro_max=4.0)
        p_hyst = plot_fig4_hysteresis(
            hyst_stats, tmp_path / "fig4_hysteresis.png", controls_stats=controls_stats
        )
        img_h = _assert_nonblank_png(p_hyst)
        assert img_h.height > img_h.width

        ts_df = pd.DataFrame(
            {
                "step": np.arange(0, 51, dtype=float),
                "P": np.linspace(0.2, 0.99, 51),
                "M": np.linspace(0.1, 0.75, 51),
                "M_raw": np.linspace(0.5, 4.2, 51),
                "Rg": np.linspace(2.5, 6.2, 51),
                "K": np.ones(51),
                "L": np.ones(51),
            }
        )
        _assert_nonblank_png(
            plot_time_series(ts_df, tmp_path / "ts.png", steady_window_steps=15, title="Test TS")
        )

        radial = {
            "valid": True,
            "bin_centers": np.array([0.25, 0.75, 1.25, 1.75, 2.25]),
            "density_pdf": np.array([0.01, 0.12, 0.38, 0.34, 0.15]),
            "bin_width": 0.5,
            "r_core": 0.5,
            "core_emptiness_frac_mean": 0.005,
        }
        _assert_nonblank_png(plot_torus_radial_density(radial, tmp_path / "radial.png"))

        par_data = {
            "dynamic_parallel": {
                "turnover_mean": 0.083,
                "turnover_se": 0.002,
                "Rg_cv_mean": 0.014,
                "Rg_cv_se": 0.001,
            },
            "highly_parallel": {
                "turnover_mean": 0.041,
                "turnover_se": 0.001,
                "Rg_cv_mean": 0.0013,
                "Rg_cv_se": 0.0002,
            },
        }
        _assert_nonblank_png(plot_parallel_comparison(par_data, tmp_path / "parallel.png"))

        noise_df = pd.DataFrame(
            {
                "r_o": [1.0, 2.0, 3.0, 4.0],
                "P_azimuth_mean": [0.18, 0.20, 0.19, 0.58],
                "P_2d_mean": [0.17, 0.19, 0.18, 0.60],
                "M_azimuth_mean": [0.20, 0.38, 0.72, 0.46],
                "M_2d_mean": [0.19, 0.39, 0.71, 0.44],
                "Delta_P_mean": [-0.01, -0.01, -0.01, 0.02],
                "Delta_P_ci_low": [-0.03, -0.03, -0.03, -0.08],
                "Delta_P_ci_high": [0.01, 0.01, 0.01, 0.12],
                "Delta_M_mean": [-0.01, 0.01, -0.01, -0.02],
                "Delta_M_ci_low": [-0.04, -0.02, -0.03, -0.10],
                "Delta_M_ci_high": [0.02, 0.04, 0.01, 0.06],
            }
        )
        _assert_nonblank_png(plot_noise_boundary_compare(noise_df, tmp_path / "noise.png"))
