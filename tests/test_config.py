"""Black-box tests for Hydra composition, unit conversions, and load-time validation."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import pytest

from swarmscope.config import ConfigValidationError, validate_and_resolve_config
from tests.conftest import compose_raw_dict, compose_resolved


class TestExperimentConfigComposition:
    @pytest.mark.parametrize(
        ("exp_name", "expected_kind", "expected_steps", "expected_seeds", "expected_mode", "expected_policy"),
        [
            ("fig3_pilot", "pilot", 500, 3, "zone_width", "representative_full"),
            ("phase1_coarse", "grid_sweep", 5000, 5, "zone_width", "sweep_compact"),
            ("phase1_formal", "candidate_formal", 5000, 30, "zone_width", "sweep_compact"),
            ("fig3_grid", "grid_sweep", 5000, 30, "zone_width", "sweep_compact"),
            ("fig4_hysteresis", "hysteresis", 50000, 15, "fixed_outer_radius", "sweep_compact"),
            ("fig4_path_controls", "path_controls", 2000, 15, "fixed_outer_radius", "sweep_compact"),
            ("noise_boundary_compare", "noise_compare", 5000, 30, "fixed_outer_radius", "sweep_compact"),
        ],
    )
    def test_all_seven_experiments_compose_and_resolve(
        self,
        exp_name: str,
        expected_kind: str,
        expected_steps: int,
        expected_seeds: int,
        expected_mode: str,
        expected_policy: str,
    ) -> None:
        resolved = compose_resolved([f"experiment={exp_name}"])
        assert resolved.experiment.name == exp_name
        assert resolved.experiment.kind == expected_kind
        assert resolved.experiment.steps == expected_steps
        assert resolved.experiment.num_seeds == expected_seeds
        assert resolved.model.radius_mode == expected_mode
        assert resolved.output.storage_policy == expected_policy
        assert resolved.backend.precision == "float64"

    def test_couzin2002_baseline_canonical_values(self) -> None:
        resolved = compose_resolved(["experiment=fig3_pilot"])
        m = resolved.model
        assert m.N == 100
        assert m.r_r == pytest.approx(1.0)
        assert m.delta_r_o == pytest.approx(2.0)
        assert m.delta_r_a == pytest.approx(11.0)
        assert m.r_o == pytest.approx(3.0)
        assert m.r_a == pytest.approx(14.0)
        assert m.alpha_deg == pytest.approx(270.0)
        assert m.alpha_rad == pytest.approx(1.5 * math.pi)
        assert m.speed == pytest.approx(3.0)
        assert m.dt == pytest.approx(0.1)
        assert m.theta_rad_per_s == pytest.approx(math.radians(40.0))
        assert m.sigma_rad == pytest.approx(0.05)
        assert m.noise_sampler == "tangent_azimuth_signed_gaussian"

    def test_fig3_grid_and_fig4_hysteresis_specific_fields(self) -> None:
        fig3 = compose_resolved(["experiment=fig3_grid"])
        assert len(fig3.experiment.extra["delta_r_o_values"]) == 16
        assert len(fig3.experiment.extra["delta_r_a_values"]) == 16
        assert fig3.experiment.extra["delta_r_o_values"][0] == 0.0
        assert fig3.experiment.extra["delta_r_o_values"][-1] == 15.0

        fig4 = compose_resolved(["experiment=fig4_hysteresis"])
        assert fig4.model.r_r == pytest.approx(1.0)
        assert fig4.model.r_o == pytest.approx(1.0)
        assert fig4.model.r_a == pytest.approx(14.0)
        assert fig4.model.delta_r_o == pytest.approx(0.0)
        assert fig4.model.delta_r_a == pytest.approx(13.0)
        assert fig4.experiment.extra["r_o_min"] == pytest.approx(1.0)
        assert fig4.experiment.extra["r_o_max"] == pytest.approx(4.0)
        assert fig4.experiment.extra["r_o_step"] == pytest.approx(0.25)
        assert fig4.experiment.extra["steps_per_segment"] == 2000
        assert fig4.experiment.extra["num_paths"] == 15

    def test_jax_backend_override_resolves(self) -> None:
        resolved = compose_resolved(["experiment=fig3_pilot", "backend=jax"])
        assert resolved.backend.name == "jax"
        assert resolved.backend.precision == "float64"
        assert resolved.backend.vmap_batch_size == 30


class TestUnitConversions:
    def test_explicit_unit_conversions_zone_width(self, baseline_raw_config: dict[str, Any]) -> None:
        raw = deepcopy(baseline_raw_config)
        raw["model"]["units"] = {
            "length_unit": "body_lengths",
            "length_scale": 2.0,
            "time_unit": "ms",
            "angle_unit": "rad",
            "noise_unit": "deg",
        }
        # Configured values in the non-default units
        raw["model"]["r_r"] = 1.5
        raw["model"]["delta_r_o"] = 2.5
        raw["model"]["delta_r_a"] = 4.0
        raw["model"]["r_o"] = None
        raw["model"]["r_a"] = None
        raw["model"]["dt"] = 100.0  # 100 ms = 0.1 s
        raw["model"]["speed"] = 0.003  # 0.003 * 2.0 / 1e-3 = 6.0 canonical length/s
        raw["model"]["theta"] = 0.001  # 0.001 rad/ms = 1.0 rad/s
        raw["model"]["alpha"] = 1.5 * math.pi  # rad -> 270 deg
        raw["model"]["sigma"] = 18.0  # deg -> pi/10 rad
        raw["initialization"]["sphere_radius"] = 3.0  # -> 6.0 canonical
        raw["analysis"]["diagnostic_radius"] = 2.5  # -> 5.0 canonical

        resolved = validate_and_resolve_config(raw)
        m = resolved.model
        assert m.r_r == pytest.approx(3.0)
        assert m.delta_r_o == pytest.approx(5.0)
        assert m.delta_r_a == pytest.approx(8.0)
        assert m.r_o == pytest.approx(8.0)
        assert m.r_a == pytest.approx(16.0)
        assert m.dt == pytest.approx(0.1)
        assert m.speed == pytest.approx(6.0)
        assert m.theta_rad_per_s == pytest.approx(1.0)
        assert m.alpha_rad == pytest.approx(1.5 * math.pi)
        assert m.alpha_deg == pytest.approx(270.0)
        assert m.sigma_rad == pytest.approx(math.radians(18.0))
        assert resolved.initialization.sphere_radius == pytest.approx(6.0)
        assert resolved.analysis.diagnostic_radius == pytest.approx(5.0)

    def test_explicit_unit_conversions_fixed_outer_radius(self) -> None:
        raw = compose_raw_dict(["experiment=fig4_hysteresis"])
        raw["model"]["units"]["length_scale"] = 2.0
        raw["model"]["units"]["time_unit"] = "ms"
        raw["model"]["units"]["angle_unit"] = "rad"
        raw["model"]["units"]["noise_unit"] = "deg"
        raw["model"]["r_r"] = 1.0
        raw["model"]["r_o"] = 2.5
        raw["model"]["r_a"] = 7.0
        raw["model"]["dt"] = 50.0  # 0.05 s
        raw["model"]["speed"] = 0.002  # 0.002 * 2 / 1e-3 = 4.0
        raw["model"]["theta"] = 0.002  # 2.0 rad/s
        raw["model"]["alpha"] = math.pi
        raw["model"]["sigma"] = 9.0

        resolved = validate_and_resolve_config(raw)
        m = resolved.model
        assert m.r_r == pytest.approx(2.0)
        assert m.r_o == pytest.approx(5.0)
        assert m.r_a == pytest.approx(14.0)
        assert m.delta_r_o == pytest.approx(3.0)
        assert m.delta_r_a == pytest.approx(9.0)
        assert m.dt == pytest.approx(0.05)
        assert m.speed == pytest.approx(4.0)
        assert m.theta_rad_per_s == pytest.approx(2.0)
        assert m.alpha_rad == pytest.approx(math.pi)
        assert m.sigma_rad == pytest.approx(math.radians(9.0))


class TestConfigValidationErrors:
    def test_zone_width_rejects_non_null_outer_radii(self, baseline_raw_config: dict[str, Any]) -> None:
        for field_name, val in [("r_o", 3.0), ("r_a", 14.0)]:
            raw = deepcopy(baseline_raw_config)
            raw["model"]["radius_mode"] = "zone_width"
            raw["model"][field_name] = val
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

        for field_name in ("delta_r_o", "delta_r_a"):
            raw = deepcopy(baseline_raw_config)
            raw["model"]["radius_mode"] = "zone_width"
            raw["model"][field_name] = None
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

    def test_fixed_outer_radius_rejects_non_null_zone_widths(self) -> None:
        base = compose_raw_dict(["experiment=fig4_hysteresis"])
        for field_name, val in [("delta_r_o", 1.0), ("delta_r_a", 5.0)]:
            raw = deepcopy(base)
            raw["model"][field_name] = val
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

        for field_name in ("r_o", "r_a"):
            raw = deepcopy(base)
            raw["model"][field_name] = None
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

    def test_radius_ordering_and_sign_violations(self, baseline_raw_config: dict[str, Any]) -> None:
        # fixed_outer_radius: r_o < r_r and r_a < r_o
        fixed_base = compose_raw_dict(["experiment=fig4_hysteresis"])
        raw_ro_lt_rr = deepcopy(fixed_base)
        raw_ro_lt_rr["model"]["r_o"] = 0.5
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw_ro_lt_rr)

        raw_ra_lt_ro = deepcopy(fixed_base)
        raw_ra_lt_ro["model"]["r_o"] = 5.0
        raw_ra_lt_ro["model"]["r_a"] = 4.0
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw_ra_lt_ro)

        raw_neg_rr_fixed = deepcopy(fixed_base)
        raw_neg_rr_fixed["model"]["r_r"] = -0.1
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw_neg_rr_fixed)

        # zone_width: delta_r_o < 0, delta_r_a < 0, r_r < 0
        for field_name in ("r_r", "delta_r_o", "delta_r_a"):
            raw = deepcopy(baseline_raw_config)
            raw["model"][field_name] = -1.0e-6
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

    def test_angle_bounds_and_boundary_valid(self, baseline_raw_config: dict[str, Any]) -> None:
        for bad_alpha in (-0.01, 360.01):
            raw = deepcopy(baseline_raw_config)
            raw["model"]["alpha"] = bad_alpha
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

        # Radian unit out of bounds
        raw_rad = deepcopy(baseline_raw_config)
        raw_rad["model"]["units"]["angle_unit"] = "rad"
        raw_rad["model"]["alpha"] = 2.0 * math.pi + 0.01
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw_rad)

        # Boundary values 0 and 360 are valid
        for ok_alpha in (0.0, 360.0):
            raw_ok = deepcopy(baseline_raw_config)
            raw_ok["model"]["alpha"] = ok_alpha
            resolved = validate_and_resolve_config(raw_ok)
            assert resolved.model.alpha_deg == pytest.approx(ok_alpha)

    @pytest.mark.parametrize(
        ("section", "key", "bad_value"),
        [
            ("model", "theta", 0.0),
            ("model", "theta", -10.0),
            ("model", "sigma", -1.0e-5),
            ("model", "dt", 0.0),
            ("model", "dt", -0.1),
            ("model", "speed", -0.01),
            ("model", "N", 0),
            ("model", "N", -5),
            ("model", "N", True),
            ("model", "N", 10.5),
            ("model", "radius_mode", "hybrid"),
            ("model", "noise_sampler", "gaussian_3d"),
            ("experiment", "num_seeds", 0),
            ("experiment", "num_seeds", -1),
            ("experiment", "steps", -1),
            ("backend", "precision", "float32"),
            ("backend", "precision", "bfloat16"),
            ("backend", "name", "torch"),
            ("backend", "vmap_batch_size", 0),
            ("output", "storage_policy", "all_frames"),
            ("initialization", "sphere_radius", 0.0),
            ("initialization", "max_attempts", 0),
            ("analysis", "diagnostic_radius", 0.0),
            ("analysis", "steady_window_steps", 0),
            ("analysis", "turnover_lag_steps", 0),
            ("analysis", "turnover_knn", 0),
        ],
    )
    def test_scalar_and_enum_validation_failures(
        self,
        baseline_raw_config: dict[str, Any],
        section: str,
        key: str,
        bad_value: Any,
    ) -> None:
        raw = deepcopy(baseline_raw_config)
        raw[section][key] = bad_value
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw)

    def test_zero_speed_and_zero_sigma_are_valid(self, baseline_raw_config: dict[str, Any]) -> None:
        raw = deepcopy(baseline_raw_config)
        raw["model"]["speed"] = 0.0
        raw["model"]["sigma"] = 0.0
        resolved = validate_and_resolve_config(raw)
        assert resolved.model.speed == 0.0
        assert resolved.model.sigma_rad == 0.0

    @pytest.mark.parametrize("bad_nonfinite", [float("nan"), float("inf"), float("-inf")])
    def test_nan_and_inf_radii_and_params_rejected(
        self, baseline_raw_config: dict[str, Any], bad_nonfinite: float
    ) -> None:
        for field_name in ("r_r", "delta_r_o", "delta_r_a", "alpha", "theta", "sigma", "dt", "speed"):
            raw = deepcopy(baseline_raw_config)
            raw["model"][field_name] = bad_nonfinite
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

        fixed_base = compose_raw_dict(["experiment=fig4_hysteresis"])
        for field_name in ("r_r", "r_o", "r_a"):
            raw = deepcopy(fixed_base)
            raw["model"][field_name] = bad_nonfinite
            with pytest.raises(ConfigValidationError):
                validate_and_resolve_config(raw)

        raw_ls = deepcopy(baseline_raw_config)
        raw_ls["model"]["units"]["length_scale"] = bad_nonfinite
        with pytest.raises(ConfigValidationError):
            validate_and_resolve_config(raw_ls)
