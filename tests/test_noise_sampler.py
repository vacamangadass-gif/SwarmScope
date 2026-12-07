"""Black-box statistical tests for spherical angular noise samplers."""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy import stats

from swarmscope.behavior.noise import apply_spherical_noise, build_tangent_basis


class TestTangentAzimuthSignedGaussian:
    @pytest.mark.parametrize("sigma", [0.05, 0.2])
    @pytest.mark.parametrize(
        "d_raw",
        [
            [1.0, 0.0, 0.0],
            [0.3, -0.7, 0.64],
        ],
    )
    def test_rotational_symmetry_and_folded_normal_deviation(
        self, sigma: float, d_raw: list[float]
    ) -> None:
        n_samples = 8000
        d_unit = np.array(d_raw, dtype=np.float64)
        d_unit = d_unit / np.linalg.norm(d_unit)
        d_desired = np.tile(d_unit, (n_samples, 1))

        rng = np.random.default_rng(202601 + int(round(sigma * 1000)) + int(abs(d_raw[0]) * 10))
        d_noisy = apply_spherical_noise(
            d_desired,
            sigma_rad=sigma,
            noise_sampler="tangent_azimuth_signed_gaussian",
            rng=rng,
        )

        # Unit norm & finiteness
        assert np.all(np.isfinite(d_noisy))
        np.testing.assert_allclose(np.linalg.norm(d_noisy, axis=-1), 1.0, atol=1e-14)

        # Rotational symmetry around d_desired:
        # 1) Mean orthogonal projection is near zero
        dots = np.einsum("ik,ik->i", d_noisy, d_desired)
        perp = d_noisy - dots[:, None] * d_desired
        mean_perp_norm = float(np.linalg.norm(np.mean(perp, axis=0)))
        assert mean_perp_norm < 5.0 * sigma / math.sqrt(n_samples)

        # 2) Azimuth angles in tangent plane (t1, t2) are Uniform(0, 2*pi)
        t1, t2 = build_tangent_basis(d_unit[None, :])
        proj1 = perp @ t1[0]
        proj2 = perp @ t2[0]
        nonzero = np.hypot(proj1, proj2) > 1.0e-12
        azimuth = np.mod(np.arctan2(proj2[nonzero], proj1[nonzero]), 2.0 * math.pi)
        ks_az = stats.kstest(azimuth, "uniform", args=(0.0, 2.0 * math.pi))
        assert ks_az.pvalue > 0.01

        # Empirical angular deviation arccos(d_desired . d_noisy) ~ |N(0, sigma^2)|
        delta_psi = np.arccos(np.clip(dots, -1.0, 1.0))
        expected_mean = sigma * math.sqrt(2.0 / math.pi)
        expected_std = sigma * math.sqrt(1.0 - 2.0 / math.pi)
        se_mean = expected_std / math.sqrt(n_samples)

        assert float(np.mean(delta_psi)) == pytest.approx(expected_mean, abs=5.0 * se_mean)
        assert float(np.std(delta_psi, ddof=1)) == pytest.approx(expected_std, rel=0.05)

        ks_mag = stats.kstest(delta_psi, "foldnorm", args=(0.0, 0.0, sigma))
        assert ks_mag.pvalue > 0.01


class TestZeroNoiseAndAlternativeSampler:
    @pytest.mark.parametrize(
        "sampler",
        ["tangent_azimuth_signed_gaussian", "tangent_2d_gaussian"],
    )
    def test_zero_sigma_produces_exact_identity(self, sampler: str) -> None:
        d_raw = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.2, -0.5, 0.84],
            ],
            dtype=np.float64,
        )
        d_desired = d_raw / np.linalg.norm(d_raw, axis=-1, keepdims=True)

        # With rng=None
        out_no_rng = apply_spherical_noise(
            d_desired, sigma_rad=0.0, noise_sampler=sampler, rng=None
        )
        np.testing.assert_allclose(out_no_rng, d_desired, atol=1e-15)

        # With rng provided
        rng = np.random.default_rng(77)
        out_with_rng = apply_spherical_noise(
            d_desired, sigma_rad=0.0, noise_sampler=sampler, rng=rng
        )
        np.testing.assert_allclose(out_with_rng, d_desired, atol=1e-15)

    def test_tangent_2d_gaussian_properties_and_second_moment_vs_primary(self) -> None:
        n_samples = 12000
        sigma = 0.05
        d_unit = np.array([0.4, 0.5, -0.7681145747868608], dtype=np.float64)
        d_unit = d_unit / np.linalg.norm(d_unit)
        d_desired = np.tile(d_unit, (n_samples, 1))

        rng_primary = np.random.default_rng(9001)
        rng_2d = np.random.default_rng(9002)

        noisy_primary = apply_spherical_noise(
            d_desired,
            sigma_rad=sigma,
            noise_sampler="tangent_azimuth_signed_gaussian",
            rng=rng_primary,
        )
        noisy_2d = apply_spherical_noise(
            d_desired,
            sigma_rad=sigma,
            noise_sampler="tangent_2d_gaussian",
            rng=rng_2d,
        )

        # Unit norm & valid distribution
        assert np.all(np.isfinite(noisy_2d))
        np.testing.assert_allclose(np.linalg.norm(noisy_2d, axis=-1), 1.0, atol=1e-14)

        dots_2d = np.einsum("ik,ik->i", noisy_2d, d_desired)
        perp_2d = noisy_2d - dots_2d[:, None] * d_desired
        t1, t2 = build_tangent_basis(d_unit[None, :])
        az_2d = np.mod(np.arctan2(perp_2d @ t2[0], perp_2d @ t1[0]), 2.0 * math.pi)
        assert stats.kstest(az_2d, "uniform", args=(0.0, 2.0 * math.pi)).pvalue > 0.01

        # Second moment comparison: E[Delta_psi^2] ~ sigma^2 (primary) vs ~ 2 * sigma^2 (2D tangent)
        psi_primary = np.arccos(np.clip(np.einsum("ik,ik->i", noisy_primary, d_desired), -1.0, 1.0))
        psi_2d = np.arccos(np.clip(dots_2d, -1.0, 1.0))

        second_moment_primary = float(np.mean(psi_primary ** 2))
        second_moment_2d = float(np.mean(psi_2d ** 2))

        assert second_moment_primary == pytest.approx(sigma ** 2, rel=0.06)
        assert second_moment_2d == pytest.approx(2.0 * (sigma ** 2), rel=0.06)
        assert second_moment_2d / second_moment_primary == pytest.approx(2.0, rel=0.10)
