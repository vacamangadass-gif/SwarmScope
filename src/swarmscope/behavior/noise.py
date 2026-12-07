"""Deterministic orthonormal tangent basis and spherical angular noise samplers."""

from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray


def build_tangent_basis(
    d_hat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct a deterministic orthonormal tangent basis (t1, t2) orthogonal to d_hat."""
    d_arr = np.asarray(d_hat, dtype=np.float64)
    n = d_arr.shape[0]
    min_idx = np.argmin(np.abs(d_arr), axis=-1)
    e_min = np.zeros_like(d_arr)
    e_min[np.arange(n), min_idx] = 1.0

    cross1 = np.cross(d_arr, e_min)
    norm1 = np.linalg.norm(cross1, axis=-1)
    safe_norm1 = np.where(norm1 > 1.0e-15, norm1, 1.0)
    t1 = cross1 / safe_norm1[:, None]

    cross2 = np.cross(d_arr, t1)
    norm2 = np.linalg.norm(cross2, axis=-1)
    safe_norm2 = np.where(norm2 > 1.0e-15, norm2, 1.0)
    t2 = cross2 / safe_norm2[:, None]
    return t1, t2


def sample_noise_params(
    n_agents: int,
    sigma_rad: float | NDArray[np.float64],
    noise_sampler: str,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw raw spherical noise parameters from `rng` for one simulation step."""
    sigma_arr = np.broadcast_to(np.asarray(sigma_rad, dtype=np.float64), (n_agents,))
    if noise_sampler == "tangent_azimuth_signed_gaussian":
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_agents)
        delta = np.where(
            sigma_arr > 0.0,
            rng.normal(0.0, np.where(sigma_arr > 0.0, sigma_arr, 1.0), size=n_agents),
            0.0,
        )
        return phi.astype(np.float64), delta.astype(np.float64)
    if noise_sampler == "tangent_2d_gaussian":
        scale = np.where(sigma_arr > 0.0, sigma_arr, 1.0)
        z1 = np.where(sigma_arr > 0.0, rng.normal(0.0, scale, size=n_agents), 0.0)
        z2 = np.where(sigma_arr > 0.0, rng.normal(0.0, scale, size=n_agents), 0.0)
        return z1.astype(np.float64), z2.astype(np.float64)
    raise ValueError(f"Unsupported noise_sampler: {noise_sampler!r}")


def _unpack_noise_samples(
    noise_samples: Any, n_agents: int, noise_sampler: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(noise_samples, dict):
        if noise_sampler == "tangent_azimuth_signed_gaussian":
            a = np.asarray(noise_samples["phi"], dtype=np.float64)
            b = np.asarray(noise_samples["delta"], dtype=np.float64)
        elif noise_sampler == "tangent_2d_gaussian":
            a = np.asarray(noise_samples["z1"], dtype=np.float64)
            b = np.asarray(noise_samples["z2"], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported noise_sampler: {noise_sampler!r}")
    elif isinstance(noise_samples, tuple) and len(noise_samples) == 2:
        a = np.asarray(noise_samples[0], dtype=np.float64)
        b = np.asarray(noise_samples[1], dtype=np.float64)
    else:
        arr = np.asarray(noise_samples, dtype=np.float64)
        if arr.shape != (n_agents, 2):
            raise ValueError(
                f"noise_samples array must have shape ({n_agents}, 2), got {arr.shape}"
            )
        a, b = arr[:, 0], arr[:, 1]

    if a.shape != (n_agents,) or b.shape != (n_agents,):
        raise ValueError(
            f"Unpacked noise_samples must have shape ({n_agents},), got {a.shape} and {b.shape}"
        )
    return a, b


def apply_spherical_noise(
    d_desired: NDArray[np.float64],
    sigma_rad: float | NDArray[np.float64],
    noise_sampler: str = "tangent_azimuth_signed_gaussian",
    rng: np.random.Generator | None = None,
    noise_samples: Any = None,
) -> NDArray[np.float64]:
    """Perturb unit desired directions `d_desired` using the configured spherical noise model."""
    d_arr = np.asarray(d_desired, dtype=np.float64)
    n = d_arr.shape[0]
    sigma_arr = np.broadcast_to(np.asarray(sigma_rad, dtype=np.float64), (n,))

    if noise_samples is not None:
        a, b = _unpack_noise_samples(noise_samples, n, noise_sampler)
    elif rng is not None:
        a, b = sample_noise_params(n, sigma_arr, noise_sampler, rng)
    elif np.all(sigma_arr == 0.0):
        norms = np.linalg.norm(d_arr, axis=-1, keepdims=True)
        return d_arr / np.where(norms > 1.0e-15, norms, 1.0)
    else:
        raise ValueError(
            "noise_rng must be provided when sigma_rad > 0 and noise_samples is None"
        )

    t1, t2 = build_tangent_basis(d_arr)
    if noise_sampler == "tangent_azimuth_signed_gaussian":
        w_hat = np.cos(a)[:, None] * t1 + np.sin(a)[:, None] * t2
        raw = np.cos(b)[:, None] * d_arr + np.sin(b)[:, None] * w_hat
    elif noise_sampler == "tangent_2d_gaussian":
        raw = d_arr + a[:, None] * t1 + b[:, None] * t2
    else:
        raise ValueError(f"Unsupported noise_sampler: {noise_sampler!r}")

    norms = np.linalg.norm(raw, axis=-1)
    safe_norms = np.where(norms > 1.0e-15, norms, 1.0)
    return raw / safe_norms[:, None]
