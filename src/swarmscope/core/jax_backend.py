"""float64 JAX backend: jit/lax.scan/vmap Couzin (2002) kernel, metrics, and chunked rollout."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import lax
import numpy as np
from numpy.typing import NDArray

from swarmscope.config import ResolvedConfig, ResolvedModelConfig
from swarmscope.core.integrator import RingBufferState
from swarmscope.core.state import RunStats, StepParams, SwarmState

if jnp.zeros(1).dtype != jnp.float64:
    raise RuntimeError(
        f"JAX x64 mode failed to initialize: expected float64, got {jnp.zeros(1).dtype}"
    )

_SAMPLER_AZIMUTH_ID = 0
_SAMPLER_2D_ID = 1


def sampler_name_to_id(noise_sampler: str) -> int:
    if noise_sampler == "tangent_azimuth_signed_gaussian":
        return _SAMPLER_AZIMUTH_ID
    if noise_sampler == "tangent_2d_gaussian":
        return _SAMPLER_2D_ID
    raise ValueError(f"Unsupported noise_sampler: {noise_sampler!r}")


def resolve_jax_device(device: str = "auto") -> jax.Device:
    """Resolve target JAX device gracefully for 'auto', 'cpu', or 'gpu'/'cuda'."""
    req = str(device).lower().strip()
    if req == "auto":
        try:
            gpu_devices = jax.devices("gpu")
            if gpu_devices:
                return gpu_devices[0]
        except RuntimeError:
            pass
        cpu_devices = jax.devices("cpu")
        if not cpu_devices:
            raise RuntimeError("No JAX CPU devices available")
        return cpu_devices[0]
    if req == "cpu":
        cpu_devices = jax.devices("cpu")
        if not cpu_devices:
            raise RuntimeError("Requested JAX CPU device, but none available")
        return cpu_devices[0]
    if req in {"gpu", "cuda"}:
        try:
            gpu_devices = jax.devices("gpu")
        except RuntimeError as exc:
            raise RuntimeError("Requested JAX GPU device, but CUDA/GPU backend is unavailable") from exc
        if not gpu_devices:
            raise RuntimeError("Requested JAX GPU device, but no GPU devices were found")
        return gpu_devices[0]
    raise ValueError(f"Unsupported device specification: {device!r}")


def derive_jax_keys(master_seed: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Derive 3 independent JAX PRNG keys: (init_key, base_noise_key, ext_key)."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError(f"master_seed must be a non-negative integer, got {master_seed!r}")
    root_key = jax.random.key(master_seed)
    keys = jax.random.split(root_key, 3)
    return keys[0], keys[1], keys[2]


def serialize_jax_key(key: jax.Array) -> NDArray[np.uint32]:
    """Serialize a JAX PRNG key to a pickle-free uint32 NumPy array."""
    return np.asarray(jax.random.key_data(key), dtype=np.uint32)


def deserialize_jax_key(key_data: NDArray[np.uint32] | jax.Array) -> jax.Array:
    """Restore a JAX PRNG key from uint32 key data."""
    arr = jnp.asarray(key_data, dtype=jnp.uint32)
    return jax.random.wrap_key_data(arr)


def _safe_norm(vec: jax.Array, axis: int = -1) -> jax.Array:
    sq = jnp.sum(vec * vec, axis=axis)
    return jnp.sqrt(jnp.where(sq > 0.0, sq, 0.0))


def _safe_normalize(vec: jax.Array, thresh: float = 1.0e-15, axis: int = -1) -> jax.Array:
    norms = _safe_norm(vec, axis=axis)
    safe_norms = jnp.where(norms > thresh, norms, 1.0)
    return vec / jnp.expand_dims(safe_norms, axis=axis)


def _build_tangent_basis_jax(d_hat: jax.Array) -> tuple[jax.Array, jax.Array]:
    min_idx = jnp.argmin(jnp.abs(d_hat), axis=-1)
    e_min = jax.nn.one_hot(min_idx, 3, dtype=jnp.float64)
    cross1 = jnp.cross(d_hat, e_min)
    t1 = _safe_normalize(cross1, thresh=1.0e-15, axis=-1)
    cross2 = jnp.cross(d_hat, t1)
    t2 = _safe_normalize(cross2, thresh=1.0e-15, axis=-1)
    return t1, t2


def _sample_noise_params_jax(
    key: jax.Array,
    n_agents: int,
    sigma_arr: jax.Array,
    sampler_id: int,
) -> tuple[jax.Array, jax.Array]:
    k1, k2 = jax.random.split(key, 2)
    if sampler_id == _SAMPLER_AZIMUTH_ID:
        phi = jax.random.uniform(
            k1, shape=(n_agents,), dtype=jnp.float64, minval=0.0, maxval=2.0 * jnp.pi
        )
        z = jax.random.normal(k2, shape=(n_agents,), dtype=jnp.float64)
        delta = jnp.where(sigma_arr > 0.0, z * sigma_arr, 0.0)
        return phi, delta
    z1 = jax.random.normal(k1, shape=(n_agents,), dtype=jnp.float64)
    z2 = jax.random.normal(k2, shape=(n_agents,), dtype=jnp.float64)
    a = jnp.where(sigma_arr > 0.0, z1 * sigma_arr, 0.0)
    b = jnp.where(sigma_arr > 0.0, z2 * sigma_arr, 0.0)
    return a, b


def _step_couzin2002_jax_core(
    x: jax.Array,
    u: jax.Array,
    r_r: jax.Array,
    r_o: jax.Array,
    r_a: jax.Array,
    delta_r_o: jax.Array,
    delta_r_a: jax.Array,
    alpha_rad: jax.Array,
    speed: jax.Array,
    theta_rad_per_s: jax.Array,
    sigma_rad: jax.Array,
    dt: float,
    sampler_id: int,
    noise_a: jax.Array,
    noise_b: jax.Array,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    n = x.shape[0]
    r_r_arr = jnp.broadcast_to(jnp.asarray(r_r, dtype=jnp.float64), (n,))
    r_o_arr = jnp.broadcast_to(jnp.asarray(r_o, dtype=jnp.float64), (n,))
    r_a_arr = jnp.broadcast_to(jnp.asarray(r_a, dtype=jnp.float64), (n,))
    dro_arr = jnp.broadcast_to(jnp.asarray(delta_r_o, dtype=jnp.float64), (n,))
    dra_arr = jnp.broadcast_to(jnp.asarray(delta_r_a, dtype=jnp.float64), (n,))
    alpha_arr = jnp.broadcast_to(jnp.asarray(alpha_rad, dtype=jnp.float64), (n,))
    speed_arr = jnp.broadcast_to(jnp.asarray(speed, dtype=jnp.float64), (n,))
    theta_arr = jnp.broadcast_to(jnp.asarray(theta_rad_per_s, dtype=jnp.float64), (n,))
    _ = jnp.broadcast_to(jnp.asarray(sigma_rad, dtype=jnp.float64), (n,))

    # 1. Pairwise geometry & blind zone (safe denominators: never divide by zero)
    dx = x[None, :, :] - x[:, None, :]
    d = _safe_norm(dx, axis=-1)

    non_self = ~jnp.eye(n, dtype=bool)
    coincident_mask = non_self & (d < 1.0e-12)
    valid_dir = non_self & (d >= 1.0e-12)
    safe_d = jnp.where(valid_dir, d, 1.0)
    e = jnp.where(valid_dir[:, :, None], dx / safe_d[:, :, None], 0.0)
    coincidence_events = jnp.sum(coincident_mask, dtype=jnp.int64) // 2

    dot = jnp.clip(jnp.einsum("ik,ijk->ij", u, e), -1.0, 1.0)
    cos_half_alpha = jnp.cos(0.5 * alpha_arr)[:, None]
    visible_mask = valid_dir & (dot >= cos_half_alpha)

    # 2. Repulsion priority (omnidirectional)
    r_r_col = r_r_arr[:, None]
    r_o_col = r_o_arr[:, None]
    r_a_col = r_a_arr[:, None]
    dro_col = dro_arr[:, None]
    dra_col = dra_arr[:, None]

    M_r = non_self & (d < r_r_col)
    M_o = visible_mask & (dro_col > 0.0) & (d >= r_r_col) & (d < r_o_col)
    M_a = visible_mask & (dra_col > 0.0) & (d >= r_o_col) & (d <= r_a_col)

    # 3. Social force combination & zero-vector fallback
    n_r = jnp.sum(M_r, axis=1, dtype=jnp.int64)
    n_o = jnp.sum(M_o, axis=1, dtype=jnp.int64)
    n_a = jnp.sum(M_a, axis=1, dtype=jnp.int64)

    d_r = -jnp.einsum("ij,ijk->ik", M_r.astype(jnp.float64), e)
    O = jnp.einsum("ij,jk->ik", M_o.astype(jnp.float64), u)
    A = jnp.einsum("ij,ijk->ik", M_a.astype(jnp.float64), e)

    has_r = (n_r > 0)[:, None]
    has_o = (n_o > 0)[:, None]
    has_a = (n_a > 0)[:, None]

    align_attract = jnp.where(
        has_o & has_a,
        0.5 * (O + A),
        jnp.where(has_o, O, jnp.where(has_a, A, 0.0)),
    )
    d_social = jnp.where(has_r, d_r, align_attract)

    social_norms = _safe_norm(d_social, axis=-1)
    has_signal = social_norms > 1.0e-12
    safe_social_norms = jnp.where(has_signal, social_norms, 1.0)
    d_desired = jnp.where(has_signal[:, None], d_social / safe_social_norms[:, None], u)

    # 5. Spherical angular noise perturbation
    t1, t2 = _build_tangent_basis_jax(d_desired)
    if sampler_id == _SAMPLER_AZIMUTH_ID:
        w_hat = jnp.cos(noise_a)[:, None] * t1 + jnp.sin(noise_a)[:, None] * t2
        raw_noisy = jnp.cos(noise_b)[:, None] * d_desired + jnp.sin(noise_b)[:, None] * w_hat
    else:
        raw_noisy = d_desired + noise_a[:, None] * t1 + noise_b[:, None] * t2
    d_noisy = _safe_normalize(raw_noisy, thresh=1.0e-15, axis=-1)

    # 6. Max turn-rate clamping & synchronous position update
    psi_max = theta_arr * jnp.asarray(dt, dtype=jnp.float64)
    cross_vec = jnp.cross(u, d_noisy)
    cross_norm = _safe_norm(cross_vec, axis=-1)
    dot_ud = jnp.clip(jnp.einsum("ik,ik->i", u, d_noisy), -1.0, 1.0)
    psi = jnp.arctan2(cross_norm, dot_ud)
    clamped_mask = psi > psi_max

    min_idx_u = jnp.argmin(jnp.abs(u), axis=-1)
    e_min_u = jax.nn.one_hot(min_idx_u, 3, dtype=jnp.float64)
    perp_raw = jnp.cross(u, e_min_u)
    perp_axis = _safe_normalize(perp_raw, thresh=1.0e-15, axis=-1)

    has_cross = cross_norm > 1.0e-12
    safe_cross_norm = jnp.where(has_cross, cross_norm, 1.0)
    a_hat = jnp.where(has_cross[:, None], cross_vec / safe_cross_norm[:, None], perp_axis)

    psi_max_col = psi_max[:, None]
    rotated_raw = jnp.cos(psi_max_col) * u + jnp.sin(psi_max_col) * jnp.cross(a_hat, u)
    rotated = _safe_normalize(rotated_raw, thresh=1.0e-15, axis=-1)

    u_next = jnp.where(clamped_mask[:, None], rotated, d_noisy)
    u_next = _safe_normalize(u_next, thresh=1.0e-15, axis=-1)
    x_next = x + (speed_arr * jnp.asarray(dt, dtype=jnp.float64))[:, None] * u_next

    diag = {
        "d_r": d_r,
        "O": O,
        "A": A,
        "d_social": d_social,
        "d_desired": d_desired,
        "d_noisy": d_noisy,
        "M_r": M_r,
        "M_o": M_o,
        "M_a": M_a,
        "visible_mask": visible_mask,
        "n_r": n_r,
        "n_o": n_o,
        "n_a": n_a,
        "coincident_mask": coincident_mask,
        "coincidence_events": coincidence_events,
        "turn_angles": psi,
        "clamped_mask": clamped_mask,
    }
    return x_next, u_next, diag


_step_couzin2002_jit_azimuth = jax.jit(_step_couzin2002_jax_core, static_argnames=("sampler_id",))
_step_couzin2002_jit_2d = jax.jit(_step_couzin2002_jax_core, static_argnames=("sampler_id",))


def _unpack_noise_samples_jax(
    noise_samples: Any, n_agents: int, noise_sampler: str
) -> tuple[jax.Array, jax.Array]:
    if isinstance(noise_samples, dict):
        if noise_sampler == "tangent_azimuth_signed_gaussian":
            a = jnp.asarray(noise_samples["phi"], dtype=jnp.float64)
            b = jnp.asarray(noise_samples["delta"], dtype=jnp.float64)
        elif noise_sampler == "tangent_2d_gaussian":
            a = jnp.asarray(noise_samples["z1"], dtype=jnp.float64)
            b = jnp.asarray(noise_samples["z2"], dtype=jnp.float64)
        else:
            raise ValueError(f"Unsupported noise_sampler: {noise_sampler!r}")
    elif isinstance(noise_samples, tuple) and len(noise_samples) == 2:
        a = jnp.asarray(noise_samples[0], dtype=jnp.float64)
        b = jnp.asarray(noise_samples[1], dtype=jnp.float64)
    else:
        arr = jnp.asarray(noise_samples, dtype=jnp.float64)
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


def step_couzin2002_jax(
    x: jax.Array | NDArray[np.float64],
    u: jax.Array | NDArray[np.float64],
    *,
    r_r: float | jax.Array | NDArray[np.float64],
    r_o: float | jax.Array | NDArray[np.float64],
    r_a: float | jax.Array | NDArray[np.float64],
    delta_r_o: float | jax.Array | NDArray[np.float64] | None = None,
    delta_r_a: float | jax.Array | NDArray[np.float64] | None = None,
    alpha_rad: float | jax.Array | NDArray[np.float64],
    speed: float | jax.Array | NDArray[np.float64],
    theta_rad_per_s: float | jax.Array | NDArray[np.float64],
    sigma_rad: float | jax.Array | NDArray[np.float64],
    dt: float = 0.1,
    noise_sampler: str = "tangent_azimuth_signed_gaussian",
    noise_key: jax.Array | None = None,
    noise_samples: Any = None,
    return_diagnostics: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Execute one float64 JIT-compiled Couzin (2002) step in JAX."""
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    n = x_arr.shape[0]

    r_r_arr = jnp.broadcast_to(jnp.asarray(r_r, dtype=jnp.float64), (n,))
    r_o_arr = jnp.broadcast_to(jnp.asarray(r_o, dtype=jnp.float64), (n,))
    r_a_arr = jnp.broadcast_to(jnp.asarray(r_a, dtype=jnp.float64), (n,))
    dro_arr = (
        r_o_arr - r_r_arr
        if delta_r_o is None
        else jnp.broadcast_to(jnp.asarray(delta_r_o, dtype=jnp.float64), (n,))
    )
    dra_arr = (
        r_a_arr - r_o_arr
        if delta_r_a is None
        else jnp.broadcast_to(jnp.asarray(delta_r_a, dtype=jnp.float64), (n,))
    )
    alpha_arr = jnp.broadcast_to(jnp.asarray(alpha_rad, dtype=jnp.float64), (n,))
    speed_arr = jnp.broadcast_to(jnp.asarray(speed, dtype=jnp.float64), (n,))
    theta_arr = jnp.broadcast_to(jnp.asarray(theta_rad_per_s, dtype=jnp.float64), (n,))
    sigma_arr = jnp.broadcast_to(jnp.asarray(sigma_rad, dtype=jnp.float64), (n,))

    sampler_id = sampler_name_to_id(noise_sampler)
    if noise_samples is not None:
        noise_a, noise_b = _unpack_noise_samples_jax(noise_samples, n, noise_sampler)
    elif noise_key is not None:
        noise_a, noise_b = _sample_noise_params_jax(noise_key, n, sigma_arr, sampler_id)
    elif bool(jnp.all(sigma_arr == 0.0)):
        noise_a = jnp.zeros((n,), dtype=jnp.float64)
        noise_b = jnp.zeros((n,), dtype=jnp.float64)
    else:
        raise ValueError(
            "noise_key must be provided when sigma_rad > 0 and noise_samples is None"
        )

    jit_fn = (
        _step_couzin2002_jit_azimuth
        if sampler_id == _SAMPLER_AZIMUTH_ID
        else _step_couzin2002_jit_2d
    )
    x_next, u_next, diag = jit_fn(
        x_arr,
        u_arr,
        r_r_arr,
        r_o_arr,
        r_a_arr,
        dro_arr,
        dra_arr,
        alpha_arr,
        speed_arr,
        theta_arr,
        sigma_arr,
        float(dt),
        sampler_id,
        noise_a,
        noise_b,
    )
    if return_diagnostics:
        return x_next, u_next, diag
    return x_next, u_next


def _connected_components_jax(adj_sym: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute exact (K, L) purely in JAX via transitive closure squaring.

    `adj_sym` is symmetric boolean (N, N) with True on diagonal.
    In ceil(log2(N)) boolean matrix squarings, `reach` equals the exact connected
    component relation, supporting jit and vmap with fixed loop bounds.
    """
    n = adj_sym.shape[0]
    reach = adj_sym | jnp.eye(n, dtype=bool)
    n_iter = max(1, (n - 1).bit_length())
    for _ in range(n_iter):
        reach_i32 = reach.astype(jnp.int32)
        reach = (reach_i32 @ reach_i32) > 0

    comp_rep = jnp.argmax(reach, axis=1)
    k_count = jnp.sum(comp_rep == jnp.arange(n, dtype=comp_rep.dtype), dtype=jnp.int64)
    comp_sizes = jnp.sum(reach, axis=1, dtype=jnp.int64)
    largest_frac = jnp.max(comp_sizes).astype(jnp.float64) / float(n)
    return k_count, largest_frac


def _step_metrics_jax_core(
    x: jax.Array,
    u: jax.Array,
    r_r: jax.Array,
    r_o: jax.Array,
    r_a: jax.Array,
    alpha_rad: jax.Array,
    delta_r_o: jax.Array,
    delta_r_a: jax.Array,
    diag_radius: float,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    n = x.shape[0]
    n_f = float(n)

    # Order parameters P, M, M_raw
    p_val = jnp.clip(_safe_norm(jnp.sum(u, axis=0), axis=0) / n_f, 0.0, 1.0)
    centroid = jnp.mean(x, axis=0)
    q = x - centroid
    q_norms = _safe_norm(q, axis=-1)
    q_valid = q_norms > 1.0e-12
    safe_q_norms = jnp.where(q_valid, q_norms, 1.0)
    q_hat = jnp.where(q_valid[:, None], q / safe_q_norms[:, None], 0.0)

    omega = jnp.sum(jnp.cross(q_hat, u), axis=0)
    m_val = jnp.clip(_safe_norm(omega, axis=0) / n_f, 0.0, 1.0)
    m_raw = _safe_norm(jnp.sum(jnp.cross(q, u), axis=0), axis=0) / n_f

    # Spatial Rg and local diagnostic density
    rg_val = jnp.sqrt(jnp.mean(jnp.sum(q * q, axis=-1)))

    dx = x[None, :, :] - x[:, None, :]
    d = _safe_norm(dx, axis=-1)
    non_self = ~jnp.eye(n, dtype=bool)
    n_diag = jnp.sum(non_self & (d <= diag_radius), axis=1, dtype=jnp.int64)
    sphere_vol = (4.0 / 3.0) * math.pi * (diag_radius ** 3)
    rho_diag_mean = jnp.mean(n_diag.astype(jnp.float64) / sphere_vol)

    # Perception connectivity: k_vis_mean, K, L
    r_r_arr = jnp.broadcast_to(jnp.asarray(r_r, dtype=jnp.float64), (n,))[:, None]
    r_o_arr = jnp.broadcast_to(jnp.asarray(r_o, dtype=jnp.float64), (n,))[:, None]
    r_a_arr = jnp.broadcast_to(jnp.asarray(r_a, dtype=jnp.float64), (n,))[:, None]
    alpha_arr = jnp.broadcast_to(jnp.asarray(alpha_rad, dtype=jnp.float64), (n,))[:, None]
    dro_arr = jnp.broadcast_to(jnp.asarray(delta_r_o, dtype=jnp.float64), (n,))[:, None]
    dra_arr = jnp.broadcast_to(jnp.asarray(delta_r_a, dtype=jnp.float64), (n,))[:, None]

    valid_dir = non_self & (d >= 1.0e-12)
    safe_d = jnp.where(valid_dir, d, 1.0)
    e = jnp.where(valid_dir[:, :, None], dx / safe_d[:, :, None], 0.0)
    dot = jnp.clip(jnp.einsum("ik,ijk->ij", u, e), -1.0, 1.0)
    visible_mask = valid_dir & (dot >= jnp.cos(0.5 * alpha_arr))

    M_r = non_self & (d < r_r_arr)
    M_o = visible_mask & (dro_arr > 0.0) & (d >= r_r_arr) & (d < r_o_arr)
    M_a = visible_mask & (dra_arr > 0.0) & (d >= r_o_arr) & (d <= r_a_arr)

    detect = M_r | M_o | M_a
    k_vis = jnp.sum(detect, axis=1, dtype=jnp.int64)
    k_vis_mean = jnp.mean(k_vis.astype(jnp.float64))

    adj_sym = detect | detect.T | jnp.eye(n, dtype=bool)
    k_count, largest_frac = _connected_components_jax(adj_sym)

    return p_val, m_val, m_raw, rg_val, rho_diag_mean, k_vis_mean, k_count, largest_frac


_step_metrics_jit = jax.jit(_step_metrics_jax_core)


def step_metrics_jax(
    x: jax.Array | NDArray[np.float64],
    u: jax.Array | NDArray[np.float64],
    r_r: float | jax.Array | NDArray[np.float64],
    r_o: float | jax.Array | NDArray[np.float64],
    r_a: float | jax.Array | NDArray[np.float64],
    alpha_rad: float | jax.Array | NDArray[np.float64],
    delta_r_o: float | jax.Array | NDArray[np.float64],
    delta_r_a: float | jax.Array | NDArray[np.float64],
    diag_radius: float = 2.0,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute (P, M, M_raw, Rg, rho_diag_mean, k_vis_mean, K, L) purely in float64 JAX."""
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    return _step_metrics_jit(
        x_arr,
        u_arr,
        jnp.asarray(r_r, dtype=jnp.float64),
        jnp.asarray(r_o, dtype=jnp.float64),
        jnp.asarray(r_a, dtype=jnp.float64),
        jnp.asarray(alpha_rad, dtype=jnp.float64),
        jnp.asarray(delta_r_o, dtype=jnp.float64),
        jnp.asarray(delta_r_a, dtype=jnp.float64),
        float(diag_radius),
    )


class JaxRingBuffer(NamedTuple):
    """JAX pytree ring buffer state for fixed-lag turnover and group heading drift."""

    x_hist: jax.Array  # (L, N, 3)
    d_group_hat_hist: jax.Array  # (L, 3)
    valid_mask: jax.Array  # (L,) bool
    turnover_sum: jax.Array  # () float64
    heading_drift_sum: jax.Array  # () float64
    turnover_count: jax.Array  # () int64


def create_jax_ring_buffer(lag_steps: int, n_agents: int) -> JaxRingBuffer:
    return JaxRingBuffer(
        x_hist=jnp.zeros((int(lag_steps), int(n_agents), 3), dtype=jnp.float64),
        d_group_hat_hist=jnp.zeros((int(lag_steps), 3), dtype=jnp.float64),
        valid_mask=jnp.zeros((int(lag_steps),), dtype=bool),
        turnover_sum=jnp.asarray(0.0, dtype=jnp.float64),
        heading_drift_sum=jnp.asarray(0.0, dtype=jnp.float64),
        turnover_count=jnp.asarray(0, dtype=jnp.int64),
    )


def ring_buffer_to_numpy(rb: JaxRingBuffer, lag_steps: int, knn: int, n_agents: int) -> RingBufferState:
    eff_knn = 0 if n_agents <= 1 else min(int(knn), n_agents - 1)
    return RingBufferState(
        lag_steps=int(lag_steps),
        x_hist=np.asarray(rb.x_hist, dtype=np.float64),
        d_group_hat_hist=np.asarray(rb.d_group_hat_hist, dtype=np.float64),
        valid_mask=np.asarray(rb.valid_mask, dtype=bool),
        turnover_sum=float(rb.turnover_sum),
        heading_drift_sum=float(rb.heading_drift_sum),
        turnover_count=int(rb.turnover_count),
        effective_knn=eff_knn,
    )


def ring_buffer_from_numpy(rb: RingBufferState) -> JaxRingBuffer:
    return JaxRingBuffer(
        x_hist=jnp.asarray(rb.x_hist, dtype=jnp.float64),
        d_group_hat_hist=jnp.asarray(rb.d_group_hat_hist, dtype=jnp.float64),
        valid_mask=jnp.asarray(rb.valid_mask, dtype=bool),
        turnover_sum=jnp.asarray(rb.turnover_sum, dtype=jnp.float64),
        heading_drift_sum=jnp.asarray(rb.heading_drift_sum, dtype=jnp.float64),
        turnover_count=jnp.asarray(rb.turnover_count, dtype=jnp.int64),
    )


def _group_heading_unit_jax(u: jax.Array) -> jax.Array:
    u_sum = jnp.sum(u, axis=0)
    norm = _safe_norm(u_sum, axis=0)
    has_dir = norm > 1.0e-12
    safe_norm = jnp.where(has_dir, norm, 1.0)
    return jnp.where(has_dir, u_sum / safe_norm, 0.0)


def _compute_lag_turnover_and_drift_jax(
    x_prev: jax.Array,
    x_curr: jax.Array,
    d_group_prev: jax.Array,
    d_group_curr: jax.Array,
    k_eff: int,
) -> tuple[jax.Array, jax.Array]:
    n = x_curr.shape[0]
    if n <= 1 or k_eff <= 0:
        prev_norm = _safe_norm(d_group_prev, axis=0)
        curr_norm = _safe_norm(d_group_curr, axis=0)
        both_valid = (prev_norm > 1.0e-12) & (curr_norm > 1.0e-12)
        cos_ang = jnp.clip(jnp.dot(d_group_prev, d_group_curr), -1.0, 1.0)
        drift = jnp.where(both_valid, jnp.arccos(cos_ang), 0.0)
        return jnp.asarray(0.0, dtype=jnp.float64), drift

    eye_inf = jnp.where(jnp.eye(n, dtype=bool), jnp.inf, 0.0)

    dx_prev = x_prev[None, :, :] - x_prev[:, None, :]
    d_prev = _safe_norm(dx_prev, axis=-1) + eye_inf
    nn_prev = jnp.argsort(d_prev, axis=1, stable=True)[:, :k_eff]

    dx_curr = x_curr[None, :, :] - x_curr[:, None, :]
    d_curr = _safe_norm(dx_curr, axis=-1) + eye_inf
    nn_curr = jnp.argsort(d_curr, axis=1, stable=True)[:, :k_eff]

    matches = jnp.sum(nn_prev[:, :, None] == nn_curr[:, None, :], axis=(1, 2))
    turnover = jnp.mean(1.0 - (matches.astype(jnp.float64) / float(k_eff)))

    prev_norm = _safe_norm(d_group_prev, axis=0)
    curr_norm = _safe_norm(d_group_curr, axis=0)
    both_valid = (prev_norm > 1.0e-12) & (curr_norm > 1.0e-12)
    cos_ang = jnp.clip(jnp.dot(d_group_prev, d_group_curr), -1.0, 1.0)
    drift = jnp.where(both_valid, jnp.arccos(cos_ang), 0.0)
    return turnover, drift


def _scan_chunk_impl(
    x0: jax.Array,
    u0: jax.Array,
    rb0: JaxRingBuffer,
    start_step: jax.Array,
    base_noise_key: jax.Array,
    r_r: jax.Array,
    r_o: jax.Array,
    r_a: jax.Array,
    delta_r_o: jax.Array,
    delta_r_a: jax.Array,
    alpha_rad: float,
    speed: float,
    theta_rad_per_s: float,
    sigma_rad: float,
    dt: float,
    diag_radius: float,
    steady_start: int,
    steady_win: int,
    lag_steps: int,
    k_eff: int,
    metric_stride: int,
    sampler_id: int,
    chunk_steps: int,
    record_traj: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    JaxRingBuffer,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    n = x0.shape[0]
    r_r_vec = jnp.broadcast_to(jnp.asarray(r_r, dtype=jnp.float64), (n,))
    r_o_vec = jnp.broadcast_to(jnp.asarray(r_o, dtype=jnp.float64), (n,))
    r_a_vec = jnp.broadcast_to(jnp.asarray(r_a, dtype=jnp.float64), (n,))
    dro_vec = jnp.broadcast_to(jnp.asarray(delta_r_o, dtype=jnp.float64), (n,))
    dra_vec = jnp.broadcast_to(jnp.asarray(delta_r_a, dtype=jnp.float64), (n,))
    alpha_vec = jnp.full((n,), float(alpha_rad), dtype=jnp.float64)
    speed_vec = jnp.full((n,), float(speed), dtype=jnp.float64)
    theta_vec = jnp.full((n,), float(theta_rad_per_s), dtype=jnp.float64)
    sigma_vec = jnp.full((n,), float(sigma_rad), dtype=jnp.float64)

    # Initialize slot0 if not yet valid
    slot0 = start_step % lag_steps
    d_hat0 = _group_heading_unit_jax(u0)
    already_valid0 = rb0.valid_mask[slot0]
    rb_init = JaxRingBuffer(
        x_hist=jnp.where(already_valid0, rb0.x_hist, rb0.x_hist.at[slot0].set(x0)),
        d_group_hat_hist=jnp.where(
            already_valid0, rb0.d_group_hat_hist, rb0.d_group_hat_hist.at[slot0].set(d_hat0)
        ),
        valid_mask=rb0.valid_mask.at[slot0].set(True),
        turnover_sum=rb0.turnover_sum,
        heading_drift_sum=rb0.heading_drift_sum,
        turnover_count=rb0.turnover_count,
    )

    def body_fn(carry, local_idx):
        x_cur, u_cur, rb_cur, coinc_acc = carry
        t_before = start_step + local_idx
        step_key = jax.random.fold_in(base_noise_key, t_before)
        noise_a, noise_b = _sample_noise_params_jax(step_key, n, sigma_vec, sampler_id)

        x_next, u_next, diag = _step_couzin2002_jax_core(
            x_cur,
            u_cur,
            r_r_vec,
            r_o_vec,
            r_a_vec,
            dro_vec,
            dra_vec,
            alpha_vec,
            speed_vec,
            theta_vec,
            sigma_vec,
            dt,
            sampler_id,
            noise_a,
            noise_b,
        )
        coinc_acc_next = coinc_acc + diag["coincidence_events"]

        cur_t = t_before + 1
        prev_t = cur_t - lag_steps
        prev_slot = prev_t % lag_steps
        do_turnover = (
            (steady_win > lag_steps)
            & (cur_t >= steady_start + lag_steps)
            & (prev_t >= 0)
            & rb_cur.valid_mask[prev_slot]
            & (((cur_t - steady_start) % metric_stride) == 0)
        )
        d_curr = _group_heading_unit_jax(u_next)
        turn_val, drift_val = _compute_lag_turnover_and_drift_jax(
            rb_cur.x_hist[prev_slot],
            x_next,
            rb_cur.d_group_hat_hist[prev_slot],
            d_curr,
            k_eff,
        )
        cur_slot = cur_t % lag_steps
        rb_next = JaxRingBuffer(
            x_hist=rb_cur.x_hist.at[cur_slot].set(x_next),
            d_group_hat_hist=rb_cur.d_group_hat_hist.at[cur_slot].set(d_curr),
            valid_mask=rb_cur.valid_mask.at[cur_slot].set(True),
            turnover_sum=jnp.where(
                do_turnover, rb_cur.turnover_sum + turn_val, rb_cur.turnover_sum
            ),
            heading_drift_sum=jnp.where(
                do_turnover, rb_cur.heading_drift_sum + drift_val, rb_cur.heading_drift_sum
            ),
            turnover_count=jnp.where(
                do_turnover, rb_cur.turnover_count + 1, rb_cur.turnover_count
            ),
        )

        p_val, m_val, m_raw, rg_val, rho_mean, k_vis_mean, k_cnt, l_frac = _step_metrics_jax_core(
            x_next,
            u_next,
            r_r_vec,
            r_o_vec,
            r_a_vec,
            alpha_vec,
            dro_vec,
            dra_vec,
            diag_radius,
        )
        if record_traj:
            out_x = x_next
            out_u = u_next
        else:
            out_x = jnp.zeros((0, 0), dtype=jnp.float64)
            out_u = jnp.zeros((0, 0), dtype=jnp.float64)

        outputs = (
            cur_t,
            p_val,
            m_val,
            m_raw,
            rg_val,
            rho_mean,
            k_vis_mean,
            k_cnt,
            l_frac,
            out_x,
            out_u,
        )
        return (x_next, u_next, rb_next, coinc_acc_next), outputs

    init_carry = (x0, u0, rb_init, jnp.asarray(0, dtype=jnp.int64))
    (x_end, u_end, rb_end, total_coinc), scan_out = lax.scan(
        body_fn,
        init_carry,
        jnp.arange(chunk_steps, dtype=jnp.int64),
    )
    steps_arr, p_arr, m_arr, m_raw_arr, rg_arr, rho_arr, kvis_arr, k_arr, l_arr, x_hist_out, u_hist_out = scan_out
    return (
        x_end,
        u_end,
        rb_end,
        total_coinc,
        steps_arr,
        p_arr,
        m_arr,
        m_raw_arr,
        rg_arr,
        rho_arr,
        kvis_arr,
        k_arr,
        l_arr,
        x_hist_out,
        u_hist_out,
    )


_STATIC_CHUNK_ARGS = (
    "alpha_rad",
    "speed",
    "theta_rad_per_s",
    "sigma_rad",
    "dt",
    "diag_radius",
    "steady_start",
    "steady_win",
    "lag_steps",
    "k_eff",
    "metric_stride",
    "sampler_id",
    "chunk_steps",
    "record_traj",
)

_scan_chunk_jit = jax.jit(_scan_chunk_impl, static_argnames=_STATIC_CHUNK_ARGS)

_scan_chunk_vmap_jit = jax.jit(
    jax.vmap(
        _scan_chunk_impl,
        in_axes=(
            0,  # x0
            0,  # u0
            0,  # rb0
            None,  # start_step
            0,  # base_noise_key
            0,  # r_r
            0,  # r_o
            0,  # r_a
            0,  # delta_r_o
            0,  # delta_r_a
            None,  # alpha_rad
            None,  # speed
            None,  # theta_rad_per_s
            None,  # sigma_rad
            None,  # dt
            None,  # diag_radius
            None,  # steady_start
            None,  # steady_win
            None,  # lag_steps
            None,  # k_eff
            None,  # metric_stride
            None,  # sampler_id
            None,  # chunk_steps
            None,  # record_traj
        ),
    ),
    static_argnames=_STATIC_CHUNK_ARGS,
)


@dataclass(frozen=True)
class JaxRolloutResult:
    """Outputs of a single JAX rollout (compatible with NumPy RolloutResult + metrics table)."""

    final_state: SwarmState
    stats: RunStats
    ring_buffer: RingBufferState
    metrics: dict[str, NDArray[Any]]
    x_traj: NDArray[np.float64] | None = None
    u_traj: NDArray[np.float64] | None = None
    snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = field(
        default_factory=dict
    )
    keys: tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]] | None = None


def _resolve_rollout_params(
    cfg: ResolvedConfig | ResolvedModelConfig,
    *,
    steps: int | None,
    steady_window_steps: int | None,
    turnover_lag_steps: int | None,
    turnover_knn: int | None,
    diag_radius: float | None,
    checkpoint_stride: int | None,
    metric_stride: int | None,
) -> tuple[ResolvedModelConfig, int, int, int, int, float, int, int]:
    if isinstance(cfg, ResolvedConfig):
        model_cfg = cfg.model
        n_steps = cfg.experiment.steps if steps is None else int(steps)
        steady_win = (
            cfg.analysis.steady_window_steps
            if steady_window_steps is None
            else int(steady_window_steps)
        )
        lag_steps = (
            cfg.analysis.turnover_lag_steps
            if turnover_lag_steps is None
            else int(turnover_lag_steps)
        )
        knn = cfg.analysis.turnover_knn if turnover_knn is None else int(turnover_knn)
        diag_r = cfg.analysis.diagnostic_radius if diag_radius is None else float(diag_radius)
        c_stride = (
            cfg.backend.checkpoint_stride
            if checkpoint_stride is None
            else int(checkpoint_stride)
        )
        m_stride = cfg.output.metric_stride if metric_stride is None else int(metric_stride)
    else:
        model_cfg = cfg
        if steps is None:
            raise ValueError("steps must be provided when passing ResolvedModelConfig")
        n_steps = int(steps)
        steady_win = 1000 if steady_window_steps is None else int(steady_window_steps)
        lag_steps = 100 if turnover_lag_steps is None else int(turnover_lag_steps)
        knn = 6 if turnover_knn is None else int(turnover_knn)
        diag_r = 2.0 if diag_radius is None else float(diag_radius)
        c_stride = 1000 if checkpoint_stride is None else int(checkpoint_stride)
        m_stride = 1 if metric_stride is None else int(metric_stride)
    return model_cfg, n_steps, steady_win, lag_steps, knn, diag_r, c_stride, m_stride


def run_chunk_jax(
    x0: jax.Array | NDArray[np.float64],
    u0: jax.Array | NDArray[np.float64],
    model_cfg: ResolvedModelConfig,
    *,
    start_step: int,
    chunk_steps: int,
    base_noise_key: jax.Array,
    ring_buffer: JaxRingBuffer | RingBufferState | None = None,
    steady_start: int = 0,
    steady_window_steps: int = 1000,
    turnover_lag_steps: int = 100,
    turnover_knn: int = 6,
    diag_radius: float = 2.0,
    metric_stride: int = 1,
    record_traj: bool = False,
    device: str | jax.Device = "auto",
) -> tuple[
    jax.Array,
    jax.Array,
    JaxRingBuffer,
    int,
    dict[str, NDArray[Any]],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Execute a single JIT-compiled lax.scan chunk on the target device."""
    target_dev = resolve_jax_device(device) if isinstance(device, str) else device
    n_agents = int(x0.shape[0])
    k_eff = 0 if n_agents <= 1 else min(int(turnover_knn), n_agents - 1)
    sampler_id = sampler_name_to_id(model_cfg.noise_sampler)

    if ring_buffer is None:
        rb0 = create_jax_ring_buffer(turnover_lag_steps, n_agents)
    elif isinstance(ring_buffer, RingBufferState):
        rb0 = ring_buffer_from_numpy(ring_buffer)
    else:
        rb0 = ring_buffer

    with jax.default_device(target_dev):
        x0_dev = jax.device_put(jnp.asarray(x0, dtype=jnp.float64), target_dev)
        u0_dev = jax.device_put(jnp.asarray(u0, dtype=jnp.float64), target_dev)
        rb0_dev = jax.tree.map(lambda a: jax.device_put(a, target_dev), rb0)
        key_dev = jax.device_put(base_noise_key, target_dev)

        res = _scan_chunk_jit(
            x0_dev,
            u0_dev,
            rb0_dev,
            jnp.asarray(int(start_step), dtype=jnp.int64),
            key_dev,
            jnp.asarray(model_cfg.r_r, dtype=jnp.float64),
            jnp.asarray(model_cfg.r_o, dtype=jnp.float64),
            jnp.asarray(model_cfg.r_a, dtype=jnp.float64),
            jnp.asarray(model_cfg.delta_r_o, dtype=jnp.float64),
            jnp.asarray(model_cfg.delta_r_a, dtype=jnp.float64),
            float(model_cfg.alpha_rad),
            float(model_cfg.speed),
            float(model_cfg.theta_rad_per_s),
            float(model_cfg.sigma_rad),
            float(model_cfg.dt),
            float(diag_radius),
            int(steady_start),
            int(steady_window_steps),
            int(turnover_lag_steps),
            int(k_eff),
            int(metric_stride),
            int(sampler_id),
            int(chunk_steps),
            bool(record_traj),
        )

    (
        x_end,
        u_end,
        rb_end,
        total_coinc,
        steps_arr,
        p_arr,
        m_arr,
        m_raw_arr,
        rg_arr,
        rho_arr,
        kvis_arr,
        k_arr,
        l_arr,
        x_hist_out,
        u_hist_out,
    ) = res

    metrics = {
        "step": np.asarray(steps_arr, dtype=np.int64),
        "P": np.asarray(p_arr, dtype=np.float64),
        "M": np.asarray(m_arr, dtype=np.float64),
        "M_raw": np.asarray(m_raw_arr, dtype=np.float64),
        "Rg": np.asarray(rg_arr, dtype=np.float64),
        "rho_diag_mean": np.asarray(rho_arr, dtype=np.float64),
        "k_vis_mean": np.asarray(kvis_arr, dtype=np.float64),
        "K": np.asarray(k_arr, dtype=np.int64),
        "L": np.asarray(l_arr, dtype=np.float64),
    }
    x_chunk_traj = np.asarray(x_hist_out, dtype=np.float64) if record_traj else None
    u_chunk_traj = np.asarray(u_hist_out, dtype=np.float64) if record_traj else None
    return x_end, u_end, rb_end, int(total_coinc), metrics, x_chunk_traj, u_chunk_traj


def run_trajectory_jax(
    initial_state: SwarmState,
    cfg: ResolvedConfig | ResolvedModelConfig,
    *,
    master_seed: int | None = None,
    base_noise_key: jax.Array | None = None,
    steps: int | None = None,
    save_trajectories: bool = False,
    snapshot_steps: set[int] | None = None,
    steady_window_steps: int | None = None,
    turnover_lag_steps: int | None = None,
    turnover_knn: int | None = None,
    diag_radius: float | None = None,
    metric_stride: int | None = None,
    checkpoint_stride: int | None = None,
    ring_buffer: RingBufferState | JaxRingBuffer | None = None,
    total_target_step: int | None = None,
    device: str = "auto",
    on_chunk_complete: Callable[[int, SwarmState, RingBufferState, dict[str, NDArray[Any]]], None]
    | None = None,
) -> JaxRolloutResult:
    """Run a chunked JAX lax.scan trajectory with step-invariant RNG and lag ring buffer."""
    (
        model_cfg,
        n_steps,
        steady_win,
        lag_steps,
        knn,
        diag_r,
        c_stride,
        m_stride,
    ) = _resolve_rollout_params(
        cfg,
        steps=steps,
        steady_window_steps=steady_window_steps,
        turnover_lag_steps=turnover_lag_steps,
        turnover_knn=turnover_knn,
        diag_radius=diag_radius,
        checkpoint_stride=checkpoint_stride,
        metric_stride=metric_stride,
    )

    if base_noise_key is None:
        seed_val = (
            cfg.master_seed
            if (master_seed is None and isinstance(cfg, ResolvedConfig))
            else (0 if master_seed is None else int(master_seed))
        )
        init_key, base_noise_key, ext_key = derive_jax_keys(seed_val)
    else:
        init_key = jax.random.key(0)
        ext_key = jax.random.key(0)

    target_dev = resolve_jax_device(
        cfg.backend.device if (device == "auto" and isinstance(cfg, ResolvedConfig)) else device
    )

    state = initial_state.copy()
    n_agents = state.n_agents
    start_step = state.step
    end_step = start_step + n_steps if total_target_step is None else int(total_target_step)
    steady_start = max(0, end_step - steady_win)
    eff_knn = 0 if n_agents <= 1 else min(knn, n_agents - 1)

    if ring_buffer is None:
        rb_jax = create_jax_ring_buffer(lag_steps, n_agents)
    elif isinstance(ring_buffer, RingBufferState):
        rb_jax = ring_buffer_from_numpy(ring_buffer)
    else:
        rb_jax = ring_buffer

    # Initial frame metrics (at start_step, typically step 0)
    metric_chunks: list[dict[str, NDArray[Any]]] = []
    if start_step == 0:
        with jax.default_device(target_dev):
            p0, m0, m_raw0, rg0, rho0, kvis0, k0, l0 = step_metrics_jax(
                jnp.asarray(state.x, dtype=jnp.float64),
                jnp.asarray(state.u, dtype=jnp.float64),
                model_cfg.r_r,
                model_cfg.r_o,
                model_cfg.r_a,
                model_cfg.alpha_rad,
                model_cfg.delta_r_o,
                model_cfg.delta_r_a,
                diag_r,
            )
        metric_chunks.append(
            {
                "step": np.asarray([0], dtype=np.int64),
                "P": np.asarray([float(p0)], dtype=np.float64),
                "M": np.asarray([float(m0)], dtype=np.float64),
                "M_raw": np.asarray([float(m_raw0)], dtype=np.float64),
                "Rg": np.asarray([float(rg0)], dtype=np.float64),
                "rho_diag_mean": np.asarray([float(rho0)], dtype=np.float64),
                "k_vis_mean": np.asarray([float(kvis0)], dtype=np.float64),
                "K": np.asarray([int(k0)], dtype=np.int64),
                "L": np.asarray([float(l0)], dtype=np.float64),
            }
        )

    need_full_traj = bool(save_trajectories) or (snapshot_steps is not None and len(snapshot_steps) > 0)
    x_traj_parts: list[NDArray[np.float64]] = [state.x[None, :, :].copy()] if save_trajectories else []
    u_traj_parts: list[NDArray[np.float64]] = [state.u[None, :, :].copy()] if save_trajectories else []
    snapshots: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    if snapshot_steps is not None and state.step in snapshot_steps:
        snapshots[state.step] = (state.x.copy(), state.u.copy())

    x_cur = jnp.asarray(state.x, dtype=jnp.float64)
    u_cur = jnp.asarray(state.u, dtype=jnp.float64)
    cur_step = start_step
    remaining = n_steps
    total_coinc = 0

    while remaining > 0:
        c_steps = min(c_stride, remaining)
        x_cur, u_cur, rb_jax, c_coinc, chunk_metrics, x_chunk, u_chunk = run_chunk_jax(
            x_cur,
            u_cur,
            model_cfg,
            start_step=cur_step,
            chunk_steps=c_steps,
            base_noise_key=base_noise_key,
            ring_buffer=rb_jax,
            steady_start=steady_start,
            steady_window_steps=steady_win,
            turnover_lag_steps=lag_steps,
            turnover_knn=knn,
            diag_radius=diag_r,
            metric_stride=m_stride,
            record_traj=need_full_traj,
            device=target_dev,
        )
        total_coinc += c_coinc

        if save_trajectories and x_chunk is not None and u_chunk is not None:
            x_traj_parts.append(x_chunk)
            u_traj_parts.append(u_chunk)

        if snapshot_steps is not None and x_chunk is not None and u_chunk is not None:
            for offset in range(c_steps):
                t_val = cur_step + 1 + offset
                if t_val in snapshot_steps:
                    snapshots[t_val] = (x_chunk[offset].copy(), u_chunk[offset].copy())

        if m_stride > 1:
            keep = (chunk_metrics["step"] % m_stride) == 0
            chunk_metrics_filtered = {k: v[keep] for k, v in chunk_metrics.items()}
        else:
            chunk_metrics_filtered = chunk_metrics
        metric_chunks.append(chunk_metrics_filtered)

        cur_step += c_steps
        remaining -= c_steps

        if on_chunk_complete is not None:
            inter_state = SwarmState(
                x=np.asarray(x_cur, dtype=np.float64),
                u=np.asarray(u_cur, dtype=np.float64),
                step=cur_step,
                speeds=state.speeds.copy(),
            )
            inter_rb = ring_buffer_to_numpy(rb_jax, lag_steps, knn, n_agents)
            on_chunk_complete(cur_step, inter_state, inter_rb, chunk_metrics_filtered)

    all_metrics: dict[str, NDArray[Any]] = {}
    if metric_chunks:
        for key in metric_chunks[0]:
            all_metrics[key] = np.concatenate([mc[key] for mc in metric_chunks], axis=0)
    else:
        all_metrics = {
            "step": np.zeros(0, dtype=np.int64),
            "P": np.zeros(0, dtype=np.float64),
            "M": np.zeros(0, dtype=np.float64),
            "M_raw": np.zeros(0, dtype=np.float64),
            "Rg": np.zeros(0, dtype=np.float64),
            "rho_diag_mean": np.zeros(0, dtype=np.float64),
            "k_vis_mean": np.zeros(0, dtype=np.float64),
            "K": np.zeros(0, dtype=np.int64),
            "L": np.zeros(0, dtype=np.float64),
        }

    final_state = SwarmState(
        x=np.asarray(x_cur, dtype=np.float64),
        u=np.asarray(u_cur, dtype=np.float64),
        step=cur_step,
        speeds=state.speeds.copy(),
    )
    rb_np = ring_buffer_to_numpy(rb_jax, lag_steps, knn, n_agents)

    if rb_np.turnover_count > 0 and steady_win > lag_steps:
        turnover_win = rb_np.turnover_sum / float(rb_np.turnover_count)
        heading_drift_win = rb_np.heading_drift_sum / float(rb_np.turnover_count)
        turnover_valid = True
    else:
        turnover_win = float("nan")
        heading_drift_win = float("nan")
        turnover_valid = False

    stats = RunStats(
        steps_completed=n_steps,
        total_coincidence_events=total_coinc,
        turnover_win=turnover_win,
        heading_drift_win=heading_drift_win,
        turnover_valid=turnover_valid,
        turnover_count=rb_np.turnover_count,
        effective_knn=eff_knn,
    )

    x_traj = np.concatenate(x_traj_parts, axis=0) if save_trajectories else None
    u_traj = np.concatenate(u_traj_parts, axis=0) if save_trajectories else None

    return JaxRolloutResult(
        final_state=final_state,
        stats=stats,
        ring_buffer=rb_np,
        metrics=all_metrics,
        x_traj=x_traj,
        u_traj=u_traj,
        snapshots=snapshots,
        keys=(
            serialize_jax_key(init_key),
            serialize_jax_key(base_noise_key),
            serialize_jax_key(ext_key),
        ),
    )


def run_batch_jax(
    initial_states: list[SwarmState] | tuple[NDArray[np.float64], NDArray[np.float64]],
    cfg: ResolvedConfig | ResolvedModelConfig,
    *,
    master_seeds: list[int] | NDArray[np.integer] | None = None,
    base_noise_keys: jax.Array | None = None,
    r_r: NDArray[np.float64] | float | None = None,
    r_o: NDArray[np.float64] | float | None = None,
    r_a: NDArray[np.float64] | float | None = None,
    delta_r_o: NDArray[np.float64] | float | None = None,
    delta_r_a: NDArray[np.float64] | float | None = None,
    start_step: int = 0,
    steps: int | None = None,
    steady_window_steps: int | None = None,
    turnover_lag_steps: int | None = None,
    turnover_knn: int | None = None,
    diag_radius: float | None = None,
    metric_stride: int | None = None,
    checkpoint_stride: int | None = None,
    ring_buffers: list[RingBufferState] | JaxRingBuffer | None = None,
    total_target_step: int | None = None,
    snapshot_steps: set[int] | None = None,
    save_trajectories: bool = False,
    device: str = "auto",
) -> list[JaxRolloutResult]:
    """Run a vmapped batch of trajectories across seeds and/or zone parameters."""
    (
        model_cfg,
        n_steps,
        steady_win,
        lag_steps,
        knn,
        diag_r,
        c_stride,
        m_stride,
    ) = _resolve_rollout_params(
        cfg,
        steps=steps,
        steady_window_steps=steady_window_steps,
        turnover_lag_steps=turnover_lag_steps,
        turnover_knn=turnover_knn,
        diag_radius=diag_radius,
        checkpoint_stride=checkpoint_stride,
        metric_stride=metric_stride,
    )

    if isinstance(initial_states, tuple):
        x0_np = np.asarray(initial_states[0], dtype=np.float64)
        u0_np = np.asarray(initial_states[1], dtype=np.float64)
        batch_size, n_agents, _ = x0_np.shape
        speeds_batch = np.full((batch_size, n_agents), model_cfg.speed, dtype=np.float64)
        init_step = int(start_step)
    else:
        if not initial_states:
            return []
        batch_size = len(initial_states)
        n_agents = initial_states[0].n_agents
        init_step = initial_states[0].step if start_step == 0 else int(start_step)
        if any(s.step != initial_states[0].step for s in initial_states):
            raise ValueError("All batched initial_states must share the same step index")
        x0_np = np.stack([s.x for s in initial_states], axis=0)
        u0_np = np.stack([s.u for s in initial_states], axis=0)
        speeds_batch = np.stack([s.speeds for s in initial_states], axis=0)

    if base_noise_keys is None:
        if master_seeds is None:
            raise ValueError("Must provide either master_seeds or base_noise_keys")
        seeds_arr = [int(s) for s in master_seeds]
        if len(seeds_arr) != batch_size:
            raise ValueError(
                f"Expected {batch_size} master_seeds, got {len(seeds_arr)}"
            )
        derived = [derive_jax_keys(s) for s in seeds_arr]
        init_keys = [d[0] for d in derived]
        noise_keys = jnp.stack([d[1] for d in derived], axis=0)
        ext_keys = [d[2] for d in derived]
    else:
        noise_keys = base_noise_keys
        init_keys = [jax.random.key(0)] * batch_size
        ext_keys = [jax.random.key(0)] * batch_size

    def _broadcast_param(val: Any, default_val: float) -> NDArray[np.float64]:
        if val is None:
            return np.full((batch_size, n_agents), float(default_val), dtype=np.float64)
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim == 0:
            return np.full((batch_size, n_agents), float(arr), dtype=np.float64)
        if arr.shape == (batch_size,):
            return np.broadcast_to(arr[:, None], (batch_size, n_agents)).copy()
        if arr.shape == (batch_size, n_agents):
            return arr
        raise ValueError(
            f"Batched parameter must have shape ({batch_size},) or ({batch_size}, {n_agents}), got {arr.shape}"
        )

    r_r_batch = _broadcast_param(r_r, model_cfg.r_r)
    if r_o is None and delta_r_o is not None:
        dro_batch = _broadcast_param(delta_r_o, model_cfg.delta_r_o)
        r_o_batch = r_r_batch + dro_batch
    elif r_o is not None and delta_r_o is None:
        r_o_batch = _broadcast_param(r_o, model_cfg.r_o)
        dro_batch = r_o_batch - r_r_batch
    else:
        r_o_batch = _broadcast_param(r_o, model_cfg.r_o)
        dro_batch = _broadcast_param(delta_r_o, model_cfg.delta_r_o)

    if r_a is None and delta_r_a is not None:
        dra_batch = _broadcast_param(delta_r_a, model_cfg.delta_r_a)
        r_a_batch = r_o_batch + dra_batch
    elif r_a is not None and delta_r_a is None:
        r_a_batch = _broadcast_param(r_a, model_cfg.r_a)
        dra_batch = r_a_batch - r_o_batch
    elif r_a is None and delta_r_a is None and (r_o is not None or delta_r_o is not None):
        if model_cfg.radius_mode == "fixed_outer_radius":
            r_a_batch = _broadcast_param(None, model_cfg.r_a)
            dra_batch = r_a_batch - r_o_batch
        else:
            dra_batch = _broadcast_param(None, model_cfg.delta_r_a)
            r_a_batch = r_o_batch + dra_batch
    else:
        r_a_batch = _broadcast_param(r_a, model_cfg.r_a)
        dra_batch = _broadcast_param(delta_r_a, model_cfg.delta_r_a)

    target_dev = resolve_jax_device(
        cfg.backend.device if (device == "auto" and isinstance(cfg, ResolvedConfig)) else device
    )
    eff_knn = 0 if n_agents <= 1 else min(knn, n_agents - 1)
    sampler_id = sampler_name_to_id(model_cfg.noise_sampler)
    end_step = init_step + n_steps if total_target_step is None else int(total_target_step)
    steady_start = max(0, end_step - steady_win)

    if ring_buffers is None:
        rb_batch = jax.vmap(lambda _: create_jax_ring_buffer(lag_steps, n_agents))(
            jnp.arange(batch_size)
        )
    elif isinstance(ring_buffers, list):
        rb_list = [ring_buffer_from_numpy(rb) for rb in ring_buffers]
        rb_batch = JaxRingBuffer(
            x_hist=jnp.stack([r.x_hist for r in rb_list], axis=0),
            d_group_hat_hist=jnp.stack([r.d_group_hat_hist for r in rb_list], axis=0),
            valid_mask=jnp.stack([r.valid_mask for r in rb_list], axis=0),
            turnover_sum=jnp.stack([r.turnover_sum for r in rb_list], axis=0),
            heading_drift_sum=jnp.stack([r.heading_drift_sum for r in rb_list], axis=0),
            turnover_count=jnp.stack([r.turnover_count for r in rb_list], axis=0),
        )
    else:
        rb_batch = ring_buffers

    need_full_traj = bool(save_trajectories) or (snapshot_steps is not None and len(snapshot_steps) > 0)
    per_item_metric_chunks: list[list[dict[str, NDArray[Any]]]] = [[] for _ in range(batch_size)]
    x_traj_parts: list[list[NDArray[np.float64]]] = (
        [[x0_np[b : b + 1].copy()] for b in range(batch_size)] if save_trajectories else []
    )
    u_traj_parts: list[list[NDArray[np.float64]]] = (
        [[u0_np[b : b + 1].copy()] for b in range(batch_size)] if save_trajectories else []
    )
    snapshots_list: list[dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]] = [
        {} for _ in range(batch_size)
    ]
    if snapshot_steps is not None and init_step in snapshot_steps:
        for b in range(batch_size):
            snapshots_list[b][init_step] = (x0_np[b].copy(), u0_np[b].copy())

    with jax.default_device(target_dev):
        x_dev = jax.device_put(jnp.asarray(x0_np, dtype=jnp.float64), target_dev)
        u_dev = jax.device_put(jnp.asarray(u0_np, dtype=jnp.float64), target_dev)
        rb_dev = jax.tree.map(lambda a: jax.device_put(a, target_dev), rb_batch)
        keys_dev = jax.device_put(noise_keys, target_dev)
        r_r_dev = jax.device_put(jnp.asarray(r_r_batch, dtype=jnp.float64), target_dev)
        r_o_dev = jax.device_put(jnp.asarray(r_o_batch, dtype=jnp.float64), target_dev)
        r_a_dev = jax.device_put(jnp.asarray(r_a_batch, dtype=jnp.float64), target_dev)
        dro_dev = jax.device_put(jnp.asarray(dro_batch, dtype=jnp.float64), target_dev)
        dra_dev = jax.device_put(jnp.asarray(dra_batch, dtype=jnp.float64), target_dev)

        if init_step == 0:
            m0 = jax.vmap(
                lambda x_i, u_i, rr_i, ro_i, ra_i, dro_i, dra_i: _step_metrics_jax_core(
                    x_i, u_i, rr_i, ro_i, ra_i, model_cfg.alpha_rad, dro_i, dra_i, diag_r
                )
            )(x_dev, u_dev, r_r_dev, r_o_dev, r_a_dev, dro_dev, dra_dev)
            p0, m0_v, mr0, rg0, rho0, kv0, k0, l0 = [np.asarray(a) for a in m0]
            for b in range(batch_size):
                per_item_metric_chunks[b].append(
                    {
                        "step": np.asarray([0], dtype=np.int64),
                        "P": np.asarray([p0[b]], dtype=np.float64),
                        "M": np.asarray([m0_v[b]], dtype=np.float64),
                        "M_raw": np.asarray([mr0[b]], dtype=np.float64),
                        "Rg": np.asarray([rg0[b]], dtype=np.float64),
                        "rho_diag_mean": np.asarray([rho0[b]], dtype=np.float64),
                        "k_vis_mean": np.asarray([kv0[b]], dtype=np.float64),
                        "K": np.asarray([k0[b]], dtype=np.int64),
                        "L": np.asarray([l0[b]], dtype=np.float64),
                    }
                )

        cur_step = init_step
        remaining = n_steps
        coinc_totals = np.zeros((batch_size,), dtype=np.int64)

        while remaining > 0:
            c_steps = min(c_stride, remaining)
            res = _scan_chunk_vmap_jit(
                x_dev,
                u_dev,
                rb_dev,
                jnp.asarray(int(cur_step), dtype=jnp.int64),
                keys_dev,
                r_r_dev,
                r_o_dev,
                r_a_dev,
                dro_dev,
                dra_dev,
                float(model_cfg.alpha_rad),
                float(model_cfg.speed),
                float(model_cfg.theta_rad_per_s),
                float(model_cfg.sigma_rad),
                float(model_cfg.dt),
                float(diag_r),
                int(steady_start),
                int(steady_win),
                int(lag_steps),
                int(eff_knn),
                int(m_stride),
                int(sampler_id),
                int(c_steps),
                bool(need_full_traj),
            )
            (
                x_dev,
                u_dev,
                rb_dev,
                c_coinc,
                steps_arr,
                p_arr,
                m_arr,
                m_raw_arr,
                rg_arr,
                rho_arr,
                kvis_arr,
                k_arr,
                l_arr,
                x_chunk,
                u_chunk,
            ) = res

            coinc_totals += np.asarray(c_coinc, dtype=np.int64)
            steps_np = np.asarray(steps_arr, dtype=np.int64)
            p_np = np.asarray(p_arr, dtype=np.float64)
            m_np = np.asarray(m_arr, dtype=np.float64)
            mr_np = np.asarray(m_raw_arr, dtype=np.float64)
            rg_np = np.asarray(rg_arr, dtype=np.float64)
            rho_np = np.asarray(rho_arr, dtype=np.float64)
            kv_np = np.asarray(kvis_arr, dtype=np.float64)
            k_np = np.asarray(k_arr, dtype=np.int64)
            l_np = np.asarray(l_arr, dtype=np.float64)

            if need_full_traj:
                x_chunk_np = np.asarray(x_chunk, dtype=np.float64)
                u_chunk_np = np.asarray(u_chunk, dtype=np.float64)
                if save_trajectories:
                    for b in range(batch_size):
                        x_traj_parts[b].append(x_chunk_np[b])
                        u_traj_parts[b].append(u_chunk_np[b])
                if snapshot_steps is not None:
                    for offset in range(c_steps):
                        t_val = cur_step + 1 + offset
                        if t_val in snapshot_steps:
                            for b in range(batch_size):
                                snapshots_list[b][t_val] = (
                                    x_chunk_np[b, offset].copy(),
                                    u_chunk_np[b, offset].copy(),
                                )

            for b in range(batch_size):
                s_b = steps_np[b]
                keep = (s_b % m_stride) == 0 if m_stride > 1 else slice(None)
                per_item_metric_chunks[b].append(
                    {
                        "step": s_b[keep],
                        "P": p_np[b][keep],
                        "M": m_np[b][keep],
                        "M_raw": mr_np[b][keep],
                        "Rg": rg_np[b][keep],
                        "rho_diag_mean": rho_np[b][keep],
                        "k_vis_mean": kv_np[b][keep],
                        "K": k_np[b][keep],
                        "L": l_np[b][keep],
                    }
                )

            cur_step += c_steps
            remaining -= c_steps

    x_final_np = np.asarray(x_dev, dtype=np.float64)
    u_final_np = np.asarray(u_dev, dtype=np.float64)
    rb_np_all = jax.tree.map(np.asarray, rb_dev)

    results: list[JaxRolloutResult] = []
    for b in range(batch_size):
        rb_b = RingBufferState(
            lag_steps=lag_steps,
            x_hist=np.asarray(rb_np_all.x_hist[b], dtype=np.float64),
            d_group_hat_hist=np.asarray(rb_np_all.d_group_hat_hist[b], dtype=np.float64),
            valid_mask=np.asarray(rb_np_all.valid_mask[b], dtype=bool),
            turnover_sum=float(rb_np_all.turnover_sum[b]),
            heading_drift_sum=float(rb_np_all.heading_drift_sum[b]),
            turnover_count=int(rb_np_all.turnover_count[b]),
            effective_knn=eff_knn,
        )
        if rb_b.turnover_count > 0 and steady_win > lag_steps:
            t_win = rb_b.turnover_sum / float(rb_b.turnover_count)
            d_win = rb_b.heading_drift_sum / float(rb_b.turnover_count)
            t_valid = True
        else:
            t_win = float("nan")
            d_win = float("nan")
            t_valid = False

        chunks_b = per_item_metric_chunks[b]
        metrics_b = (
            {k: np.concatenate([c[k] for c in chunks_b], axis=0) for k in chunks_b[0]}
            if chunks_b
            else {
                "step": np.zeros(0, dtype=np.int64),
                "P": np.zeros(0, dtype=np.float64),
                "M": np.zeros(0, dtype=np.float64),
                "M_raw": np.zeros(0, dtype=np.float64),
                "Rg": np.zeros(0, dtype=np.float64),
                "rho_diag_mean": np.zeros(0, dtype=np.float64),
                "k_vis_mean": np.zeros(0, dtype=np.float64),
                "K": np.zeros(0, dtype=np.int64),
                "L": np.zeros(0, dtype=np.float64),
            }
        )
        results.append(
            JaxRolloutResult(
                final_state=SwarmState(
                    x=x_final_np[b],
                    u=u_final_np[b],
                    step=cur_step,
                    speeds=speeds_batch[b].copy(),
                ),
                stats=RunStats(
                    steps_completed=n_steps,
                    total_coincidence_events=int(coinc_totals[b]),
                    turnover_win=t_win,
                    heading_drift_win=d_win,
                    turnover_valid=t_valid,
                    turnover_count=rb_b.turnover_count,
                    effective_knn=eff_knn,
                ),
                ring_buffer=rb_b,
                metrics=metrics_b,
                x_traj=np.concatenate(x_traj_parts[b], axis=0) if save_trajectories else None,
                u_traj=np.concatenate(u_traj_parts[b], axis=0) if save_trajectories else None,
                snapshots=snapshots_list[b],
                keys=(
                    serialize_jax_key(init_keys[b]),
                    serialize_jax_key(noise_keys[b]),
                    serialize_jax_key(ext_keys[b]),
                ),
            )
        )
    return results
