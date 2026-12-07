"""Couzin (2002) social force combination, zero-width zone, and zero-vector fallback rules."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from swarmscope.behavior.zones import PairwiseGeometry


@dataclass(frozen=True)
class PerceptionResult:
    """Intermediate social vectors and normalized desired directions."""

    d_r: NDArray[np.float64]
    O: NDArray[np.float64]
    A: NDArray[np.float64]
    d_social: NDArray[np.float64]
    d_desired: NDArray[np.float64]
    n_r: NDArray[np.int64]
    n_o: NDArray[np.int64]
    n_a: NDArray[np.int64]


def compute_desired_directions(
    u: NDArray[np.float64],
    geom: PairwiseGeometry,
) -> PerceptionResult:
    """Apply Couzin (2002) Eqs. 1-3 priority, averaging, and zero-vector fallback."""
    u_arr = np.asarray(u, dtype=np.float64)

    n_r = np.sum(geom.M_r, axis=1, dtype=np.int64)
    n_o = np.sum(geom.M_o, axis=1, dtype=np.int64)
    n_a = np.sum(geom.M_a, axis=1, dtype=np.int64)

    d_r = -np.einsum("ij,ijk->ik", geom.M_r.astype(np.float64), geom.e)
    O = np.einsum("ij,jk->ik", geom.M_o.astype(np.float64), u_arr)
    A = np.einsum("ij,ijk->ik", geom.M_a.astype(np.float64), geom.e)

    has_r = (n_r > 0)[:, None]
    has_o = (n_o > 0)[:, None]
    has_a = (n_a > 0)[:, None]

    align_attract = np.where(
        has_o & has_a,
        0.5 * (O + A),
        np.where(has_o, O, np.where(has_a, A, 0.0)),
    )
    d_social = np.where(has_r, d_r, align_attract)

    norms = np.linalg.norm(d_social, axis=-1)
    has_signal = norms > 1.0e-12
    safe_norms = np.where(has_signal, norms, 1.0)
    d_desired = np.where(has_signal[:, None], d_social / safe_norms[:, None], u_arr)

    return PerceptionResult(
        d_r=d_r,
        O=O,
        A=A,
        d_social=d_social,
        d_desired=d_desired,
        n_r=n_r,
        n_o=n_o,
        n_a=n_a,
    )
