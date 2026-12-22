"""Scale-free exposure to unsupported covariance directions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def orthonormal_basis(basis: ArrayLike, *, ambient_dimension: int | None = None) -> NDArray[np.float64]:
    """Return an orthonormal basis for the supplied column space."""

    u = np.asarray(basis, dtype=float)
    if u.ndim != 2:
        raise ValueError("basis must be a p by k array")
    p = u.shape[0] if ambient_dimension is None else int(ambient_dimension)
    if u.shape[0] != p:
        raise ValueError("basis has the wrong ambient dimension")
    if u.shape[1] == 0:
        return np.empty((p, 0), dtype=float)
    if not np.all(np.isfinite(u)):
        raise ValueError("basis contains non-finite values")
    left, singular, _ = np.linalg.svd(u, full_matrices=False)
    if singular.size == 0:
        return np.empty((p, 0), dtype=float)
    tolerance = max(u.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > tolerance))
    return left[:, :rank]


def unsupported_component(weights: ArrayLike, supported_basis: ArrayLike) -> NDArray[np.float64]:
    w = np.asarray(weights, dtype=float).reshape(-1)
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain non-finite values")
    u = orthonormal_basis(supported_basis, ambient_dimension=w.size)
    return w - u @ (u.T @ w)


def unsupported_exposure(weights: ArrayLike, supported_basis: ArrayLike) -> float:
    """Compute ``phi_perp(w) = ||U_perp' w||^2 / ||w||^2``.

    The complement never needs to be materialized: by Pythagoras this is one
    minus the energy in an orthonormal supported basis.  The statistic is in
    ``[0, 1]``, invariant to leverage scaling, and undefined for the zero
    portfolio.
    """

    w = np.asarray(weights, dtype=float).reshape(-1)
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain non-finite values")
    scale = float(np.max(np.abs(w))) if w.size else 0.0
    if scale == 0.0:
        raise ValueError("unsupported exposure is undefined for the zero portfolio")
    scaled = w / scale
    norm_sq = float(scaled @ scaled)
    u = orthonormal_basis(supported_basis, ambient_dimension=w.size)
    supported_sq = float(np.sum((u.T @ scaled) ** 2))
    return float(np.clip(1.0 - supported_sq / norm_sq, 0.0, 1.0))


def quadratic_unsupported_fraction(weights: ArrayLike, supported_basis: ArrayLike) -> float:
    """Unsupported fraction of the covariance query ``w w'``.

    If only the covariance block ``P Sigma P`` is certified, the supported
    Frobenius projection of ``w w'`` is ``(Pw)(Pw)'``.  Its squared-norm share is
    ``(1 - phi_perp)^2``; the remaining cross- and complement-block query share
    is therefore ``2 phi_perp - phi_perp^2``.
    """

    phi = unsupported_exposure(weights, supported_basis)
    return float(np.clip(2.0 * phi - phi * phi, 0.0, 1.0))
