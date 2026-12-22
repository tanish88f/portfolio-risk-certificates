"""Orthonormal coordinates for symmetric covariance-risk queries."""

from __future__ import annotations

from math import isqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray


def svec(matrix: ArrayLike) -> NDArray[np.float64]:
    """Orthonormally half-vectorize a finite symmetric matrix.

    Diagonal entries come first, followed by the strict upper triangle in
    NumPy's row-major ``triu_indices`` order, multiplied by ``sqrt(2)``.  This
    makes ``dot(svec(A), svec(B)) == trace(A B)`` for symmetric ``A`` and ``B``.
    """

    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(array)):
        raise ValueError("matrix must be finite")
    scale = max(1.0, float(np.max(np.abs(array)))) if array.size else 1.0
    tolerance = 100.0 * np.finfo(float).eps * scale * max(1, array.shape[0])
    if not np.allclose(array, array.T, rtol=0.0, atol=tolerance):
        raise ValueError("matrix must be symmetric")
    symmetric = (array + array.T) / 2.0
    p = symmetric.shape[0]
    upper_i, upper_j = np.triu_indices(p, k=1)
    return np.concatenate(
        (np.diag(symmetric), np.sqrt(2.0) * symmetric[upper_i, upper_j])
    )


def smat(vector: ArrayLike) -> NDArray[np.float64]:
    """Invert :func:`svec`, inferring the symmetric matrix dimension."""

    values = np.asarray(vector, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("vector must be finite")
    length = values.size
    discriminant = 1 + 8 * length
    root = isqrt(discriminant)
    if root * root != discriminant or (root - 1) % 2:
        raise ValueError("vector length is not a triangular number")
    p = (root - 1) // 2
    matrix = np.zeros((p, p), dtype=float)
    matrix[np.diag_indices(p)] = values[:p]
    upper_i, upper_j = np.triu_indices(p, k=1)
    off_diagonal = values[p:] / np.sqrt(2.0)
    matrix[upper_i, upper_j] = off_diagonal
    matrix[upper_j, upper_i] = off_diagonal
    return matrix


def portfolio_query(weights: ArrayLike) -> NDArray[np.float64]:
    """Return ``svec(w w')`` for a finite, nonzero portfolio."""

    weights_array = np.asarray(weights, dtype=float).reshape(-1)
    if weights_array.size == 0 or not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must be a finite non-empty vector")
    if float(np.max(np.abs(weights_array))) == 0.0:
        raise ValueError("weights must be nonzero")
    return svec(np.outer(weights_array, weights_array))


def diversification_gain_query(
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
) -> NDArray[np.float64]:
    """Return ``svec(v v' - w w')`` for candidate ``w`` and benchmark ``v``."""

    candidate = np.asarray(candidate_weights, dtype=float).reshape(-1)
    benchmark = np.asarray(benchmark_weights, dtype=float).reshape(-1)
    if candidate.size != benchmark.size:
        raise ValueError("candidate and benchmark have different dimensions")
    return portfolio_query(benchmark) - portfolio_query(candidate)

