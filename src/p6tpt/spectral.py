"""Spectral identifiability diagnostics for the supported covariance subspace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import brentq

from .resampling import contiguous_segment_groups, segmented_circular_block_indices


@dataclass(frozen=True)
class SpectralSupport:
    eigenvalues: tuple[float, ...]
    marchenko_pastur_edge: float | None
    rmt_signal_rank: int
    parallel_signal_rank: int | None
    parallel_thresholds: tuple[float, ...]
    stability_scores: tuple[float, ...]
    identifiable_rank: int
    basis: NDArray[np.float64]
    method: str
    is_certified: bool

    def to_dict(self, *, include_basis: bool = False) -> dict[str, Any]:
        result = asdict(self)
        result["basis"] = self.basis.tolist() if include_basis else None
        return result


def _descending_eigensystem(covariance: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    values, vectors = np.linalg.eigh((covariance + covariance.T) / 2.0)
    order = np.argsort(values)[::-1]
    return np.maximum(values[order], 0.0), vectors[:, order]


@lru_cache(maxsize=512)
def _marchenko_pastur_positive_median(aspect_rounded: float) -> float:
    """Median of the positive unit-variance MP spectrum.

    When ``q > 1`` the p-by-p covariance has a point mass at zero.  The sample
    median of *positive* eigenvalues must therefore be divided by the median of
    the conditional positive MP law, not treated as the noise variance itself.
    """

    q = float(aspect_rounded)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("aspect ratio must be finite and positive")
    if q < 1e-7:
        return 1.0
    root = np.sqrt(q)
    lower = (1.0 - root) ** 2
    upper = (1.0 + root) ** 2
    continuous_mass = min(1.0, 1.0 / q)

    def density(value: float) -> float:
        if value <= lower or value >= upper or value <= 0.0:
            return 0.0
        return float(np.sqrt((upper - value) * (value - lower)) / (2.0 * np.pi * q * value))

    target = 0.5 * continuous_mass

    def centered_cdf(value: float) -> float:
        return quad(density, lower, value, epsabs=1e-10, epsrel=1e-9, limit=200)[0] - target

    epsilon = max(1e-12, (upper - lower) * 1e-12)
    return float(brentq(centered_cdf, lower + epsilon, upper - epsilon))


def estimate_spectral_support(
    samples: ArrayLike,
    *,
    effective_sample_size: float,
    noise_variance: float | None = None,
    max_rank: int | None = None,
    n_bootstrap: int = 200,
    parallel_analysis_draws: int = 200,
    parallel_alpha: float = 0.05,
    block_length: int | None = None,
    stability_threshold: float = 0.80,
    stability_quantile: float = 0.10,
    random_state: int | None = 0,
    segment_ids: Sequence[Hashable] | None = None,
) -> SpectralSupport:
    """Estimate directions that are both signal-like and subspace-stable.

    The RMT edge is a screen, not a covariance cleaner.  Optional circular block
    bootstrap then asks whether each leading *subspace projector* reproduces.
    Projector overlap makes the result invariant to rotations within a tied
    eigenvalue block.  For publication work, ``noise_variance`` should come from
    a pre-specified robust estimator; the median-eigenvalue fallback is only a
    transparent prototype default.  ``segment_ids``, when supplied, must be
    contiguous and unique by run; bootstrap blocks then remain inside episodes.
    """

    x = np.asarray(samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("samples must be an n by p array")
    if not np.all(np.isfinite(x)):
        raise ValueError("samples contain non-finite values")
    n, p = x.shape
    groups = contiguous_segment_groups(segment_ids, n)
    m = float(effective_sample_size)
    if not np.isfinite(m) or m < 0.0 or m > n:
        raise ValueError("effective_sample_size must be finite and lie in [0, n]")
    if not 0.0 < stability_threshold <= 1.0:
        raise ValueError("stability_threshold must lie in (0, 1]")
    if not 0.0 <= stability_quantile <= 1.0:
        raise ValueError("stability_quantile must lie in [0, 1]")
    if int(parallel_analysis_draws) < 0:
        raise ValueError("parallel_analysis_draws cannot be negative")
    if not 0.0 < parallel_alpha < 1.0:
        raise ValueError("parallel_alpha must lie strictly between zero and one")
    cap = p if max_rank is None else min(p, max(0, int(max_rank)))

    if n < 2 or p == 0 or m <= 1.0 or cap == 0:
        return SpectralSupport(
            (),
            None,
            0,
            None,
            (),
            (),
            0,
            np.empty((p, 0)),
            "insufficient-data",
            False,
        )

    centered = x - np.mean(x, axis=0, keepdims=True)
    covariance = (centered.T @ centered) / float(n - 1)
    values, vectors = _descending_eigensystem(covariance)
    algebraic_rank_cap = min(p, n - 1)
    numerical_tolerance = max(n, p) * np.finfo(float).eps * max(1.0, values[0])
    positive_candidates = values[:algebraic_rank_cap]
    positive = positive_candidates[positive_candidates > numerical_tolerance]
    if noise_variance is None:
        if positive.size == 0:
            noise = 0.0
        else:
            aspect = p / m
            mp_median = _marchenko_pastur_positive_median(round(aspect, 8))
            noise = float(np.median(positive) / mp_median)
        noise_method = "mp-median-corrected-positive-eigenvalue"
    else:
        noise = float(noise_variance)
        if not np.isfinite(noise) or noise < 0.0:
            raise ValueError("noise_variance must be finite and nonnegative")
        noise_method = "provided-noise-variance"
    aspect = p / m
    mp_edge = noise * (1.0 + np.sqrt(aspect)) ** 2
    rmt_rank = min(cap, int(np.sum(values > mp_edge)))

    parallel_draws = int(parallel_analysis_draws)
    rng = np.random.default_rng(random_state)
    if parallel_draws > 0:
        null_values = np.empty((parallel_draws, cap), dtype=float)
        for draw in range(parallel_draws):
            shifted = np.empty_like(x)
            for group in groups:
                group_length = len(group)
                base = np.arange(group_length)
                for asset in range(p):
                    offset = int(rng.integers(0, group_length))
                    shifted[group, asset] = x[group[(base + offset) % group_length], asset]
            shifted -= np.mean(shifted, axis=0, keepdims=True)
            null_covariance = (shifted.T @ shifted) / float(n - 1)
            null_eigenvalues, _ = _descending_eigensystem(null_covariance)
            null_values[draw] = null_eigenvalues[:cap]
        threshold_array = np.quantile(null_values, 1.0 - parallel_alpha, axis=0)
        passing_parallel = values[:cap] > threshold_array
        failures = np.flatnonzero(~passing_parallel)
        parallel_rank = cap if failures.size == 0 else int(failures[0])
        parallel_thresholds = tuple(float(value) for value in threshold_array)
        candidate_rank = min(rmt_rank, parallel_rank)
    else:
        parallel_rank = None
        parallel_thresholds = ()
        candidate_rank = rmt_rank

    if candidate_rank == 0:
        scores = ()
        identifiable = 0
        is_certified = False
        method = f"conditional-rmt+shift-parallel-no-candidates:{noise_method}"
    elif n_bootstrap <= 0:
        scores = ()
        identifiable = 0
        is_certified = False
        method = f"rmt+shift-parallel-candidates-only-not-certified:{noise_method}"
    else:
        b = int(n_bootstrap)
        if b < 2:
            raise ValueError("n_bootstrap must be zero or at least two")
        block = max(1, int(round(np.sqrt(n)))) if block_length is None else int(block_length)
        if block < 1 or block > n:
            raise ValueError("block_length must lie between one and n")
        overlaps = np.empty((b, candidate_rank), dtype=float)
        for bootstrap_index in range(b):
            indices = segmented_circular_block_indices(groups, n, block, rng)
            xb = x[indices]
            xb = xb - np.mean(xb, axis=0, keepdims=True)
            bootstrap_covariance = (xb.T @ xb) / float(max(1, n - 1))
            _, bootstrap_vectors = _descending_eigensystem(bootstrap_covariance)
            for k in range(1, candidate_rank + 1):
                cross = vectors[:, :k].T @ bootstrap_vectors[:, :k]
                # The smallest squared canonical correlation controls the
                # largest principal angle.  Average overlap can hide one fully
                # unidentified direction among many stable ones.
                smallest_cosine = float(np.linalg.svd(cross, compute_uv=False)[-1])
                overlaps[bootstrap_index, k - 1] = smallest_cosine**2
        score_array = np.quantile(overlaps, stability_quantile, axis=0)
        scores = tuple(float(score) for score in score_array)
        passing = np.flatnonzero(score_array >= stability_threshold)
        identifiable = 0 if passing.size == 0 else int(passing[-1] + 1)
        method = f"rmt+shift-parallel+max-angle-block-bootstrap:{noise_method}"
        # This routine conditions on already selected horizon rows.  A causal
        # risk certificate must resample the raw series and recompute states,
        # windows, estimation and selection, so this remains a diagnostic.
        is_certified = False

    return SpectralSupport(
        eigenvalues=tuple(float(value) for value in values),
        marchenko_pastur_edge=float(mp_edge),
        rmt_signal_rank=rmt_rank,
        parallel_signal_rank=parallel_rank,
        parallel_thresholds=parallel_thresholds,
        stability_scores=scores,
        identifiable_rank=identifiable,
        basis=vectors[:, :identifiable].copy(),
        method=method,
        is_certified=is_certified,
    )
