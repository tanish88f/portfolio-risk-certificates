"""Run-clock and dependence-deflated support accounting.

The functions in this module are deliberately independent of any covariance
cleaner.  A full-rank regularized matrix is not evidence that all of its
directions were identified by the state/horizon sample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor
from typing import Hashable, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .resampling import contiguous_segment_groups, lagged_group_pairs


@dataclass(frozen=True)
class DependenceEstimate:
    """Effective-observation ratio for covariance estimation."""

    rho: float
    inflation_factor: float | None
    autocorrelations: tuple[float, ...]
    max_lag: int
    method: str = "bartlett-positive-outer-product"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SupportBudget:
    """The auditable decomposition of the usable rank budget."""

    ambient_dimension: int
    horizon: int
    run_lengths: tuple[int, ...]
    raw_horizon_windows: int
    dependence_ratio: float
    effective_horizon_windows: float
    alpha: float
    sample_rank_cap: int
    spectral_rank: int
    supported_rank: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DirectionalDependenceEstimate:
    """Worst observed covariance-score dependence over declared sketches."""

    rho: float
    inflation_factor: float | None
    direction_rhos: tuple[float, ...]
    worst_direction_index: int | None
    max_lag: int
    method: str = "worst-direction-positive-bartlett"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OperatorDependenceEstimate:
    """Rotation-invariant covariance-score information lower bound."""

    rho: float
    inflation_factor: float | None
    score_dimension: int
    identifiable_score_rank: int
    max_lag: int
    method: str = "range-restricted-svec-positive-operator-hac"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def causal_run_lengths(
    states: Sequence[Hashable],
    target_state: Hashable | None = None,
    *,
    as_of: int | None = None,
) -> tuple[int, ...]:
    """Return target-state run lengths observable at ``as_of`` (inclusive).

    The live run is right-censored at ``as_of``.  No future observation is used
    to infer its eventual length.  State labels themselves must have been
    produced by a causal classifier; this function cannot repair a two-sided
    regime labeler.
    """

    labels = list(states)
    if not labels:
        return ()
    t = len(labels) - 1 if as_of is None else int(as_of)
    if t < 0 or t >= len(labels):
        raise IndexError("as_of must index an observed state")
    observed = labels[: t + 1]
    target = observed[-1] if target_state is None else target_state

    lengths: list[int] = []
    current = 0
    for label in observed:
        if label == target:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return tuple(lengths)


def horizon_window_count(run_lengths: Iterable[int], horizon: int) -> int:
    """Compute ``n_c(h) = sum_j max(0, L_j - h + 1)`` exactly."""

    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be at least one")
    lengths = tuple(int(length) for length in run_lengths)
    if any(length < 0 for length in lengths):
        raise ValueError("run lengths cannot be negative")
    return sum(max(0, length - h + 1) for length in lengths)


def state_horizon_samples(
    observations: ArrayLike,
    states: Sequence[Hashable],
    horizon: int,
    target_state: Hashable | None = None,
    *,
    as_of: int | None = None,
    normalize_horizon: bool = False,
) -> NDArray[np.float64]:
    """Construct causal, within-run cumulative horizon observations.

    A start is eligible only when every label in its length-``horizon`` window
    equals the target state and the window ends no later than ``as_of``.  For
    additive inputs such as log returns, rows are summed.  Set
    ``normalize_horizon`` to divide by ``sqrt(h)``; this changes scale, not rank.
    """

    x = np.asarray(observations, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    blocks = state_horizon_sample_blocks(
        x,
        states,
        horizon,
        target_state,
        as_of=as_of,
        normalize_horizon=normalize_horizon,
    )
    return np.vstack(blocks) if blocks else np.empty((0, x.shape[1]), dtype=float)


def state_horizon_sample_blocks(
    observations: ArrayLike,
    states: Sequence[Hashable],
    horizon: int,
    target_state: Hashable | None = None,
    *,
    as_of: int | None = None,
    normalize_horizon: bool = False,
) -> tuple[NDArray[np.float64], ...]:
    """Return valid horizon samples as separate run blocks.

    Keeping episode boundaries explicit prevents HAC lags and block-bootstrap
    resampling from treating the end of one state run as adjacent to the start
    of another.
    """

    x = np.asarray(observations, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("observations must be a T by p array")
    if len(states) != x.shape[0]:
        raise ValueError("states and observations must have the same length")
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be at least one")
    if x.shape[0] == 0:
        return ()
    t = x.shape[0] - 1 if as_of is None else int(as_of)
    if t < 0 or t >= x.shape[0]:
        raise IndexError("as_of must index an observed row")
    labels = list(states)
    target = labels[t] if target_state is None else target_state

    blocks: list[NDArray[np.float64]] = []
    index = 0
    while index <= t:
        if labels[index] != target:
            index += 1
            continue
        stop_run = index + 1
        while stop_run <= t and labels[stop_run] == target:
            stop_run += 1
        rows = [
            np.sum(x[start : start + h], axis=0)
            for start in range(index, stop_run - h + 1)
        ]
        if rows:
            block = np.vstack(rows)
            if normalize_horizon:
                block = block / np.sqrt(float(h))
            blocks.append(block)
        index = stop_run
    return tuple(blocks)


def covariance_effective_ratio(
    horizon_samples: ArrayLike,
    *,
    max_lag: int | None = None,
    minimum_ratio: float | None = None,
    segment_ids: Sequence[Hashable] | None = None,
) -> DependenceEstimate:
    """Estimate the effective-sample ratio for a covariance, not a mean.

    Dependence is measured in the covariance influence sequence
    ``Q_i = z_i z_i' - mean(z_j z_j')`` using Frobenius autocorrelation.  A
    Bartlett-weighted sum of positive lag correlations gives a conservative
    variance-inflation factor.  Negative serial correlation is not allowed to
    create more support than the raw window count.

    The estimate is diagnostic, not a confidence bound.  A production policy
    can pass a smaller ``minimum_ratio`` only as a numerical floor; epistemic
    conservatism should instead haircut the returned ratio before budgeting.
    When samples concatenate separate runs, pass contiguous, run-unique
    ``segment_ids`` so lag pairs never cross episode boundaries.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("horizon_samples must be an n by p array")
    if not np.all(np.isfinite(x)):
        raise ValueError("horizon_samples contain non-finite values")
    n = x.shape[0]
    groups = contiguous_segment_groups(segment_ids, n)
    if n < 2:
        return DependenceEstimate(0.0, None, (), 0)

    q = (
        min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None
        else min(n - 1, max(0, int(max_lag)))
    )
    z = x - np.mean(x, axis=0, keepdims=True)
    scale = float(np.max(np.abs(z)))
    if scale == 0.0:
        return DependenceEstimate(0.0, None, tuple(0.0 for _ in range(q)), q)
    # All subsequent quantities enter through correlations, so normalization
    # prevents overflow/underflow without changing the estimate.
    z = z / scale
    covariance = (z.T @ z) / float(n)
    covariance_frobenius_sq = float(np.sum(covariance * covariance))
    quadratic = np.einsum("ni,ij,nj->n", z, covariance, z)
    qnorm_sq = np.sum(z * z, axis=1) ** 2 - 2.0 * quadratic + covariance_frobenius_sq
    qnorm_sq = np.maximum(qnorm_sq, 0.0)

    if float(np.sum(qnorm_sq)) <= np.finfo(float).tiny:
        return DependenceEstimate(0.0, None, tuple(0.0 for _ in range(q)), q)

    autocorrelations: list[float] = []
    inflation = 1.0
    for lag in range(1, q + 1):
        left, right = lagged_group_pairs(groups, lag)
        if left.size == 0:
            autocorrelations.append(0.0)
            continue
        cross = np.sum(z[left] * z[right], axis=1) ** 2
        inner = cross - quadratic[left] - quadratic[right] + covariance_frobenius_sq
        denominator = np.sqrt(np.sum(qnorm_sq[left]) * np.sum(qnorm_sq[right]))
        acf = (
            0.0
            if denominator <= np.finfo(float).eps
            else float(np.sum(inner) / denominator)
        )
        acf = float(np.clip(acf, -1.0, 1.0))
        autocorrelations.append(acf)
        bartlett_weight = 1.0 - lag / float(q + 1)
        inflation += 2.0 * bartlett_weight * max(0.0, acf)

    rho = min(1.0, 1.0 / max(1.0, inflation))
    numerical_floor = 1.0 / n if minimum_ratio is None else float(minimum_ratio)
    if not 0.0 <= numerical_floor <= 1.0:
        raise ValueError("minimum_ratio must lie in [0, 1]")
    rho = max(numerical_floor, rho)
    return DependenceEstimate(rho, 1.0 / rho, tuple(autocorrelations), q)


def directional_covariance_effective_ratio(
    horizon_samples: ArrayLike,
    directions: ArrayLike | None = None,
    *,
    max_lag: int | None = None,
    segment_ids: Sequence[Hashable] | None = None,
    maximum_operator_rank: int = 128,
) -> DirectionalDependenceEstimate:
    """Return the worst covariance-score ESS across portfolio directions.

    Frobenius-average outer-product dependence can be near one even when one
    economically important direction is almost non-mixing.  This diagnostic
    projects samples onto declared directions, computes dependence of centered
    squared returns in each, and uses the smallest resulting ESS ratio.

    When ``directions`` is omitted, this delegates to the rotation-invariant
    covariance-score operator bound over the full observed symmetric-query
    span.  Supplying directions requests the cheaper, explicitly non-uniform
    rank-one sketch diagnostic.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("horizon_samples must be a finite n by p array")
    n, p = x.shape
    groups = contiguous_segment_groups(segment_ids, n)
    if n < 2 or p == 0:
        return DirectionalDependenceEstimate(0.0, None, (), None, 0)

    if directions is None:
        operator = covariance_score_effective_ratio(
            x,
            max_lag=max_lag,
            segment_ids=segment_ids,
            maximum_operator_rank=maximum_operator_rank,
        )
        return DirectionalDependenceEstimate(
            rho=operator.rho,
            inflation_factor=operator.inflation_factor,
            direction_rhos=(operator.rho,),
            worst_direction_index=None,
            max_lag=operator.max_lag,
            method=operator.method,
        )

    centered = x - np.mean(x, axis=0, keepdims=True)
    direction_array = np.asarray(directions, dtype=float)
    if direction_array.ndim == 1:
        direction_array = direction_array[:, None]
    if direction_array.ndim != 2 or direction_array.shape[0] != p:
        raise ValueError("directions must be a p by d array")
    if not np.all(np.isfinite(direction_array)):
        raise ValueError("directions contain non-finite values")
    norms = np.linalg.norm(direction_array, axis=0)
    if np.any(norms == 0.0):
        raise ValueError("directions cannot contain a zero column")
    direction_array = direction_array / norms

    q = (
        min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None
        else min(n - 1, max(0, int(max_lag)))
    )
    projections = centered @ direction_array
    scores = projections**2
    scores -= np.mean(scores, axis=0, keepdims=True)
    score_energy = np.sum(scores**2, axis=0)
    inflation = np.ones(direction_array.shape[1], dtype=float)
    degenerate = score_energy <= np.finfo(float).eps

    for lag in range(1, q + 1):
        left, right = lagged_group_pairs(groups, lag)
        if left.size == 0:
            continue
        numerator = np.sum(scores[left] * scores[right], axis=0)
        denominator = np.sqrt(
            np.sum(scores[left] ** 2, axis=0) * np.sum(scores[right] ** 2, axis=0)
        )
        acf = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > np.finfo(float).eps,
        )
        acf = np.clip(acf, -1.0, 1.0)
        weight = 1.0 - lag / float(q + 1)
        inflation += 2.0 * weight * np.maximum(acf, 0.0)

    direction_rhos = np.divide(1.0, np.maximum(1.0, inflation))
    direction_rhos[degenerate] = 0.0
    worst = int(np.argmin(direction_rhos))
    rho = float(direction_rhos[worst])
    return DirectionalDependenceEstimate(
        rho=rho,
        inflation_factor=None if rho == 0.0 else 1.0 / rho,
        direction_rhos=tuple(float(value) for value in direction_rhos),
        worst_direction_index=worst,
        max_lag=q,
    )


def _centered_svec_outer_products(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return centered orthonormal half-vectorizations of ``x x'``."""

    n, p = samples.shape
    diagonal = samples**2
    if p == 1:
        scores = diagonal
    else:
        upper_i, upper_j = np.triu_indices(p, k=1)
        off_diagonal = (
            np.sqrt(2.0)
            * samples[:, upper_i]
            * samples[:, upper_j]
        )
        scores = np.column_stack((diagonal, off_diagonal))
    scores -= np.mean(scores, axis=0, keepdims=True)
    return scores


def covariance_score_effective_ratio(
    horizon_samples: ArrayLike,
    *,
    max_lag: int | None = None,
    segment_ids: Sequence[Hashable] | None = None,
    maximum_operator_rank: int = 128,
) -> OperatorDependenceEstimate:
    """Estimate worst covariance-query ESS by a generalized score operator.

    The covariance influence sequence is represented with orthonormal ``svec``
    coordinates.  On the empirical range of its lag-zero covariance, the HAC
    operator is whitened by ``Gamma_0``.  Positive spectral parts of every lag
    operator are accumulated, so negative serial correlation cannot manufacture
    information in any symmetric query direction.  The largest generalized
    eigenvalue is the worst variance inflation and is invariant to orthogonal
    rotations of the asset coordinates.

    This is conservative for portfolio queries because it optimizes over the
    whole observed symmetric-matrix span, a superset of rank-one queries
    ``svec(w w')``.  It is still an estimator, not a confidence lower bound; a
    production support certificate must account for operator-estimation error.
    Exact computation is refused above ``maximum_operator_rank`` rather than
    silently substituting a non-uniform direction sketch.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("horizon_samples must be a finite n by p array")
    n, p = x.shape
    groups = contiguous_segment_groups(segment_ids, n)
    score_dimension = p * (p + 1) // 2
    if n < 2 or p == 0:
        return OperatorDependenceEstimate(
            0.0,
            None,
            score_dimension,
            0,
            0,
        )
    rank_limit = int(maximum_operator_rank)
    if rank_limit < 1:
        raise ValueError("maximum_operator_rank must be positive")

    centered = x - np.mean(x, axis=0, keepdims=True)
    scores = _centered_svec_outer_products(centered)
    left_singular, singular_values, _ = np.linalg.svd(scores, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        return OperatorDependenceEstimate(
            0.0,
            None,
            score_dimension,
            0,
            0,
            "degenerate-range-restricted-svec-operator-hac",
        )
    tolerance = max(scores.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    if rank > rank_limit:
        raise ValueError(
            "covariance-score operator rank exceeds maximum_operator_rank; "
            "reduce the auditable query class explicitly rather than using an "
            "implicit direction sketch"
        )

    # These whitened temporal scores satisfy W'W / n = I on range(Gamma_0).
    whitened = np.sqrt(float(n)) * left_singular[:, :rank]
    longest_run = max(len(group) for group in groups)
    q = (
        min(n - 1, longest_run - 1, max(1, int(np.ceil(n ** (2.0 / 3.0)))))
        if max_lag is None
        else min(n - 1, longest_run - 1, max(0, int(max_lag)))
    )
    inflation_operator = np.eye(rank)
    for lag in range(1, q + 1):
        left, right = lagged_group_pairs(groups, lag)
        if left.size == 0:
            continue
        lag_operator = (whitened[left].T @ whitened[right]) / float(n)
        lag_operator = (lag_operator + lag_operator.T) / 2.0
        values, vectors = np.linalg.eigh(lag_operator)
        positive = np.maximum(values, 0.0)
        if float(np.max(positive)) == 0.0:
            continue
        positive_part = (vectors * positive) @ vectors.T
        bartlett_weight = 1.0 - lag / float(q + 1)
        inflation_operator += 2.0 * bartlett_weight * positive_part

    worst_inflation = max(
        1.0,
        float(np.linalg.eigvalsh((inflation_operator + inflation_operator.T) / 2.0)[-1]),
    )
    rho = 1.0 / worst_inflation
    return OperatorDependenceEstimate(
        rho=float(rho),
        inflation_factor=float(worst_inflation),
        score_dimension=score_dimension,
        identifiable_score_rank=rank,
        max_lag=q,
    )


def gaussian_overlap_covariance_ratio(
    run_lengths: Iterable[int],
    horizon: int,
) -> DependenceEstimate:
    """Exact overlap-only covariance ESS ratio for iid Gaussian returns.

    For overlapping ``h``-period sums, the correlation of centered squared
    portfolio returns at lag ``ell < h`` is ``(1 - ell/h)^2``.  Pair counts are
    computed within runs, so no artificial adjacency is created when separate
    episodes are concatenated.  This function is a benchmark; heteroskedastic,
    heavy-tailed, or serially dependent returns require a run-respecting HAC or
    bootstrap estimate.
    """

    lengths = tuple(int(length) for length in run_lengths)
    h = int(horizon)
    raw = horizon_window_count(lengths, h)
    if raw == 0:
        return DependenceEstimate(0.0, None, (), 0, "iid-gaussian-overlap-exact")
    autocorrelations: list[float] = []
    inflation = 1.0
    for lag in range(1, h):
        eligible_pairs = sum(max(0, length - h + 1 - lag) for length in lengths)
        correlation = (1.0 - lag / float(h)) ** 2
        autocorrelations.append(correlation)
        inflation += 2.0 * (eligible_pairs / raw) * correlation
    rho = 1.0 / inflation
    return DependenceEstimate(
        rho=float(rho),
        inflation_factor=float(inflation),
        autocorrelations=tuple(autocorrelations),
        max_lag=max(0, h - 1),
        method="iid-gaussian-overlap-exact",
    )


def support_budget(
    *,
    ambient_dimension: int,
    run_lengths: Iterable[int],
    horizon: int,
    dependence_ratio: float,
    alpha: float,
    spectral_rank: int,
) -> SupportBudget:
    """Apply the legacy P6/TPT dimension-supply diagnostic.

    ``k_max = min(p, floor(alpha * rho * n_c(h)), k_spectral)``.
    """

    p = int(ambient_dimension)
    if p < 1:
        raise ValueError("ambient_dimension must be positive")
    lengths = tuple(int(length) for length in run_lengths)
    raw = horizon_window_count(lengths, horizon)
    rho = float(dependence_ratio)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("dependence_ratio must lie in [0, 1]")
    safety = float(alpha)
    if not 0.0 < safety <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    spectral = int(spectral_rank)
    if spectral < 0 or spectral > p:
        raise ValueError("spectral_rank must lie between zero and p")

    effective = rho * raw
    sample_cap = max(0, floor(safety * effective))
    supported = min(p, sample_cap, spectral)
    return SupportBudget(
        ambient_dimension=p,
        horizon=int(horizon),
        run_lengths=lengths,
        raw_horizon_windows=raw,
        dependence_ratio=rho,
        effective_horizon_windows=effective,
        alpha=safety,
        sample_rank_cap=sample_cap,
        spectral_rank=spectral,
        supported_rank=supported,
    )
