"""Decision-specific uncertainty certificates for portfolio variance queries.

The fixed-weight HAC certificate is an implementation of the risk-query idea
studied by Fan, Liao, and Shi's H-CLUB work.  P6/TPT's possible contribution is
not the existence of such bounds; it is conditioning and governing them by a
causal state/horizon/stopping contract.  Optimizer-selected weights require an
honest fold, a uniform bound, or selection-aware resampling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from typing import Any, Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .resampling import contiguous_segment_groups, lagged_group_pairs


@dataclass(frozen=True)
class PortfolioRiskCertificate:
    variance_estimate: float
    standard_error: float
    error_bound: float
    lower_variance: float
    upper_variance: float
    relative_error_bound: float | None
    confidence: float
    n_samples: int
    max_lag: int
    weights_data_independent: bool
    selection_valid: bool
    dependence_policy_validated: bool
    weights_fingerprint: str
    contract_fingerprint: str | None
    method: str = "fixed-weight-run-aware-hac"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiversificationGainCertificate:
    """Paired certificate for benchmark variance minus candidate variance."""

    gain_estimate: float
    standard_error: float
    error_bound: float
    lower_gain: float
    upper_gain: float
    minimum_required_gain: float
    diversification_certified: bool
    confidence: float
    n_samples: int
    max_lag: int
    equal_budget_verified: bool
    weights_data_independent: bool
    selection_valid: bool
    dependence_policy_validated: bool
    contract_fingerprint: str | None
    candidate_weights_fingerprint: str
    benchmark_weights_fingerprint: str
    simultaneous_family_size: int = 1
    method: str = "paired-fixed-weights-run-aware-hac"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_aware_hac_standard_error(
    centered_scores: np.ndarray,
    groups: tuple[np.ndarray, ...],
    max_lag: int,
    *,
    positive_lag_covariances: bool,
) -> float:
    """Standard error of a sample mean from centered, dimensionless scores."""

    n = centered_scores.size
    variance_of_sum = float(np.sum(centered_scores**2))
    for lag in range(1, max_lag + 1):
        left, right = lagged_group_pairs(groups, lag)
        if left.size == 0:
            continue
        lag_sum = float(np.sum(centered_scores[left] * centered_scores[right]))
        if positive_lag_covariances:
            lag_sum = max(0.0, lag_sum)
        weight = 1.0 - lag / float(max_lag + 1)
        variance_of_sum += 2.0 * weight * lag_sum
    return float(np.sqrt(max(0.0, variance_of_sum)) / n)


def _estimated_mean_variance(
    centered_returns: np.ndarray,
    groups: tuple[np.ndarray, ...],
    max_lag: int,
) -> float:
    """Estimate the sample-mean variance for covariance centering bias.

    For iid observations and lag zero this is ``m2/(n-1)``, making
    ``m2 + Var(mean)`` equal the usual unbiased sample variance.  The Bartlett
    extension corrects the much larger centering loss under persistent returns.
    """

    n = centered_returns.size
    variance_of_sum = float(np.sum(centered_returns**2))
    for lag in range(1, max_lag + 1):
        left, right = lagged_group_pairs(groups, lag)
        if left.size == 0:
            continue
        lag_sum = float(np.sum(centered_returns[left] * centered_returns[right]))
        weight = 1.0 - lag / float(max_lag + 1)
        variance_of_sum += 2.0 * weight * lag_sum
    # The n/(n-1) factor reproduces the exact iid sample-variance correction.
    return max(0.0, variance_of_sum) / (n * float(n - 1))


def weights_fingerprint(weights: ArrayLike) -> str:
    """Canonical SHA-256 fingerprint for a finite float64 weight vector."""

    array = np.array(weights, dtype="<f8", copy=True).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("weights must be a finite non-empty vector")
    array[array == 0.0] = 0.0  # canonicalize negative zero
    payload = f"{array.size}:".encode("ascii") + array.tobytes(order="C")
    return sha256(payload).hexdigest()


def fixed_weight_variance_certificate(
    horizon_samples: ArrayLike,
    weights: ArrayLike,
    *,
    confidence: float = 0.95,
    max_lag: int | None = None,
    segment_ids: Sequence[Hashable] | None = None,
    positive_lag_covariances: bool = False,
    weights_data_independent: bool = False,
    dependence_policy_validated: bool = False,
    contract_fingerprint: str | None = None,
) -> PortfolioRiskCertificate:
    """Estimate ``w' Sigma w`` and a run-aware asymptotic error bound.

    The certificate is selection-valid only when the supplied weights were not
    selected using these same samples.  For an optimized portfolio, use an
    honest evaluation fold or a procedure that recomputes the full optimizer in
    each resample; setting ``weights_data_independent=True`` is an explicit
    caller assertion, not something this function can infer.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    w = np.asarray(weights, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[1] != w.size:
        raise ValueError("samples and weights have incompatible dimensions")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(w)):
        raise ValueError("samples and weights must be finite")
    if float(np.max(np.abs(w))) == 0.0:
        raise ValueError("weights cannot be zero")
    n = x.shape[0]
    if n < 3:
        raise ValueError("at least three horizon samples are required")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    groups = contiguous_segment_groups(segment_ids, n)
    fingerprint = None if contract_fingerprint is None else str(contract_fingerprint).strip()
    if fingerprint == "":
        raise ValueError("contract_fingerprint cannot be empty")
    weight_hash = weights_fingerprint(w)
    q = (
        min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None
        else min(n - 1, max(0, int(max_lag)))
    )

    portfolio_returns = x @ w
    portfolio_returns -= np.mean(portfolio_returns)
    scale = float(np.max(np.abs(portfolio_returns)))
    if scale == 0.0:
        return PortfolioRiskCertificate(
            variance_estimate=0.0,
            standard_error=0.0,
            error_bound=0.0,
            lower_variance=0.0,
            upper_variance=0.0,
            relative_error_bound=None,
            confidence=level,
            n_samples=n,
            max_lag=q,
            weights_data_independent=bool(weights_data_independent),
            selection_valid=bool(weights_data_independent),
            dependence_policy_validated=bool(dependence_policy_validated),
            weights_fingerprint=weight_hash,
            contract_fingerprint=fingerprint,
            method="degenerate-fixed-weight-run-aware-hac",
        )
    normalized = portfolio_returns / scale
    second_moment = float(np.mean(normalized**2))
    variance_estimate_normalized = second_moment + _estimated_mean_variance(
        normalized,
        groups,
        q,
    )
    scores = normalized**2 - second_moment

    standard_error_normalized = (n / float(n - 1)) * _run_aware_hac_standard_error(
        scores,
        groups,
        q,
        positive_lag_covariances=positive_lag_covariances,
    )

    variance_estimate = variance_estimate_normalized * scale**2
    standard_error = standard_error_normalized * scale**2
    critical = float(norm.ppf((1.0 + level) / 2.0))
    error_bound = critical * standard_error
    relative = None if variance_estimate == 0.0 else error_bound / variance_estimate
    return PortfolioRiskCertificate(
        variance_estimate=float(variance_estimate),
        standard_error=float(standard_error),
        error_bound=float(error_bound),
        lower_variance=max(0.0, float(variance_estimate - error_bound)),
        upper_variance=float(variance_estimate + error_bound),
        relative_error_bound=None if relative is None else float(relative),
        confidence=level,
        n_samples=n,
        max_lag=q,
        weights_data_independent=bool(weights_data_independent),
        selection_valid=bool(weights_data_independent),
        dependence_policy_validated=bool(dependence_policy_validated),
        weights_fingerprint=weight_hash,
        contract_fingerprint=fingerprint,
    )


def fixed_weight_diversification_gain_certificate(
    horizon_samples: ArrayLike,
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    *,
    confidence: float = 0.95,
    minimum_required_gain: float = 0.0,
    max_lag: int | None = None,
    segment_ids: Sequence[Hashable] | None = None,
    positive_lag_covariances: bool = False,
    weights_data_independent: bool = False,
    dependence_policy_validated: bool = False,
    require_equal_budget: bool = True,
    contract_fingerprint: str | None = None,
) -> DiversificationGainCertificate:
    """Certify a paired population-variance reduction on an honest sample.

    The target is ``v' Sigma v - w' Sigma w`` for benchmark ``v`` and
    candidate ``w``.  Pairing the two squared returns preserves covariance and
    directly tests the claimed diversification improvement.  A positive lower
    bound is called *earned diversification* only when the weights were fixed
    independently of this evaluation sample.  The normal/HAC interval is
    asymptotic; heavy-tail and finite-sample work should substitute a covered
    robust or block-bootstrap procedure.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    candidate = np.asarray(candidate_weights, dtype=float).reshape(-1)
    benchmark = np.asarray(benchmark_weights, dtype=float).reshape(-1)
    if x.ndim != 2 or candidate.size != x.shape[1] or benchmark.size != x.shape[1]:
        raise ValueError("samples and weights have incompatible dimensions")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(benchmark)):
        raise ValueError("samples and weights must be finite")
    if float(np.max(np.abs(candidate))) == 0.0 or float(np.max(np.abs(benchmark))) == 0.0:
        raise ValueError("candidate and benchmark must both have nonzero risky exposure")
    n = x.shape[0]
    if n < 3:
        raise ValueError("at least three horizon samples are required")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    required = float(minimum_required_gain)
    if not np.isfinite(required):
        raise ValueError("minimum_required_gain must be finite")
    budget_scale = max(1.0, abs(float(np.sum(candidate))), abs(float(np.sum(benchmark))))
    equal_budget = abs(float(np.sum(candidate) - np.sum(benchmark))) <= 1e-10 * budget_scale
    if require_equal_budget and not equal_budget:
        raise ValueError("candidate and benchmark must have the same risky budget")
    groups = contiguous_segment_groups(segment_ids, n)
    q = (
        min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None
        else min(n - 1, max(0, int(max_lag)))
    )

    centered = x - np.mean(x, axis=0, keepdims=True)
    candidate_returns = centered @ candidate
    benchmark_returns = centered @ benchmark
    scale = max(
        float(np.max(np.abs(candidate_returns))),
        float(np.max(np.abs(benchmark_returns))),
    )
    if scale == 0.0:
        gain = 0.0
        standard_error = 0.0
    else:
        scores = (benchmark_returns / scale) ** 2 - (candidate_returns / scale) ** 2
        gain_normalized = float(np.mean(scores))
        gain_normalized += _estimated_mean_variance(
            benchmark_returns / scale,
            groups,
            q,
        )
        gain_normalized -= _estimated_mean_variance(
            candidate_returns / scale,
            groups,
            q,
        )
        scores -= np.mean(scores)
        standard_error_normalized = n / float(n - 1) * _run_aware_hac_standard_error(
            scores,
            groups,
            q,
            positive_lag_covariances=positive_lag_covariances,
        )
        gain = gain_normalized * scale**2
        standard_error = standard_error_normalized * scale**2
    critical = float(norm.ppf((1.0 + level) / 2.0))
    error_bound = critical * standard_error
    lower = gain - error_bound
    upper = gain + error_bound
    valid = bool(weights_data_independent)
    certified = valid and bool(dependence_policy_validated) and lower > required
    fingerprint = None if contract_fingerprint is None else str(contract_fingerprint).strip()
    if fingerprint == "":
        raise ValueError("contract_fingerprint cannot be empty")
    return DiversificationGainCertificate(
        gain_estimate=float(gain),
        standard_error=float(standard_error),
        error_bound=float(error_bound),
        lower_gain=float(lower),
        upper_gain=float(upper),
        minimum_required_gain=required,
        diversification_certified=certified,
        confidence=level,
        n_samples=n,
        max_lag=q,
        equal_budget_verified=equal_budget,
        weights_data_independent=bool(weights_data_independent),
        selection_valid=valid,
        dependence_policy_validated=bool(dependence_policy_validated),
        contract_fingerprint=fingerprint,
        candidate_weights_fingerprint=weights_fingerprint(candidate),
        benchmark_weights_fingerprint=weights_fingerprint(benchmark),
    )


def sealed_family_diversification_certificates(
    horizon_samples: ArrayLike,
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    *,
    family_confidence: float = 0.95,
    **kwargs: Any,
) -> tuple[DiversificationGainCertificate, ...]:
    """Bonferroni-certify a finite training-sealed candidate library."""

    candidates = np.asarray(candidate_weights, dtype=float)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[0] < 1:
        raise ValueError("candidate_weights must contain at least one portfolio")
    level = float(family_confidence)
    if not 0.0 < level < 1.0:
        raise ValueError("family_confidence must lie strictly between zero and one")
    marginal_confidence = 1.0 - (1.0 - level) / candidates.shape[0]
    return tuple(
        replace(
            fixed_weight_diversification_gain_certificate(
            horizon_samples,
            candidate,
            benchmark_weights,
            confidence=marginal_confidence,
            **kwargs,
            ),
            simultaneous_family_size=candidates.shape[0],
            method="sealed-family-bonferroni-paired-run-aware-hac",
        )
        for candidate in candidates
    )
