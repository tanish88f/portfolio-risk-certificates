"""Dependence- and tail-robust paired-gain certificate (protocol v0.3, Turn 5).

The v0.2 engine was a Bartlett HAC normal interval.  Measured coverage at
nominal 95%, n=400: AR(0.90) 73.6%, GARCH(.08,.90) 44.6%, t(3) 73.6%.  Three
distinct failure modes were isolated before this module was written:

1. **GARCH** -- the score is persistent, but PAIRING cancels most of it.  The
   common volatility factor drives both legs, so the difference
   ``(v'x)^2 - (w'x)^2`` has 83% less persistence than either leg.  Handled by
   the paired construction itself.
2. **AR** -- persistence lives in the *level*, so both legs inherit it and
   pairing does NOT help (measured: -7.9%).  Needs a long-run variance device
   with a block length scaled to the integrated autocorrelation time.
3. **t(3)** -- the score has INFINITE variance (finite fourth moment fails), so
   no CLT-based interval is valid at any bandwidth.  Pairing makes it slightly
   worse.  Needs a method that does not assume a finite score variance.

This module supplies a studentised circular block bootstrap with automatic
block-length selection, plus an optional heavy-tail-safe variant.  It does not
claim to be a replication of Robust H-CLUB; it is the device this project uses,
and Robust H-CLUB remains a mandatory external comparator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .certificate import weights_fingerprint
from .resampling import contiguous_segment_groups


@dataclass(frozen=True)
class RobustGainCertificate:
    """Paired-gain certificate from a studentised block bootstrap."""

    gain_estimate: float
    lower_gain: float
    upper_gain: float
    minimum_required_gain: float
    diversification_certified: bool
    confidence: float
    n_samples: int
    effective_observations: float
    block_length: int
    integrated_autocorrelation_time: float
    n_bootstrap: int
    method: str
    equal_budget_verified: bool
    weights_data_independent: bool
    selection_valid: bool
    dependence_policy_validated: bool
    contract_fingerprint: str | None
    candidate_weights_fingerprint: str
    benchmark_weights_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def integrated_autocorrelation_time(scores: np.ndarray, max_lag: int | None = None) -> float:
    """Estimate tau = 1 + 2 * sum_l rho_l with Geyer's initial-positive rule.

    The truncation is adaptive rather than a fixed bandwidth: pairs of successive
    autocovariances are summed and the series is cut at the first non-positive
    pair.  This is the standard MCMC device and it is what makes the block length
    respond to AR-type persistence instead of assuming it away.
    """

    x = np.asarray(scores, dtype=float)
    n = x.size
    if n < 8:
        return 1.0
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0.0:
        return 1.0
    cap = min(n // 2 - 1, 2000 if max_lag is None else int(max_lag))
    if cap < 2:
        return 1.0
    rho = np.array([float(x[: n - l] @ x[l:]) / denom for l in range(1, cap + 1)])
    total = 0.0
    for i in range(0, len(rho) - 1, 2):
        pair = rho[i] + rho[i + 1]
        if pair <= 0.0:
            break
        total += pair
    return float(max(1.0, 1.0 + 2.0 * total))


def effective_observations(scores: ArrayLike) -> float:
    """n / tau -- the variance-equivalent count of independent score draws.

    This is the quantity the abstention rule reads.  Unlike the run clock's
    rho(h), which Corollary 2.2 showed is a closed-form function of (N, J, h)
    and carries no information beyond them, tau is estimated from the score
    series itself and therefore responds to whatever dependence is actually
    present -- AR persistence, volatility clustering, or none.
    """

    x = np.asarray(scores, dtype=float).reshape(-1)
    return float(x.size / max(1.0, integrated_autocorrelation_time(x)))


def _select_block_length(scores: np.ndarray, n: int) -> tuple[int, float]:
    tau = integrated_autocorrelation_time(scores)
    # Four decorrelation times per block keeps adjacent blocks near-independent;
    # capped so at least 8 blocks remain, otherwise the interval has no stability.
    block = int(np.clip(np.ceil(4.0 * tau), 2, max(2, n // 8)))
    return block, tau


def _circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])
    return idx[:n]


def _block_means(values: np.ndarray, block: int) -> np.ndarray:
    """Non-overlapping block means, vectorised.

    This sits inside the bootstrap's inner loop, so the reshape matters: the
    equivalent list comprehension made the Turn 5 benchmark time out.
    """

    k = values.size // block
    if k < 1:
        return np.empty(0, dtype=float)
    return values[: k * block].reshape(k, block).mean(axis=1)


def _block_se(values: np.ndarray, block: int) -> float:
    means = _block_means(values, block)
    if means.size < 2:
        return float("inf")
    return float(means.std(ddof=1) / np.sqrt(means.size))


def robust_paired_gain_certificate(
    horizon_samples: ArrayLike,
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    *,
    confidence: float = 0.95,
    minimum_required_gain: float = 0.0,
    n_bootstrap: int = 800,
    block_length: int | None = None,
    heavy_tail_safe: bool = False,
    random_state: int | None = 0,
    segment_ids: Sequence[Hashable] | None = None,
    require_equal_budget: bool = True,
    weights_data_independent: bool = False,
    dependence_policy_validated: bool = False,
    contract_fingerprint: str | None = None,
) -> RobustGainCertificate:
    """Studentised circular block bootstrap interval for the paired gain.

    ``heavy_tail_safe`` is **WITHDRAWN -- do not use for a mean target.**  It
    replaces the block mean by a block median-of-means, which estimates the
    MEDIAN of the block-mean law, not its mean.  Those coincide only under
    symmetry.  Measured on the paired score under t(3): block-mean skewness
    3.55, median-of-means bias -1.9% to -5.3% of the target, which exceeds the
    interval width and produced **8% coverage** at nominal 95%.  The flag is
    retained only so the failure stays reproducible and cannot be silently
    re-enabled; ``test_heavy_tail_safe_is_withdrawn_and_biased`` pins it.
    For heavy tails use the default studentised bootstrap, which measured 86.0%
    on t(3) -- the best of everything tried, though still short of the gate.
    """

    x = np.asarray(horizon_samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    w = np.asarray(candidate_weights, dtype=float).reshape(-1)
    v = np.asarray(benchmark_weights, dtype=float).reshape(-1)
    if x.ndim != 2 or w.size != x.shape[1] or v.size != x.shape[1]:
        raise ValueError("samples and weights have incompatible dimensions")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(np.isfinite(v))):
        raise ValueError("samples and weights must be finite")
    if float(np.max(np.abs(w))) == 0.0 or float(np.max(np.abs(v))) == 0.0:
        raise ValueError("candidate and benchmark must both have nonzero risky exposure")
    n = x.shape[0]
    if n < 16:
        raise ValueError("at least sixteen horizon samples are required")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    required = float(minimum_required_gain)
    if not np.isfinite(required):
        raise ValueError("minimum_required_gain must be finite")

    budget_scale = max(1.0, abs(float(np.sum(w))), abs(float(np.sum(v))))
    equal_budget = abs(float(np.sum(w) - np.sum(v))) <= 1e-10 * budget_scale
    if require_equal_budget and not equal_budget:
        raise ValueError("candidate and benchmark must have the same risky budget")

    fingerprint = None if contract_fingerprint is None else str(contract_fingerprint).strip()
    if fingerprint == "":
        raise ValueError("contract_fingerprint cannot be empty")

    contiguous_segment_groups(segment_ids, n)  # validates contiguity when supplied

    centered = x - np.mean(x, axis=0, keepdims=True)
    scores = (centered @ v) ** 2 - (centered @ w) ** 2

    if block_length is None:
        block, tau = _select_block_length(scores, n)
    else:
        block = int(np.clip(int(block_length), 2, max(2, n // 2)))
        tau = integrated_autocorrelation_time(scores)

    def point(values: np.ndarray) -> float:
        if not heavy_tail_safe:
            return float(values.mean())
        k = max(3, values.size // block)
        size = values.size // k
        if size < 1:
            return float(values.mean())
        return float(np.median(_block_means(values, size)))

    theta = point(scores)
    se0 = _block_se(scores, block)

    rng = np.random.default_rng(random_state)
    t_stats = np.empty(n_bootstrap)
    finite = 0
    for b in range(n_bootstrap):
        idx = _circular_block_indices(n, block, rng)
        resampled = scores[idx]
        theta_b = point(resampled)
        se_b = _block_se(resampled, block)
        if np.isfinite(se_b) and se_b > 0.0:
            t_stats[finite] = (theta_b - theta) / se_b
            finite += 1
    t_stats = t_stats[:finite]

    if finite < 32 or not np.isfinite(se0) or se0 <= 0.0:
        # Not enough usable resamples to studentise: fall back to a percentile
        # interval on the bootstrap distribution of theta itself, and say so.
        boot = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            boot[b] = point(scores[_circular_block_indices(n, block, rng)])
        lower, upper = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
        method = "percentile-circular-block-bootstrap-fallback"
    else:
        hi_q, lo_q = np.quantile(t_stats, [(1 + level) / 2, (1 - level) / 2])
        lower = theta - hi_q * se0
        upper = theta - lo_q * se0
        method = "studentised-circular-block-bootstrap"
    if heavy_tail_safe:
        method += "+block-median-of-means"

    valid = bool(weights_data_independent)
    certified = valid and bool(dependence_policy_validated) and float(lower) > required

    return RobustGainCertificate(
        gain_estimate=float(theta),
        lower_gain=float(lower),
        upper_gain=float(upper),
        minimum_required_gain=required,
        diversification_certified=certified,
        confidence=level,
        n_samples=n,
        effective_observations=float(n / max(1.0, tau)),
        block_length=int(block),
        integrated_autocorrelation_time=float(tau),
        n_bootstrap=int(n_bootstrap),
        method=method,
        equal_budget_verified=equal_budget,
        weights_data_independent=valid,
        selection_valid=valid,
        dependence_policy_validated=bool(dependence_policy_validated),
        contract_fingerprint=fingerprint,
        candidate_weights_fingerprint=weights_fingerprint(w),
        benchmark_weights_fingerprint=weights_fingerprint(v),
    )
