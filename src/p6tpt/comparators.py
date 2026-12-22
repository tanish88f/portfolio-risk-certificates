"""External comparators: H-CLUB and Robust H-CLUB.

The confirmatory protocol names these as mandatory prior-art baselines.  Without
them the project cannot claim anything over existing work, so they are
implemented here as honestly as this codebase can manage.

**These are re-implementations in the spirit of the papers, not source-hashed
replications.**  The protocol still requires author or documented-replication
code before any published claim.  What is implemented:

* **H-CLUB** -- Fan, Liao & Shi (2015), *Risks of Large Portfolios*.  Their
  high-confidence bound for :math:`|w'(\\hat\\Sigma-\\Sigma)w|`.  For a *paired*
  query the estimator reduces exactly to the mean of the score sequence
  :math:`d_i = (v'x_i)^2 - (w'x_i)^2`, because
  :math:`d'\\hat\\sigma = \\text{mean}(d_i)` for :math:`d=\\mathrm{svec}(vv'-ww')`.
  So H-CLUB for this query *is* a sample covariance plus a HAC interval --
  structurally the v0.2 engine.  That equivalence is worth stating plainly: this
  project never had a novel estimator, only a novel wrapper.

* **Robust H-CLUB** -- Fan, Han, Liu & Vickers (2016), *Robust Inference of Risks
  of Large Portfolios*.  Their genuine addition is a **rank-based** covariance
  estimator that is consistent for elliptical families with heavy tails, plus a
  circular block bootstrap.  That is implemented here.

  The paper uses Kendall's tau with :math:`\\Sigma_{ij}\\propto\\sin(\\pi\\tau/2)`.
  This module uses **Spearman** with :math:`2\\sin(\\pi\\rho_S/6)`, the analogous
  transform for elliptical families, because Spearman is computable for all
  pairs in one vectorised pass while Kendall is O(p^2) separate calls and made
  the benchmark intractable.  The substitution is documented rather than hidden;
  both are rank transforms with the same purpose and neither is the author's
  exact code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm, rankdata

from .certificate import weights_fingerprint


@dataclass(frozen=True)
class ComparatorCertificate:
    gain_estimate: float
    lower_gain: float
    upper_gain: float
    minimum_required_gain: float
    diversification_certified: bool
    confidence: float
    n_samples: int
    method: str
    candidate_weights_fingerprint: str
    benchmark_weights_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate(x, w, v):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    w = np.asarray(w, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    if x.ndim != 2 or w.size != x.shape[1] or v.size != x.shape[1]:
        raise ValueError("samples and weights have incompatible dimensions")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(np.isfinite(v))):
        raise ValueError("samples and weights must be finite")
    if x.shape[0] < 16:
        raise ValueError("at least sixteen samples are required")
    return x, w, v


def hclub_gain_certificate(
    horizon_samples: ArrayLike,
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    *,
    confidence: float = 0.95,
    minimum_required_gain: float = 0.0,
    max_lag: int | None = None,
) -> ComparatorCertificate:
    """H-CLUB-style bound for the paired gain: sample covariance + HAC interval.

    Bandwidth follows the usual ``4(n/100)^(2/9)`` rule when not supplied.
    """

    x, w, v = _validate(horizon_samples, candidate_weights, benchmark_weights)
    n = x.shape[0]
    centered = x - x.mean(axis=0, keepdims=True)
    d = (centered @ v) ** 2 - (centered @ w) ** 2
    theta = float(d.mean())

    q = (min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
         if max_lag is None else min(n - 1, max(0, int(max_lag))))
    e = d - theta
    var_sum = float(e @ e)
    for lag in range(1, q + 1):
        cov = float(e[: n - lag] @ e[lag:])
        var_sum += 2.0 * (1.0 - lag / (q + 1.0)) * cov
    se = float(np.sqrt(max(0.0, var_sum)) / n)

    crit = float(norm.ppf((1.0 + confidence) / 2.0))
    lower, upper = theta - crit * se, theta + crit * se
    return ComparatorCertificate(
        gain_estimate=theta, lower_gain=lower, upper_gain=upper,
        minimum_required_gain=float(minimum_required_gain),
        diversification_certified=bool(lower > minimum_required_gain),
        confidence=float(confidence), n_samples=n,
        method="hclub-sample-covariance-hac",
        candidate_weights_fingerprint=weights_fingerprint(w),
        benchmark_weights_fingerprint=weights_fingerprint(v),
    )


def rank_covariance(x: np.ndarray) -> np.ndarray:
    """Elliptical rank-based covariance via Spearman: ``2 sin(pi rho_S / 6)``.

    Scale is restored with the median absolute deviation (x1.4826), which is the
    robust analogue of the standard deviation and does not require a finite
    fourth moment.
    """

    n, p = x.shape
    # Vectorised column ranks via double argsort.  apply_along_axis(rankdata)
    # sits inside the bootstrap's inner loop and made a single Robust H-CLUB
    # certificate take 2.76 s.  Ties are measure-zero for continuous data; where
    # they are not, rankdata's average-rank convention differs immaterially here.
    order = np.argsort(x, axis=0)
    ranks = np.empty_like(order, dtype=float)
    rows = np.arange(n)[:, None]
    ranks[order, np.arange(p)[None, :]] = rows
    rho = np.corrcoef(ranks, rowvar=False)
    if p == 1:
        rho = np.ones((1, 1))
    corr = 2.0 * np.sin(np.pi * np.clip(rho, -1.0, 1.0) / 6.0)
    np.fill_diagonal(corr, 1.0)
    mad = np.median(np.abs(x - np.median(x, axis=0, keepdims=True)), axis=0) * 1.4826
    mad = np.where(mad <= 0, 1e-12, mad)
    cov = corr * np.outer(mad, mad)
    # project to the nearest PSD matrix; the rank transform does not guarantee it
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2.0)
    return (vecs * np.maximum(vals, 0.0)) @ vecs.T


def robust_hclub_gain_certificate(
    horizon_samples: ArrayLike,
    candidate_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    *,
    confidence: float = 0.95,
    minimum_required_gain: float = 0.0,
    n_bootstrap: int = 300,
    block_length: int | None = None,
    random_state: int | None = 0,
) -> ComparatorCertificate:
    """Robust H-CLUB: rank-based covariance + circular block bootstrap.

    The bootstrap is full-pipeline for this estimator: each resample recomputes
    the rank covariance from resampled raw rows, so the interval reflects
    estimator variability rather than only score variability.
    """

    x, w, v = _validate(horizon_samples, candidate_weights, benchmark_weights)
    n = x.shape[0]

    def query(sample: np.ndarray) -> float:
        cov = rank_covariance(sample)
        return float(v @ cov @ v - w @ cov @ w)

    theta = query(x)
    block = (max(2, int(round(n ** (1.0 / 3.0)))) if block_length is None
             else int(np.clip(block_length, 2, n // 2)))
    rng = np.random.default_rng(random_state)
    draws = np.empty(n_bootstrap)
    n_blocks = int(np.ceil(n / block))
    for b in range(n_bootstrap):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        draws[b] = query(x[idx])

    lo_q, hi_q = np.quantile(draws, [(1 - confidence) / 2, (1 + confidence) / 2])
    # basic (pivotal) bootstrap interval -- recentres on theta rather than
    # inheriting the resample distribution's location
    lower, upper = 2 * theta - hi_q, 2 * theta - lo_q
    return ComparatorCertificate(
        gain_estimate=theta, lower_gain=float(lower), upper_gain=float(upper),
        minimum_required_gain=float(minimum_required_gain),
        diversification_certified=bool(lower > minimum_required_gain),
        confidence=float(confidence), n_samples=n,
        method="robust-hclub-spearman-rank-covariance-circular-block-bootstrap",
        candidate_weights_fingerprint=weights_fingerprint(w),
        benchmark_weights_fingerprint=weights_fingerprint(v),
    )
