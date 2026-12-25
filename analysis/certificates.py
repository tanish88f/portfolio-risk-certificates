"""Interval rules for a claimed variance reduction v'Sv - w'Sw.

All rules use the paired score s_i = (v'x_i)^2 - (w'x_i)^2 of the demeaned returns.

``block_bootstrap``  studentised circular block bootstrap, block length set by the
                     integrated autocorrelation time of the scores.
``kernel``           normal interval with a Bartlett long-run variance and a small-sample
                     correction for the estimated mean.
``hclub``            H-CLUB (Fan, Liao and Shi 2015) for a paired query.
``robust_hclub``     Robust H-CLUB (Fan, Han, Liu and Vickers 2016), re-implemented with
                     Spearman instead of Kendall correlation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float


def paired_scores(x: np.ndarray, w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(v'x)^2 - (w'x)^2 for demeaned returns; candidate w, benchmark v."""
    c = x - x.mean(axis=0, keepdims=True)
    return (c @ v) ** 2 - (c @ w) ** 2


def autocorrelation_time(scores: np.ndarray) -> float:
    """1 + 2 sum of autocorrelations, cut by Geyer's initial positive sequence."""
    x = np.asarray(scores, dtype=float)
    n = x.size
    if n < 8:
        return 1.0
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0.0:
        return 1.0
    cap = min(n // 2 - 1, 2000)
    if cap < 2:
        return 1.0
    total = 0.0
    lag = 1
    while lag + 1 <= cap:                       # pairs (1,2), (3,4), ... as in Geyer's rule
        pair = (float(x[: n - lag] @ x[lag:]) + float(x[: n - lag - 1] @ x[lag + 1:])) / denom
        if pair <= 0.0:
            break
        total += pair
        lag += 2
    return float(max(1.0, 1.0 + 2.0 * total))


def block_length(scores: np.ndarray) -> int:
    n = scores.size
    return int(np.clip(np.ceil(4.0 * autocorrelation_time(scores)), 2, max(2, n // 8)))


def _block_se(values: np.ndarray, block: int) -> np.ndarray:
    """Standard error from non-overlapping block means, along the last axis."""
    k = values.shape[-1] // block
    if k < 2:
        return np.full(values.shape[:-1], np.inf)
    means = values[..., : k * block].reshape(*values.shape[:-1], k, block).mean(axis=-1)
    return means.std(axis=-1, ddof=1) / np.sqrt(k)


def _circular_resamples(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def block_bootstrap(x, w, v, *, level: float = 0.95, n_boot: int = 800, seed: int = 0) -> Interval:
    """Studentised circular block bootstrap interval for the mean paired score."""
    scores = paired_scores(np.asarray(x, float), np.asarray(w, float), np.asarray(v, float))
    n = scores.size
    if n < 16:
        raise ValueError("at least sixteen observations are required")
    block = block_length(scores)
    theta = float(scores.mean())
    se0 = float(_block_se(scores, block))
    rng = np.random.default_rng(seed)
    resampled = scores[_circular_resamples(n, block, n_boot, rng)]
    se_b = _block_se(resampled, block)
    keep = np.isfinite(se_b) & (se_b > 0.0)
    t_stats = (resampled.mean(axis=1)[keep] - theta) / se_b[keep]
    if t_stats.size < 32 or not np.isfinite(se0) or se0 <= 0.0:
        boot = scores[_circular_resamples(n, block, n_boot, rng)].mean(axis=1)
        lower, upper = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    else:
        hi_q, lo_q = np.quantile(t_stats, [(1 + level) / 2, (1 - level) / 2])
        lower, upper = theta - hi_q * se0, theta - lo_q * se0
    return Interval(theta, float(lower), float(upper))


def _bartlett_lag(n: int) -> int:
    return min(n - 1, max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))


def _bartlett_sum(e: np.ndarray, q: int) -> float:
    """sum_i e_i^2 + 2 sum_{l<=q} (1 - l/(q+1)) sum_i e_i e_{i+l}."""
    total = float(e @ e)
    for lag in range(1, q + 1):
        total += 2.0 * (1.0 - lag / (q + 1.0)) * float(e[: e.size - lag] @ e[lag:])
    return total


def kernel(x, w, v, *, level: float = 0.95) -> Interval:
    """Normal interval with Bartlett standard error and estimated-mean correction."""
    x = np.asarray(x, float)
    n = x.shape[0]
    c = x - x.mean(axis=0, keepdims=True)
    rc, rb = c @ np.asarray(w, float), c @ np.asarray(v, float)
    scale = max(np.abs(rc).max(), np.abs(rb).max())
    if scale == 0.0:
        return Interval(0.0, 0.0, 0.0)
    q = _bartlett_lag(n)
    scores = (rb / scale) ** 2 - (rc / scale) ** 2

    def mean_variance(r):  # variance of the sample mean of the returns r
        return max(0.0, _bartlett_sum(r, q)) / (n * float(n - 1))

    gain = float(scores.mean()) + mean_variance(rb / scale) - mean_variance(rc / scale)
    e = scores - scores.mean()
    se = n / float(n - 1) * np.sqrt(max(0.0, _bartlett_sum(e, q))) / n
    gain, se = gain * scale**2, float(se) * scale**2
    z = norm.ppf((1.0 + level) / 2.0)
    return Interval(float(gain), float(gain - z * se), float(gain + z * se))


def hclub(x, w, v, *, level: float = 0.95) -> Interval:
    """Sample covariance with a Bartlett standard error (H-CLUB for a paired query)."""
    d = paired_scores(np.asarray(x, float), np.asarray(w, float), np.asarray(v, float))
    n = d.size
    theta = float(d.mean())
    se = float(np.sqrt(max(0.0, _bartlett_sum(d - theta, _bartlett_lag(n)))) / n)
    z = float(norm.ppf((1.0 + level) / 2.0))
    return Interval(theta, theta - z * se, theta + z * se)


def rank_covariance_stack(samples: np.ndarray) -> np.ndarray:
    """For each sample (rows n, columns p) of a stack: 2 sin(pi rho_S / 6) correlation with
    median-absolute-deviation scales, projected to the positive semidefinite cone."""
    b, n, p = samples.shape
    ranks = np.empty_like(samples)
    np.put_along_axis(ranks, np.argsort(samples, axis=1), np.arange(n, dtype=float)[None, :, None]
                      * np.ones((b, 1, p)), axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    cov = ranks.transpose(0, 2, 1) @ ranks
    d = np.sqrt(np.einsum("bii->bi", cov))
    rho = np.clip(cov / (d[:, :, None] * d[:, None, :]), -1.0, 1.0)
    corr = 2.0 * np.sin(np.pi * rho / 6.0)
    corr[:, np.arange(p), np.arange(p)] = 1.0
    mad = np.median(np.abs(samples - np.median(samples, axis=1, keepdims=True)), axis=1) * 1.4826
    mad = np.where(mad <= 0, 1e-12, mad)
    cov = corr * mad[:, :, None] * mad[:, None, :]
    vals, vecs = np.linalg.eigh((cov + cov.transpose(0, 2, 1)) / 2.0)
    return (vecs * np.maximum(vals, 0.0)[:, None, :]) @ vecs.transpose(0, 2, 1)


def robust_hclub(x, w, v, *, level: float = 0.95, n_boot: int = 300, seed: int = 0) -> Interval:
    """Rank-based covariance with a circular block bootstrap (basic interval)."""
    x, w, v = (np.asarray(a, float) for a in (x, w, v))
    n = x.shape[0]
    block = max(2, int(round(n ** (1.0 / 3.0))))
    idx = _circular_resamples(n, block, n_boot, np.random.default_rng(seed))
    covs = rank_covariance_stack(np.concatenate([x[None], x[idx]]))
    values = np.einsum("i,bij,j->b", v, covs, v) - np.einsum("i,bij,j->b", w, covs, w)
    theta = float(values[0])
    lo_q, hi_q = np.quantile(values[1:], [(1 - level) / 2, (1 + level) / 2])
    return Interval(theta, float(2 * theta - hi_q), float(2 * theta - lo_q))
