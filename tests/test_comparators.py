"""Regressions for the H-CLUB / Robust H-CLUB comparators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import rankdata

from p6tpt import (
    hclub_gain_certificate,
    rank_covariance,
    robust_hclub_gain_certificate,
)


def test_vectorised_ranks_match_scipy_rankdata() -> None:
    """The double-argsort hot-path replacement must be exactly equivalent."""

    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 5))
    order = np.argsort(x, axis=0)
    ranks = np.empty_like(order, dtype=float)
    ranks[order, np.arange(5)[None, :]] = np.arange(500)[:, None]
    reference = np.apply_along_axis(rankdata, 0, x)
    np.testing.assert_allclose(
        np.corrcoef(ranks, rowvar=False),
        np.corrcoef(reference, rowvar=False),
        atol=1e-12,
    )


def test_rank_covariance_is_consistent_for_gaussian_data() -> None:
    """Error must shrink with n -- it is a consistency property, not exactness."""

    rng = np.random.default_rng(1)
    p = 4
    truth = np.eye(p) * 0.6 + np.ones((p, p)) * 0.4
    chol = np.linalg.cholesky(truth)
    errs = []
    for n in (2_000, 50_000):
        x = rng.normal(size=(n, p)) @ chol.T
        est = rank_covariance(x)
        errs.append(float(np.max(np.abs(est - truth))))
    assert errs[1] < errs[0], "rank covariance must converge as n grows"
    assert errs[1] < 0.08


def test_rank_covariance_is_psd_and_symmetric() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_t(3, size=(400, 5))
    cov = rank_covariance(x)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(cov))) >= -1e-10


def test_rank_covariance_resists_a_single_extreme_outlier() -> None:
    """The whole point of the rank estimator: bounded influence."""

    rng = np.random.default_rng(3)
    p = 4
    x = rng.normal(size=(1000, p))
    contaminated = x.copy()
    contaminated[0] = 500.0

    sample_shift = np.max(np.abs(np.cov(contaminated, rowvar=False)
                                 - np.cov(x, rowvar=False)))
    rank_shift = np.max(np.abs(rank_covariance(contaminated) - rank_covariance(x)))
    assert rank_shift < sample_shift / 50, (
        f"rank estimator shifted {rank_shift:.4f} vs sample {sample_shift:.4f}"
    )


def test_hclub_reduces_to_the_paired_score_mean() -> None:
    """Stated in the module docstring; pin it so the equivalence stays visible."""

    rng = np.random.default_rng(5)
    p = 4
    x = rng.normal(size=(400, p))
    v = np.zeros(p); v[0] = 1.0
    w = np.full(p, 1.0 / p)
    cert = hclub_gain_certificate(x, w, v)
    centered = x - x.mean(axis=0, keepdims=True)
    expected = float((((centered @ v) ** 2 - (centered @ w) ** 2)).mean())
    assert cert.gain_estimate == pytest.approx(expected, rel=1e-12)


def test_comparators_both_certify_a_real_gain() -> None:
    rng = np.random.default_rng(7)
    p = 5
    x = rng.normal(size=(600, p))
    v = np.zeros(p); v[0] = 1.0
    w = np.full(p, 1.0 / p)
    assert hclub_gain_certificate(x, w, v).diversification_certified
    assert robust_hclub_gain_certificate(
        x, w, v, n_bootstrap=150).diversification_certified


def test_comparators_refuse_a_worse_candidate() -> None:
    rng = np.random.default_rng(11)
    p = 5
    x = rng.normal(size=(600, p))
    w = np.zeros(p); w[0] = 1.0          # concentrated candidate
    v = np.full(p, 1.0 / p)              # diversified benchmark
    assert not hclub_gain_certificate(x, w, v).diversification_certified
    assert not robust_hclub_gain_certificate(
        x, w, v, n_bootstrap=150).diversification_certified


def test_robust_hclub_is_deterministic_given_random_state() -> None:
    rng = np.random.default_rng(13)
    p = 4
    x = rng.normal(size=(400, p))
    v = np.zeros(p); v[0] = 1.0
    w = np.full(p, 1.0 / p)
    kw = dict(n_bootstrap=120, random_state=99)
    a = robust_hclub_gain_certificate(x, w, v, **kw)
    b = robust_hclub_gain_certificate(x, w, v, **kw)
    assert (a.lower_gain, a.upper_gain) == (b.lower_gain, b.upper_gain)
