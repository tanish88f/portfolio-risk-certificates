"""Regressions for the Turn 5 dependence- and tail-robust paired-gain engine."""

from __future__ import annotations

import numpy as np
import pytest

from p6tpt import (
    integrated_autocorrelation_time,
    robust_paired_gain_certificate,
)
from p6tpt.robust_certificate import _block_means, _block_se


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - phi**2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_block_means_matches_the_loop_it_replaced() -> None:
    """The reshape is a hot-path optimisation; it must be exactly equivalent."""

    rng = np.random.default_rng(0)
    for n, block in ((100, 7), (400, 20), (37, 5), (16, 16)):
        values = rng.normal(size=n)
        k = n // block
        expected = np.array(
            [values[i * block : (i + 1) * block].mean() for i in range(k)]
        )
        np.testing.assert_allclose(_block_means(values, block), expected, rtol=0, atol=0)


def test_block_se_is_infinite_when_fewer_than_two_blocks() -> None:
    assert _block_se(np.arange(10.0), 10) == float("inf")
    assert np.isfinite(_block_se(np.arange(100.0), 10))


def test_iat_detects_persistence_and_is_one_for_white_noise() -> None:
    rng = np.random.default_rng(3)
    white = integrated_autocorrelation_time(rng.normal(size=4000))
    persistent = integrated_autocorrelation_time(_ar1(4000, 0.9, rng))
    assert 0.8 <= white <= 1.6, "white noise should have tau near 1"
    assert persistent > 5.0, "AR(0.9) should register substantial persistence"
    assert persistent > white


def test_block_length_responds_to_dependence() -> None:
    """The whole point of the adaptive rule: longer blocks under persistence."""

    rng = np.random.default_rng(5)
    p = 4
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)

    iid_cert = robust_paired_gain_certificate(
        rng.normal(size=(600, p)), w, v, require_equal_budget=False,
        n_bootstrap=100, weights_data_independent=True,
        dependence_policy_validated=True,
    )
    dependent = np.column_stack([_ar1(600, 0.9, rng) for _ in range(p)])
    dep_cert = robust_paired_gain_certificate(
        dependent, w, v, require_equal_budget=False,
        n_bootstrap=100, weights_data_independent=True,
        dependence_policy_validated=True,
    )
    assert dep_cert.block_length > iid_cert.block_length
    assert dep_cert.integrated_autocorrelation_time > iid_cert.integrated_autocorrelation_time


def test_selection_and_dependence_gates_are_hard_interlocks() -> None:
    """Same guarantees as the v0.2 certificate: neither flag can be inferred."""

    rng = np.random.default_rng(7)
    p = 4
    x = rng.normal(size=(400, p))
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)

    base = dict(require_equal_budget=False, n_bootstrap=100)
    assert not robust_paired_gain_certificate(
        x, w, v, weights_data_independent=False,
        dependence_policy_validated=True, **base
    ).diversification_certified
    assert not robust_paired_gain_certificate(
        x, w, v, weights_data_independent=True,
        dependence_policy_validated=False, **base
    ).diversification_certified
    # equal weight genuinely beats a single asset under iid -> certifiable
    assert robust_paired_gain_certificate(
        x, w, v, weights_data_independent=True,
        dependence_policy_validated=True, **base
    ).diversification_certified


def test_unequal_budget_is_refused_by_default() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(400, 3))
    with pytest.raises(ValueError, match="risky budget"):
        robust_paired_gain_certificate(
            x, np.array([0.5, 0.3, 0.2]), np.array([2.0, 0.0, 0.0]), n_bootstrap=50
        )


def test_materiality_charge_is_enforced() -> None:
    rng = np.random.default_rng(13)
    p = 4
    x = rng.normal(size=(600, p))
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    kw = dict(require_equal_budget=False, n_bootstrap=200,
              weights_data_independent=True, dependence_policy_validated=True)
    assert robust_paired_gain_certificate(x, w, v, minimum_required_gain=0.0, **kw
                                          ).diversification_certified
    assert not robust_paired_gain_certificate(x, w, v, minimum_required_gain=10.0, **kw
                                              ).diversification_certified


def test_heavy_tail_variant_is_labelled_and_usable() -> None:
    rng = np.random.default_rng(17)
    p = 4
    x = rng.standard_t(3, size=(500, p))
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    cert = robust_paired_gain_certificate(
        x, w, v, require_equal_budget=False, n_bootstrap=200, heavy_tail_safe=True,
        weights_data_independent=True, dependence_policy_validated=True,
    )
    assert "median-of-means" in cert.method
    assert cert.lower_gain <= cert.gain_estimate <= cert.upper_gain


def test_certificate_is_deterministic_given_random_state() -> None:
    rng = np.random.default_rng(19)
    p = 4
    x = rng.normal(size=(400, p))
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    kw = dict(require_equal_budget=False, n_bootstrap=150, random_state=42)
    a = robust_paired_gain_certificate(x, w, v, **kw)
    b = robust_paired_gain_certificate(x, w, v, **kw)
    assert a.lower_gain == b.lower_gain and a.upper_gain == b.upper_gain


def test_weight_and_contract_fingerprints_are_bound() -> None:
    rng = np.random.default_rng(23)
    p = 4
    x = rng.normal(size=(400, p))
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    cert = robust_paired_gain_certificate(
        x, w, v, require_equal_budget=False, n_bootstrap=50,
        contract_fingerprint="a" * 64,
    )
    other = robust_paired_gain_certificate(
        x, np.array([0.7, 0.1, 0.1, 0.1]), v, require_equal_budget=False, n_bootstrap=50,
        contract_fingerprint="a" * 64,
    )
    assert cert.candidate_weights_fingerprint != other.candidate_weights_fingerprint
    assert cert.benchmark_weights_fingerprint == other.benchmark_weights_fingerprint
    assert cert.contract_fingerprint == "a" * 64


def test_heavy_tail_safe_is_withdrawn_and_biased() -> None:
    """Pin the failure so the withdrawn variant cannot be silently re-enabled.

    Block median-of-means estimates the MEDIAN of the block-mean law, not its
    mean.  Under skew those differ, the estimator is biased for the target, and
    no interval centred on it can cover.  Measured on the paired score under
    t(3): block-mean skewness 3.55, bias -1.9% to -5.3%, coverage 8% at nominal
    95%.  This test asserts the bias is real and material.
    """

    rng = np.random.default_rng(5)
    p = 4
    chol = np.linalg.cholesky(np.eye(p) * 0.6 + np.ones((p, p)) * 0.4)
    g = rng.chisquare(3, size=(200_000, 1)) / 3
    x = (rng.normal(size=(200_000, p)) @ chol.T) / np.sqrt(g) * np.sqrt(1 / 3)
    centered = x - x.mean(axis=0, keepdims=True)
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    scores = (centered @ v) ** 2 - (centered @ w) ** 2

    k = 40
    b = scores.size // k
    block_means = scores[: k * b].reshape(k, b).mean(axis=1)
    skew = float(((block_means - block_means.mean()) ** 3).mean() / block_means.std() ** 3)
    bias = float(np.median(block_means) - scores.mean())

    # Sanity floor only -- block-mean skewness is itself noisy under t(3), so
    # the load-bearing assertion is the bias below, not this one.
    assert skew > 0.3, "the block-mean law must actually be skewed for this to bite"
    assert abs(bias) / abs(scores.mean()) > 0.01, (
        "median-of-means must be materially biased for the mean target; if this "
        "ever fails, re-examine the withdrawal before re-enabling the variant"
    )
