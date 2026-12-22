from __future__ import annotations

import numpy as np
import pytest

from p6tpt.query import diversification_gain_query, portfolio_query, smat, svec


def test_svec_is_frobenius_isometry_and_round_trips() -> None:
    rng = np.random.default_rng(88)
    first = rng.normal(size=(7, 7))
    second = rng.normal(size=(7, 7))
    first = (first + first.T) / 2.0
    second = (second + second.T) / 2.0
    assert svec(first) @ svec(second) == pytest.approx(float(np.sum(first * second)))
    np.testing.assert_allclose(smat(svec(first)), first)


def test_portfolio_query_exactly_reproduces_variance() -> None:
    rng = np.random.default_rng(89)
    root = rng.normal(size=(9, 9))
    covariance = root @ root.T
    weights = rng.normal(size=9)
    query_value = float(portfolio_query(weights) @ svec(covariance))
    assert query_value == pytest.approx(float(weights @ covariance @ weights))


def test_paired_query_exactly_reproduces_diversification_gain() -> None:
    rng = np.random.default_rng(90)
    root = rng.normal(size=(5, 5))
    covariance = root @ root.T
    candidate = rng.normal(size=5)
    benchmark = rng.normal(size=5)
    query_value = float(
        diversification_gain_query(candidate, benchmark) @ svec(covariance)
    )
    expected = float(
        benchmark @ covariance @ benchmark - candidate @ covariance @ candidate
    )
    assert query_value == pytest.approx(expected)


def test_svec_query_is_orthogonally_representation_invariant() -> None:
    rng = np.random.default_rng(91)
    root = rng.normal(size=(6, 6))
    covariance = root @ root.T
    weights = rng.normal(size=6)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    original = float(portfolio_query(weights) @ svec(covariance))
    transformed = float(
        portfolio_query(rotation.T @ weights)
        @ svec(rotation.T @ covariance @ rotation)
    )
    assert transformed == pytest.approx(original)

