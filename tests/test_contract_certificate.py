from __future__ import annotations

import json

import numpy as np
import pytest

from p6tpt.certificate import (
    fixed_weight_diversification_gain_certificate,
    fixed_weight_variance_certificate,
    sealed_family_diversification_certificates,
    weights_fingerprint,
)
from p6tpt.contract import DecisionContract, alpha_spending_confidence
from p6tpt.exposure import unsupported_exposure


def _contract(**overrides: object) -> DecisionContract:
    values: dict[str, object] = {
        "as_of": "2026-07-19T00:00:00Z",
        "horizon": 21,
        "payoff_type": "stopped_additive_pnl",
        "stopping_rule": "exit-next-open-after-causal-state-change",
        "state_rule_hash": "a" * 64,
        "universe_hash": "b" * 64,
        "data_vintage_hash": "c" * 64,
        "estimator_hash": "d" * 64,
        "evaluation_design_hash": "f" * 64,
        "feasible_set_hash": "e" * 64,
    }
    values.update(overrides)
    return DecisionContract(**values)  # type: ignore[arg-type]


def test_contract_fingerprint_is_canonical_and_change_sensitive() -> None:
    first = _contract()
    second = _contract()
    changed = _contract(horizon=22)
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != changed.fingerprint
    assert len(first.fingerprint) == 64
    json.dumps(first.to_dict(), allow_nan=False)
    equivalent_time = _contract(as_of="2026-07-19T05:30:00+05:30")
    assert equivalent_time.fingerprint == first.fingerprint
    assert weights_fingerprint([0.0, 1.0]) == weights_fingerprint([-0.0, 1.0])


def test_alpha_spending_ledger_never_exceeds_family_alpha() -> None:
    alpha = 0.05
    allocated = sum(
        (1.0 - alpha_spending_confidence(alpha, decision_index=t, family_size=7)) * 7
        for t in range(20_000)
    )
    assert allocated <= alpha + 1e-12
    assert allocated > 0.99 * alpha


def test_fixed_weight_risk_interval_has_nominal_gaussian_coverage() -> None:
    rng = np.random.default_rng(914)
    weights = np.array([0.6, 0.3, 0.1])
    true_variance = float(weights @ weights)
    covered = 0
    replications = 200
    for _ in range(replications):
        samples = rng.normal(size=(300, 3))
        result = fixed_weight_variance_certificate(
            samples,
            weights,
            confidence=0.95,
            max_lag=0,
            weights_data_independent=True,
            dependence_policy_validated=True,
        )
        covered += result.lower_variance <= true_variance <= result.upper_variance
    coverage = covered / replications
    # A Monte Carlo guardrail, not evidence of universal finite-sample validity.
    assert 0.89 <= coverage <= 0.99


def test_identity_equal_weight_refutes_asset_rank_as_necessary_condition() -> None:
    rng = np.random.default_rng(22)
    n, p, k = 800, 100, 5
    samples = rng.normal(size=(n, p))
    weights = np.full(p, 1.0 / p)
    coordinate_basis = np.eye(p, k)
    phi = unsupported_exposure(weights, coordinate_basis)
    interval = fixed_weight_variance_certificate(
        samples,
        weights,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=True,
    )
    assert phi == pytest.approx(1.0 - k / p)
    assert interval.selection_valid
    assert interval.relative_error_bound < 0.12


def test_paired_gain_certificate_requires_honest_weights() -> None:
    samples = np.random.default_rng(31).normal(size=(4_000, 4))
    candidate = np.full(4, 0.25)
    benchmark = np.array([1.0, 0.0, 0.0, 0.0])
    invalid = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=False,
        dependence_policy_validated=True,
    )
    valid = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=True,
        contract_fingerprint=_contract().fingerprint,
    )
    assert invalid.lower_gain > 0.0
    assert not invalid.diversification_certified
    assert valid.diversification_certified
    assert valid.contract_fingerprint == _contract().fingerprint


def test_cash_or_budget_reduction_cannot_pose_as_diversification() -> None:
    samples = np.random.default_rng(4).normal(size=(200, 3))
    with pytest.raises(ValueError, match="nonzero risky exposure"):
        fixed_weight_diversification_gain_certificate(
            samples,
            np.zeros(3),
            np.full(3, 1.0 / 3.0),
            weights_data_independent=True,
        )
    with pytest.raises(ValueError, match="same risky budget"):
        fixed_weight_diversification_gain_certificate(
            samples,
            np.full(3, 1.0 / 6.0),
            np.full(3, 1.0 / 3.0),
            weights_data_independent=True,
        )


def test_sealed_family_uses_simultaneous_marginal_level() -> None:
    samples = np.random.default_rng(12).normal(size=(400, 3))
    candidates = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]])
    results = sealed_family_diversification_certificates(
        samples,
        candidates,
        np.array([1.0, 0.0, 0.0]),
        family_confidence=0.95,
        weights_data_independent=True,
        dependence_policy_validated=True,
        max_lag=0,
    )
    assert len(results) == 2
    assert all(result.confidence == pytest.approx(0.975) for result in results)


def test_same_sample_variance_selection_breaks_pointwise_coverage_and_is_flagged() -> None:
    """A deterministic mechanism test for optimizer's-curse undercoverage."""

    rng = np.random.default_rng(991)
    covered = 0
    replications = 300
    for _ in range(replications):
        samples = rng.normal(size=(80, 40))
        selected_asset = int(np.argmin(np.var(samples, axis=0, ddof=1)))
        weights = np.eye(40)[selected_asset]
        result = fixed_weight_variance_certificate(
            samples,
            weights,
            confidence=0.95,
            max_lag=0,
            weights_data_independent=False,
            dependence_policy_validated=True,
        )
        assert not result.selection_valid
        covered += result.lower_variance <= 1.0 <= result.upper_variance
    # The interval itself is ordinary pointwise machinery; selection on the
    # same errors destroys its advertised interpretation.
    assert covered / replications < 0.65
