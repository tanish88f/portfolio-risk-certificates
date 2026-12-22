from __future__ import annotations

import json

import numpy as np
import pytest

from p6tpt.certificate import (
    fixed_weight_diversification_gain_certificate,
    fixed_weight_variance_certificate,
)
from p6tpt.contract import DecisionContract
from p6tpt.evidence import create_dimension_evidence
from p6tpt.solvency import epistemic_solvency_audit
from p6tpt.support import support_budget


def _contract(*, data_hash: str = "c" * 64) -> DecisionContract:
    return DecisionContract(
        as_of="2026-07-19T00:00:00Z",
        horizon=1,
        payoff_type="daily_rebalanced_pnl",
        stopping_rule="one-period-no-intermediate-stop",
        state_rule_hash="a" * 64,
        universe_hash="b" * 64,
        data_vintage_hash=data_hash,
        estimator_hash="d" * 64,
        evaluation_design_hash="f" * 64,
        feasible_set_hash="e" * 64,
    )


def test_solvency_audit_binds_contract_weights_and_pairwise_gain() -> None:
    rng = np.random.default_rng(72)
    samples = rng.normal(size=(5_000, 4))
    candidate = np.full(4, 0.25)
    benchmark = np.array([1.0, 0.0, 0.0, 0.0])
    contract = _contract()
    risk = fixed_weight_variance_certificate(
        samples,
        candidate,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=True,
        contract_fingerprint=contract.fingerprint,
    )
    gain = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=True,
        contract_fingerprint=contract.fingerprint,
    )
    budget = support_budget(
        ambient_dimension=4,
        run_lengths=(100,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.25,
        spectral_rank=1,
    )
    dimension_evidence = create_dimension_evidence(
        contract,
        budget,
        np.eye(4, 1),
        projector_error_bound=0.02,
        assurance_source="raw-pipeline-covered",
    )
    audit = epistemic_solvency_audit(
        contract,
        candidate,
        risk_certificate=risk,
        gain_certificate=gain,
        benchmark_weights=benchmark,
        dimension_evidence=dimension_evidence,
    )
    assert audit.earned_diversification
    assert not audit.fallback_required
    assert audit.quadratic_query_unsupported_fraction is not None
    assert audit.candidate_risk_interval is not None
    json.dumps(audit.to_dict(), allow_nan=False)


def test_solvency_audit_rejects_certificate_reuse_after_contract_change() -> None:
    samples = np.random.default_rng(73).normal(size=(300, 2))
    candidate = np.array([0.5, 0.5])
    original = _contract()
    stale = fixed_weight_variance_certificate(
        samples,
        candidate,
        weights_data_independent=True,
        contract_fingerprint=original.fingerprint,
    )
    with pytest.raises(ValueError, match="different decision contract"):
        epistemic_solvency_audit(
            _contract(data_hash="f" * 64),
            candidate,
            risk_certificate=stale,
        )


def test_solvency_audit_rejects_weight_substitution() -> None:
    samples = np.random.default_rng(74).normal(size=(300, 2))
    contract = _contract()
    certificate = fixed_weight_variance_certificate(
        samples,
        np.array([0.5, 0.5]),
        weights_data_independent=True,
        contract_fingerprint=contract.fingerprint,
    )
    with pytest.raises(ValueError, match="different candidate weights"):
        epistemic_solvency_audit(
            contract,
            np.array([0.6, 0.4]),
            risk_certificate=certificate,
        )


def test_favorable_but_selection_invalid_gain_forces_fallback() -> None:
    samples = np.random.default_rng(75).normal(size=(3_000, 3))
    candidate = np.full(3, 1.0 / 3.0)
    benchmark = np.array([1.0, 0.0, 0.0])
    contract = _contract()
    gain = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=False,
        dependence_policy_validated=True,
        contract_fingerprint=contract.fingerprint,
    )
    assert gain.lower_gain > 0.0
    audit = epistemic_solvency_audit(
        contract,
        candidate,
        gain_certificate=gain,
        benchmark_weights=benchmark,
    )
    assert not audit.earned_diversification
    assert audit.fallback_required
    assert "not-selection-valid" in audit.assurance_level


def test_unvalidated_dependence_policy_cannot_certify_gain() -> None:
    samples = np.random.default_rng(76).normal(size=(3_000, 3))
    candidate = np.full(3, 1.0 / 3.0)
    benchmark = np.array([1.0, 0.0, 0.0])
    contract = _contract()
    gain = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=False,
        contract_fingerprint=contract.fingerprint,
    )
    assert gain.lower_gain > 0.0
    assert not gain.diversification_certified
    audit = epistemic_solvency_audit(
        contract,
        candidate,
        gain_certificate=gain,
        benchmark_weights=benchmark,
    )
    assert audit.fallback_required
    assert "dependence-policy-unvalidated" in audit.assurance_level


def test_dimension_evidence_is_projector_invariant_and_contract_bound() -> None:
    contract = _contract()
    budget = support_budget(
        ambient_dimension=4,
        run_lengths=(100,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=2,
    )
    rng = np.random.default_rng(600)
    basis, _ = np.linalg.qr(rng.normal(size=(4, 2)))
    internal_rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    rotated_basis = basis @ internal_rotation
    first = create_dimension_evidence(contract, budget, basis)
    second = create_dimension_evidence(contract, budget, rotated_basis)
    assert first.projector_fingerprint == second.projector_fingerprint
    assert first.evidence_fingerprint == second.evidence_fingerprint

    with pytest.raises(ValueError, match="different decision contract"):
        epistemic_solvency_audit(
            _contract(data_hash="9" * 64),
            np.full(4, 0.25),
            dimension_evidence=first,
        )


def test_diagnostic_projector_error_does_not_become_certified_by_naming() -> None:
    contract = _contract()
    budget = support_budget(
        ambient_dimension=2,
        run_lengths=(20,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=1,
    )
    evidence = create_dimension_evidence(
        contract,
        budget,
        np.array([[1.0], [0.0]]),
        projector_error_bound=0.01,
        assurance_source="diagnostic",
    )
    audit = epistemic_solvency_audit(
        contract,
        np.array([0.8, 0.2]),
        dimension_evidence=evidence,
    )
    assert audit.geometry_interval is not None
    assert not audit.geometry_certified
