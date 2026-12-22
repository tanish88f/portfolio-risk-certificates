"""Turn 1 kill gate: psi is a disclosure, never a veto.

Audit finding 01 established that the frozen geometry limit ``psi <= 0.19``
rejects diversification that is real and that the direct paired certificate
correctly grants.  These regressions encode the v0.3 rule:

    A geometry breach may never block a candidate whose direct paired
    diversification certificate has passed.

Every assertion here is a hard acceptance criterion.  A failure means the
protocol is still self-contradictory and later turns are blocked.
"""

from __future__ import annotations

import numpy as np
import pytest

from p6tpt import (
    DecisionContract,
    create_dimension_evidence,
    epistemic_solvency_audit,
    fixed_weight_diversification_gain_certificate,
    quadratic_unsupported_fraction,
    support_budget,
)
from p6tpt.admissibility import GEOMETRY_ASSURANCE_LEVEL, decision_contract_admissibility

REPLICATES = 60
AMBIENT = 100


def _contract(horizon: int = 21) -> DecisionContract:
    return DecisionContract(
        as_of="2026-08-21T00:00:00Z",
        horizon=horizon,
        payoff_type="stopped_additive_pnl",
        stopping_rule="exit-next-open-after-causal-state-change",
        state_rule_hash="a" * 64,
        universe_hash="b" * 64,
        data_vintage_hash="c" * 64,
        estimator_hash="d" * 64,
        evaluation_design_hash="f" * 64,
        feasible_set_hash="e" * 64,
    )


def _one_factor_covariance(rng: np.random.Generator, p: int = AMBIENT) -> np.ndarray:
    beta = rng.normal(1.0, 0.3, size=p)
    return np.outer(beta, beta) * 0.04 + np.diag(rng.uniform(0.02, 0.08, size=p))


def _shrunk_gmv(sample_covariance: np.ndarray, shrinkage: float = 0.8) -> np.ndarray:
    p = sample_covariance.shape[0]
    target = np.diag(np.diag(sample_covariance))
    blended = (1.0 - shrinkage) * sample_covariance + shrinkage * target
    weights = np.linalg.solve(blended, np.ones(p))
    weights = np.maximum(weights / weights.sum(), 0.0)
    return weights / weights.sum()


def _top_k_basis(sample_covariance: np.ndarray, k: int) -> np.ndarray:
    values, vectors = np.linalg.eigh(sample_covariance)
    return vectors[:, np.argsort(values)[::-1]][:, :k]


def test_geometry_breach_never_vetoes_a_certified_candidate() -> None:
    """One-factor world: real gain, certificate grants, geometry must not veto."""

    rng = np.random.default_rng(20260821)
    contract = _contract()
    benchmark = np.full(AMBIENT, 1.0 / AMBIENT)

    truly_positive = 0
    certificate_granted = 0
    geometry_breached = 0
    vetoed_despite_certificate = 0
    fallback_despite_certificate = 0

    for _ in range(REPLICATES):
        sigma = _one_factor_covariance(rng)
        chol = np.linalg.cholesky(sigma)
        fit = rng.normal(size=(60, AMBIENT)) @ chol.T
        honest = rng.normal(size=(300, AMBIENT)) @ chol.T

        sample = np.cov(fit, rowvar=False)
        candidate = _shrunk_gmv(sample)
        basis = _top_k_basis(sample, 10)

        true_gain = benchmark @ sigma @ benchmark - candidate @ sigma @ candidate
        truly_positive += true_gain > 0.0

        certificate = fixed_weight_diversification_gain_certificate(
            honest,
            candidate,
            benchmark,
            weights_data_independent=True,
            dependence_policy_validated=True,
            contract_fingerprint=contract.fingerprint,
        )
        certificate_granted += certificate.diversification_certified

        psi = quadratic_unsupported_fraction(candidate, basis)
        geometry_breached += psi > 0.19

        decision = decision_contract_admissibility(
            gain_certificate=certificate,
            quadratic_unsupported_fraction=psi,
            quadratic_unsupported_limit=0.19,
        )

        if certificate.diversification_certified:
            if not decision.admissible:
                vetoed_despite_certificate += 1
            if decision.executed_policy != "candidate":
                fallback_despite_certificate += 1
            # psi must appear as a disclosure, never as a blocking condition.
            assert "quadratic_unsupported_fraction" in decision.disclosures
            assert not any(
                "quadratic" in condition or "geometry" in condition
                for condition in decision.blocking_conditions
            )

    assert truly_positive == REPLICATES, "the test world must contain a real gain"
    assert certificate_granted == REPLICATES, "direct paired certificate must grant"
    assert geometry_breached == REPLICATES, "this world must actually breach psi"
    assert vetoed_despite_certificate == 0, "ACCEPTANCE: geometry vetoes must be 0%"
    assert fallback_despite_certificate == 0, "ACCEPTANCE: fallback must be 0%"


def test_identity_world_equal_weight_is_executable_without_repair() -> None:
    """Sigma = I, p=100, n=300: equal weight is executable, no forced repair."""

    rng = np.random.default_rng(31415)
    contract = _contract()
    p, n = AMBIENT, 300

    samples = rng.normal(size=(n, p))
    equal_weight = np.full(p, 1.0 / p)
    concentrated = np.zeros(p)
    concentrated[0] = 1.0

    basis = _top_k_basis(np.cov(samples, rowvar=False), 10)
    psi = quadratic_unsupported_fraction(equal_weight, basis)
    assert psi > 0.19, "identity world must breach the legacy geometry limit"

    certificate = fixed_weight_diversification_gain_certificate(
        samples,
        equal_weight,
        concentrated,
        weights_data_independent=True,
        dependence_policy_validated=True,
        require_equal_budget=False,
        contract_fingerprint=contract.fingerprint,
    )
    assert certificate.diversification_certified, "equal weight beats one asset under I"

    decision = decision_contract_admissibility(
        gain_certificate=certificate,
        quadratic_unsupported_fraction=psi,
        quadratic_unsupported_limit=0.19,
    )
    assert decision.admissible
    assert decision.executed_policy == "candidate"
    assert decision.repair_required is False, "ACCEPTANCE: no forced repair-to-support"
    assert decision.blocking_conditions == ()


def test_geometry_carries_a_disclosure_assurance_level() -> None:
    """psi is reported at 'geometry disclosure', never at a certifying level."""

    rng = np.random.default_rng(7)
    contract = _contract()
    p = 40
    samples = rng.normal(size=(300, p))
    weights = np.full(p, 1.0 / p)
    basis = _top_k_basis(np.cov(samples, rowvar=False), 4)

    budget = support_budget(
        ambient_dimension=p,
        run_lengths=(504,),
        horizon=21,
        dependence_ratio=0.0753,
        alpha=0.5,
        spectral_rank=p,
    )
    evidence = create_dimension_evidence(
        contract,
        budget,
        _top_k_basis(np.cov(samples, rowvar=False), budget.supported_rank),
    )

    audit = epistemic_solvency_audit(contract, weights, dimension_evidence=evidence)
    assert audit.geometry_assurance_level == GEOMETRY_ASSURANCE_LEVEL
    assert audit.quadratic_query_unsupported_fraction is not None
    # A disclosure never promotes itself into an earned claim.
    assert audit.earned_diversification is False

    decision = decision_contract_admissibility(
        gain_certificate=None,
        quadratic_unsupported_fraction=quadratic_unsupported_fraction(weights, basis),
        quadratic_unsupported_limit=0.19,
    )
    assert decision.geometry_assurance_level == GEOMETRY_ASSURANCE_LEVEL
    assert decision.admissible is False, "no certificate means no permission"
    assert "diversification_gain_certificate_absent" in decision.blocking_conditions


def test_absent_certificate_blocks_but_geometry_pass_cannot_rescue_it() -> None:
    """A clean psi must never manufacture permission on its own."""

    decision = decision_contract_admissibility(
        gain_certificate=None,
        quadratic_unsupported_fraction=0.0,
        quadratic_unsupported_limit=0.19,
    )
    assert decision.admissible is False
    assert decision.executed_policy == "fallback"


@pytest.mark.parametrize("psi_value", [0.0, 0.19, 0.5, 0.9769, 1.0])
def test_admissibility_is_invariant_to_psi(psi_value: float) -> None:
    """The executable decision must not depend on psi at any value."""

    rng = np.random.default_rng(99)
    contract = _contract()
    p = 8
    samples = rng.normal(size=(400, p))
    candidate = np.full(p, 1.0 / p)
    benchmark = np.zeros(p)
    benchmark[0] = 1.0

    certificate = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        weights_data_independent=True,
        dependence_policy_validated=True,
        require_equal_budget=False,
        contract_fingerprint=contract.fingerprint,
    )
    assert certificate.diversification_certified

    decision = decision_contract_admissibility(
        gain_certificate=certificate,
        quadratic_unsupported_fraction=psi_value,
        quadratic_unsupported_limit=0.19,
    )
    assert decision.admissible is True
    assert decision.executed_policy == "candidate"
    assert decision.disclosures["quadratic_unsupported_fraction"] == psi_value


def test_repair_claim_check_is_provenance_not_a_geometry_veto() -> None:
    """The legacy repair check is retained, and this records exactly why.

    ``audit_portfolio`` still raises when a caller supplies ``repaired_weights``
    whose phi exceeds the limit.  That is NOT the veto audit finding 01 retired.
    It fires only when the caller has voluntarily asserted "I repaired this",
    and under v0.3 no rule ever forces a repair -- so it rejects a false claim
    about provenance rather than blocking any allocation.

    The property that matters is the separation: the same allocation that
    cannot be *stamped as repaired* is still fully *admissible*.
    """

    from p6tpt import audit_portfolio

    weights = np.array([0.0, 1.0])
    basis = np.array([[1.0], [0.0]])
    budget = support_budget(
        ambient_dimension=2,
        run_lengths=(20,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=1,
    )

    # Forged repair claim is still refused.
    with pytest.raises(ValueError, match="repaired|repair|exposure"):
        audit_portfolio(
            weights,
            basis,
            budget,
            exposure_limit=0.10,
            requested_rank=1,
            repaired_weights=weights.copy(),
        )

    # The audit is issuable when no repair is claimed at all ...
    audit = audit_portfolio(
        weights, basis, budget, exposure_limit=0.10, requested_rank=1
    )
    assert audit.point_unsupported_exposure_breach is True
    assert audit.repair_verified is None

    # ... and that same maximally-breaching allocation (phi = 1.0, psi = 1.0)
    # remains admissible once its paired certificate passes.
    contract = _contract()
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(400, 2)) @ np.diag([3.0, 1.0])
    candidate = np.array([0.0, 1.0])
    benchmark = np.array([1.0, 0.0])
    certificate = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        weights_data_independent=True,
        dependence_policy_validated=True,
        require_equal_budget=False,
        contract_fingerprint=contract.fingerprint,
    )
    assert certificate.diversification_certified
    decision = decision_contract_admissibility(
        gain_certificate=certificate,
        quadratic_unsupported_fraction=1.0,
        unsupported_exposure=1.0,
        quadratic_unsupported_limit=0.19,
    )
    assert decision.admissible is True
    assert decision.executed_policy == "candidate"
    assert decision.disclosures["would_have_breached_v0_2_geometry_gate"] is True


def test_cli_issues_an_audit_without_an_exposure_limit(tmp_path, monkeypatch, capsys) -> None:
    """v0.2 refused to emit any record without a phi limit; v0.3 does not.

    The CLI is the product's only entry point.  Requiring a geometry limit to
    produce a diagnostic let a geometry quantity veto issuance of the very
    record that was supposed to disclose it.
    """

    import json
    import sys

    from p6tpt.cli import main

    request = {
        "weights": [0.7, 0.1, 0.1, 0.1],
        "supported_basis": [[0.5], [0.5], [0.5], [0.5]],
        "run_lengths": [20],
        "horizon": 1,
        "dependence_ratio": 1.0,
        "alpha": 0.5,
        "spectral_rank": 1,
        "requested_rank": 1,
    }

    def _run(payload: dict) -> dict:
        path = tmp_path / "request.json"
        path.write_text(json.dumps(payload))
        monkeypatch.setattr(sys, "argv", ["p6-audit", str(path)])
        main()
        return json.loads(capsys.readouterr().out)

    result = _run(request)
    assert result["quadratic_unsupported_fraction"] > 0.19
    # No limit supplied -> nothing breaches, but geometry is fully disclosed.
    assert result["point_unsupported_exposure_breach"] is False
    assert result["breach_repair"] == "none"
    assert result["unsupported_exposure"] > 0.0

    # Supplying a limit still produces the disclosure flags for those who want them.
    flagged = _run({**request, "exposure_limit": 0.10})
    assert flagged["point_unsupported_exposure_breach"] is True


def test_abstention_on_thin_evidence_is_distinct_from_refusal() -> None:
    """Abstaining and refusing both route to fallback, but must be DISTINGUISHABLE.

    A committee needs to know whether the system judged the candidate unworthy
    or judged the evidence insufficient. Collapsing them loses the distinction
    the decision-contract architecture exists to make.
    """

    contract = _contract()
    rng = np.random.default_rng(77)
    p = 8
    samples = rng.normal(size=(400, p))
    candidate = np.full(p, 1.0 / p)
    benchmark = np.zeros(p)
    benchmark[0] = 1.0
    cert = fixed_weight_diversification_gain_certificate(
        samples, candidate, benchmark, weights_data_independent=True,
        dependence_policy_validated=True, require_equal_budget=False,
        contract_fingerprint=contract.fingerprint,
    )
    assert cert.diversification_certified, "this candidate is genuinely better"

    # ample evidence -> the certificate governs and the candidate is executed
    ample = decision_contract_admissibility(
        gain_certificate=cert,
        effective_observations=400.0,
        minimum_effective_observations=50.0,
    )
    assert ample.admissible and ample.executed_policy == "candidate"
    assert ample.abstained is False

    # thin evidence -> abstain, even though the certificate itself passed
    thin = decision_contract_admissibility(
        gain_certificate=cert,
        effective_observations=21.0,
        minimum_effective_observations=50.0,
    )
    assert thin.admissible is False
    assert thin.executed_policy == "fallback"
    assert thin.abstained is True
    assert "insufficient_effective_evidence" in thin.blocking_conditions
    assert thin.disclosures["effective_observations"] == 21.0


def test_abstention_is_off_unless_a_minimum_is_declared() -> None:
    """No silent default: the evidence floor must be an explicit declaration."""

    decision = decision_contract_admissibility(
        gain_certificate=None, effective_observations=1.0
    )
    assert decision.abstained is False
    assert "insufficient_effective_evidence" not in decision.blocking_conditions
    # but the quantity is still disclosed
    assert decision.disclosures["effective_observations"] == 1.0
