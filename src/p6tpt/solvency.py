"""Governance aggregation for decision-contract covariance evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .admissibility import GEOMETRY_ASSURANCE_LEVEL
from .certificate import (
    DiversificationGainCertificate,
    PortfolioRiskCertificate,
    weights_fingerprint,
)
from .contract import DecisionContract
from .evidence import DimensionEvidence
from .exposure import quadratic_unsupported_fraction, unsupported_exposure


@dataclass(frozen=True)
class EpistemicSolvencyAudit:
    """A non-forgeable-by-mismatch aggregation of the three evidence ledgers."""

    contract_fingerprint: str
    assurance_level: str
    ambient_dimension: int
    candidate_weights_fingerprint: str
    dimension_supply_rank: int | None
    dimension_evidence_fingerprint: str | None
    dimension_assurance_source: str | None
    unsupported_exposure: float | None
    quadratic_query_unsupported_fraction: float | None
    geometry_interval: tuple[float, float] | None
    geometry_certified: bool
    geometry_assurance_level: str
    candidate_variance_estimate: float | None
    candidate_risk_interval: tuple[float, float] | None
    risk_query_selection_valid: bool | None
    risk_dependence_policy_validated: bool | None
    diversification_gain_estimate: float | None
    diversification_gain_interval: tuple[float, float] | None
    diversification_gain_lcb: float | None
    earned_diversification: bool
    fallback_required: bool
    expiry: str
    risk_committee_message: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.geometry_interval is not None:
            result["geometry_interval"] = list(self.geometry_interval)
        if self.candidate_risk_interval is not None:
            result["candidate_risk_interval"] = list(self.candidate_risk_interval)
        if self.diversification_gain_interval is not None:
            result["diversification_gain_interval"] = list(
                self.diversification_gain_interval
            )
        return result


def epistemic_solvency_audit(
    contract: DecisionContract,
    candidate_weights: ArrayLike,
    *,
    risk_certificate: PortfolioRiskCertificate | None = None,
    gain_certificate: DiversificationGainCertificate | None = None,
    benchmark_weights: ArrayLike | None = None,
    dimension_evidence: DimensionEvidence | None = None,
) -> EpistemicSolvencyAudit:
    """Bind contract, query, geometry, and uncertainty into one audit record.

    Hash and dimension mismatches are rejected.  Geometry is explicitly
    diagnostic unless a projector-error bound is supplied.  Earned
    diversification requires a contract-matched, weight-matched, selection-valid
    paired certificate; a favorable central estimate alone triggers fallback.
    """

    weights = np.asarray(candidate_weights, dtype=float).reshape(-1)
    if weights.size == 0 or not np.all(np.isfinite(weights)):
        raise ValueError("candidate_weights must be a finite non-empty vector")
    if float(np.max(np.abs(weights))) == 0.0:
        raise ValueError("candidate_weights must have nonzero risky exposure")
    weight_hash = weights_fingerprint(weights)
    contract_hash = contract.fingerprint

    dimension_rank: int | None = None
    dimension_evidence_hash: str | None = None
    dimension_assurance_source: str | None = None
    phi: float | None = None
    psi: float | None = None
    geometry_interval: tuple[float, float] | None = None
    geometry_certified = False
    if dimension_evidence is not None:
        if dimension_evidence.contract_fingerprint != contract_hash:
            raise ValueError("dimension evidence is bound to a different decision contract")
        if dimension_evidence.budget.ambient_dimension != weights.size:
            raise ValueError("dimension budget has the wrong ambient dimension")
        basis = dimension_evidence.basis
        phi = unsupported_exposure(weights, basis)
        psi = quadratic_unsupported_fraction(weights, basis)
        dimension_rank = dimension_evidence.budget.supported_rank
        dimension_evidence_hash = dimension_evidence.evidence_fingerprint
        dimension_assurance_source = dimension_evidence.assurance_source
        if dimension_evidence.projector_error_bound is None:
            geometry_interval = (0.0, 1.0)
        else:
            error = dimension_evidence.projector_error_bound
            geometry_interval = (max(0.0, phi - error), min(1.0, phi + error))
            geometry_certified = dimension_evidence.assurance_source in {
                "raw-pipeline-covered",
                "structural-exact",
            }

    risk_estimate: float | None = None
    risk_interval: tuple[float, float] | None = None
    risk_selection_valid: bool | None = None
    risk_dependence_valid: bool | None = None
    if risk_certificate is not None:
        if risk_certificate.weights_fingerprint != weight_hash:
            raise ValueError("risk certificate is bound to different candidate weights")
        if risk_certificate.contract_fingerprint != contract_hash:
            raise ValueError("risk certificate is bound to a different decision contract")
        risk_estimate = risk_certificate.variance_estimate
        risk_interval = (
            risk_certificate.lower_variance,
            risk_certificate.upper_variance,
        )
        risk_selection_valid = risk_certificate.selection_valid
        risk_dependence_valid = risk_certificate.dependence_policy_validated

    gain_estimate: float | None = None
    gain_interval: tuple[float, float] | None = None
    gain_lcb: float | None = None
    earned = False
    family_size = 1
    if gain_certificate is not None:
        if benchmark_weights is None:
            raise ValueError("benchmark_weights are required with a gain certificate")
        benchmark = np.asarray(benchmark_weights, dtype=float).reshape(-1)
        if benchmark.size != weights.size or not np.all(np.isfinite(benchmark)):
            raise ValueError("benchmark_weights have the wrong dimension or are non-finite")
        if gain_certificate.candidate_weights_fingerprint != weight_hash:
            raise ValueError("gain certificate is bound to different candidate weights")
        if gain_certificate.benchmark_weights_fingerprint != weights_fingerprint(benchmark):
            raise ValueError("gain certificate is bound to different benchmark weights")
        if gain_certificate.contract_fingerprint != contract_hash:
            raise ValueError("gain certificate is bound to a different decision contract")
        gain_estimate = gain_certificate.gain_estimate
        gain_interval = (gain_certificate.lower_gain, gain_certificate.upper_gain)
        gain_lcb = gain_certificate.lower_gain
        earned = bool(
            gain_certificate.selection_valid
            and gain_certificate.dependence_policy_validated
            and gain_certificate.equal_budget_verified
            and gain_certificate.diversification_certified
        )
        family_size = gain_certificate.simultaneous_family_size

    if earned:
        assurance = (
            "sealed-family-selection-valid-asymptotic"
            if family_size > 1
            else "honest-query-selection-valid-asymptotic"
        )
        message = (
            "Candidate diversification exceeds the selection-valid paired "
            "covariance uncertainty charge under this decision contract."
        )
    elif gain_certificate is not None and not gain_certificate.selection_valid:
        assurance = "pointwise-diagnostic-not-selection-valid"
        message = (
            "Estimated improvement is not selection-valid; execute the "
            "predeclared fully invested fallback."
        )
    elif gain_certificate is not None and not gain_certificate.dependence_policy_validated:
        assurance = "selection-valid-but-dependence-policy-unvalidated"
        message = (
            "The query is selection-valid, but the dependence/tail policy has "
            "not been validated for this contract; execute the fallback."
        )
    elif gain_certificate is not None:
        assurance = "selection-valid-asymptotic-no-positive-gain"
        message = (
            "Estimated improvement does not exceed the selection-valid "
            "covariance uncertainty charge; execute the predeclared fallback."
        )
    elif risk_certificate is not None:
        if not risk_certificate.selection_valid:
            assurance = "pointwise-asymptotic-not-selection-valid"
        elif not risk_certificate.dependence_policy_validated:
            assurance = "selection-valid-but-dependence-policy-unvalidated"
        else:
            assurance = "honest-query-selection-valid-asymptotic"
        message = (
            "Candidate risk is interval-audited, but no paired diversification "
            "claim has been certified."
        )
    else:
        assurance = "geometry-and-dimension-diagnostic-only"
        message = (
            "Only supply and geometry diagnostics are available; no covariance-"
            "risk or diversification claim is certified."
        )

    return EpistemicSolvencyAudit(
        contract_fingerprint=contract_hash,
        assurance_level=assurance,
        ambient_dimension=weights.size,
        candidate_weights_fingerprint=weight_hash,
        dimension_supply_rank=dimension_rank,
        dimension_evidence_fingerprint=dimension_evidence_hash,
        dimension_assurance_source=dimension_assurance_source,
        unsupported_exposure=phi,
        quadratic_query_unsupported_fraction=psi,
        geometry_interval=geometry_interval,
        geometry_certified=geometry_certified,
        geometry_assurance_level=GEOMETRY_ASSURANCE_LEVEL,
        candidate_variance_estimate=risk_estimate,
        candidate_risk_interval=risk_interval,
        risk_query_selection_valid=risk_selection_valid,
        risk_dependence_policy_validated=risk_dependence_valid,
        diversification_gain_estimate=gain_estimate,
        diversification_gain_interval=gain_interval,
        diversification_gain_lcb=gain_lcb,
        earned_diversification=earned,
        fallback_required=not earned,
        expiry="next rebalance or any decision-contract hash change",
        risk_committee_message=message,
    )
