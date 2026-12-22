"""P6/TPT: decision-contract quadratic support and epistemic solvency."""

from .admissibility import (
    GEOMETRY_ASSURANCE_LEVEL,
    AdmissibilityDecision,
    decision_contract_admissibility,
    uncertainty_scaled_materiality_charge,
)
from .audit import PortfolioSupportAudit, audit_portfolio
from .certificate import (
    DiversificationGainCertificate,
    PortfolioRiskCertificate,
    fixed_weight_diversification_gain_certificate,
    fixed_weight_variance_certificate,
    sealed_family_diversification_certificates,
    weights_fingerprint,
)
from .comparators import (
    ComparatorCertificate,
    hclub_gain_certificate,
    rank_covariance,
    robust_hclub_gain_certificate,
)
from .contract import DecisionContract, alpha_spending_confidence
from .evidence import DimensionEvidence, create_dimension_evidence
from .exposure import quadratic_unsupported_fraction, unsupported_exposure
from .optimizer import RepairResult, repair_to_support, support_penalized_min_variance
from .robust_certificate import (
    RobustGainCertificate,
    effective_observations,
    integrated_autocorrelation_time,
    robust_paired_gain_certificate,
)
from .query import diversification_gain_query, portfolio_query, smat, svec
from .recognition import DiversificationRecognition, recognize_diversification
from .spectral import SpectralSupport, estimate_spectral_support
from .solvency import EpistemicSolvencyAudit, epistemic_solvency_audit
from .support import (
    OperatorDependenceEstimate,
    DependenceEstimate,
    DirectionalDependenceEstimate,
    SupportBudget,
    causal_run_lengths,
    covariance_score_effective_ratio,
    covariance_effective_ratio,
    directional_covariance_effective_ratio,
    gaussian_overlap_covariance_ratio,
    horizon_window_count,
    state_horizon_sample_blocks,
    state_horizon_samples,
    support_budget,
)

__all__ = [
    "GEOMETRY_ASSURANCE_LEVEL",
    "AdmissibilityDecision",
    "ComparatorCertificate",
    "DependenceEstimate",
    "DecisionContract",
    "DimensionEvidence",
    "DiversificationGainCertificate",
    "DiversificationRecognition",
    "DirectionalDependenceEstimate",
    "EpistemicSolvencyAudit",
    "PortfolioSupportAudit",
    "PortfolioRiskCertificate",
    "OperatorDependenceEstimate",
    "RepairResult",
    "RobustGainCertificate",
    "SpectralSupport",
    "SupportBudget",
    "audit_portfolio",
    "causal_run_lengths",
    "decision_contract_admissibility",
    "uncertainty_scaled_materiality_charge",
    "alpha_spending_confidence",
    "covariance_score_effective_ratio",
    "create_dimension_evidence",
    "covariance_effective_ratio",
    "directional_covariance_effective_ratio",
    "diversification_gain_query",
    "estimate_spectral_support",
    "epistemic_solvency_audit",
    "gaussian_overlap_covariance_ratio",
    "horizon_window_count",
    "fixed_weight_variance_certificate",
    "fixed_weight_diversification_gain_certificate",
    "quadratic_unsupported_fraction",
    "portfolio_query",
    "effective_observations",
    "hclub_gain_certificate",
    "rank_covariance",
    "robust_hclub_gain_certificate",
    "integrated_autocorrelation_time",
    "repair_to_support",
    "recognize_diversification",
    "robust_paired_gain_certificate",
    "sealed_family_diversification_certificates",
    "state_horizon_sample_blocks",
    "state_horizon_samples",
    "smat",
    "svec",
    "support_budget",
    "support_penalized_min_variance",
    "unsupported_exposure",
    "weights_fingerprint",
]
