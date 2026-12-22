import numpy as np

from p6tpt.audit import audit_portfolio
from p6tpt.optimizer import repair_to_support
from p6tpt.support import support_budget


def test_audit_reports_both_rank_and_exposure_breaches() -> None:
    weights = np.array([0.7, 0.1, 0.1, 0.1])
    basis = np.ones((4, 1)) / 2.0
    rank_budget = support_budget(
        ambient_dimension=4,
        run_lengths=(20,),
        horizon=5,
        dependence_ratio=0.5,
        alpha=0.25,
        spectral_rank=1,
    )
    repaired = repair_to_support(weights, basis, 0.01, budget=1.0, long_only=True)
    assert repaired.success
    audit = audit_portfolio(
        weights,
        basis,
        rank_budget,
        exposure_limit=0.10,
        requested_rank=4,
        repaired_weights=repaired.weights,
        projector_error_bound=0.05,
        unsupported_variance_bound=2.0,
    )
    assert audit.supported_rank == 1
    assert audit.rank_budget_breach
    assert audit.unsupported_exposure_breach
    assert audit.breach_repair == "reallocate_not_rescale"
    assert audit.gross_leverage_multiplier == 1.0
    assert audit.dimension_debt == 3
    assert audit.unsupported_exposure_interval[0] < audit.unsupported_exposure
    assert audit.robust_variance_surcharge == 2.0 * audit.unsupported_l2**2


def test_zero_support_stands_down() -> None:
    rank_budget = support_budget(
        ambient_dimension=3,
        run_lengths=(2,),
        horizon=5,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=0,
    )
    audit = audit_portfolio(
        np.full(3, 1.0 / 3.0),
        np.empty((3, 0)),
        rank_budget,
        exposure_limit=1.0,
        requested_rank=0,
    )
    assert audit.supported_rank == 0
    assert "stand down" in audit.risk_committee_message
