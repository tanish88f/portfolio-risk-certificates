"""Portfolio Support Audit: the governance-facing P6/TPT product."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .exposure import (
    orthonormal_basis,
    quadratic_unsupported_fraction,
    unsupported_exposure,
)
from .support import SupportBudget


@dataclass(frozen=True)
class PortfolioSupportAudit:
    ambient_dimension: int
    supported_rank: int
    requested_rank: int
    raw_horizon_windows: int
    effective_horizon_windows: float
    sample_rank_cap: int
    spectral_rank: int
    dimension_debt: int
    support_utilization: float | None
    unsupported_exposure: float
    quadratic_unsupported_fraction: float
    unsupported_exposure_interval: tuple[float, float]
    unsupported_l2: float
    exposure_limit: float
    rank_budget_breach: bool
    point_unsupported_exposure_breach: bool
    unsupported_exposure_breach: bool
    geometry_certified: bool
    gross_leverage_multiplier: float | None
    gross_leverage_multiplier_semantics: str | None
    repair_verified: bool | None
    robust_variance_surcharge: float | None
    breach_repair: str
    risk_committee_message: str
    horizon: int

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["unsupported_exposure_interval"] = list(self.unsupported_exposure_interval)
        return result


def audit_portfolio(
    weights: ArrayLike,
    supported_basis: ArrayLike,
    budget: SupportBudget,
    *,
    exposure_limit: float,
    requested_rank: int,
    repaired_weights: ArrayLike | None = None,
    projector_error_bound: float | None = None,
    unsupported_variance_bound: float | None = None,
) -> PortfolioSupportAudit:
    """Audit rank use and unsupported allocation geometry.

    ``gross_leverage_multiplier`` is only populated when a separately repaired
    allocation is supplied.  It is the repaired/raw gross ratio; scaling the raw
    portfolio cannot change ``unsupported_exposure`` and is never presented as a
    cure for an angular breach.
    """

    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != budget.ambient_dimension:
        raise ValueError("weights and support budget have different dimensions")
    if not np.all(np.isfinite(w)) or float(np.max(np.abs(w))) == 0.0:
        raise ValueError("weights must be finite and nonzero")
    limit = float(exposure_limit)
    if not 0.0 <= limit <= 1.0:
        raise ValueError("exposure_limit must lie in [0, 1]")
    u = orthonormal_basis(supported_basis, ambient_dimension=w.size)
    if u.shape[1] != budget.supported_rank:
        raise ValueError("supported_basis rank must equal budget.supported_rank")
    requested = int(requested_rank)
    if requested < 0 or requested > w.size:
        raise ValueError("requested_rank must lie between zero and p")
    projector_error = None if projector_error_bound is None else float(projector_error_bound)
    if projector_error is not None and not 0.0 <= projector_error <= 1.0:
        raise ValueError("projector_error_bound must lie in [0, 1]")
    variance_bound = None if unsupported_variance_bound is None else float(unsupported_variance_bound)
    if variance_bound is not None and (not np.isfinite(variance_bound) or variance_bound < 0.0):
        raise ValueError("unsupported_variance_bound must be finite and nonnegative")

    phi = unsupported_exposure(w, u)
    unsupported = w - u @ (u.T @ w)
    unsupported_l2 = float(np.linalg.norm(unsupported))
    exposure_interval = (
        (0.0, 1.0)
        if projector_error is None
        else (
            max(0.0, phi - projector_error),
            min(1.0, phi + projector_error),
        )
    )
    rank_breach = requested > budget.supported_rank
    # Governance uses the upper endpoint: an allocation is inside the limit
    # only when projector uncertainty cannot move it outside.  With no supplied
    # projector-error certificate, only the vacuous limit one is certifiable.
    point_exposure_breach = phi > limit + 1e-12
    exposure_breach = exposure_interval[1] > limit + 1e-12
    gross_multiplier: float | None = None
    repair_verified: bool | None = None
    if repaired_weights is not None:
        repaired = np.asarray(repaired_weights, dtype=float).reshape(-1)
        if repaired.size != w.size:
            raise ValueError("repaired_weights have the wrong dimension")
        if not np.all(np.isfinite(repaired)) or float(np.max(np.abs(repaired))) == 0.0:
            raise ValueError("repaired_weights must be finite and nonzero")
        budget_scale = max(1.0, abs(float(np.sum(w))))
        if abs(float(np.sum(repaired) - np.sum(w))) > 1e-8 * budget_scale:
            raise ValueError("repaired_weights do not preserve the original budget")
        # Retained deliberately under protocol v0.3.  This is NOT the geometry
        # veto that audit finding 01 retired.  It fires only when the caller
        # has supplied `repaired_weights`, i.e. has voluntarily asserted "I
        # repaired this allocation to the limit".  Since v0.3 never forces a
        # repair, refusing a false repair claim vetoes no allocation -- it only
        # stops arbitrary weights being stamped as support-constrained.  The
        # geometry veto lived in protocol Section 2.6 condition 3 and in the
        # solver's feasible set; both are removed.
        repaired_phi = unsupported_exposure(repaired, u)
        if repaired_phi > limit + 1e-8:
            raise ValueError("repaired_weights breach the support exposure limit")
        repair_verified = True
        original_gross = float(np.sum(np.abs(w)))
        gross_multiplier = (
            None
            if original_gross <= np.finfo(float).eps
            else float(np.sum(np.abs(repaired)) / original_gross)
        )
        if gross_multiplier is not None and abs(gross_multiplier - 1.0) <= 1e-12:
            gross_multiplier = 1.0

    if budget.supported_rank == 0:
        message = "No covariance direction is currently supported at this state and horizon; optimization must stand down."
    elif projector_error is None and limit < 1.0:
        message = "Unsupported-exposure geometry cannot be certified because no projector-error bound was supplied."
    elif point_exposure_breach:
        message = "Current allocation relies on unsupported covariance dimensions; reallocation, not scalar deleveraging, is required."
    elif exposure_breach:
        message = "Projector uncertainty crosses the unsupported-exposure limit; the allocation is not certified inside policy."
    elif rank_breach:
        message = "The covariance model requests more dimensions than the current state/horizon sample supports."
    else:
        message = "Allocation and covariance-model rank are within the current support budget."

    return PortfolioSupportAudit(
        ambient_dimension=w.size,
        supported_rank=budget.supported_rank,
        requested_rank=requested,
        raw_horizon_windows=budget.raw_horizon_windows,
        effective_horizon_windows=budget.effective_horizon_windows,
        sample_rank_cap=budget.sample_rank_cap,
        spectral_rank=budget.spectral_rank,
        dimension_debt=max(0, requested - budget.supported_rank),
        support_utilization=(
            None if budget.supported_rank == 0 else requested / budget.supported_rank
        ),
        unsupported_exposure=phi,
        quadratic_unsupported_fraction=quadratic_unsupported_fraction(w, u),
        unsupported_exposure_interval=exposure_interval,
        unsupported_l2=unsupported_l2,
        exposure_limit=limit,
        rank_budget_breach=rank_breach,
        point_unsupported_exposure_breach=point_exposure_breach,
        unsupported_exposure_breach=exposure_breach,
        geometry_certified=projector_error is not None,
        gross_leverage_multiplier=gross_multiplier,
        gross_leverage_multiplier_semantics=(
            None if gross_multiplier is None else "support_constrained_gross_over_original_gross"
        ),
        repair_verified=repair_verified,
        robust_variance_surcharge=(
            None if variance_bound is None else variance_bound * unsupported_l2**2
        ),
        breach_repair="reallocate_not_rescale" if exposure_breach else "none",
        risk_committee_message=message,
        horizon=budget.horizon,
    )
