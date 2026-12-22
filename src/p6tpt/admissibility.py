"""Executable decision-contract admissibility (protocol v0.3, Section 2.6).

Audit finding 01 established that the frozen geometry limit ``psi <= 0.19``
rejects diversification that is real and that the direct paired certificate
correctly grants: in a one-factor market a shrunk minimum-variance candidate
delivering a genuine 50% true-variance reduction was certified in 100% of
replicates and vetoed by the geometry gate in 100% of replicates.  Under
protocol v0.2 Section 2.6 the geometry breach was hard admissibility condition
3, so every such origin routed to the fallback.

The v0.3 rule is therefore:

    A geometry breach may never block a candidate whose direct paired
    diversification certificate has passed.

``phi`` and ``psi`` remain in the ledger at assurance level
``geometry-disclosure``.  They tell a committee where an allocation leans.  They
do not decide whether it may be held.

This module exists so that Section 2.6 is executable rather than prose.  The
protocol document and the implementation cannot silently drift apart when the
admissibility rule is a function with regression tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from .certificate import DiversificationGainCertificate

#: Assurance label for every geometry quantity.  Geometry is disclosed, never
#: certifying.  The software must never promote it through naming.
GEOMETRY_ASSURANCE_LEVEL = "geometry-disclosure"


@dataclass(frozen=True)
class AdmissibilityDecision:
    """The executable outcome of the decision-contract admissibility rule."""

    admissible: bool
    executed_policy: str
    abstained: bool
    blocking_conditions: tuple[str, ...]
    disclosures: Mapping[str, Any]
    repair_required: bool
    geometry_assurance_level: str = GEOMETRY_ASSURANCE_LEVEL
    rule_version: str = "protocol-v0.3-section-2.6"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["blocking_conditions"] = list(self.blocking_conditions)
        result["disclosures"] = dict(self.disclosures)
        return result


def uncertainty_scaled_materiality_charge(
    effective_observations: float,
    scale: float = 0.068,
) -> float:
    """Materiality charge that shrinks as evidence accumulates: ``c / sqrt(m_eff)``.

    **Read the caveat before using this in preference to abstention.**

    Turn 6 adopted this rule on a single calibration/evaluation split where it
    beat a constant charge by +2.59% and step abstention lost by -2.82%.  Both
    numbers were noise: a deterministic re-run of the identical design flipped
    both signs (-6.59% and +0.43% respectively).  The cause was a
    process-randomised seed (see `tests/test_reproducibility_guards.py`).

    Turn 6d re-measured with 3 independently built pools x 20 random splits = 60
    PAIRED estimates, each policy scored against the constant charge on the same
    split:

        step abstention      -0.0309 +/- 0.0033   t = -9.32   BETTER
        uncertainty-scaled   -0.0115 +/- 0.0016   t = -7.26   BETTER
        naive point rule     +0.6559 +/- 0.0105   t = 62.31   far worse

    Both conditional rules genuinely beat a constant charge, but **step
    abstention is roughly 2.7x the improvement of this rule** and is the one to
    prefer.  This function is retained because it is simpler, carries one
    parameter rather than two, and needs no declared evidence floor.

    ``scale`` is a declared constant, frozen before outcomes are read.
    """

    m = max(1.0, float(effective_observations))
    return float(scale) / float(np.sqrt(m))


def decision_contract_admissibility(
    *,
    gain_certificate: DiversificationGainCertificate | None,
    effective_observations: float | None = None,
    minimum_effective_observations: float | None = None,
    quadratic_unsupported_fraction: float | None = None,
    unsupported_exposure: float | None = None,
    quadratic_unsupported_limit: float | None = 0.19,
    dimension_supply_rank: int | None = None,
    spectral_tests_passed: bool | None = None,
    relative_risk_radius: float | None = None,
    maximum_relative_radius: float = 0.50,
    drift_breach: bool = False,
    stay_decision_angle_degrees: float | None = None,
    maximum_stay_decision_angle_degrees: float = 30.0,
    maximum_solver_residual: float | None = None,
    solver_residual_limit: float = 1e-8,
) -> AdmissibilityDecision:
    """Decide whether a candidate allocation may be executed.

    Blocking conditions, in v0.3, are exactly those that bear on whether the
    portfolio's own risk claim is identified and honest:

    * the direct paired diversification certificate must exist and pass;
    * the transported relative risk radius must clear its tolerance;
    * the fit/certificate drift diagnostic must not breach;
    * the stay/decision subspace angle must clear its tolerance;
    * solver residuals must clear their tolerance.

    ``quadratic_unsupported_fraction`` and ``unsupported_exposure`` are recorded
    as disclosures and are structurally incapable of blocking.  Passing
    ``quadratic_unsupported_limit`` only labels the disclosure with the limit it
    would have breached under v0.2; it never changes the decision.

    ``dimension_supply_rank`` and ``spectral_tests_passed`` are accepted and
    disclosed but, pending the same treatment applied to the geometry gate, are
    *not* yet demoted; see ``docs/EMPIRICAL_PROTOCOL.md`` Section 2.6 for the
    recorded open defect.  They block only when explicitly supplied.
    """

    blocking: list[str] = []
    disclosures: dict[str, Any] = {}
    abstained = False

    # ---- optional evidence-floor policy ------------------------------------
    # This is an explicitly declared decision-loss overlay, not a universal
    # information theorem.  Turn 7 corrected Turn 5's GARCH interpretation: the
    # paired GARCH score carried roughly 397 effective observations out of 400;
    # the earlier ~21 figure belonged to a different variance query.  An
    # evidence floor can still be useful across heterogeneous origins, but it
    # must earn that role on a frozen risk/coverage frontier.
    if effective_observations is not None:
        disclosures["effective_observations"] = float(effective_observations)
        if minimum_effective_observations is not None:
            disclosures["minimum_effective_observations"] = float(
                minimum_effective_observations
            )
            if float(effective_observations) < float(minimum_effective_observations):
                blocking.append("insufficient_effective_evidence")
                abstained = True

    # ---- geometry: disclosed, never blocking -------------------------------
    disclosures["quadratic_unsupported_fraction"] = quadratic_unsupported_fraction
    disclosures["unsupported_exposure"] = unsupported_exposure
    disclosures["quadratic_unsupported_limit_v0_2"] = quadratic_unsupported_limit
    if quadratic_unsupported_fraction is not None and quadratic_unsupported_limit is not None:
        disclosures["would_have_breached_v0_2_geometry_gate"] = bool(
            quadratic_unsupported_fraction > quadratic_unsupported_limit
        )
    else:
        disclosures["would_have_breached_v0_2_geometry_gate"] = None
    disclosures["geometry_assurance_level"] = GEOMETRY_ASSURANCE_LEVEL

    # ---- the direct paired certificate is the governing instrument ---------
    if gain_certificate is None:
        blocking.append("diversification_gain_certificate_absent")
    else:
        if not gain_certificate.selection_valid:
            blocking.append("gain_certificate_not_selection_valid")
        if not gain_certificate.dependence_policy_validated:
            blocking.append("dependence_policy_unvalidated")
        if not gain_certificate.equal_budget_verified:
            blocking.append("unequal_risky_budget")
        if not gain_certificate.diversification_certified:
            blocking.append("gain_lower_bound_below_materiality_charge")
        disclosures["diversification_gain_lcb"] = gain_certificate.lower_gain
        disclosures["minimum_required_gain"] = gain_certificate.minimum_required_gain

    # ---- remaining identification and honesty conditions -------------------
    if relative_risk_radius is not None:
        disclosures["relative_risk_radius"] = relative_risk_radius
        if relative_risk_radius > maximum_relative_radius:
            blocking.append("transported_risk_radius_exceeds_tolerance")
    if drift_breach:
        blocking.append("fit_certificate_drift_breach")
    if stay_decision_angle_degrees is not None:
        disclosures["stay_decision_angle_degrees"] = stay_decision_angle_degrees
        if stay_decision_angle_degrees > maximum_stay_decision_angle_degrees:
            blocking.append("stay_decision_subspace_angle_breach")
    if maximum_solver_residual is not None:
        disclosures["maximum_solver_residual"] = maximum_solver_residual
        if maximum_solver_residual > solver_residual_limit:
            blocking.append("solver_residual_exceeds_tolerance")

    # ---- supply screens: disclosed; block only when explicitly supplied ----
    if dimension_supply_rank is not None:
        disclosures["dimension_supply_rank"] = dimension_supply_rank
        if dimension_supply_rank <= 0:
            blocking.append("dimension_supply_rank_is_zero")
    if spectral_tests_passed is not None:
        disclosures["spectral_tests_passed"] = spectral_tests_passed
        if not spectral_tests_passed:
            blocking.append("spectral_identifiability_tests_failed")

    admissible = not blocking
    return AdmissibilityDecision(
        admissible=admissible,
        executed_policy="candidate" if admissible else "fallback",
        abstained=abstained,
        blocking_conditions=tuple(blocking),
        disclosures=disclosures,
        # A geometry breach never triggers repair.  Repair-to-support exists
        # only as an opt-in construction aid, never as a remedy the
        # admissibility rule demands.
        repair_required=False,
    )
