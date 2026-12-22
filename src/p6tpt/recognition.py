"""Decision-level recognition of statistically earned diversification.

This module does not create a confidence interval.  It converts an existing
paired-gain certificate into two governance quantities:

``earned_diversification_credit``
    The non-negative, materiality-adjusted part of the lower confidence bound
    that is eligible for recognition.

``uncertified_diversification_reserve``
    The part of the positive central estimate that remains unrecognized.

The conversion fails closed: point estimates receive no credit unless the
certificate is selection-valid, dependence-policy-valid, budget-comparable,
contract-bound, and positive beyond its declared materiality hurdle.

In package version 0.2, the selection and dependence-validity fields are caller
assertions.  Consequently this object is a research-prototype transformation,
not an independently attested production passport.  Production issuance must
resolve the referenced validation artifacts and signer rather than trusting a
boolean.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

import numpy as np

from .certificate import DiversificationGainCertificate


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class DiversificationRecognition:
    """Auditable recognition state for one candidate/benchmark pair."""

    contract_fingerprint: str
    candidate_weights_fingerprint: str
    benchmark_weights_fingerprint: str
    target_type: str
    target_units: str
    confidence: float
    estimated_gain: float
    lower_gain: float
    materiality_hurdle: float
    estimated_credit: float
    earned_diversification_credit: float
    uncertified_diversification_reserve: float
    recognized_fraction: float | None
    eligible_for_recognition: bool
    eligibility_failures: tuple[str, ...]
    benchmark_variance_estimate: float | None
    governed_variance_from_benchmark: float | None
    benchmark_cap_applied: bool
    assurance_level: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["eligibility_failures"] = list(self.eligibility_failures)
        return result


def recognize_diversification(
    certificate: DiversificationGainCertificate,
    *,
    target_units: str,
    benchmark_variance_estimate: float | None = None,
) -> DiversificationRecognition:
    """Translate a paired-gain certificate into EDC and UDR.

    ``target_units`` is mandatory so a variance credit cannot silently move
    between horizons, return conventions, or currency/P&L scales.
    ``benchmark_variance_estimate`` is optional because EDC/UDR are relative
    quantities.  When supplied, it produces the relative governance number
    ``benchmark_variance_estimate - EDC``.  This is not an absolute portfolio-
    risk confidence bound; that requires a separately valid benchmark bound.
    """

    if not isinstance(target_units, str):
        raise ValueError("target_units must be a non-empty contract-matched label")
    units = target_units.strip()
    if not units:
        raise ValueError("target_units must be a non-empty contract-matched label")
    if len(units) > 200:
        raise ValueError("target_units must contain at most 200 characters")

    numeric = np.asarray(
        [
            certificate.confidence,
            certificate.gain_estimate,
            certificate.standard_error,
            certificate.error_bound,
            certificate.lower_gain,
            certificate.upper_gain,
            certificate.minimum_required_gain,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(numeric)):
        raise ValueError("certificate recognition fields must be finite")
    if not 0.0 < certificate.confidence < 1.0:
        raise ValueError("certificate confidence must lie strictly between zero and one")
    if certificate.standard_error < 0.0 or certificate.error_bound < 0.0:
        raise ValueError("certificate uncertainty measures must be non-negative")
    if not (
        certificate.lower_gain
        <= certificate.gain_estimate
        <= certificate.upper_gain
    ):
        raise ValueError("certificate interval must contain its gain estimate")
    if certificate.minimum_required_gain < 0.0:
        raise ValueError("materiality_hurdle must be non-negative")
    if certificate.n_samples < 1 or certificate.max_lag < 0:
        raise ValueError("certificate sample metadata is invalid")
    if certificate.simultaneous_family_size < 1:
        raise ValueError("simultaneous_family_size must be positive")

    contract_hash = (
        "" if certificate.contract_fingerprint is None
        else str(certificate.contract_fingerprint).strip()
    )
    failures: list[str] = []
    if not contract_hash:
        failures.append("missing_contract_fingerprint")
    elif _SHA256.fullmatch(contract_hash) is None:
        failures.append("invalid_contract_fingerprint")
    if not isinstance(certificate.candidate_weights_fingerprint, str) or (
        _SHA256.fullmatch(certificate.candidate_weights_fingerprint) is None
    ):
        raise ValueError("candidate_weights_fingerprint must be a SHA-256 hex digest")
    if not isinstance(certificate.benchmark_weights_fingerprint, str) or (
        _SHA256.fullmatch(certificate.benchmark_weights_fingerprint) is None
    ):
        raise ValueError("benchmark_weights_fingerprint must be a SHA-256 hex digest")
    if not certificate.selection_valid:
        failures.append("selection_invalid")
    if not certificate.dependence_policy_validated:
        failures.append("dependence_policy_unvalidated")
    if not certificate.equal_budget_verified:
        failures.append("risky_budget_mismatch")
    if certificate.lower_gain <= certificate.minimum_required_gain:
        failures.append("lower_bound_does_not_clear_materiality")
    if not certificate.diversification_certified:
        failures.append("certificate_does_not_authorize_diversification")

    point_credit = max(
        0.0,
        float(certificate.gain_estimate - certificate.minimum_required_gain),
    )
    eligible = not failures
    lower_credit = max(
        0.0,
        float(certificate.lower_gain - certificate.minimum_required_gain),
    )
    # A malformed or unusual interval must never recognize more than its own
    # positive central estimate.
    earned = min(point_credit, lower_credit) if eligible else 0.0

    benchmark = None
    governed = None
    benchmark_cap = False
    if benchmark_variance_estimate is not None:
        benchmark = float(benchmark_variance_estimate)
        if not np.isfinite(benchmark) or benchmark < 0.0:
            raise ValueError("benchmark_variance_estimate must be finite and non-negative")
        if earned > benchmark:
            earned = benchmark
            benchmark_cap = True
        governed = benchmark - earned

    reserve = max(0.0, point_credit - earned)
    recognized_fraction = None if point_credit == 0.0 else earned / point_credit
    assurance = (
        "prototype-caller-attested-diversification-recognition"
        if eligible
        else "diagnostic-estimate-no-recognized-diversification"
    )

    return DiversificationRecognition(
        contract_fingerprint=contract_hash,
        candidate_weights_fingerprint=certificate.candidate_weights_fingerprint,
        benchmark_weights_fingerprint=certificate.benchmark_weights_fingerprint,
        target_type="conditional_covariance",
        target_units=units,
        confidence=float(certificate.confidence),
        estimated_gain=float(certificate.gain_estimate),
        lower_gain=float(certificate.lower_gain),
        materiality_hurdle=float(certificate.minimum_required_gain),
        estimated_credit=float(point_credit),
        earned_diversification_credit=float(earned),
        uncertified_diversification_reserve=float(reserve),
        recognized_fraction=(
            None if recognized_fraction is None else float(recognized_fraction)
        ),
        eligible_for_recognition=eligible,
        eligibility_failures=tuple(failures),
        benchmark_variance_estimate=benchmark,
        governed_variance_from_benchmark=governed,
        benchmark_cap_applied=benchmark_cap,
        assurance_level=assurance,
    )
