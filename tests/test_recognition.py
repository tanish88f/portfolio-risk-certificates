from dataclasses import replace
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from p6tpt import (
    DiversificationGainCertificate,
    recognize_diversification,
)


def _certificate(**updates):
    base = DiversificationGainCertificate(
        gain_estimate=0.20,
        standard_error=0.03,
        error_bound=0.08,
        lower_gain=0.12,
        upper_gain=0.28,
        minimum_required_gain=0.02,
        diversification_certified=True,
        confidence=0.95,
        n_samples=400,
        max_lag=8,
        equal_budget_verified=True,
        weights_data_independent=True,
        selection_valid=True,
        dependence_policy_validated=True,
        contract_fingerprint="a" * 64,
        candidate_weights_fingerprint="b" * 64,
        benchmark_weights_fingerprint="c" * 64,
    )
    return replace(base, **updates)


def _recognize(certificate, **kwargs):
    return recognize_diversification(
        certificate,
        target_units="one-period decimal-return variance",
        **kwargs,
    )


def test_recognition_splits_estimated_gain_into_credit_and_reserve():
    result = _recognize(
        _certificate(), benchmark_variance_estimate=0.50
    )

    assert result.eligible_for_recognition
    assert result.target_type == "conditional_covariance"
    assert result.target_units == "one-period decimal-return variance"
    assert result.estimated_credit == pytest.approx(0.18)
    assert result.earned_diversification_credit == pytest.approx(0.10)
    assert result.uncertified_diversification_reserve == pytest.approx(0.08)
    assert result.recognized_fraction == pytest.approx(5.0 / 9.0)
    assert result.governed_variance_from_benchmark == pytest.approx(0.40)


@pytest.mark.parametrize(
    ("updates", "failure"),
    [
        ({"selection_valid": False}, "selection_invalid"),
        (
            {"dependence_policy_validated": False},
            "dependence_policy_unvalidated",
        ),
        ({"equal_budget_verified": False}, "risky_budget_mismatch"),
        ({"contract_fingerprint": None}, "missing_contract_fingerprint"),
        (
            {
                "lower_gain": 0.01,
                "diversification_certified": False,
            },
            "lower_bound_does_not_clear_materiality",
        ),
    ],
)
def test_recognition_fails_closed(updates, failure):
    result = _recognize(_certificate(**updates))

    assert not result.eligible_for_recognition
    assert result.earned_diversification_credit == 0.0
    assert result.uncertified_diversification_reserve == pytest.approx(0.18)
    assert failure in result.eligibility_failures


def test_recognition_never_exceeds_point_estimate_or_benchmark():
    unusual = _certificate(gain_estimate=0.10, lower_gain=0.09)
    result = _recognize(unusual, benchmark_variance_estimate=0.05)

    assert result.earned_diversification_credit == pytest.approx(0.05)
    assert result.benchmark_cap_applied
    assert result.governed_variance_from_benchmark == 0.0
    assert result.uncertified_diversification_reserve == pytest.approx(0.03)


def test_no_positive_estimated_credit_has_no_fraction_or_reserve():
    result = _recognize(
        _certificate(
            gain_estimate=-0.01,
            lower_gain=-0.05,
            diversification_certified=False,
        )
    )

    assert result.estimated_credit == 0.0
    assert result.earned_diversification_credit == 0.0
    assert result.uncertified_diversification_reserve == 0.0
    assert result.recognized_fraction is None


@pytest.mark.parametrize("benchmark", [-1.0, float("nan"), float("inf")])
def test_invalid_benchmark_variance_is_rejected(benchmark):
    with pytest.raises(ValueError, match="finite and non-negative"):
        _recognize(
            _certificate(), benchmark_variance_estimate=benchmark
        )


def test_recognition_serializes_failures_as_json_ready_list():
    result = _recognize(
        _certificate(selection_valid=False, dependence_policy_validated=False)
    ).to_dict()

    assert isinstance(result["eligibility_failures"], list)
    assert result["earned_diversification_credit"] == 0.0


def test_recognition_satisfies_machine_contract():
    result = _recognize(
        _certificate(), benchmark_variance_estimate=0.50
    ).to_dict()
    root = Path(__file__).parents[1]
    schema = json.loads(
        (root / "schemas" / "diversification_recognition.schema.json").read_text()
    )

    jsonschema.validate(result, schema)


def test_shipped_recognition_example_satisfies_machine_contract():
    root = Path(__file__).parents[1]
    schema = json.loads(
        (root / "schemas" / "diversification_recognition.schema.json").read_text()
    )
    example = json.loads(
        (root / "examples" / "diversification_recognition.json").read_text()
    )

    jsonschema.validate(example, schema)


def test_invalid_contract_digest_fails_closed_without_credit():
    result = _recognize(_certificate(contract_fingerprint="not-a-hash"))

    assert not result.eligible_for_recognition
    assert result.earned_diversification_credit == 0.0
    assert "invalid_contract_fingerprint" in result.eligibility_failures
    root = Path(__file__).parents[1]
    schema = json.loads(
        (root / "schemas" / "diversification_recognition.schema.json").read_text()
    )
    payload = result.to_dict()
    jsonschema.validate(payload, schema)
    payload["eligible_for_recognition"] = True
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(payload, schema)


@pytest.mark.parametrize("units", [None, "", "   ", "x" * 201])
def test_missing_or_oversized_target_units_are_rejected(units):
    with pytest.raises(ValueError, match="target_units"):
        recognize_diversification(_certificate(), target_units=units)


@pytest.mark.parametrize(
    "updates",
    [
        {"candidate_weights_fingerprint": "bad"},
        {"benchmark_weights_fingerprint": "bad"},
        {"confidence": 1.0},
        {"gain_estimate": float("nan")},
        {"standard_error": -0.01},
        {"error_bound": -0.01},
        {"lower_gain": 0.21},
        {"upper_gain": 0.19},
        {"minimum_required_gain": -0.01},
        {"n_samples": 0},
        {"max_lag": -1},
        {"simultaneous_family_size": 0},
    ],
)
def test_malformed_certificate_is_rejected(updates):
    with pytest.raises(ValueError):
        _recognize(_certificate(**updates))


def test_authorization_flag_cannot_be_inferred_from_a_positive_bound():
    result = _recognize(
        _certificate(diversification_certified=False)
    )

    assert not result.eligible_for_recognition
    assert "certificate_does_not_authorize_diversification" in result.eligibility_failures


def test_randomized_recognition_accounting_invariants():
    rng = np.random.default_rng(20260907)
    for _ in range(500):
        hurdle = float(rng.uniform(0.0, 0.10))
        estimate = float(rng.uniform(-0.20, 0.80))
        radius = float(rng.uniform(0.0, 0.40))
        lower = estimate - radius
        certificate = _certificate(
            gain_estimate=estimate,
            standard_error=radius / 2.0,
            error_bound=radius,
            lower_gain=lower,
            upper_gain=estimate + radius,
            minimum_required_gain=hurdle,
            diversification_certified=lower > hurdle,
        )
        benchmark = float(rng.uniform(0.0, 1.0))
        result = _recognize(
            certificate,
            benchmark_variance_estimate=benchmark,
        )

        assert 0.0 <= result.earned_diversification_credit <= result.estimated_credit
        assert result.earned_diversification_credit <= benchmark
        assert result.uncertified_diversification_reserve == pytest.approx(
            result.estimated_credit - result.earned_diversification_credit
        )
        assert result.governed_variance_from_benchmark == pytest.approx(
            benchmark - result.earned_diversification_credit
        )
        if result.recognized_fraction is not None:
            assert 0.0 <= result.recognized_fraction <= 1.0
