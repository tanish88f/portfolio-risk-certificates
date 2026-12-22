from __future__ import annotations

import json

import numpy as np
import pytest

from p6tpt.audit import audit_portfolio
from p6tpt.exposure import quadratic_unsupported_fraction, unsupported_exposure
from p6tpt.optimizer import support_penalized_min_variance
from p6tpt.optimizer import repair_to_support
from p6tpt.spectral import estimate_spectral_support
from p6tpt.support import covariance_effective_ratio, support_budget


@pytest.mark.parametrize("scale", [1e-200, 1e-100, 1.0, 1e100, 1e200])
def test_exposure_and_covariance_ess_are_uniform_scale_invariant(scale: float) -> None:
    rng = np.random.default_rng(8)
    weights = np.array([0.7, -0.2, 0.5])
    basis, _ = np.linalg.qr(rng.normal(size=(3, 2)))
    samples = rng.normal(size=(300, 3))
    reference_phi = unsupported_exposure(weights, basis)
    reference_rho = covariance_effective_ratio(samples, max_lag=7).rho
    assert unsupported_exposure(weights * scale, basis) == pytest.approx(reference_phi)
    assert covariance_effective_ratio(samples * scale, max_lag=7).rho == pytest.approx(reference_rho)


def test_quadratic_query_fraction_identity_and_rotation_invariance() -> None:
    rng = np.random.default_rng(62)
    weights = rng.normal(size=8)
    basis, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    phi = unsupported_exposure(weights, basis)
    psi = quadratic_unsupported_fraction(weights, basis)
    assert psi == pytest.approx(2.0 * phi - phi**2)
    assert quadratic_unsupported_fraction(rotation.T @ weights, rotation.T @ basis) == pytest.approx(psi)


def test_penalized_optimizer_is_covariance_scale_invariant() -> None:
    covariance = np.diag([1.0, 100.0])
    basis = np.empty((2, 0))
    first = support_penalized_min_variance(covariance, basis, unsupported_penalty=0.0)
    second = support_penalized_min_variance(1e-18 * covariance, basis, unsupported_penalty=0.0)
    np.testing.assert_allclose(first, np.array([100.0 / 101.0, 1.0 / 101.0]), atol=1e-8)
    np.testing.assert_allclose(second, first, atol=1e-8)


def test_audit_rejects_nonfinite_inputs_and_serializes_strict_json() -> None:
    budget = support_budget(
        ambient_dimension=2,
        run_lengths=(20,),
        horizon=1,
        dependence_ratio=0.5,
        alpha=0.5,
        spectral_rank=1,
    )
    basis = np.array([[1.0], [0.0]])
    with pytest.raises(ValueError, match="finite"):
        audit_portfolio(
            np.array([np.nan, 1.0]),
            basis,
            budget,
            exposure_limit=0.2,
            requested_rank=1,
        )
    with pytest.raises(ValueError, match="finite"):
        audit_portfolio(
            np.array([1.0, 0.0]),
            basis,
            budget,
            exposure_limit=0.2,
            requested_rank=1,
            repaired_weights=np.array([np.inf, -np.inf]),
        )
    with pytest.raises(ValueError, match="variance"):
        audit_portfolio(
            np.array([1.0, 0.0]),
            basis,
            budget,
            exposure_limit=0.2,
            requested_rank=1,
            unsupported_variance_bound=float("nan"),
        )
    result = audit_portfolio(
        np.array([1.0, 0.0]),
        basis,
        budget,
        exposure_limit=0.2,
        requested_rank=1,
        projector_error_bound=0.01,
    )
    json.dumps(result.to_dict(), allow_nan=False)


def test_projector_uncertainty_upper_endpoint_governs_limit() -> None:
    budget = support_budget(
        ambient_dimension=2,
        run_lengths=(20,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=1,
    )
    basis = np.array([[1.0], [0.0]])
    # phi = .08 exactly when w2/w1 = sqrt(.08/.92).
    weights = np.array([1.0, np.sqrt(0.08 / 0.92)])
    audit = audit_portfolio(
        weights,
        basis,
        budget,
        exposure_limit=0.10,
        requested_rank=1,
        projector_error_bound=0.05,
    )
    assert audit.unsupported_exposure == pytest.approx(0.08)
    assert audit.unsupported_exposure_interval[1] == pytest.approx(0.13)
    assert audit.unsupported_exposure_breach


def test_degenerate_public_diagnostics_use_json_null_not_infinity() -> None:
    dependence = covariance_effective_ratio(np.ones((1, 2))).to_dict()
    spectral = estimate_spectral_support(
        np.ones((1, 2)), effective_sample_size=1
    ).to_dict()
    json.dumps(dependence, allow_nan=False)
    json.dumps(spectral, allow_nan=False)
    assert dependence["inflation_factor"] is None
    assert spectral["marchenko_pastur_edge"] is None


def test_repair_gross_ratio_remains_finite_at_extreme_scale() -> None:
    result = repair_to_support(
        np.array([0.5, 0.5]) * 1e-200,
        np.array([[1.0], [0.0]]),
        0.0,
        budget=1e-200,
    )
    assert np.isfinite(result.gross_leverage_ratio)
