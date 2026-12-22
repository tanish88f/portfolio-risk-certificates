"""Deterministic numerical checks for docs/FOUNDATIONS_RECONSTRUCTION.md.

These checks are not proofs.  They make the document's counterexamples and
algebraic invariances reproducible, including the arbitrary-symmetric-query
extension of the Gaussian overlap identity.
"""

from __future__ import annotations

import json

import numpy as np


def _relative_error(left: float, right: float) -> float:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) / scale


def check_quadratic_representation(rng: np.random.Generator) -> dict[str, float]:
    p = 5
    loading = rng.normal(size=(p, p))
    covariance = loading @ loading.T + 0.2 * np.eye(p)
    w = rng.normal(size=p)
    u = rng.normal(size=p)
    c = -2.7

    def risk(weights: np.ndarray) -> float:
        return float(weights @ covariance @ weights)

    homogeneity_error = _relative_error(risk(c * w), c * c * risk(w))
    parallelogram_error = _relative_error(
        risk(w + u) + risk(w - u),
        2.0 * risk(w) + 2.0 * risk(u),
    )

    x = rng.normal(size=1_000_000)

    def capped_risk(weight: float) -> float:
        payoff = weight * x * (np.abs(weight * x) <= 1.0)
        return float(np.var(payoff))

    stopped_homogeneity_gap = abs(capped_risk(2.0) - 4.0 * capped_risk(1.0))
    if homogeneity_error > 1e-12 or parallelogram_error > 1e-12:
        raise AssertionError("quadratic-form identities failed")
    if stopped_homogeneity_gap < 0.05:
        raise AssertionError("nonlinear stopping counterexample was too weak")
    return {
        "quadratic_homogeneity_relative_error": homogeneity_error,
        "quadratic_parallelogram_relative_error": parallelogram_error,
        "stopped_policy_homogeneity_gap": stopped_homogeneity_gap,
    }


def check_block_ambiguity() -> dict[str, float]:
    projector = np.diag([1.0, 1.0, 0.0, 0.0])
    complement = np.eye(4) - projector
    supported_block = np.diag([1.0, 2.0, 0.0, 0.0])
    w = np.array([0.3, 0.2, 0.4, 0.1])
    q = complement @ w
    q /= np.linalg.norm(q)

    lambdas = np.array([0.0, 1.0, 10.0, 1_000.0])
    risks = np.array(
        [
            w @ (supported_block + value * np.outer(q, q)) @ w
            for value in lambdas
        ]
    )
    for value in lambdas:
        candidate = supported_block + value * np.outer(q, q)
        if not np.allclose(projector @ candidate @ projector, supported_block):
            raise AssertionError("unsupported perturbation changed supported block")
        if np.linalg.eigvalsh(candidate).min() < -1e-12:
            raise AssertionError("unsupported perturbation lost PSD")
    if not np.all(np.diff(risks) > 0.0):
        raise AssertionError("risk did not increase along unsupported PSD ray")

    phi = float(np.linalg.norm(complement @ w) ** 2 / np.linalg.norm(w) ** 2)
    psi_formula = 2.0 * phi - phi * phi
    query = np.outer(w, w)
    psi_direct = 1.0 - (
        np.linalg.norm(projector @ query @ projector, ord="fro") ** 2
        / np.linalg.norm(query, ord="fro") ** 2
    )
    if abs(psi_formula - psi_direct) > 1e-12:
        raise AssertionError("psi identity failed")
    return {
        "risk_at_lambda_0": float(risks[0]),
        "risk_at_lambda_1000": float(risks[-1]),
        "psi_identity_absolute_error": abs(psi_formula - psi_direct),
    }


def check_representation_invariance(
    rng: np.random.Generator,
) -> dict[str, float]:
    p = 6
    loading = rng.normal(size=(p, p))
    covariance = loading @ loading.T + np.eye(p)
    w = rng.normal(size=p)
    v = rng.normal(size=p)
    transform = rng.normal(size=(p, p))
    transform += 3.0 * np.eye(p)
    inverse_transform = np.linalg.inv(transform)
    transformed_covariance = transform @ covariance @ transform.T
    transformed_w = inverse_transform.T @ w
    transformed_v = inverse_transform.T @ v

    risk_error = _relative_error(
        float(w @ covariance @ w),
        float(transformed_w @ transformed_covariance @ transformed_w),
    )
    gain_error = _relative_error(
        float(v @ covariance @ v - w @ covariance @ w),
        float(
            transformed_v @ transformed_covariance @ transformed_v
            - transformed_w @ transformed_covariance @ transformed_w
        ),
    )
    if risk_error > 1e-11 or gain_error > 1e-11:
        raise AssertionError("economic query was not representation invariant")
    return {
        "risk_relative_error": risk_error,
        "gain_relative_error": gain_error,
    }


def check_general_quadratic_overlap(
    rng: np.random.Generator,
) -> dict[str, float]:
    n = 350_000
    p = 4
    horizon = 7
    lag = 3
    loading = rng.normal(size=(p, p))
    covariance = loading @ loading.T + 0.5 * np.eye(p)
    innovations = rng.multivariate_normal(
        np.zeros(p),
        covariance,
        size=n + horizon - 1,
    )
    cumulative = np.vstack([np.zeros((1, p)), np.cumsum(innovations, axis=0)])
    horizon_sums = cumulative[horizon:] - cumulative[:-horizon]

    candidate = np.array([0.40, 0.30, 0.20, 0.10])
    benchmark = np.array([0.10, 0.20, 0.30, 0.40])
    query = np.outer(benchmark, benchmark) - np.outer(candidate, candidate)
    scores = np.einsum("ni,ij,nj->n", horizon_sums, query, horizon_sums)
    scores -= horizon * np.trace(query @ covariance)
    empirical = float(np.corrcoef(scores[:-lag], scores[lag:])[0, 1])
    target = float((1.0 - lag / horizon) ** 2)
    absolute_error = abs(empirical - target)
    if absolute_error > 0.012:
        raise AssertionError(
            f"quadratic overlap check missed target: {empirical} vs {target}"
        )
    return {
        "empirical_correlation": empirical,
        "theoretical_correlation": target,
        "absolute_error": absolute_error,
    }


def check_selection_counterexample() -> dict[str, float]:
    family_size = 100
    two_sided_pointwise_false_authorization = 1.0 - 0.975**family_size
    one_sided_pointwise_false_authorization = 1.0 - 0.95**family_size
    if two_sided_pointwise_false_authorization < 0.90:
        raise AssertionError("selection counterexample did not inflate enough")
    return {
        "family_size": family_size,
        "two_sided_pointwise_false_authorization": (
            two_sided_pointwise_false_authorization
        ),
        "one_sided_pointwise_false_authorization": (
            one_sided_pointwise_false_authorization
        ),
    }


def main() -> None:
    rng = np.random.default_rng(20260907)
    report = {
        "quadratic_representation": check_quadratic_representation(rng),
        "block_ambiguity": check_block_ambiguity(),
        "representation_invariance": check_representation_invariance(rng),
        "general_quadratic_overlap": check_general_quadratic_overlap(rng),
        "selection_counterexample": check_selection_counterexample(),
        "status": "PASS",
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
