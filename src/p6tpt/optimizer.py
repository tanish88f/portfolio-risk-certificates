"""Support-aware portfolio construction primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from .exposure import orthonormal_basis, unsupported_exposure


@dataclass(frozen=True)
class RepairResult:
    weights: NDArray[np.float64]
    success: bool
    message: str
    unsupported_exposure: float
    l2_reallocation: float
    gross_leverage_ratio: float
    solver_converged: bool
    verified_feasible: bool


def _gross(weights: NDArray[np.float64]) -> float:
    return float(np.sum(np.abs(weights)))


def repair_to_support(
    weights: ArrayLike,
    supported_basis: ArrayLike,
    exposure_limit: float,
    *,
    budget: float | None = None,
    long_only: bool = False,
    max_gross: float | None = None,
    tolerance: float = 1e-9,
    max_iterations: int = 2_000,
    n_random_starts: int = 16,
    random_state: int | None = 0,
) -> RepairResult:
    """Find the nearest allocation satisfying the exact angular constraint.

    Protocol v0.3 note.  This routine still carries ``exposure_limit`` as a hard
    inequality inside the SLSQP feasible set, and that is deliberate: it is the
    implementation of the predeclared secondary arm
    ``DCQS-psi-constrained[NLS]``, which exists so the study can price what the
    retired geometry constraint cost.  What changed in v0.3 is that nothing
    *calls* it on the primary path.  Section 2.6 no longer demands a repair, and
    Section 5.3 no longer routes the primary construction through this problem.
    A geometry breach is disclosed; invoking this repair is the caller's choice.

    This is a non-convex QCQP because both sides of
    ``||P_perp w||^2 <= b ||w||^2`` depend on ``w``.  SLSQP provides a useful
    repair candidate, not a global-optimality certificate.  The returned
    ``success`` is false unless every requested constraint is verified.
    """

    raw = np.asarray(weights, dtype=float).reshape(-1)
    if raw.size == 0 or not np.all(np.isfinite(raw)):
        raise ValueError("weights must be a finite non-empty vector")
    limit = float(exposure_limit)
    if not 0.0 <= limit <= 1.0:
        raise ValueError("exposure_limit must lie in [0, 1]")
    target_budget = float(np.sum(raw)) if budget is None else float(budget)
    if not np.isfinite(target_budget):
        raise ValueError("budget must be finite")
    if long_only and target_budget <= 0.0:
        raise ValueError("a long-only risky sleeve requires a positive budget")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if int(max_iterations) < 1:
        raise ValueError("max_iterations must be positive")
    if int(n_random_starts) < 0:
        raise ValueError("n_random_starts cannot be negative")
    u = orthonormal_basis(supported_basis, ambient_dimension=raw.size)
    variable_scale = max(
        float(np.max(np.abs(raw))),
        abs(target_budget) / raw.size,
        np.finfo(float).tiny,
    )
    objective_scale = max(float(raw @ raw), variable_scale**2, np.finfo(float).tiny)

    def objective(candidate: NDArray[np.float64]) -> float:
        difference = candidate - raw
        return 0.5 * float(difference @ difference) / objective_scale

    def angular_slack(candidate: NDArray[np.float64]) -> float:
        if not np.all(np.isfinite(candidate)) or float(np.max(np.abs(candidate))) == 0.0:
            return -1.0
        return limit - unsupported_exposure(candidate, u)

    # SLSQP operates on dimensionless variables.  Otherwise an identical
    # allocation expressed at 1e-5 rather than 1 can change convergence and
    # feasibility because the equality constraint is compared to an absolute
    # tolerance.
    scaled_budget = target_budget / variable_scale

    def from_scaled(candidate: NDArray[np.float64]) -> NDArray[np.float64]:
        return candidate * variable_scale

    constraints: list[dict[str, object]] = [
        {"type": "eq", "fun": lambda candidate: float(np.sum(candidate) - scaled_budget)},
        {"type": "ineq", "fun": lambda candidate: angular_slack(from_scaled(candidate))},
    ]
    if max_gross is not None:
        gross_cap = float(max_gross)
        if not np.isfinite(gross_cap):
            raise ValueError("max_gross must be finite")
        if gross_cap < abs(target_budget):
            raise ValueError("max_gross cannot be below the absolute budget")
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda candidate: gross_cap / variable_scale - _gross(candidate),
            }
        )
    bounds = [(0.0, None)] * raw.size if long_only else None

    starts: list[NDArray[np.float64]] = [raw.copy()]
    projected = u @ (u.T @ raw)
    if abs(float(np.sum(projected))) > tolerance:
        starts.append(projected * (target_budget / float(np.sum(projected))))
    equal = np.full(raw.size, target_budget / raw.size)
    starts.append(equal)
    if long_only:
        clipped = np.maximum(projected, 0.0)
        if float(np.sum(clipped)) > tolerance:
            starts.append(clipped * (target_budget / float(np.sum(clipped))))
        # The angular feasible set can be disconnected.  Simplex vertices and
        # positive parts of supported directions cover cones that the base,
        # projected, and equal starts can all miss.
        row_support = np.sum(u * u, axis=1)
        for index in np.argsort(row_support)[::-1][: min(raw.size, 12)]:
            vertex = np.zeros(raw.size)
            vertex[int(index)] = target_budget
            starts.append(vertex)
        for column in range(u.shape[1]):
            for sign in (-1.0, 1.0):
                ray = np.maximum(sign * u[:, column], 0.0)
                if float(np.sum(ray)) > tolerance:
                    starts.append(ray * (target_budget / float(np.sum(ray))))
        rng = np.random.default_rng(random_state)
        for _ in range(int(n_random_starts)):
            starts.append(rng.dirichlet(np.ones(raw.size)) * target_budget)
            if u.shape[1]:
                coefficients = rng.normal(size=u.shape[1])
                ray = np.maximum(u @ coefficients, 0.0)
                if float(np.sum(ray)) > tolerance:
                    starts.append(ray * (target_budget / float(np.sum(ray))))

    candidates = []
    for start in starts:
        if long_only:
            start = np.maximum(start, 0.0)
            if float(np.sum(start)) > tolerance:
                start = start * (target_budget / float(np.sum(start)))
        result = minimize(
            lambda candidate: objective(from_scaled(candidate)),
            start / variable_scale,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": tolerance, "maxiter": int(max_iterations), "disp": False},
        )
        candidate = from_scaled(np.asarray(result.x, dtype=float))
        phi_candidate = (
            unsupported_exposure(candidate, u)
            if np.all(np.isfinite(candidate)) and float(np.max(np.abs(candidate))) > 0.0
            else float("inf")
        )
        violation = max(0.0, phi_candidate - limit)
        budget_error = abs(float(np.sum(candidate) - target_budget)) / variable_scale
        gross_violation = (
            0.0
            if max_gross is None
            else max(0.0, _gross(candidate) - float(max_gross)) / variable_scale
        )
        feasible = (
            np.all(np.isfinite(candidate))
            and violation <= 10.0 * tolerance
            and budget_error <= 10.0 * tolerance
            and gross_violation <= 10.0 * tolerance
            and (
                not long_only
                or float(np.min(candidate)) / variable_scale >= -10.0 * tolerance
            )
        )
        candidates.append((feasible, bool(result.success), objective(candidate), result, candidate))

    converged_feasible = [item for item in candidates if item[0] and item[1]]
    feasible_candidates = [item for item in candidates if item[0]]
    chosen_pool = converged_feasible or feasible_candidates or candidates
    chosen = min(chosen_pool, key=lambda item: item[2])
    feasible, converged, _, result, repaired = chosen
    phi = unsupported_exposure(repaired, u)
    gross_scale = float(np.max(np.abs(raw)))
    gross_ratio = _gross(repaired / gross_scale) / _gross(raw / gross_scale)
    message = str(result.message)
    if not feasible:
        message = f"No verified feasible repair found: {message}"
    elif not converged:
        message = f"Feasible candidate found but solver did not converge: {message}"
    return RepairResult(
        weights=repaired,
        success=bool(feasible and converged),
        message=message,
        unsupported_exposure=phi,
        l2_reallocation=float(np.linalg.norm(repaired - raw)),
        gross_leverage_ratio=float(gross_ratio),
        solver_converged=bool(converged),
        verified_feasible=bool(feasible),
    )


def support_penalized_min_variance(
    covariance: ArrayLike,
    supported_basis: ArrayLike,
    *,
    unsupported_penalty: float,
    budget: float = 1.0,
    long_only: bool = False,
    initial_weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Solve a convex support-penalized minimum-variance problem.

    ``min_w w' Sigma w + lambda ||P_perp w||^2`` subject to ``1'w=budget``.
    Unlike the scale-free angular constraint, this has convex geometry whenever
    the supplied covariance is PSD and ``lambda >= 0``.
    """

    covariance_array = np.asarray(covariance, dtype=float)
    if covariance_array.ndim != 2 or covariance_array.shape[0] != covariance_array.shape[1]:
        raise ValueError("covariance must be square")
    p = covariance_array.shape[0]
    u = orthonormal_basis(supported_basis, ambient_dimension=p)
    penalty = float(unsupported_penalty)
    if not np.isfinite(penalty) or penalty < 0.0:
        raise ValueError("unsupported_penalty must be finite and nonnegative")
    if not np.isfinite(budget):
        raise ValueError("budget must be finite")
    if long_only and budget <= 0.0:
        raise ValueError("a long-only risky sleeve requires a positive budget")
    sym = (covariance_array + covariance_array.T) / 2.0
    if float(np.min(np.linalg.eigvalsh(sym))) < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    penalized = sym + penalty * (np.eye(p) - u @ u.T)
    solver_scale = float(np.linalg.norm(penalized, ord=2))
    solver_matrix = penalized if solver_scale == 0.0 else penalized / solver_scale

    def objective(candidate: NDArray[np.float64]) -> float:
        return float(candidate @ solver_matrix @ candidate)

    def gradient(candidate: NDArray[np.float64]) -> NDArray[np.float64]:
        return 2.0 * solver_matrix @ candidate

    if initial_weights is None:
        initial = np.full(p, float(budget) / p)
    else:
        initial = np.asarray(initial_weights, dtype=float).reshape(-1)
        if initial.size != p:
            raise ValueError("initial_weights have the wrong dimension")
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_weights contain non-finite values")
    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, None)] * p if long_only else None,
        constraints=[{"type": "eq", "fun": lambda candidate: float(np.sum(candidate) - budget)}],
        options={"ftol": 1e-12, "maxiter": 2_000, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"support-penalized optimization failed: {result.message}")
    solution = np.asarray(result.x, dtype=float)
    if abs(float(np.sum(solution) - budget)) > 1e-8:
        raise RuntimeError("support-penalized optimization returned a budget-infeasible solution")
    if long_only and float(np.min(solution)) < -1e-8:
        raise RuntimeError("support-penalized optimization returned a negative long-only weight")
    return solution
