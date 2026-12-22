import numpy as np

from p6tpt.exposure import unsupported_exposure
from p6tpt.optimizer import repair_to_support, support_penalized_min_variance


def test_exact_repair_reallocates_instead_of_rescaling() -> None:
    p = 4
    basis = np.ones((p, 1)) / np.sqrt(p)
    raw = np.array([0.8, 0.2, 0.2, -0.2])
    result = repair_to_support(raw, basis, 1e-10, budget=1.0, long_only=True)
    assert result.success
    assert result.unsupported_exposure <= 1e-8
    np.testing.assert_allclose(result.weights, np.full(p, 0.25), atol=1e-5)


def test_support_penalty_reduces_unsupported_energy() -> None:
    covariance = np.eye(3)
    basis = np.array([[1.0], [0.0], [0.0]])
    unpenalized = support_penalized_min_variance(
        covariance,
        basis,
        unsupported_penalty=0.0,
    )
    penalized = support_penalized_min_variance(
        covariance,
        basis,
        unsupported_penalty=20.0,
    )
    assert unsupported_exposure(penalized, basis) < unsupported_exposure(unpenalized, basis)


def test_repair_finds_feasible_disconnected_simplex_cone() -> None:
    basis = np.array([[-0.51085418], [-0.35731612], [0.78189079]])
    basis /= np.linalg.norm(basis)
    raw = np.array([0.56910826, 0.11050490, 0.32038685])
    raw /= np.sum(raw)
    limit = 0.3954123030482014
    result = repair_to_support(raw, basis, limit, budget=1.0, long_only=True)
    assert result.success
    assert result.verified_feasible
    assert result.unsupported_exposure <= limit + 1e-8


def test_repair_verification_is_scale_invariant() -> None:
    basis = np.array([[1.0], [0.0]])
    raw = np.array([0.5, 0.5]) * 1e-5
    result = repair_to_support(raw, basis, 0.0, budget=1e-5)
    assert result.success
    assert result.unsupported_exposure <= 1e-10


def test_small_simplex_repairs_match_exhaustive_grid_feasibility_and_objective() -> None:
    rng = np.random.default_rng(510)
    grid_step = 0.01
    grid: list[np.ndarray] = []
    for first_index in range(101):
        for second_index in range(101 - first_index):
            first = first_index * grid_step
            second = second_index * grid_step
            grid.append(np.array([first, second, 1.0 - first - second]))

    for _ in range(25):
        basis, _ = np.linalg.qr(rng.normal(size=(3, int(rng.integers(1, 3)))))
        raw = rng.dirichlet(np.ones(3))
        limit = float(rng.uniform(0.15, 0.85))
        feasible_grid = [
            candidate
            for candidate in grid
            if unsupported_exposure(candidate, basis) <= limit + 1e-12
        ]
        if not feasible_grid:
            continue
        best_grid_distance = min(
            float(np.linalg.norm(candidate - raw)) for candidate in feasible_grid
        )
        result = repair_to_support(
            raw,
            basis,
            limit,
            budget=1.0,
            long_only=True,
            random_state=17,
        )
        assert result.success
        assert result.unsupported_exposure <= limit + 1e-8
        # A continuous optimum can beat the grid. It should not be materially
        # worse than the exhaustive 1%-simplex reference.
        assert result.l2_reallocation <= best_grid_distance + 0.025
