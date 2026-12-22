"""Deterministic adversarial data-generating processes for P6/TPT.

The routines in this module are mechanism tests, not backtest evidence.  Every
stochastic generator accepts an explicit random state, exposes its population
cross-sectional covariance, and carries run metadata when a state process is
present.  Random conclusions should be based on :func:`repeat_monte_carlo` and
its sampling uncertainty rather than on a favorable seed.

The negative controls are intentional.  In particular, the anisotropic AR
process has identity contemporaneous covariance: it contains no population
factor even though one covariance-query direction has very little temporal
information.  A support procedure that mistakes persistence for a factor fails
that control.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm


RandomState = int | np.random.SeedSequence | np.random.Generator | None

__all__ = [
    "CoverageSummary",
    "EventRateSummary",
    "FalseDiversificationMetrics",
    "FragmentationMetrics",
    "MonteCarloResult",
    "MonteCarloSummary",
    "OraclePortfolio",
    "OracleRegret",
    "SimulationPanel",
    "coverage_summary",
    "event_rate_summary",
    "false_diversification_metrics",
    "minimum_variance_oracle",
    "population_variance",
    "repeat_monte_carlo",
    "run_fragmentation_metrics",
    "simulate_anisotropic_ar",
    "simulate_factor_spikes",
    "simulate_iid_identity",
    "simulate_semi_markov",
    "summarize_monte_carlo",
    "variance_oracle_regret",
]


def _generator(random_state: RandomState) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _positive_integer(value: int, name: str) -> int:
    integer = int(value)
    if integer != value or integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _validated_covariance(
    covariance: ArrayLike,
    *,
    dimension: int | None = None,
    positive_definite: bool = False,
) -> NDArray[np.float64]:
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if dimension is not None and matrix.shape != (dimension, dimension):
        raise ValueError("covariance has the wrong dimension")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must be finite")
    scale = max(1.0, float(np.max(np.abs(matrix))))
    symmetry_tolerance = 100.0 * np.finfo(float).eps * scale * max(1, matrix.shape[0])
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=symmetry_tolerance):
        raise ValueError("covariance must be symmetric")
    symmetric = (matrix + matrix.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(symmetric)
    spectral_tolerance = 100.0 * np.finfo(float).eps * scale * max(1, matrix.shape[0])
    if float(eigenvalues[0]) < -spectral_tolerance:
        raise ValueError("covariance must be positive semidefinite")
    if positive_definite and float(eigenvalues[0]) <= spectral_tolerance:
        raise ValueError("covariance must be numerically positive definite")
    return symmetric


def _covariance_square_root(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    values, vectors = np.linalg.eigh(covariance)
    return (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T


@dataclass(frozen=True)
class SimulationPanel:
    """A simulated return panel with population and causal run metadata.

    ``run_age`` is one at the first observation of every run and is therefore
    observable in real time.  Future run length is deliberately not stored.
    ``state_covariances[s]`` is the population contemporaneous covariance in
    state ``s``.  ``signal_basis`` contains genuine population spike directions;
    it has zero columns for identity-covariance negative controls.
    """

    returns: NDArray[np.float64]
    states: NDArray[np.int64]
    run_ids: NDArray[np.int64]
    run_age: NDArray[np.int64]
    state_covariances: NDArray[np.float64]
    signal_basis: NDArray[np.float64]
    transition_operator: NDArray[np.float64] | None
    process: str

    def __post_init__(self) -> None:
        returns = np.array(self.returns, dtype=float, copy=True)
        states = np.array(self.states, dtype=np.int64, copy=True)
        run_ids = np.array(self.run_ids, dtype=np.int64, copy=True)
        run_age = np.array(self.run_age, dtype=np.int64, copy=True)
        covariances = np.array(self.state_covariances, dtype=float, copy=True)
        basis = np.array(self.signal_basis, dtype=float, copy=True)
        operator = (
            None
            if self.transition_operator is None
            else np.array(self.transition_operator, dtype=float, copy=True)
        )

        if returns.ndim != 2 or returns.shape[0] < 1 or returns.shape[1] < 1:
            raise ValueError("returns must be a nonempty n by p array")
        if not np.all(np.isfinite(returns)):
            raise ValueError("returns must be finite")
        n, p = returns.shape
        for values, name in ((states, "states"), (run_ids, "run_ids"), (run_age, "run_age")):
            if values.shape != (n,):
                raise ValueError(f"{name} must have one value per return row")
        if np.any(states < 0) or np.any(run_ids < 0) or np.any(run_age < 1):
            raise ValueError("state, run id, and run age metadata are invalid")
        if covariances.ndim != 3 or covariances.shape[1:] != (p, p):
            raise ValueError("state_covariances must have shape n_states by p by p")
        if int(np.max(states)) >= covariances.shape[0]:
            raise ValueError("a state has no corresponding population covariance")
        for covariance in covariances:
            _validated_covariance(covariance, dimension=p)
        if basis.ndim != 2 or basis.shape[0] != p:
            raise ValueError("signal_basis must be a p by k array")
        if not np.all(np.isfinite(basis)):
            raise ValueError("signal_basis must be finite")
        if basis.shape[1] and not np.allclose(
            basis.T @ basis,
            np.eye(basis.shape[1]),
            rtol=0.0,
            atol=1e-10,
        ):
            raise ValueError("signal_basis columns must be orthonormal")
        if operator is not None and operator.shape != (p, p):
            raise ValueError("transition_operator must be p by p")
        if operator is not None and not np.all(np.isfinite(operator)):
            raise ValueError("transition_operator must be finite")
        if not isinstance(self.process, str) or not self.process:
            raise ValueError("process must be a nonempty label")

        # Check that metadata encodes contiguous, age-consistent runs.  This
        # prevents a simulation from silently giving downstream HAC routines
        # invalid episode identifiers.
        if run_age[0] != 1 or run_ids[0] != 0:
            raise ValueError("the first observation must start run zero at age one")
        for index in range(1, n):
            same_run = run_ids[index] == run_ids[index - 1]
            if same_run:
                if states[index] != states[index - 1] or run_age[index] != run_age[index - 1] + 1:
                    raise ValueError("run metadata are not age-consistent")
            elif (
                run_ids[index] != run_ids[index - 1] + 1
                or states[index] == states[index - 1]
                or run_age[index] != 1
            ):
                raise ValueError("run metadata must increment exactly when state changes")

        for array in (returns, states, run_ids, run_age, covariances, basis):
            array.setflags(write=False)
        if operator is not None:
            operator.setflags(write=False)
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "run_ids", run_ids)
        object.__setattr__(self, "run_age", run_age)
        object.__setattr__(self, "state_covariances", covariances)
        object.__setattr__(self, "signal_basis", basis)
        object.__setattr__(self, "transition_operator", operator)

    @property
    def n_samples(self) -> int:
        return int(self.returns.shape[0])

    @property
    def ambient_dimension(self) -> int:
        return int(self.returns.shape[1])

    def covariance_at(self, index: int) -> NDArray[np.float64]:
        """Return the population contemporaneous covariance at a row."""

        row = int(index)
        if row < 0 or row >= self.n_samples:
            raise IndexError("index must select a simulated row")
        return self.state_covariances[self.states[row]]


def _one_run_metadata(n_samples: int) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    return (
        np.zeros(n_samples, dtype=np.int64),
        np.zeros(n_samples, dtype=np.int64),
        np.arange(1, n_samples + 1, dtype=np.int64),
    )


def simulate_iid_identity(
    n_samples: int,
    ambient_dimension: int,
    *,
    random_state: RandomState = 0,
) -> SimulationPanel:
    """Generate the strict iid identity-covariance negative control."""

    n = _positive_integer(n_samples, "n_samples")
    p = _positive_integer(ambient_dimension, "ambient_dimension")
    rng = _generator(random_state)
    states, run_ids, run_age = _one_run_metadata(n)
    return SimulationPanel(
        returns=rng.standard_normal((n, p)),
        states=states,
        run_ids=run_ids,
        run_age=run_age,
        state_covariances=np.eye(p)[None, :, :],
        signal_basis=np.empty((p, 0)),
        transition_operator=None,
        process="iid-identity-negative-control",
    )


def simulate_factor_spikes(
    n_samples: int,
    ambient_dimension: int,
    *,
    spike_variances: Sequence[float] = (9.0, 4.0),
    noise_variance: float = 1.0,
    basis: ArrayLike | None = None,
    random_state: RandomState = 0,
) -> SimulationPanel:
    """Generate a Gaussian spiked-covariance power control.

    ``spike_variances`` are population variance increments above the isotropic
    ``noise_variance``.  Consequently the population eigenvalues in the signal
    space are ``noise_variance + spike_variances`` and all remaining
    eigenvalues equal ``noise_variance``.
    """

    n = _positive_integer(n_samples, "n_samples")
    p = _positive_integer(ambient_dimension, "ambient_dimension")
    spikes = np.asarray(tuple(spike_variances), dtype=float)
    if spikes.ndim != 1 or spikes.size < 1 or spikes.size > p:
        raise ValueError("spike_variances must contain between one and p entries")
    if not np.all(np.isfinite(spikes)) or np.any(spikes <= 0.0):
        raise ValueError("spike_variances must be finite and positive")
    noise = float(noise_variance)
    if not np.isfinite(noise) or noise <= 0.0:
        raise ValueError("noise_variance must be finite and positive")
    rng = _generator(random_state)
    k = int(spikes.size)
    if basis is None:
        raw_basis = rng.standard_normal((p, k))
        orthogonal, triangular = np.linalg.qr(raw_basis, mode="reduced")
        signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
        signal_basis = orthogonal * signs
    else:
        signal_basis = np.asarray(basis, dtype=float)
        if signal_basis.shape != (p, k) or not np.all(np.isfinite(signal_basis)):
            raise ValueError("basis must be a finite p by number-of-spikes array")
        if not np.allclose(signal_basis.T @ signal_basis, np.eye(k), atol=1e-10, rtol=0.0):
            raise ValueError("basis columns must be orthonormal")
    factors = rng.standard_normal((n, k)) * np.sqrt(spikes)
    noise_draws = rng.standard_normal((n, p)) * np.sqrt(noise)
    returns = factors @ signal_basis.T + noise_draws
    covariance = noise * np.eye(p) + (signal_basis * spikes) @ signal_basis.T
    states, run_ids, run_age = _one_run_metadata(n)
    return SimulationPanel(
        returns=returns,
        states=states,
        run_ids=run_ids,
        run_age=run_age,
        state_covariances=covariance[None, :, :],
        signal_basis=signal_basis,
        transition_operator=None,
        process="gaussian-factor-spike-power-control",
    )


def simulate_anisotropic_ar(
    n_samples: int,
    ambient_dimension: int,
    *,
    persistence: float = 0.98,
    direction: ArrayLike | None = None,
    random_state: RandomState = 0,
) -> SimulationPanel:
    """Generate a stationary identity-covariance process with one persistent axis.

    The recursion is ``r_t = A r_(t-1) + e_t`` with ``A = rho v v'`` and
    ``Var(e_t) = I - A A'``.  Starting from ``N(0, I)`` makes
    ``Var(r_t) = I`` exactly at every date.  Thus any apparent sample spike is a
    dependence artifact, while squared returns along ``v`` have persistence
    approximately ``rho**2``.
    """

    n = _positive_integer(n_samples, "n_samples")
    p = _positive_integer(ambient_dimension, "ambient_dimension")
    rho = float(persistence)
    if not np.isfinite(rho) or abs(rho) >= 1.0:
        raise ValueError("persistence must be finite and have absolute value below one")
    if direction is None:
        persistent_direction = np.zeros(p)
        persistent_direction[0] = 1.0
    else:
        persistent_direction = np.asarray(direction, dtype=float).reshape(-1)
        if persistent_direction.shape != (p,) or not np.all(np.isfinite(persistent_direction)):
            raise ValueError("direction must be a finite vector of ambient dimension")
        length = float(np.linalg.norm(persistent_direction))
        if length == 0.0:
            raise ValueError("direction cannot be zero")
        persistent_direction = persistent_direction / length
    rng = _generator(random_state)
    returns = np.empty((n, p), dtype=float)
    returns[0] = rng.standard_normal(p)
    orthogonal_innovation_scale = np.sqrt(1.0 - rho * rho)
    for index in range(1, n):
        innovation = rng.standard_normal(p)
        projection = float(innovation @ persistent_direction)
        innovation += (orthogonal_innovation_scale - 1.0) * projection * persistent_direction
        lagged_projection = float(returns[index - 1] @ persistent_direction)
        returns[index] = rho * lagged_projection * persistent_direction + innovation
    transition = rho * np.outer(persistent_direction, persistent_direction)
    states, run_ids, run_age = _one_run_metadata(n)
    return SimulationPanel(
        returns=returns,
        states=states,
        run_ids=run_ids,
        run_age=run_age,
        state_covariances=np.eye(p)[None, :, :],
        signal_basis=np.empty((p, 0)),
        transition_operator=transition,
        process="anisotropic-ar-identity-covariance-negative-control",
    )


def _default_regime_covariances(ambient_dimension: int) -> NDArray[np.float64]:
    market = np.ones(ambient_dimension, dtype=float) / np.sqrt(float(ambient_dimension))
    calm = np.eye(ambient_dimension)
    stress = 1.5 * np.eye(ambient_dimension) + 4.0 * np.outer(market, market)
    return np.stack((calm, stress))


def simulate_semi_markov(
    n_samples: int,
    ambient_dimension: int,
    *,
    state_covariances: ArrayLike | None = None,
    duration_scales: Sequence[float] = (30.0, 8.0),
    duration_shapes: Sequence[float] = (1.6, 0.75),
    transition_matrix: ArrayLike | None = None,
    initial_state: int = 0,
    random_state: RandomState = 0,
) -> SimulationPanel:
    """Generate a finite-state semi-Markov panel with age-dependent durations.

    Run durations are discretized Weibull draws,
    ``ceil(scale * (-log(1-U))**(1/shape))``.  Shapes other than one give an
    age-dependent exit hazard, so the observed ``run_age`` is economically
    relevant.  The embedded transition matrix excludes self-transitions; this
    makes a run exactly a maximal constant-state segment.
    """

    n = _positive_integer(n_samples, "n_samples")
    p = _positive_integer(ambient_dimension, "ambient_dimension")
    covariances = (
        _default_regime_covariances(p)
        if state_covariances is None
        else np.asarray(state_covariances, dtype=float)
    )
    if covariances.ndim != 3 or covariances.shape[1:] != (p, p) or covariances.shape[0] < 1:
        raise ValueError("state_covariances must have shape n_states by p by p")
    covariances = np.stack([_validated_covariance(matrix, dimension=p) for matrix in covariances])
    n_states = int(covariances.shape[0])
    scales = np.asarray(tuple(duration_scales), dtype=float)
    shapes = np.asarray(tuple(duration_shapes), dtype=float)
    if scales.shape != (n_states,) or shapes.shape != (n_states,):
        raise ValueError("duration scales and shapes need one entry per state")
    if not np.all(np.isfinite(scales)) or not np.all(np.isfinite(shapes)):
        raise ValueError("duration parameters must be finite")
    if np.any(scales <= 0.0) or np.any(shapes <= 0.0):
        raise ValueError("duration parameters must be positive")

    if transition_matrix is None:
        if n_states == 1:
            transitions = np.ones((1, 1))
        else:
            transitions = np.ones((n_states, n_states)) - np.eye(n_states)
            transitions /= float(n_states - 1)
    else:
        transitions = np.asarray(transition_matrix, dtype=float)
    if transitions.shape != (n_states, n_states) or not np.all(np.isfinite(transitions)):
        raise ValueError("transition_matrix must be a finite n_states square matrix")
    if np.any(transitions < 0.0) or not np.allclose(
        np.sum(transitions, axis=1), 1.0, atol=1e-12, rtol=0.0
    ):
        raise ValueError("transition_matrix rows must be probability vectors")
    if n_states > 1 and np.any(np.diag(transitions) > 1e-14):
        raise ValueError("the embedded semi-Markov chain cannot self-transition")
    start = int(initial_state)
    if start != initial_state or start < 0 or start >= n_states:
        raise ValueError("initial_state must identify a state")

    rng = _generator(random_state)
    states = np.empty(n, dtype=np.int64)
    run_ids = np.empty(n, dtype=np.int64)
    run_age = np.empty(n, dtype=np.int64)
    cursor = 0
    run = 0
    state = start
    while cursor < n:
        if n_states == 1:
            duration = n - cursor
        else:
            uniform = min(float(rng.random()), 1.0 - np.finfo(float).eps)
            duration = max(
                1,
                int(
                    np.ceil(
                        scales[state]
                        * (-np.log1p(-uniform)) ** (1.0 / shapes[state])
                    )
                ),
            )
        stop = min(n, cursor + duration)
        length = stop - cursor
        states[cursor:stop] = state
        run_ids[cursor:stop] = run
        run_age[cursor:stop] = np.arange(1, length + 1)
        cursor = stop
        if cursor < n:
            state = int(rng.choice(n_states, p=transitions[state]))
            run += 1

    square_roots = np.stack([_covariance_square_root(matrix) for matrix in covariances])
    returns = np.empty((n, p), dtype=float)
    for state_index in range(n_states):
        rows = np.flatnonzero(states == state_index)
        if rows.size:
            returns[rows] = rng.standard_normal((rows.size, p)) @ square_roots[state_index].T
    return SimulationPanel(
        returns=returns,
        states=states,
        run_ids=run_ids,
        run_age=run_age,
        state_covariances=covariances,
        signal_basis=np.empty((p, 0)),
        transition_operator=None,
        process="weibull-duration-semi-markov-regimes",
    )


@dataclass(frozen=True)
class FragmentationMetrics:
    state: int
    horizon: int
    run_lengths: tuple[int, ...]
    state_observations: int
    eligible_within_run_windows: int
    pooled_state_windows: int
    windows_lost_to_fragmentation: int
    retained_window_fraction: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_fragmentation_metrics(
    states: Sequence[int] | NDArray[np.integer],
    horizon: int,
    *,
    state: int,
) -> FragmentationMetrics:
    """Measure horizon support lost when equal state mass is fragmented."""

    labels = np.asarray(states)
    if labels.ndim != 1 or labels.size < 1:
        raise ValueError("states must be a nonempty one-dimensional sequence")
    h = _positive_integer(horizon, "horizon")
    target = int(state)
    runs: list[int] = []
    current = 0
    for label in labels:
        if label == target:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    count = int(sum(runs))
    eligible = int(sum(max(0, length - h + 1) for length in runs))
    pooled = max(0, count - h + 1)
    retained = 0.0 if pooled == 0 else eligible / float(pooled)
    return FragmentationMetrics(
        state=target,
        horizon=h,
        run_lengths=tuple(runs),
        state_observations=count,
        eligible_within_run_windows=eligible,
        pooled_state_windows=pooled,
        windows_lost_to_fragmentation=pooled - eligible,
        retained_window_fraction=float(retained),
    )


def population_variance(weights: ArrayLike, covariance: ArrayLike) -> float:
    """Return ``w' Sigma w`` after finite/PSD validation."""

    weights_array = np.asarray(weights, dtype=float).reshape(-1)
    if weights_array.size < 1 or not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must be a nonempty finite vector")
    matrix = _validated_covariance(covariance, dimension=weights_array.size)
    scale = float(np.max(np.abs(weights_array)))
    if scale == 0.0:
        return 0.0
    normalized = weights_array / scale
    value = float(normalized @ matrix @ normalized) * scale * scale
    tolerance = 100.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(matrix))))
    return max(0.0, value) if value >= -tolerance else value


@dataclass(frozen=True)
class OraclePortfolio:
    weights: NDArray[np.float64]
    variance: float
    budget: float
    method: str = "population-unconstrained-global-minimum-variance"


def minimum_variance_oracle(
    covariance: ArrayLike,
    *,
    budget: float = 1.0,
) -> OraclePortfolio:
    """Return the exact fully invested long-short GMV oracle for SPD covariance."""

    matrix = _validated_covariance(covariance, positive_definite=True)
    total = float(budget)
    if not np.isfinite(total) or total == 0.0:
        raise ValueError("budget must be finite and nonzero")
    ones = np.ones(matrix.shape[0])
    precision_budget = np.linalg.solve(matrix, ones)
    denominator = float(ones @ precision_budget)
    if denominator <= 0.0 or not np.isfinite(denominator):
        raise ValueError("covariance does not yield a well-defined GMV oracle")
    weights = total * precision_budget / denominator
    weights.setflags(write=False)
    variance = total * total / denominator
    return OraclePortfolio(weights=weights, variance=float(variance), budget=total)


@dataclass(frozen=True)
class OracleRegret:
    candidate_variance: float
    oracle_variance: float
    absolute_regret: float
    relative_regret: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def variance_oracle_regret(
    weights: ArrayLike,
    covariance: ArrayLike,
    *,
    budget: float = 1.0,
    budget_tolerance: float = 1e-10,
) -> OracleRegret:
    """Measure population variance regret at a common risky budget."""

    weights_array = np.asarray(weights, dtype=float).reshape(-1)
    total = float(budget)
    tolerance = float(budget_tolerance)
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("budget_tolerance must be finite and nonnegative")
    if not np.isclose(np.sum(weights_array), total, rtol=0.0, atol=tolerance):
        raise ValueError("candidate weights and oracle must have the same budget")
    oracle = minimum_variance_oracle(covariance, budget=total)
    candidate = population_variance(weights_array, covariance)
    absolute = max(0.0, candidate - oracle.variance)
    relative = absolute / oracle.variance
    return OracleRegret(
        candidate_variance=float(candidate),
        oracle_variance=oracle.variance,
        absolute_regret=float(absolute),
        relative_regret=float(relative),
    )


@dataclass(frozen=True)
class FalseDiversificationMetrics:
    reported_variance: float
    population_variance: float
    risk_understatement_multiplier: float
    nominal_effective_bets: float
    reported_diversification_number: float
    population_diversification_number: float
    false_diversification_multiplier: float
    false_diversification_fraction: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _diversification_number(weights: NDArray[np.float64], covariance: NDArray[np.float64]) -> float:
    variance = population_variance(weights, covariance)
    standalone_risk = float(np.sum(np.abs(weights) * np.sqrt(np.maximum(np.diag(covariance), 0.0))))
    if variance == 0.0:
        return float("inf") if standalone_risk > 0.0 else 0.0
    return standalone_risk * standalone_risk / variance


def false_diversification_metrics(
    weights: ArrayLike,
    reported_covariance: ArrayLike,
    population_covariance: ArrayLike,
) -> FalseDiversificationMetrics:
    """Quantify diversification that disappears under the population covariance.

    The diversification number is the squared diversification ratio,
    ``(sum_i |w_i| sigma_i)^2 / (w' Sigma w)``.  Values above one are genuine
    covariance-based diversification under the supplied covariance.  The false
    multiplier is ``reported number / population number``; values above one
    mean the covariance estimate overstates diversification.  The associated
    fraction is ``max(0, 1 - population/reported)`` and lies in ``[0, 1]``.
    """

    weights_array = np.asarray(weights, dtype=float).reshape(-1)
    if weights_array.size < 1 or not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must be a nonempty finite vector")
    if float(np.max(np.abs(weights_array))) == 0.0:
        raise ValueError("false diversification is undefined for zero weights")
    reported = _validated_covariance(reported_covariance, dimension=weights_array.size)
    population = _validated_covariance(population_covariance, dimension=weights_array.size)
    reported_variance = population_variance(weights_array, reported)
    true_variance = population_variance(weights_array, population)
    risk_multiplier = (
        float("inf")
        if reported_variance == 0.0 and true_variance > 0.0
        else (1.0 if reported_variance == true_variance == 0.0 else true_variance / reported_variance)
    )
    gross = float(np.sum(np.abs(weights_array)))
    nominal = gross * gross / float(weights_array @ weights_array)
    reported_number = _diversification_number(weights_array, reported)
    population_number = _diversification_number(weights_array, population)
    if population_number == 0.0:
        false_multiplier = float("inf") if reported_number > 0.0 else 1.0
    else:
        false_multiplier = reported_number / population_number
    if np.isinf(reported_number) and np.isfinite(population_number):
        false_fraction = 1.0
    elif reported_number <= 0.0 or not np.isfinite(population_number):
        false_fraction = 0.0
    else:
        false_fraction = max(0.0, 1.0 - population_number / reported_number)
    return FalseDiversificationMetrics(
        reported_variance=float(reported_variance),
        population_variance=float(true_variance),
        risk_understatement_multiplier=float(risk_multiplier),
        nominal_effective_bets=float(nominal),
        reported_diversification_number=float(reported_number),
        population_diversification_number=float(population_number),
        false_diversification_multiplier=float(false_multiplier),
        false_diversification_fraction=float(np.clip(false_fraction, 0.0, 1.0)),
    )


@dataclass(frozen=True)
class MonteCarloSummary:
    repetitions: int
    mean: float
    standard_deviation: float
    standard_error: float
    minimum: float
    maximum: float
    quantile_levels: tuple[float, ...]
    quantiles: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_monte_carlo(
    values: ArrayLike,
    *,
    quantile_levels: Sequence[float] = (0.05, 0.50, 0.95),
) -> MonteCarloSummary:
    """Summarize finite repeated-simulation statistics with Monte Carlo error."""

    sample = np.asarray(values, dtype=float).reshape(-1)
    if sample.size < 2 or not np.all(np.isfinite(sample)):
        raise ValueError("at least two finite Monte Carlo values are required")
    levels = np.asarray(tuple(quantile_levels), dtype=float)
    if levels.ndim != 1 or not np.all(np.isfinite(levels)) or np.any((levels < 0.0) | (levels > 1.0)):
        raise ValueError("quantile_levels must lie in [0, 1]")
    deviation = float(np.std(sample, ddof=1))
    return MonteCarloSummary(
        repetitions=int(sample.size),
        mean=float(np.mean(sample)),
        standard_deviation=deviation,
        standard_error=float(deviation / np.sqrt(float(sample.size))),
        minimum=float(np.min(sample)),
        maximum=float(np.max(sample)),
        quantile_levels=tuple(float(level) for level in levels),
        quantiles=tuple(float(value) for value in np.quantile(sample, levels)),
    )


@dataclass(frozen=True)
class MonteCarloResult:
    base_seed: int
    values: tuple[float, ...]
    summary: MonteCarloSummary


def repeat_monte_carlo(
    statistic: Callable[[np.random.Generator], float],
    repetitions: int,
    *,
    base_seed: int = 0,
    quantile_levels: Sequence[float] = (0.05, 0.50, 0.95),
) -> MonteCarloResult:
    """Evaluate a scalar statistic on deterministic independent seed streams.

    ``SeedSequence.spawn`` makes the seed allocation explicit and stable.  The
    first ``r`` streams are identical when a study is rerun with more than
    ``r`` repetitions, which supports honest precision extensions without
    replacing unfavorable seeds.
    """

    count = _positive_integer(repetitions, "repetitions")
    if count < 2:
        raise ValueError("repetitions must be at least two")
    seed = int(base_seed)
    if seed != base_seed or seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    streams = np.random.SeedSequence(seed).spawn(count)
    values: list[float] = []
    for stream in streams:
        value = float(statistic(np.random.default_rng(stream)))
        if not np.isfinite(value):
            raise ValueError("the Monte Carlo statistic returned a non-finite value")
        values.append(value)
    summary = summarize_monte_carlo(values, quantile_levels=quantile_levels)
    return MonteCarloResult(base_seed=seed, values=tuple(values), summary=summary)


@dataclass(frozen=True)
class EventRateSummary:
    repetitions: int
    events: int
    rate: float
    standard_error: float
    confidence: float
    wilson_lower: float
    wilson_upper: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def event_rate_summary(
    events: ArrayLike,
    *,
    confidence: float = 0.95,
) -> EventRateSummary:
    """Summarize a Monte Carlo rejection/event rate with a Wilson interval."""

    indicators = np.asarray(events)
    if indicators.ndim == 0:
        indicators = indicators.reshape(1)
    indicators = indicators.reshape(-1)
    if indicators.size < 1:
        raise ValueError("events cannot be empty")
    if not np.all((indicators == 0) | (indicators == 1)):
        raise ValueError("events must be Boolean or zero-one values")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    n = int(indicators.size)
    successes = int(np.sum(indicators))
    rate = successes / float(n)
    z = float(norm.ppf((1.0 + level) / 2.0))
    denominator = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denominator
    half_width = z * np.sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denominator
    return EventRateSummary(
        repetitions=n,
        events=successes,
        rate=float(rate),
        standard_error=float(np.sqrt(rate * (1.0 - rate) / n)),
        confidence=level,
        wilson_lower=max(0.0, float(center - half_width)),
        wilson_upper=min(1.0, float(center + half_width)),
    )


@dataclass(frozen=True)
class CoverageSummary:
    repetitions: int
    covered: int
    empirical_coverage: float
    nominal_coverage: float | None
    mc_confidence: float
    wilson_lower: float
    wilson_upper: float
    mean_interval_width: float
    median_interval_width: float

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def coverage_summary(
    lower_bounds: ArrayLike,
    upper_bounds: ArrayLike,
    truths: ArrayLike | float,
    *,
    nominal_coverage: float | None = None,
    mc_confidence: float = 0.95,
) -> CoverageSummary:
    """Report interval coverage and Monte Carlo uncertainty, inclusively."""

    lower = np.asarray(lower_bounds, dtype=float).reshape(-1)
    upper = np.asarray(upper_bounds, dtype=float).reshape(-1)
    if lower.size < 1 or upper.shape != lower.shape:
        raise ValueError("bounds must be nonempty vectors of equal length")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("bounds must be finite")
    if np.any(lower > upper):
        raise ValueError("every lower bound must not exceed its upper bound")
    truth = np.asarray(truths, dtype=float)
    try:
        truth = np.broadcast_to(truth, lower.shape)
    except ValueError as error:
        raise ValueError("truths cannot be broadcast to the interval count") from error
    if not np.all(np.isfinite(truth)):
        raise ValueError("truths must be finite")
    nominal = None if nominal_coverage is None else float(nominal_coverage)
    if nominal is not None and not 0.0 < nominal < 1.0:
        raise ValueError("nominal_coverage must lie strictly between zero and one")
    indicators = (lower <= truth) & (truth <= upper)
    rate = event_rate_summary(indicators, confidence=mc_confidence)
    widths = upper - lower
    return CoverageSummary(
        repetitions=rate.repetitions,
        covered=rate.events,
        empirical_coverage=rate.rate,
        nominal_coverage=nominal,
        mc_confidence=rate.confidence,
        wilson_lower=rate.wilson_lower,
        wilson_upper=rate.wilson_upper,
        mean_interval_width=float(np.mean(widths)),
        median_interval_width=float(np.median(widths)),
    )
