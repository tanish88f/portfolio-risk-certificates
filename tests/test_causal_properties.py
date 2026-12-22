from __future__ import annotations

import numpy as np

from p6tpt.support import (
    causal_run_lengths,
    horizon_window_count,
    state_horizon_samples,
)


def _brute_run_lengths(labels: list[int], target: int) -> tuple[int, ...]:
    lengths: list[int] = []
    active = 0
    for label in labels:
        if label == target:
            active += 1
        elif active:
            lengths.append(active)
            active = 0
    if active:
        lengths.append(active)
    return tuple(lengths)


def _brute_window_count(labels: list[int], target: int, horizon: int) -> int:
    return sum(
        all(label == target for label in labels[start : start + horizon])
        for start in range(max(0, len(labels) - horizon + 1))
    )


def test_randomized_run_clock_matches_brute_force_and_never_reads_future() -> None:
    rng = np.random.default_rng(20260719)
    for _ in range(3_000):
        length = int(rng.integers(1, 100))
        labels = rng.integers(0, 4, size=length).tolist()
        as_of = int(rng.integers(0, length))
        target = int(rng.integers(0, 4))
        observed = labels[: as_of + 1]
        expected_lengths = _brute_run_lengths(observed, target)
        actual_lengths = causal_run_lengths(labels, target, as_of=as_of)
        assert actual_lengths == expected_lengths
        horizon = int(rng.integers(1, 15))
        assert horizon_window_count(actual_lengths, horizon) == _brute_window_count(
            observed, target, horizon
        )

        mutated = labels.copy()
        if as_of + 1 < length:
            mutated[as_of + 1 :] = rng.integers(
                0, 4, size=length - as_of - 1
            ).tolist()
        assert causal_run_lengths(mutated, target, as_of=as_of) == actual_lengths


def test_horizon_sample_constructor_is_future_mutation_invariant() -> None:
    rng = np.random.default_rng(212)
    for _ in range(500):
        length, dimension = 40, 4
        observations = rng.normal(size=(length, dimension))
        states = rng.integers(0, 3, size=length).tolist()
        as_of = int(rng.integers(5, length - 1))
        horizon = int(rng.integers(1, 6))
        target = int(rng.integers(0, 3))
        reference = state_horizon_samples(
            observations,
            states,
            horizon,
            target,
            as_of=as_of,
        )
        altered_observations = observations.copy()
        altered_observations[as_of + 1 :] = rng.normal(
            scale=1e6, size=(length - as_of - 1, dimension)
        )
        altered_states = states.copy()
        altered_states[as_of + 1 :] = rng.integers(
            0, 3, size=length - as_of - 1
        ).tolist()
        altered = state_horizon_samples(
            altered_observations,
            altered_states,
            horizon,
            target,
            as_of=as_of,
        )
        np.testing.assert_array_equal(reference, altered)

