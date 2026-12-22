import numpy as np
import pytest

from p6tpt.support import (
    causal_run_lengths,
    covariance_effective_ratio,
    gaussian_overlap_covariance_ratio,
    horizon_window_count,
    state_horizon_sample_blocks,
    state_horizon_samples,
    support_budget,
)


def test_run_clock_is_causal_and_right_censors_live_run() -> None:
    states = ["calm", "calm", "stress", "calm", "calm", "calm", "stress"]
    assert causal_run_lengths(states, "calm", as_of=4) == (2, 2)
    assert causal_run_lengths(states, "calm", as_of=5) == (2, 3)
    # The future stress label at index 6 cannot alter what was observable at 5.
    assert causal_run_lengths(states[:6], "calm") == (2, 3)


def test_combinatorial_count_matches_constructed_samples() -> None:
    states = [0, 0, 1, 0, 0, 0]
    observations = np.arange(12, dtype=float).reshape(6, 2)
    lengths = causal_run_lengths(states, 0)
    samples = state_horizon_samples(observations, states, 2, 0)
    assert lengths == (2, 3)
    assert horizon_window_count(lengths, 2) == 3
    assert samples.shape == (3, 2)
    np.testing.assert_allclose(samples[0], observations[0] + observations[1])
    np.testing.assert_allclose(samples[-1], observations[4] + observations[5])


def test_state_horizon_samples_do_not_cross_run_boundaries() -> None:
    states = ["a", "a", "b", "a"]
    observations = np.ones((4, 2))
    assert state_horizon_samples(observations, states, 3, "a").shape == (0, 2)


def test_state_horizon_blocks_preserve_episode_boundaries() -> None:
    states = ["a", "a", "a", "b", "a", "a"]
    blocks = state_horizon_sample_blocks(np.ones((6, 2)), states, 2, "a")
    assert tuple(block.shape[0] for block in blocks) == (2, 1)
    flat = np.vstack(blocks)
    segment_ids = np.concatenate([np.full(len(block), index) for index, block in enumerate(blocks)])
    estimate = covariance_effective_ratio(flat, max_lag=1, segment_ids=segment_ids)
    assert len(estimate.autocorrelations) == 1


def test_support_budget_is_the_intersection_not_a_rank_relabel() -> None:
    result = support_budget(
        ambient_dimension=100,
        run_lengths=(10, 8),
        horizon=5,
        dependence_ratio=0.5,
        alpha=0.8,
        spectral_rank=7,
    )
    assert result.raw_horizon_windows == 10
    assert result.effective_horizon_windows == 5.0
    assert result.sample_rank_cap == 4
    assert result.supported_rank == 4


def test_covariance_effective_ratio_is_bounded() -> None:
    rng = np.random.default_rng(4)
    samples = rng.normal(size=(200, 5))
    estimate = covariance_effective_ratio(samples, max_lag=8)
    assert 1.0 / len(samples) <= estimate.rho <= 1.0
    assert estimate.inflation_factor >= 1.0
    assert len(estimate.autocorrelations) == 8


def test_exact_gaussian_overlap_ratio_respects_run_boundaries() -> None:
    fragmented = gaussian_overlap_covariance_ratio((5, 5), horizon=3)
    merged = gaussian_overlap_covariance_ratio((10,), horizon=3)
    assert fragmented.rho > merged.rho
    assert fragmented.method == "iid-gaussian-overlap-exact"
    assert gaussian_overlap_covariance_ratio((10,), horizon=1).rho == 1.0


def test_invalid_horizon_rejected() -> None:
    with pytest.raises(ValueError):
        horizon_window_count((4, 5), 0)
