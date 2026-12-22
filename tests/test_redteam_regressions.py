"""Adversarial regressions for support-certification safety properties."""

from __future__ import annotations

import numpy as np
import pytest

import p6tpt.spectral as spectral_module
from p6tpt.audit import audit_portfolio
from p6tpt.resampling import (
    contiguous_segment_groups,
    segmented_circular_block_indices,
)
from p6tpt.support import directional_covariance_effective_ratio, support_budget


def test_segmented_bootstrap_preserves_short_run_observation_mass() -> None:
    """Variable run lengths must not make the bootstrap suppress short runs."""

    segment_ids = [0] + [1] * 100
    groups = contiguous_segment_groups(segment_ids, len(segment_ids))
    rng = np.random.default_rng(811)
    draws = 2_000
    short_run_rows = 0
    total_rows = draws * len(segment_ids)

    for _ in range(draws):
        indices = segmented_circular_block_indices(
            groups,
            len(segment_ids),
            block_length=10,
            rng=rng,
        )
        short_run_rows += int(np.sum(indices == 0))

    observed_mass = short_run_rows / total_rows
    target_mass = 1.0 / len(segment_ids)
    assert observed_mass == pytest.approx(target_mass, abs=0.002)


def test_worst_direction_covariance_ess_is_rotation_invariant() -> None:
    """A coordinate rotation cannot create covariance information."""

    rng = np.random.default_rng(123)
    n, p = 1_500, 12
    persistence = 0.98
    innovations = rng.normal(size=n)
    persistent = np.empty(n)
    persistent[0] = innovations[0]
    innovation_scale = np.sqrt(1.0 - persistence**2)
    for index in range(1, n):
        persistent[index] = (
            persistence * persistent[index - 1]
            + innovation_scale * innovations[index]
        )

    samples = rng.normal(size=(n, p))
    samples[:, 0] = persistent
    rotation, _ = np.linalg.qr(rng.normal(size=(p, p)))

    original = directional_covariance_effective_ratio(samples, max_lag=30)
    rotated = directional_covariance_effective_ratio(samples @ rotation, max_lag=30)

    assert rotated.rho == pytest.approx(original.rho, rel=0.05, abs=0.005)


def test_spectral_stability_rejects_one_unstable_principal_angle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mean projector overlap cannot certify a subspace with max angle 90 degrees."""

    ambient = 6
    reference_vectors = np.eye(ambient)
    bootstrap_vectors = np.eye(ambient)[:, [0, 1, 2, 3, 5, 4]]
    signal_values = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 0.0])
    null_values = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.0])
    calls = 0

    def fake_eigensystem(_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return signal_values, reference_vectors
        if calls <= 3:  # two shift-parallel null draws
            return null_values, reference_vectors
        return signal_values, bootstrap_vectors

    monkeypatch.setattr(
        spectral_module,
        "_descending_eigensystem",
        fake_eigensystem,
    )
    samples = np.random.default_rng(17).normal(size=(20, ambient))
    result = spectral_module.estimate_spectral_support(
        samples,
        effective_sample_size=20,
        noise_variance=0.0,
        max_rank=5,
        parallel_analysis_draws=2,
        n_bootstrap=2,
        block_length=1,
        stability_threshold=0.80,
        stability_quantile=0.10,
    )

    # The first four directions coincide, but the fifth principal angle is 90
    # degrees.  Its average squared-cosine score is exactly 4/5, which must not
    # pass an operator-norm/projector-stability certificate at 0.80.
    assert result.identifiable_rank == 4


def test_audit_rejects_forged_support_repair() -> None:
    """Arbitrary caller weights cannot be labelled support-constrained."""

    weights = np.array([0.0, 1.0])
    basis = np.array([[1.0], [0.0]])
    budget = support_budget(
        ambient_dimension=2,
        run_lengths=(20,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.5,
        spectral_rank=1,
    )

    with pytest.raises(ValueError, match="repaired|repair|exposure"):
        audit_portfolio(
            weights,
            basis,
            budget,
            exposure_limit=0.10,
            requested_rank=1,
            repaired_weights=weights.copy(),
        )
