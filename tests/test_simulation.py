"""Fast, repeatable mechanism tests for the adversarial simulation lab."""

from __future__ import annotations

import numpy as np
import pytest

from p6tpt.certificate import fixed_weight_variance_certificate
from p6tpt.simulation import (
    coverage_summary,
    event_rate_summary,
    false_diversification_metrics,
    minimum_variance_oracle,
    repeat_monte_carlo,
    run_fragmentation_metrics,
    simulate_anisotropic_ar,
    simulate_factor_spikes,
    simulate_iid_identity,
    simulate_semi_markov,
    variance_oracle_regret,
)
from p6tpt.spectral import estimate_spectral_support
from p6tpt.support import (
    covariance_effective_ratio,
    directional_covariance_effective_ratio,
)


def test_dgps_are_reproducible_and_expose_population_contracts() -> None:
    first = simulate_iid_identity(80, 5, random_state=301)
    second = simulate_iid_identity(80, 5, random_state=301)
    np.testing.assert_array_equal(first.returns, second.returns)
    np.testing.assert_array_equal(first.state_covariances[0], np.eye(5))
    assert first.signal_basis.shape == (5, 0)

    direction = np.ones(5) / np.sqrt(5.0)
    ar = simulate_anisotropic_ar(
        80,
        5,
        persistence=0.93,
        direction=direction,
        random_state=302,
    )
    np.testing.assert_allclose(ar.state_covariances[0], np.eye(5))
    np.testing.assert_allclose(ar.transition_operator, 0.93 * np.outer(direction, direction))
    # Population identity covariance means the persistent axis is not a true
    # cross-sectional factor, even when its finite sample looks spiked.
    assert ar.signal_basis.shape[1] == 0
    with pytest.raises(ValueError):
        ar.returns[0, 0] = 99.0


def _detect_any_supported_spike(panel: object, rng: np.random.Generator) -> float:
    result = estimate_spectral_support(
        panel.returns,
        effective_sample_size=panel.n_samples,
        noise_variance=1.0,
        max_rank=2,
        n_bootstrap=12,
        parallel_analysis_draws=24,
        parallel_alpha=0.05,
        block_length=8,
        stability_threshold=0.80,
        stability_quantile=0.10,
        random_state=rng,
        segment_ids=panel.run_ids,
    )
    return float(result.identifiable_rank > 0)


def test_spectral_screen_has_separated_monte_carlo_size_and_power() -> None:
    """Power must be demonstrated against both iid and persistent nulls."""

    repetitions = 16
    iid_result = repeat_monte_carlo(
        lambda rng: _detect_any_supported_spike(
            simulate_iid_identity(320, 8, random_state=rng), rng
        ),
        repetitions,
        base_seed=410,
    )
    persistent_result = repeat_monte_carlo(
        lambda rng: _detect_any_supported_spike(
            simulate_anisotropic_ar(
                320, 8, persistence=0.97, random_state=rng
            ),
            rng,
        ),
        repetitions,
        base_seed=410,
    )
    power_result = repeat_monte_carlo(
        lambda rng: _detect_any_supported_spike(
            simulate_factor_spikes(
                320,
                8,
                spike_variances=(12.0,),
                random_state=rng,
            ),
            rng,
        ),
        repetitions,
        base_seed=410,
    )

    iid_size = event_rate_summary(iid_result.values)
    persistent_size = event_rate_summary(persistent_result.values)
    power = event_rate_summary(power_result.values)
    # Compare Wilson intervals rather than treating an observed 0%/100% from a
    # small validation run as the true size or power.
    assert power.wilson_lower > iid_size.wilson_upper
    assert power.wilson_lower > persistent_size.wilson_upper


def test_anisotropic_persistence_deflates_directional_information_in_repetition() -> None:
    direction = np.eye(8)[:, :1]
    repetitions = 16

    iid = repeat_monte_carlo(
        lambda rng: directional_covariance_effective_ratio(
            simulate_iid_identity(700, 8, random_state=rng).returns,
            direction,
            max_lag=25,
        ).rho,
        repetitions,
        base_seed=111,
    )
    persistent = repeat_monte_carlo(
        lambda rng: directional_covariance_effective_ratio(
            simulate_anisotropic_ar(
                700, 8, persistence=0.97, random_state=rng
            ).returns,
            direction,
            max_lag=25,
        ).rho,
        repetitions,
        base_seed=111,
    )

    # Even the adverse tail ordering is separated: this is not a one-seed
    # comparison of estimated design effects.
    assert iid.summary.quantiles[0] > persistent.summary.quantiles[-1]

    dilution = repeat_monte_carlo(
        lambda rng: _frobenius_to_directional_ratio(
            simulate_anisotropic_ar(
                700, 8, persistence=0.97, random_state=rng
            ).returns,
            direction,
        ),
        repetitions,
        base_seed=111,
    )
    # A Frobenius average can dilute the single low-information direction by
    # more than an order of magnitude in this declared adversarial cell.
    assert dilution.summary.quantiles[1] > 5.0


def _frobenius_to_directional_ratio(
    samples: np.ndarray,
    direction: np.ndarray,
) -> float:
    average = covariance_effective_ratio(samples, max_lag=25).rho
    worst = directional_covariance_effective_ratio(
        samples, direction, max_lag=25
    ).rho
    return average / worst


def test_semi_markov_panel_has_causal_age_and_run_fragmentation() -> None:
    panel = simulate_semi_markov(600, 6, random_state=702)
    assert np.unique(panel.states).size == 2
    assert panel.run_ids[-1] >= 3
    assert panel.run_age[0] == 1
    for index in range(1, panel.n_samples):
        if panel.states[index] == panel.states[index - 1]:
            assert panel.run_age[index] == panel.run_age[index - 1] + 1
            assert panel.run_ids[index] == panel.run_ids[index - 1]
        else:
            assert panel.run_age[index] == 1
            assert panel.run_ids[index] == panel.run_ids[index - 1] + 1

    metric = run_fragmentation_metrics(panel.states, 10, state=0)
    assert metric.eligible_within_run_windows <= metric.pooled_state_windows
    assert metric.windows_lost_to_fragmentation >= 0
    assert 0.0 <= metric.retained_window_fraction <= 1.0


def test_equal_state_mass_does_not_imply_equal_horizon_support() -> None:
    contiguous = run_fragmentation_metrics(
        [0] * 12 + [1] * 12,
        5,
        state=0,
    )
    fragmented = run_fragmentation_metrics(
        ([0] * 3 + [1] * 3) * 4,
        5,
        state=0,
    )
    assert contiguous.state_observations == fragmented.state_observations == 12
    assert contiguous.eligible_within_run_windows == 8
    assert fragmented.eligible_within_run_windows == 0
    assert fragmented.windows_lost_to_fragmentation == 8


def test_population_oracle_regret_requires_a_common_risky_budget() -> None:
    covariance = np.diag([1.0, 4.0])
    oracle = minimum_variance_oracle(covariance)
    np.testing.assert_allclose(oracle.weights, [0.8, 0.2])
    assert oracle.variance == pytest.approx(0.8)

    regret = variance_oracle_regret([0.5, 0.5], covariance)
    assert regret.candidate_variance == pytest.approx(1.25)
    assert regret.absolute_regret == pytest.approx(0.45)
    assert regret.relative_regret == pytest.approx(0.5625)
    assert variance_oracle_regret(oracle.weights, covariance).relative_regret == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same budget"):
        variance_oracle_regret([0.25, 0.25], covariance)


def test_false_diversification_metric_detects_hidden_common_risk() -> None:
    weights = np.array([0.5, 0.5])
    reported = np.eye(2)
    population = np.array([[1.0, 0.9], [0.9, 1.0]])
    metrics = false_diversification_metrics(weights, reported, population)
    assert metrics.reported_variance == pytest.approx(0.5)
    assert metrics.population_variance == pytest.approx(0.95)
    assert metrics.risk_understatement_multiplier == pytest.approx(1.9)
    assert metrics.reported_diversification_number == pytest.approx(2.0)
    assert metrics.population_diversification_number == pytest.approx(2.0 / 1.9)
    assert metrics.false_diversification_multiplier == pytest.approx(1.9)
    assert metrics.false_diversification_fraction > 0.45


def test_fixed_query_certificate_reports_repeatable_coverage_not_one_interval() -> None:
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    truth = float(weights @ weights)
    streams = np.random.SeedSequence(882).spawn(200)
    lower: list[float] = []
    upper: list[float] = []
    for stream in streams:
        panel = simulate_iid_identity(
            400,
            4,
            random_state=np.random.default_rng(stream),
        )
        certificate = fixed_weight_variance_certificate(
            panel.returns,
            weights,
            confidence=0.95,
            max_lag=0,
            weights_data_independent=True,
        )
        assert certificate.selection_valid
        lower.append(certificate.lower_variance)
        upper.append(certificate.upper_variance)

    result = coverage_summary(
        lower,
        upper,
        truth,
        nominal_coverage=0.95,
    )
    # The Wilson interval acknowledges Monte Carlo error and should contain the
    # nominal level in this exact iid fixed-query calibration cell.
    assert result.wilson_lower <= 0.95 <= result.wilson_upper
    assert result.mean_interval_width > 0.0


def test_monte_carlo_seed_extension_preserves_existing_replicates() -> None:
    statistic = lambda rng: float(rng.standard_normal())
    short = repeat_monte_carlo(statistic, 8, base_seed=19)
    long = repeat_monte_carlo(statistic, 12, base_seed=19)
    assert long.values[:8] == short.values
    assert short.summary.standard_error > 0.0

