import numpy as np

from p6tpt.spectral import estimate_spectral_support


def test_clear_factor_is_spectrally_identifiable() -> None:
    rng = np.random.default_rng(7)
    n, p = 800, 6
    loading = np.array([1.0, 0.8, 0.6, -0.5, 0.3, -0.2])
    factor = rng.normal(scale=3.0, size=(n, 1))
    samples = factor * loading + rng.normal(scale=np.sqrt(0.2), size=(n, p))
    result = estimate_spectral_support(
        samples,
        effective_sample_size=n,
        noise_variance=0.2,
        n_bootstrap=50,
    )
    assert result.identifiable_rank == 1
    assert result.basis.shape == (p, 1)


def test_insufficient_effective_sample_has_zero_rank() -> None:
    result = estimate_spectral_support(np.ones((5, 3)), effective_sample_size=1.0)
    assert result.identifiable_rank == 0
    assert result.basis.shape == (3, 0)


def test_segmented_bootstrap_accepts_explicit_run_ids() -> None:
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(80, 4))
    result = estimate_spectral_support(
        samples,
        effective_sample_size=60,
        noise_variance=0.2,
        n_bootstrap=4,
        block_length=5,
        segment_ids=np.repeat(np.arange(4), 20),
    )
    assert result.basis.shape[0] == 4


def test_mp_noise_scale_excludes_numerical_null_eigenvalues_when_p_exceeds_n() -> None:
    samples = np.random.default_rng(19).normal(size=(80, 160))
    result = estimate_spectral_support(
        samples,
        effective_sample_size=80,
        n_bootstrap=0,
        parallel_analysis_draws=0,
    )
    # An asymptotic edge is not a level-controlled test, but numerical nulls
    # must not corrupt the noise median and manufacture dozens of factors.
    assert result.rmt_signal_rank <= 3
    assert result.identifiable_rank == 0
    assert not result.is_certified
