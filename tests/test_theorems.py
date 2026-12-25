"""Each statement of the paper against a direct numerical check on a generic example."""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import t as student

import certificates as cert
import horizon as hz


def generic():
    """Four correlated assets, a benchmark, a candidate and a covariance with no special structure."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(4, 4))
    sigma = a @ a.T + 0.5 * np.eye(4)
    v = np.full(4, 0.25)
    w = np.array([0.1, 0.5, 0.3, 0.1])
    if v @ sigma @ v < w @ sigma @ w:
        v, w = w, v
    return sigma, v, w


def pair(sigma, v, w):
    c = np.array([v + w, v - w]) @ sigma @ np.array([v + w, v - w]).T
    return c, c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])


def boundary_covariance(sigma, v, w):
    """Sigma_0 with Sigma_0^-1 = Sigma^-1 + t B, the nearest false claim."""
    c, rho = pair(sigma, v, w)
    t = 2 * rho / (np.sqrt(c[0, 0] * c[1, 1]) * (1 - rho**2))
    b = np.outer(v, v) - np.outer(w, w)
    return np.linalg.inv(np.linalg.inv(sigma) + t * b), b, c, rho


def test_claim_is_one_correlation():
    sigma, v, w = generic()
    c, rho = pair(sigma, v, w)
    gain = v @ sigma @ v - w @ sigma @ w
    sv2, sw2 = v @ sigma @ v, w @ sigma @ w
    r = v @ sigma @ w / np.sqrt(sv2 * sw2)
    assert np.isclose(c[0, 1], gain)
    assert np.isclose(rho, gain / np.sqrt(gain**2 + 4 * sv2 * sw2 * (1 - r**2)))
    assert np.isclose(hz.rho(0.1, 0.9) ** 2, 0.01 / (0.01 + 4 * 0.9 * 0.19))


def test_tilt_gives_a_boundary_matrix_with_the_stated_spectrum():
    sigma, v, w = generic()
    sigma0, b, c, rho = boundary_covariance(sigma, v, w)
    assert np.all(np.linalg.eigvalsh(sigma0) > 0)
    assert abs(np.trace(b @ sigma0)) < 1e-10
    scale = np.sqrt(c[0, 0] * c[1, 1])
    inv = np.linalg.inv(sigma)
    lam = eigh(b, inv, eigvals_only=True)              # eigenvalues of Sigma^(1/2) B Sigma^(1/2)
    assert np.allclose([lam[-1], lam[0]], [scale * (1 + rho) / 2, -scale * (1 - rho) / 2])
    lam0 = eigh(b, np.linalg.inv(sigma0), eigvals_only=True)
    assert np.allclose([lam0[-1], lam0[0]], [scale * (1 - rho**2) / 2, -scale * (1 - rho**2) / 2])
    m = np.linalg.solve(sigma, sigma0)                 # Kullback-Leibler divergence of the two laws
    kl = 0.5 * (np.trace(m) - 4 - np.log(np.linalg.det(m)))
    assert np.isclose(kl, -0.5 * np.log(1 - rho**2))


def acceptance(sigma, v, w, n, reps, seed, mean=1.0):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((reps, n, 4)) @ np.linalg.cholesky(sigma).T + mean
    u, d = y @ (v + w), y @ (v - w)
    u -= u.mean(axis=1, keepdims=True)
    d -= d.mean(axis=1, keepdims=True)
    r = (u * d).sum(axis=1) / np.sqrt((u * u).sum(axis=1) * (d * d).sum(axis=1))
    return np.mean(r * np.sqrt((n - 2) / (1 - r * r)) > student.ppf(0.95, n - 2))


def test_exact_level_at_a_false_claim_and_exact_power():
    sigma, v, w = generic()
    sigma0, _, _, rho = boundary_covariance(sigma, v, w)
    reps = 40_000
    assert abs(acceptance(sigma0, v, w, 8, reps, 1) - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps)
    n = 30
    power = hz.test_power(n, rho)
    assert abs(acceptance(sigma, v, w, n, reps, 2) - power) < 4 * np.sqrt(power * (1 - power) / reps) + 1e-3


def test_ceiling_is_above_the_exact_power_and_both_give_the_quoted_days():
    for n, r in ((20, 0.3), (200, 0.12), (1674, 0.0607)):
        assert hz.test_power(n, r) <= hz.bound_power(n, r) + 1e-9
    rho = hz.rho(0.1, 0.9)
    assert hz.days_needed(lambda n: hz.test_power(n, rho)) == 427
    assert hz.days_needed(lambda n: hz.bound_power(n, rho)) == 424
    assert hz.kl_days_bound(rho) <= 424


def test_sign_count_is_binomial_under_heavy_tails_and_random_volatility():
    sigma, v, w = generic()
    _, rho = pair(sigma, v, w)
    rng = np.random.default_rng(4)
    reps, n = 20_000, 25
    z = rng.standard_normal((reps, n, 4)) @ np.linalg.cholesky(sigma).T
    z /= np.sqrt(rng.chisquare(1.5, size=(reps, n, 1)))            # infinite variance
    z *= np.exp(2 * np.cumsum(rng.standard_normal((reps, n, 1)), axis=1) / np.sqrt(n))  # common volatility
    k = hz.sign_threshold(n)
    accept = np.mean(np.sum(np.abs(z @ v) > np.abs(z @ w), axis=1) >= k)
    power = hz.sign_power(n, rho)
    assert abs(accept - power) < 4 * np.sqrt(power * (1 - power) / reps)


def test_coverage_after_choosing_the_lowest():
    rng = np.random.default_rng(6)
    n, p, reps = 12, 5, 100_000
    x = rng.standard_normal((reps, n, p))
    v = x.var(axis=1).min(axis=1)
    from scipy.stats import chi2

    cover = np.mean((n * v / chi2.ppf(0.975, n - 1) <= 1) & (1 <= n * v / chi2.ppf(0.025, n - 1)))
    exact = hz.selection_exact_interval(p)
    assert abs(cover - exact) < 4 * np.sqrt(exact * (1 - exact) / reps)


def test_regime_sign_change():
    ex = hz.regime_example()
    w, u = np.full(4, 0.25), np.eye(4)[0]
    nu, mu = hz.regime_counts()
    args = (w, u, np.eye(4), 0.25 * np.eye(4))
    q = hz.regime_variance(*args, ex["gamma_star"], 21, nu, mu)
    assert np.isclose(q, 21 * w @ w)


def test_overlap_share():
    h = 21
    assert np.isclose(1 + 2 * sum((1 - l / h) ** 2 for l in range(1, h)), 1 / hz.overlap_share(h))


def test_interval_rules_share_the_point_estimate():
    sigma, v, w = generic()
    x = np.random.default_rng(8).standard_normal((200, 4)) @ np.linalg.cholesky(sigma).T
    s = cert.paired_scores(x, w, v)
    boot, kernel = cert.block_bootstrap(x, w, v, n_boot=200), cert.hclub(x, w, v)
    assert np.isclose(boot.estimate, s.mean()) and np.isclose(kernel.estimate, s.mean())
    assert boot.lower < boot.estimate < boot.upper
    assert kernel.lower < kernel.estimate < kernel.upper
