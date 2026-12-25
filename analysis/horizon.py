"""Exact quantities behind the certification theorems.

rho            correlation of the sum and difference portfolio returns, (v+w)'Y and (v-w)'Y
test_power     power of the correlation (Pitman-Morgan) test, Theorem 1
bound_power    largest power of any rule of size delta at the nearest false claim, Theorem 2
sign_power     power of the sign count, Theorem 3
selection_*    coverage after picking the lowest-variance asset
regime_*       expected day counts and the sign change of Theorem 5 for a two-state chain
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, optimize, stats

Z95 = 1.959964


def rho(reduction: float, r: float) -> float:
    """Sum-difference correlation when the candidate variance is (1 - reduction) times the
    benchmark variance and the two portfolio returns have correlation r."""
    sv2, sw2 = 1.0, 1.0 - reduction
    g = sv2 - sw2
    return float(g / np.sqrt(g**2 + 4 * sv2 * sw2 * (1 - r**2)))


def test_power(n: int, rh: float, delta: float = 0.05) -> float:
    """E over W ~ chi2(n-1) of P(noncentral t(n-2, rh sqrt(W/(1-rh^2))) > t critical value)."""
    crit = stats.t.ppf(1 - delta, n - 2)
    lo, hi = stats.chi2.ppf([1e-12, 1 - 1e-12], n - 1)

    def f(w):
        return stats.nct.sf(crit, n - 2, rh * np.sqrt(w / (1 - rh**2))) * stats.chi2.pdf(w, n - 1)

    return float(integrate.quad(f, lo, hi, limit=200)[0])


test_power.__test__ = False          # not a pytest test


def _chi2_difference_sf(x: float, l1: float, l2: float, n: int) -> float:
    """P(l1*A - l2*C > x) for independent A, C ~ chi2(n)."""
    lo, hi = stats.chi2.ppf([1e-13, 1 - 1e-13], n)

    def f(c):
        return stats.chi2.sf((x + l2 * c) / l1, n) * stats.chi2.pdf(c, n)

    return float(integrate.quad(f, lo, hi, limit=300)[0])


@lru_cache(maxsize=None)
def _null_quantile(n: int, delta: float) -> float:
    return float(optimize.brentq(lambda x: _chi2_difference_sf(x, 1.0, 1.0, n) - delta,
                                 0.0, 20.0 * np.sqrt(n) + 40.0, xtol=1e-11))


def bound_power(n: int, rh: float, delta: float = 0.05) -> float:
    q = _null_quantile(n, delta)
    return _chi2_difference_sf((1 - rh**2) * q, 1 + rh, 1 - rh, n)


def sign_threshold(n: int, delta: float = 0.05) -> int:
    """Smallest k with P(Bin(n, 1/2) >= k) <= delta."""
    k = int(stats.binom.isf(delta, n, 0.5))
    while stats.binom.sf(k - 1, n, 0.5) > delta:
        k += 1
    while k > 0 and stats.binom.sf(k - 2, n, 0.5) <= delta:
        k -= 1
    return k


def sign_power(n: int, rh: float, delta: float = 0.05) -> float:
    return float(stats.binom.sf(sign_threshold(n, delta) - 1, n, 0.5 + np.arcsin(rh) / np.pi))


def first_order_days(rh: float, delta: float = 0.05, power: float = 0.8) -> float:
    return float((stats.norm.ppf(1 - delta) + stats.norm.ppf(power)) ** 2 / rh**2)


def days_needed(power_of_n, target: float = 0.8, start: int = 4) -> int:
    """Smallest n with power_of_n(n) >= target, for a power that increases with n."""
    lo, hi = start, start
    while power_of_n(hi) < target:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power_of_n(mid) >= target else (mid, hi)
    return hi


def sign_days_needed(rh: float, delta: float = 0.05, target: float = 0.8) -> int:
    """Smallest n from which on the sign count keeps power >= target (its power is a sawtooth)."""
    guess = first_order_days(rh, delta, target) * np.pi**2 / 4
    ns = np.arange(max(4, int(0.6 * guess) - 40), int(1.4 * guess) + 80)
    ks = np.array([sign_threshold(int(n), delta) for n in ns])
    pw = stats.binom.sf(ks - 1, ns, 0.5 + np.arcsin(rh) / np.pi)
    below = np.nonzero(pw < target)[0]
    return int(ns[below[-1] + 1])


def kl_days_bound(rh: float, delta: float = 0.05, power: float = 0.8) -> float:
    """Closed-form necessary number of observations, Theorem 2(a)."""
    kl = delta * np.log(delta / power) + (1 - delta) * np.log((1 - delta) / (1 - power))
    return float(2 * kl / -np.log(1 - rh**2))


def heavy_tail_level(kappa: float, delta: float = 0.05) -> float:
    """Limiting size of the Gaussian correlation test for elliptical returns with kurtosis kappa."""
    return float(stats.norm.sf(stats.norm.ppf(1 - delta) / np.sqrt(1 + kappa)))


# ------------------------------------------------------------------ selection
def selection_exact_interval(p: int) -> float:
    """Coverage of the exact chi-square 95% interval of the lowest of p equal-variance assets."""
    return 0.975**p - 0.025**p


def relative_se_draws(n: int, size: int, seed: int = 1) -> np.ndarray:
    """K = (standard error)/(estimate) of the normal interval; independent of the estimate."""
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, size, 100_000):
        x = rng.standard_normal((min(100_000, size - start), n))
        x -= x.mean(axis=1, keepdims=True)
        s = x * x
        out.append(s.std(axis=1, ddof=1) / np.sqrt(n) / s.mean(axis=1))
    return np.concatenate(out)


def selection_normal_interval(n: int, ps, k: np.ndarray) -> np.ndarray:
    """E[S(n/(1+zK))^p - S(n/(1-zK))^p], S the chi2(n-1) survival function."""
    lower = stats.chi2.sf(n / (1 + Z95 * k), n - 1)
    upper = np.where(Z95 * k < 1, stats.chi2.sf(n / np.maximum(1 - Z95 * k, 1e-12), n - 1), 0.0)
    return np.array([np.mean(lower**p - upper**p) for p in ps])


def selection_simulation(reps: int = 20_000, n: int = 80, p: int = 40, seed: int = 20261222):
    """Plain simulation of the same experiment: variances, standard errors and the first sample."""
    rng = np.random.default_rng(seed)
    var, se = np.empty((reps, p)), np.empty((reps, p))
    for r in range(reps):
        x = rng.standard_normal((n, p))
        x -= x.mean(axis=0)
        s = x**2
        var[r], se[r] = s.mean(axis=0), s.std(axis=0, ddof=1) / np.sqrt(n)
    return var, se


# ------------------------------------------------------------------ regime
def regime_counts(h: int = 21, leave: float = 1 / 60, ret: float = 1 / 8) -> tuple[float, float]:
    """Expected numbers of transition days and later out-of-regime days in the next h days,
    entering on a day inside the regime. States: inside, transition day, later outside day."""
    step = np.array([[1 - leave, leave, 0.0], [0.0, 0.0, 1.0], [ret, 0.0, 1 - ret]])
    law, nu, mu = np.array([1.0, 0.0, 0.0]), 0.0, 0.0
    for _ in range(h):
        law = law @ step
        nu += law[1]
        mu += law[2]
    return float(nu), float(mu)


def regime_variance(w, u, cov_in, cov_out, gamma: float, h: int, nu: float, mu: float) -> float:
    """Equation (stay): h w'Sc w + nu gamma (u'w)^2 + mu w'(Sc' - Sc) w."""
    return float(h * w @ cov_in @ w + nu * gamma * (u @ w) ** 2 + mu * w @ (cov_out - cov_in) @ w)


def regime_example():
    """p = 4, h = 21, equal weights, shock along the first asset, calmer successor I/4."""
    w, u = np.full(4, 0.25), np.eye(4)[0]
    nu, mu = regime_counts()
    cov_in, cov_out = np.eye(4), 0.25 * np.eye(4)
    gamma_star = mu * w @ (cov_in - cov_out) @ w / (nu * (u @ w) ** 2)
    return {"nu": nu, "mu": mu, "gamma_star": float(gamma_star)}


def overlap_share(h: int) -> float:
    """Independent terms per overlapping h-day window: 3h/(2h^2+1)."""
    return 3 * h / (2 * h**2 + 1)
