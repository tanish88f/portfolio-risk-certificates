"""Simulated return generators. Every population covariance is known in closed form."""
from __future__ import annotations

import zlib

import numpy as np
from scipy.signal import lfilter

P = 6
CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4            # all pairwise correlations 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE = np.diag([1.0] + [0.55] * (P - 1))                  # one volatile asset, five quiet ones
GARCH_A, GARCH_B = 0.08, 0.90


def stable_seed(*parts) -> int:
    """A seed that depends only on the labels (crc32, the same in every process)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000


def innovations(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance innovations with correlation CORR; 'gauss' or Student t with 3 degrees of freedom."""
    z = rng.normal(size=(n, P)) @ CHOL.T
    if kind == "gauss":
        return z
    g = rng.chisquare(3, size=(n, 1)) / 3
    return z / np.sqrt(g) * np.sqrt(1.0 / 3.0)


def autoregressive(n: int, phi: float, tail: str, rng: np.random.Generator) -> np.ndarray:
    e = innovations(n, tail, rng)
    if phi == 0.0:
        return e
    e[0] = e[0] / np.sqrt(1 - phi**2)                          # stationary start
    return lfilter([1.0], [1.0, -phi], e, axis=0)


def garch(n: int, rng: np.random.Generator, burn: int = 1000) -> np.ndarray:
    """One GARCH(0.08, 0.90) variance shared by all assets, Gaussian innovations."""
    t = n + burn
    omega = 1.0 - GARCH_A - GARCH_B
    e = innovations(t, "gauss", rng)
    shock = np.mean(e**2, axis=1).tolist()      # mean(x_{t-1}^2) = s2_{t-1} * mean(e_{t-1}^2)
    s2 = [1.0] * t
    for i in range(1, t):
        s2[i] = omega + (GARCH_A * shock[i - 1] + GARCH_B) * s2[i - 1]
    x = np.sqrt(np.asarray(s2))[:, None] * e
    x[0] = e[0]
    return x[burn:]


def draw(kind: str, phi: float, tail: str, n: int, rng: np.random.Generator) -> np.ndarray:
    return garch(n, rng) if kind == "garch" else autoregressive(n, phi, tail, rng)


def population_cov(kind: str, phi: float, unequal: bool) -> np.ndarray:
    base = CORR / (1.0 - phi**2) if kind == "ar" else CORR
    return SCALE @ base @ SCALE if unequal else base


def long_only_min_variance(x_fit: np.ndarray, shrink: float) -> np.ndarray | None:
    """Minimum variance weights of the sample covariance shrunk to its diagonal, negatives cut off."""
    s = np.cov(x_fit, rowvar=False)
    s = (1 - shrink) * s + shrink * np.diag(np.diag(s))
    w = np.linalg.solve(s, np.ones(s.shape[0]))
    w = np.maximum(w / w.sum(), 0.0)
    return None if w.sum() <= 0 else w / w.sum()
