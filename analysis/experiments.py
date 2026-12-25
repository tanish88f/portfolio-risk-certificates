"""The simulation studies of the paper. Each function returns arrays that are saved under results/.

coverage      coverage of nominal 95% intervals for one pair fixed in advance
comparison    six market cells, rules that decide on an optimiser's candidate
boundary      calibration pool of 4,000 markets for the loss map
horizon       the tests of Theorems 1 and 3 under Gaussian and Student t(5) returns
"""
from __future__ import annotations

import numpy as np

import certificates as cert
import markets as mk

MATERIALITY = 0.0149          # a reduction counts if it exceeds 1.49% of the benchmark variance
N_EVAL, N_FIT = 400, 50

COVERAGE_CELLS = ("i.i.d. Gaussian", "AR(0.90)", "GARCH", "t(3)")
COMPARISON_CELLS = [("iid gauss", [("ar", 0.0, "gauss")]),
                    ("AR(0.90) gauss", [("ar", 0.90, "gauss")]),
                    ("t(3) iid", [("ar", 0.0, "t3")]),
                    ("t(3) AR(0.90)", [("ar", 0.90, "t3")]),
                    ("GARCH", [("garch", 0.0, "gauss")]),
                    ("MIX all four", [("ar", 0.0, "gauss"), ("ar", 0.90, "gauss"),
                                      ("ar", 0.0, "t3"), ("garch", 0.0, "gauss")])]
COMPARISON_COLUMNS = ("gain", "bench_var", "certificate", "hclub", "robust_hclub", "naive",
                      "correlation", "sign")
POOLS, SPLITS = 20, 10
BOUNDARY_COLUMNS = ("gain", "certificate", "naive")


# ------------------------------------------------------------------ coverage
def _coverage_draw(name: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if name == "AR(0.90)":
        return mk.autoregressive(n, 0.90, "gauss", rng)
    if name == "GARCH":
        return mk.garch(n, rng, burn=1500)
    if name == "t(3)":
        z = rng.chisquare(3, size=(n, 1)) / 3
        return (rng.normal(size=(n, mk.P)) @ mk.CHOL.T) / np.sqrt(z) * np.sqrt(1.0 / 3.0)
    return rng.normal(size=(n, mk.P)) @ mk.CHOL.T


def coverage_truth(name: str) -> float:
    """v'Sv - w'Sw for the pair: benchmark = first asset, candidate = equal weights."""
    w, v = np.full(mk.P, 1.0 / mk.P), np.eye(mk.P)[0]
    cov = mk.CORR / (1 - 0.9**2) if name == "AR(0.90)" else mk.CORR
    return float(v @ cov @ v - w @ cov @ w)


def coverage(reps: int = 2000, n: int = 400) -> dict[str, tuple[float, float]]:
    """Share of replications in which the kernel and the bootstrap interval contain the truth."""
    w, v = np.full(mk.P, 1.0 / mk.P), np.eye(mk.P)[0]
    out = {}
    for name in COVERAGE_CELLS:
        truth = coverage_truth(name)
        hit_kernel = hit_boot = 0
        for r in range(reps):
            x = _coverage_draw(name, n, np.random.default_rng(20260823 + 5000 + r))
            k = cert.kernel(x, w, v)
            b = cert.block_bootstrap(x, w, v, n_boot=400, seed=r)
            hit_kernel += k.lower <= truth <= k.upper
            hit_boot += b.lower <= truth <= b.upper
        out[name] = (hit_kernel / reps, hit_boot / reps)
    return out


# ------------------------------------------------------------------ decisions on an optimiser's candidate
def _market(kind, phi, tail, unequal, seed, n_eval=N_EVAL):
    """Fit a candidate on 50 observations; return it with the next n_eval observations and the truth."""
    rng = np.random.default_rng(seed)
    raw = mk.draw(kind, phi, tail, n_eval + N_FIT, rng)
    if unequal:
        raw = raw @ mk.SCALE
    w = mk.long_only_min_variance(raw[:N_FIT], shrink=0.3)
    if w is None:
        return None
    v = np.full(mk.P, 1.0 / mk.P)
    cov = mk.population_cov(kind, phi, unequal)
    return raw[N_FIT:], w, v, float(v @ cov @ v - w @ cov @ w), float(v @ cov @ v)


def comparison_pool(label: str, spec, pool: int, size: int = 420) -> np.ndarray:
    rows = []
    for i in range(size):
        kind, phi, tail = spec[i % len(spec)]
        seed = 20260825 + mk.stable_seed(label, pool, kind, phi, tail, i) % 1_000_000
        m = _market(kind, phi, tail, i % 2 == 0, seed)
        if m is None:
            continue
        x, w, v, gain, bench_var = m
        c = x - x.mean(axis=0, keepdims=True)
        a, b = c @ v, c @ w
        u, d = a + b, a - b
        rows.append((gain, bench_var,
                     cert.block_bootstrap(x, w, v, n_boot=200, seed=seed % 10_000).lower,
                     cert.hclub(x, w, v).lower,
                     cert.robust_hclub(x, w, v, n_boot=120, seed=seed % 10_000).lower,
                     cert.hclub(x, w, v).estimate,
                     float(np.corrcoef(u, d)[0, 1]),                  # Pitman-Morgan statistic
                     float(np.mean(np.abs(a) > np.abs(b)) - 0.5)))    # sign count
    return np.asarray(rows)


def boundary_pool(size: int = 4000, p: int = 30) -> np.ndarray:
    """Markets with no, weak or strong common factor; short fit and evaluation samples."""
    root = 20260822 + 23_000_000
    v = np.full(p, 1.0 / p)
    rows = []
    for r in range(size):
        rng = np.random.default_rng(root + r)
        strength = float(rng.choice([0.0, 0.0, 0.002, 0.005, 0.010, 0.020, 0.040]))
        n_fit = int(rng.choice([35, 50, 80]))
        n_eval = int(rng.choice([60, 120, 250]))
        idio = rng.uniform(0.02, 0.10, size=p)
        if strength == 0.0:
            sigma = np.diag(idio)
        else:
            beta = rng.normal(1.0, 0.35, size=p) * np.sqrt(strength)
            sigma = np.outer(beta, beta) + np.diag(idio)
        chol = np.linalg.cholesky(sigma)
        x_fit = rng.normal(size=(n_fit, p)) @ chol.T
        x_eval = rng.normal(size=(n_eval, p)) @ chol.T
        w = mk.long_only_min_variance(x_fit, shrink=0.3)
        c = cert.block_bootstrap(x_eval, w, v, n_boot=200, seed=r)
        rows.append((float(v @ sigma @ v - w @ sigma @ w), c.lower, c.estimate))
    return np.asarray(rows)


# ------------------------------------------------------------------ storage
def generate_comparison(pools: int = POOLS) -> dict[str, list[np.ndarray]]:
    return {label: [comparison_pool(label, spec, p) for p in range(pools)] for label, spec in COMPARISON_CELLS}


def save_pools(path, pools: dict[str, list[np.ndarray]], columns) -> None:
    """One single-precision array per cell (rows are markets, pool after pool) and the pool sizes."""
    arrays = {"columns": np.array(columns)}
    for label, both in pools.items():
        arrays[label] = np.concatenate(both).astype(np.float32)
        arrays[f"{label} pool sizes"] = np.array([len(a) for a in both])
    np.savez_compressed(path, **arrays)


def load_pools(path, labels) -> dict[str, list[np.ndarray]]:
    with np.load(path) as z:
        return {label: np.split(z[label].astype(np.float64), np.cumsum(z[f"{label} pool sizes"])[:-1])
                for label in labels}


def save_table(path, a: np.ndarray, columns) -> None:
    lines = [",".join(columns)] + [",".join(format(float(v), ".17g") for v in row) for row in a]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def load_table(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)


# ------------------------------------------------------------------ certification horizon
HORIZON_NS = (100, 200, 427, 700, 1000, 1400)


def horizon_simulation(reduction: float = 0.1, r: float = 0.9, ns=HORIZON_NS, reps: int = 10_000,
                       delta: float = 0.05, seed: int = 5) -> dict:
    """Acceptance rates of the correlation test, the studentised paired mean and the sign count,
    for Gaussian and Student t(5) returns, under the claim and at the boundary G = 0."""
    from scipy.stats import t as student

    from horizon import sign_threshold

    out = {}
    for dist, df in (("gauss", None), ("t5", 5)):
        for case, red in (("claim", reduction), ("boundary", 0.0)):
            sw = np.sqrt(1.0 - red)
            chol = np.linalg.cholesky(np.array([[1.0, r * sw], [r * sw, sw**2]]))
            for n in ns:
                rng = np.random.default_rng([seed, df or 0, case == "boundary", n])
                hits = np.zeros(3)
                done = 0
                while done < reps:
                    m = min(2000, reps - done)
                    y = rng.standard_normal((m, n, 2)) @ chol.T
                    if df:
                        y *= np.sqrt((df - 2) / df) / np.sqrt(rng.chisquare(df, size=(m, n, 1)) / df)
                    u, v = y[..., 0] + y[..., 1], y[..., 0] - y[..., 1]
                    sign = np.sum(u * v > 0, axis=1) >= sign_threshold(n, delta)
                    u = u - u.mean(axis=1, keepdims=True)
                    v = v - v.mean(axis=1, keepdims=True)
                    s = u * v
                    rcor = s.sum(axis=1) / np.sqrt((u * u).sum(axis=1) * (v * v).sum(axis=1))
                    test = rcor * np.sqrt((n - 2) / (1 - rcor**2)) > student.ppf(1 - delta, n - 2)
                    stud = s.mean(axis=1) / (s.std(axis=1, ddof=1) / np.sqrt(n)) > student.ppf(1 - delta, n - 1)
                    hits += [test.sum(), stud.sum(), sign.sum()]
                    done += m
                share = hits / reps
                out.setdefault(dist, {}).setdefault(case, {})[str(n)] = {
                    "test": float(share[0]), "studentised": float(share[1]), "sign": float(share[2])}
    return out
