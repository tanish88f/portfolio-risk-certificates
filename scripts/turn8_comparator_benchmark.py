"""Task 4 evaluation: does P6's engine beat H-CLUB / Robust H-CLUB on DECISION
utility, or is the remaining contribution only the governance layer?

Absolute cost, declared pi0 = 0.50 and kappa = 20, paired across identical
calibration/evaluation splits so every rule sees the same data.

Rules compared
    P6            studentised block bootstrap on the paired score (this project)
    H-CLUB        sample covariance + HAC  (Fan, Liao & Shi 2015)
    Robust H-CLUB rank covariance + circular block bootstrap (Fan et al. 2016)
    naive         point estimate, tuned threshold (control)
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p6tpt import (hclub_gain_certificate, robust_hclub_gain_certificate,
                   robust_paired_gain_certificate)


def _stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000


RNG = 20260825
P = 6
PI0, KAPPA = 0.50, 20.0
G_MIN_FRAC = 0.0149
POOLS, SPLITS, PER_CELL = 2, 10, 420

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE = np.diag([1.0] + [0.55] * (P - 1))


def innovations(n, kind, rng):
    z = rng.normal(size=(n, P)) @ CHOL.T
    if kind == "gauss":
        return z
    g = rng.chisquare(3, size=(n, 1)) / 3
    return z / np.sqrt(g) * np.sqrt(1.0 / 3.0)


def gen(kind, phi, tail, n, rng):
    if kind == "garch":
        a, b, burn = 0.08, 0.90, 1000
        T = n + burn; w = 1.0 - a - b
        e = innovations(T, "gauss", rng)
        s2 = np.empty(T); X = np.empty((T, P)); s2[0] = 1.0; X[0] = e[0]
        for i in range(1, T):
            s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
            X[i] = np.sqrt(s2[i]) * e[i]
        return X[burn:]
    e = innovations(n, tail, rng)
    if phi == 0.0:
        return e
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X


def pop_cov(kind, phi, real):
    base = CORR / (1.0 - phi**2) if kind == "ar" else CORR
    return SCALE @ base @ SCALE if real else base


def build_pool(spec, tag, pool_id, n_eval=400):
    rows = []
    for i in range(PER_CELL):
        kind, phi, tail = spec[i % len(spec)]
        real = i % 2 == 0
        seed = RNG + _stable_seed(tag, pool_id, kind, phi, tail, i) % 1_000_000
        rng = np.random.default_rng(seed)
        raw = gen(kind, phi, tail, n_eval + 50, rng)
        if real:
            raw = raw @ SCALE
        x_fit, x_eval = raw[:50], raw[50:]
        smp = np.cov(x_fit, rowvar=False)
        bl = 0.7 * smp + 0.3 * np.diag(np.diag(smp))
        cand = np.linalg.solve(bl, np.ones(P))
        cand = np.maximum(cand / cand.sum(), 0.0)
        if cand.sum() <= 0:
            continue
        cand /= cand.sum()
        bench = np.full(P, 1.0 / P)
        S = pop_cov(kind, phi, real)

        p6 = robust_paired_gain_certificate(
            x_eval, cand, bench, n_bootstrap=200, random_state=seed % 10_000,
            weights_data_independent=True, dependence_policy_validated=True)
        hc = hclub_gain_certificate(x_eval, cand, bench)
        rh = robust_hclub_gain_certificate(
            x_eval, cand, bench, n_bootstrap=120, random_state=seed % 10_000)
        rows.append((float(bench @ S @ bench - cand @ S @ cand),
                     float(bench @ S @ bench),
                     p6.lower_gain, hc.lower_gain, rh.lower_gain,
                     hc.gain_estimate))
    return np.asarray(rows)


def cost_of(acc, good):
    fp = float(np.sum(acc & ~good)); tn = float(np.sum(~acc & ~good))
    tp = float(np.sum(acc & good));  fn = float(np.sum(~acc & good))
    return (PI0 * (fp / max(1.0, fp + tn)) * KAPPA
            + (1 - PI0) * (1 - tp / max(1.0, tp + fn)))


RULES = {"P6": 2, "H-CLUB": 3, "Robust H-CLUB": 4, "naive": 5}


def one_split(a, seed):
    good = a[:, 0] > G_MIN_FRAC * a[:, 1]
    rs = np.random.default_rng(seed)
    idx = rs.permutation(len(a)); cal, ev = idx[: len(a) // 2], idx[len(a) // 2:]
    out = {}
    for name, col in RULES.items():
        stat = a[:, col]
        grid = np.quantile(stat, np.linspace(0.0, 0.98, 45))
        g = min(grid, key=lambda t: cost_of(stat[cal] > t, good[cal]))
        out[name] = cost_of(stat[ev] > g, good[ev])
    return out


def main() -> int:
    cells = [
        ("iid gauss", [("ar", 0.0, "gauss")]),
        ("AR(0.90) gauss", [("ar", 0.90, "gauss")]),
        ("t(3) iid", [("ar", 0.0, "t3")]),
        ("GARCH", [("garch", 0.0, "gauss")]),
        ("MIX all four", [("ar", 0.0, "gauss"), ("ar", 0.90, "gauss"),
                          ("ar", 0.0, "t3"), ("garch", 0.0, "gauss")]),
    ]
    print("=" * 94)
    print("COMPARATOR BENCHMARK  absolute cost, pi0=0.50 kappa=20, paired splits")
    print("=" * 94)
    print(f"  {'cell':>16}" + "".join(f"{k:>18}" for k in RULES))
    store = {}
    for label, spec in cells:
        acc = {k: [] for k in RULES}
        for p in range(POOLS):
            a = build_pool(spec, label, p)
            for s in range(SPLITS):
                c = one_split(a, RNG + 313 + 71 * p + s)
                for k in RULES:
                    acc[k].append(c[k])
        store[label] = acc
        row = "".join(
            f"{np.mean(acc[k]):>11.4f}+/-{np.std(acc[k], ddof=1)/np.sqrt(len(acc[k])):<5.3f}"
            for k in RULES)
        print(f"  {label:>16}" + row)

    print("\n" + "=" * 94)
    print("PAIRED: P6 minus each comparator (negative = P6 better)")
    print("=" * 94)
    print(f"  {'cell':>16}" + "".join(f"{k:>26}" for k in ("H-CLUB", "Robust H-CLUB", "naive")))
    for label, acc in store.items():
        parts = ""
        for k in ("H-CLUB", "Robust H-CLUB", "naive"):
            d = np.array(acc["P6"]) - np.array(acc[k])
            se = d.std(ddof=1) / np.sqrt(len(d))
            t = d.mean() / se if se > 0 else 0.0
            p = 2 * (1 - st.t.cdf(abs(t), len(d) - 1))
            tag = "=" if p >= 0.05 else ("BETTER" if d.mean() < 0 else "worse")
            parts += f"{d.mean():>+11.4f} t={t:>6.1f} {tag:>6}"
        print(f"  {label:>16}" + parts)

    print("\n  If P6 is indistinguishable from H-CLUB / Robust H-CLUB, the remaining")
    print("  contribution is the GOVERNANCE layer, not the estimator.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
