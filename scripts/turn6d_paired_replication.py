"""PROPER comparison of the charge rules, with paired replication.

Turn 6 compared policies on ONE calibration/evaluation split and reported
differences of +-3%.  The deterministic re-run flipped both signs:

    step abstention vs constant     -2.82%  ->  +0.43%
    uncertainty-scaled vs constant  +2.59%  ->  -6.59%

So those differences are noise.  This script estimates them properly: several
independently built pools, many random cal/ev splits within each, and PAIRED
differences (each policy against the constant charge on the SAME split), which
removes the dominant shared variance.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p6tpt import robust_paired_gain_certificate


def _stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000


RNG = 20260824
P = 6
PI0, KAPPA = 0.50, 20.0
G_MIN_FRAC = 0.0149
N_POOLS, N_SPLITS = 3, 20

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE = np.diag([1.0] + [0.55] * (P - 1))


def ar_path(n, phi, rng, scaled):
    e = rng.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X @ SCALE if scaled else X


def build_pool(pool_id, per_cell=150):
    rows = []
    for phi in (0.0, 0.5, 0.8, 0.95):
        for n_eval in (150, 400, 900):
            base = CORR / (1.0 - phi**2)
            for real in (False, True):
                S = SCALE @ base @ SCALE if real else base
                for i in range(per_cell):
                    seed = RNG + _stable_seed("pool", pool_id, phi, n_eval, real, i) % 1_000_000
                    rng = np.random.default_rng(seed)
                    raw = ar_path(n_eval + 50, phi, rng, real)
                    x_fit, x_eval = raw[:50], raw[50:]
                    smp = np.cov(x_fit, rowvar=False)
                    bl = 0.7 * smp + 0.3 * np.diag(np.diag(smp))
                    cand = np.linalg.solve(bl, np.ones(P))
                    cand = np.maximum(cand / cand.sum(), 0.0)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    bench = np.full(P, 1.0 / P)
                    c = robust_paired_gain_certificate(
                        x_eval, cand, bench, n_bootstrap=200,
                        random_state=seed % 10_000, weights_data_independent=True,
                        dependence_policy_validated=True)
                    rows.append((float(bench @ S @ bench - cand @ S @ cand),
                                 float(c.lower_gain), float(c.gain_estimate),
                                 float(c.effective_observations), float(bench @ S @ bench)))
    return np.asarray(rows)


def cost_of(acc, good):
    fp = float(np.sum(acc & ~good)); tn = float(np.sum(~acc & ~good))
    tp = float(np.sum(acc & good));  fn = float(np.sum(~acc & good))
    return PI0 * (fp / max(1.0, fp + tn)) * KAPPA + (1 - PI0) * (1 - tp / max(1.0, tp + fn))


def one_split(a, split_seed):
    gain, lcb, pt, me, bv = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    good = gain > G_MIN_FRAC * bv
    rs = np.random.default_rng(split_seed)
    idx = rs.permutation(len(a)); cal, ev = idx[: len(a) // 2], idx[len(a) // 2:]
    g_grid = np.quantile(lcb, np.linspace(0.0, 0.98, 50))
    m_grid = np.unique(np.quantile(me, np.linspace(0.0, 0.9, 20)).astype(int))
    c_grid = np.linspace(0.0, 4.0, 50)

    gA = min(g_grid, key=lambda g: cost_of(lcb[cal] > g, good[cal]))
    pB = min(((m, g) for m in m_grid for g in g_grid),
             key=lambda t: cost_of((me[cal] >= t[0]) & (lcb[cal] > t[1]), good[cal]))
    cC = min(c_grid, key=lambda c: cost_of(
        lcb[cal] > c / np.sqrt(np.maximum(me[cal], 1.0)), good[cal]))
    gD = min(g_grid, key=lambda g: cost_of(pt[cal] > g, good[cal]))

    return dict(
        A=cost_of(lcb[ev] > gA, good[ev]),
        B=cost_of((me[ev] >= pB[0]) & (lcb[ev] > pB[1]), good[ev]),
        C=cost_of(lcb[ev] > cC / np.sqrt(np.maximum(me[ev], 1.0)), good[ev]),
        D=cost_of(pt[ev] > gD, good[ev]))


def main() -> int:
    recs = []
    for p in range(N_POOLS):
        a = build_pool(p)
        for s in range(N_SPLITS):
            recs.append(one_split(a, RNG + 4000 + 97 * p + s))
        print(f"  pool {p + 1}/{N_POOLS} done ({len(a)} origins)")

    labels = {"A": "constant charge", "B": "step abstention",
              "C": "uncertainty-scaled", "D": "naive point rule"}
    print("\n" + "=" * 78)
    print(f"PAIRED REPLICATION  {N_POOLS} pools x {N_SPLITS} splits = {len(recs)} estimates")
    print("=" * 78)
    print(f"  {'policy':>20} {'mean EVAL cost':>16} {'sd':>8}")
    for k in "ABCD":
        v = np.array([r[k] for r in recs])
        print(f"  {labels[k]:>20} {v.mean():>16.4f} {v.std(ddof=1):>8.4f}")

    print(f"\n  PAIRED difference vs the constant charge (negative = better)")
    print(f"  {'policy':>20} {'mean diff':>11} {'+/- SE':>9} {'t':>7} {'p':>9} {'verdict':>14}")
    base = np.array([r["A"] for r in recs])
    for k in "BCD":
        d = np.array([r[k] for r in recs]) - base
        se = d.std(ddof=1) / np.sqrt(len(d))
        t = d.mean() / se if se > 0 else 0.0
        p = 2 * (1 - st.t.cdf(abs(t), len(d) - 1))
        verdict = ("BETTER" if d.mean() < 0 else "worse") if p < 0.05 else "indistinguishable"
        print(f"  {labels[k]:>20} {d.mean():>+11.4f} {se:>9.4f} {t:>7.2f} {p:>9.4f} "
              f"{verdict:>14}")

    print("\n  Turn 6 reported +-3% differences from ONE split and drew conclusions")
    print("  from them. Anything not significant here was noise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
