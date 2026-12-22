"""TURN 6: does ABSTENTION on thin evidence beat a constant materiality charge?

In pure cost terms abstaining and refusing both route to the fallback, so
abstention can only add value through one mechanism: it lets the materiality
charge VARY with evidence.  Screening out the weak-evidence origins should
permit a smaller charge on the rest, raising TPR without raising FPR.

Policies (all evaluated at the declared pi0 = 0.50, kappa = 20):
  A  constant charge          g_min = g0                        1 parameter
  B  step abstention          abstain if m_eff < m_min, else g0  2 parameters
  C  uncertainty-scaled       g_min = c / sqrt(m_eff)            1 parameter
  D  naive point rule         accept iff gain_hat > g0           1 parameter (control)

B has more parameters than A, so it would win in-sample by construction.  The
pool is therefore split into disjoint CALIBRATION and EVALUATION halves and every
policy is tuned on the former and scored on the latter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p6tpt import robust_paired_gain_certificate

def _stable_seed(*parts) -> int:
    """Deterministic across processes.

    Python randomises hash() for str/bytes per process (PYTHONHASHSEED), so
    seeds derived from hash() on tuples containing strings differ on every run.
    That silently made three benchmarks non-reproducible.
    """

    return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000


RNG = 20260824
P = 6
PI0, KAPPA = 0.50, 20.0
G_MIN_FRAC = 0.0149

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)


def ar_mv(n, phi, rng):
    e = rng.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X


def garch_mv(n, a, b, rng, burn=1200):
    T = n + burn; w = 1.0 - a - b
    e = rng.normal(size=(T, P)) @ CHOL.T
    s2 = np.empty(T); X = np.empty((T, P)); s2[0] = 1.0; X[0] = e[0]
    for i in range(1, T):
        s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
        X[i] = np.sqrt(s2[i]) * e[i]
    return X[burn:]


def t_mv(n, df, rng):
    g = rng.chisquare(df, size=(n, 1)) / df
    return (rng.normal(size=(n, P)) @ CHOL.T) / np.sqrt(g) * np.sqrt((df - 2) / df)


DGPS = {
    "iid":   lambda n, r: rng_normal(n, r),
    "AR":    lambda n, r: ar_mv(n, 0.90, r),
    "GARCH": lambda n, r: garch_mv(n, 0.08, 0.90, r),
    "t3":    lambda n, r: t_mv(n, 3, r),
}


def rng_normal(n, r):
    return r.normal(size=(n, P)) @ CHOL.T


_POP: dict[tuple[str, bool], np.ndarray] = {}


def population_cov(name, gen, real_flag):
    key = (name, real_flag)
    if key not in _POP:
        Xb = gen(80_000, np.random.default_rng(RNG + 4242 + int(real_flag)))
        if real_flag:
            Xb = Xb.copy(); Xb[:, 1:] *= 0.55
        _POP[key] = np.cov(Xb, rowvar=False)
    return _POP[key]


def build_pool(reps_per_cell=110):
    """Vary DGP and n so m_eff spans a wide range -- without that spread a
    conditional rule degenerates to a constant one."""
    rows = []
    for name, gen in DGPS.items():
        for n_eval in (150, 400, 900):
            for real_flag in (False, True):
                S = population_cov(name, gen, real_flag)
                for r in range(reps_per_cell):
                    seed = RNG + _stable_seed(name, n_eval, real_flag) % 90000 + r
                    rng = np.random.default_rng(seed)
                    n_fit = 50
                    raw = gen(n_eval + n_fit, rng)
                    if real_flag:
                        raw = raw.copy(); raw[:, 1:] *= 0.55
                    x_fit, x_eval = raw[:n_fit], raw[n_fit:]
                    sample = np.cov(x_fit, rowvar=False)
                    blended = 0.7 * sample + 0.3 * np.diag(np.diag(sample))
                    cand = np.linalg.solve(blended, np.ones(P))
                    cand = np.maximum(cand / cand.sum(), 0.0)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    bench = np.full(P, 1.0 / P)
                    cert = robust_paired_gain_certificate(
                        x_eval, cand, bench, n_bootstrap=300, random_state=r,
                        weights_data_independent=True, dependence_policy_validated=True)
                    rows.append((
                        float(bench @ S @ bench - cand @ S @ cand),   # true gain
                        float(cert.lower_gain),
                        float(cert.gain_estimate),
                        float(cert.effective_observations),
                        float(bench @ S @ bench),                      # bench var
                    ))
    a = np.asarray(rows)
    return dict(gain=a[:, 0], lcb=a[:, 1], point=a[:, 2], meff=a[:, 3], bvar=a[:, 4])


def cost_of(accept: np.ndarray, good: np.ndarray) -> float:
    fp = float(np.sum(accept & ~good)); tn = float(np.sum(~accept & ~good))
    tp = float(np.sum(accept & good));  fn = float(np.sum(~accept & good))
    fpr = fp / max(1.0, fp + tn); tpr = tp / max(1.0, tp + fn)
    return PI0 * fpr * KAPPA + (1 - PI0) * (1 - tpr), fpr, tpr


def main() -> int:
    pool = build_pool()
    n = pool["gain"].size
    good = pool["gain"] > G_MIN_FRAC * pool["bvar"]
    print("=" * 78)
    print("POOL")
    print("=" * 78)
    print(f"  {n} origins;  P(good) = {good.mean():.3f}")
    print(f"  m_eff  min {pool['meff'].min():.0f}  median {np.median(pool['meff']):.0f}  "
          f"max {pool['meff'].max():.0f}")
    qs = np.quantile(pool["meff"], [0.25, 0.5, 0.75])
    print(f"  m_eff quartiles: {qs[0]:.0f} / {qs[1]:.0f} / {qs[2]:.0f}")

    rs = np.random.default_rng(RNG + 7)
    idx = rs.permutation(n)
    cal, ev = idx[: n // 2], idx[n // 2 :]

    g_grid = np.quantile(pool["lcb"], np.linspace(0.0, 0.98, 60))
    m_grid = np.unique(np.quantile(pool["meff"], np.linspace(0.0, 0.9, 25)).astype(int))
    c_grid = np.linspace(0.0, 4.0, 60)

    def eval_policy(kind, params, sel):
        g = pool["gain"][sel]; lcb = pool["lcb"][sel]
        pt = pool["point"][sel]; me = pool["meff"][sel]; bv = pool["bvar"][sel]
        gd = g > G_MIN_FRAC * bv
        if kind == "A":
            acc = lcb > params[0]
        elif kind == "B":
            acc = (me >= params[0]) & (lcb > params[1])
        elif kind == "C":
            acc = lcb > params[0] / np.sqrt(np.maximum(me, 1.0))
        else:
            acc = pt > params[0]
        return cost_of(acc, gd)

    best = {}
    best["A"] = min(((eval_policy("A", (g,), cal)[0], (g,)) for g in g_grid))
    best["B"] = min(((eval_policy("B", (m, g), cal)[0], (m, g))
                     for m in m_grid for g in g_grid))
    best["C"] = min(((eval_policy("C", (c,), cal)[0], (c,)) for c in c_grid))
    best["D"] = min(((eval_policy("D", (g,), cal)[0], (g,)) for g in g_grid))

    print("\n" + "=" * 78)
    print("HELD-OUT EVALUATION  (tuned on calibration half, scored on the other)")
    print("=" * 78)
    labels = {"A": "constant charge", "B": "STEP ABSTENTION",
              "C": "uncertainty-scaled", "D": "naive point rule"}
    print(f"  {'policy':>20} {'params':>22} {'cal cost':>9} {'EVAL cost':>10} "
          f"{'FPR':>7} {'TPR':>7} {'abstain':>8}")
    results = {}
    for k in "ABCD":
        cc, params = best[k]
        ec, fpr, tpr = eval_policy(k, params, ev)
        if k == "B":
            ab = float(np.mean(pool["meff"][ev] < params[0]))
            ps = f"m_min={params[0]:.0f}, g0={params[1]:+.5f}"
        elif k == "C":
            ab = 0.0
            ps = f"c={params[0]:.3f}"
        else:
            ab = 0.0
            ps = f"g0={params[0]:+.5f}"
        results[k] = ec
        print(f"  {labels[k]:>20} {ps:>22} {cc:>9.4f} {ec:>10.4f} "
              f"{fpr:>7.3f} {tpr:>7.3f} {ab:>7.1%}")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    gain_vs_a = (results["A"] - results["B"]) / results["A"]
    gain_vs_d = (results["D"] - results["B"]) / results["D"]
    print(f"  abstention vs constant charge : {gain_vs_a:+.2%}")
    print(f"  abstention vs naive point rule: {gain_vs_d:+.2%}")
    print(f"  uncertainty-scaled vs constant: "
          f"{(results['A'] - results['C']) / results['A']:+.2%}")
    print()
    print(f"  --> abstention beats a constant charge OUT OF SAMPLE: "
          f"{'YES' if results['B'] < results['A'] else 'NO'}")
    print("  If NO, the second parameter is not buying anything and abstention")
    print("  should be retained for GOVERNANCE disclosure only, not as a cost lever.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
