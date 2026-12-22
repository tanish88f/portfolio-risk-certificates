"""Turn 6b and 6c re-run with PAIRED REPLICATION and deterministic seeds.

Both originally drew verdicts from a SINGLE calibration/evaluation split, and
both used process-randomised seeds.  Turn 6d showed that regime resolves effects
of a few percent purely by noise, and reversed Turn 6 when re-measured properly.

This runs 6b's cells and 6c's ladders through one harness:
  * deterministic seeds (zlib.crc32);
  * POOLS x SPLITS estimates per cell, advantage computed within each split;
  * mean +/- SE reported for every cell, so cells can actually be compared;
  * population covariance computed ANALYTICALLY for every generator, so the
    ground-truth label carries no simulation noise at all.

Analytic unconditional covariances (all verified below):
    iid           CORR
    AR(phi)       CORR / (1 - phi^2)
    GARCH         CORR            (E[s2] = w/(1-a-b) = 1 by construction)
    t(df) scaled  CORR            (E[1/g] * (df-2)/df = 1)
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
POOLS, SPLITS = 2, 12
PER_CELL = 640

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE = np.diag([1.0] + [0.55] * (P - 1))


def gen_iid(n, param, rng):
    return rng.normal(size=(n, P)) @ CHOL.T


def gen_ar(n, phi, rng):
    e = rng.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X


def gen_garch(n, param, rng, a=0.08, b=0.90, burn=1000):
    T = n + burn; w = 1.0 - a - b
    e = rng.normal(size=(T, P)) @ CHOL.T
    s2 = np.empty(T); X = np.empty((T, P)); s2[0] = 1.0; X[0] = e[0]
    for i in range(1, T):
        s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
        X[i] = np.sqrt(s2[i]) * e[i]
    return X[burn:]


def gen_t(n, df, rng):
    g = rng.chisquare(df, size=(n, 1)) / df
    return (rng.normal(size=(n, P)) @ CHOL.T) / np.sqrt(g) * np.sqrt((df - 2) / df)


GENS = {"iid": gen_iid, "AR": gen_ar, "GARCH": gen_garch, "t": gen_t}


def population_cov(kind, param, real_flag):
    base = CORR / (1.0 - param**2) if kind == "AR" else CORR
    return SCALE @ base @ SCALE if real_flag else base


def one_origin(kind, param, n_eval, real_flag, seed):
    rng = np.random.default_rng(seed)
    raw = GENS[kind](n_eval + 50, param, rng)
    if real_flag:
        raw = raw @ SCALE
    x_fit, x_eval = raw[:50], raw[50:]
    smp = np.cov(x_fit, rowvar=False)
    bl = 0.7 * smp + 0.3 * np.diag(np.diag(smp))
    cand = np.linalg.solve(bl, np.ones(P))
    cand = np.maximum(cand / cand.sum(), 0.0)
    if cand.sum() <= 0:
        return None
    cand /= cand.sum()
    bench = np.full(P, 1.0 / P)
    S = population_cov(kind, param, real_flag)
    c = robust_paired_gain_certificate(
        x_eval, cand, bench, n_bootstrap=200, random_state=seed % 10_000,
        weights_data_independent=True, dependence_policy_validated=True)
    return (float(bench @ S @ bench - cand @ S @ cand), float(c.lower_gain),
            float(c.gain_estimate), float(c.effective_observations),
            float(bench @ S @ bench))


def build_pool(spec, tag, pool_id):
    """spec: list of (kind, param, n) sampled uniformly."""
    rows = []
    for i in range(PER_CELL):
        kind, param, n_eval = spec[i % len(spec)]
        seed = RNG + _stable_seed(tag, pool_id, kind, param, n_eval, i) % 1_000_000
        o = one_origin(kind, param, n_eval, i % 2 == 0, seed)
        if o:
            rows.append(o)
    return np.asarray(rows)


def cost_of(acc, good):
    fp = float(np.sum(acc & ~good)); tn = float(np.sum(~acc & ~good))
    tp = float(np.sum(acc & good));  fn = float(np.sum(~acc & good))
    return PI0 * (fp / max(1.0, fp + tn)) * KAPPA + (1 - PI0) * (1 - tp / max(1.0, tp + fn))


def advantage(a, split_seed):
    gain, lcb, pt, me, bv = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    good = gain > G_MIN_FRAC * bv
    rs = np.random.default_rng(split_seed)
    idx = rs.permutation(len(a)); cal, ev = idx[: len(a) // 2], idx[len(a) // 2:]
    g_grid = np.quantile(lcb, np.linspace(0.0, 0.98, 45))
    c_grid = np.linspace(0.0, 4.0, 45)
    gA = min(g_grid, key=lambda g: cost_of(lcb[cal] > g, good[cal]))
    cC = min(c_grid, key=lambda c: cost_of(
        lcb[cal] > c / np.sqrt(np.maximum(me[cal], 1.0)), good[cal]))
    gD = min(g_grid, key=lambda g: cost_of(pt[cal] > g, good[cal]))
    cost_A = cost_of(lcb[ev] > gA, good[ev])
    cost_C = cost_of(lcb[ev] > cC / np.sqrt(np.maximum(me[ev], 1.0)), good[ev])
    c_cert = min(cost_A, cost_C)
    c_naive = cost_of(pt[ev] > gD, good[ev])
    adv = (c_naive - c_cert) / c_naive if c_naive > 0 else 0.0
    return adv, c_cert, c_naive, float(np.std(np.log(np.maximum(me, 1.0))))


def run_cells(title, cells):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print(f"  {'cell':>30} {'sd(log m_eff)':>13} {'cert':>7} {'naive':>7} "
          f"{'advantage':>20}")
    out = []
    for label, spec in cells:
        advs, disps, cc, cn = [], [], [], []
        for p in range(POOLS):
            a = build_pool(spec, label, p)
            for s in range(SPLITS):
                ad, c1, c2, d = advantage(a, RNG + 9090 + 131 * p + s)
                advs.append(ad); disps.append(d); cc.append(c1); cn.append(c2)
        m = float(np.mean(advs)); se = float(np.std(advs, ddof=1) / np.sqrt(len(advs)))
        out.append((float(np.mean(disps)), m, se, label))
        print(f"  {label:>30} {np.mean(disps):>13.3f} {np.mean(cc):>7.4f} "
              f"{np.mean(cn):>7.4f} {m:>12.1%} +/- {se:>4.1%}")
    return out


def main() -> int:
    N = 400
    # ---------------- 6b: homogeneous vs mixed ----------------
    b_cells = [
        ("HOMOG iid", [("iid", 0.0, N)]),
        ("HOMOG AR(0.90)", [("AR", 0.90, N)]),
        ("HOMOG GARCH", [("GARCH", 0.0, N)]),
        ("HOMOG t(3)", [("t", 3, N)]),
        ("MIX iid+AR", [("iid", 0.0, N), ("AR", 0.90, N)]),
        ("MIX 4 DGPs", [("iid", 0.0, N), ("AR", 0.90, N), ("GARCH", 0.0, N), ("t", 3, N)]),
        ("MIX AR x 3n", [("AR", 0.90, 150), ("AR", 0.90, 400), ("AR", 0.90, 900)]),
        ("MIX 4 DGPs x 3n", [(k, p, nn) for k, p in
                             (("iid", 0.0), ("AR", 0.90), ("GARCH", 0.0), ("t", 3))
                             for nn in (150, 400, 900)]),
    ]
    b = run_cells("6b RE-RUN: homogeneous vs mixed, paired replication", b_cells)

    homo = [x for x in b if x[3].startswith("HOMOG")]
    mixed = [x for x in b if x[3].startswith("MIX")]
    hm = np.mean([x[1] for x in homo]); mm = np.mean([x[1] for x in mixed])
    print(f"\n  mean advantage  homogeneous {hm:+.1%}   mixed {mm:+.1%}")
    # is each homogeneous cell individually distinguishable from zero?
    print(f"  homogeneous cells individually vs 0:")
    for d, m, se, lab in homo:
        t = m / se if se > 0 else 0.0
        print(f"    {lab:>18} {m:>+7.1%} +/- {se:.1%}   t={t:>6.2f}  "
              f"{'significant' if abs(t) > 2.5 else 'n.s.'}")

    # ---------------- 6c: dose-response ladders ----------------
    phi_cells = [(f"phi 0.70+/-{d:.2f}",
                  [("AR", round(0.70 + q, 4), N) for q in
                   (np.linspace(-d, d, 7) if d > 0 else [0.0])])
                 for d in (0.00, 0.10, 0.20, 0.25, 0.29)]
    c1 = run_cells("6c LADDER 1: spread of AR(phi) at mean 0.70, n=400", phi_cells)

    n_cells = [("n exact 400", [("AR", 0.70, 400)]),
               ("n x/ 1.5", [("AR", 0.70, k) for k in (267, 400, 600)]),
               ("n x/ 2.5", [("AR", 0.70, k) for k in (160, 400, 1000)]),
               ("n x/ 4", [("AR", 0.70, k) for k in (100, 400, 1600)])]
    c2 = run_cells("6c LADDER 2: spread of n at phi=0.70", n_cells)

    print("\n" + "=" * 88)
    print("DOSE-RESPONSE with replication")
    print("=" * 88)
    for nm, pts in (("phi-spread", c1), ("n-spread", c2), ("pooled", c1 + c2)):
        d = [p[0] for p in pts]; a = [p[1] for p in pts]
        sp = st.spearmanr(d, a)
        print(f"  {nm:>12} n={len(pts):>2}  Spearman {sp.statistic:+.3f} (p={sp.pvalue:.4f})")
    print("\n  Turn 6c reported +0.571/p=0.18 then +0.857/p=0.014 on IDENTICAL designs.")
    print("  With replication, judge the ladders by whether rung SEs permit any")
    print("  ordering at all -- not by the correlation point estimate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
