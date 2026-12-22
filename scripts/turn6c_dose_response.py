"""CONTROLLED DOSE-RESPONSE for the threshold-adaptation claim.

Turn 6b established a binary contrast (homogeneous -11.5% vs mixed +67.4%) but
its dose-response was p = 0.49 over eight ad-hoc cells with no error bars, and
the t(3) cell contaminated it with a SECOND mechanism (tail robustness).

This runs a clean ladder:
  * FINITE-VARIANCE DGPs only, so threshold adaptation is the only mechanism;
  * ONE knob -- the spread of AR(phi) around a FIXED mean phi, so average
    difficulty is held roughly constant while m_eff dispersion rises;
  * a REPLICATION ladder using spread of n instead of spread of phi;
  * 3 independent seeds per rung, so each point carries a standard error;
  * population covariance computed ANALYTICALLY (Var = CORR/(1-phi^2)), exact
    and instant, rather than simulated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import zlib

import numpy as np
from scipy import stats as st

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
PER_CELL = 600
SEEDS = 8

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE_REAL = np.diag([1.0] + [0.55] * (P - 1))


def ar_path(n, phi, rng, scale=None):
    e = rng.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X if scale is None else X @ scale


def population_cov(phi, real_flag):
    """Analytic: Var(AR(phi) with innovation cov CORR) = CORR / (1 - phi^2)."""
    base = CORR / (1.0 - phi**2)
    return SCALE_REAL @ base @ SCALE_REAL if real_flag else base


def one_origin(phi, n_eval, real_flag, seed):
    rng = np.random.default_rng(seed)
    scale = SCALE_REAL if real_flag else None
    raw = ar_path(n_eval + 50, phi, rng, scale)
    x_fit, x_eval = raw[:50], raw[50:]
    sample = np.cov(x_fit, rowvar=False)
    blended = 0.7 * sample + 0.3 * np.diag(np.diag(sample))
    cand = np.linalg.solve(blended, np.ones(P))
    cand = np.maximum(cand / cand.sum(), 0.0)
    if cand.sum() <= 0:
        return None
    cand /= cand.sum()
    bench = np.full(P, 1.0 / P)
    S = population_cov(phi, real_flag)
    cert = robust_paired_gain_certificate(
        x_eval, cand, bench, n_bootstrap=200, random_state=int(seed) % 10_000,
        weights_data_independent=True, dependence_policy_validated=True)
    return (float(bench @ S @ bench - cand @ S @ cand), float(cert.lower_gain),
            float(cert.gain_estimate), float(cert.effective_observations),
            float(bench @ S @ bench))


def cost_of(accept, good):
    fp = float(np.sum(accept & ~good)); tn = float(np.sum(~accept & ~good))
    tp = float(np.sum(accept & good));  fn = float(np.sum(~accept & good))
    fpr = fp / max(1.0, fp + tn); tpr = tp / max(1.0, tp + fn)
    return PI0 * fpr * KAPPA + (1 - PI0) * (1 - tpr)


def score(rows, split_seed):
    a = np.asarray(rows)
    gain, lcb, pt, me, bv = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    good = gain > G_MIN_FRAC * bv
    rs = np.random.default_rng(split_seed)
    idx = rs.permutation(len(a)); cal, ev = idx[: len(a) // 2], idx[len(a) // 2:]
    g_grid = np.quantile(lcb, np.linspace(0.0, 0.98, 50))
    c_grid = np.linspace(0.0, 4.0, 50)
    bA = min((cost_of(lcb[cal] > g, good[cal]), ("A", g)) for g in g_grid)
    bC = min((cost_of(lcb[cal] > c / np.sqrt(np.maximum(me[cal], 1.0)), good[cal]),
              ("C", c)) for c in c_grid)
    bD = min((cost_of(pt[cal] > g, good[cal]), g) for g in g_grid)
    kind, par = min([bA, bC])[1]
    acc = lcb[ev] > par if kind == "A" else lcb[ev] > par / np.sqrt(np.maximum(me[ev], 1.0))
    c_cert = cost_of(acc, good[ev])
    c_naive = cost_of(pt[ev] > bD[1], good[ev])
    adv = (c_naive - c_cert) / c_naive if c_naive > 0 else 0.0
    return adv, c_cert, c_naive, float(np.std(np.log(np.maximum(me, 1.0))))


def run_ladder(name, rungs, sampler):
    print("\n" + "=" * 84)
    print(f"LADDER: {name}")
    print("=" * 84)
    print(f"  {'rung':>22} {'sd(log m_eff)':>14} {'cert':>8} {'naive':>8} "
          f"{'advantage':>19}")
    pts = []
    for label, param in rungs:
        advs, disps, cc, cn = [], [], [], []
        for s in range(SEEDS):
            rows = []
            for i in range(PER_CELL):
                seed = RNG + _stable_seed(name, label, s) % 80000 + i
                phi, n_eval = sampler(param, np.random.default_rng(seed * 7 + 13))
                out = one_origin(phi, n_eval, i % 2 == 0, seed)
                if out:
                    rows.append(out)
            a, c1, c2, d = score(rows, RNG + 555 + s)
            advs.append(a); disps.append(d); cc.append(c1); cn.append(c2)
        m, se = float(np.mean(advs)), float(np.std(advs, ddof=1) / np.sqrt(SEEDS))
        pts.append((float(np.mean(disps)), m, se, label))
        print(f"  {label:>22} {np.mean(disps):>14.3f} {np.mean(cc):>8.4f} "
              f"{np.mean(cn):>8.4f} {m:>12.1%} +/- {se:>4.1%}")
    return pts


def phi_location_sweep():
    """DECISIVE CONFOUND CHECK: at ZERO dispersion, does the advantage depend on
    WHERE the regime sits rather than on how dispersed it is?

    Turn 6b's homogeneous AR cell used phi = 0.90 and found -19.8%.  The ladder's
    zero-dispersion rung used phi = 0.70 and found +22.2%.  If advantage varies
    strongly with phi at fixed (near-zero) dispersion, then dispersion is not the
    operative variable and the threshold-adaptation story is not identified.
    """
    print("\n" + "=" * 84)
    print("CONFOUND CHECK: advantage vs REGIME LOCATION at zero controlled dispersion")
    print("=" * 84)
    print(f"  {'phi':>6} {'sd(log m_eff)':>14} {'cert':>8} {'naive':>8} {'advantage':>19}")
    seeds = 12
    out = []
    for phi in (0.0, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95):
        advs, disps, cc, cn = [], [], [], []
        for s in range(seeds):
            rows = []
            for i in range(PER_CELL):
                seed = RNG + _stable_seed("loc", phi, s) % 80000 + i
                o = one_origin(phi, 400, i % 2 == 0, seed)
                if o:
                    rows.append(o)
            a, c1, c2, d = score(rows, RNG + 777 + s)
            advs.append(a); disps.append(d); cc.append(c1); cn.append(c2)
        m = float(np.mean(advs)); se = float(np.std(advs, ddof=1) / np.sqrt(seeds))
        out.append((phi, float(np.mean(disps)), m, se))
        print(f"  {phi:>6.2f} {np.mean(disps):>14.3f} {np.mean(cc):>8.4f} "
              f"{np.mean(cn):>8.4f} {m:>12.1%} +/- {se:>4.1%}")

    disp = [o[1] for o in out]; adv = [o[2] for o in out]; phis = [o[0] for o in out]
    print(f"\n  spread of ADVANTAGE across phi at fixed dispersion: "
          f"{min(adv):+.1%} to {max(adv):+.1%}  (range {max(adv)-min(adv):.1%})")
    print(f"  spread of sd(log m_eff) across these cells: "
          f"{min(disp):.3f} to {max(disp):.3f}")
    print(f"  Spearman(phi, advantage)        = {st.spearmanr(phis, adv).statistic:+.3f} "
          f"(p={st.spearmanr(phis, adv).pvalue:.4f})")
    print(f"  Spearman(dispersion, advantage) = {st.spearmanr(disp, adv).statistic:+.3f} "
          f"(p={st.spearmanr(disp, adv).pvalue:.4f})")
    print("\n  If advantage swings widely with phi while dispersion barely moves,")
    print("  REGIME LOCATION is the operative variable and the dispersion story fails.")


def main() -> int:
    # --- ladder 1: spread of phi at FIXED mean phi, fixed n -------------------
    phi_rungs = [(f"phi = 0.70 +/- {d:.2f}", d) for d in
                 (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.29)]

    def phi_sampler(d, rng):
        return (0.70 + (rng.uniform(-d, d) if d > 0 else 0.0), 400)

    pts1 = run_ladder("spread of AR(phi), mean phi = 0.70, n = 400",
                      phi_rungs, phi_sampler)

    # --- ladder 2 (replication): spread of n at fixed phi ---------------------
    n_rungs = [("n = 400 exactly", 1.0), ("n x/ 1.5", 1.5), ("n x/ 2.5", 2.5),
               ("n x/ 4", 4.0), ("n x/ 7", 7.0)]

    def n_sampler(spread, rng):
        if spread <= 1.0:
            return (0.70, 400)
        lo, hi = 400 / spread, 400 * spread
        return (0.70, int(np.exp(rng.uniform(np.log(lo), np.log(hi)))))

    pts2 = run_ladder("spread of n at fixed phi = 0.70", n_rungs, n_sampler)

    print("\n" + "=" * 84)
    print("DOSE-RESPONSE")
    print("=" * 84)
    for nm, pts in (("phi-spread", pts1), ("n-spread", pts2), ("pooled", pts1 + pts2)):
        d = [p[0] for p in pts]; a = [p[1] for p in pts]
        sp = st.spearmanr(d, a); pe = st.pearsonr(d, a)
        print(f"  {nm:>12}  n={len(pts):>2}  Spearman {sp.statistic:+.3f} "
              f"(p={sp.pvalue:.4f})   Pearson {pe.statistic:+.3f} (p={pe.pvalue:.4f})")
    print("\n  Turn 6b reported Spearman +0.286, p=0.49 over 8 contaminated cells.")
    print("  A clean gradation needs a positive, significant slope on BOTH ladders.")
    phi_location_sweep()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
