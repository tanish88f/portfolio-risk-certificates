"""Turn 7 -- tasks 1-3 on one harness.

  T1  SWEEP: re-run Turn 5's G3 cells on ABSOLUTE cost with the fixed-seed
      paired design, since the ratio metric is unstable near zero cost.
  T2  DECOMPOSE: persistence and tail weight are confounded in AR(0.90) and
      t(3).  A 2x2 -- {Gaussian, t3} innovations x {phi=0, phi=0.90} -- separates
      pure persistence from pure tails from both together.
  T3  GARCH: Turn 5 showed ~21 effective observations and 79.7% coverage.  Does
      that coverage failure actually harm the DECISION, and is abstention the
      right response?  Compares cert / naive / always-fallback / abstain-on-low-m.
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


RNG = 20260825
P = 6
PI0, KAPPA = 0.50, 20.0
G_MIN_FRAC = 0.0149
POOLS, SPLITS, PER_CELL = 2, 12, 640

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)
SCALE = np.diag([1.0] + [0.55] * (P - 1))


def innovations(n, kind, rng):
    """Unit-variance innovations with covariance CORR."""
    z = rng.normal(size=(n, P)) @ CHOL.T
    if kind == "gauss":
        return z
    df = 3
    g = rng.chisquare(df, size=(n, 1)) / df
    return z / np.sqrt(g) * np.sqrt((df - 2) / df)


def gen_ar(n, phi, tail, rng):
    e = innovations(n, tail, rng)
    if phi == 0.0:
        return e
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X


def gen_garch(n, rng, a=0.08, b=0.90, burn=1000):
    T = n + burn; w = 1.0 - a - b
    e = innovations(T, "gauss", rng)
    s2 = np.empty(T); X = np.empty((T, P)); s2[0] = 1.0; X[0] = e[0]
    for i in range(1, T):
        s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
        X[i] = np.sqrt(s2[i]) * e[i]
    return X[burn:]


def pop_cov(kind, phi, real):
    base = CORR / (1.0 - phi**2) if kind == "ar" else CORR
    return SCALE @ base @ SCALE if real else base


def one_origin(kind, phi, tail, n_eval, real, seed):
    rng = np.random.default_rng(seed)
    raw = gen_garch(n_eval + 50, rng) if kind == "garch" else gen_ar(n_eval + 50, phi, tail, rng)
    if real:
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
    S = pop_cov(kind, phi, real)
    c = robust_paired_gain_certificate(
        x_eval, cand, bench, n_bootstrap=200, random_state=seed % 10_000,
        weights_data_independent=True, dependence_policy_validated=True)
    return (float(bench @ S @ bench - cand @ S @ cand), float(c.lower_gain),
            float(c.gain_estimate), float(c.effective_observations),
            float(bench @ S @ bench))


def build_pool(spec, tag, pool_id):
    rows = []
    for i in range(PER_CELL):
        kind, phi, tail, n_eval = spec[i % len(spec)]
        seed = RNG + _stable_seed(tag, pool_id, kind, phi, tail, n_eval, i) % 1_000_000
        o = one_origin(kind, phi, tail, n_eval, i % 2 == 0, seed)
        if o:
            rows.append(o)
    return np.asarray(rows)


def cost_of(acc, good):
    fp = float(np.sum(acc & ~good)); tn = float(np.sum(~acc & ~good))
    tp = float(np.sum(acc & good));  fn = float(np.sum(~acc & good))
    return (PI0 * (fp / max(1.0, fp + tn)) * KAPPA
            + (1 - PI0) * (1 - tp / max(1.0, tp + fn)))


def costs_for_split(a, split_seed, m_floor=None):
    gain, lcb, pt, me, bv = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    good = gain > G_MIN_FRAC * bv
    rs = np.random.default_rng(split_seed)
    idx = rs.permutation(len(a)); cal, ev = idx[: len(a) // 2], idx[len(a) // 2:]
    g_grid = np.quantile(lcb, np.linspace(0.0, 0.98, 45))
    gA = min(g_grid, key=lambda g: cost_of(lcb[cal] > g, good[cal]))
    gD = min(g_grid, key=lambda g: cost_of(pt[cal] > g, good[cal]))
    out = {
        "cert": cost_of(lcb[ev] > gA, good[ev]),
        "naive": cost_of(pt[ev] > gD, good[ev]),
        "always_fallback": cost_of(np.zeros(len(ev), bool), good[ev]),
        "always_accept": cost_of(np.ones(len(ev), bool), good[ev]),
    }
    if m_floor is not None:
        m_grid = np.unique(np.quantile(me, np.linspace(0.0, 0.9, 20)).astype(int))
        pB = min(((m, g) for m in m_grid for g in g_grid),
                 key=lambda t: cost_of((me[cal] >= t[0]) & (lcb[cal] > t[1]), good[cal]))
        out["abstain"] = cost_of((me[ev] >= pB[0]) & (lcb[ev] > pB[1]), good[ev])
        out["_abstain_rate"] = float(np.mean(me[ev] < pB[0]))
    out["_tpr_cert"] = float(np.mean((lcb[ev] > gA)[good[ev]])) if good[ev].any() else 0.0
    out["_meff"] = float(np.median(me))
    return out


def run(title, cells, with_abstain=False):
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)
    keys = ["cert", "naive", "always_fallback", "always_accept"] + (["abstain"] if with_abstain else [])
    hdr = "".join(f"{k:>17}" for k in keys)
    print(f"  {'cell':>26} {'med m_eff':>10} {'TPR':>6}" + hdr)
    results = {}
    for label, spec in cells:
        acc = {k: [] for k in keys}
        tprs, meffs, abst = [], [], []
        for p in range(POOLS):
            a = build_pool(spec, label, p)
            for s in range(SPLITS):
                c = costs_for_split(a, RNG + 707 + 131 * p + s,
                                    m_floor=True if with_abstain else None)
                for k in keys:
                    acc[k].append(c[k])
                tprs.append(c["_tpr_cert"]); meffs.append(c["_meff"])
                if with_abstain:
                    abst.append(c["_abstain_rate"])
        results[label] = {k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))))
                          for k, v in acc.items()}
        cells_str = "".join(f"{results[label][k][0]:>10.4f}+/-{results[label][k][1]:<5.3f}"
                            for k in keys)
        print(f"  {label:>26} {np.mean(meffs):>10.0f} {np.mean(tprs):>6.3f}" + cells_str)
        if with_abstain:
            results[label]["_abstain_rate"] = float(np.mean(abst))
    return results


def paired_note(res, label, a, b):
    ma, sa = res[label][a]; mb, sb = res[label][b]
    return f"{a} - {b} = {ma - mb:+.4f}"


def main() -> int:
    N = 400
    # ---------------- T1: sweep Turn 5's G3 cells on absolute cost ------------
    t1 = run("T1 SWEEP: Turn 5 G3 cells, ABSOLUTE cost, paired fixed-seed design", [
        ("iid", [("ar", 0.0, "gauss", N)]),
        ("AR(0.90)", [("ar", 0.90, "gauss", N)]),
        ("GARCH", [("garch", 0.0, "gauss", N)]),
        ("t(3)", [("ar", 0.0, "t3", N)]),
    ])
    print("\n  Turn 5 G3 reported: iid -2500%, AR +70.6%, GARCH -45.5%, t(3) +61.3%")
    print("  Absolute differences (naive - cert; positive = certificate better):")
    for lab in ("iid", "AR(0.90)", "GARCH", "t(3)"):
        d = t1[lab]["naive"][0] - t1[lab]["cert"][0]
        print(f"    {lab:>10} {d:+.4f}")

    # ---------------- T2: deconfound persistence from tails -------------------
    t2 = run("T2 DECOMPOSE: persistence x tail weight (2x2)", [
        ("gauss, phi=0  (neither)", [("ar", 0.0, "gauss", N)]),
        ("gauss, phi=0.90 (persist)", [("ar", 0.90, "gauss", N)]),
        ("t3, phi=0  (tails only)", [("ar", 0.0, "t3", N)]),
        ("t3, phi=0.90 (both)", [("ar", 0.90, "t3", N)]),
    ])
    print("\n  Absolute advantage (naive - cert):")
    base = None
    for lab in ("gauss, phi=0  (neither)", "gauss, phi=0.90 (persist)",
                "t3, phi=0  (tails only)", "t3, phi=0.90 (both)"):
        d = t2[lab]["naive"][0] - t2[lab]["cert"][0]
        if base is None:
            base = d
        print(f"    {lab:>28} {d:+.4f}")
    dn = t2["gauss, phi=0  (neither)"]["naive"][0] - t2["gauss, phi=0  (neither)"]["cert"][0]
    dp = t2["gauss, phi=0.90 (persist)"]["naive"][0] - t2["gauss, phi=0.90 (persist)"]["cert"][0]
    dt = t2["t3, phi=0  (tails only)"]["naive"][0] - t2["t3, phi=0  (tails only)"]["cert"][0]
    db = t2["t3, phi=0.90 (both)"]["naive"][0] - t2["t3, phi=0.90 (both)"]["cert"][0]
    print(f"\n    main effect of PERSISTENCE  = {dp - dn:+.4f}")
    print(f"    main effect of TAILS        = {dt - dn:+.4f}")
    print(f"    interaction                 = {db - dp - dt + dn:+.4f}")

    # ---------------- T3: GARCH -- is abstention the right response? ----------
    t3 = run("T3 GARCH: does the coverage failure harm the DECISION?", [
        ("GARCH", [("garch", 0.0, "gauss", N)]),
        ("AR(0.90) reference", [("ar", 0.90, "gauss", N)]),
    ], with_abstain=True)
    print()
    for lab in ("GARCH", "AR(0.90) reference"):
        r = t3[lab]
        print(f"  {lab}:  abstain rate {r['_abstain_rate']:.1%}")
        print(f"    cert {r['cert'][0]:.4f}   naive {r['naive'][0]:.4f}   "
              f"abstain-rule {r['abstain'][0]:.4f}   always-fallback "
              f"{r['always_fallback'][0]:.4f}   always-accept {r['always_accept'][0]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
