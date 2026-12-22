"""HETEROGENEITY-GRADED TEST of Turn 6's explanation.

Turn 6 claimed: the certificate's advantage over a naive point rule comes from
THRESHOLD ADAPTATION ACROSS HETEROGENEOUS EVIDENCE REGIMES, not from superior
discrimination within any one regime.

That predicts, falsifiably:
  (a) advantage -> ~0 on a HOMOGENEOUS pool, and
  (b) advantage grows with the dispersion of m_eff.

The discriminating control is a homogeneous pool of a HARD DGP (AR only, GARCH
only, t3 only).  If the advantage is large there too, the explanation is wrong:
it would be hardness, not heterogeneity, and the 63% is coming from somewhere
this project has not identified.

Pool size is held FIXED across cells so that mixed pools do not also get more
calibration data.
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
SUBPOOL = 720          # fixed evaluation pool size for every cell

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)


def iid_mv(n, r):
    return r.normal(size=(n, P)) @ CHOL.T


def ar_mv(n, r, phi=0.90):
    e = r.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X


def garch_mv(n, r, a=0.08, b=0.90, burn=1200):
    T = n + burn; w = 1.0 - a - b
    e = r.normal(size=(T, P)) @ CHOL.T
    s2 = np.empty(T); X = np.empty((T, P)); s2[0] = 1.0; X[0] = e[0]
    for i in range(1, T):
        s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
        X[i] = np.sqrt(s2[i]) * e[i]
    return X[burn:]


def t_mv(n, r, df=3):
    g = r.chisquare(df, size=(n, 1)) / df
    return (r.normal(size=(n, P)) @ CHOL.T) / np.sqrt(g) * np.sqrt((df - 2) / df)


DGPS = {"iid": iid_mv, "AR": ar_mv, "GARCH": garch_mv, "t3": t_mv}
NS = (150, 400, 900)

_POP: dict = {}


def population_cov(name, gen, real_flag):
    key = (name, real_flag)
    if key not in _POP:
        Xb = gen(60_000, np.random.default_rng(RNG + 4242 + int(real_flag)))
        if real_flag:
            Xb = Xb.copy(); Xb[:, 1:] *= 0.55
        _POP[key] = np.cov(Xb, rowvar=False)
    return _POP[key]


def build_full_pool(reps=200):
    rows = []
    for name, gen in DGPS.items():
        for n_eval in NS:
            for real_flag in (False, True):
                S = population_cov(name, gen, real_flag)
                for r in range(reps):
                    rng = np.random.default_rng(
                        RNG + (_stable_seed(name, n_eval, real_flag) % 90000) + r)
                    raw = gen(n_eval + 50, rng)
                    if real_flag:
                        raw = raw.copy(); raw[:, 1:] *= 0.55
                    x_fit, x_eval = raw[:50], raw[50:]
                    sample = np.cov(x_fit, rowvar=False)
                    blended = 0.7 * sample + 0.3 * np.diag(np.diag(sample))
                    cand = np.linalg.solve(blended, np.ones(P))
                    cand = np.maximum(cand / cand.sum(), 0.0)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    bench = np.full(P, 1.0 / P)
                    cert = robust_paired_gain_certificate(
                        x_eval, cand, bench, n_bootstrap=250, random_state=r,
                        weights_data_independent=True, dependence_policy_validated=True)
                    rows.append((name, n_eval,
                                 float(bench @ S @ bench - cand @ S @ cand),
                                 float(cert.lower_gain), float(cert.gain_estimate),
                                 float(cert.effective_observations),
                                 float(bench @ S @ bench)))
    return rows


def cost_of(accept, good):
    fp = float(np.sum(accept & ~good)); tn = float(np.sum(~accept & ~good))
    tp = float(np.sum(accept & good));  fn = float(np.sum(~accept & good))
    fpr = fp / max(1.0, fp + tn); tpr = tp / max(1.0, tp + fn)
    return PI0 * fpr * KAPPA + (1 - PI0) * (1 - tpr)


def score_cell(sub, rs):
    gain = np.array([r[2] for r in sub]); lcb = np.array([r[3] for r in sub])
    pt = np.array([r[4] for r in sub]);   me = np.array([r[5] for r in sub])
    bv = np.array([r[6] for r in sub])
    good = gain > G_MIN_FRAC * bv
    idx = rs.permutation(len(sub)); cal, ev = idx[: len(sub) // 2], idx[len(sub) // 2:]
    g_grid = np.quantile(lcb, np.linspace(0.0, 0.98, 50))
    c_grid = np.linspace(0.0, 4.0, 50)

    best_cert = min((cost_of(lcb[cal] > g, good[cal]), ("A", g)) for g in g_grid)
    best_scaled = min((cost_of(lcb[cal] > c / np.sqrt(np.maximum(me[cal], 1.0)),
                               good[cal]), ("C", c)) for c in c_grid)
    best_naive = min((cost_of(pt[cal] > g, good[cal]), ("D", g)) for g in g_grid)
    cert_kind, cert_par = min([best_cert, best_scaled])[1]

    if cert_kind == "A":
        acc = lcb[ev] > cert_par
    else:
        acc = lcb[ev] > cert_par / np.sqrt(np.maximum(me[ev], 1.0))
    c_cert = cost_of(acc, good[ev])
    c_naive = cost_of(pt[ev] > best_naive[1][1], good[ev])
    adv = (c_naive - c_cert) / c_naive if c_naive > 0 else 0.0
    return c_cert, c_naive, adv, float(np.std(np.log(np.maximum(me, 1.0))))


def main() -> int:
    rows = build_full_pool()
    print(f"full pool: {len(rows)} origins\n")
    rs = np.random.default_rng(RNG + 99)

    cells = []
    for name in DGPS:
        cells.append((f"HOMOGENEOUS  {name} @ n=400",
                      [r for r in rows if r[0] == name and r[1] == 400]))
    cells.append(("2 DGPs (iid+AR) @ n=400",
                  [r for r in rows if r[0] in ("iid", "AR") and r[1] == 400]))
    cells.append(("4 DGPs @ n=400",
                  [r for r in rows if r[1] == 400]))
    cells.append(("1 DGP (AR) x 3 n",
                  [r for r in rows if r[0] == "AR"]))
    cells.append(("MAXIMAL  4 DGPs x 3 n", list(rows)))

    print("=" * 82)
    print("ADVANTAGE vs HETEROGENEITY   (pool size fixed, tuned on cal half, scored on ev)")
    print("=" * 82)
    print(f"  {'cell':>28} {'sd(log m_eff)':>14} {'cert':>8} {'naive':>8} {'advantage':>11}")
    pts = []
    for label, sub in cells:
        if len(sub) < SUBPOOL:
            take = sub
        else:
            take = [sub[i] for i in rs.permutation(len(sub))[:SUBPOOL]]
        if len(take) < 200:
            print(f"  {label:>28} {'(too few)':>14}")
            continue
        c_cert, c_naive, adv, disp = score_cell(take, np.random.default_rng(RNG + 5))
        pts.append((disp, adv, label))
        print(f"  {label:>28} {disp:>14.3f} {c_cert:>8.4f} {c_naive:>8.4f} {adv:>10.1%}")

    print("\n" + "=" * 82)
    print("VERDICT")
    print("=" * 82)
    homo = [p for p in pts if p[2].startswith("HOMOGENEOUS")]
    hard_homo = [p for p in homo if not p[2].endswith("iid @ n=400")]
    mixed = [p for p in pts if not p[2].startswith("HOMOGENEOUS")]
    if homo and mixed:
        print(f"  mean advantage, homogeneous cells      : "
              f"{np.mean([p[1] for p in homo]):+.1%}")
        print(f"  mean advantage, homogeneous HARD only  : "
              f"{np.mean([p[1] for p in hard_homo]):+.1%}   <- the control")
        print(f"  mean advantage, mixed cells            : "
              f"{np.mean([p[1] for p in mixed]):+.1%}")
    if len(pts) >= 4:
        from scipy import stats as st
        rho = st.spearmanr([p[0] for p in pts], [p[1] for p in pts])
        print(f"\n  Spearman corr(sd(log m_eff), advantage) = {rho.statistic:+.3f} "
              f"(p={rho.pvalue:.3g})")
    print("\n  Turn 6's explanation predicts: homogeneous ~ 0, mixed large, corr > 0.")
    print("  If the HARD-homogeneous control shows a large advantage, the")
    print("  explanation is WRONG -- it is hardness, not heterogeneity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
