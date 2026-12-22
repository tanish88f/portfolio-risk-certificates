"""TURN 5 BENCHMARK: the robust engine against its revised acceptance criteria.

From docs/LOSS_FUNCTION_SETTLEMENT.md the gates are decision-theoretic:
  1. FPR <= 0.01 at the declared g_min under AR(0.90), GARCH(.08,.90), t(3)
  2. TPR > 0.609
  3. beat the naive point rule at kappa=20 by more than 2.3%
  4. coverage is necessary but NOT sufficient

Declared and frozen: pi0 = 0.50, kappa = 20, g_min = +1.49% of benchmark variance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p6tpt import (fixed_weight_diversification_gain_certificate,
                   robust_paired_gain_certificate)

RNG = 20260823
P = 6
G_MIN_FRAC = 0.0149          # declared materiality charge, fraction of benchmark variance
KAPPA = 20.0                 # declared cost ratio
PI0 = 0.50                   # declared prior

CORR = np.eye(P) * 0.6 + np.ones((P, P)) * 0.4
CHOL = np.linalg.cholesky(CORR)


def iid_mv(n, rng, scale=1.0):
    return (rng.normal(size=(n, P)) @ CHOL.T) * scale


def ar_mv(n, phi, rng, scale=1.0):
    e = rng.normal(size=(n, P)) @ CHOL.T
    X = np.empty((n, P)); X[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        X[i] = phi * X[i - 1] + e[i]
    return X * scale


def garch_mv(n, a, b, rng, scale=1.0, burn=1500):
    T = n + burn; w = 1.0 - a - b
    e = rng.normal(size=(T, P)) @ CHOL.T
    s2 = np.empty(T); X = np.empty((T, P))
    s2[0] = 1.0; X[0] = e[0]
    for i in range(1, T):
        s2[i] = w + a * float(np.mean(X[i - 1] ** 2)) + b * s2[i - 1]
        X[i] = np.sqrt(s2[i]) * e[i]
    return X[burn:] * scale


def t_mv(n, df, rng, scale=1.0):
    g = rng.chisquare(df, size=(n, 1)) / df
    return (rng.normal(size=(n, P)) @ CHOL.T) / np.sqrt(g) * np.sqrt((df - 2) / df) * scale


DGPS = {
    "iid":            lambda n, r, s=1.0: iid_mv(n, r, s),
    "AR(0.90)":       lambda n, r, s=1.0: ar_mv(n, 0.90, r, s),
    "GARCH(.08,.90)": lambda n, r, s=1.0: garch_mv(n, 0.08, 0.90, r, s),
    "t(3)":           lambda n, r, s=1.0: t_mv(n, 3, r, s),
}

CAND = np.full(P, 1.0 / P)
BENCH = np.zeros(P); BENCH[0] = 1.0


_TRUTH_CACHE: dict[int, tuple[float, float]] = {}


def truth_for(gen, seed=RNG + 101):
    """Memoised -- the GARCH generator is a Python loop and was being rerun 16x."""
    key = id(gen)
    if key not in _TRUTH_CACHE:
        X = gen(120_000, np.random.default_rng(seed))
        c = X - X.mean(axis=0, keepdims=True)
        _TRUTH_CACHE[key] = (
            float(np.mean((c @ BENCH) ** 2 - (c @ CAND) ** 2)),
            float(np.mean((c @ BENCH) ** 2)),
        )
    return _TRUTH_CACHE[key]


def banner(t):
    print("\n" + "=" * 78); print(t); print("=" * 78)


def gate_coverage(n=400, reps=300):
    banner("GATE 4  coverage (necessary, not sufficient)")
    print(f"  n={n}, nominal 95%, {reps} reps\n")
    print(f"  {'DGP':>16} {'v0.2 HAC':>10} {'v0.3 boot':>11} {'v0.3 +tail-safe':>16}")
    out = {}
    for name, gen in DGPS.items():
        truth, _ = truth_for(gen)
        a = b = c = 0
        for r in range(reps):
            rng = np.random.default_rng(RNG + 5000 + r)
            X = gen(n, rng)
            h = fixed_weight_diversification_gain_certificate(
                X, CAND, BENCH, weights_data_independent=True,
                dependence_policy_validated=True, require_equal_budget=False)
            a += h.lower_gain <= truth <= h.upper_gain
            rb = robust_paired_gain_certificate(
                X, CAND, BENCH, require_equal_budget=False, n_bootstrap=400,
                random_state=r, weights_data_independent=True,
                dependence_policy_validated=True)
            b += rb.lower_gain <= truth <= rb.upper_gain
            rt = robust_paired_gain_certificate(
                X, CAND, BENCH, require_equal_budget=False, n_bootstrap=400,
                heavy_tail_safe=True, random_state=r,
                weights_data_independent=True, dependence_policy_validated=True)
            c += rt.lower_gain <= truth <= rt.upper_gain
        out[name] = (a / reps, b / reps, c / reps)
        print(f"  {name:>16} {a/reps:>9.1%} {b/reps:>10.1%} {c/reps:>15.1%}")
    return out


def gates_decision(n=400, n_fit=50, reps=300):
    """Decision gates with an OPTIMISER-SELECTED candidate.

    The first version of this function used a FIXED candidate (equal weight),
    which contains no optimiser's curse and therefore no false diversification
    to prevent.  Both rules scored FPR = 0 and the certificate could only lose
    on conservatism.  The candidate must be selected by overfitting a short fit
    fold -- that is the failure mode the tool exists for.
    """
    banner("GATES 1-3  decision-theoretic (optimiser-selected candidate)")
    print(f"  n_eval={n}, n_fit={n_fit}, {reps} reps, g_min = {G_MIN_FRAC:.2%} of bench var")
    print(f"  declared pi0={PI0}, kappa={KAPPA}\n")
    print(f"  {'DGP':>16} {'engine':>12} {'FPR':>7} {'TPR':>7} {'cost':>8} "
          f"{'naive':>8} {'advantage':>10}")
    summary = {}
    for name, gen in DGPS.items():
        _, bench_var = truth_for(gen)
        g_min = G_MIN_FRAC * bench_var
        # population covariance of each world, once
        sig = {}
        for real_flag in (False, True):
            Xb = gen(120_000, np.random.default_rng(RNG + 4242 + int(real_flag)))
            if real_flag:
                Xb = Xb.copy(); Xb[:, 1:] *= 0.55
            sig[real_flag] = np.cov(Xb, rowvar=False)

        for label, kw in (("v0.2 HAC", None), ("v0.3 boot", {})):
            fp = tp = fn = tn = 0
            nfp = ntp = nfn = ntn = 0
            for r in range(reps):
                rng = np.random.default_rng(RNG + 9000 + r)
                real = (r % 2 == 0)
                raw = gen(n + n_fit, rng)
                if real:
                    raw = raw.copy(); raw[:, 1:] *= 0.55
                x_fit, x_eval = raw[:n_fit], raw[n_fit:]
                # optimiser overfits the short fit fold -> the curse is present
                sample = np.cov(x_fit, rowvar=False)
                blended = 0.7 * sample + 0.3 * np.diag(np.diag(sample))
                cand = np.linalg.solve(blended, np.ones(P))
                cand = np.maximum(cand / cand.sum(), 0.0)
                if cand.sum() <= 0:
                    continue
                cand = cand / cand.sum()
                bench = np.full(P, 1.0 / P)
                S = sig[real]
                true_gain = float(bench @ S @ bench - cand @ S @ cand)
                good = true_gain > g_min

                if kw is None:
                    cert = fixed_weight_diversification_gain_certificate(
                        x_eval, cand, bench, weights_data_independent=True,
                        dependence_policy_validated=True,
                        minimum_required_gain=g_min)
                else:
                    cert = robust_paired_gain_certificate(
                        x_eval, cand, bench, n_bootstrap=400, random_state=r,
                        minimum_required_gain=g_min, weights_data_independent=True,
                        dependence_policy_validated=True, **kw)
                acc = cert.lower_gain > g_min
                accn = cert.gain_estimate > g_min
                fp += (acc and not good); tp += (acc and good)
                fn += ((not acc) and good); tn += ((not acc) and not good)
                nfp += (accn and not good); ntp += (accn and good)
                nfn += ((not accn) and good); ntn += ((not accn) and not good)

            fpr = fp / max(1, fp + tn); tpr = tp / max(1, tp + fn)
            nfpr = nfp / max(1, nfp + ntn); ntpr = ntp / max(1, ntp + nfn)
            cost = PI0 * fpr * KAPPA + (1 - PI0) * (1 - tpr)
            ncost = PI0 * nfpr * KAPPA + (1 - PI0) * (1 - ntpr)
            adv = (ncost - cost) / ncost if ncost > 0 else 0.0
            summary[(name, label)] = (fpr, tpr, cost, ncost, adv)
            print(f"  {name:>16} {label:>12} {fpr:>7.3f} {tpr:>7.3f} {cost:>8.3f} "
                  f"{ncost:>8.3f} {adv:>9.2%}")
    return summary


def main() -> int:
    cov = gate_coverage()
    dec = gates_decision()
    banner("VERDICT vs REVISED ACCEPTANCE CRITERIA")
    hostile = ["AR(0.90)", "GARCH(.08,.90)", "t(3)"]
    for label in ("v0.3 boot",):
        fprs = [dec[(d, label)][0] for d in hostile]
        tprs = [dec[(d, label)][1] for d in hostile]
        advs = [dec[(d, label)][4] for d in hostile]
        covs = [cov[d][1] for d in hostile]
        print(f"\n  {label}")
        print(f"    G1  FPR <= 0.01 in every hostile cell : "
              f"{'PASS' if max(fprs) <= 0.01 else 'FAIL'}  (worst {max(fprs):.3f})")
        print(f"    G2  TPR > 0.609                       : "
              f"{'PASS' if min(tprs) > 0.609 else 'FAIL'}  (worst {min(tprs):.3f})")
        print(f"    G3  beat naive by > 2.3%              : "
              f"{'PASS' if min(advs) > 0.023 else 'FAIL'}  (worst {min(advs):+.2%})")
        print(f"    G4  coverage >= 90%                   : "
              f"{'PASS' if min(covs) >= 0.90 else 'FAIL'}  (worst {min(covs):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
