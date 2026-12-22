"""LOSS-FUNCTION SETTLEMENT for Route 2.

Determines whether the paired-gain certificate is ever the cost-optimal policy,
and if so under which (prior, cost-ratio) pairs -- BEFORE any engine is built and
BEFORE any real data is touched.

Policies compared per decision:
    always-accept    take the optimizer's candidate every time
    always-fallback  take the predeclared fully-invested benchmark every time
    certificate      accept iff LCB(gain) > g_min

Notation
    pi0    = P(candidate has no true gain)               prior, declared
    kappa  = C_FP / C_FN                                 cost ratio, declared
    TPR(g) = P(certify | true gain > 0)
    FPR(g) = P(certify | true gain <= 0)

Expected cost per decision, normalised by C_FN:
    accept      = pi0 * kappa
    fallback    = (1 - pi0)
    certificate = pi0 * FPR * kappa + (1 - pi0) * (1 - TPR)

Run: PYTHONPATH=src python3 scripts/loss_function_settlement.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p6tpt import fixed_weight_diversification_gain_certificate

RNG_ROOT = 20260822
P = 30
POOL = 4000


def gmv(cov: np.ndarray, shrink: float = 0.3) -> np.ndarray:
    blended = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
    w = np.linalg.solve(blended, np.ones(P))
    w = np.maximum(w / w.sum(), 0.0)
    return w / w.sum()


def build_pool() -> dict[str, np.ndarray]:
    """Graded worlds: factor strength swept through zero, fit length varied.

    This produces true gains spanning negative to positive continuously, which
    is what a threshold analysis needs -- earlier probes used widely-separated
    worlds and trivially hit the oracle.
    """
    gains, lcbs, wvars, vvars = [], [], [], []
    for r in range(POOL):
        rng = np.random.default_rng(RNG_ROOT + 23_000_000 + r)
        strength = float(rng.choice([0.0, 0.0, 0.002, 0.005, 0.010, 0.020, 0.040]))
        n_fit = int(rng.choice([35, 50, 80]))
        n_eval = int(rng.choice([60, 120, 250]))

        idio = rng.uniform(0.02, 0.10, size=P)
        if strength == 0.0:
            sigma = np.diag(idio)
        else:
            beta = rng.normal(1.0, 0.35, size=P) * np.sqrt(strength)
            sigma = np.outer(beta, beta) + np.diag(idio)
        chol = np.linalg.cholesky(sigma)

        x_fit = rng.normal(size=(n_fit, P)) @ chol.T
        x_eval = rng.normal(size=(n_eval, P)) @ chol.T
        w = gmv(np.cov(x_fit, rowvar=False))
        v = np.full(P, 1.0 / P)

        cert = fixed_weight_diversification_gain_certificate(
            x_eval, w, v,
            weights_data_independent=True,
            dependence_policy_validated=True,
            contract_fingerprint="a" * 64,
        )
        gains.append(float(v @ sigma @ v - w @ sigma @ w))
        lcbs.append(float(cert.lower_gain))
        wvars.append(float(w @ sigma @ w))
        vvars.append(float(v @ sigma @ v))
    return {
        "gain": np.asarray(gains),
        "lcb": np.asarray(lcbs),
        "wvar": np.asarray(wvars),
        "vvar": np.asarray(vvars),
    }


def rates(pool: dict[str, np.ndarray], g_min: float) -> tuple[float, float]:
    certify = pool["lcb"] > g_min
    real = pool["gain"] > 0.0
    tpr = float(certify[real].mean()) if real.any() else 0.0
    fpr = float(certify[~real].mean()) if (~real).any() else 0.0
    return tpr, fpr


# ==========================================================================
# CONTROL: does the UNCERTAINTY CHARGE add anything over a naive point rule?
#
# always-accept and always-fallback are the two CORNERS of the ROC (FPR=1,
# TPR=0). Beating both is nearly automatic for any informative signal, so the
# 63/63 result above is weak evidence. The competitor that matters is the rule
# a practitioner would actually use: accept iff the POINT ESTIMATE of the gain
# is positive, with no selection-valid uncertainty charge at all.
# ==========================================================================
def control_naive_point_rule() -> None:
    pool = build_pool()
    real = pool["gain"] > 0.0
    # point estimate = LCB + error_bound; recover it by re-running with the
    # certificate's own decomposition is unnecessary -- rebuild it directly.
    gains, points = [], []
    for r in range(POOL):
        rng = np.random.default_rng(RNG_ROOT + 23_000_000 + r)
        strength = float(rng.choice([0.0, 0.0, 0.002, 0.005, 0.010, 0.020, 0.040]))
        n_fit = int(rng.choice([35, 50, 80]))
        n_eval = int(rng.choice([60, 120, 250]))
        idio = rng.uniform(0.02, 0.10, size=P)
        if strength == 0.0:
            sigma = np.diag(idio)
        else:
            beta = rng.normal(1.0, 0.35, size=P) * np.sqrt(strength)
            sigma = np.outer(beta, beta) + np.diag(idio)
        chol = np.linalg.cholesky(sigma)
        x_fit = rng.normal(size=(n_fit, P)) @ chol.T
        x_eval = rng.normal(size=(n_eval, P)) @ chol.T
        w = gmv(np.cov(x_fit, rowvar=False))
        v = np.full(P, 1.0 / P)
        cert = fixed_weight_diversification_gain_certificate(
            x_eval, w, v, weights_data_independent=True,
            dependence_policy_validated=True, contract_fingerprint="a" * 64)
        gains.append(float(v @ sigma @ v - w @ sigma @ w))
        points.append(float(cert.gain_estimate))
    point = np.asarray(points)

    print("\n" + "=" * 78)
    print("CONTROL  naive point rule (accept iff gain_hat > c) vs certificate")
    print("=" * 78)
    grid_pt = np.linspace(-0.004, 0.010, 141)
    tpr_pt = np.array([float((point > c)[real].mean()) for c in grid_pt])
    fpr_pt = np.array([float((point > c)[~real].mean()) for c in grid_pt])

    grid_c = np.concatenate([[-np.inf], np.linspace(-0.004, 0.010, 141)])
    tpr_c = np.array([rates(pool, g)[0] for g in grid_c])
    fpr_c = np.array([rates(pool, g)[1] for g in grid_c])

    print(f"  {'pi0':>5} {'kappa':>6} {'cost CERT':>10} {'cost NAIVE':>11} "
          f"{'advantage':>10} {'winner':>9}")
    cert_wins = 0
    total = 0
    for pi0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        for kap in (1, 5, 20, 100):
            cc = float((pi0 * fpr_c * kap + (1 - pi0) * (1 - tpr_c)).min())
            cn = float((pi0 * fpr_pt * kap + (1 - pi0) * (1 - tpr_pt)).min())
            total += 1
            win = "cert" if cc < cn - 1e-9 else ("naive" if cn < cc - 1e-9 else "tie")
            if win == "cert":
                cert_wins += 1
            adv = (cn - cc) / cn if cn > 0 else 0.0
            print(f"  {pi0:>5.1f} {kap:>6} {cc:>10.4f} {cn:>11.4f} {adv:>9.2%} {win:>9}")
    print(f"\n  certificate strictly better in {cert_wins}/{total} cells")
    print("  If this is ~0, the selection-valid uncertainty charge adds nothing")
    print("  over a point estimate, and Route 2's mechanism is unidentified.")




def main() -> int:
    pool = build_pool()
    real = pool["gain"] > 0.0
    print("=" * 78)
    print("POOL")
    print("=" * 78)
    print(f"  {POOL} graded origins; P(true gain <= 0) in pool = {1 - real.mean():.3f}")
    print(f"  true gain: min {pool['gain'].min():+.5f}  median {np.median(pool['gain']):+.5f} "
          f"max {pool['gain'].max():+.5f}")
    print(f"  |gain| in the marginal band (<= 1e-3): "
          f"{float(np.mean(np.abs(pool['gain']) <= 1e-3)):.1%} of origins")

    # ---- operational magnitudes: what an error actually costs, in variance ----
    fp_mag = float(np.mean((pool["wvar"] - pool["vvar"])[~real]))
    fn_mag = float(np.mean((pool["vvar"] - pool["wvar"])[real]))
    print("\n" + "=" * 78)
    print("OPERATIONAL UNITS  (acceptance criterion 1)")
    print("=" * 78)
    print(f"  mean EXCESS variance from accepting a no-gain candidate  = {fp_mag:+.6f}")
    print(f"  mean FOREGONE variance reduction from refusing a real gain = {fn_mag:+.6f}")
    print(f"  intrinsic magnitude ratio  |FP| / |FN| = {abs(fp_mag) / abs(fn_mag):.3f}")
    print()
    print("  Reading: per DECISION, a false positive and a false negative are")
    print(f"  worth about {abs(fp_mag) / abs(fn_mag):.2f}x each other in raw variance. So a")
    print("  declared kappa = C_FP/C_FN above that reflects an INSTITUTIONAL")
    print("  judgement -- tail convexity, mandate breach, reputational loss --")
    print("  not a difference in mechanical variance impact.")
    print(f"  A false positive is costlier than a false negative once")
    print(f"  kappa > {abs(fn_mag) / abs(fp_mag):.2f}  (i.e. once the institution weights an")
    print("  unsupported diversification claim more than that multiple of a")
    print("  missed one).")

    # ---- threshold grid ----
    grid = np.concatenate([[-np.inf], np.linspace(-0.004, 0.010, 141)])
    tprs = np.array([rates(pool, g)[0] for g in grid])
    fprs = np.array([rates(pool, g)[1] for g in grid])

    print("\n" + "=" * 78)
    print("OPERATING CURVE  (materiality charge g_min sweeps the threshold)")
    print("=" * 78)
    print(f"  {'g_min':>9} {'TPR':>7} {'FPR':>7}")
    for g in (-np.inf, -0.002, 0.0, 0.001, 0.002, 0.004, 0.008):
        t, f = rates(pool, g)
        lab = "-inf" if g == -np.inf else f"{g:+.4f}"
        print(f"  {lab:>9} {t:>7.3f} {f:>7.3f}")

    # ---- policy optimality map ----
    pis = np.round(np.arange(0.1, 0.91, 0.1), 2)
    kappas = [1, 2, 5, 10, 20, 50, 100]
    print("\n" + "=" * 78)
    print("OPTIMAL POLICY MAP   A = always-accept   F = always-fallback   C = certificate")
    print("=" * 78)
    print(f"  {'pi0 \\ kappa':>12}" + "".join(f"{k:>7}" for k in kappas))
    beats_accept_anywhere = False
    cert_optimal_cells = []
    for pi0 in pis:
        row = f"  {pi0:>12.1f}"
        for kap in kappas:
            c_acc = pi0 * kap
            c_fb = 1.0 - pi0
            costs = pi0 * fprs * kap + (1.0 - pi0) * (1.0 - tprs)
            j = int(np.argmin(costs))
            c_cert = float(costs[j])
            best = min(c_acc, c_fb, c_cert)
            if c_cert <= best + 1e-12:
                tag = "C"
                cert_optimal_cells.append((pi0, kap, grid[j], c_cert, c_acc, c_fb))
                if c_cert < c_acc - 1e-12:
                    beats_accept_anywhere = True
            elif c_acc <= c_fb:
                tag = "A"
            else:
                tag = "F"
            row += f"{tag:>7}"
        print(row)

    # ---- threshold curve: where does C first beat A, per prior ----
    print("\n" + "=" * 78)
    print("THRESHOLD CURVE  (smallest kappa at which certificate beats always-accept)")
    print("=" * 78)
    print(f"  {'pi0':>6} {'kappa*':>8} {'g_min*':>10} {'cost C':>9} {'cost A':>9} {'cost F':>9}")
    fine = [1, 1.5, 2, 3, 5, 8, 12, 20, 35, 60, 100]
    for pi0 in pis:
        hit = None
        for kap in fine:
            costs = pi0 * fprs * kap + (1.0 - pi0) * (1.0 - tprs)
            j = int(np.argmin(costs))
            if costs[j] < pi0 * kap - 1e-12:
                hit = (kap, grid[j], float(costs[j]), pi0 * kap, 1.0 - pi0)
                break
        if hit:
            kap, gm, cc, ca, cf = hit
            gl = "-inf" if gm == -np.inf else f"{gm:+.4f}"
            print(f"  {pi0:>6.1f} {kap:>8} {gl:>10} {cc:>9.3f} {ca:>9.3f} {cf:>9.3f}")
        else:
            print(f"  {pi0:>6.1f} {'never':>8} {'-':>10} {'-':>9} {pi0 * 100:>9.3f} "
                  f"{1 - pi0:>9.3f}")

    # ---- kill gate ----
    print("\n" + "=" * 78)
    print("KILL GATE")
    print("=" * 78)
    above = [c for c in cert_optimal_cells if c[0] > 0.2]
    beats_above = False
    for pi0 in [p for p in pis if p > 0.2]:
        for kap in kappas:
            costs = pi0 * fprs * kap + (1.0 - pi0) * (1.0 - tprs)
            if float(costs.min()) < pi0 * kap - 1e-12:
                beats_above = True
                break
        if beats_above:
            break
    print(f"  certificate beats always-accept for SOME prior > 0.2 : {beats_above}")
    print(f"  certificate is cost-optimal in {len(cert_optimal_cells)}/"
          f"{len(pis) * len(kappas)} (pi0, kappa) cells")
    print(f"  --> Route 2 {'SURVIVES' if beats_above else 'DIES (recorded)'}")

    # ---- materiality charge recommendation for Turn 5 ----
    print("\n" + "=" * 78)
    print("MATERIALITY CHARGE FOR TURN 5  (acceptance criterion 2: declare before data)")
    print("=" * 78)
    for pi0 in (0.3, 0.5, 0.7):
        for kap in (5, 20):
            costs = pi0 * fprs * kap + (1.0 - pi0) * (1.0 - tprs)
            j = int(np.argmin(costs))
            gl = "-inf" if grid[j] == -np.inf else f"{grid[j]:+.5f}"
            bench = float(np.mean(pool["vvar"]))
            frac = 0.0 if grid[j] == -np.inf else grid[j] / bench
            print(f"  pi0={pi0:.1f} kappa={kap:>3}  ->  g_min = {gl:>9}  "
                  f"({frac:+.2%} of mean benchmark variance)  "
                  f"TPR {tprs[j]:.3f} FPR {fprs[j]:.3f}")
    control_naive_point_rule()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
