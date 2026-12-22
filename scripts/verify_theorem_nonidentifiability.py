"""Numerical confirmation for docs/THEOREM_NONIDENTIFIABILITY.md (v2).

v1 of this script could not falsify v1 of the theorem, because its simulator
drew the in-regime and out-of-regime blocks through the SAME Cholesky factor.
The "state" was a pure label with no covariance content, so the omitted
Sigma_{c'} term was identically zero by construction.  The simulator now takes
two distinct covariances and C2 runs three cells.

    C1  statistical  Thm 1(i)    stay sample is free of gamma; graded A4-leak floor
    C2  statistical  Thm 1(ii)   three-term identity, in three Sigma_{c'} cells
    C3  statistical  Prop 2      m_c(h) is the ESS OF ITS ESTIMATOR CLASS (t gate)
    C4  algebraic    Lemma 2.0   closed-form L_min vs support_budget (circular)
    C5  statistical  Sec 7       the daily-estimator counterexample that killed
                                 v1's minimax claim -- a check against our own work

Run:  PYTHONPATH=src python3 scripts/verify_theorem_nonidentifiability.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6tpt import gaussian_overlap_covariance_ratio, horizon_window_count, support_budget

RNG_ROOT = 20260822

C_DAY, TRANSITION_DAY, CPRIME_DAY = 1, 2, 0


def simulate_regime_path(
    rng: np.random.Generator,
    sigma_c: np.ndarray,
    sigma_cprime: np.ndarray,
    v: np.ndarray,
    gamma: float,
    n_runs: int,
    mean_run_length: float = 60.0,
    mean_gap_length: float = 8.0,
    a4_leak_probability: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (returns, labels, day_kind).

    A1: run lengths drawn independently of gamma.
    A2: c-days ~ N(0, sigma_c); c'-days ~ N(0, sigma_cprime).  v1 forced these equal.
    A3: the transition day ~ N(0, sigma_c + gamma v v').
    A4: the transition day is labelled 0, hence outside every stay window --
        UNLESS a4_leak_probability > 0, which admits it to the preceding run.
        That graded violation is the mechanism behind delta_Gamma in Section 6.
    """

    p = sigma_c.shape[0]
    chol_c = np.linalg.cholesky(sigma_c)
    chol_cp = np.linalg.cholesky(sigma_cprime)
    chol_shock = np.linalg.cholesky(sigma_c + gamma * np.outer(v, v))

    returns: list[np.ndarray] = []
    labels: list[int] = []
    kinds: list[int] = []
    for _ in range(n_runs):
        run_length = max(1, int(rng.geometric(1.0 / mean_run_length)))
        returns.append(rng.normal(size=(run_length, p)) @ chol_c.T)
        labels.extend([1] * run_length)
        kinds.extend([C_DAY] * run_length)

        leaked = a4_leak_probability > 0.0 and rng.random() < a4_leak_probability
        returns.append(rng.normal(size=(1, p)) @ chol_shock.T)
        labels.append(1 if leaked else 0)
        kinds.append(TRANSITION_DAY)

        gap = max(1, int(rng.geometric(1.0 / mean_gap_length)))
        returns.append(rng.normal(size=(gap, p)) @ chol_cp.T)
        labels.extend([0] * gap)
        kinds.extend([CPRIME_DAY] * gap)

    return np.vstack(returns), np.asarray(labels, int), np.asarray(kinds, int)


def stay_windows(returns: np.ndarray, labels: np.ndarray, h: int) -> np.ndarray:
    """Length-h sums all of whose SUMMANDS are c-days.

    v1's Section 1 conditioned on h LABELS, leaving the final summand free to be
    a transition-day return, which made the stay estimand gamma-dependent.
    """

    out: list[np.ndarray] = []
    n = len(labels)
    i = 0
    while i < n:
        if labels[i] != 1:
            i += 1
            continue
        j = i
        while j < n and labels[j] == 1:
            j += 1
        for s in range(i, j - h + 1):
            out.append(returns[s : s + h].sum(axis=0))
        i = j
    return np.asarray(out) if out else np.empty((0, returns.shape[1]))


def decision_windows(returns: np.ndarray, labels: np.ndarray, h: int) -> np.ndarray:
    n = len(labels)
    starts = [t for t in range(n - h) if labels[t] == 1]
    return np.asarray([returns[t + 1 : t + 1 + h].sum(axis=0) for t in starts])


def day_type_counts(labels: np.ndarray, kinds: np.ndarray, h: int) -> tuple[float, float, float]:
    """Return (E[n_c], nu_h = E[n_transition], E[n_c'])."""

    n = len(labels)
    starts = [t for t in range(n - h) if labels[t] == 1]
    if not starts:
        return 0.0, 0.0, 0.0
    block = np.asarray([kinds[t + 1 : t + 1 + h] for t in starts])
    return (
        float(np.mean(np.sum(block == C_DAY, axis=1))),
        float(np.mean(np.sum(block == TRANSITION_DAY, axis=1))),
        float(np.mean(np.sum(block == CPRIME_DAY, axis=1))),
    )


def banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


# --------------------------------------------------------------------------
def check_c1() -> bool:
    banner("C1 [statistical]  Thm 1(i): the stay sample is free of gamma")

    p, h = 4, 21
    sigma_c = np.eye(p)
    sigma_cp = 0.25 * np.eye(p)
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    n_rep = 400

    def stay_queries(gamma: float, seed_base: int, leak: float = 0.0) -> np.ndarray:
        vals = []
        for r in range(n_rep):
            rng = np.random.default_rng(seed_base + r)
            ret, lab, _ = simulate_regime_path(
                rng, sigma_c, sigma_cp, v, gamma, n_runs=40, a4_leak_probability=leak
            )
            win = stay_windows(ret, lab, h)
            if len(win) > 2:
                vals.append(float(np.var(win @ w, ddof=1)))
        return np.asarray(vals)

    a = stay_queries(0.0, RNG_ROOT + 555_000)
    b = stay_queries(400.0, RNG_ROOT + 555_000 + 7919)
    ks_stay = stats.ks_2samp(a, b)

    dec = {}
    for gamma in (0.0, 400.0):
        vals = []
        for r in range(n_rep):
            rng = np.random.default_rng(RNG_ROOT + 777_000 + int(gamma) * 7919 + r)
            ret, lab, _ = simulate_regime_path(rng, sigma_c, sigma_cp, v, gamma, n_runs=40)
            win = decision_windows(ret, lab, h)
            if len(win) > 2:
                vals.append(float(np.var(win @ w, ddof=1)))
        dec[gamma] = np.asarray(vals)
    ks_dec = stats.ks_2samp(dec[0.0], dec[400.0])

    print("  independent streams, gamma = 0 vs 400   (Sigma_c' = 0.25 Sigma_c)")
    print(f"    stay sample      KS p = {ks_stay.pvalue:.4f}   (theorem: expect large)")
    print(f"    decision sample  KS p = {ks_dec.pvalue:.3e}   (theorem: expect tiny)")

    print("\n  Graded A4-leak detection floor.  v1 calibrated power at a ~155%")
    print("  effect size, which licenses nothing about the SMALL leaks that")
    print("  Section 6's delta_Gamma is about.  leak q = P(transition day admitted")
    print("  to the preceding run):")
    print(f"    {'leak q':>8} {'KS p':>10} {'mean stay q':>13} {'detected?':>12}")
    floor = None
    for q in (0.00, 0.05, 0.10, 0.20, 0.40):
        leaked = stay_queries(400.0, RNG_ROOT + 991_000 + int(q * 100) * 131, leak=q)
        ks = stats.ks_2samp(a, leaked)
        detected = ks.pvalue < 0.01
        if detected and floor is None:
            floor = q
        print(f"    {q:>8.2f} {ks.pvalue:>10.4f} {float(np.mean(leaked)):>13.4f} "
              f"{'yes' if detected else 'NO (blind)':>12}")
    shown = f"{floor:.2f}" if floor is not None else "> 0.40"
    print(f"\n  detection floor: leaks below q = {shown} are invisible to this test.")
    print("  Reported as a limitation, not as a pass criterion.")

    verdict = ks_stay.pvalue > 0.01 and ks_dec.pvalue < 1e-3
    print(f"\n  --> C1 {'PASS' if verdict else 'FAIL'}")
    return verdict


# --------------------------------------------------------------------------
def check_c2() -> bool:
    banner("C2 [statistical]  Thm 1(ii): the THREE-TERM identity")
    print("  q_dec = h w'Sc w + nu_h gamma (v'w)^2 + E[n_c'] w'(Sc' - Sc) w")
    print("  v1 omitted the third term.  Its formula is kept as a column so the")
    print("  failure that killed v1 stays visible.\n")

    p, h = 4, 21
    v = np.zeros(p)
    v[0] = 1.0
    w = np.full(p, 1.0 / p)
    vw2 = float(v @ w) ** 2

    cells = [
        ("successor CALMER", np.eye(p), 0.25 * np.eye(p)),
        ("successor WILDER", 0.25 * np.eye(p), np.eye(p)),
        ("degenerate Sc'=Sc", np.eye(p), np.eye(p)),
    ]

    worst_v2 = 0.0
    worst_v1 = 0.0
    sign_flip_seen = False
    for label, sigma_c, sigma_cp in cells:
        qc = float(w @ sigma_c @ w)
        qcp = float(w @ sigma_cp @ w)
        q_stay = h * qc
        print(f"  {label}   q_stay = {q_stay:.4f}")
        print(f"    {'gamma':>7} {'realized':>10} {'3-term':>9} {'err':>7} "
              f"{'v1 form':>9} {'v1 err':>7} {'direction':>12}")
        for gamma in (0.0, 12.0, 100.0, 400.0):
            qs, ncs, nus, ncps = [], [], [], []
            for r in range(150):
                rng = np.random.default_rng(RNG_ROOT + 50_000 + r)
                ret, lab, kinds = simulate_regime_path(
                    rng, sigma_c, sigma_cp, v, gamma, n_runs=120
                )
                win = decision_windows(ret, lab, h)
                qs.append(float(np.var(win @ w, ddof=1)))
                nc, nu, ncp = day_type_counts(lab, kinds, h)
                ncs.append(nc)
                nus.append(nu)
                ncps.append(ncp)
            realized = float(np.mean(qs))
            nc, nu, ncp = float(np.mean(ncs)), float(np.mean(nus)), float(np.mean(ncps))
            three = nc * qc + nu * (qc + gamma * vw2) + ncp * qcp
            v1form = q_stay + nu * gamma * vw2
            e2 = abs(three - realized) / realized
            e1 = abs(v1form - realized) / realized
            worst_v2 = max(worst_v2, e2)
            worst_v1 = max(worst_v1, e1)
            direction = "stay OVER" if realized < q_stay else "stay under"
            if realized < q_stay:
                sign_flip_seen = True
            print(f"    {gamma:>7.1f} {realized:>10.4f} {three:>9.4f} {e2:>6.2%} "
                  f"{v1form:>9.4f} {e1:>6.2%} {direction:>12}")
        print()

    print(f"  worst error, three-term (v2) : {worst_v2:.2%}   tolerance 2%")
    print(f"  worst error, v1 formula      : {worst_v1:.2%}   <- why v1 died")
    print(f"  sign reversal observed       : {sign_flip_seen}  "
          f"<- refutes v1's 'understates, always'")
    verdict = worst_v2 < 0.02 and worst_v1 > 0.05 and sign_flip_seen
    print(f"  --> C2 {'PASS' if verdict else 'FAIL'}")
    return verdict


# --------------------------------------------------------------------------
def check_c3() -> bool:
    banner("C3 [statistical]  Prop 2: m_c(h) is the ESS OF ITS ESTIMATOR CLASS")
    print("  Gate uses a t statistic, not z.  v1 compared a 4-df t to 3.0, giving")
    print("  3.99% per-cell and 15.0% familywise false alarm rather than ~1%.\n")

    n_blocks, n_rep, L = 8, 4000, 4000
    df = n_blocks - 1
    cells = (1, 5, 21, 63)
    crit = float(stats.t.ppf(1.0 - 0.01 / (2 * len(cells)), df))
    print(f"  {n_blocks} blocks -> t_{df};  familywise-1% two-sided critical value {crit:.3f}\n")
    print(f"  {'h':>4} {'N':>7} {'rho':>9} {'m':>9} {'Var pred':>11} "
          f"{'ratio':>8} {'+/- SE':>8} {'t':>7}")

    worst_t = 0.0
    for h in cells:
        N = horizon_window_count([L], h)
        rho = gaussian_overlap_covariance_ratio([L], h).rho
        m = rho * N
        predicted = 2.0 * float(h) ** 2 / m

        ratios = []
        for blk in range(n_blocks):
            est = np.empty(n_rep)
            for r in range(n_rep):
                rng = np.random.default_rng(RNG_ROOT + 31_000 + blk * 131_071 + r)
                x = rng.normal(size=L)
                est[r] = float(np.mean(np.convolve(x, np.ones(h), mode="valid") ** 2))
            ratios.append(float(np.var(est, ddof=1)) / predicted)

        arr = np.asarray(ratios)
        ratio = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(n_blocks))
        t_stat = abs(ratio - 1.0) / se if se > 0 else 0.0
        worst_t = max(worst_t, t_stat)
        print(f"  {h:>4} {N:>7} {rho:>9.6f} {m:>9.2f} {predicted:>11.5f} "
              f"{ratio:>8.4f} {se:>8.4f} {t_stat:>7.2f}")

    verdict = worst_t < crit
    print(f"\n  worst |t| {worst_t:.2f}   critical {crit:.3f}")
    print(f"  --> C3 {'PASS' if verdict else 'FAIL'}")
    return verdict


# --------------------------------------------------------------------------
def closed_form_L_min(k: int, h: int, alpha: float) -> int:
    if h == 1:
        return math.ceil(k / alpha)
    b = k * (2 * h * h + 1) / (3 * h)
    c = k * (h * h - 1) / 6
    disc = max(b * b - 4.0 * alpha * c, 0.0)
    return math.ceil((b + math.sqrt(disc)) / (2.0 * alpha)) + h - 1


def exact_L_min(k: int, h: int, alpha: float, cap: int = 400_000) -> int | None:
    def supported(length: int) -> int:
        return int(np.floor(alpha * gaussian_overlap_covariance_ratio([length], h).rho
                            * horizon_window_count([length], h)))

    if supported(cap) < k:
        return None
    lo, hi = h, cap
    while lo < hi:
        mid = (lo + hi) // 2
        if supported(mid) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo


def check_c4() -> bool:
    banner("C4 [ALGEBRAIC - CIRCULAR]  Lemma 2.0 closed form vs support_budget")
    print("  Both solve the same inequality, so agreement tests transcription.")
    print("  Domain: valid only for N >= h-1 (L >= 2h-2); below that the (.)_+")
    print("  truncation in N_ell binds and the closed form is sign-wrong.\n")

    alpha = 0.5
    print(f"  {'k':>4} {'h':>5} {'exact':>7} {'code':>6} {'closed':>8} {'cf err':>8} "
          f"{'asym':>9} {'asym err':>9}")
    consistent = True
    cf_err_max = 0.0
    asym_errs = {}
    for k, h in ((10, 21), (10, 63), (25, 21), (5, 5), (10, 252),
                 (10, 1008), (1, 21), (100, 63), (3, 10), (50, 21)):
        exact = exact_L_min(k, h, alpha)
        if exact is None:
            continue
        rho_at = gaussian_overlap_covariance_ratio([exact], h).rho
        rho_prev = gaussian_overlap_covariance_ratio([exact - 1], h).rho
        b_at = support_budget(ambient_dimension=1000, run_lengths=(exact,), horizon=h,
                              dependence_ratio=rho_at, alpha=alpha, spectral_rank=1000)
        b_prev = support_budget(ambient_dimension=1000, run_lengths=(exact - 1,), horizon=h,
                                dependence_ratio=rho_prev, alpha=alpha, spectral_rank=1000)
        code_ok = b_at.supported_rank >= k and b_prev.supported_rank < k
        consistent &= code_ok
        cf = closed_form_L_min(k, h, alpha)
        cf_err = abs(cf - exact) / exact
        cf_err_max = max(cf_err_max, cf_err)
        asym = 2.0 * k * h / (3.0 * alpha)
        asym_errs[(k, h)] = abs(asym - exact) / exact
        print(f"  {k:>4} {h:>5} {exact:>7} {'OK' if code_ok else 'MISS':>6} {cf:>8} "
              f"{cf_err:>7.2%} {asym:>9.1f} {asym_errs[(k, h)]:>8.2%}")

    print(f"\n  closed form worst error {cf_err_max:.3%};  "
          f"turn-spec asymptotic worst {max(asym_errs.values()):.2%}")
    print(f"  acceptance cell (0.5, 21, 10): asymptotic error "
          f"{asym_errs[(10, 21)]:.2%} -> FAILS the 1% criterion (recorded)")
    verdict = consistent and cf_err_max < 0.01
    print(f"  --> C4 {'PASS' if verdict else 'FAIL'}")
    return verdict


# --------------------------------------------------------------------------
def check_c5() -> bool:
    banner("C5 [statistical]  Sec 7: the counterexample that killed v1's Theorem 2")
    print("  Under A2, Sigma_stay(h) = h Sigma_c exactly, so a DAILY estimator is")
    print("  admissible and its information scales with L, not with 3L/(2h).")
    print("  If its implied ESS tracks L, v1's 'necessary condition' is false.\n")

    L, n_rep = 4000, 4000
    print(f"  {'h':>4} {'m_c(h)':>9} {'Var overlap':>12} {'Var daily':>11} "
          f"{'ratio':>7} {'ESS daily':>10}")
    tracks_L = True
    for h in (5, 21, 63):
        overlap = np.empty(n_rep)
        daily = np.empty(n_rep)
        for r in range(n_rep):
            rng = np.random.default_rng(RNG_ROOT + 700_000 + r)
            x = rng.normal(size=L)
            overlap[r] = float(np.mean(np.convolve(x, np.ones(h), mode="valid") ** 2))
            daily[r] = h * float(np.mean(x**2))
        N = horizon_window_count([L], h)
        m = gaussian_overlap_covariance_ratio([L], h).rho * N
        v_ov = float(np.var(overlap, ddof=1))
        v_da = float(np.var(daily, ddof=1))
        ess_daily = 2.0 * float(h) ** 2 / v_da
        tracks_L &= abs(ess_daily - L) / L < 0.10
        print(f"  {h:>4} {m:>9.1f} {v_ov:>12.4f} {v_da:>11.4f} "
              f"{v_ov / v_da:>7.2f} {ess_daily:>10.0f}")

    print(f"\n  L = {L}.  Daily-estimator ESS tracks L at every h: {tracks_L}")
    print("  --> v1's minimax necessity claim is FALSE and stays withdrawn.")
    print(f"  --> C5 {'PASS' if tracks_L else 'FAIL'}  (passing means the")
    print("      counterexample reproduces, i.e. our own withdrawn claim stays dead)")
    return tracks_L


def main() -> int:
    results = {
        "C1": check_c1(),
        "C2": check_c2(),
        "C3": check_c3(),
        "C4": check_c4(),
        "C5": check_c5(),
    }
    banner("SUMMARY")
    for name, ok in results.items():
        print(f"  {name}  {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
