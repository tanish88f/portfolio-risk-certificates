# Turn 6 — abstention

> ## ⚠ CORRECTED BY TURN 6d — the original verdict below is WITHDRAWN
>
> This turn rejected step abstention (−2.82% on one held-out split) and adopted
> the uncertainty-scaled rule (+2.59%). **Both numbers were noise.** The seeds
> were derived from Python's `hash()`, which is randomised per process, so the
> "replicate" runs were uncontrolled. A deterministic re-run of the *identical*
> design flipped both signs: −6.59% and +0.43%.
>
> Turn 6d re-measured with 3 independently built pools × 20 random splits = **60
> paired estimates**:
>
> | policy | paired diff vs constant | ± SE | t | verdict |
> |---|---|---|---|---|
> | **step abstention** | **−0.0309** | 0.0033 | −9.32 | **BETTER** |
> | uncertainty-scaled | −0.0115 | 0.0016 | −7.26 | better |
> | naive point rule | +0.6559 | 0.0105 | +62.31 | far worse |
>
> **Abstention IS a cost lever**, and it is ~2.7× the improvement of the
> uncertainty-scaled rule. The rejection below was wrong. What survives
> unchanged is the governance argument for keeping abstention distinguishable
> from refusal, and the finding that both certificate rules crush the naive rule.
>
> Caveat: Turn 6d's pool is AR-only with a φ sweep, not the four-DGP mix used
> here, so it is a better-powered test of a related design rather than a strict
> replication.

## Original record (superseded)

Reproduce: `PYTHONPATH=src python3 scripts/turn6_abstention_benchmark.py`.
96 regressions pass.

## The design question, settled first

In pure cost terms **abstaining and refusing both route to the fallback**, so
abstention cannot help by changing the action. Its only possible mechanism is to
let the materiality charge *vary with evidence*: screen out the weak-evidence
origins and a smaller charge should suffice on the rest, raising TPR without
raising FPR.

Three evidence-conditional forms were tested against the constant charge and the
naive control. Because the step rule carries an extra parameter and would win
in-sample by construction, the pool was split into disjoint **calibration** and
**evaluation** halves; every policy was tuned on the former and scored on the
latter.

## Result

Pool: 2 640 origins across iid / AR(0.90) / GARCH(.08,.90) / t(3) and
n ∈ {150, 400, 900}; optimiser-selected candidates; m_eff spanning 7 → 900
(quartiles 107 / 164 / 400). Declared π₀ = 0.50, κ = 20.

| Policy | params | cal cost | **EVAL cost** | FPR | TPR |
|---|---|---|---|---|---|
| uncertainty-scaled `c/√m_eff` | c = 0.068 | 0.2047 | **0.1928** | 0.001 | 0.643 |
| constant charge | g₀ = −0.00287 | 0.2061 | 0.1979 | 0.006 | 0.720 |
| step abstention | m_min = 33, g₀ = −0.00287 | **0.1691** | 0.2035 | 0.006 | 0.709 |
| naive point rule | g₀ = +0.02127 | 0.6751 | 0.5466 | 0.043 | 0.774 |

**Step abstention is rejected: −2.82% against the constant charge out of
sample.** Note the signature — it had the *best* calibration cost (0.1691) and
the *worst* evaluation cost. The extra parameter buys in-sample fit and nothing
else. The held-out split is what caught this; an in-sample comparison would have
reported abstention as the winner by 18%.

**The smooth rule generalises: +2.59%.** `g_min = 0.068/√m_eff` cuts FPR six-fold
(0.006 → 0.001) at a TPR cost of 0.720 → 0.643, which κ = 20 rewards. It is
implemented as `uncertainty_scaled_materiality_charge`.

## What abstention is retained for

**Governance disclosure, not cost.** A committee needs to know whether the system
judged the *candidate* unworthy or judged the *evidence* insufficient — those
call for different responses (change the portfolio vs. gather more data or widen
the state definition). Collapsing them loses the distinction the decision-contract
architecture exists to make. The rule therefore stays in
`decision_contract_admissibility` as an opt-in condition emitting
`insufficient_effective_evidence` and setting `abstained=True`, pinned by
`test_abstention_on_thin_evidence_is_distinct_from_refusal`. It has **no declared
default** — the evidence floor must be an explicit declaration, pinned by
`test_abstention_is_off_unless_a_minimum_is_declared`.

No claim is made that it improves expected cost. It does not.

## The finding that matters more

Both certificate rules beat the naive point rule by **63–65%** on this pool,
where Turn 5 found naive winning in the iid and GARCH cells taken separately.
The difference is that this pool **mixes regimes**, and a naive rule must commit
to one threshold across all of them. The certificate adapts its effective
threshold to local evidence through the interval width; rule C makes that
adaptation explicit and does it better.

> The certificate's value is **threshold adaptation across heterogeneous
> evidence regimes**, not superior discrimination within any one of them.

That is a narrower and more defensible claim than anything this project has made
so far, and it is directly testable on real data: it predicts the advantage grows
with regime heterogeneity and vanishes in a homogeneous sample.

## Declared for the confirmatory protocol

| Parameter | Value | Basis |
|---|---|---|
| materiality charge | `g_min = 0.068 / √m_eff` | Turn 6 held-out calibration |
| abstention floor | **not declared** — disclosure only | no measured cost benefit |
| m_eff | `n / τ`, τ by Geyer initial-positive rule | responds to actual dependence |

## Carried forward

- Turn 5's G2 failure stands: TPR remains the binding constraint (0.643 here).
- The claim above needs a heterogeneity-graded test — advantage should scale with
  regime dispersion. Not yet run.
- H-CLUB / Robust H-CLUB remain the mandatory external comparators; none of this
  claims parity with them.
