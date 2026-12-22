# Turn 8 — P6 against H-CLUB and Robust H-CLUB

Reproduce: `PYTHONPATH=src python3 scripts/turn8_comparator_benchmark.py`.
Absolute cost, π₀ = 0.50, κ = 20, paired across identical splits so every rule
sees the same data. 2 pools × 10 splits per cell.

## Absolute cost by cell

| cell | P6 | H-CLUB | Robust H-CLUB | naive |
|---|---|---|---|---|
| iid gauss | 0.0530 ±.030 | 0.0525 ±.031 | 0.1491 ±.030 | 0.0659 ±.030 |
| AR(0.90) | **0.4669** ±.017 | 0.5373 ±.020 | 0.5244 ±.011 | 0.6710 ±.046 |
| t(3) iid | 0.3174 ±.031 | 0.2853 ±.014 | **0.2542** ±.028 | 0.6457 ±.032 |
| GARCH | **0.0095** ±.001 | 0.0095 ±.001 | 0.1369 ±.018 | 0.0086 ±.001 |
| MIX all four | 0.1732 ±.013 | 0.2297 ±.020 | **0.1274** ±.022 | 0.6902 ±.045 |

## Paired: P6 minus each comparator (negative = P6 better)

| cell | vs H-CLUB | vs Robust H-CLUB | vs naive |
|---|---|---|---|
| iid gauss | +0.0005 (=) | **−0.0961** t=−2.8 | −0.0129 (=) |
| AR(0.90) | **−0.0704** t=−2.8 | **−0.0575** t=−3.0 | **−0.2041** t=−4.7 |
| t(3) iid | +0.0321 (=) | +0.0632 (=) | **−0.3283** t=−6.5 |
| GARCH | +0.0000 (=) | **−0.1274** t=−7.3 | +0.0009 (=) |
| MIX all four | **−0.0565** t=−2.9 | +0.0458 (=) | **−0.5169** t=−11.7 |

**P6 is never significantly worse than any comparator in any cell.**

---

## The finding that matters for the novelty claim

Turn 7 established that the certificate's largest advantage over the naive rule
comes from **tail weight** (+0.395 main effect). Turn 8 shows that in the t(3)
cell — where that mechanism dominates — **P6 is statistically indistinguishable
from both H-CLUB (+0.032, n.s.) and Robust H-CLUB (+0.063, n.s.)**, while all
three crush the naive rule (−0.33 for P6).

> **The project's headline result — "the certificate beats a naive point rule" —
> is largely NOT novel. H-CLUB achieves it too.** It is a property of interval-
> based certification in general, not of anything this project invented.

That is consistent with the structural fact recorded in
`src/p6tpt/comparators.py`: for a paired query, H-CLUB reduces exactly to the
mean of the same score sequence P6 uses. The two differ only in how the interval
around that mean is formed.

## What P6 does add

The incremental gain over H-CLUB is real but **confined to two regimes**:

- **AR(0.90): −0.0704, t = −2.8**
- **MIX all four: −0.0565, t = −2.9**

Both are exactly where an adaptive block length should help — strong persistence,
and a pool whose dependence structure varies across origins so a fixed HAC
bandwidth is wrong for most of it. Effect sizes ~0.06 with t ≈ −2.8 are real but
modest, and the iid/GARCH cells carry SEs (±0.030) comparable to the effects
being measured, so those cells are underpowered rather than informative.

## What Robust H-CLUB shows

Robust H-CLUB does **not** achieve similar decision utility across the board, so
the task's conditional ("if it does, the remaining contribution is governance")
does not fire cleanly:

- It is **much worse in light-tailed cells** — iid 0.1491 vs P6 0.0530, GARCH
  0.1369 vs P6 0.0095. The rank-based estimator buys tail robustness at a
  substantial cost in power when tails are thin. That is the expected trade-off
  and it is large.
- It is **best in the two heavy-tailed/mixed cells** — t(3) 0.2542 and MIX
  0.1274, beating P6 in both (though neither difference is significant).

So Robust H-CLUB is the right tool when tails are known to be heavy and the wrong
one otherwise, which is a useful and unsurprising result.

---

## Honest position after Turn 8

1. **No novel estimator.** H-CLUB for a paired query *is* the sample-covariance
   score mean. P6 changes only the interval construction.
2. **A modest, real estimator edge**, ~0.06 absolute cost, confined to persistent
   and heterogeneous regimes, at t ≈ −2.8 to −2.9.
3. **The large advantage over naive is shared prior art**, not a contribution.
4. **The remaining contribution is the governance layer** — decision-contract
   binding, selection-validity interlocks, assurance-level typing, the declared
   loss function and materiality charge, abstention as a disclosed state, and the
   fallback discipline. None of that is in H-CLUB, and none of it is an
   estimator.

That is a smaller claim than this project has made at any earlier point, and it
is the one the evidence supports.

## Caveats that must travel with these numbers

- These are **re-implementations in the spirit of the papers**, not source-hashed
  replications. The protocol still requires author or documented-replication code
  before publication. A weak comparator implementation would flatter P6.
- Robust H-CLUB here uses **Spearman** `2sin(πρ/6)` rather than the paper's
  **Kendall** `sin(πτ/2)`, for tractability. Documented, not hidden.
- Robust H-CLUB's data-splitting route for random weights is not separately
  implemented; all rules here already receive an honest evaluation fold.
- Five cells, 20 paired estimates each. The iid and GARCH cells are underpowered.
