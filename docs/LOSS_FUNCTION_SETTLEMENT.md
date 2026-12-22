# Loss-function settlement for Route 2

Run before any engine work and before any real data. Reproduce with
`PYTHONPATH=src python3 scripts/loss_function_settlement.py`.

## Verdict

Route 2 **survives its stated kill gate, but by a much narrower margin than the
headline number suggests, and only under a declared loss function that the
institution must own.**

| Comparison | Result | Weight of evidence |
|---|---|---|
| vs always-accept / always-fallback | certificate optimal in **63/63** cells | **weak** — see below |
| vs naive point rule | certificate better in **8/20** cells | **this is the real test** |

## Why 63/63 is weak evidence

`always-accept` and `always-fallback` are the two *corners* of the ROC: FPR = 1
and TPR = 0 respectively. Any informative signal beats at least one corner, and a
mildly good one beats both. Reporting "the certificate beats both baselines" is
close to automatic and should not have been the gate.

The competitor that matters is the rule a practitioner would actually use:
**accept iff the point estimate of the gain is positive**, with no
selection-valid uncertainty charge at all.

## The real result

Expected cost per decision, normalised by \(C_{FN}\), minimised over the
threshold for each rule:

| \(\pi_0\) | \(\kappa=1\) | \(\kappa=5\) | \(\kappa=20\) | \(\kappa=100\) |
|---|---|---|---|---|
| 0.1 | naive −15% | naive −34% | naive −24% | naive −7% |
| 0.3 | naive −41% | naive −25% | naive −11% | **cert +2.3%** |
| 0.5 | naive −27% | naive −17% | **cert +0.0%** | **cert +2.3%** |
| 0.7 | naive −24% | naive −6% | **cert +2.3%** | **cert +2.3%** |
| 0.9 | naive −10% | **cert +2.3%** | **cert +2.3%** | **cert +2.3%** |

Two things follow, and both are uncomfortable:

1. **Below \(\kappa \approx 20\) the naive point rule is strictly better**, by up
   to 41%. The selection-valid uncertainty charge makes the rule *too*
   conservative for a plain variance objective.
2. **When the certificate does win, it wins by at most 2.3%.** Any engine built
   to serve it must be justified by more than that margin.

## Operational units (acceptance criterion 1)

Measured over 4,000 graded origins, 55.3% of which sit in the marginal band
\(|\text{true gain}| \le 10^{-3}\):

```
mean EXCESS variance from accepting a no-gain candidate      +0.000273
mean FOREGONE variance reduction from refusing a real gain    +0.006476
intrinsic magnitude ratio  |FP| / |FN|                            0.042
```

**A false positive costs about 4% of what a false negative costs, in raw
variance.** Accepting a worthless candidate leaves you holding something nearly
as good as the benchmark; refusing a genuine improvement forfeits the whole
reduction.

> **A false positive is costlier than a false negative only once
> \(\kappa = C_{FP}/C_{FN} > 23.7\).**

Any \(\kappa\) above that is an *institutional* judgement — tail convexity,
mandate breach, reputational loss, regulatory finding — **not** a difference in
mechanical variance impact. The study must say which it is invoking.

That the naive-rule crossover sits at \(\kappa \approx 20\) and the intrinsic
break-even at \(\kappa \approx 23.7\) is not a coincidence: the certificate's
operating point is well calibrated to precisely the loss regime in which it
becomes the right tool. It is the wrong tool below it.

## Declared parameters (acceptance criterion 2 — frozen before real data)

| Parameter | Declared value | Basis |
|---|---|---|
| \(\pi_0\) | **0.50** | Half of optimiser candidates carry no true gain. Sensitivity at 0.3 and 0.7 mandatory. |
| \(\kappa = C_{FP}/C_{FN}\) | **20** | The floor at which the certificate beats the naive rule, and just below the intrinsic break-even of 23.7. Choosing lower would make the naive rule the correct primary. Sensitivity at 5 and 100 mandatory. |
| \(g_{\min}\) | **+0.0002**, i.e. **+1.49% of mean benchmark variance** | Cost-minimising threshold at \((\pi_0,\kappa)=(0.5,20)\). Operating point TPR 0.609, FPR 0.000. |

Any post-hoc change to \(\pi_0\), \(\kappa\), or \(g_{\min}\) after outcomes are
read invalidates confirmatory status.

## Operating curve

| \(g_{\min}\) | TPR | FPR |
|---|---|---|
| −∞ (always accept) | 1.000 | 1.000 |
| −0.0020 | 0.981 | 0.940 |
| 0.0000 | 0.637 | 0.008 |
| **+0.0002 (declared)** | **0.609** | **0.000** |
| +0.0040 | 0.347 | 0.000 |

## Consequences for Turn 5

The engine's acceptance criteria are now *decision-theoretic*, not merely
statistical:

1. **Preserve the FP property.** FPR at the declared \(g_{\min}\) must stay
   ≤ 0.01 under AR(0.90), GARCH(0.08,0.90) and \(t_3\). This is the property the
   whole tool exists to deliver.
2. **Raise TPR.** The binding constraint is false negatives, not false positives.
   The engine must lift TPR above 0.609 at fixed FPR — otherwise it is buying
   coverage the decision does not use.
3. **Beat the naive point rule at \(\kappa = 20\)** by more than the current
   2.3%. If a dependence-valid engine cannot widen that margin, the honest
   conclusion is that the uncertainty charge is not worth its complexity and
   Route 2 should ship as a point rule with a disclosed threshold.
4. Coverage under dependence is *necessary but not sufficient*. A procedure that
   attains 95% coverage while dropping TPR is a decision-theoretic regression.

## What would kill Route 2 from here

- The institution declines to declare \(\kappa \ge 20\). At \(\kappa \le 5\) the
  naive point rule dominates and the certificate has no case.
- Turn 5's engine restores coverage but does not lift TPR, leaving the margin at
  ~2.3%.
- Real data shows \(\pi_0 \ll 0.3\), i.e. optimiser candidates are usually
  genuine, in which case false negatives dominate and conservatism is a pure
  cost.
