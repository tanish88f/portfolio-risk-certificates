# Turn 6b — heterogeneity-graded test

> ## ⚠ SUPERSEDED BY TURN 6e — the conclusion below is REFUTED
>
> Every cell here came from a SINGLE calibration/evaluation split with
> process-randomised seeds. Re-run with 24 paired estimates per cell:
>
> | cell | Turn 6b | Turn 6e |
> |---|---|---|
> | HOMOG AR(0.90) | **-19.8%** | **+52.3% ± 2.1%** (t = 24.8) |
> | HOMOG t(3) | +73.8% | +59.4% ± 1.9% |
> | HOMOG GARCH | -100.0% | -22.9% ± 8.5% |
>
> The homogeneous AR reading was a single-draw artefact. Two homogeneous cells
> now show advantages comparable to the mixed cells, so **homogeneity does not
> imply zero advantage** and the "heterogeneity, not hardness" conclusion below
> is refuted.
>
> Separately, the relative metric used throughout is unstable when the naive
> cost is near zero: the iid cell's "-100%" corresponds to an absolute
> difference of +0.004 in the certificate's favour. See
> `TURN6E_REPLICATED_RECORD.md`.

## Original record (superseded)

Reproduce: `PYTHONPATH=src python3 scripts/turn6b_heterogeneity_test.py`.
4 800 origins, pool size held fixed at 720 per cell, every rule tuned on a
calibration half and scored on a disjoint evaluation half.

## The claim under test

Turn 6 explained the certificate's 63–65% advantage as **threshold adaptation
across heterogeneous evidence regimes**, not superior discrimination within any
one regime. That predicts advantage ≈ 0 on homogeneous pools — and the
discriminating control is a homogeneous pool of a *hard* DGP, because if the
advantage survives there, the cause is hardness rather than heterogeneity.

## Result

| Cell | sd(log m_eff) | cert cost | naive cost | advantage |
|---|---|---|---|---|
| HOMOGENEOUS iid @ n=400 | 0.143 | 0.0048 | 0.0000 | 0.0% |
| HOMOGENEOUS **AR** @ n=400 | 0.341 | 0.7145 | 0.5963 | **−19.8%** |
| HOMOGENEOUS **GARCH** @ n=400 | 0.206 | 0.0192 | 0.0096 | **−100.0%** |
| HOMOGENEOUS **t3** @ n=400 | 0.113 | 0.1970 | 0.7526 | **+73.8%** ← anomaly |
| 2 DGPs (iid+AR) @ n=400 | 1.028 | 0.1656 | 0.6066 | +72.7% |
| 4 DGPs @ n=400 | 0.888 | 0.1222 | 0.6230 | +80.4% |
| 1 DGP (AR) × 3 n | 0.674 | 0.4920 | 0.9757 | +49.6% |
| MAXIMAL 4 DGPs × 3 n | 1.123 | 0.2004 | 0.6047 | +66.9% |

- mean advantage, homogeneous: **−11.5%**
- mean advantage, homogeneous **hard** only: **−15.3%** ← the control
- mean advantage, mixed: **+67.4%**
- Spearman corr(sd(log m_eff), advantage) = **+0.286, p = 0.49**

## Verdict: confirmed for AR and GARCH, refuted for t(3), dose-response NOT established

**Confirmed.** On homogeneous AR and GARCH pools the certificate *loses* to a
fairly tuned naive rule (−19.8%, −100%). The advantage is not a within-regime
discrimination effect. On mixed pools it wins by 50–80%. The binary contrast is
large and in the predicted direction.

**Refuted as a complete explanation.** Homogeneous t(3) shows **+73.8%** at the
*lowest* m_eff dispersion of any cell (0.113). Heterogeneity cannot be the cause
there. The mechanism is different and identifiable: under t(3) the score has
infinite variance, so the naive point estimate is driven by extreme observations
and generates false positives, while the bootstrap widens the interval when
outliers are present. **That is tail robustness, not threshold adaptation.**

**Dose-response not established.** Spearman +0.286 with p = 0.49 over eight
cells. The claim "advantage grows with dispersion" is *not* supported; only the
binary homogeneous-versus-mixed contrast is. Any stronger phrasing would be
overreach.

## This corrects Turn 5

Turn 5's G3 reported the certificate beating naive by **+70.6% on AR** and
**+61.3% on t(3)**, and I drew from that the conclusion that "the certificate
earns its keep where the naive rule is fooled."

That comparison gave the naive rule the **same fixed g_min as the certificate**
rather than tuning its threshold. With each rule tuned fairly on held-out data,
homogeneous AR reverses to **−19.8%**. The AR half of that Turn 5 conclusion was
substantially an artefact of an unfair threshold and is **withdrawn**. The t(3)
half survives, but for a reason Turn 5 misattributed — tail robustness, not
dependence.

## Standing claim, revised

> The certificate has two distinct sources of value, and neither is superior
> discrimination within a homogeneous light-tailed regime:
> 1. **threshold adaptation** across heterogeneous evidence regimes (+67% mixed
>    vs −11.5% homogeneous); and
> 2. **tail robustness** where the score has infinite variance (+73.8% on
>    homogeneous t(3)).
>
> In a homogeneous, finite-variance regime a tuned naive point rule is **better**,
> by 20–100%.

## Consequences

- The deployment question is now empirical and specific: does the target
  environment mix evidence regimes, or exhibit infinite-variance scores? If
  neither, ship the naive rule with a disclosed threshold.
- Turn 5's record should be read with its G3 AR row withdrawn.
- The dose-response test should be rerun with more cells and a controlled
  dispersion ladder before any published claim of gradation.
