# Turn 6e — 6b and 6c re-run with paired replication

Reproduce: `PYTHONPATH=src python3 scripts/turn6e_replicated_6b_6c.py`.
Deterministic seeds; 2 pools × 12 splits = 24 estimates per cell; population
covariance computed **analytically** for every generator, so ground-truth labels
carry no simulation noise.

Two things came out of this: **6b is refuted**, and **6c is rescued** — the
latter because I found a defect in my own metric.

---

## 1. My relative-advantage metric was broken

`advantage = (naive − cert) / naive` explodes when the denominator is near zero.
The iid cell reported **−98.5%** while the absolute difference was
**+0.0041 in the certificate's favour**: per-split ratios with denominators of
~0.001 dominate the average.

Every cell is therefore re-read on **absolute cost difference**:

| cell | cert | naive | abs diff |
|---|---|---|---|
| HOMOG iid | 0.0100 | 0.0141 | **+0.0041** |
| HOMOG AR(0.90) | 0.4538 | 0.9656 | **+0.5118** |
| HOMOG GARCH | 0.0037 | 0.0017 | −0.0020 → **Turn 7: +0.0046, cert better** |
| HOMOG t(3) | 0.2680 | 0.6724 | **+0.4044** |
| MIX iid+AR | 0.0592 | 1.3159 | **+1.2567** |
| MIX 4 DGPs | 0.0435 | 0.8828 | **+0.8393** |
| MIX AR × 3n | 0.5060 | 0.9446 | **+0.4386** |
| MIX 4 DGPs × 3n | 0.2073 | 1.0619 | **+0.8546** |

**The certificate is better in 7 of 8 cells on absolute cost.** Ratios should not
have been the headline metric and are withdrawn as such.

---

## 2. Turn 6b is REFUTED — heterogeneity is not the explanation

| cell | Turn 6b (1 split) | Turn 6e (24 estimates) |
|---|---|---|
| HOMOG AR(0.90) | **−19.8%** | **+52.3% ± 2.1%** (t = 24.8) |
| HOMOG t(3) | +73.8% | +59.4% ± 1.9% (t = 31.1) |
| HOMOG GARCH | −100.0% | −22.9% ± 8.5% |
| HOMOG iid | 0.0% | +0.0041 absolute (cert better) |

Turn 6b's homogeneous AR reading was a **single-draw artefact**. Replicated, it
reverses to a large, tightly estimated advantage.

That kills the claim. Turn 6b argued *homogeneous ⇒ ~0 advantage*, with the
homogeneous-hard cells as the control. **Two homogeneous cells — AR(0.90) at
+52.3% and t(3) at +59.4% — show advantages comparable to the mixed cells.**
Homogeneity does not imply zero advantage, so threshold adaptation across
heterogeneous regimes cannot be the operative mechanism on its own.

The Turn 6b record is superseded.

---

## 3. Turn 6c is RESCUED — the dose-response is real on the absolute scale

The ratio metric was destroying the signal. On absolute cost both ladders are
**perfectly monotone**:

**Ladder 1 — spread of AR(φ) at mean 0.70, n = 400**

| sd(log m_eff) | 0.250 | 0.347 | 0.568 | 0.739 | 0.985 |
|---|---|---|---|---|---|
| abs advantage | +0.0546 | +0.1364 | +0.3535 | +0.4807 | +0.5780 |

**Ladder 2 — spread of n at φ = 0.70**

| sd(log m_eff) | 0.260 | 0.400 | 0.733 | 1.072 |
|---|---|---|---|---|
| abs advantage | +0.1119 | +0.1591 | +0.1819 | +0.1941 |

Both Spearman +1.000. Reported with **exact permutation p-values**, since
scipy's asymptotic p (0.0000) is not trustworthy at n = 4–5:

- φ-ladder, n = 5: exact two-sided p = 2/5! = **0.0167** — significant
- n-ladder, n = 4: exact two-sided p = 2/4! = **0.0833** — not significant alone
- both monotone in the same direction by chance: **p = 0.00035** one-sided

So dispersion does raise the advantage, and the effect is monotone across two
independent knobs. Turn 6c's inability to detect it was a metric failure
compounded by uncontrolled seeds, not an absence of signal.

---

## 4. Standing conclusion

> **Two things drive the certificate's advantage, and neither alone explains it.**
>
> 1. **Regime difficulty.** Homogeneous AR(0.90) (+0.51) and t(3) (+0.40) show
>    large advantages with no dispersion at all.
> 2. **Evidence dispersion.** Holding the regime fixed, advantage rises
>    monotonically with sd(log m_eff) on both ladders.
>
> Where the problem is easy — iid, GARCH at these settings — both rules cost
> almost nothing and the choice is immaterial (|Δ| ≤ 0.004).

This supersedes both Turn 6's "threshold adaptation" claim and Turn 6b's
"heterogeneity, not hardness" claim. The honest version is *hardness **and**
heterogeneity*, with the caveat that "difficulty" here is not yet decomposed —
persistence and tail weight are confounded in the AR and t(3) cells.

## 5. Carried forward

- The absolute-vs-relative metric defect should be swept for across every earlier
  result that reported a percentage advantage.
- "Difficulty" needs decomposing: is AR(0.90)'s advantage driven by persistence
  per se, or by the m_eff it induces? The φ-location sweep confounded the two.
- ~~GARCH remains the one cell where the certificate is worse~~ **Superseded by
  Turn 7:** with 2x12 replication GARCH shows +0.0046 in the certificate's
  favour, and its median paired-score m_eff is 397 of 400 -- Turn 5's '~21
  effective observations' was the VARIANCE-query score, not the paired score.
  Pairing cancels GARCH persistence, so there is no GARCH anomaly.
