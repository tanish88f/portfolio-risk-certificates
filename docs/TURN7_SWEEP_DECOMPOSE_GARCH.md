# Turn 7 — metric sweep, difficulty decomposition, and the GARCH anomaly

Reproduce: `PYTHONPATH=src python3 scripts/turn7_sweep_and_decompose.py`.
Absolute cost, declared π₀ = 0.50 and κ = 20, deterministic seeds,
2 pools × 12 splits per cell.

---

## T1 — Sweeping Turn 5's G3 on absolute cost

| cell | cert | naive | **naive − cert** | Turn 5 G3 reported |
|---|---|---|---|---|
| iid | 0.0113 | 0.0506 | **+0.0392** | −2500% |
| AR(0.90) | 0.4409 | 0.7461 | **+0.3052** | +70.6% |
| GARCH | 0.0281 | 0.0327 | **+0.0046** | −45.5% |
| t(3) | 0.3348 | 0.7789 | **+0.4441** | +61.3% |

**The certificate is better in all four cells.** Turn 5's G3 reported it *losing*
in iid (−2500%) and GARCH (−45.5%); both were ratio artefacts of a near-zero
denominator. The correct reading is that it wins everywhere, but by amounts that
differ by two orders of magnitude — +0.005 in GARCH against +0.444 in t(3).

That is the substantive point the ratios destroyed: **where the advantage is
small it is small in an absolutely negligible way, not negative.**

Turn 5's G3 row is superseded.

---

## T2 — Persistence and tail weight, deconfounded

AR(0.90) and t(3) confound two mechanisms. A 2×2 over
{Gaussian, t₃} innovations × {φ = 0, φ = 0.90} separates them.

| cell | med m_eff | TPR | cert | naive | **advantage** |
|---|---|---|---|---|---|
| neither (gauss, φ=0) | 400 | 0.978 | 0.0110 | 0.0189 | +0.0078 |
| persistence only | 52 | 0.317 | 0.4762 | 0.7442 | **+0.2680** |
| tails only | 400 | 0.609 | 0.2630 | 0.6657 | **+0.4027** |
| both | 51 | 0.153 | 0.5124 | 1.3825 | **+0.8701** |

```
main effect of PERSISTENCE  = +0.2602
main effect of TAILS        = +0.3949
interaction                 = +0.2072
```

Three findings:

1. **Both mechanisms are real and separable.** Neither AR(0.90) nor t(3) was
   telling the whole story.
2. **Tails matter more than persistence** (+0.395 vs +0.260). The certificate's
   single largest source of value is resistance to heavy-tailed scores, not
   dependence handling — which is notable given that dependence is what the run
   clock, the HAC bandwidth and the block bootstrap were all built for.
3. **They compound super-additively** (+0.207 interaction): together +0.870
   exceeds the sum of the parts, +0.655.

Note also how TPR collapses — 0.978 → 0.317 → 0.609 → 0.153. The certificate's
advantage under difficulty comes from refusing far more, which κ = 20 rewards.
At small κ this reverses, as the loss settlement established.

For real-world applicability this matters: **equity returns are heavy-tailed
much more reliably than they are strongly persistent in the paired score.** The
tail channel is the one likely to transfer.

---

## T3 — There is no GARCH anomaly

The premise was that GARCH is information-starved (~21 effective observations,
Turn 5) and that abstention is the right response. **Both halves are wrong, for
one reason.**

| | med m_eff | TPR | cert | naive | abstain-rule | always-fallback |
|---|---|---|---|---|---|---|
| GARCH | **397** | 0.975 | 0.0281 | 0.0327 | 0.0281 | 0.5000 |
| AR(0.90) reference | 52 | 0.281 | 0.4469 | 0.9229 | 0.4663 | 0.5000 |

**Median m_eff in GARCH is 397 out of n = 400, not 21.** Turn 5's figure was
measured on the *variance-query* score `x²`, which is strongly persistent under
GARCH. The **paired** score `(v'x)² − (w'x)²` is not: both legs are driven by
the same volatility process, so pairing cancels it — the 83% persistence
reduction Turn 5 itself measured. The paired score is essentially
unautocorrelated under GARCH.

Consequences:

- **The certificate is not impaired in GARCH.** TPR 0.975, cost 0.0281, and it
  beats the naive rule.
- **Abstention is not warranted.** The cost-optimal abstention rate chosen on
  calibration data is **0.0%**, and the abstain-rule cost equals the plain
  certificate cost exactly.
- **Blanket abstention would be catastrophic**: always-fallback costs 0.5000,
  eighteen times the certificate's 0.0281. The prediction that a GARCH-like
  state should "refuse to certify" is refuted — refusing there destroys value.
- Turn 6e's "GARCH −22.9%" was likewise a ratio artefact; the absolute
  difference is +0.0046 **in the certificate's favour**.

The Turn 5 coverage failure in GARCH (79.7%) is real but **decision-irrelevant**:
the gain signal is large relative to the interval error, so a miscalibrated
interval still yields the right accept/reject call.

### Abstention reconciled with Turn 6d

Turn 6d found step abstention better by 0.0309; here it is *worse* by 0.019 in
homogeneous AR(0.90) and neutral in GARCH. These agree once stated properly:
**abstention needs m_eff variation to select on.** Turn 6d's pool spanned
φ ∈ {0, 0.5, 0.8, 0.95} × n ∈ {150, 400, 900}; these cells are homogeneous, so
there is nothing for an evidence floor to discriminate. Abstention is a
*heterogeneity* tool, and the earlier finding stands only for heterogeneous pools.

---

## Standing summary after Turn 7

> The certificate beats a fairly tuned naive rule in **every** regime tested, on
> absolute cost. The margin is driven by **tail weight (+0.395) more than
> persistence (+0.260)**, with a super-additive interaction (+0.207). Where the
> problem is easy the margin is negligible but still positive (+0.005 to +0.039).
> Abstention helps only when evidence supply actually varies across origins.

Superseded by this record: Turn 5 G3's iid and GARCH rows, Turn 6e's GARCH row,
and the premise that GARCH warrants abstention.
