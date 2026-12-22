# Turn 5 — engine replacement: partial success, coverage gate FAILED

Reproduce: `PYTHONPATH=src python3 scripts/turn5_engine_benchmark.py`.
Engine: `src/p6tpt/robust_certificate.py`. 94 regressions pass.

## Verdict against the revised (decision-theoretic) acceptance criteria

| Gate | Criterion | Result |
|---|---|---|
| G1 | FPR ≤ 0.01 in every hostile cell | **PASS** (worst 0.009) |
| G2 | TPR > 0.609 | **FAIL** (worst 0.133) |
| G3 | beat naive point rule by > 2.3% | ~~SPLIT~~ **SUPERSEDED by Turn 7** — on absolute cost the certificate wins in ALL four cells (+0.039 iid, +0.305 AR, +0.005 GARCH, +0.444 t3). The iid and GARCH 'losses' were ratio artefacts. |
| G4 | coverage ≥ 90% | **FAIL** (worst 79.7%) |

The turn's own kill gate applies: *"If Robust H-CLUB cannot meet coverage,
document the failure and use it as the new baseline — P6's novelty is
governance, not the engine."* **Coverage is not met. This is recorded, not
softened.**

## What the diagnosis found before any code was written

The v0.2 HAC failure was not one problem but three, and they need different
remedies:

| DGP | Cause | Does pairing help? |
|---|---|---|
| GARCH | score persistence, but both legs share one volatility process | **Yes — 83% persistence cancelled**, coverage 54.6% → 78.4% from pairing alone |
| AR(0.90) | persistence in the *level*, inherited by both legs | **No** (−7.9%) — needs a long-run variance device |
| t(3) | score has **infinite variance** (4th moment fails) | **No, slightly worse** — no CLT interval is valid at any bandwidth |

GARCH is additionally an **information** failure, not only a method failure. The
score's ESS ratio is 0.054, so n=400 carries ≈ 21 effective observations. Batch
means reaches only ~91% even at n=20 000 (1075 effective observations), because
the score is persistent *and* right-skewed.

## Coverage (nominal 95%, n=400, 300 reps)

| DGP | v0.2 HAC | v0.3 bootstrap | withdrawn tail-safe |
|---|---|---|---|
| iid | 93.7% | 93.7% | 57.3% |
| AR(0.90) | 76.0% | **89.0%** | 71.7% |
| GARCH(.08,.90) | 79.0% | 79.7% | 51.3% |
| t(3) | 82.3% | **86.0%** | 8.0% |

Real improvement on AR (+13 points) and t(3) (+3.7). GARCH essentially unmoved.
Nothing clears 90%.

## Decision gates with an optimiser-selected candidate

The first version of this benchmark used a **fixed** candidate, which contains no
optimiser's curse and therefore no false diversification to prevent — both rules
scored FPR = 0 and the certificate could only lose on conservatism. Corrected to
select the candidate by overfitting a 50-observation fit fold.

| DGP | engine | FPR | TPR | cost | naive | advantage |
|---|---|---|---|---|---|---|
| iid | v0.3 | 0.000 | 0.827 | 0.087 | 0.003 | −2500% |
| AR(0.90) | v0.3 | 0.009 | 0.133 | 0.526 | 1.792 | **+70.6%** |
| GARCH | v0.3 | 0.000 | 0.787 | 0.107 | 0.073 | −45.5% |
| t(3) | v0.3 | 0.000 | 0.198 | 0.401 | 1.035 | **+61.3%** |

> **WITHDRAWN by Turn 6b.** The comparison below gave the naive rule the *same
> fixed g_min as the certificate* instead of tuning its threshold. With each rule
> tuned fairly on held-out data, homogeneous AR reverses from +70.6% to
> **-19.8%**. The AR conclusion is withdrawn. The t(3) result survives but for a
> different reason than stated here -- tail robustness, not dependence. See
> `TURN6B_HETEROGENEITY_RECORD.md`.

**The pattern is coherent and it is the most useful thing in this turn.** The
certificate earns its keep exactly where the naive rule is *fooled* — under
strong persistence and heavy tails the naive point rule runs a ~17% false-positive
rate, which κ = 20 punishes severely. Where the naive rule is already safe (iid,
GARCH) the certificate's conservatism is pure cost.

But note what drives the win: FPR 0.9% against naive's ~17%, at TPR 0.133 against
naive's ~0.90. The certificate is not discriminating better — it is **refusing
almost everything**, and κ = 20 makes that pay. At κ = 1 the naive rule would
dominate every cell. The advantage is a property of the declared loss function
at least as much as of the engine.

## G2 is the serious failure

The loss settlement identified false negatives as the binding constraint and set
TPR > 0.609 as the gate. Under dependence the new engine makes it **worse**:
TPR 0.133 in AR, 0.198 in t(3). Wider, better-calibrated intervals refuse more
real gains. Improving coverage and improving decision utility pulled in opposite
directions, exactly as criterion 4 anticipated — and criterion 4 is what caught it.

## Withdrawn: the heavy-tail variant

`heavy_tail_safe=True` used a block median-of-means. It is **withdrawn**. Block
median-of-means estimates the *median* of the block-mean law, not its mean; under
skew those differ. Measured on the paired score under t(3): block-mean skewness
3.55, bias −1.9% to −5.3% of target — larger than the interval width, giving **8%
coverage**. The flag is retained only so the failure stays reproducible, pinned by
`test_heavy_tail_safe_is_withdrawn_and_biased`.

## Where this leaves the programme

1. **The engine is better but not sufficient.** AR and t(3) improved materially;
   GARCH did not, and part of GARCH's failure is an information limit no
   estimator can cross at n = 400.
2. **Coverage and decision utility trade off.** Chasing G4 makes G2 worse. The
   protocol should stop treating coverage as the primary target — criterion 4
   was right.
3. **Route 2's case now rests on two declarations**, not on statistics: that
   κ ≥ 20, and that the deployment regime resembles AR/t(3) rather than iid. If
   either fails, the naive point rule with a disclosed threshold is the honest
   product.
4. **Abstention is the remaining lever.** Given ~21 effective observations under
   GARCH at n = 400, the correct response is refusing to certify at all, which is
   what the decision-contract architecture exists to do — and is the one claim in
   this project that has survived every adversarial pass.

Mandatory next comparator remains a source-hashed H-CLUB / Robust H-CLUB. This
engine is *the project's device*, not a replication of theirs, and no claim of
parity is made.
