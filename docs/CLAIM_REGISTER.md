# P6/TPT Claim Register

**Cutoff:** 2026-09-07  
**Rule:** no abstract, pitch, paper, or product may promote a claim above the
status in this register without recording the new evidence and its provenance.
The machine ledger is validated by `schemas/claim_ledger.schema.json`; semantic
checks also require unique IDs and resolvable evidence/adverse-artifact paths.

## Status vocabulary

- **ESTABLISHED-ALGEBRA:** exact under written assumptions.
- **ESTABLISHED-SOFTWARE:** protected by executable tests, not a population
  theorem.
- **SIMULATION-ONLY:** reproduced in named synthetic cells.
- **CANDIDATE:** coherent and testable, but unproved or empirically unlocked.
- **OPEN:** required work has not been completed.
- **REJECTED:** killed by counterexample, prior art, or failed validation.
- **SUPERSEDED:** once useful, but replaced by a more accurate statement.

## Live and dead claims

| ID | Claim | Status | Present evidence | What unlocks it | Kill condition |
|---|---|---|---|---|---|
| P6-001 | Asset count \(p\) is the usable dimension of portfolio optimization. | REJECTED | Identity-covariance and structured-estimator counterexamples. | Never; retain as the motivating error. | Already killed. |
| P6-002 | \(k_{\max}=\min(p,\lfloor\alpha m\rfloor,k_{\rm spectral})\) is a universal necessary portfolio rank. | REJECTED | A daily estimator escapes the horizon-overlap ESS boundary; fixed queries can be precise outside a low-rank span. | None in universal form; it may survive inside a declared estimator class. | Already killed. |
| P6-003 | Unsupported asset exposure \(\phi\) is the unsupported covariance-query fraction. | REJECTED | Exact decomposition gives \(\psi=2\phi-\phi^2\) when only \(P\Sigma P\) is supported. | None. | Already killed. |
| P6-004 | \(\psi\) should veto a portfolio even when its exact risk query is certified. | REJECTED | One-factor and identity controls show valid diversification can have high \(\psi\). | Keep as disclosure or a separately justified policy preference only. | Already killed as epistemic necessity. |
| P6-005 | Direct confidence bounds for portfolio quadratic risk are a P6 invention. | REJECTED | H-CLUB and Robust H-CLUB provide direct portfolio-risk uncertainty bounds. | None. | Prior art. |
| P6-006 | Optimizer selection can destroy pointwise covariance-risk coverage. | SIMULATION-ONLY; GENERAL PRIOR ART | Repository optimizer's-curse cell obtains 7.6% coverage for nominal 95%; post-selection/winner's-curse theory is established outside P6. | Formal portfolio-specific result and broad DGP replication. | Failure to distinguish P6 from ordinary post-selection inference. |
| P6-007 | For a jointly covered family, a selected candidate authorized only by a positive LCB controls false diversification recognition. | ESTABLISHED-ALGEBRA | Uniform-coverage implication in `THEORY.md`. | Construct a sharp, computable family for realistic portfolio classes. | If usable bounds collapse to vacuous max-norm bounds. |
| P6-008 | The exact portfolio evidence object is the quadratic query \(\operatorname{svec}(ww^\top)\), not necessarily the full covariance matrix. | ESTABLISHED-ALGEBRA; NOT ALONE NOVEL | Frobenius/svec identity and H-CLUB connection. | Demonstrate that query-local support materially improves decisions over full-matrix screens. | No incremental decisions or accuracy. |
| P6-009 | If only \(P\Sigma P\) is supported, \(\psi=2\phi-\phi^2\) is the exact unsupported Frobenius query fraction. | ESTABLISHED-ALGEBRA | Proposition and invariance tests. | None for the stated geometry. | Fails outside its declared block-support meaning; never call it risk uncertainty. |
| P6-010 | Stay covariance differs from all-start decision covariance by transition-shock and successor-regime terms of sign-indeterminate total effect. | ESTABLISHED-ALGEBRA UNDER A1–A6 | Corrected theorem and simulator checks. | Relax assumptions; measure prevalence in actual deployed methods. | MS/DCC/full-path models already account for it; scope is not all regime models. |
| P6-011 | Run topology is a fundamental information law beyond sample count, run count, and estimator choice. | REJECTED IN STRONG FORM | Exact overlap expression and probes substantially deflate topology story. | A genuine minimax result in a class where daily scaling cannot recover the target. | A uniformly better estimator escapes the boundary. |
| P6-012 | P6's current interval is universally dependence- and tail-valid. | REJECTED | Severe HAC undercoverage in AR, GARCH, and \(t_3\) cells; present robust engine remains assumption-specific. | Source-faithful methods pass preregistered coverage cells. | Any primary cell misses its frozen gate. |
| P6-013 | P6 is a novel covariance or risk estimator. | REJECTED | Paired H-CLUB uses the same score mean; comparator results show the large naïve-rule advantage is shared prior art. | None as a general claim. | Already killed. |
| P6-014 | Adaptive block inference has an incremental advantage over H-CLUB in persistent or heterogeneous evidence regimes. | SIMULATION-ONLY | Turn 8: approximately 0.06 absolute decision-cost advantage in AR and mixed cells, small sample. | Source-faithful comparators, powered replication, multiplicity correction, and locked data. | Effect vanishes or reverses in faithful/powered study. |
| P6-015 | Pairing candidate and benchmark risks can cancel common volatility dependence. | SIMULATION-ONLY; ALGEBRAIC MECHANISM PLAUSIBLE | Turn 7 GARCH paired score has median \(m_{\rm eff}\approx397/400\) despite persistent variance scores. | Formal conditions plus diverse stochastic-volatility cells and real data. | Cancellation is fragile to unequal exposures or changing betas. |
| P6-016 | Earned Diversification Credit is a useful finance measurement object distinct from estimated diversification. | CANDIDATE | Defined in the repository README and in `src/p6tpt/recognition.py`; adjacent elements exist separately in H-CLUB, safe improvement, and model-risk governance. | Axiomatic result, stakeholder validity, predictive calibration, and decision impact. | Equivalent existing construct or no changed decisions. |
| P6-017 | The Uncertified Diversification Reserve predicts risk-model failure beyond estimated gain and ordinary uncertainty controls. | OPEN | No locked real-data evidence. | Preregistered conditional calibration across multiple markets. | Coefficient/effect is null or unstable after controls. |
| P6-018 | Continuous optimizer classes admit useful selection-valid query-complexity bounds sharper than full covariance control. | OPEN | Theory identifies query-class entropy/Gaussian width as the object. | Theorem, algorithm, and numerical non-vacuity. | Bound is computationally unusable or no sharper than existing robust bounds. |
| P6-019 | P6 can control false diversification authorization over an adaptive lifetime of rebalances. | OPEN | Assurance architecture reserves an anytime-valid level; no implementation or theorem. | Predictable-policy e-process/confidence sequence handling delayed overlapping outcomes. | Only an all-refuse policy satisfies the guarantee. |
| P6-020 | P6 improves realized institutional decisions after costs. | OPEN | Synthetic decision-cost evidence only; no externally escrowed market test or prospective pilot. | Independent escrowed historical study plus prospective shadow deployment. | Fair comparator matches it or benefit comes from budget/cash/turnover mismatch. |
| P6-021 | P6 is a new law of finance. | OPEN; PROHIBITED AS CURRENT CLAIM | The architecture is coherent but major theory and external evidence are missing. | C1–C5 ladder, independent replication, necessity result, and institutional validation. | Any foundational gate fails. |
| P6-022 | For a contract-identified symmetric target set, a linear quadratic query \(\langle H,M\rangle_F\) is point identified exactly when \(H\) annihilates the span of observationally invisible target-matrix differences. | ESTABLISHED-ALGEBRA; NOT ALONE NOVEL | `FOUNDATIONS_RECONSTRUCTION.md`, Theorem 2. | Characterize the ambiguity span for economically important portfolio contracts. | Any application that substitutes sample rank for the contract-identified set without proof. |
| P6-023 | A common covariance/second-moment matrix can represent a policy family only when its risk map is quadratic; failure of two-homogeneity or the parallelogram identity disproves that representation. | ESTABLISHED-ALGEBRA; NOT ALONE NOVEL | `FOUNDATIONS_RECONSTRUCTION.md`, Theorem 1, plus deterministic nonlinear-stopping check. | Add machine-verifiable payoff-map typing for deployed policies. | Applying the primitive to candidate-specific stopping, impact, or liquidation without a common payoff basis. |
| P6-024 | The prototype converts a structurally valid paired certificate into nonnegative EDC and UDR and fails closed on malformed intervals, hashes, sample metadata, budget mismatch, or invalid authorization state. | ESTABLISHED-SOFTWARE ONLY | `recognition.py`, its JSON Schema, and 33 recognition tests including 500 randomized accounting cases. | Replace caller assertions with signed lineage and theorem/calibration-registry resolution. | Any malformed or mismatched certificate mints positive credit. |

## Priority and attribution record

The earliest visible Git commit in this repository is:

```text
54fcdbb 2026-08-21T21:28:22-05:00 Baseline: P6/TPT v0.2 as audited
```

Later commits document retractions and comparator results. This is strong
evidence of an unusually candid research process, but it does not establish a
public July priority merely because some files contain a July date.

Relevant adjacent public work includes:

- Fan, Liao, and Shi, *Risks of Large Portfolios*, Journal of Econometrics 186
  (2015), DOI `10.1016/j.jeconom.2015.02.015`;
- Fan, Han, Liu, and Vickers, *Robust Inference of Risks of Large Portfolios*,
  Journal of Econometrics 194 (2016), DOI `10.1016/j.jeconom.2016.05.008`;
- Thomas, Theocharous, and Ghavamzadeh, *High Confidence Policy Improvement*,
  ICML 2015;
- Andrews, Kitagawa, and McCloskey, *Inference on Winners*, Quarterly Journal of
  Economics 139 (2024), DOI `10.1093/qje/qjad043`;
- Bates et al., *Distribution-Free, Risk-Controlling Prediction Sets*, Journal
  of the ACM 68 (2021), and Angelopoulos et al., *Conformal Risk Control*, ICLR
  2024;
- Bi, Pinilla, and Zhu, *Certifying when decision-time information justifies
  adaptive experimentation*, arXiv:2607.27651 (2026); and
- Li, *Non-Degenerate Risk Certification for Automated Security Decisions: A
  Decision-Contract Theory*, arXiv:2608.12444 (2026).

These references mean the generic phrases “high-confidence improvement,”
“authorization,” and “decision contract” cannot carry the novelty claim. The
portfolio-specific recognition object, theorem, evidence, and institutional use
must do that work.

## How to update this register

Every status change requires:

1. a commit or archived artifact containing the frozen hypothesis;
2. exact code/data/environment provenance;
3. the result including all failed cells;
4. the independent reviewer or reproduction status;
5. the claim text newly permitted; and
6. the stronger language that remains prohibited.

No percentage, p-value, backtest, or anecdote by itself upgrades a claim to a
law.
