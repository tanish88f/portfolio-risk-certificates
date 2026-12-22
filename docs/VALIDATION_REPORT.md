# Adversarial Validation Report

## Current regression note — 2026-09-07

The current working tree passes **156 tests** under:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -o addopts='' -q
```

This fresh run checks the expanded software suite, including changes made after
the historical snapshot below. It does **not** rerun or upgrade the Monte Carlo
evidence recorded in this report, does not validate draft protocol v0.3 on
market data, and does not establish a finance law. The package/API remains
version `0.2.0`; `configs/confirmatory.v0.3.json` is a later draft research
configuration. See `CLAIM_REGISTER.md` for the current status of each claim.

The reconstructed-foundations verifier also passes under:

```bash
PYTHONPATH=src python3 scripts/verify_foundations_reconstruction.py
```

Its deterministic checks reproduce the nonlinear-policy quadraticity failure,
block-ambiguity unboundedness, arbitrary-query Gaussian overlap identity,
economic-query representation invariance, and the selection counterexample.
The recorded numerical errors are `0.00162441` for Monte Carlo overlap,
`2.65201e-16` for risk invariance, and `2.22045e-16` for the unsupported-query
identity; selecting among 100 pointwise 95% two-sided intervals produces a
`0.920483` false-authorization probability in the analytic check.

All 13 repository JSON artifacts parse. A source distribution and wheel build
successfully, the wheel installs into an isolated target, and the installed
package exposes `DiversificationRecognition` and `recognize_diversification`.
These are engineering checks only.

## Historical v0.2 snapshot

- Date: 2026-07-19
- Concept version: DCQSL / P6-TPT 0.2
- Python: 3.13
- NumPy: 2.2.6
- SciPy: 1.16.1
- Test suite: **72 passed in 11.29 seconds** at the recorded final-validation
  snapshot; subsequent changes require a fresh run.
- Randomized property checks: 3,000 causal run-clock/count/future-invariance
  cases plus 500 future-mutation horizon-sample cases.

This is a prototype validation report, not a market backtest, preregistration,
or proof of the proposed law. Every failure below is binding.

The final `0.2.0` source distribution and wheel both built successfully. The
wheel was installed into a fresh system-site-packages virtual environment; the
installed CLI executed, the primary solvency APIs imported, and the packaged
research protocol, configurations, examples, and five JSON schemas were
present.

## 1. Large Monte Carlo battery

All cells use fixed seeds recorded in the command history. No failed replicate
was dropped.

### 1.1 Fixed-query and paired-gain intervals under iid Gaussian data

| Cell | Replicates | Observed coverage | Wilson 95% interval | Other |
|---|---:|---:|---:|---:|
| Fixed variance query, `n=400`, `p=4` | 2,000 | 93.80% | [92.66%, 94.78%] | Mean interval width 0.08273 |
| Paired variance gain, `n=350`, `p=4` | 1,500 | 93.73% | [92.39%, 94.85%] | Positive gain LCB in 100% |

Both procedures are labeled asymptotic. The nominal 95% level lies above both
Wilson intervals in this run. The paired cell's Wilson lower endpoint is also
slightly below the protocol's 92.5% minimum. Therefore the current normal/HAC
prototype does **not** pass the confirmatory coverage gate, even in its friendly
iid cell. It remains useful for mechanism testing and requires replacement or
calibration by the frozen H-CLUB/Robust H-CLUB procedures.

### 1.2 Optimizer's curse

In 1,000 iid replications with `n=80`, `p=40`, selecting the asset with the
smallest same-sample variance and then applying an ordinary pointwise 95%
interval produced only **7.6%** coverage, Wilson interval **[6.11%, 9.41%]**.

This is the central selection failure that DCQSL is designed to prevent. The
software reports `selection_valid=false` for this construction. A favorable
pointwise interval cannot be promoted after optimization.

### 1.3 Spectral null size and power

The tested screen used MP-median correction, 32 within-run independent-shift
parallel draws, 12 max-principal-angle bootstrap draws, `n=320`, `p=8`, and 100
replications per cell.

| Cell | Detection rate | Wilson 95% interval |
|---|---:|---:|
| iid identity covariance | 0/100 | [0.00%, 3.70%] |
| AR(0.97) identity covariance | 0/100 | [0.00%, 3.70%] |
| one population spike of +12 | 100/100 | [96.30%, 100%] |

These cells pass the protocol's provisional null-size and power separation
requirements. They do not replace the preregistered 1,000-replicate cells or the
raw-pipeline state-refitting bootstrap.

### 1.4 Representation and run-resampling invariance

- Across 20 anisotropic-AR seeds, the rotation-invariant covariance-score
  operator had maximum relative change **2.39e-15** and median **6.62e-16**
  after random orthogonal coordinate rotations.
- With run lengths `(1, 100)`, block length 10, and 20,000 bootstrap samples,
  the one-row episode received mass **0.0099124** versus its exact target
  **0.0099010**. The previous sampler assigned roughly one ninth of the required
  mass and was killed.
- The max-principal-angle regression rejects a five-dimensional subspace with
  four matching directions and one 90-degree error. The former average-overlap
  rule incorrectly passed it and was killed.

### 1.5 Persistent covariance-score information

For a scalar stationary AR(0.99) process, the population asymptotic squared-score
ESS ratio is

\[
\frac{1-0.99^2}{1+0.99^2}=0.01005.
\]

With `n=2,500`, lag 500, and 20 seeds, the range-restricted operator estimates
ranged from **0.00782** to **0.02653**, median **0.01631**. This demonstrates both
substantial information deflation and material finite-sample operator
uncertainty. A point estimate is not an ESS lower confidence bound.

## 2. Binding failed dependence and tail cells

The following cells use 1,000 replications, `n=400`, a fixed scalar query, true
variance one, and honest weights. `None` is the prototype's automatic HAC lag.

| DGP | Lag | Observed 95% interval coverage |
|---|---:|---:|
| AR(0.90) | automatic | 71.2% |
| AR(0.90) | 25 | 82.0% |
| AR(0.90) | 100 | 78.1% |
| GARCH(0.08, 0.90) | automatic | 41.3% |
| GARCH(0.08, 0.90) | 25 | 60.9% |
| GARCH(0.08, 0.90) | 100 | 67.6% |

An earlier tail battery, unaffected by the later serial-mean centering
correction in the iid lag-zero case, found:

| DGP | Replicates | Observed coverage |
|---|---:|---:|
| variance-scaled Student-t(5) | 1,000 | 91.7% |
| variance-scaled Student-t(3), infinite fourth moment | 1,000 | 75.9% |

These are not minor calibration misses. They prohibit use of the prototype HAC
interval as a universal certificate. `dependence_policy_validated` therefore
defaults to false, and the solvency audit cannot declare earned diversification
unless both weight-selection independence and the contract-specific
dependence/tail procedure are separately asserted and evidenced.

## 3. Red-team defects found and disposition

| Defect | Original consequence | Disposition |
|---|---|---|
| Positive-eigenvalue median treated as noise variance | Multiple false factors in pure noise | MP positive-spectrum median correction |
| MP edge called a factor test | 15–30% false-any support in some nulls | Dependence-preserving familywise shift-parallel screen |
| Selected-row block bootstrap | Conditions away state/topology uncertainty | Labeled diagnostic; raw-pipeline bootstrap required by protocol |
| Run bootstrap weighted by run length | Short episodes suppressed by about 89% | Marginal-balanced variable-block sampler |
| Average subspace overlap | One 90-degree error could pass | Smallest canonical correlation / maximum angle |
| Frobenius-average ESS | Nearly non-mixing direction hidden | Rotation-invariant generalized score operator |
| Direction sketch called worst-case | Coordinate rotation changed ESS by 15x | Full observed `svec` operator or explicit sketch label |
| Absolute solver slack | Tiny portfolios falsely repaired | Dimensionless angular constraint and normalized variables |
| Local starts missed disconnected feasible cone | Feasible repairs reported impossible | Vertices, supported rays, seeded random starts, verification |
| Penalized optimizer absolute objective tolerance | Covariance units changed optimum | Spectral objective normalization |
| Arbitrary repaired weights accepted | Forged support repair | Budget, finiteness, exposure, and nonzero verification |
| Projector error defaulted to zero | Unsupported geometry appeared certain | Missing error gives vacuous `[0,1]` interval |
| `phi` called quadratic unsupported fraction | Cross-block query omitted | Exact `psi=2*phi-phi^2` |
| QLIKE compared across different weights | Different realized targets; cash got perfect score | Fixed-query QLIKE only; ITT economic allocation endpoints |
| Cash stand-down | Risk score and variance could be gamed | Fully invested predeclared fallback |
| Pointwise risk bound reused after optimization | Severe optimizer's-curse undercoverage | Honest folds, uniform sets, or sealed-family simultaneity |
| Independent audit ingredients | Contract/basis/weight substitution | Contract and query fingerprints plus mismatch rejection |

## 4. Current scientific verdict

The conceptual upgrade survives red-team logic; the current inferential engine
does not yet validate the full law.

What is supported by this snapshot:

- the run-count combinatorics and causal implementation;
- exact `svec` query algebra and `psi` geometry;
- representation-invariant covariance-score diagnostics;
- corrected spectral negative controls in the tested cells;
- deterministic provenance and anti-substitution controls;
- the empirical fact that same-sample pointwise certification is catastrophic;
  and
- an executable, hostile, preregisterable v0.2 protocol.

What is not supported:

- finite-sample coverage under general dependence or heavy tails;
- a uniform confidence set over a continuous optimizer class;
- anytime validity over rebalances;
- raw-series full-pipeline state/bootstrap coverage;
- H-CLUB and Robust H-CLUB reference implementation parity;
- real-data economic dominance; or
- the designation of a new law of finance.

The next non-negotiable milestone is to implement source-hashed H-CLUB and
Robust H-CLUB comparators, reproduce their assumptions, achieve the v0.2
per-cell coverage gates under 1,000 hostile replications, and only then unlock
the untouched market experiment. Until that happens, P6/TPT is a rigorous
research architecture and diagnostic—not a validated investment law.
