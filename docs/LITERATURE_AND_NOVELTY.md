# P6/TPT Decision-Contract Quadratic Support — Literature and Novelty Boundary

## Bottom-line verdict

The current project does **not** yet establish a new law of finance. It defines a
serious candidate research program at the intersection of portfolio-risk
inference, regime- and horizon-conditioned sampling, high-dimensional
covariance estimation, robust optimization, and sequential governance. Nearly
every ingredient already has strong prior art. Generic high-confidence
improvement over a fallback and decision-contract authorization also have direct
precedents outside portfolio finance. The potentially original object is
therefore narrower: a portfolio-specific **recognition measure** for how much
optimizer-selected diversification may be booked under the exact traded
contract, together with its uncertainty reserve, expiry, and sequential ledger.

The decisive correction is that the primary inferential object is not an
asset-space rank. For a portfolio `w`, the covariance claim actually consumed
by the decision is the quadratic query

```text
R_Sigma(w) = w' Sigma w
E_t(w)     = w' (Sigma_hat_t - Sigma_t) w
           = <Sigma_hat_t - Sigma_t, ww'>_F.
```

Thus the natural support space is the symmetric-matrix space `Sym(p)`, and the
query is `svec(ww')`; `svec` must scale off-diagonal entries by `sqrt(2)` so that
Euclidean and Frobenius inner products agree. A rank budget in asset space may
be a useful conservative screen, but it is not the law and cannot, by itself,
certify a portfolio-risk query.

For empirical work, target typing comes first. A forward squared payoff directly
targets the second-moment matrix `K = E[YY']`; covariance additionally requires
`Sigma = K - mu mu'` and a separate mean-uncertainty argument. The quadratic
query and identification geometry apply to either declared symmetric target,
but evidence for one may not be relabelled as evidence for the other.

The closest direct precedent is Fan, Liao, and Shi's
[H-CLUB](https://doi.org/10.1016/j.jeconom.2015.02.015), which constructs a
high-confidence upper bound for
`|w'(Sigma_hat-Sigma)w|` in large portfolios. Fan, Han, Liu, and Vickers'
[Robust H-CLUB](https://doi.org/10.1016/j.jeconom.2016.05.008) extends this
idea to heavy-tailed elliptical returns under mixing conditions using
rank/quantile covariance estimators and a circular block bootstrap. It also
develops a data-splitting route that permits a random, data-estimated portfolio
under stated conditions. Therefore P6/TPT must not claim to have invented
portfolio-level covariance-error certificates, high-confidence risk bounds,
dependence-aware risk inference, robust risk inference, or sample splitting for
data-dependent weights.

The strongest literature-safe thesis as of 2026-09-07 is:

> Decision-Contract Quadratic Support is a falsifiable proposal for measuring
> the **Earned Diversification Credit** of an optimizer-selected quadratic risk
> reduction under a causal state/horizon/mandate contract, and for carrying the
> remainder as an explicit Uncertified Diversification Reserve. Its novelty, if
> established, is the finance-specific recognition object, a non-vacuous
> selection/sequential guarantee, and incremental empirical content—not generic
> authorization, covariance cleaning, PCA rank selection, regime conditioning,
> robust optimization, or portfolio-risk inference separately.

No priority claim should be made from this targeted review. A publication must
add a reproducible systematic search, forward and backward citation tracing,
and an expert review of finance, statistics, econometrics, and operations-
research literatures.

## 1. The corrected scientific object

### 1.1 A decision contract, not a generic covariance matrix

Let `D_t` declare, before observing outcomes:

- the information filtration and decision time;
- the causal state label and state-survival convention;
- the return definition and holding horizon;
- the investable universe and missing-data rule;
- the covariance estimator and structural assumptions;
- the feasible portfolio class, leverage, turnover, and trading constraints;
- the confidence level and repeated-monitoring policy; and
- the loss tolerance that makes a risk claim decision-useful.

The target is then `Sigma_t(D_t)`, not an unconditional covariance matrix whose
meaning is silently changed during the backtest. For survivor-conditioned
within-run sampling, `Sigma_t(D_t)` is not the same object as the covariance of
a position held through a state transition. That mismatch is a scope boundary,
not a small-sample nuisance.

### 1.2 Confidence support belongs in `Sym(p)`

The rigorous primitive is a set `C_t(D_t)` satisfying a declared coverage
statement for `Sigma_t(D_t)`. Its decision-specific radius is

```text
rad_t(w; D_t)
  = sup_{Sigma in C_t(D_t)} |<Sigma - Sigma_hat_t, ww'>_F|.
```

For a tolerance `tau_t(w)`, the authorized portfolio set is

```text
A_t = {w in W_t : rad_t(w; D_t) <= tau_t(w)}.
```

This construction is already recognizably related to confidence-region robust
portfolio optimization. Goldfarb and Iyengar's
[robust portfolio selection](https://doi.org/10.1287/moor.28.1.1.14260)
connects uncertainty structures to statistical confidence regions and derives
tractable robust formulations. The possible P6/TPT distinction is therefore
not the max-min operation or the ambiguity set. It is the attempt to build and
expire the set from causal run topology, horizon legality, dependence, and the
specific live mandate, then expose that evidence ledger to governance.

### 1.3 Selection validity is mandatory

A pointwise interval for a fixed `w` does not automatically cover a portfolio
chosen to minimize the same sample's estimated risk. At least one of the
following must be proved or enforced:

1. **Honest certification:** choose `w` on one data fold and certify its risk on
   an independent or conditionally honest fold.
2. **Simultaneous certification:** construct `C_t` or a bound valid uniformly
   over the predeclared feasible class `W_t`.
3. **Selection-aware resampling:** rerun the entire state, covariance, support,
   and optimization pipeline inside every valid resample.
4. **Anytime-valid certification:** use a confidence sequence or an explicit
   alpha-spending/e-process construction when the system is monitored and
   acted on repeatedly.

The gross-exposure inequality

```text
sup_{||w||_1 <= G} |w'(Sigma_hat-Sigma)w|
    <= G^2 ||Sigma_hat-Sigma||_max
```

is a simple simultaneous, hence selection-valid, route—although often a very
conservative one. Fan, Zhang, and Yu's
[gross-exposure theory](https://doi.org/10.1080/01621459.2012.682825) already
uses this mechanism to control error accumulation for empirically selected
large portfolios. H-CLUB is much sharper for a declared risk query; the
original paper also treats estimated weights under convergence conditions, and
Robust H-CLUB explicitly studies a data-splitting construction for random
weights. P6/TPT must improve on these exact benchmarks rather than compare only
with covariance estimators.

### 1.4 The rank clock is a proxy, not an inferential identity

The proposed supply screen

```text
n_c(h) = sum_j max(0, L_j - h + 1)
m_c(h) = rho_c(h) n_c(h)
k_max  = min(p, floor(alpha m_c(h)), k_spectral)
```

has three distinct pieces:

- `n_c(h)` is an exact combinatorial count for wholly contained windows of a
  declared run-survival estimand;
- `m_c(h)` is an estimator- and loss-dependent information proxy, not a generic
  sample size and not a covariance rank; and
- `k_max` is a policy budget for an asset-space spectral model, not a universal
  bound on the number of estimable quadratic queries.

A diagonal or identity covariance can support useful diversification without
any distinguished principal-component orientation. Conversely, a statistically
detectable spike can have an eigenvector too unstable for a levered decision.
A fixed honest portfolio's scalar process `(w'r_t)^2` may be estimable even when
`p` greatly exceeds the number of observations. These counterexamples rule out
the literal claim that usable portfolio dimension always equals `k_max`.

### 1.5 Asset geometry does not equal covariance-query geometry

Let `P` project onto an asset-space supported span and `Q=I-P`. The existing
allocation diagnostic is

```text
phi_perp(w) = ||Qw||_2^2 / ||w||_2^2.
```

It is scale-free and basis-invariant, but it measures portfolio-vector energy,
not the unsupported fraction of the covariance query `ww'`. If only the
`P Sigma P` block is certified, then the Frobenius query fraction outside that
block is exactly

```text
psi_perp(w)
  = 1 - ||Pww'P||_F^2 / ||ww'||_F^2
  = 1 - (1 - phi_perp(w))^2
  = 2 phi_perp(w) - phi_perp(w)^2.
```

The `2 phi - phi^2` term includes the two cross blocks `Pww'Q` and `Qww'P`.
Reporting `phi` as though it were the unsupported covariance-query share
understates the geometry. Even `psi` remains a geometric proxy: economic risk
depends on uncertainty radii in those blocks, not energy alone.

The corrected product therefore needs three separate ledgers:

| Ledger | Object | Status |
|---|---|---|
| Information supply | `n_c(h)`, dependence adjustment, `k_max` | Conservative screening proxy |
| Query geometry | `phi_perp`, `psi_perp`, absolute `||Qw||`, gross exposure | Exposure diagnostic |
| Risk uncertainty | `rad_t(w;D_t)` or a uniform upper bound | Actual decision certificate |

The first two may govern only when a theorem links them to the third under
explicit assumptions.

## 2. Established prior art that bounds the novelty claim

### 2.1 Direct inference for portfolio covariance risk

- Fan, Liao, and Shi,
  [“Risks of Large Portfolios”](https://doi.org/10.1016/j.jeconom.2015.02.015),
  *Journal of Econometrics* 186 (2015), 367–387: limiting distributions and
  H-CLUB bounds for portfolio-risk estimation using sample and factor-based
  covariance estimators in high dimensions.
- Fan, Han, Liu, and Vickers,
  [“Robust Inference of Risks of Large Portfolios”](https://doi.org/10.1016/j.jeconom.2016.05.008),
  *Journal of Econometrics* 194 (2016), 298–308: rank- and quantile-based risk
  estimation, circular block bootstrap, heavy-tailed elliptical models, mixing
  dependence, and a data-splitting result for random portfolio weights.

These papers establish the direct risk-query route. A P6/TPT certificate that
merely applies a HAC standard error to `(w'r_t)^2` is a useful implementation,
not a new principle. A credible contribution must show why the causal contract,
run selection, adaptive optimization, and support-expiry problem requires a new
theory or produces new, benchmark-beating information.

### 2.2 Covariance cleaning, RMT, and factor/subspace estimation

- Ledoit and Wolf's
  [nonlinear shrinkage for portfolio selection](https://doi.org/10.1093/rfs/hhx052)
  is asymptotically optimal for its declared large-dimensional portfolio loss.
  Their analytical nonlinear shrinkage work and related estimators make
  covariance spectra numerically stable without claiming that every direction
  is causally state-supported.
- Laloux et al.'s
  [random-matrix filtering](https://doi.org/10.1103/PhysRevLett.83.1467),
  the spiked-covariance phase transition of
  [Baik, Ben Arous, and Péché](https://doi.org/10.1214/009117905000000233),
  and optimal eigenvalue shrinkage of
  [Donoho, Gavish, and Johnstone](https://doi.org/10.1214/17-AOS1601)
  establish noise-bulk behavior, detectability limits, and shrinkage theory.
- Bai and Ng's
  [factor-number criteria](https://doi.org/10.1111/1468-0262.00273),
  Onatski's
  [edge-distribution estimator](https://doi.org/10.1162/REST_a_00043), and
  Ahn and Horenstein's
  [eigenvalue-ratio estimators](https://doi.org/10.3982/ECTA8968) show that
  factor count is an established inferential problem.

P6/TPT is not the discovery that `p/n` matters, that sample eigenvalues are
biased, that bulk eigenvectors are unstable, or that covariance matrices need
regularization. A full-rank cleaned estimate can still lack a contract-specific
confidence certificate; equally, lack of a stable PCA orientation does not
prove the covariance direction economically false.

### 2.3 Eigenspace-aware portfolio construction

- Zhao, Chakrabarti, and Muthuraman's
  [bounded-noise portfolio](https://doi.org/10.1287/opre.2019.1858)
  separates well-estimated signal eigenvectors from poorly estimated noise
  eigenvectors, studies a signal-only portfolio, and prices/bounds the noise
  space. It is the closest static construction comparator.
- Pedersen, Babu, and Levine's
  [Enhanced Portfolio Optimization](https://doi.org/10.1080/0015198X.2020.1854543)
  downweights noisy problem portfolios in principal-component coordinates.
- Goldberg, Gurdogan, and Kercheval's
  [strategy-specific eigenvector shrinkage](https://doi.org/10.1007/s00780-025-00566-4)
  makes eigenspace estimation conditional on the optimizer's constraint
  subspace.

Consequently, `||Qw||`, a signal-only restriction, or a quadratic noise-space
penalty is not novel. The proposed distinction is that `Q`, its uncertainty,
and its expiry would be generated by a causal state/horizon decision contract
and subordinated to a direct, selection-valid risk certificate.

### 2.4 Robust optimization, norm constraints, and uniform error control

- Goldfarb and Iyengar's
  [confidence-region robust portfolios](https://doi.org/10.1287/moor.28.1.1.14260)
  establish tractable optimization under parameter uncertainty sets.
- Jagannathan and Ma,
  [“Risk Reduction in Large Portfolios”](https://doi.org/10.1111/1540-6261.00580),
  show why apparently wrong weight constraints can improve realized risk.
- DeMiguel et al.'s
  [portfolio-norm constraints](https://doi.org/10.1287/mnsc.1080.0986) and Fan,
  Zhang, and Yu's
  [gross-exposure constraints](https://doi.org/10.1080/01621459.2012.682825)
  control estimation-error amplification and supply strong selection-aware
  baselines.

P6/TPT cannot claim that uncertainty should constrain weights, that leverage
amplifies covariance error, that confidence sets should enter optimization, or
that a uniform risk-error bound is new.

### 2.5 Dynamic, regime-conditioned, and horizon-dependent risk

- Engle's [DCC](https://doi.org/10.1198/073500102288618487) and Pelletier's
  [regime-switching covariance model](https://doi.org/10.1016/j.jeconom.2005.01.013)
  establish time-varying and regime-varying correlation/covariance estimation.
- Ang and Bekaert's
  [international regime-switching allocation](https://doi.org/10.1093/rfs/15.4.1137)
  and Guidolin and Timmermann's
  [asset allocation under multivariate regime switching](https://doi.org/10.1016/j.jedc.2006.12.004)
  establish regime-dependent portfolio choice.
- De Longis, Happersberger, Hixon, Lian, and Nolte's 2026
  [Regime-Aware Risk Parity](https://doi.org/10.3905/jpm.2026.1.818) conditions
  the covariance matrix on macroeconomic and market regimes and reports more
  precise ex-post risk control. It is a mandatory current comparator, not a
  peripheral citation.
- Hansen and Hodrick's
  [overlapping-observation inference](https://doi.org/10.1086/260910) and Newey
  and West's
  [HAC estimator](https://doi.org/10.2307/1913610) establish that overlapping
  horizons alter sampling uncertainty.

The exact within-run count may be a clean engineering primitive, but it does
not make regime conditioning, horizon-specific covariance, or dependence
deflation new. The research question is whether run topology contains
incremental information about *decision-valid uncertainty* after strong
conditional covariance and duration/regime baselines are included.

### 2.6 Hierarchical and non-inverting alternatives

López de Prado's
[Hierarchical Risk Parity](https://doi.org/10.3905/jpm.2016.42.4.059) uses
clustering and recursive allocation rather than direct covariance inversion.
It does not deliver the proposed contract-specific certificate, but it can
avoid the very error amplification P6/TPT targets. HRP, `1/N`, volatility
targeting, factor portfolios, and constrained minimum variance remain economic
comparators; defeating only the unconstrained sample Markowitz portfolio proves
almost nothing.

### 2.7 Sequential, uniform, and conformal risk control

Howard, Ramdas, McAuliffe, and Sekhon's
[time-uniform confidence sequences](https://doi.org/10.1214/20-AOS1991)
provide nonasymptotic coverage uniformly over time, allow arbitrary stopping,
and include matrix-martingale and covariance-estimation applications. They are
the correct conceptual benchmark when a live support certificate is inspected
repeatedly or allowed to trigger trading.

Angelopoulos et al.'s
[Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)
controls expected monotone losses under its calibration assumptions. It is a
useful adjacent design pattern, not an off-the-shelf solution for overlapping,
state-selected financial time series. Exchangeability or online guarantees
must be established for the exact data-generating and decision protocol; the
word “conformal” cannot manufacture conditional validity.

P6/TPT may contribute a finance-specific synthesis of selection validity,
stopping validity, and causal run/horizon sampling. It cannot claim to invent
uniform inference, confidence sequences, alpha spending, conformal risk
control, or covariance confidence sets.

### 2.8 High-confidence improvement, winner correction, and decision contracts

Thomas, Theocharous, and Ghavamzadeh's
[High Confidence Policy Improvement](https://proceedings.mlr.press/v37/thomas15.html)
already authorizes a proposed policy only when it clears a user-declared
performance and confidence threshold. Andrews, Kitagawa, and McCloskey's
[Inference on Winners](https://doi.org/10.1093/qje/qjad043) directly treats
confidence intervals after choosing the apparently best option. Learn-then-test
and risk-controlling prediction-set work likewise calibrate data-dependent
actions against explicit risk limits.

Two 2026 preprints make the generic naming boundary especially important. Bi,
Pinilla, and Zhu's
[OPAL framework](https://arxiv.org/abs/2607.27651) uses a precommitted contract,
baseline-relative authorization, and a non-degeneracy requirement in adaptive
experimentation. Li's
[decision-contract theory for automated security decisions](https://arxiv.org/abs/2608.12444)
explicitly develops decision contracts, abstention, and non-degenerate risk
certification. These are outside finance, but they mean P6 cannot claim the
generic invention of “decision contracts,” “authorization,” or “safe
improvement.”

The remaining research opportunity is to show that finance has a distinct
recognition problem: estimated covariance offsets create diversification credit
in risk budgets, leverage, capital, and governance, and that credit can be
measured at the optimizer-selected quadratic query. P6 must establish that
translation rather than rely on generic assurance vocabulary.

### 2.9 Existing governance of model and diversification risk

The Federal Reserve's current
[SR 26-2 model-risk guidance](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
and the PRA's
[SS1/23](https://www.bankofengland.co.uk/prudential-regulation/publication/2023/may/model-risk-management-principles-for-banks-ss)
already require risk-based model governance, validation, mitigants, monitoring,
and use-sensitive controls. EIOPA's
[2024 comparative study](https://www.eiopa.europa.eu/publications/comparative-study-diversification-internal-models_en)
shows that diversification modelling materially affects capital and that
different aggregation models generate sizeable dispersion for similar business
profiles. Basel's risk-factor modellability framework is another close
institutional analogy.

P6 is not a substitute for any of these regimes and must never imply regulatory
endorsement. The product hypothesis is that a query-specific diversification
credit and evidence passport can make their general principles concrete for a
portfolio decision.

## 3. What may still be new: hypotheses, not facts

The following propositions are the defensible candidate contributions. None is
established merely by defining the metric or implementing the package.

### Hypothesis A — portfolio diversification recognition

The statistically recognizable part of optimizer-reported diversification is
the positive portion of a selection-valid lower confidence bound on the exact
net candidate-versus-benchmark risk reduction. The remaining reported benefit
is an Uncertified Diversification Reserve. These quantities should predict
decision failure and map to governance use better than an estimator-level model
approval alone.

### Hypothesis B — the run/horizon module has conditional value

After matching valid rows, run count, dependence, daily-estimator alternatives,
and full-path Markov-switching/DCC forecasts, causal run age, transition
occupancy, and execution timing may retain incremental information about the
uncertainty of the traded horizon-specific query. The earlier strong claim that
run topology itself is a fundamental information law is rejected; this narrower
hypothesis must earn its place by ablation.

### Hypothesis C — decision assurance adds value beyond a direct interval

Contract binding, selection scope, comparable risky budget, transition
semantics, expiry, family-error accounting, and fallback discipline should
predict and prevent invalid use beyond a direct H-CLUB-style interval alone.
Dimension supply, spectral stability, `phi`, and `psi` are disclosures unless a
separate theorem makes them valid gates for the exact query.

### Hypothesis D — support governance has economic value after cleaning

A recognition/authorization overlay should improve realized mandate loss when placed on top of a
strong covariance estimator such as nonlinear shrinkage, after matching risky
budget, gross exposure, turnover, concentration, transaction costs, and
abstention opportunity cost. Otherwise the result is covariance regularization
or generic risk reduction, not a new law.

### Hypothesis E — the audit has ex-ante incremental content

Frozen EDC/UDR and passport variables must predict subsequent risk-forecast
error and oracle regret after controlling for H-CLUB/Robust-H-CLUB width, effective rank,
condition number, `p/n`, gross exposure, concentration, turnover, state
probabilities, regime duration, and estimator family. If the audit is only a
relabeling of those quantities, its governance language is product design, not
a research discovery.

## 4. Falsifiable claims and required kill tests

### 4.1 Statistical validity

1. **Pointwise coverage:** for fixed honest weights, the direct risk radius
   achieves nominal coverage under iid, serially dependent, heavy-tailed,
   overlapping-horizon, and fragmented-run designs where its assumptions hold.
2. **Post-optimization coverage:** coverage remains valid for the actually
   selected portfolio through honest folds, uniform bounds, or full-pipeline
   resampling. Pointwise HAC coverage is not enough.
3. **Repeated-use coverage:** live monitoring controls cumulative error through
   a confidence sequence or a predeclared finite-horizon multiplicity policy.
4. **Spectral size:** the spectral gate controls false support under iid noise,
   anisotropic temporal dependence, heavy tails, and `p>n`; an uncalibrated
   Marchenko–Pastur edge is not a level-controlled test.
5. **Projector coverage:** reported eigenspace uncertainty covers the population
   projector under the exact null and alternative classes claimed.

Failure of any claimed coverage result converts the corresponding output from
a certificate into a heuristic score.

### 4.2 Mechanism identification

The full method must defeat all of these ablations with parameters frozen:

- no run/horizon clock;
- no dependence deflation;
- no spectral diagnostic;
- no query-risk certificate;
- no query-geometry disclosure;
- static rank-capped PCA;
- randomized run boundaries matched on occupancy and run-length distribution;
- randomized or rotated support subspaces;
- transition-inclusive rather than survivor-conditioned sampling; and
- no structural-support ledger.

Matched fragmentation experiments must hold total observations, dependence,
state occupancy, and covariance constant. Otherwise a “run effect” is merely a
sample-size or regime-composition effect.

### 4.3 Mandatory external comparators

At minimum, the locked study must include:

1. portfolio-optimal nonlinear shrinkage and a dependence-consistent RMT
   cleaner;
2. H-CLUB and Robust H-CLUB, including the random-weight data-splitting route;
3. Zhao–Chakrabarti–Muthuraman bounded-noise and signal-only portfolios;
4. Goldfarb–Iyengar confidence-region robust optimization;
5. gross-exposure/norm-constrained minimum variance;
6. DCC or a regime-switching covariance model and 2026 Regime-Aware Risk
   Parity;
7. HRP, volatility targeting, factor portfolios, and `1/N`; and
8. the exact no-run and no-null/query-control ablations.

Every comparator must receive the same universe, information filtration,
holding horizon, target risky budget, leverage limits, turnover constraint,
cost model, execution lag, and tuning budget.

### 4.4 Negative controls that the theory must survive

- **Identity/diagonal covariance:** the system must not infer “no support” just
  because no distinguished PCA directions exist. Correctly declared structural
  support should preserve diversification.
- **Fixed honest portfolio:** direct scalar risk inference should work without
  requiring an asset-space rank story. If it does, the rank cap is not the
  primitive.
- **No signal:** false authorization must be controlled under cross-sectionally
  isotropic but strongly autocorrelated returns.
- **Known factor model:** separately validated factor and idiosyncratic
  structure must enter the structural ledger rather than being discarded by a
  data-only spectral cap.
- **Transition shock:** survivor-conditioned support must fail visibly when
  transition risk dominates. It may not be advertised as coverage of the
  transition-inclusive mandate.
- **Cash/fallback gaming:** abstention must use a predeclared benchmark fallback
  or charge its full opportunity cost. A method cannot win variance or QLIKE by
  quietly holding cash.

### 4.5 Classification rule

The “law” language is rejected if any of the following holds:

- a direct H-CLUB/Robust-H-CLUB-style bound explains all audit content;
- nonlinear shrinkage, bounded-noise, gross constraints, or regime-aware risk
  parity matches the full method after fair risk-budget and cost matching;
- the run/horizon module has no incremental value after daily estimators and
  full-path regime models;
- post-selection or repeated-use coverage is materially below nominal;
- gains arise only from lower gross exposure, higher cash, greater
  concentration, or lower turnover;
- EDC/UDR has no incremental content beyond the direct interval and ordinary
  model-use governance;
- the method rejects valid identity/diagonal/factor diversification; or
- the rule requires material retuning by universe, era, or outcome sample.

In those cases P6/TPT remains potentially useful covariance-risk engineering,
but it is not a new empirical law.

## 5. Prohibited claims

Until the relevant theorems and locked tests exist, do not write that:

- P6/TPT is the first portfolio-risk uncertainty certificate;
- P6/TPT is the first method for data-dependent or robust portfolio-risk
  inference;
- usable dimension universally equals `k_max`;
- effective sample size is covariance rank;
- a cleaned full-rank matrix manufactures observations;
- a spectral-bulk direction is economically nonexistent or risk-free;
- top principal components are the only genuine risks;
- `phi_perp` is the unsupported fraction of covariance risk;
- a pointwise interval remains valid after optimizing on the same observations;
- state conditioning is causal when labels use future smoothing or completed
  run information;
- survivor-conditioned covariance certifies transition-inclusive holding risk;
- `alpha`, `rho`, `b`, a block length, or a spectral threshold is universal;
- better Sharpe, lower variance, or a favorable backtest establishes a law; or
- “false diversification” is an accepted theorem rather than the project's
  label for estimated risk reduction unsupported by the declared evidence.

## 6. Publication-safe novelty statement

> We study a Decision-Contract Quadratic Support architecture for portfolio
> risk. For the optimizer-selected candidate and a comparable benchmark, the
> method defines net diversification under the actual state, horizon, execution,
> and mandate; computes a selection-valid lower confidence bound for that exact
> quadratic contrast; recognizes only the positive covered portion as Earned
> Diversification Credit; and records the remainder as an Uncertified
> Diversification Reserve with explicit expiry and fallback. Existing work
> already establishes covariance cleaning, high-confidence portfolio-risk
> bounds, robust optimization, post-selection inference, safe policy
> improvement, decision contracts, and general model-risk governance. Our claim
> is therefore the incremental validity, predictive content, and institutional
> usefulness of this finance-specific recognition system. We predeclare tests
> under which it reduces to prior-art inference or governance rather than a new
> principle.

That is the maximum defensible claim today. The revolutionary version is not a
larger slogan. It is a theorem proving contract- and selection-valid risk
authorization, plus hostile evidence that the same frozen mechanism transports
across regimes, horizons, universes, and estimators while defeating its closest
direct precedents.
