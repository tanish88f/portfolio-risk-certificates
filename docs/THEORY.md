# Decision-Contract Quadratic Support Law

## 0. Status and canonical statement

P6/TPT began as an asset-rank law. That version is false as a general statement.
A fixed diversified portfolio can have accurately estimable variance even when it
lies almost entirely outside any stable sample-PC span; conversely, a stable
eigenvector does not make its eigenvalue precise. The mathematically defensible
primitive is the portfolio's covariance **query**, not its asset-space occupancy.

The upgraded research hypothesis is the **Decision-Contract Quadratic Support
Law (DCQSL)**:

> A portfolio may claim diversification relative to a benchmark only when the
> reduction in the actual quadratic-risk query, under the actual information,
> horizon, state, stopping, execution, and feasible-set contract, exceeds a
> selection-valid uncertainty charge. An optimizer must not convert an
> unidentifiable covariance contrast into reported risk reduction.

This is a candidate law and governance architecture, not an established theorem.
High-confidence bounds for portfolio risk already exist in H-CLUB and Robust
H-CLUB. Candidate novelty lies in decision-contract conditioning, run-aware
covariance information, post-optimization validity, paired gain certification,
sequential governance, and an auditable provenance ledger. The precise novelty
boundary is in `LITERATURE_AND_NOVELTY.md`.

The former quantities

\[
k_{\max,t}=\min\{p,\lfloor\alpha m_t\rfloor,k_{\rm spectral,t}\},
\qquad
\phi_\perp(w)=\frac{\|Q_tw\|^2}{\|w\|^2},
\]

remain useful diagnostics and sufficient controls in special ambiguity models.
They are not the fundamental risk certificate.

## 1. The decision contract is part of the estimand

Let \((\mathcal F_t)\) be the information filtration. A certificate is indexed
by an immutable contract

\[
\mathcal D_t=
(\mathcal F_t,\mathcal U_t,\mathcal A_t,h,\pi,\tau,C,\mathcal P,\delta),
\]

where:

- \(\mathcal U_t\) is a canonical payoff universe and metric;
- \(\mathcal A_t\) is the feasible portfolio class;
- \(h\) is the maximum horizon;
- \(\pi\) is the rebalance and execution policy;
- \(\tau\) is a stopping or transition rule;
- \(C\) is a causal state algorithm;
- \(\mathcal P\) defines the payoff aggregation; and
- \(\delta\) is the family error budget.

Data vintage, universe mapping, state algorithm, estimator, feasible set, and
payoff code are hashed. A change to any one creates a new contract. Evidence
does not silently transfer between contracts.

### 1.1 Exact payoff semantics

The protocol must select one target, for example:

1. summed log returns;
2. constant-dollar daily-rebalanced P&L;
3. compounded buy-and-hold simple return; or
4. stopped additive P&L including exit costs.

Simple returns cannot merely be summed and called a buy-and-hold return.

For a stopped additive contract, a representative payoff is

\[
Y_{t,h}^{\pi}
=\sum_{j=1}^{\min(h,\tau_t)}r_{t+j}^{\pi}
-K_{t,\tau_t}^{\rm exit}.
\]

The return that reveals a state change is normally borne before the portfolio
can exit. A survivor-only covariance is deployable only if the triggering shock
is excluded by an enforceable execution contract or was predictable before the
affected return. Otherwise the stopped or transition-inclusive payoff is the
target.

### 1.2 Conditional targets and run age

The within-run target

\[
\Sigma_{c}^{\rm stay}(h)
=\operatorname{Cov}(Y_{s,h}\mid C_s=\cdots=C_{s+h-1}=c)
\]

differs from the live target

\[
\Sigma_{c,a}^{\rm live}(h)
=\operatorname{Cov}(Y_{t,h}^{\pi}\mid C_t=c,A_t=a,\mathcal F_t),
\]

where \(A_t\) is current run age. Pooling all contained historical windows
weights long episodes by \(L-h+1\). It therefore targets a length-biased
historical experiment unless regenerative assumptions, run-age reweighting, or
an explicit model connects it to the live decision.

## 2. The primitive lives in covariance-parameter space

Let \(\operatorname{svec}:\mathrm{Sym}_p\to\mathbb R^{p(p+1)/2}\)
place diagonal entries unchanged and multiply off-diagonals by \(\sqrt2\).
Then it is an isometry:

\[
\langle A,B\rangle_F
=\operatorname{svec}(A)^\top\operatorname{svec}(B).
\]

For nonzero weights \(w\), define

\[
a(w)=\operatorname{svec}(ww^\top),
\qquad
\theta=\operatorname{svec}(\Sigma).
\]

Portfolio variance is the scalar query

\[
R_\Sigma(w)=w^\top\Sigma w=a(w)^\top\theta.
\]

Plain `vech(ww')` is not the Euclidean dual unless off-diagonal coefficients
are adjusted. The query for diversification gain relative to benchmark \(v\)
is

\[
d(w,v)=\operatorname{svec}(vv^\top-ww^\top),
\]

with true gain

\[
G_\Sigma(w;v)=v^\top\Sigma v-w^\top\Sigma w=d(w,v)^\top\theta.
\]

The distinction matters: one scalar query may be accurately estimable even when
the full covariance matrix is not.

## 3. Risk support is a confidence set, not a rank

Let \(\widehat\Sigma_t\) be any central estimator and let
\(\mathcal C_t(\mathcal D_t)\) be a confidence or ambiguity set for the exact
contract target. Define

\[
R_t^-(w)=\inf_{\Sigma\in\mathcal C_t}w^\top\Sigma w,
\qquad
R_t^+(w)=\sup_{\Sigma\in\mathcal C_t}w^\top\Sigma w,
\]

and the decision-specific radius

\[
\operatorname{rad}_t(w)
=\sup_{\Sigma\in\mathcal C_t}
\left|\langle\Sigma-\widehat\Sigma_t,ww^\top\rangle_F\right|.
\]

A risk query is supported to tolerance \(\varepsilon_t(w)\) when its interval
width or radius clears that predeclared tolerance. In an ellipsoidal
approximation with score long-run covariance \(V_t\),

\[
\operatorname{rad}_t(w)
\approx
\frac{q_{1-\delta}}{\sqrt n}
\sqrt{a(w)^\top V_ta(w)}+B_t(w),
\]

where \(B_t(w)\) is an explicit estimator, state-selection, and contract-bias
charge. This display is not automatically finite-sample valid.

### Definition — earned diversification

Diversification of \(w\) relative to \(v\) is **earned** only if

\[
\inf_{\Sigma\in\mathcal C_t}
G_\Sigma(w;v)>g_{\min,t},
\]

where \(g_{\min,t}\ge0\) includes materiality and trading-cost thresholds.
Equivalently, under a symmetric ellipsoidal approximation,

\[
\widehat G_t(w;v)
-\frac{q_{1-\delta}}{\sqrt n}
\sqrt{d(w,v)^\top V_td(w,v)}
-B_t(w,v)
>g_{\min,t}.
\]

This paired query is usually sharper and more scientifically relevant than
separate intervals for two portfolio variances.

### Theorem 1 — uniform coverage survives optimization

Suppose

\[
\Pr\{\Sigma_t\in\mathcal C_t
\text{ for every audited }t\}\ge1-\delta.
\]

Then, on that event, every data-adaptive \(w_t\in\mathcal A_t\) obeys

\[
R_t^-(w_t)\le w_t^\top\Sigma_tw_t\le R_t^+(w_t),
\]

and every declared earned-diversification inequality is true.

**Proof.** Membership of \(\Sigma_t\) in \(\mathcal C_t\) implies the bounds
simultaneously for every query over which the set is valid. Evaluating them at
the random optimizer output does not change the event. \(\square\)

Pointwise H-CLUB-style coverage for a fixed \(w\) does not imply this theorem.
An optimizer trained on the same sample selects favorable estimation error. A
valid implementation must use one of:

- a uniform set over the feasible query class;
- an honest episode-level evaluation fold;
- cross-fitting with a justified aggregation theorem;
- full-pipeline resampling that repeats state fitting and optimization; or
- a sealed finite candidate library with simultaneous inference.

## 4. The causal run clock

At as-of time \(t\), let \(L_{1,t},\ldots,L_{J,t}\) be the observed maximal
runs of state \(c\); the live run is right-censored. The number of length-\(h\)
windows wholly inside those runs is

\[
n_{c,t}(h)=\sum_{j=1}^J(L_{j,t}-h+1)_+.
\]

### Proposition 1 — exact count and horizon survival

\[
n_c(h)-n_c(h+1)=\#\{j:L_j\ge h\}.
\]

**Proof.** In a run of length \(L\), exactly \((L-h+1)_+\) starts fit. The
difference between successive horizons is one exactly when \(L\ge h\).
Summing over disjoint runs proves both statements. \(\square\)

### Proposition 2 — fragmentation loss

Merging runs of lengths \(a,b\) cannot reduce support:

\[
(a+b-h+1)_+\ge(a-h+1)_++(b-h+1)_+.
\]

If both runs are at least \(h\), the gain is \(h-1\). This is a combinatorial
fact about the survivor experiment. It is not evidence that survivor covariance
is the right live estimand.

State labels must be causal or prequential. A full-pipeline bootstrap resamples
the primitive time series and recomputes states, run ages, windows, estimator,
support screen, and optimizer. Resampling already selected rows conditions away
state and topology uncertainty.

## 5. Covariance-score information

For a valid horizon payoff \(X_i\), define the orthonormal covariance score

\[
Z_i=\operatorname{svec}
\left((X_i-\mu)(X_i-\mu)^\top-\Sigma\right).
\]

Let

\[
\Gamma_0=\operatorname{Var}(Z_i),
\qquad
\Omega=\sum_{\ell=-\infty}^{\infty}
\operatorname{Cov}(Z_i,Z_{i+\ell}).
\]

For a fixed query \(a\), the asymptotic variance of its sample-covariance error
is \(a^\top\Omega a/n\). A query-specific information ratio is

\[
\rho(a)=\min\left\{1,
\frac{a^\top\Gamma_0a}{a^\top\Omega a}
\right\}.
\]

For query class \(\mathcal Q_t\), define

\[
\rho_{\mathcal Q,t}
=\inf_{a\in\mathcal Q_t:\,a^\top\Gamma_0a>0}\rho(a).
\]

On the empirical range of singular \(\Gamma_0\), the conservative all-symmetric
version is the inverse largest generalized eigenvalue of \((\Omega,\Gamma_0)\).
A range-restricted pseudoinverse is required. Optimizing over all symmetric
queries is rotation-invariant but can be much more conservative than optimizing
over the feasible rank-one cone.

A finite list of asset axes and sample PCs is only a declared sketch. It is not
a worst-direction certificate and can change under an orthogonal rotation.
Likewise, Frobenius-average autocorrelation can hide one nearly non-mixing risk
direction.

### 5.1 Exact Gaussian overlap benchmark

Assume centered iid Gaussian primitive innovations; deterministic or
return-independent run selection; known population mean; and independence
between separate primitive episodes. For overlapping sums of length \(h\), let

\[
N=n_c(h),\qquad
N_\ell=\sum_j(L_j-h+1-\ell)_+.
\]

For every fixed \(u\), Isserlis' identity gives

\[
\operatorname{Corr}
\left((u^\top X_s)^2,(u^\top X_{s+\ell})^2\right)
=\left(1-\frac\ell h\right)^2,
\qquad 1\le\ell<h.
\]

The variance-equivalent covariance ESS is

\[
m_c^{\rm cov}(h)
=\frac{N}{1+2\sum_{\ell=1}^{h-1}
(N_\ell/N)(1-\ell/h)^2}.
\]

For long runs,

\[
\rho^{\rm cov}(h)\to\frac{3h}{2h^2+1}\sim\frac{3}{2h}.
\]

This is a benchmark, not a result for estimated means, endogenous regimes,
stochastic volatility, long memory, or cross-episode dependence. Short automatic
HAC bandwidths can overstate ESS by orders of magnitude for persistent scores.
Calendar-time lags and intervening states must be preserved when cross-run
dependence is plausible.

## 6. Complexity is the query class, not the asset count

The feasible covariance-query set is

\[
\mathcal Q_t=\{\operatorname{svec}(ww^\top):w\in\mathcal A_t\}.
\]

Uniform error depends on its restricted Gaussian width, entropy, leverage,
sparsity, and structural constraints. Ambient \(p\) is not sufficient, and a
portfolio is not a request to estimate every entry of \(\Sigma\).

### Counterexample 1 — high \(\phi\), estimable risk

Let \(\Sigma=I_p\), \(w=\mathbf1/p\), and let \(P\) be an arbitrary stable
rank-\(k\) sample-PC projector with \(k\ll p\). Typically
\(\phi_\perp(w)\approx1-k/p\), yet the fixed query is estimable from the scalar
series \((w^\top X_i)^2\) with Gaussian relative standard error of order
\(\sqrt{2/n}\), independent of \(p\). Asset-space support is not necessary.

### Counterexample 2 — low \(\phi\), uncertain risk

A population eigenvector can be perfectly known while its time-varying
eigenvalue is estimated imprecisely under heavy tails or volatility breaks.
Then \(\phi_\perp(w)=0\) for a portfolio in that direction, while its risk
interval is wide. Asset-space support is not sufficient.

### The rank budget as a sufficient proxy

For an unstructured \(k\)-dimensional covariance model, concentration and
inverse stability can yield sufficient conditions of the form \(k\lesssim
\alpha m\). Hence

\[
k_{\max,t}
=\min\left\{p_t,
\lfloor\alpha_t m_{c,t}^{\rm LCB}(h)\rfloor,
k_{\rm spectral,t}\right\}
\]

is a useful **dimension-supply screen**. It is not a conservation identity and
the scalar minimum is not a geometric intersection. \(\alpha\) must be derived
from a declared error tolerance and assumptions, not tuned on portfolio P&L.
Numerical covariance rank after shrinkage is not evidence supply.

## 7. Spectral identifiability is diagnostic

If a retained spectral cluster has a separated boundary and
\(\|\widehat\Sigma-\Sigma\|_{\rm op}\le\varepsilon\), Davis--Kahan arguments can
control its projector. This controls orientation, not eigenvalue accuracy or
portfolio-risk error.

Bootstrap stability must use the largest principal angle:

\[
\|\widehat P-P^*\|_{\rm op}
=\sqrt{1-\sigma_{\min}^2(\widehat U^\top U^*)}.
\]

Average overlap \(k^{-1}\|\widehat U^\top U^*\|_F^2\) can hide one completely
wrong direction. Rank-wise parallel analysis should preserve each asset's
serial dependence while destroying cross-sectional structure. An asymptotic
Marchenko--Pastur edge alone is not a level-controlled factor test.

A selected-row block bootstrap is labeled a conditional diagnostic. It becomes
a contract certificate only when the complete causal pipeline is replicated
and coverage of the target projector and relevant eigenvalues is established.

## 8. Asset geometry and exact quadratic-query geometry

Let \(P=UU^\top\), \(Q=I-P\), and \(w\ne0\). Define

\[
\phi_\perp(w)=\frac{\|Qw\|^2}{\|w\|^2}.
\]

It is in \([0,1]\), invariant to nonzero uniform leverage, invariant to basis
choice and orthogonal coordinate changes, and undefined for the zero risky
sleeve.

If only the covariance block \(P\Sigma P\) is supported, the supported
Frobenius projection of \(ww^\top\) is \((Pw)(Pw)^\top\). Therefore:

### Proposition 3 — unsupported quadratic-query fraction

\[
\boxed{
\psi_\perp(w)
=1-\frac{\|(Pw)(Pw)^\top\|_F^2}{\|ww^\top\|_F^2}
=2\phi_\perp(w)-\phi_\perp(w)^2.
}
\]

**Proof.** \(\|ww^\top\|_F^2=\|w\|^4\) and
\(\|(Pw)(Pw)^\top\|_F^2=\|Pw\|^4=(1-\phi)^2\|w\|^4\).
Subtract the supported fraction. \(\square\)

Thus a query-space budget \(\psi\le\beta\) maps to

\[
\phi\le1-\sqrt{1-\beta}.
\]

The missing query contains both \(P\)-\(Q\) cross-covariances and the
\(Q\)-\(Q\) block. Treating \(\phi\) itself as the unsupported covariance-query
fraction is incorrect. If \(\|\widehat P-P\|_{\rm op}\le\eta\), then
\(|\widehat\phi-\phi|\le\eta\) and, by Lipschitz continuity,
\(|\widehat\psi-\psi|\le2\eta\). Without a projector-error certificate, a point
\(\phi\) has no confidence interpretation.

The Euclidean metric is not invariant to cloning, leveraged wrappers, unit
changes, or arbitrary nonsingular transformations. A contract must declare a
canonical payoff basis or an economic metric and test representation attacks.

## 9. Ambiguity sets and robust risk

The general foundation is the support function of a covered ambiguity set:

\[
R_t^+(w)=w^\top\widehat\Sigma_tw+
\sup_{\Delta\in\mathcal E_t}\langle\Delta,ww^\top\rangle_F.
\]

For blockwise operator bounds

\[
\|P\Delta P\|\le\varepsilon_\parallel,
\quad
\|P\Delta Q\|\le\chi,
\quad
\|Q\Delta Q\|\le\varepsilon_\perp,
\]

one obtains

\[
|w^\top\Delta w|
\le
\varepsilon_\parallel\|Pw\|^2
+2\chi\|Pw\|\|Qw\|
+\varepsilon_\perp\|Qw\|^2.
\]

The special set

\[
\{\Sigma_0+QEQ:0\preceq E\preceq\Lambda I\}
\]

has exact surcharge \(\Lambda\|Qw\|^2\). This is a correct robust counterpart
for that assumed set, not a consequence of a spectral screen. It assumes no
\(P\)-block or cross-block error and requires a covered \(\Lambda\). These
assumptions must appear in the provenance ledger.

## 10. Structural evidence is bilinear

Exact replication, contractual identities, diagonal restrictions, factor
models, sparsity, and economic hedges may support covariance queries that a
nonparametric sample cannot. They belong in a structural ledger with independent
validation and explicit failure stress.

Knowing covariance separately on asset subspaces \(S_1\) and \(S_2\) does not
identify \(S_1\)-\(S_2\) cross-covariance. Therefore the span
\(S_1\vee S_2\) cannot automatically be declared supported. The ledger records
supported bilinear forms or confidence sets in \(\mathrm{Sym}_p\), not merely a
union of asset bases.

This resolves the identity-covariance objection: validated diagonal risk can
support equal-weight diversification without pretending unstable sample PCs are
known. Structural support is disclosed model support, not manufactured data.

## 11. Construction and abstention

The primary construction problem is

\[
\min_{w\in\mathcal A_t} R_t^+(w)+\text{cost}(w,w_{t-1})
\]

or, relative to benchmark \(v_t\),

\[
\max_{w\in\mathcal A_t}
\operatorname{LCB}G_t(w;v_t)-\text{cost}(w,v_t).
\]

An allocation may replace the benchmark only when the lower bound exceeds the
materiality threshold. Otherwise the predeclared fully invested fallback is
used. Cash is a distinct mandate decision and cannot receive a perfect risk
forecast score through zero-over-zero clipping.

The geometric constraint \(\phi\le b\) remains a useful coarse policy, but its
feasible set is generally nonconvex, uniform deleveraging cannot repair it, and
supported zero-net leverage can dilute the ratio. Pair it with gross and
absolute exposure controls. A local nonlinear solver provides a verified
feasible candidate, not a global optimum certificate; small-dimensional cases
must be compared with global or exhaustive methods.

## 12. Sequential governance

Repeated 95% pointwise intervals do not produce a 95% lifetime audit. A valid
system needs an explicit family ledger. Options include:

- time-uniform confidence sequences under stated assumptions;
- alpha spending, such as
  \(\delta_t=6\delta/[\pi^2(t+1)^2]\);
- Bonferroni or sharper simultaneous control over a sealed candidate family;
- e-processes for predeclared sequential hypotheses.

The ledger records total budget, allocation by date/query, realized decisions,
expiry, and every contract change. Alpha accounting cannot rescue a misspecified
or selection-invalid base interval.

## 13. Assurance levels

Every output carries one of four labels:

1. **diagnostic** — a point estimate, selected-row bootstrap, rank, or geometry
   screen without coverage;
2. **pointwise asymptotic** — valid only for an inference-independent fixed
   query under stated mixing/tail conditions;
3. **selection-valid** — uniform, honest-fold, or simultaneously sealed-family
   coverage for the optimizer output;
4. **anytime-valid** — selection-valid and protected across the declared
   sequence of rebalance decisions.

The software must never promote a lower assurance level through naming alone.

## 14. Edge cases and scope failures

- \(h>\max_jL_j\): survivor-window count is zero; it says nothing about a
  modeled transition-inclusive target.
- \(k=0\): \(\phi=1\) for every nonzero risky portfolio, but a predeclared
  scalar risk query may still be estimable.
- \(k=p\): \(\phi=0\) trivially and conveys no risk-accuracy guarantee.
- \(w=0\): normalized exposure and comparative risky-budget claims are
  undefined.
- Estimated means reduce iid covariance degrees of freedom from \(n\) to
  \(n-1\); a noninteger HAC ESS is not a Wishart degree of freedom.
- Pairwise missingness produces query-specific clocks and may destroy PSD.
- Cross-run dependence cannot be erased merely because selected episodes are
  concatenated.
- A state clock can be coarsened to manufacture runs. State granularity is part
  of the frozen contract and is attacked with nested-clock placebos.
- Expected-return signals need their own uncertainty support; an alpha model
  must not drive the allocation into risk directions the covariance certificate
  refuses to price.

## 15. The theorem program

A publishable DCQSL result must establish, under explicit assumptions:

1. a causal target matching executable transition timing;
2. a raw-series resampling or concentration result for irregular, run-aware
   covariance scores with state estimation included;
3. a covered confidence set over the restricted feasible query class;
4. post-optimization or honest-fold validity;
5. familywise or anytime validity over audited rebalances;
6. structural-ledger validity including cross terms;
7. representation stability in the declared economic metric; and
8. empirical calibration of risk-interval coverage before any return claim.

The current implementation supplies audited prototypes and asymptotic fixed-
query intervals. It does not yet prove this theorem program.

## 16. Falsification and classification

The concept is classified as a new decision law only if locked experiments show
all of the following:

- stated interval coverage and pairwise-gain coverage across iid, heavy-tail,
  long-memory, stochastic-volatility, endogenous-state, fragmentation,
  transition, run-age, and representation adversaries;
- incremental value over H-CLUB, Robust H-CLUB, nonlinear shrinkage, RMT,
  bounded-noise/robust portfolios, HRP, volatility targeting, dynamic and
  regime-aware covariance models;
- failure of the full system when the run contract or query certificate is
  ablated;
- no apparent win from cash, failed optimizations, unmatched origins,
  survivor-only scoring, turnover, leverage, or a favorable risk budget;
- transport to distinct markets and horizons with frozen policies; and
- correct abstention: restraint under identity/diagonal negative controls rather
  than forced low-rank concentration.

If direct risk-query baselines match the full system, the run/horizon additions
have no demonstrated value. If only \(k_{\max}\) or \(\phi\) matters, the result
is a useful regularizer. If coverage fails after selection, the central claim is
false. If economic gains disappear under equal risky budgets and intent-to-treat
fallbacks, the construction has not earned a finance-level law.

