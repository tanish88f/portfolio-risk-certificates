# P6/TPT foundations reconstruction

**Status:** theorem-level red team and research blueprint, 2026-09-07  
**Scope:** identification, mathematical support, decision validity, and the
smallest defensible novelty claim  
**Epistemic label:** theorems below are elementary consequences of the stated
objects; all finance-level and empirical claims remain hypotheses

Deterministic numerical checks for the algebra, counterexamples, coordinate
invariance, optimizer-selection inflation, and arbitrary-quadratic Gaussian
overlap identity are in **scripts/verify_foundations_reconstruction.py**.

## 0. Executive verdict

The original sentence—“the usable dimension of a portfolio is not the asset
count”—contains a valuable intuition but cannot be a universal finance law.
Neither sample rank, a spectral rank, a run-deflated observation count, nor
asset-space exposure is necessary or sufficient for a portfolio’s variance to
be estimable. Version 0.3 already discovered this for **psi**: a direct paired
certificate can validate a real risk reduction that the geometry gate rejects.
Exactly the same logic applies to an independent rank or spectral veto.

The mathematically coherent reconstruction is:

> **P6 is a contract-indexed authorization system for statistical claims made
> by portfolio decisions.** It first compiles the decision into its exact loss
> query, then separates population identification, sampling uncertainty,
> optimizer-selection uncertainty, contract-transport uncertainty, and
> repeated-use uncertainty. A claimed improvement is authorized only when the
> lower bound for that exact contrast clears a predeclared materiality threshold
> under the required assurance type.

This is more fundamental than a covariance-cleaning rule and narrower than a
law of optimal investing. It governs what an institution may truthfully claim
to know. It does not, by itself, prove that abstention maximizes expected
utility. A robust-dominance rule and an economically optimal decision rule are
different objects.

The deepest reusable mathematical idea is:

> **Support is the annihilator of observational ambiguity.** A covariance query
> is identified precisely when its query matrix is orthogonal to every
> covariance perturbation that the decision contract cannot distinguish.

For a portfolio $w$, the query matrix is $ww^\top$. For replacement of a
benchmark $v$ by $w$, it is $vv^\top-ww^\top$. Ambient asset count is not the
primitive.

No priority claim is made for the identification, confidence-set,
robust-dominance, or sequential-inference mathematics individually. Those areas
have substantial prior art. The smallest *potentially* original contribution is
the end-to-end, machine-verifiable composition of those objects under an
executable state/horizon/stopping/selection/monitoring contract, plus evidence
that the composition improves decisions over direct H-CLUB gates. That claim is
not yet established.

---

## 1. Four problems that must never again be conflated

Let a contract-specific risk quantity be $\theta$. Four logically separate
questions arise.

1. **Identification:** if the observable population law were known exactly,
   would it determine $\theta$?
2. **Estimation:** if identified, can a stated estimator learn $\theta$ at a
   useful rate under the declared tail and dependence class?
3. **Certification:** does the reported random interval cover the actual target
   after model selection, optimizer selection, and repeated monitoring?
4. **Decision:** given the interval and the costs of false acceptance and false
   rejection, which action minimizes the declared loss?

An effective sample size addresses only part of question 2. A confidence set
addresses question 3 only under its own assumptions. A positive lower bound
answers a robust-dominance version of question 4, not every Bayes or
minimax-regret version. A hash addresses provenance, not any of the four.

This separation follows the classical distinction between identification and
statistical inference emphasized by [Manski
(2003)](https://doi.org/10.1002/j.2325-8012.2003.tb00553.x). Decision making
under partial identification and ambiguity is itself an established field; see
[Manski (2011)](https://doi.org/10.1146/annurev-economics-061109-080359) and
the current finite-sample work of
[Yata](https://arxiv.org/abs/2111.04926). P6 must specialize or improve this
logic, not relabel it.

---

## 2. Formal objects

### 2.1 Stochastic basis and decision contract

Work on a filtered probability space
$(\Omega,\mathcal F,(\mathcal F_t)_{t\ge0},P)$. A **decision contract** is

\[
\mathcal D_t=(t,\mathcal F_t,\mathsf U,\mathsf Y,\mathsf A,v,
              h,\pi,\tau,C,\mathsf E,\mathsf M,g,\ell,\delta),
\]

where:

- $\mathsf U$ is the canonical economic universe and unit convention;
- $\mathsf Y$ maps the future market path to a payoff vector;
- $\mathsf A\subseteq\mathbb R^p$ is the feasible candidate set;
- $v\in\mathsf A$ is the frozen benchmark or fallback;
- $h,\pi,\tau,C$ specify horizon, execution, stopping, and causal state rule;
- $\mathsf E$ is the statistical experiment—the exact observations and
  selection procedure made available to the certifier;
- $\mathsf M$ is the model class, including tail, dependence, missingness, and
  state-process assumptions;
- $g\ge0$ is the materiality and implementation-cost charge;
- $\ell$ is the institutional decision loss; and
- $\delta$ is the error budget for the complete monitored family.

The contract is part of the estimand. Changing the payoff, execution time,
state rule, benchmark, feasible set, selection scope, loss, or monitoring
family changes the claim even if the numerical weights do not change.

### 2.2 Quadratic representability

The P6 covariance primitive is valid only when there is a common random vector
$Y^{\mathcal D}\in L^2(P;\mathbb R^p)$, independent of the candidate $w$, such
that the pre-cost payoff of every candidate is

\[
Z^{\mathcal D}(w)=w^\top Y^{\mathcal D}.
\]

Then, conditional on the contract information,

\[
\Sigma_{\mathcal D}(P)
=\operatorname{Var}_P(Y^{\mathcal D}\mid\mathcal F_t),
\qquad
R_{\mathcal D,P}(w)=w^\top\Sigma_{\mathcal D}(P)w.
\]

For empirical evaluation by realized squared payoff, the directly matched
matrix is instead

\[
K_{\mathcal D}(P)=E_P[Y^{\mathcal D}Y^{\mathcal D\top}\mid\mathcal F_t].
\]

Because \(\Sigma_{\mathcal D}=K_{\mathcal D}-\mu_{\mathcal D}
\mu_{\mathcal D}^\top\), a squared-payoff score targets \(K\), not covariance,
unless the conditional mean is zero. Every linear-query and ambiguity result
below also holds with \(K\) (or another declared symmetric quadratic target)
in place of \(\Sigma\). The evidence program therefore makes zero-reference
quadratic loss primary and requires an independent mean-uncertainty ledger for
secondary covariance claims.

This includes a buy-and-hold portfolio when $Y_i$ is the terminal payoff of one
initial dollar in asset $i$, and constant-exposure additive P&L when all
financing rules are fixed. It generally excludes a candidate-specific stop,
candidate-specific nonlinear market impact, endogenous liquidation, or a
dynamic policy whose future holdings change with $w$, unless the strategy is
lifted to a new payoff basis in which the compared policies are themselves the
primitive assets.

Define the symmetric query matrices

\[
A(w)=ww^\top,
\qquad
B(w,v)=vv^\top-ww^\top.
\]

The variance and diversification-gain queries are

\[
R_{\mathcal D,P}(w)
=\langle A(w),\Sigma_{\mathcal D}(P)\rangle_F,
\]

\[
G_{\mathcal D,P}(w;v)
=\langle B(w,v),\Sigma_{\mathcal D}(P)\rangle_F.
\]

The orthonormal half-vectorization **svec** is a coordinate system for these
objects, not the object itself.

### 2.3 The statistical experiment and observational equivalence

For $P\in\mathsf M$, let $P^O_{\mathcal D}$ be the law of the complete
observable record $O_{\mathcal D}$ supplied by experiment $\mathsf E$. This
record includes every preprocessing, label, window, and fold exposed to the
algorithm—not only a selected return matrix.

Define observational equivalence by

\[
P_0\sim_{\mathcal D}P_1
\quad\Longleftrightarrow\quad
P^O_{0,\mathcal D}=P^O_{1,\mathcal D}.
\]

For an observable law $Q$, the sharp covariance identified set is

\[
\mathcal I_{\mathcal D}(Q)
=\{\Sigma_{\mathcal D}(P):P\in\mathsf M,\ P^O_{\mathcal D}=Q\}.
\]

For any symmetric query matrix $H$, define its identification interval and
diameter

\[
I_Q(H)=
\left[
\inf_{\Sigma\in\mathcal I_{\mathcal D}(Q)}
\langle H,\Sigma\rangle_F,\;
\sup_{\Sigma\in\mathcal I_{\mathcal D}(Q)}
\langle H,\Sigma\rangle_F
\right],
\]

\[
\operatorname{osc}_Q(H)
=\sup_{\Sigma_0,\Sigma_1\in\mathcal I_{\mathcal D}(Q)}
\left|\langle H,\Sigma_1-\Sigma_0\rangle_F\right|.
\]

This is population ambiguity that remains with infinite data from the declared
experiment. It must not be called sampling error or effective sample size.

### 2.4 Random confidence sets and authorization

Let $\mathcal C_t(O)\subseteq\mathbb S_+^p$ be a random confidence or ambiguity
set for the exact contract target. For a candidate and benchmark, define

\[
L_t(w,v)=\inf_{\Sigma\in\mathcal C_t(O)}
\langle B(w,v),\Sigma\rangle_F.
\]

The robust authorization set is

\[
\mathsf{Auth}_t(\mathcal C_t)
=\{w\in\mathsf A:L_t(w,v)>g\}.
\]

This definition is claim-specific. An absolute risk limit, tracking-error
limit, return forecast, or expected-shortfall mandate needs a different query
and possibly a different statistical object.

---

## 3. Minimal axioms

These are not optional implementation details. Removing any one changes what
can be proved.

### Axiom A1 — common-payoff linearity

Every covariance claim under one $\Sigma_{\mathcal D}$ compares policies whose
pre-cost payoffs are linear in weights against the same payoff vector. If this
fails, the engine must lift strategies to a policy-payoff space or use a
nonquadratic risk functional.

### Axiom A2 — filtration-causal action and state

Weights, state labels, run ages, model choices, and exit instructions are
measurable with respect to information actually available before execution.
The return that reveals a transition belongs to the held payoff whenever it
arrives before the exit can be executed.

### Axiom A3 — target/sample alignment or an explicit bridge

The observed experiment either samples the contract target or supplies a
validated bridge bound

\[
\left|
G_{\mathcal D'}(w,v)-G_{\mathcal D}(w,v)
\right|
\le
\beta_{\mathcal D\to\mathcal D'}(w,v).
\]

No sample-size calculation repairs an absent bridge. Historical positivity is
required: the live state, run age, universe, and execution context must have
support in the historical experiment or be covered by a declared structural
model.

### Axiom A4 — model class and moment/dependence envelope

Every coverage statement names the class over which it holds: tail moments,
mixing or regenerative structure, state-estimation procedure, overlap,
missingness, and allowed drift. “HAC,” “bootstrap,” or “robust” is a method
name, not an assumption.

### Axiom A5 — selection validity

Coverage applies to the actual random query returned by the complete
candidate-construction pipeline. It is obtained through an honest evaluation
experiment, a uniform bound over the feasible query class, a sealed finite
family with simultaneous inference, or a proved full-pipeline selective
procedure.

### Axiom A6 — sequential validity

The error statement applies to the entire family of dates, candidates, models,
and committees allowed to inspect and act on it. Pointwise 95% coverage is not
lifetime 95% coverage. A time-uniform construction or an explicit familywise
ledger is required. [Howard et al.
(2021)](https://doi.org/10.1214/20-AOS1991) is direct prior art for time-uniform
confidence sequences and includes covariance applications.

### Axiom A7 — economic comparability

Candidate and benchmark use the same declared risky-budget functional,
execution clock, financing convention, opportunity set, and cost accounting.
Equal sums of weights are insufficient when derivatives, currencies, leverage,
or nonlinear costs make economic exposure different.

### Axiom A8 — provenance is not proof

Hashes prove byte identity and detect substitution. They do not prove that a
state is causal, a dependence policy is valid, or a confidence interval covers.
Every assurance upgrade needs an independently checkable derivation, empirical
calibration, or attestation. A caller-supplied boolean named
**dependence_policy_validated** is metadata unless a signed evidence artifact
is bound to it.

### Axiom A9 — the loss is declared separately from the claim

The institution declares false-authorization cost, false-rejection cost,
fallback opportunity cost, turnover, and mandate penalties. Statistical
confidence controls claim error; it does not silently choose the institution’s
utility function.

---

## 4. Results that can be proved now

### Theorem 1 — boundary of the quadratic primitive

If $Z(w)=w^\top Y$ for a common $Y\in L^2$, then

\[
R(w)=\operatorname{Var}(Z(w))=w^\top\Sigma w
\]

for a positive-semidefinite $\Sigma$. Conversely, any variance map represented
by one covariance matrix must obey

\[
R(cw)=c^2R(w)
\]

and the parallelogram identity

\[
R(w+u)+R(w-u)=2R(w)+2R(u).
\]

Therefore, violation of either identity proves that no common covariance
matrix represents the policy family.

**Proof.** The forward direction is bilinearity of covariance. Every quadratic
form is two-homogeneous and satisfies the parallelogram identity. The
contrapositive gives the boundary statement. $\square$

**Counterexample.** Let $X\sim N(0,1)$ and let a weight-dependent stop or cap
produce

\[
Z(w)=wX\mathbf1\{|wX|\le1\}.
\]

Then

\[
R(w)=w^2\operatorname{Var}
\left(X\mathbf1\{|X|\le1/|w|\}\right),
\]

so $R(2w)\ne4R(w)$. A covariance query cannot certify this policy without
lifting the policy itself into the payoff definition.

**Consequence for P6.** A payoff-type label is not enough. The contract needs a
payoff-map fingerprint and a test or attestation of common-payoff linearity.

### Theorem 2 — identification-annihilator theorem

Let $\mathcal I\subseteq\mathbb S^p$ be a nonempty identified set and define its
ambiguity span

\[
\mathcal N
=\operatorname{span}
\{\Sigma_1-\Sigma_0:\Sigma_0,\Sigma_1\in\mathcal I\}.
\]

The linear covariance query

\[
q_H(\Sigma)=\langle H,\Sigma\rangle_F
\]

is point identified on $\mathcal I$ if and only if

\[
H\in\mathcal N^\perp.
\]

If the query range is bounded, the smallest worst-case absolute error of any
single numerical report based only on membership in $\mathcal I$ is

\[
\frac12\operatorname{osc}_{\mathcal I}(H),
\]

achieved by the midpoint of the sharp query interval.

**Proof.** The query is constant on $\mathcal I$ exactly when
$\langle H,\Sigma_1-\Sigma_0\rangle_F=0$ for every pair, which is equivalent to
orthogonality to their span. For a bounded scalar interval $[a,b]$, every report
$z$ has worst-case error at least
$\max(|z-a|,|z-b|)\ge(b-a)/2$, with equality at $(a+b)/2$. $\square$

This is the rigorous version of “supported covariance dimensions.” Support
lives in the dual of the contract’s observational ambiguity, not in the column
space of a finite sample covariance matrix.

### Corollary 2.1 — exact consequence of block-only support

Let $P$ be an orthogonal projector, $Q=I-P$, and suppose the only identified
covariance block is

\[
P\Sigma P=S,
\qquad
\mathcal I_P(S)=\{\Sigma\succeq0:P\Sigma P=S\}.
\]

For a rank-one portfolio query $ww^\top$:

1. $w^\top\Sigma w$ is identified over $\mathcal I_P(S)$ if $Qw=0$;
2. if $Qw\ne0$, then
   $\sup_{\Sigma\in\mathcal I_P(S)}w^\top\Sigma w=+\infty$;
3. the squared Frobenius fraction of $ww^\top$ outside the identified
   $P$-block is

\[
\psi_P(w)
=1-\frac{\|Pww^\top P\|_F^2}{\|ww^\top\|_F^2}
=2\phi_P(w)-\phi_P(w)^2,
\]

\[
\phi_P(w)=\frac{\|Qw\|^2}{\|w\|^2}.
\]

**Proof.** If $Qw=0$, risk equals $w^\top S w$. If $Qw\ne0$, let
$q=Qw/\|Qw\|$ and

\[
\Sigma_\lambda=S+\lambda qq^\top,
\]

interpreting $S$ as zero off the $P$-block. Then
$\Sigma_\lambda\succeq0$, has the same identified block, and risk grows by
$\lambda\|Qw\|^2$. The geometry identity follows from
$\|ww^\top\|_F^2=\|w\|^4$ and
$\|Pww^\top P\|_F^2=\|Pw\|^4$. $\square$

**Crucial qualification.** The conclusion follows only if the contract truly
places no finite restriction on the unsupported block. A tail bound, factor
model, diagonal structure, option-implied bound, or direct scalar observation
shrinks $\mathcal I_P(S)$. A spectral screen does not itself imply the
unbounded ambiguity set.

### Theorem 3 — contract-mismatch two-point lower bound

Let two admissible models produce observation laws $Q_0,Q_1$ but target values
$\theta_0,\theta_1$, with $\Delta=|\theta_1-\theta_0|$. For every estimator
$T(O)$,

\[
\max_{i\in\{0,1\}}E_i|T-\theta_i|
\ge
\frac{\Delta}{2}
\left(1-\operatorname{TV}(Q_0,Q_1)\right).
\]

In particular, observational equivalence gives a lower bound $\Delta/2$ at
every sample size.

**Proof.** With densities $q_0,q_1$ relative to a common dominating measure,

\[
\begin{aligned}
E_0|T-\theta_0|+E_1|T-\theta_1|
&\ge
\int\min(q_0,q_1)
\left(|T-\theta_0|+|T-\theta_1|\right) \\
&\ge
\Delta\left(1-\operatorname{TV}(Q_0,Q_1)\right).
\end{aligned}
\]

At least one expectation is at least half the sum. $\square$

This is the general theorem of which the repository’s transition-shock
nonidentifiability result is a special case. It is a standard two-point minimax
argument, not a new finance theorem.

#### Confidence-interval corollary

If $Q_0=Q_1$ and a random interval $J(O)$ covers each $\theta_i$ with
probability at least $1-\alpha$, then

\[
P\{|J|\ge\Delta\}\ge1-2\alpha.
\]

Thus a narrow source-contract interval cannot honestly cover an arbitrarily
different target contract. A bridge assumption is unavoidable.

### Theorem 4 — sharp robust-authorization frontier

Fix a realized nonempty compact confidence or ambiguity set $\mathcal C$,
benchmark $v$, and materiality $g$. A candidate $w$ is uniformly guaranteed to
improve on $v$ by more than $g$ for every covariance in $\mathcal C$ if and
only if

\[
\inf_{\Sigma\in\mathcal C}
\langle B(w,v),\Sigma\rangle_F>g.
\]

The resulting authorization set is inclusion-maximal among all rules required
to be sound for every $\Sigma\in\mathcal C$.

**Proof.** Sufficiency is the definition of the infimum. If the inequality
fails, continuity and compactness imply that a covariance in $\mathcal C$
attains the infimum and violates the strict margin. A rule that authorizes $w$
therefore cannot guarantee the claim from $\mathcal C$ alone. $\square$

This theorem justifies the lower-bound rule as the least-conservative rule for
**robust claim authorization**. It does not prove that the rule minimizes an
institution’s expected loss. Confidence-set robust portfolio optimization is
established prior art; see [Goldfarb and Iyengar
(2003)](https://doi.org/10.1287/moor.28.1.1.14260).

### Theorem 5 — optimization and repeated use are free only after uniformity

Suppose the confidence sets satisfy the joint event

\[
P\{\Sigma_t\in\mathcal C_t\text{ for every audited }t\}\ge1-\delta.
\]

The candidate $w_t$ may be chosen adaptively from all information allowed by
the contract. If the system authorizes only when $L_t(w_t,v_t)>g_t$, then

\[
P\{\text{any authorized gain is false over the audited lifetime}\}
\le\delta.
\]

**Proof.** On the joint coverage event, every covariance belongs to its set and
Theorem 4 applies to every realized adaptive query. All false authorizations are
contained in the complement of that event. $\square$

The hard work is constructing the joint event. Evaluating a random optimizer
inside a pointwise fixed-$w$ interval does not produce it.

### Proposition 6 — an independent diagnostic veto has no free theorem

Let $A_C$ be authorization by a valid lower confidence bound and let $H$ be an
additional rank, spectral, ESS, or geometry gate. The gated rule accepts on
$A_C\cap H$.

1. On the confidence-set coverage event, both rules have zero false
   authorization.
2. For every realized dataset, $A_C\cap H\subseteq A_C$, so the gate can never
   increase true acceptance.
3. Off the coverage event, no ordering of false acceptance follows unless $H$
   has a proved relationship to coverage failure or target mismatch.

**Proof.** Set inclusion and Theorem 4. $\square$

Therefore a diagnostic may block a directly certified query only when it is:

- a proved precondition of that certificate’s validity;
- evidence of contract mismatch or model failure; or
- an independent mandate constraint with its own declared loss.

Otherwise it is a power-reducing overlay whose economic value must be shown,
not presumed. Version 0.3 correctly demoted **psi**. The same proof obligation
now attaches to blocking **k-max-positive** and spectral-test conditions.

### Proposition 7 — representation invariance of the query, not the proxies

For any invertible change of payoff coordinates $Y^*=MY$, define
$w^*=M^{-\top}w$ and $\Sigma^*=M\Sigma M^\top$. Then

\[
(w^*)^\top\Sigma^*w^*=w^\top\Sigma w.
\]

The gain contrast is invariant under the same transformation. Euclidean weight
norms, **phi**, **psi**, and a principal-component basis are generally not
invariant under nonorthogonal $M$.

**Proof.** Substitute the transformed objects and cancel $M^{-1}M$. $\square$

An industry-level law must therefore live on economically equivalent payoffs or
declare a canonical metric. Asset cloning makes this failure vivid: two
identical payoff columns permit many weight vectors with the same payoff but
different Euclidean exposure to an arbitrarily chosen asset-space projector.

### Proposition 8 — exact Gaussian overlap for every quadratic contrast

Let primitive returns be iid centered Gaussian with covariance $\Sigma$, and
let

\[
X_s=\sum_{j=0}^{h-1}\varepsilon_{s+j}.
\]

For any symmetric matrix $B$, define the centered quadratic score

\[
Z_s=X_s^\top B X_s-h\operatorname{tr}(B\Sigma).
\]

If $\operatorname{tr}(B\Sigma B\Sigma)>0$, then for $1\le\ell<h$,

\[
\operatorname{Corr}(Z_s,Z_{s+\ell})
=\left(1-\frac{\ell}{h}\right)^2.
\]

**Proof.** Joint Gaussian quadratic-form identities give

\[
\operatorname{Var}(Z_s)
=2h^2\operatorname{tr}(B\Sigma B\Sigma)
\]

and, because
$\operatorname{Cov}(X_s,X_{s+\ell})=(h-\ell)\Sigma$,

\[
\operatorname{Cov}(Z_s,Z_{s+\ell})
=2(h-\ell)^2\operatorname{tr}(B\Sigma B\Sigma).
\]

Divide. $\square$

This extends the repository’s rank-one overlap display to the exact paired gain
query $B=vv^\top-ww^\top$. In the iid Gaussian baseline, overlap inflation is
query-independent. Consequently, any claim that run topology adds directional
information must be demonstrated outside this baseline and against
primitive-return estimators that exploit daily structure.

---

## 5. Counterexample bank: claims the theory must survive

### C1 — singular sample covariance is not population nonidentification

With $n<p$, a Gaussian sample covariance is singular almost surely. Yet the
Gaussian family is population identified, and the fixed scalar series
$(w^\top X_t)^2$ consistently estimates $w^\top\Sigma w$ as $n\to\infty$.
Sample nullspace is numerical geometry, not an observational equivalence class.

### C2 — high unsupported geometry with exact structural support

If the model $\Sigma=I_p$ is known from an externally validated structural
restriction, equal-weight risk is exactly $1/p$. It can have $\phi\approx1$
relative to an arbitrary low-rank sample-PC projector. High **phi** or **psi**
does not imply high risk uncertainty.

### C3 — zero unsupported geometry with unusable uncertainty

Let the direction $u$ be known exactly but let $u^\top X$ have a standardized
Student-$t_3$ law. Its variance exists and its fourth moment is infinite. A
usual sample-variance CLT and Gaussian HAC error bar need not hold, even though
$\phi(u)=0$. Stable orientation is not sufficient for a risk certificate.

### C4 — optimizer selection manufactures a false discovery

Under a null in which $M$ independent standardized gain estimates satisfy
$\widehat G_j\sim N(0,1)$, choose
$j^*=\arg\max_j\widehat G_j$, then apply a fixed-query two-sided 95% lower
endpoint $\widehat G_{j^*}-1.96$. The false-authorization probability is

\[
P\{\max_j\widehat G_j>1.96\}=1-0.975^M.
\]

At $M=100$, it is about 92%, not 2.5%. Honest splitting or simultaneous
inference is part of the decision pipeline, not a cosmetic correction.

### C5 — survivor and live decision risk have no universal ordering

After exit from a stressed state, the successor covariance may be smaller than
the stay covariance. A transition shock raises risk while entry into the calmer
successor lowers it. Their sum has unrestricted sign. Any Gate 2 requirement
that a survivor-only method fail “in the predicted direction” is false without
an order assumption on successor covariance and transition loss.

### C6 — overlapping-window ESS is estimator-relative

When daily returns are iid, $\Sigma(h)=h\Sigma(1)$. Estimating daily covariance
and multiplying by $h$ uses the primitive daily sample and can be far more
efficient than treating overlapping $h$-sums as observations. The $3/(2h)$
overlap ratio describes one horizon-score estimator, not the information
content of the experiment.

### C7 — portfolio-dependent stopping destroys the quadratic query

Theorem 1’s capped-payoff example has a weight-dependent future payoff map. The
contract can be perfectly hashed and the covariance estimator perfectly
implemented while the central query is still the wrong mathematical object.

### C8 — robust dominance is not universal economic optimality

Suppose the identified gain interval is $[-0.01,1]$. Robust dominance refuses
the candidate. A decision maker with a sufficiently high probability on the
positive state and finite false-positive loss can rationally accept it; a
minimax-regret rule may also randomize. Conversely, a regulated institution may
choose a lexicographic no-false-claim constraint and refuse. There is no
decision-free theorem that one response is optimal. P6 must state the loss or
call the rule a truthfulness and authorization standard.

### C9 — a fresh certificate can still target the wrong policy

A source certificate for within-run, survivor-conditioned $h$-day payoffs may be
recent, selection-valid, and narrow. If the live portfolio bears the exit return
and successor regime, the certificate concerns a different target. More source
observations make the wrong interval narrower; they do not make it relevant.

### C10 — a hash can preserve a false assumption perfectly

Two identical artifacts can both assert that a dependence policy is validated.
Matching SHA-256 digests establish integrity, not validity. Assurance must bind
to test results, assumption checks, and a named signer or reproducible proof
artifact.

---

## 6. Claim-to-query typing

The next version should compile each committee statement to the smallest
statistical object that can prove it.

| Claimed statement | Required object | Correct query or target |
|---|---|---|
| Candidate variance is below $c$ | absolute risk certificate | $A(w)=ww^\top$ |
| Candidate is less risky than benchmark | paired gain certificate | $B(w,v)=vv^\top-ww^\top$ |
| Tracking error is below $c$ | active-risk certificate | $(w-v)(w-v)^\top$ |
| Portfolio meets a volatility target | absolute risk plus scaling and execution certificate | $ww^\top$, not a gain query |
| Portfolio improves mean-variance utility | joint mean-risk-cost certificate | $(w-v)^\top\mu$, $B(w,v)$, and costs |
| Risk contributions are balanced | simultaneous bilinear certificates | $w_i e_i^\top\Sigma w$ for every $i$ |
| Tail loss or drawdown is controlled | path-distribution certificate | generally not a covariance query |
| Optimizer found the global best | optimization certificate | global optimality gap, not statistical coverage |

This typing prevents three errors:

1. a positive paired gain does not prove an absolute risk limit;
2. a narrow absolute risk interval does not prove improvement over a benchmark;
3. a covariance certificate says nothing about mean return, tail path risk, or
   global solver optimality.

The contract and audit schema therefore need an explicit **claim type**, query
fingerprint, and required assurance type.

---

## 7. The smallest potentially novel claim

### 7.1 What is not novel

The project must not claim invention of:

- high-confidence bounds on $w^\top(\widehat\Sigma-\Sigma)w$:
  [H-CLUB](https://doi.org/10.1016/j.jeconom.2015.02.015);
- robust heavy-tail and dependence-aware portfolio-risk inference or data
  splitting:
  [Robust H-CLUB](https://doi.org/10.1016/j.jeconom.2016.05.008);
- uniform risk-error control through gross exposure:
  [Fan, Zhang, and Yu](https://doi.org/10.1080/01621459.2012.682825);
- confidence-region robust portfolio optimization:
  [Goldfarb and Iyengar](https://doi.org/10.1287/moor.28.1.1.14260);
- regime-dependent covariance or allocation;
- partial identification and ambiguity-aware decisions;
- confidence sequences, alpha spending, or optional-stopping validity;
- eigenvalue cleaning, factor-number selection, or noise-subspace penalties;
- abstention, reject options, or fallback policies; or
- the triangle inequality used to transport an interval.

### 7.2 Publication-safe kernel

The narrowest claim worth attempting is:

> **Contract-indexed portfolio authorization.** We provide and validate a
> machine-verifiable evidence type system that compiles an executable portfolio
> replacement decision into its exact loss contrast; attaches population,
> sampling, selection, transport, and sequential uncertainty separately; and
> prevents a certificate from being reused across a different state, horizon,
> payoff, benchmark, feasible set, or monitoring family. On locked data, this
> end-to-end contract reduces false supported improvements or declared decision
> loss relative to direct H-CLUB and Robust-H-CLUB gates using the same base
> portfolios, costs, and fallback.

The first sentence is a system contribution. The second is an empirical
hypothesis. Neither should be called a discovered law until a systematic
prior-art search and external replication support priority and generality.

### 7.3 Why this kernel could still matter enormously

Financial institutions routinely separate model estimation, portfolio
optimization, validation, limits, and governance into systems that do not share
one estimand identifier. The possible breakthrough is an **evidence compiler**:
every allocation claim carries a typed, expiring proof object for the exact loss
it consumes. That is analogous to solvency capital for statistical knowledge.
The moat would be the contract grammar, transport graph, assurance engine, and
audit standard—not a new shrinkage estimator.

---

## 8. The theorem ladder that could make the idea real

### Level 0 — logical authorization theorem

**Status:** proved above.  
**Deliverable:** exact query typing, ambiguity-set lower bound, provenance
binding, and sharp robust-authorization semantics.  
**Novelty:** integration only.

### Level 1 — honest finite-library theorem

Freeze $M$ candidate portfolios on a fit sigma-field. On an honest certificate
sample, estimate the vector of paired scores

\[
S_{i,m}=(v^\top Y_i)^2-(w_m^\top Y_i)^2.
\]

Construct simultaneous one-sided lower bounds for all $M$ means under a
declared episode and dependence model. Then choose any candidate by those
bounds. This yields selection validity for the sealed library.

**Proof obligation:** finite-sample or uniform asymptotic coverage under the
actual cluster process, including estimated centering and unequal episode
weights. Bonferroni is sufficient but may be inefficient. Resampling must
operate on primitive episodes and repeat every certificate-side transformation.

**Kill:** empirical coverage below the frozen per-cell Wilson gate or intervals
wider than gross-exposure bounds where the latter apply.

### Level 2 — restricted-query uniform theorem

For a continuous feasible set, prove a bound for

\[
\sup_{w\in\mathsf A}
\left|w^\top(\widehat\Sigma-\Sigma)w\right|.
\]

The correct complexity is that of

\[
\mathcal Q(\mathsf A)=\{ww^\top:w\in\mathsf A\},
\]

measured by covering entropy, Gaussian width, sparsity, gross exposure, and the
dependence of covariance scores. It is not $p$, rank, or the number of free
weights alone.

A realistic target theorem would treat completed regimes as regenerative or
approximately independent clusters and derive a self-normalized uniform bound
whose cluster weights expose length bias. The run count enters through the law
of cluster scores, not by declaring $m=\rho n$ to be information.

**Proof obligation:** show the bound is uniform over optimizer output and robust
to the declared tail class. Compare against the elementary inequality

\[
\sup_{\|w\|_1\le G}|w^\top\Delta w|
\le G^2\|\Delta\|_{\max}.
\]

**Kill:** no sharper useful radius than existing gross-exposure or H-CLUB
routes after equal assumptions.

### Level 3 — contract-transport theorem

Build a directed graph whose nodes are decision contracts. An edge
$e:d\to d'$ carries a query-specific simultaneous bridge certificate

\[
\left|G_{d'}(w',v')-G_d(w,v)\right|\le\beta_e
\]

after a declared universe and weight mapping. If a source lower bound is $L_d$,
then along path $\pi$,

\[
L_{d'}\ge L_d-\sum_{e\in\pi}\beta_e.
\]

If the source and all edge events are jointly valid, the tightest bound
obtainable from this library is the shortest-path value

\[
L_{d'}^{\mathrm{graph}}
=L_d-\min_{\pi:d\leadsto d'}\sum_{e\in\pi}\beta_e.
\]

**Proof:** repeated triangle inequality on the joint event. If the path is
selected after observing edge widths, validity requires simultaneous coverage
over all eligible edges; a pointwise edge interval is not enough.

**What could be new:** statistically valid construction of the edge radii for
state changes, run age, horizon aggregation, universe turnover, and execution
changes. The graph algebra is not new.

**Kill:** edge penalties are so large that almost no certificate transports, or
simple local-stationary, DCC, or Markov-switching forecasts dominate them in
coverage and loss.

### Level 4 — anytime contract theorem

Create a confidence sequence or e-process for the predictable paired score of
the actually eligible candidate, with delayed $h$-day feedback, overlapping
outcomes, state selection, and contract resets. Contract changes restart or
spend from an explicit global error ledger.

**Proof obligation:** a genuine supermartingale or other time-uniform argument
under the stated filtration. Ordinary HAC intervals plus
$6\delta/[\pi^2(t+1)^2]$ do not help if each marginal interval undercovers.

**Kill:** the time-uniform price makes active authorization economically
trivial, or assumptions exclude the dependence and tails that create the
claimed use case.

### Level 5 — constrained decision-optimality theorem

Solve

\[
\min_{\pi\in\Pi}E[\ell(\pi)]
\quad\text{subject to}\quad
P\{\text{any false supported claim}\}\le\delta.
\]

This separates a regulatory or truthfulness constraint from ordinary
mean-variance utility. Characterize the optimal authorization threshold,
fallback, and randomized boundary rule under partial identification.

**Proof obligation:** include false-positive, false-negative, turnover, and
fallback opportunity costs. Compare with Bayes, minimax regret, naïve point,
always-accept, and always-fallback rules.

**Kill:** after honest loss calibration, the direct point rule or H-CLUB gate
weakly dominates the full contract system.

---

## 9. Identification strategy for the empirical mechanism

The central empirical question is no longer “does P6 reduce variance?” It is:

> Which component of the contract produces incremental information or prevents
> invalid reuse beyond an existing direct paired certificate?

Use a factorial mechanism design with the same candidate portfolios and
outcomes:

1. direct H-CLUB only;
2. Robust H-CLUB only;
3. plus honest selection control;
4. plus target and transition transport;
5. plus sequential family control;
6. plus rank and spectral telemetry without veto;
7. full typed contract.

For every stage report:

- conditional and familywise false-supported-claim rate;
- true-authorization rate at fixed false-claim budget;
- interval width and failure rate;
- incremental decision loss under several frozen loss ratios;
- active and fallback rate with opportunity cost;
- exact origins whose decision changed; and
- whether the added gate predicted a base-certificate failure.

Rank, run, spectral, and geometry quantities earn authority only if they predict
target mismatch, coverage failure, or decision loss conditional on the direct
certificate width and standard diagnostics. Otherwise they remain telemetry.

The cleanest causal estimand for a component is a paired policy difference at
the same origin under a frozen candidate, benchmark, data vintage, and fallback.
Do not let a component change the base optimizer and then attribute the entire
portfolio difference to certification.

---

## 10. Required repository rework

These are theorem-consistency defects, ordered by severity.

### P0 — resolve contradictions before another headline experiment

1. **EMPIRICAL_PROTOCOL.md** calls itself v0.2 while containing a v0.3 rule and
   while **confirmatory.v0.3.json** supersedes v0.2.
2. The protocol’s opening thesis still says unsupported exposure “must be
   bounded,” while v0.3 makes **phi** and **psi** disclosure-only.
3. **NoPsi** remains a co-primary ablation and Gate 4 demands it differ from the
   full primary policy, although **psi** no longer changes primary
   admissibility. That gate is structurally impossible unless **NoPsi** changes
   only a secondary construction arm.
4. Gate 2 demands survivor-only failure “in the predicted direction,” but the
   corrected transition theorem proves the sign is free. Replace this with
   coverage of the correct target and accuracy of the signed decomposition.
5. A positive dimension-supply rank and spectral tests still veto a direct
   paired certificate. By Proposition 6, they require proof that they are
   certificate-validity preconditions or independently improve the declared
   loss. Otherwise demote them exactly as **psi** was demoted.
6. Replace the primary **NoPsi** ablation with **NoTransport**,
   **NoContractBinding**, **NoSelectionControl**, or **NoSequentialLedger**—
   components that instantiate the candidate novelty.

### P0 — repair the mathematical scope

7. Add common-payoff linearity and a payoff-map fingerprint to the contract. A
   named payoff type does not prove the query is quadratic for every candidate.
8. Add claim type, benchmark fingerprint, query fingerprint, execution hash,
   cost-model hash, assumption-profile hash, monitoring-family hash, and
   transport-chain hash.
9. Treat absolute risk, paired improvement, tracking error, and economic
   utility as separate certificate types. Do not make one global admissibility
   list answer all four.
10. Replace caller assertions such as a validation boolean with the fingerprint
    of a reproducible validation artifact and an attestation role.

### P1 — remove stale evidence stories

11. **admissibility.py** still states that the GARCH paired score has about 21
    effective observations and that abstention is therefore necessary. Turn 7
    records a median near 397 and says blanket abstention is catastrophic. The
    code comments and policy rationale contradict the project’s own evidence.
12. **LITERATURE_AND_NOVELTY.md** Hypothesis B says run topology has information
    beyond sample length, while **THEOREM_NONIDENTIFIABILITY.md** shows that the
    Gaussian overlap ratio is essentially a function of $(N,J,h)$ and that the
    strongest earlier phase-boundary claim was estimator-relative. Rewrite the
    hypothesis around target transport or non-Gaussian cluster-score
    heterogeneity.
13. **LITERATURE_AND_NOVELTY.md** Hypothesis C still proposes that geometry plus
    rank plus a direct radius should beat the direct radius alone. That is now a
    testable secondary hypothesis, not part of the core, because the primary
    geometry gate was killed.
14. Version identifiers remain **dcqsl-0.2** in the contract and schemas while
    the operative protocol is v0.3. Introduce explicit monotone schema,
    protocol, estimator, and policy versions rather than one overloaded string.

### P1 — turn prose assurance into evidence

15. Every assurance promotion should identify the theorem or calibration
    artifact, exact assumption class, date range, seed manifest, source commit,
    signer, expiry condition, and failure counters.
16. Record separate population-ambiguity, sampling, selection, transport, and
    sequential radii. Do not collapse them into one unexplained width.
17. Add a **quadratic representability passed** field and metamorphic tests of
    weight homogeneity and the parallelogram identity for every payoff engine.
18. Add a representation-equivalence suite with asset rescaling, currency-unit
    changes, ETF and component duplication, exact clones, and redundant linear
    sleeves. The economic query must be invariant even when $p$, weights, and
    Euclidean geometry change.

---

## 11. Theoretical kill conditions

The word **law** is rejected if any of the following remains true after the next
research cycle:

1. Direct paired H-CLUB or Robust H-CLUB with honest selection and the same
   fallback reproduces all benefits.
2. Rank, spectral, run, and geometry telemetry do not predict certificate
   failure or target mismatch conditional on existing widths and diagnostics.
3. The contract-transport radius cannot achieve honest coverage without making
   nearly every decision inactive.
4. Results depend on a weight-dependent policy for which the common quadratic
   payoff representation fails.
5. A selected-query or lifetime false-authorization guarantee is stated using
   only pointwise asymptotic intervals.
6. The economic advantage exists only at an undeclared or implausibly high
   false-positive loss ratio.
7. A different contract can reuse the evidence without an explicit bridge and
   still receive the same assurance label.
8. Asset cloning, scaling, or an equivalent payoff representation changes the
   final authorization.
9. An assurance boolean can be asserted without a bound proof, calibration
   artifact, or accountable signer.
10. The empirical effect vanishes after the base portfolio, risky budget,
    origin set, execution, costs, and fallback are held fixed.

If these fail, P6 remains valuable as an evidence-governance product. It is not
a discovered finance law.

---

## 12. A disciplined naming hierarchy

Until the theorem ladder is completed, use names that reveal assurance rather
than promise universality:

- **P6 Epistemic Solvency Standard** — the product and governance system;
- **Decision-Contract Quadratic Authorization** — the mathematical method;
- **run-support telemetry** — the $n_c(h)$, $m_c(h)$, and $k_{\max}$ diagnostics;
- **query-geometry telemetry** — **phi** and **psi**;
- **earned diversification** — a labeled claim that passed its required bound;
- **DCQSL hypothesis** — the unproved proposition that this architecture adds
  transportable economic value beyond direct certificate baselines.

This preserves the P6 identity while preventing the weakest historical object,
an asset-rank cap, from defining the discovery.

---

## 13. The papers that should eventually be written

### Paper I — identification and impossibility

1. Formal decision contract and quadratic-representability boundary.
2. Identification-annihilator theorem.
3. Contract-mismatch two-point lower bound.
4. Stay versus live transition theorem as a worked special case with sign-free
   gap.
5. Representation and cloning impossibility.
6. Explicit mapping to partial-identification and robust-decision prior art.

This paper can be mathematically honest without claiming portfolio
outperformance.

### Paper II — inference

1. Honest finite-library paired certificate.
2. Run and episode-aware simultaneous bound under a defensible dependence class.
3. Heavy-tail treatment that preserves the mean target.
4. Estimated-state and bridge uncertainty.
5. Anytime-valid monitored authorization.
6. Coverage competition against H-CLUB, Robust H-CLUB, gross bounds, and a raw
   full-pipeline bootstrap.

### Paper III — economic and institutional value

1. Fixed candidate and base estimator across gates.
2. Contract-component factorial design.
3. False-claim-constrained decision loss.
4. Locked multi-market validation and external replication.
5. Governance failure case studies and an assurance ledger.

Only Paper III can support a broad claim that the architecture changes
portfolio construction. Papers I and II establish that it changes the rigor of
what may be claimed.

---

## 14. Final canonical statement

The strongest statement supportable today is:

> Portfolio evidence is contract- and claim-specific. For an executable policy
> family with a common linear payoff representation, the relevant covariance
> object is the exact symmetric query consumed by the decision. Population
> support is determined by whether that query annihilates the contract’s
> observational ambiguity; finite-sample authorization additionally requires a
> selection- and sequence-valid confidence set plus any explicit transport
> charge. Rank, spectral stability, run counts, and unsupported geometry are
> diagnostics unless a theorem connects them to that claim’s coverage or loss.
> A positive robust lower bound establishes an earned claim of diversification,
> not universal economic optimality.

That is smaller than the original slogan, but it is much harder to refute. It
also points to the real breakthrough: turning portfolio-model evidence into a
typed, expiring, composable institutional asset instead of an unqualified
covariance matrix.
