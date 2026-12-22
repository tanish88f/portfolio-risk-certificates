# Decision-Contract Quadratic Support Law

> **SUPERSEDED AS A FREEZE CANDIDATE (2026-09-07).** This file began as v0.2
> and was partially amended with v0.3 rules after outcomes and red-team results
> were known. It therefore cannot be represented as an untouched confirmatory
> preregistration. It also retains recorded contradictions involving supply
> vetoes, the retired `NoPsi` ablation, transition-sign expectations, and the
> interpretation of nominal coverage. A clean v0.4 protocol
> should be drafted and externally frozen
> before examining its designated outcomes. This file remains as provenance.

## Empirical protocol v0.2 — confirmatory, adversarial, and selection-aware

**Status.** This is the confirmatory falsification protocol for the upgraded P6/TPT claim. A study is confirmatory only when this file, the executable configuration, raw-data hashes, code commit, dependency lockfile, source hashes for every reference implementation, and the complete seed manifest are frozen before the locked outcomes are read. Anything influenced by locked outcomes is exploratory. If the nominal test period has already influenced a design choice, replace it with an untouched data vintage or call the exercise a retrospective backtest.

The claim under test is intentionally narrower than return prediction and stronger than covariance cleaning:

> At a decision time, an optimizer may use a covariance risk query only when the exact payoff contract, current state and run age, horizon, dependence, spectral evidence, transition exposure, and optimizer selection leave enough data to certify that query. Unsupported quadratic exposure must be bounded; otherwise the policy must abstain to a predeclared fully invested fallback.

This is not a claim that principal components create economic risk, that an unsupported direction is riskless, or that a state label causes returns. H-CLUB and Robust H-CLUB already establish direct high-confidence assessment of portfolio-risk queries. The proposed novelty, if it survives, is the **decision contract** joining causal run/age conditioning, horizon support, operator dependence, spectral identifiability, optimizer-selection validity, transition-inclusive risk, and an enforceable abstention rule. It is not the existence of a quadratic-risk confidence bound.

---

## 1. Frozen objects, filtration, and payoff contract

### 1.1 Decision time and execution

Let \(\mathcal F_t\) contain only information timestamped as available after the close of trading day \(t\). State labels, universe membership, historical samples, folds, covariance forecasts, support diagnostics, certificates, and proposed weights at origin \(t\) must be \(\mathcal F_t\)-measurable.

The confirmatory backtest applies a one-full-day embargo. A policy computed from \(\mathcal F_t\) is executed at the close of \(t+1\), and its first credited return is from close \(t+1\) to close \(t+2\). Vendor corrections are timestamped by first availability, not their later effective date. Two-sided state smoothers, revised historical regimes, current constituents, and corrected-but-not-yet-known corporate actions are prohibited.

“Causal” below means filtration-causal. It does not mean a causal treatment effect.

### 1.2 Exact horizon payoff; simple returns are never summed

The support law attaches to a named linear payoff contract, not an informal “horizon return.” For one dollar placed in asset \(i\) immediately after origin \(s-1\), let \(G_{s,h,i}\) be its terminal value after exactly compounding all simple total returns on days \(s,\ldots,s+h-1\). If the asset delists, its delisting payoff is realized and the proceeds earn the contemporaneously available Treasury-bill rate through the end of the contract. Define

\[
Y_{s,h,i}=G_{s,h,i}-1,
\qquad
R_{s,h}(w)=w^\top Y_{s,h}.
\]

Thus \(R_{s,h}(w)\) is the exact buy-and-hold payoff on the initial weights, before origin-level trading costs. The covariance query is

\[
q_{s,h}(w;\Sigma)=w^\top\Sigma w,
\qquad
\Sigma=\operatorname{Var}(Y_{s,h}\mid\text{the declared decision contract}).
\]

The implementation must construct \(G\) from daily gross returns or from auditable position-level cash flows. It may not use \(\sum_d r_d\) for simple returns. A separate additive-P&L implementation is permissible only if every daily increment, reset convention, and financing cash flow is declared and the same contract is used in estimation and realization.

Economic wealth is simulated from holdings and cash flows, including drift, delistings, costs, and financing. It is not reconstructed by multiplying initial weights by a sum of simple returns.

### 1.3 State clock and run age

The primary real-data state is a frozen two-state volatility clock. Let \(r^M_t\) be the point-in-time CRSP value-weighted market return and

\[
v_t=\sqrt{\frac{252}{21}\sum_{d=t-20}^t(r^M_d-\bar r^M_{t,21})^2}.
\]

At each date, estimate the 60th and 80th percentiles from the preceding 2,520 observations, excluding the current observation; at least 1,260 are required. Calm enters stress above the lagged 80th percentile, stress exits below the lagged 60th percentile, and otherwise the prior state persists. Labels are saved when first emitted and never revised.

At origin \(t\), \(C_t=c\), and run age \(A_t\) is the number of observed days since the current run began, including \(t\). A run intersecting the left lookback boundary is retained only when an earlier warm-up record identifies its true start; otherwise it is flagged left-truncated and excluded from age-conditioned estimation. The live run is right-censored at \(A_t\); its future length is never used.

Current-age conditioning uses the frozen bins

\[
\mathcal A=\{1{:}5,6{:}10,11{:}21,22{:}42,43{:}84,85+\}.
\]

Every table is also standardized to the empirical distribution of live-origin age bins. Completed-run length is never used as a weight. This prevents long historical episodes from silently defining the target merely because they contain more overlapping rows.

### 1.4 Stay covariance is not decision covariance

Let the first post-origin exit time be

\[
\tau_t=\inf\{j\ge1:C_{t+j}\ne C_t\}.
\]

The survivor object is

\[
\Sigma^{\mathrm{stay}}_{c,h}
=\operatorname{Var}(Y_{s,h}\mid C_s=\cdots=C_{s+h-1}=c),
\]

whereas the investable object is

\[
\boxed{
\Sigma^{\mathrm{dec}}_{c,a,h,t}
=\operatorname{Var}(Y_{t+2,h}\mid C_t=c,A_t\in a,\mathcal F_t),
}
\]

which includes paths that cross a transition and the payoff on the trigger day. A claim about \(\Sigma^{\mathrm{stay}}\) may not be presented as a certificate for \(\Sigma^{\mathrm{dec}}\).

Two historical samples are therefore built at every origin:

1. **Stay sample.** Every completed horizon contract wholly contained in a historical run of \(c\). If the observed run lengths are \(L_1,\ldots,L_J\), its raw count remains
   \[
   n_{\mathrm{stay}}(h)=\sum_{j=1}^J(L_j-h+1)_+.
   \]
2. **All-start decision sample.** Historical contracts starting in \(c\) and the current age bin, whether or not they subsequently leave \(c\). The outcome must be fully observed by \(t\). If episode \(j\) supplies \(N_j\) eligible starts, each row receives weight \(1/N_j\), so every episode has total weight one. Covariance scores are first averaged inside episode and then treated as chronological episode clusters. The conservative count \(n_{\mathrm{start}}(a,h)\) is the number of contributing episodes, not the number of rows. A frozen one-start-per-episode hash sample is a mandatory sensitivity check.

The stay sample supplies information about within-run structure. The all-start sample supplies the decision target and trigger risk. Neither may substitute for the other. The empirical transition probability \(\Pr(\tau\le h\mid c,a)\), a run-cluster 95% upper confidence limit, trigger-day loss, and transition-path variance are mandatory outputs. Fewer than 20 completed historical episodes or fewer than 10 observed transition contracts makes the trigger diagnostic “insufficient”; it never makes the trigger risk zero.

---

## 2. The quadratic support law tested by this protocol

### 2.1 Covariance scores and operator effective sample size

For centered horizon payoffs \(z_i\), define the covariance score

\[
g_i=\operatorname{svec}(z_i z_i^\top-\widehat\Sigma),
\]

where `svec` multiplies off-diagonal elements by \(\sqrt2\), so inner products in score space equal Frobenius inner products in symmetric-matrix space. Plain `vech` without the off-diagonal factor is forbidden.

Let \(A\in\mathbb R^{p(p+1)/2\times d}\) be a frozen score sketch containing:

- the score coordinates of every asset axis;
- the first \(\min(2p,100)\) deterministic Rademacher directions generated from the origin seed;
- the leading fit-fold eigen-directions;
- the sealed base-portfolio query \(\operatorname{svec}(ww^\top)\).

Directions learned from the fit fold are frozen before certificate-fold scores are read. Set \(u_i=A^\top g_i\). For the stay sample, lag pairs are formed only inside the same historical episode. Its Bartlett lag is

\[
q=\min\{n-1,\max[h,\lceil4(n/100)^{2/9}\rceil]\}.
\]

For the decision sample, first average the weighted scores inside each episode and retain the episode start date. Its cluster HAC uses every episode pair separated by \(\Delta\le252\) trading days with Bartlett weight \((1-\Delta/252)_+\); it never treats the last row of one run as the next daily row of another. These rules produce lag-zero score covariance \(\widehat\Gamma_0\) and a positive-semidefinite long-run covariance \(\widehat\Omega\).

With ridge \(\eta=10^{-8}\operatorname{tr}(\widehat\Gamma_0)/d\), define

\[
\widehat{IF}_{\mathrm{op}}
=\max\left\{1,
\lambda_{\max}\left[(\widehat\Gamma_0+\eta I)^{-1/2}
(\widehat\Omega+\eta I)
(\widehat\Gamma_0+\eta I)^{-1/2}\right]\right\},
\qquad
\widehat\rho_{\mathrm{op}}=\widehat{IF}_{\mathrm{op}}^{-1}.
\]

If the generalized eigenproblem is singular, nonfinite, or based on fewer than two usable episode pairs, set \(\rho_{\mathrm{op}}=0\). The Frobenius-average design effect is reported only as an ablation; it is not allowed to hide one nearly non-mixing direction.

For overlapping stay contracts, also compute the exact iid-Gaussian overlap ratio

\[
\rho_{\mathrm{overlap}}
=\left[1+2\sum_{\ell=1}^{h-1}\frac{N_\ell}{N}
\left(1-\frac{\ell}{h}\right)^2\right]^{-1},
\quad
N_\ell=\sum_j(L_j-h+1-\ell)_+.
\]

Set \(\rho_{\mathrm{overlap,start}}=1\) because the decision count is already an episode-cluster count; within-episode overlap may not increase that count.

The primary effective ratios and counts are

\[
\rho_x=\min(\widehat\rho_{\mathrm{op},x},\rho_{\mathrm{overlap},x}),
\qquad
m_x=\rho_x n_x,
\qquad x\in\{\mathrm{stay},\mathrm{start}\}.
\]

The finite score sketch is explicitly a tested lower-resolution proxy for the full covariance operator, not a theorem uniform over the sphere. Full-operator and enlarged-sketch sensitivity panels must show how often the finite sketch misses the oracle worst direction in simulation.

### 2.2 Dependence-preserving spectral null and maximum-angle stability

An MP edge alone is not a level-controlled spike test, especially when \(p>n\), returns are persistent, or the median nonzero eigenvalue is biased. The MP edge remains a diagnostic and uses the MP-median correction appropriate to \(p/m\); algebraic zero eigenvalues and values below \(10^{-12}\lambda_{\max}\) are excluded from the noise fit.

The confirmatory spectral screen is the intersection of two tests performed only on the **fit-fold all-start decision sample**:

1. **Shift-parallel null.** For each of 1,000 null draws, circularly shift each asset independently within each raw historical run, then rebuild exact horizon payoffs, folds, centering, and covariance. This preserves each asset’s serial dependence, volatility clustering, run lengths, and horizon overlap while destroying cross-asset alignment. From the null eigenvalues \(\lambda_j^{*(b)}\), form rankwise medians \(m_j^*\) and the Westfall–Young statistic \(M_b=\max_j\lambda_j^{*(b)}/m_j^*\). An observed rank \(j\) passes only when \(\lambda_j/m_j^*>q_{0.95}(M_b)\). Passing ranks must form a leading prefix.
2. **Raw-pipeline stability.** In each of 500 resamples, resample the complete daily joint record in circular calendar blocks of length \(\ell=\max(2h,63)\), recompute the causal state clock, runs, age sample, horizon payoffs, score ESS, covariance, and eigensystem. Cached horizon rows or labels are prohibited. For leading prefix \(j\), compute
   \[
   d_j^{*(b)}=\|\widehat P_j-P_j^{*(b)}\|_{\mathrm{op}}
   =\sin\theta_{\max,j}^{*(b)}.
   \]
   Prefix \(j\) is stable only if the 90th percentile of \(d_j^*\) is at most \(\sin 20^\circ\). A draw with no support counts as \(d=1\), not as missing.

The spectral rank \(k_{\mathrm{spectral}}\) is the largest leading prefix passing the corrected MP diagnostic, the familywise shift-parallel test, and maximum-principal-angle stability. Average projector overlap cannot replace the maximum-angle condition. If any null calibration is unavailable, \(k_{\mathrm{spectral}}=0\).

As a trigger-risk check, estimate the corresponding stay subspace and report its maximum principal angle from the decision subspace. An angle above \(30^\circ\) is a transition-instability breach. It cannot be repaired by averaging the two spaces.

### 2.3 Dimension-supply ledger

The frozen rank supply is

\[
\boxed{
k_{\max,t}=\min\left[
p_t,
\lfloor\alpha m_{\mathrm{stay},t}(h)\rfloor,
\lfloor\alpha m_{\mathrm{start},t}(a,h)\rfloor,
k_{\mathrm{spectral},t}
\right],
\qquad \alpha=0.50.
}
\]

Let \(U_t\) be the first \(k_{\max,t}\) decision-sample eigenvectors and \(P_t=U_tU_t^\top\). This scalar minimum is legitimate only because all rank caps truncate the same leading decision-sample basis. Any implementation estimating different support spaces must compute and audit their actual common subspace; it may not replace intersection by `min(rank)`.

The rank ledger is a supply diagnostic, not yet a portfolio-risk certificate.

### 2.4 Asset-space and quadratic unsupported exposure

For nonzero risky weights, with \(Q_t=I-P_t\), define

\[
\phi_t(w)=\frac{\|Q_tw\|_2^2}{\|w\|_2^2}.
\]

The covariance query lives in symmetric-matrix space. Projecting \(ww^\top\) into the supported block \(P_t(ww^\top)P_t\) leaves the exact unsupported quadratic fraction

\[
\boxed{
\psi_t(w)
=1-\frac{\|P_tww^\top P_t\|_F^2}{\|ww^\top\|_F^2}
=1-\frac{\|P_tw\|_2^4}{\|w\|_2^4}
=2\phi_t(w)-\phi_t(w)^2.
}
\]

Thus \(\phi\) is a convenient asset-space proxy, not the complete quadratic geometry; cross \(P\)-\(Q\) covariance terms matter. The primary limit is

\[
\psi_t(w)\le\beta=0.19,
\]

equivalent to \(\phi_t(w)\le 0.10\). Both values, absolute unsupported norm, and projector-uncertainty intervals are reported. These ratios are leverage-invariant, so scalar de-risking cannot cure a breach.

### 2.5 Direct quadratic-risk certificate and optimizer-selection validity

For a frozen query \(w\), the quantity that matters is

\[
\epsilon_{t,\delta}(w)
\ge
\left|w^\top(\widehat\Sigma_t-\Sigma^{\mathrm{dec}}_t)w\right|
\quad\text{with target coverage }1-\delta=0.95.
\]

At each origin, partition the raw trailing record into nonoverlapping 252-day calendar superblocks, starting at the oldest day. Assign whole superblocks by a frozen hash of `(block-start, origin)` to **fit** and **certificate** in a 2:1 ratio. Contracts crossing a superblock boundary are discarded, and a 63-day purge is removed on both sides of every fit/certificate boundary. No raw observation or overlapping horizon contract appears in both folds. The live partial block is fit-only. Episode identifiers remain clustering units inside each fold; a long episode that spans folds is separated by the purge and flagged for a sensitivity analysis that drops the entire episode.

All state-space choices, directions, covariance models, and portfolio weights are learned on the fit fold and sealed. On the untouched certificate fold, calculate both:

- the sample-covariance H-CLUB of Fan, Liao, and Shi for the fixed risk query; and
- Robust H-CLUB of Fan, Han, Liu, and Vickers, including its prescribed split/bootstrap for heavy-tailed data.

Reference algorithms, assumptions, and source hashes are frozen. The confirmatory radius is the larger finite bound. If \(q_{\mathrm{fit}}(w)=w^\top\widehat\Sigma_{\mathrm{fit}}w\), \(q_{\mathrm{cert}}(w)\) is the certificate-fold estimate, and \(H_{.95}(w)\) is the direct certificate-fold bound, use the conservative transported radius

\[
\epsilon_{.95}^{\mathrm{transport}}(w)
=|q_{\mathrm{fit}}(w)-q_{\mathrm{cert}}(w)|+H_{.95}(w).
\]

The certificate passes only if it is finite, both reference procedures are computable, and

\[
\frac{\epsilon_{.95}^{\mathrm{transport}}(w)}
{\max(q_{\mathrm{fit}}(w),v_{\min,t})}
\le \tau_q=0.50,
\]

where \(v_{\min,t}=10^{-6}\) times the fit-fold median positive asset horizon variance. The floor prevents numerical division only; it never changes the realized target or creates a favorable loss.

This transport is meaningful only under the stated conditional mixing and local-stationarity assumptions. It is not a distribution-free certificate for an arbitrarily drifting \(\Sigma_t^{\mathrm{dec}}\). Split certificate superblocks chronologically, compute the sealed query on both halves, and declare a drift breach when their absolute difference exceeds the sum of their 95% bounds. A drift breach forces fallback. R-DRIFT measures how often this diagnostic fails to protect the next decision; any claimed real-data coverage is forward empirical calibration, not an assumption-free theorem.

A pointwise bound computed after optimizing \(w\) on the same observations is **selection-invalid** and excluded from all confirmatory gates. It may appear only as an explicitly labeled diagnostic. A same-sample construction is confirmatory only if it supplies a proven uniform bound over the entire feasible weight set or reruns the complete optimizer inside every outer resample and demonstrates selected-policy coverage. The primary specification uses the honest purged-superblock split.

### 2.6 Admissibility and fully invested fallback

**v0.3 change — the geometry gate is a disclosure, not a veto.** Audit finding 01 established that the frozen limit \(\psi\le0.19\) rejects diversification that is real and that the direct paired certificate correctly grants. In a one-factor market a shrunk minimum-variance candidate delivering a genuine 50% true-variance reduction was certified in 100% of replicates and vetoed by the geometry gate in 100% of replicates (median \(\psi=0.977\)); under \(\Sigma=I\) at \(p=100\) equal weight breached \(\psi\) while passing the direct certificate with relative radius 0.180, and `repair_to_support` was infeasible. Under the v0.2 rule every such origin routed to the fallback, which made Gate 6 unreachable and Gate 3 self-contradictory. The former condition 3 is therefore removed from the blocking set and recorded in the ledger at assurance level `geometry-disclosure`.

The Full Decision-Contract policy may use its constrained allocation only if all of the following pass:

1. \(k_{\max,t}>0\);
2. the shift-parallel and maximum-angle spectral tests pass;
3. the direct paired diversification certificate exists, is selection-valid, has a validated dependence policy, has a verified equal risky budget, and has a lower confidence bound strictly above the materiality charge;
4. the 95% transported quadratic-risk radius is at most 50% of predicted risk;
5. the fit/certificate drift diagnostic does not breach;
6. the stay/decision maximum angle is at most \(30^\circ\);
7. all solver residuals are at most \(10^{-8}\).

Reported alongside, and never blocking: \(\phi_t(w)\), \(\psi_t(w)\), the absolute unsupported norm, the projector-uncertainty interval, and a boolean recording whether the allocation *would* have breached the retired v0.2 geometry gate. A geometry breach may never block a candidate whose condition 3 certificate has passed, and may never trigger `repair_to_support`. Repair remains available as an opt-in construction aid; it is not a remedy the admissibility rule demands.

This rule is executable, not prose: it is implemented in `p6tpt.admissibility.decision_contract_admissibility` and regression-tested in `tests/test_v03_psi_disclosure.py`, so the protocol document and the implementation cannot silently drift.

> **Open defect, recorded not fixed.** Conditions 1 and 2 are the same class of screen as the retired condition 3: `THEORY.md` §14 states that with \(k=0\), \(\phi=1\) for every nonzero risky portfolio while a predeclared scalar risk query may still be estimable, so a rank or spectral screen can also veto a query that condition 3 certifies. This turn demotes only \(\psi\). Whether conditions 1 and 2 must follow it is deferred to the turn that treats the supply screens, and until then they remain blocking. They are disclosed separately in the ledger so the ablation can measure how often they bind.

Failure is epistemic abstention, not permission to earn a perfect cash score. The primary fallback is the fully invested long-only `NLS-Global` portfolio formed at the same origin; if it is numerically unavailable, the fallback is fully invested equal weight. No post-hoc fallback hierarchy is allowed.

All primary construction methods satisfy \(\mathbf1^\top w=1\), \(w_i\ge0\), use one unit of risky capital, and have no discretionary cash or leverage. Temporary delisting proceeds are the only cash and remain part of realized wealth. A 10%-volatility scaling/cash implementation is reported separately and cannot enter a diversification gate.

The primary analysis is intent-to-treat (ITT): every scheduled origin is included, and abstentions receive the fallback’s realized outcome and trading cost. Report the decomposition

\[
\Delta_{\mathrm{ITT}}
=\Pr(\text{active})\Delta_{\mathrm{active}}
+\Pr(\text{fallback})\Delta_{\mathrm{fallback}},
\]

plus the fallback opportunity cost relative to the unconstrained base policy. An active-origin-only result is secondary and cannot rescue an ITT failure.

---

## 3. Three sealed empirical layers

### Layer I — hostile mechanism and coverage study

Run all synthetic DGPs in Section 4 before real-data construction tables are opened. Test familywise spectral size, power, operator-ESS conservatism, maximum-angle recovery, direct-certificate coverage, optimizer-selection coverage, transition failure, and oracle regret. The implementation fails before finance results are considered if invariance, null size, or certificate coverage gates fail.

### Layer II — fixed sealed-query audit and forecast calibration

On each fit fold generate and seal the following fully invested noncash query weights before the certificate fold or forward outcome is read: equal weight, NLS-State GMV, NLS-Global GMV, RMT GMV, HRP, volatility-only inverse-volatility, regime-aware risk parity, and 20 deterministic Dirichlet long-only portfolios. Every covariance forecaster predicts risk for **the same sealed weight and the same future payoff**.

For a fixed query \(w\), the primary forecast score is the Gaussian variance loss

\[
L_{\mathrm{QLIKE}}(R^2,\widehat v)
=\frac{R^2}{\widehat v}+\log\widehat v,
\qquad \widehat v\ge v_{\min,t}>0.
\]

This finite form does not take \(\log R^2\) and does not clip a zero realized payoff into a perfect score. Nonpositive or nonfinite forecasts are estimator failures and use the predeclared diagonal-variance fallback forecast; the failure remains counted.

QLIKE is compared across forecast methods **only within the same sealed query**. It is never used to declare that one allocation beats another allocation, because changing \(w\) changes the realized target. Report fixed-query QLIKE differences, Mincer–Zarnowitz intercept/slope, mean \(R^2-\widehat v\), H-CLUB and Robust H-CLUB widths, certificate pass rates, and—where simulation truth is known—coverage of \(q(w;\Sigma)\).

### Layer III — construction and diversification

Apply every policy to the same origin and future path. Allocation comparisons use economic outcomes, not cross-allocation QLIKE. The primary paired diversification gain against baseline \(B\) is

\[
DG_B=1-\frac{\operatorname{Var}(R^{\mathrm{net}}_{\mathrm{Full}})}
{\operatorname{Var}(R^{\mathrm{net}}_B)},
\]

with the variance ratio and its paired simultaneous lower confidence bound computed by resampling complete calendar holding blocks. Also report annualized net certainty equivalent

\[
CE(M)=252\bar r_M^{\mathrm{net}}
-\frac{\gamma}{2}252\operatorname{Var}(r_M^{\mathrm{net}}),
\qquad \gamma=5,
\]

oracle variance regret in simulation, expected shortfall, drawdown, turnover, concentration, and transition loss. The ITT diversification-gain lower confidence bound is the primary construction endpoint.

---

## 4. Mandatory hostile simulations

### 4.1 Common design

Each cell uses 1,000 independent replicates, 5,040 warm-up/development days, and 2,520 locked days. Origins are spaced by \(h\), with common random numbers for all methods. The primary grid is

\[
p\in\{25,50,100,250\},\qquad
h\in\{5,21,63\},\qquad
\nu\in\{3,5,\infty\}.
\]

The seed is the first 64 bits of `SHA256("P6DC|DGP|cell|replicate")`; no seed may be replaced. Population eigenvectors use Haar orthogonal matrices from sign-normalized QR. All simulation truth—including \(\Sigma^{\mathrm{stay}}\), \(\Sigma^{\mathrm{dec}}\), identifiable rank, worst score direction, and oracle constrained portfolio—is saved before estimates are computed.

### 4.2 DGP catalogue

| ID | Frozen process | Hostile purpose |
|---|---|---|
| N-IID | Cross-sectionally independent iid Gaussian assets with identity covariance; include \(p<n\), \(p=n\), and \(p>n\). | Familywise false-spike size, numerical zero eigenvalues, and abstention under no structure. |
| N-AR | Independent assets, each AR(1) with \(\rho\in\{0.8,0.95,0.99\}\), rescaled to unit unconditional variance. | Persistent but cross-sectionally isotropic null that can manufacture stable false PCs under ordinary MP/bootstrap. |
| N-GARCH | Independent GARCH(1,1), \((\alpha,\beta)=(0.08,0.90)\), with common and independent volatility variants but zero return correlation. | Heteroskedastic spectral false positives and dependence-preserving null calibration. |
| N-ELLIP | Identity-shape elliptical \(t_3\), \(t_5\), and 1% additive 10-sigma contamination. | Heavy tails, deliberate violation of light-tail H-CLUB assumptions, and Robust H-CLUB necessity. |
| D-ONE | One Haar direction follows AR(1) \(\rho=0.98\); the other \(p-1\) directions are iid with matched unconditional variance. | A nearly non-mixing direction hidden by a Frobenius-average ESS. |
| S-BBP | Spiked covariance with ranks 1 and 5 and spike strengths \(0.9,1.0,1.1,1.5,2,4\) times the finite-cell MP boundary. | Size/power curve, weak-spike uncertainty, and rank-prefix behavior. |
| S-TIE | Five spikes with exact ties, near ties, and Haar rotations inside the tied block. | Subspace rotation invariance and maximum-angle stability. |
| R-SM | Two-state semi-Markov process with discrete-Weibull durations, decreasing/increasing hazards, and state-specific rank-five covariance. | Duration dependence, current-age conditioning, unequal runs, and length bias. |
| R-DRIFT | R-SM with a 5-degree loading rotation per completed run and a continuous 30-degree within-long-run drift. | Obsolete PCA and raw-pipeline instability. |
| R-TRIG | R-SM plus a transition-day mean jump and covariance multiplier \(\kappa\in\{4,16,64\}\), with loadings rotating 45 degrees after exit. | Stopped/trigger risk and failure of survivor covariance as a decision certificate. |
| F-DENSE | One-state full-rank covariance with Haar eigenvectors and eigenvalues log-spaced from 0.5 to 2. | Negative control: regular covariance cleaning should be hard to beat and forced low rank may harm. |
| CLONE | Duplicate 1, 5, and 20 assets exactly and with \(10^{-6}\) noise. | Representation/ambient-dimension fragility and company-level deduplication. |
| JUMP | Rank-five diffusion plus asynchronous jumps and nonsynchronous missing observations generated before filtering. | Missingness, tail, and preprocessing leakage stress. |

State paths in R-SM/R-DRIFT/R-TRIG are observed perfectly in the mechanism panel. Secondary panels add 10% one-sided real-time label noise and a causal classifier with a frozen confusion matrix. Results with oracle labels cannot be described as deployable performance.

### 4.3 Simulation endpoints and required invariances

For every cell report:

- \(\Pr(k_{\mathrm{spectral}}>0)\), familywise over-support, rank bias, and rank RMSE;
- maximum-principal-angle and Frobenius projector loss;
- oracle versus estimated \(\rho_{\mathrm{op}}\), effective count, and worst missed covariance-score direction;
- \(\phi\), \(\psi=2\phi-\phi^2\), true query-error radius, and direct-certificate coverage/width;
- coverage for a prespecified fixed weight, the fit-fold optimizer-selected weight, and an intentionally same-sample selected weight labeled invalid;
- oracle variance regret, paired diversification gain, ITT fallback cost, turnover, and solver feasibility;
- stay, all-start, transition, trigger-day, and run-age-stratified results.

The following metamorphic tests are exact up to \(10^{-10}\): asset permutation invariance; orthogonal rotation invariance for unconstrained geometry; portfolio and return-unit scale invariance; invariance to eigenvector signs and rotations inside tied eigenspaces; \(\psi=2\phi-\phi^2\); and equality of raw payoff reconstruction to direct gross-return compounding. The clone DGP must either deduplicate economic units before defining \(p\) or issue an explicit representation breach.

---

## 5. Real-data study

### 5.1 Panels and untouched splits

**Primary: CRSP US equities.** Use daily CRSP common shares (share codes 10/11; exchanges 1/2/3) from 1980-01-02 through 2025-12-31. The first ten years are warm-up. Combine ordinary and delisting returns exactly as \((1+RET)(1+DLRET)-1\). Missing values are never blanket-filled. An ordinary return may be set to zero only when the point-in-time record shows the security active with valid prices on both bounding observations; otherwise the security is ineligible.

At each origin, collapse listed share classes to the largest point-in-time class per company, then select the largest 100 companies with price at least USD 5 and a complete usable estimator history. Current/future survival is not required. Delisting cash flows remain in realized payoffs.

**Replication A: 49 value-weighted US industries.** Use the contemporaneous Kenneth French daily panel. It removes security-selection mechanics but is not independent of CRSP.

**Replication B: liquid multi-asset futures or total-return indices.** Freeze a point-in-time panel spanning equities, nominal bonds, inflation-linked bonds, credit, commodities, and currencies. This is the mandate-matched panel for regime-aware risk parity. Contract roll, collateral yield, and back-adjustment rules are frozen before testing.

Calendar split:

- development: 1990-01-02–2004-12-31;
- validation and final freeze: 2005-01-03–2014-12-31;
- locked test: 2015-01-02–2025-12-31.

If any locked interval informed v0.2, it is retrospective and a later untouched vintage is required for a confirmatory label. Trailing estimators may use earlier splits; outcomes may not. All vendor extracts, macro vintages, option data, and French files receive SHA-256 hashes.

### 5.2 Horizons, origins, and common implementation

The confirmatory horizon is \(h=21\); \(h=5,63\) are frozen secondary horizons. Origins are spaced by their horizon so credited blocks do not overlap. All methods use the same universe, one-day embargo, exact payoff engine, long-only fully invested risky budget, and 10-bp one-way trading cost. Cost sensitivities are 0, 25, and 50 bp.

The common base problem is long-only global minimum variance:

\[
\min_w w^\top\widehat\Sigma w
\quad\text{s.t.}\quad
\mathbf1^\top w=1,\;w\ge0.
\]

Solvers use tolerance \(10^{-9}\), at most 2,000 iterations, and the identical deterministic multistart set: base weight, equal weight, all simplex vertices, supported positive rays, and 16 seed-fixed Dirichlet points. A result is accepted only when objective and weights are finite and every constraint residual is at most \(10^{-8}\). Method-specific failure invokes that method’s predeclared fully invested fallback; it never invokes cash.

### 5.3 Full Decision-Contract construction

`Full-DCQS[NLS]` uses analytical nonlinear shrinkage on the fit-fold decision rows to form its base allocation. Under v0.2 it then solved a repair problem carrying \(\psi_t(w)\le0.19\) as a hard constraint in the feasible set. **That constraint is removed in v0.3.** A constraint inside the feasible set is a veto whether or not an explicit gate exists, so retaining it would have reinstated audit finding 01 through the solver rather than through Section 2.6. The base allocation is used directly:

\[
w^{\mathrm{DCQS}}_t=w^{\mathrm{base}}_t,
\qquad
\mathbf1^\top w=1,\;w\ge0,
\]

and admissibility is decided afterwards by Section 2.6, where the direct paired certificate governs. \(\phi_t\) and \(\psi_t\) are recomputed from the returned weights and recorded as disclosures. The base covariance forecast is not silently eigenvalue-clipped by P6. Results are labeled by the underlying estimator.

A geometry-constrained variant, `DCQS-psi-constrained[NLS]`, retains the v0.2 repair problem and is reported as a **secondary arm only**. It exists so the study can measure what the retired constraint cost, and it may not enter any primary gate.

---

## 6. Mandatory baselines and ablations

Every implementation, constant, and source hash is frozen. Every construction baseline is fully invested for the primary diversification comparison.

### 6.1 Covariance and allocation baselines

1. **NLS-State and NLS-Global.** Analytical nonlinear shrinkage on matched state rows and all trailing rows, respectively.
2. **RMT-State and RMT-Global.** Trace-preserving eigenvalue clipping with an MP-median-corrected noise fit and no support constraint.
3. **HRP.** Correlation distance, single linkage, deterministic quasi-diagonalization, and recursive bisection.
4. **Volatility-only fully invested.** Weights proportional to inverse fit-fold volatility. A conventional 10%-target/cash version is reported separately; Full DCQS must beat its CE, but it is excluded from the equal-risk-capital diversification ratio.
5. **Equal weight.** Fully invested sanity control.
6. **Zhao–Chakrabarti–Muthuraman bounded-noise and signal-only portfolios.** Author procedure, mandate-matched long-only budget, and frozen reference code.
7. **Regime-aware risk parity.** A line-by-line, source-hashed replication of de Longis, Happersberger, Hixon, Lian, and Nolte, [*Regime-Aware Risk Parity: Conditioning the Covariance Matrix on Macroeconomic and Stock Market Regimes*](https://doi.org/10.3905/jpm.2026.1.818) (Journal of Portfolio Management 52(5), 2026). Macroeconomic variables use true vintage dates; market indicators, including the implied-volatility term structure, use closing values available at the origin. Model training ends in validation. Report both the authors’ multi-asset mandate and a state-conditioned equal-risk-contribution version on common panels.
8. **EPO and strategy-specific eigenvector shrinkage.** Frozen author or documented replication implementations; secondary novelty controls.

### 6.2 Direct risk-certificate baselines

These are mandatory because they directly precede the quadratic-risk claim:

1. **H-CLUB:** Fan, Liao, and Shi, [*Risks of Large Portfolios*](https://arxiv.org/abs/1302.0926).
2. **Robust H-CLUB:** Fan, Han, Liu, and Vickers, [*Robust Inference of Risks of Large Portfolios*](https://arxiv.org/abs/1501.02382).
3. **Crude gross-exposure bound:** \(\|w\|_1^2\|\widehat\Sigma-\Sigma\|_{\max}\), evaluated only where simulation truth permits.
4. **Raw block-bootstrap query interval:** the complete fixed-query pipeline rerun on raw daily blocks.

Compare coverage, width, failure rate, and selected-weight validity. A narrower interval that undercovers loses. Full DCQS cannot claim novelty merely because its direct bound reproduces H-CLUB.

Two construction controls make those precedents decision-comparable. `HCLUB-Gate[NLS]` and `Robust-HCLUB-Gate[NLS]` start from the identical sealed NLS base portfolio, apply only the corresponding 50%-relative-radius rule, and otherwise use the same fully invested fallback. They contain no run-rank, spectral, \(\psi\), or transition-angle gate. Full DCQS must beat these controls to show that the rest of its decision contract adds value beyond an existing quadratic-risk certificate.

### 6.3 Mechanism ablations

The co-primary ablations are:

1. `NoRun`: all horizon contracts, including state crossings, supply the run clock.
2. `NoPsi`: compute the full audit but do not constrain unsupported quadratic exposure.
3. `NoCertificate`: impose rank and \(\psi\) but omit the direct query certificate.
4. `NoTrigger`: use survivor rows as if they were the decision target.
5. `AverageESS`: replace operator/worst-direction ESS by the Frobenius-average design effect.

Secondary ablations remove shift-parallel analysis, replace maximum angle by mean overlap, set \(\rho=1\), remove the spectral intersection, use \(h=1\) support for an \(h\)-day decision, and reproduce old static rank-capped PCA. An ablation is recomputed from raw data; it may not reuse Full DCQS’s favorable intermediate outputs.

---

## 7. Resampling, leakage controls, and inference

### 7.1 Full-pipeline resampling rule

Every algorithm-uncertainty resample starts from the raw daily joint record. It must rerun, in order: timestamps and availability filters, universe construction, causal state clock, run starts and ages, exact horizon payoff construction, episode-balanced sampling, fold assignment, score sketch, operator ESS, spectral null/stability, covariance estimation, base optimizer, support repair, direct certificate, and fallback decision.

Resampling precomputed horizon rows, eigenvalues, projectors, or optimizer residuals is prohibited. A resample that loses a state, support, or feasible solution returns zero support/fallback and remains in the distribution. The same raw resample and seed are applied to all methods.

Specialized shift-parallel draws may hold saved causal state labels and runs fixed because their null purpose is to destroy cross-asset alignment while preserving marginal dependence. They are never used as general algorithm bootstrap draws.

### 7.2 Hard leakage invalidators

The following invalidate confirmatory status:

1. any revised, smoothed, or future-informed state label;
2. any horizon contract ending after the origin in estimation or certification;
3. any future-informed universe, survivorship, price, macro vintage, or delisting rule;
4. any raw observation, superblock, or overlapping payoff shared by fit and certificate folds, or any unpurged long episode spanning both;
5. any preprocessing, direction, weight, or hyperparameter learned after certificate-fold or outcome access;
6. any pointwise certificate applied to a weight selected on the same sample and called selection-valid;
7. any cached-row bootstrap presented as full-pipeline uncertainty;
8. any construction QLIKE comparison across different weights;
9. any cash stand-down substituted for the fully invested fallback;
10. any omitted origin, failed seed, solver failure, or transition outcome;
11. any duplicate economic unit allowed to inflate \(p\) without a representation breach;
12. any post-unblinding threshold or baseline change without a public incident report and full rerun.

### 7.3 Paired inference

All construction differences are paired at identical origins. Use 10,000 circular calendar-block bootstrap samples with approximately one year per block: 12 origins for \(h=21\), 50 for \(h=5\), and 4 for \(h=63\). Recompute variance, diversification gain, CE, and tail risk inside every draw. Do not bootstrap already annualized summary statistics.

Use one-sided 5% Romano–Wolf stepdown familywise inference across all mandatory construction baselines, five co-primary ablations, both primary real-data panels, and the two primary construction endpoints. Report unadjusted and adjusted values plus 95% simultaneous intervals. The primary economic claim is the simultaneous lower confidence bound, not the point estimate.

Fixed-query forecast inference clusters jointly by calendar origin and query identity. QLIKE differences are paired only for identical `(origin, query, realized payoff)` cells. Certificate coverage in simulation uses Wilson intervals by DGP cell; cells are never pooled to hide undercoverage. Monte Carlo standard errors and common-random-number paired intervals are mandatory.

Missing origins are not silently intersected away. ITT uses every scheduled, data-eligible origin. Report a common-origin numerical diagnostic secondarily and a flow table of scheduled, eligible, supported, certified, repaired, active, fallback, transitioned, and scored origins.

---

## 8. Frozen values

| Quantity | Frozen value |
|---|---:|
| Primary equity dimension | 100 companies |
| Lookback | 2,520 trading days |
| Primary / secondary horizons | 21 / 5, 63 days |
| State entry / exit percentile | 80% / 60% |
| State-volatility window | 21 days |
| Age bins | 1–5, 6–10, 11–21, 22–42, 43–84, 85+ |
| Fit:certificate superblock assignment | 2:1 by frozen hash |
| Cross-fold purge | 63 calendar trading days |
| Support safety factor \(\alpha\) | 0.50 |
| Quadratic unsupported limit \(\beta\) | 0.19 (equiv. \(\phi\le0.10\)) |
| Direct relative-radius limit \(\tau_q\) | 0.50 |
| Shift-parallel draws / familywise level | 1,000 / 5% |
| Stability draws | 500 |
| Stability max-angle threshold | 20° at 90th percentile |
| Stay/decision max-angle limit | 30° |
| Raw calendar block length | \(\max(2h,63)\) days |
| Decision-cluster HAC bandwidth | 252 trading days |
| Primary one-way cost | 10 bp |
| Risk aversion \(\gamma\) | 5 |
| Solver tolerance / iterations | \(10^{-9}\) / 2,000 |
| Simulation replicates | 1,000 per cell |
| Outcome bootstrap draws | 10,000 |
| Familywise level | 5%, one-sided |

Sensitivity panels vary one item at a time: \(\alpha\in\{0.25,0.75\}\), lookback \(\{1,260,5,040\}\), costs \(\{0,25,50\}\) bp, state thresholds \(\{(70,50),(90,70)\}\), score-sketch dimension \(\{2p,4p,8p\}\), raw block length \(\{h,2h,4h,63\}\), and direct-radius limit \(\{0.25,1.00\}\). None may replace the frozen primary result.

The \(\beta\) panel \(\{0.0975,0.36\}\) (equivalent to \(\phi\in\{0.05,0.20\}\)) no longer applies to the primary arm, because \(\beta\) is not a threshold there — geometry is disclosed, not enforced. It is re-scoped to the secondary arm `DCQS-psi-constrained[NLS]`, where it measures how sensitive the retired constraint's cost was to where the threshold sat. Audit finding 01 also showed the panel could not have rescued v0.2 in any case: the \(\psi\) value a realistic shrunk-GMV candidate actually attains is ≈0.98, so a 60% active rate would have required \(\beta\approx0.98\), far outside the panel's upper end of 0.36.

---

## 9. Quantitative kill gates

The phrase **new Decision-Contract Quadratic Support Law** is rejected unless every gate passes on the frozen implementation.

### Gate 0 — numerical identity and null control

- Every metamorphic identity in Section 4.3 passes to \(10^{-10}\).
- In each N-IID null cell, the Wilson 95% upper confidence limit for \(\Pr(k_{\mathrm{spectral}}>0)\) is at most 7.5%, with point estimate at most 5%.
- The same point estimate is at most 5% in N-AR and N-GARCH after shift-parallel correction. Ordinary MP and ordinary block-bootstrap failures are expected controls, not excuses.
- In N-ELLIP \(t_5\) and contamination cells, the false-support point estimate is at most 7.5%; the \(t_3\) result is a mandatory assumption-violation stress and may not be pooled away.
- No \(p>n\) numerical zero may be counted as a positive noise eigenvalue.

Failure means the spectral mechanism is miscalibrated; no portfolio result can rescue it.

### Gate 1 — honest quadratic-certificate coverage

At nominal 95%, the Wilson lower confidence bound for coverage must be at least 92.5% in every N-IID, N-AR, N-GARCH, D-ONE, S-BBP, R-SM, and R-TRIG primary cell for both a prespecified query and the fit-fold optimizer-selected query. Robust H-CLUB must be used in heavy-tail cells. Same-sample selected-weight undercoverage must be shown and may not enter the claim.

Full DCQS must not be wider than the crude gross-exposure bound at the median in at least 90% of primary cells. It need not beat H-CLUB or Robust H-CLUB in width; failure to match their coverage and informativeness means it adds no usable certification law.

### Gate 2 — transition and duration honesty

In R-TRIG, the survivor-only method must fail in the predicted direction, while Full DCQS maintains Gate 1 coverage for \(\Sigma^{\mathrm{dec}}\). Age-stratified coverage must pass in every age bin with at least 100 replicate-origins. Episode-balanced results must differ from row-weighted results when the DGP imposes length bias. If Full DCQS passes only stay paths or silently averages away trigger losses, the decision-law claim is killed.

### Gate 3 — paired construction dominance

On the locked CRSP panel, the simultaneous 95% lower confidence bound for ITT diversification gain must be strictly positive against `NLS-State`, `NLS-Global`, `RMT-State`, `RMT-Global`, Zhao bounded-noise, Zhao signal-only, HRP, volatility-only fully invested, `HCLUB-Gate[NLS]`, `Robust-HCLUB-Gate[NLS]`, and regime-aware risk parity wherever mandate-matched. The point estimate must be at least 5% against both NLS variants and both RMT variants.

Against every mandatory baseline, the simultaneous lower confidence bound for net CE gain must be nonnegative; against NLS, RMT, HRP, conventional volatility targeting, both H-CLUB gates, and regime-aware risk parity it must be at least 25 bp/year. All bounds are ITT and include fallback opportunity cost and turnover.

Failure against NLS or RMT means covariance cleaning has not been surpassed. Failure against either H-CLUB gate means the larger decision contract has not added value beyond an established direct risk certificate. Failure against regime-aware risk parity means regime conditioning has not been surpassed. Failure against HRP or volatility controls means the added machinery has not beaten simpler diversification.

### Gate 4 — mechanism survives ablation

Against each of `NoRun`, `NoPsi`, `NoCertificate`, `NoTrigger`, and `AverageESS`, the simultaneous lower bound for ITT diversification gain must be at least 2%, and the simultaneous lower bound for CE gain must be at least 10 bp/year. In D-ONE, operator ESS must reduce over-support and selected-query undercoverage relative to AverageESS. If any co-primary ablation matches Full DCQS, that named mechanism is not identified.

### Gate 5 — fixed-query predictive content

Within identical sealed queries, the Full DCQS underlying state/decision forecast must have lower mean QLIKE than NLS-Global and RMT-Global with a simultaneous 95% interval excluding zero, and its Mincer–Zarnowitz calibration slope interval must include one. A support/certificate breach must predict larger subsequent absolute calibration error within the same query family, state, age bin, horizon, and predicted-variance decile. Cross-query QLIKE comparisons are prohibited.

**This is now the only gate in which \(\psi\) carries authority, and the authority is predictive, not executive.** A disclosure earns its place in the ledger by forecasting something a committee needs to know. Gate 5 tests exactly that: does a recorded geometry breach predict larger subsequent calibration error? Failing it does not block any allocation — it demotes \(\psi\) further, from a reported disclosure to a quantity with no demonstrated content, and the release must then either remove it or state plainly that it is retained without evidence.

H-CLUB and Robust H-CLUB empirical widths and pass rates must be disclosed even when they dominate the proposed certificate.

### Gate 6 — operational nontriviality and negative controls

- Active Full DCQS allocations occur on at least 60% of scheduled CRSP origins; fallback use is at most 40% and verified repair succeeds on at least 95% of otherwise admissible origins.
- Median incremental one-way turnover is no more than 25 percentage points per rebalance.
- In F-DENSE, the 95% lower bound for CE loss versus NLS is no worse than -25 bp/year and diversification-gain point estimate no worse than -2%.
- Effects have the predicted sign on the 49-industry and multi-asset replication panels and in S-BBP, R-SM, and R-DRIFT.

The fully invested fallback prevents coverage and CE from being manufactured by sitting in cash. Success only on active origins, only under oracle state labels, only in low-transition runs, or only in one favorable DGP is failure.

Failure of any gate changes the conclusion, not the gate. The permissible fallback statement is:

> P6/TPT is a conditional covariance audit or regularization overlay under the tested settings; it has not established a new decision-contract law.

---

## 10. Immutable audit and reporting package

Every origin-method record contains at least:

- data vintage, origin, execution date, horizon, exact payoff-contract version, universe and company identifiers;
- state, current run age/bin, causal threshold history, run starts, truncation/censoring flags, run lengths, and transition-hazard upper limit;
- stay/start raw counts, episode counts, overlap ratio, operator and Frobenius-average ESS, stay-lag and decision-bandwidth rules, score-sketch hash, and effective counts;
- corrected MP diagnostics, all shift-null thresholds, familywise statistic, spectral rank, maximum-angle distribution, stay/decision angle, and supported rank;
- base and final weights, requested rank, \(\phi\), \(\psi\), absolute unsupported norm, projector interval, and every breach;
- fit/certificate superblock and episode IDs, purge membership, H-CLUB, Robust H-CLUB, transported radius, relative radius, chronological drift statistic/bounds, selection-validity flag, and certificate result;
- optimizer starts, exit code, objective, residuals, independently verified feasibility, active/fallback reason, fallback weights, and fallback opportunity cost;
- realized stay/transition/trigger payoff, costs, turnover, wealth, and every code/config/data/source hash.

The final release includes this frozen file, machine-readable configuration, raw provenance, point-in-time universes, exact reference implementations, source and environment hashes, seed manifest, immutable per-origin JSON, origin-flow diagram, null-size and coverage tables, rank-budget waterfalls, angle diagnostics, certificate width/coverage comparisons, fixed-query QLIKE/calibration tables, ITT diversification and CE tables with simultaneous intervals, every ablation, every transition and age split, all failed seeds/origins, and a signed post-unblinding analysis log.

The central empirical question is no longer whether a regularized matrix can produce weights. It can. The question is whether a **specific optimized quadratic risk query**, for the **actual payoff contract and live transition process**, was earned by the data before capital was committed—and whether enforcing that requirement creates diversification that survives the closest statistical precedents, regime-aware allocation, hostile nulls, transitions, costs, honest selection, and an untouched test.
