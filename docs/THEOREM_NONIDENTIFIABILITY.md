# Stay-covariance does not identify decision-covariance

## 0. Errata — what the first draft of this file got wrong

This document was rewritten after an adversarial referee pass. Three of four
referees returned **flawed**. Every substantive finding was independently
reproduced before being acted on. The autopsy is recorded here rather than
quietly patched.

| v1 claim | Status | What killed it |
|---|---|---|
| Thm 1(ii): \(q^{\mathrm{dec}} = h w'\Sigma_c w + \nu_h\gamma(v'w)^2\), "an identity" | **DEAD** | Post-transition days lie in the *successor* regime \(c'\) and carry \(\Sigma_{c'}\), not \(\Sigma_c\). The proof silently set \(\Sigma_{c'}=\Sigma_c\), which annihilates the regime-conditioning premise. Reproduced: the v1 formula errs 6.8% at \(\gamma=0\) with a calmer successor and 19.4% with a wilder one. **The error is nonzero at \(\gamma=0\)** — it was never about the shock. |
| Cor 1.1: "stay-covariance never overstates decision risk; it understates it, always" | **DEAD** | The sign is indeterminate. Reproduced with \(\Sigma_{c'} = 0.25\Sigma_c\): stay **overstates** at \(\gamma = 0, 4, 12\), crossing over near \(\gamma\approx20\). The dead configuration is the *most common empirical one*, since regime-conditioning is usually applied to the crisis regime, which exits into something calmer. |
| Thm 2: "a necessary condition is \(m_c(h)\ge c_0k/\varepsilon^2\)" | **DEAD** | \(m_c(h)\) is the variance-equivalent ESS of *one estimator*, not an information quantity. Under A2, \(\Sigma^{\mathrm{stay}}(h)=h\Sigma_c\), so estimating \(\Sigma_c\) from **daily** returns and multiplying by \(h\) is admissible and far better. Reproduced: implied ESS of the daily estimator is exactly \(L=4000\) at every \(h\), against \(m_c(h) = 1176/284/94\) at \(h=5/21/63\) — a **42× violation** of the claimed floor at \(h=63\). |
| §0: "the field-changing claim" | **RETRACTED** | Conditioning-bias-as-estimand-shift is decades old (§5). Worse, this repository's own `LITERATURE_AND_NOVELTY.md` already states the point in prose *and* lists over-claiming it as a **prohibited claim**. |
| Thm 1(iii) | **SURVIVES** | The omitted terms are \(\gamma\)-free under A1, so they cancel in \(q_\Gamma - q_0\). Both referees who found the 1(ii) flaw noted this explicitly. |

**Why the first draft's own verification could not catch any of this:** the
simulator drew the in-regime blocks and the out-of-regime blocks through the same
Cholesky factor, so \(\Sigma_{c'} = \Sigma_c = I\) *by construction*. The "state"
in the numerical confirmation was a pure label with no covariance content — an
absurd control for a theorem about regime-conditioned covariance. The simulator
now takes two distinct covariances and check C2 runs three cells: calmer
successor, wilder successor, and the degenerate case, so the term cannot hide
again.

---

## 1. Setup

Fix a horizon \(h \ge 1\) and dimension \(p\).

**Regime process.** \((C_t)\) takes values in \(\{c, c'\}\). A *run* of \(c\) is a
maximal interval on which \(C_t = c\); observed completed runs have lengths
\(L_1,\dots,L_J\).

**Day types.** Within the holding window each period is exactly one of:
a **c-day** (inside a run of \(c\)), a **transition day** (the first period after
a run of \(c\) ends), or a **c′-day** (any other period outside \(c\)).

**Payoff.** \(Y_{t,h}=\sum_{j=1}^{h} r_{t+j}\), \(R_{t,h}(w)=w^\top Y_{t,h}\).

**The two estimands.**

\[
\Sigma^{\mathrm{stay}}_c(h)
= \operatorname{Cov}\!\left(Y_{s,h} \;\middle|\; \text{every summand } r_{s+1},\dots,r_{s+h}
\text{ is a } c\text{-day}\right)
\;=\; h\,\Sigma_c \quad\text{under A2},
\]

\[
\boxed{\;
\Sigma^{\mathrm{dec}}_{c,a}(h)
= \operatorname{Cov}\!\left(Y_{t,h} \;\middle|\; C_t = c,\; A_t = a,\; \mathcal F_t\right).
\;}
\]

*The conditioning event for \(\Sigma^{\mathrm{stay}}\) is stated over the h
summands \(r_{s+1..s+h}\), not over the h labels \(C_s..C_{s+h-1}\). A referee
found that the v1 wording constrained the labels, leaving the final summand
\(r_{s+h}\) free to be a transition-day return — which made the stay estimand
itself \(\gamma\)-dependent and contradicted A4. Reproduced: under the v1 wording
\(w'\Sigma^{\mathrm{stay}}w\) drifted 5.264 → 6.989 as \(\gamma\) went 0 → 1600,
against a flat 5.265 under the window convention. The window convention is the
one \(\mathcal S\) and \(n_c(h)\) actually implement.*

**The stay sample.** \(\mathcal S\) = every length-\(h\) window all of whose
summands are \(c\)-days, plus run lengths and labels;
\(n_c(h) = \sum_j (L_j - h + 1)_+\).

---

## 2. Assumptions

**A1 (Exogenous regime process).** The law of \((C_t)\) does not depend on
\(\gamma\). *Protocol:* satisfiable in simulation; fails under inferred labels
(§6).

**A2 (Within-run law).** Inside a run of \(c\), returns are iid \(N(0,\Sigma_c)\);
inside a run of \(c'\), iid \(N(0,\Sigma_{c'})\); independent across runs.

> *Correction.* v1 claimed "relaxing A2 to a mixing law weakens nothing — the
> proof never uses A2 beyond \(\gamma\)-freeness." **False for part (ii)**, which
> additionally uses (a) within-window independence, so variance adds over days,
> and (b) zero conditional means, so the law of total variance has no
> between-path term. Under a mixing law the first term becomes
> \(h w'\Sigma_c w + 2\sum_{\ell<h}(h-\ell)w'\Gamma_\ell w\), an autocovariance
> term of the *same order* as the shock term; under regime-dependent drift the
> between-path term \((w'\mu)^2\operatorname{Var}(K)\) reappears. Part (i) is
> genuinely robust to both; part (ii) is not. N-AR, N-GARCH and D-ONE are
> mandatory protocol cells, so this is a live restriction, not a technicality.

**A3 (Transition shock).** On a transition day the return is
\(N(0,\Sigma_c+\gamma vv^\top)\), \(\gamma\ge0\), \(v\) a fixed unit vector.

> *Correction.* v1 claimed A3 is "a special case of R-TRIG." The containment runs
> the other way: R-TRIG adds a transition-day **mean jump** and a 45° loading
> rotation after exit. With a mean jump, \(\mathbb E[w'Y\mid\mathcal C]\neq0\) and
> the discarded between-path term returns. Satisfying A3 in simulation does *not*
> certify the theorem in the cell the protocol runs.

**A4 (The shock is outside the stay sample).** No element of \(\mathcal S\) is
drawn from the shocked distribution.

> *Correction.* v1 called this "definitional, holding for any labelling
> convention." It is definitional **only because A3 is one-sided** — it shocks
> exits from \(c\) and leaves all else alone. The day ending a \(c'\)-run is the
> first day of a \(c\)-run and *does* sit inside stay windows. Under a symmetric
> transition shock — which is what both R-TRIG's \(\kappa\) and a
> volatility-clock trigger actually describe — A4 fails and Theorem 1(i) with it.
> A4 is therefore a substantive assumption about shock asymmetry.

**A5 (Non-degenerate exposure).** \(v^\top w \ne 0\) and
\(\nu_h := \mathbb E[\#\{j\in[1,h]: t+j \text{ a transition day}\}\mid c,a] > 0\).
\(\nu_h\) is the expected **count**, not \(\pi_h = \Pr(\tau\le h)\); always
\(\pi_h\le\nu_h\), and substituting \(\pi_h\) understates the gap.

> *Correction.* v1 asserted \(\nu_h\) is "already a mandatory protocol output."
> It is not — `EMPIRICAL_PROTOCOL.md` mandates \(\pi_h\) and its UCL, and
> \(\nu_h\) appears nowhere in it. §1.4 of the protocol must be amended to add
> \(\nu_h\) and \(\mathbb E[n_{c'}]\), or Corollary 1.1 is not computable from
> declared outputs. **This amendment is deferred to Turn 10 and recorded as
> outstanding.**

**A6 (Successor regime).** \(\Sigma_{c'}\) is the covariance of \(c'\)-days.
*New in v2 — its omission was the fatal flaw.*

---

## 3. Theorem 1 — non-identifiability

> **Theorem 1.** Assume A1–A6. Let \(\mathcal M=\{M_\gamma:\gamma\in[0,\Gamma]\}\).
>
> **(i)** \(P_\gamma^{\mathcal S} = P_0^{\mathcal S}\) for all \(\gamma\).
>
> **(ii)** Writing \(n_c, n_{\mathrm{tr}}, n_{c'}\) for the counts of each day
> type in the window, with \(n_c+n_{\mathrm{tr}}+n_{c'}=h\):
> \[
> q^{\mathrm{dec}}_\gamma(w)
> = \mathbb E[n_c]\,w'\Sigma_c w
> + \nu_h\big(w'\Sigma_c w + \gamma(v'w)^2\big)
> + \mathbb E[n_{c'}]\,w'\Sigma_{c'} w ,
> \]
> equivalently
> \[
> \boxed{\;
> q^{\mathrm{dec}}_\gamma(w)
> = \underbrace{h\,w'\Sigma_c w}_{=\;q^{\mathrm{stay}}}
> \;+\; \underbrace{\nu_h\,\gamma\,(v'w)^2}_{\text{shock, } \ge 0}
> \;+\; \underbrace{\mathbb E[n_{c'}]\,w'(\Sigma_{c'}-\Sigma_c)w}_{\text{successor regime, SIGN FREE}} .
> \;}
> \]
>
> **(iii)** For every estimator \(\widehat T\) measurable w.r.t. \(\mathcal S\)
> alone, at every sample size and run profile,
> \[
> \max_{\gamma\in\{0,\Gamma\}}\mathbb E_\gamma\big|\widehat T - q^{\mathrm{dec}}_\gamma(w)\big|
> \;\ge\; \tfrac12\,\nu_h\,\Gamma\,(v'w)^2 \;>\;0 .
> \]

### Proof

**(i)** By A3–A4 the laws differ only on transition days, which \(\mathcal S\)
excludes; by A1–A2 the run profile, labels and within-run returns have
\(\gamma\)-free laws. \(\square\)

**(ii)** Condition on the whole regime path \(\mathcal C\). By A2–A3 the \(h\)
summands are independent given \(\mathcal C\), with covariance \(\Sigma_c\) on
\(c\)-days, \(\Sigma_c+\gamma vv^\top\) on transition days, \(\Sigma_{c'}\) on
\(c'\)-days. Variance adds:
\(\operatorname{Var}(w'Y\mid\mathcal C) = n_c w'\Sigma_c w
+ n_{\mathrm{tr}}(w'\Sigma_c w+\gamma(v'w)^2) + n_{c'}w'\Sigma_{c'}w\).
All conditional means are zero, so the law of total variance contributes no
between-path term. Take expectations; substitute
\(\mathbb E[n_c] = h - \nu_h - \mathbb E[n_{c'}]\) for the boxed form. \(\square\)

**(iii)** By (i), \(\mathbb E_0[\widehat T]=\mathbb E_\Gamma[\widehat T]=:\mu\).
By (ii) the first and third terms are \(\gamma\)-free (A1), so
\(\Delta := q_\Gamma - q_0 = \nu_h\Gamma(v'w)^2\). Jensen gives
\(\mathbb E_\gamma|\widehat T-q_\gamma|\ge|\mu-q_\gamma|\), and
\(\max_\gamma|\mu-q_\gamma|\ge\tfrac12(|\mu-q_0|+|\mu-q_\Gamma|)\ge\Delta/2\).
\(\square\)

### Limitation of the estimator class — stated, not buried

\(\mathcal S\) contains only windows *inside* runs of \(c\). **No deployed
regime-conditioned risk system is in that class.** A Markov-switching model, a
regime-aware risk-parity implementation, or any practitioner with the full return
series observes *historical* transition days from past regime changes and can
estimate \(\gamma\) directly. Theorem 1(iii) is therefore an impossibility result
for a deliberately information-starved class, and it does **not** say that
practice cannot recover \(q^{\mathrm{dec}}\).

What survives as a claim about practice is weaker and is an *estimand* claim, not
an impossibility claim: if a system reports \(\Sigma^{\mathrm{stay}}\) — or any
regime-conditional covariance estimated on within-regime subsamples — as the risk
of a position held through the regime's end, the reported number differs from the
consumed number by the two correction terms in (ii). Whether practitioners in
fact do this is an empirical question about the literature and about deployed
systems, and it is **not settled by this theorem**.

---

## 4. Corollary 1.1 — the gap, and why its sign is not fixed

\[
q^{\mathrm{dec}}(w) - q^{\mathrm{stay}}(w)
= \nu_h\,\gamma\,(v'w)^2 \;+\; \mathbb E[n_{c'}]\,w'(\Sigma_{c'}-\Sigma_c)w .
\]

The first term is non-negative. **The second has the sign of
\(w'(\Sigma_{c'}-\Sigma_c)w\) and can dominate.** Reproduced numerically
(\(p=4,h=21\), \(\Sigma_c=I\), \(\Sigma_{c'}=0.25I\), \(q^{\mathrm{stay}}=5.25\)):

| \(\gamma\) | 0 | 4 | 12 | 25 | 100 | 400 |
|---|---|---|---|---|---|---|
| realized \(q^{\mathrm{dec}}\) | 4.917 | 5.000 | 5.163 | 5.426 | 6.938 | 12.967 |
| stay … | **over** | **over** | **over** | under | under | under |

v1 asserted "stay-covariance never overstates decision risk; it understates it,
always," and called the sign "the practically important part." **That claim is
withdrawn.** It is false in exactly the configuration that matters most: risk
systems condition on the *crisis* regime, whose successor is calmer, so
\(w'(\Sigma_{c'}-\Sigma_c)w<0\) and stay-covariance is **conservative**, not
optimistic, until the shock term dominates.

The honest statement is that the gap is a *two-term correction of indeterminate
sign*, both terms computable, and that which term dominates is an empirical
question per regime pair, horizon and portfolio. That is a weaker and more useful
result than the one v1 claimed.

---

## 5. Prior art — the estimand claim is not new

v1 conceded only the proof technique and reserved novelty for "identification of
which estimand the decision consumes." That is backwards: the conceded part is
what nobody would have claimed, and the reserved part has the most prior art.

Conditioning a second-moment estimate on a state-defined subsample changes the
estimand, and the bias admits a closed-form signed correction. This is
established:

- **Boyer, Gibson & Loretan (1999)**; **Loretan & English (2000)** — correlation
  conditioned on volatility or on threshold exceedance is a biased estimate of
  the unconditional object, with an analytic correction.
- **Forbes & Rigobon (2002, JF)** — closed-form correction with known sign;
  "contagion" largely vanishes once conditioning bias is removed. This is the
  closest precedent and it is a direct analogue of Corollary 1.1.
- **Longin & Solnik (2001, JF)**; **Ang & Chen (2002, JFE)** — exceedance
  correlation and asymmetric conditional dependence.
- **Brown, Goetzmann, Ibbotson & Ross (1992, RFS)**; **Elton, Gruber & Blake
  (1996)** — survival conditioning as an estimand shift.

None of these appears anywhere in this repository. They must be cited before any
version of this claim is published.

Moreover **this repository already made the point, in prose, and already
prohibited over-claiming it**:

- `THEORY.md` §1.1: "A survivor-only covariance is deployable only if the
  triggering shock is excluded… Otherwise the stopped or transition-inclusive
  payoff is the target."
- `LITERATURE_AND_NOVELTY.md` §1.1: "That mismatch is a scope boundary, not a
  small-sample nuisance."
- `LITERATURE_AND_NOVELTY.md` §5 lists as a **prohibited claim**:
  "survivor-conditioned covariance certifies transition-inclusive holding risk."

So the "field-changing" framing violated the project's own novelty discipline.
The defensible contribution is narrower: an *exact, computable, two-term
decomposition* of the gap under stated assumptions, plus a falsification protocol
for measuring it. Not an impossibility result about practice.

### A framing question this file cannot settle

Standard Markov-switching models estimate the full model — including the
transition matrix — from all data, and their multi-period forecasts integrate
over regime paths. Such models are **not** vulnerable to the estimand critique.
The critique bites only on procedures that estimate a covariance *on a
within-regime subsample* and apply it to a multi-period holding decision without
integrating over exit. Which deployed procedures do that is exactly what the
protocol must measure — and it currently **cannot**, because `EMPIRICAL_PROTOCOL.md`
§6.1 lists no DCC and no Markov-switching baseline, though
`LITERATURE_AND_NOVELTY.md` §4.3 mandates them. **Adding an MS-MLE / RSDC
baseline is a required revision, recorded for Turn 10.**

---

## 6. Remark — inferred labels

A1 fails under an inferred volatility clock: a large shock participates in
declaring the regime change. §5 of v1 argued the conclusion "strengthens" and
bounded the leak by an unproven \(\delta_\Gamma\). That argument is retained only
as a conjecture. The bound becomes
\(\tfrac12\nu_h\Gamma(v'w)^2(1-\delta_\Gamma)\), and \(\delta_\Gamma\) is
**measured** in Turn 3, not bounded analytically here.

A referee showed C1's power calibration cannot see small A4 leaks: with the
transition day admitted to the preceding run with probability \(q\), the
independent-stream KS test passes blind at \(q=0.05\). The calibration in v1 was
performed at a ~155% effect size, which licenses nothing about small leaks. C1
now reports a graded detection floor instead.

---

## 7. Theorem 2 — restated as an estimator-class property, not a minimax bound

> **v1's Theorem 2 is withdrawn.** It claimed \(m_c(h)\ge c_0k/\varepsilon^2\) is
> *necessary*. A necessary condition constrains every estimator. \(m_c(h)\) is
> the variance-equivalent ESS of one estimator — the sample second moment of
> overlapping \(h\)-sums — and substituting it for a KL-based information count
> is a second-moment equivalence, which nothing licenses.

**The counterexample, reproduced.** Under A2, \(\Sigma^{\mathrm{stay}}(h)=h\Sigma_c\)
exactly. So estimate \(\Sigma_c\) from the \(L\) *daily* returns and multiply by
\(h\). Measured (\(L=4000\), 4000 replicates):

| \(h\) | \(m_c(h)\) | implied ESS of the daily estimator | efficiency ratio |
|---|---|---|---|
| 5 | 1176 | 4000 | 3.3× |
| 21 | 284 | 4000 | 13.5× |
| 63 | 94 | 4000 | **42.3×** |

The daily estimator's implied ESS tracks \(L\), not \(3L/(2h)\). **Under A2 the
\(h\)-multiplier in the phase boundary is an artefact of the estimator, not a
property of the problem.**

What survives:

> **Proposition 2 (estimator-class boundary).** Consider the *declared
> nonparametric class* that treats \(h\)-horizon aggregates as the unit of
> observation and forms the sample second moment of overlapping windows — the
> class the confirmatory protocol actually specifies. Its variance-equivalent
> sample size is exactly \(m_c(h)=\rho(h)\,n_c(h)\), and requiring
> \(\alpha\, m_c(h)\ge k\) yields Lemma 2.0's closed form. Within this class the
> boundary is exact; it is not a bound over all estimators.

The boundary is only *fundamental* where the \(h\)-horizon covariance is not
recoverable from the daily covariance — i.e. where returns are serially
dependent, so \(\Sigma(h)\neq h\Sigma(1)\). That is the realistic case, and it is
precisely where **A2 fails**. Establishing a genuine information-theoretic
boundary therefore requires a different assumption set than the one stated here,
and no such result is claimed. **This is now the main open theoretical problem
in the programme.**

### Lemma 2.0 (exact finite-run overlap inflation) — survives

\[
\sum_{\ell=1}^{h-1}\!\Big(1-\frac{\ell}{h}\Big)^2 = \frac{(h-1)(2h-1)}{6h},
\qquad
\sum_{\ell=1}^{h-1}\!\ell\Big(1-\frac{\ell}{h}\Big)^2 = \frac{h^2-1}{12}.
\]

*Proof.* The first is \(h^{-2}\sum_{j=1}^{h-1}j^2\) after \(j=h-\ell\). For the
second, \(h^{-2}\sum\ell(h-\ell)^2 = h^{-2}[h^2\sum\ell-2h\sum\ell^2+\sum\ell^3]\);
the bracket collapses to \(h^2(h^2-1)/12\), and \(h^{-2}\) times it is
\((h^2-1)/12\). \(\square\) *(v1 mis-stated the bracket as \((h-1)(h+1)/12\),
omitting the \(h^2\); the final identity was correct.)*

Hence \(\mathrm{IF}(N,h) = \frac{2h^2+1}{3h} - \frac{h^2-1}{6N}\) for a single
run, valid for \(N\ge h-1\) (i.e. \(L\ge 2h-2\)); **below that the \((\cdot)_+\)
truncation in \(N_\ell\) binds and the closed form is sign-wrong**, a domain
restriction v1 omitted. Solving \(\alpha N^2 - BN + C\ge0\) with
\(B=k(2h^2+1)/(3h)\), \(C=k(h^2-1)/6\) gives \(L_{\min}\) exactly.

### Corollary 2.2 — \(\rho\) is a function of \((N,J,h)\) only, not of run topology

Let \(J\) be the number of runs. Whenever no run triggers the truncation
(\(\min_j L_j \ge 2h-2\)),

\[
N_\ell = \sum_j (L_j-h+1-\ell)_+ = N - J\ell,
\]

which depends on the run-length *distribution* not at all. Therefore

\[
\boxed{\;
\mathrm{IF}(N,J,h) \;=\; \frac{2h^2+1}{3h} \;-\; \frac{J\,(h^2-1)}{6N},
\qquad \rho = 1/\mathrm{IF}.
\;}
\]

Lemma 2.0 is the \(J=1\) case. Verified against the shipped
`gaussian_overlap_covariance_ratio` to \(<2\times10^{-16}\) relative error on
uniform profiles, and to \(2\times10^{-6}\) on a mixed profile where truncation
begins to bind.

**This substantially deflates the run-topology story.** Measured directly: with
total state-days \(T=1200\), run count \(J=10\) and \(h=21\) all held fixed —
which pins \(N = T - J(h-1) = 1000\) regardless of how the days are distributed —
run-length profiles ranging from uniform \(10\times120\) to
\(\{400,400,60,\dots,30\}\) gave \(\rho\) spanning only 0.07529 to 0.07522, a
factor of 1.0000. Median relative estimation error was flat at 18.3–20.0%.

So "run topology controls evidence supply" is true only through two scalars: the
window count \(N\) and the run count \(J\). The fragmentation effect visible in
the audit's phase-boundary table operates almost entirely through \(N\) — the
trivial combinatorial channel, that fewer windows fit inside shorter runs — and
only weakly through \(\rho\). The claim should be stated that way.

The asymptotic \(2kh/(3\alpha)\) proposed by the turn specification is off 5.08%
at \((\alpha,h,k)=(0.5,21,10)\), does not converge (settling near 5.3%), and
reaches 33% at \(k=1\). The closed form is exact.

---

## 8. Numerical confirmation

`scripts/verify_theorem_nonidentifiability.py`.

| Check | Type | Claim | Result |
|---|---|---|---|
| C1 | statistical | Thm 1(i), with a graded A4-leak floor | **PASS**; stay \(p=0.416\), decision \(p\approx10^{-239}\) |
| C2 | statistical | Thm 1(ii) three-term identity, three \(\Sigma_{c'}\) cells | **PASS**, ≤0.57% (v1 form: 18.67%) |
| C3 | statistical | \(m_c(h)\) is the ESS *of its estimator class* | **PASS**, worst \(|t|=1.55\) vs 4.595 |
| C4 | algebraic | Lemma 2.0 closed form vs `support_budget` | **PASS**, 0.00% (circular) |
| C5 | statistical | the daily-estimator counterexample of §7 | **PASS**, ESS 4102 ≈ \(L\) at every \(h\) |

C2 now reports the v1 formula alongside the corrected one, so the failure that
killed v1 stays visible: 18.67% error and an observed sign reversal.

C3's gate previously compared a 4-df \(t\) to 3.0 as if it were a \(z\) —
per-cell false alarm 3.99%, familywise 15.0%. It now uses 8 blocks and a
Bonferroni \(t_7\) critical value of 4.595.

### C1's detection floor is a serious limitation, not a footnote

| leak \(q\) | 0.00 | 0.05 | 0.10 | 0.20 | 0.40 |
|---|---|---|---|---|---|
| KS \(p\) | 0.967 | 0.094 | 0.468 | 0.024 | 0.0008 |
| detected at 1%? | no | no | no | **no** | yes |

A 20% A4 leak — one transition day in five admitted to the preceding run — is
**invisible** to this test. So C1's non-rejection does not establish that A4
holds; it establishes only that any violation is below a detection floor of
roughly \(q=0.40\). **\(\delta_\Gamma\) cannot be bounded by this method**, and
the §6 conjecture that it is small remains unsupported. Turn 3 must measure it
by construction rather than infer it from a non-rejection.

---

## 9. Kill conditions

1. A4 fails under a **symmetric** transition shock — likely, and now recognised
   as substantive rather than definitional.
2. \(\nu_h\to0\): the theorem is empty.
3. \(\gamma\) estimable from within-run data: A1 fails materially.
4. \(\mathbb E[n_{c'}]w'(\Sigma_{c'}-\Sigma_c)w\) dominates \(\nu_h\gamma(v'w)^2\)
   in real data — then the gap is a *conservatism*, and the risk-management
   framing inverts.
5. Deployed regime-conditioned systems already integrate over exit (Markov
   switching does), in which case the estimand critique applies to a narrower set
   of procedures than claimed, and the protocol must identify which.
6. Under A2 the phase boundary is estimator-relative, already established in §7.
   A genuine information bound under serial dependence remains unproven.

---

## 10. Status

Theorem 1(i) and 1(iii) stand. Theorem 1(ii) stands in corrected three-term form.
Corollary 1.1's sign claim is withdrawn. Theorem 2's necessity claim is
withdrawn and replaced by an estimator-class proposition. The novelty framing is
retracted and the prior-art gap is recorded. The programme's main open
theoretical problem is now an information bound that does not assume A2.
