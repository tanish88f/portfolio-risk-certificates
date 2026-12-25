# Lean proofs

Lean 4 (toolchain in `lean-toolchain`) with Mathlib. No `sorry` and no added axioms; `Axioms.lean` prints what
each theorem depends on.

```bash
lake exe cache get
lake build
```

| Lean theorem (`RiskClaim.`) | Statement of the paper | What is and is not formalized |
|---|---|---|
| `claim_eq_cov`, `paired_score_factor`, `var_sum_mul_var_diff`, `rho_sq_of_reduction` | Section 2, the claim is one correlation | The identities for a symmetric matrix `S`. `rho_sq_of_reduction` is the formula in terms of `g` and `r` with the variances written as numbers. |
| `tilted_precision` | Theorem 2, construction of the nearest false claim | The 2 by 2 matrix identities for `(U, V)`, with the trace and determinant that give the Kullback–Leibler divergence. The reduction of the other coordinates to this pair is not formalized. |
| `neyman_pearson` | Theorem 2, the ceiling | The lemma for any measure and densities. The chi-square representation of the likelihood ratio and the data-processing inequality are not formalized. |
| `sign_event` | Theorem 3 | The day's event does not depend on the common volatility factor. Sheppard's formula and the binomial law are not formalized. |
| `prob_min_mem` | Proposition 2(a) | The probability for independent draws with any law; the chi-square law of the sample variance is not formalized. Proposition 2(b) is not formalized. |
| `midpoint_minimax` | Proposition 4 | As stated, for a bounded range `[a, b]`. |
| `identified_only_if` | Theorem 4 | The condition `QB = 0` forces `w = ±v` or `Qv = Qw = 0`. That identification requires `QB = 0`, and the unbounded directions, are not formalized. |
| `two_point` | Theorem 5, lower bound | The bound for any estimator whose law is the same under both targets. The variance decomposition is not formalized. |
| `overlap_inflation` | Proposition 1 | The sum `1 + 2 Σ (1 − l/h)²`. The covariance of quadratic forms is not formalized. |

Theorem 1 (the exact test) is a classical result on the correlation coefficient and is not formalized.
