/-
The algebraic core of "When Is Diversification Earned?". Each theorem names the statement of the
paper it supports. Distribution theory is not formalized; see README.md.
-/
import Mathlib

open Matrix MeasureTheory Finset

namespace RiskClaim

variable {p : ℕ}

/-! ### Section 2: the claim is one covariance -/

lemma dot_symm (S : Matrix (Fin p) (Fin p) ℝ) (hS : S.IsSymm) (v w : Fin p → ℝ) :
    w ⬝ᵥ (S *ᵥ v) = v ⬝ᵥ (S *ᵥ w) := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hS.eq, dotProduct_comm]

/-- `G = Cov(U,V)`: the claimed reduction `vᵀSv − wᵀSw` is the covariance of the sum and the
difference of the two portfolio returns. -/
theorem claim_eq_cov (S : Matrix (Fin p) (Fin p) ℝ) (hS : S.IsSymm) (v w : Fin p → ℝ) :
    (v + w) ⬝ᵥ (S *ᵥ (v - w)) = v ⬝ᵥ (S *ᵥ v) - w ⬝ᵥ (S *ᵥ w) := by
  rw [mulVec_sub, add_dotProduct, dotProduct_sub, dotProduct_sub, dot_symm S hS v w]
  ring

/-- The same identity day by day. -/
theorem paired_score_factor (v w y : Fin p → ℝ) :
    (v ⬝ᵥ y) ^ 2 - (w ⬝ᵥ y) ^ 2 = ((v + w) ⬝ᵥ y) * ((v - w) ⬝ᵥ y) := by
  rw [add_dotProduct, sub_dotProduct]
  ring

/-- `Var U · Var V = G² + 4 (σ_v² σ_w² − c²)` with `c = Cov(vᵀY, wᵀY)`. -/
theorem var_sum_mul_var_diff (S : Matrix (Fin p) (Fin p) ℝ) (hS : S.IsSymm) (v w : Fin p → ℝ) :
    ((v + w) ⬝ᵥ (S *ᵥ (v + w))) * ((v - w) ⬝ᵥ (S *ᵥ (v - w)))
      = (v ⬝ᵥ (S *ᵥ v) - w ⬝ᵥ (S *ᵥ w)) ^ 2
        + 4 * ((v ⬝ᵥ (S *ᵥ v)) * (w ⬝ᵥ (S *ᵥ w)) - (v ⬝ᵥ (S *ᵥ w)) ^ 2) := by
  simp only [mulVec_add, mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add,
    dotProduct_sub, dot_symm S hS v w]
  ring

/-- The squared correlation in terms of the reduction `g` and the portfolio correlation `r`,
with `a = σ_v²`, `σ_w² = (1 − g) a` and `c² = r² a σ_w²`. -/
theorem rho_sq_of_reduction (a g r : ℝ) (ha : a ≠ 0) :
    (g * a) ^ 2 / ((g * a) ^ 2 + 4 * (a * ((1 - g) * a) - r ^ 2 * a * ((1 - g) * a)))
      = g ^ 2 / (g ^ 2 + 4 * (1 - g) * (1 - r ^ 2)) := by
  have h : (g * a) ^ 2 + 4 * (a * ((1 - g) * a) - r ^ 2 * a * ((1 - g) * a))
      = a ^ 2 * (g ^ 2 + 4 * (1 - g) * (1 - r ^ 2)) := by ring
  have h' : (g * a) ^ 2 = a ^ 2 * g ^ 2 := by ring
  rw [h, h', mul_div_mul_left _ _ (pow_ne_zero 2 ha)]

/-! ### Theorem 2: the nearest false claim -/

/-- With `t = 2ρ/(αγ(1−ρ²))`, adding `t` times the form `uv` to the precision matrix of `(U,V)`
removes the correlation and multiplies both variances by `1 − ρ²`; the trace and determinant give
the Kullback–Leibler divergence `−½ log(1−ρ²)`. -/
theorem tilted_precision (α γ ρ : ℝ) (hα : α ≠ 0) (hγ : γ ≠ 0) (hρ : 1 - ρ ^ 2 ≠ 0) :
    let S : Matrix (Fin 2) (Fin 2) ℝ := !![α ^ 2, ρ * α * γ; ρ * α * γ, γ ^ 2]
    let K : Matrix (Fin 2) (Fin 2) ℝ :=
      !![γ ^ 2 / (α ^ 2 * γ ^ 2 * (1 - ρ ^ 2)), -(ρ * α * γ) / (α ^ 2 * γ ^ 2 * (1 - ρ ^ 2));
         -(ρ * α * γ) / (α ^ 2 * γ ^ 2 * (1 - ρ ^ 2)), α ^ 2 / (α ^ 2 * γ ^ 2 * (1 - ρ ^ 2))]
    let t : ℝ := 2 * ρ / (α * γ * (1 - ρ ^ 2))
    let S₀ : Matrix (Fin 2) (Fin 2) ℝ := !![α ^ 2 * (1 - ρ ^ 2), 0; 0, γ ^ 2 * (1 - ρ ^ 2)]
    S * K = 1 ∧ S₀ * (K + !![0, t / 2; t / 2, 0]) = 1 ∧ Matrix.trace (K * S₀) = 2 ∧
      S.det * (1 - ρ ^ 2) = S₀.det := by
  intro S K t S₀
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [S, K, Matrix.mul_apply, Fin.sum_univ_two] <;>
      field_simp <;> ring
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [S₀, K, t, Matrix.mul_apply, Fin.sum_univ_two] <;>
      field_simp <;> (try ring) <;> (try exact Or.inr trivial)
  · simp [K, S₀, Matrix.trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two]
    field_simp
    ring
  · simp [S, S₀, Matrix.det_fin_two]
    ring

/-- The Neyman–Pearson lemma: a test `φ` with no more size than the likelihood ratio test has no
more power. -/
theorem neyman_pearson {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (p₀ p₁ φ : Ω → ℝ) (k : ℝ)
    (hk : 0 ≤ k) (hp₀ : Integrable p₀ μ) (hp₁ : Integrable p₁ μ) (hm₀ : Measurable p₀)
    (hm₁ : Measurable p₁) (hφ : Measurable φ) (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (hsize : ∫ x, φ x * p₀ x ∂μ
      ≤ ∫ x, Set.indicator {x | k * p₀ x < p₁ x} (fun _ => (1 : ℝ)) x * p₀ x ∂μ) :
    ∫ x, φ x * p₁ x ∂μ
      ≤ ∫ x, Set.indicator {x | k * p₀ x < p₁ x} (fun _ => (1 : ℝ)) x * p₁ x ∂μ := by
  set ψ : Ω → ℝ := Set.indicator {x | k * p₀ x < p₁ x} (fun _ => (1 : ℝ)) with hψdef
  have hψ : Measurable ψ :=
    measurable_const.indicator (measurableSet_lt (hm₀.const_mul k) hm₁)
  have hψ01 : ∀ x, 0 ≤ ψ x ∧ ψ x ≤ 1 := fun x => by
    simp only [hψdef, Set.indicator_apply]
    split <;> constructor <;> norm_num
  have hint : ∀ f g : Ω → ℝ, Measurable f → (∀ x, 0 ≤ f x) → (∀ x, f x ≤ 1) → Integrable g μ →
      Integrable (fun x => f x * g x) μ := fun f g hf h0 h1 hg => by
    refine hg.mono (hf.aestronglyMeasurable.mul hg.aestronglyMeasurable) (ae_of_all _ fun x => ?_)
    rw [norm_mul, Real.norm_of_nonneg (h0 x)]
    exact mul_le_of_le_one_left (norm_nonneg _) (h1 x)
  have i1 := hint ψ p₁ hψ (fun x => (hψ01 x).1) (fun x => (hψ01 x).2) hp₁
  have i2 := hint φ p₁ hφ hφ0 hφ1 hp₁
  have i3 := hint ψ p₀ hψ (fun x => (hψ01 x).1) (fun x => (hψ01 x).2) hp₀
  have i4 := hint φ p₀ hφ hφ0 hφ1 hp₀
  have key : ∀ x, 0 ≤ (ψ x * p₁ x - φ x * p₁ x) - k * (ψ x * p₀ x - φ x * p₀ x) := fun x => by
    have h : (ψ x * p₁ x - φ x * p₁ x) - k * (ψ x * p₀ x - φ x * p₀ x)
        = (ψ x - φ x) * (p₁ x - k * p₀ x) := by ring
    rw [h]
    by_cases hx : k * p₀ x < p₁ x
    · have hψx : ψ x = 1 := by simp [hψdef, hx]
      rw [hψx]
      exact mul_nonneg (sub_nonneg.mpr (hφ1 x)) (sub_nonneg.mpr hx.le)
    · have hψx : ψ x = 0 := by simp [hψdef, hx]
      rw [hψx, zero_sub]
      exact mul_nonneg_of_nonpos_of_nonpos (neg_nonpos.mpr (hφ0 x))
        (sub_nonpos.mpr (not_lt.mp hx))
  have h0 : 0 ≤ ∫ x, ((ψ x * p₁ x - φ x * p₁ x) - k * (ψ x * p₀ x - φ x * p₀ x)) ∂μ :=
    integral_nonneg key
  have e : ∫ x, ((ψ x * p₁ x - φ x * p₁ x) - k * (ψ x * p₀ x - φ x * p₀ x)) ∂μ
      = ((∫ x, ψ x * p₁ x ∂μ) - ∫ x, φ x * p₁ x ∂μ)
        - k * ((∫ x, ψ x * p₀ x ∂μ) - ∫ x, φ x * p₀ x ∂μ) := by
    have a : Integrable (fun x => ψ x * p₁ x - φ x * p₁ x) μ := i1.sub i2
    have b : Integrable (fun x => k * (ψ x * p₀ x - φ x * p₀ x)) μ := (i3.sub i4).const_mul k
    rw [integral_sub a b, integral_sub i1 i2, integral_const_mul, integral_sub i3 i4]
  rw [e] at h0
  have hk' : 0 ≤ k * ((∫ x, ψ x * p₀ x ∂μ) - ∫ x, φ x * p₀ x ∂μ) :=
    mul_nonneg hk (sub_nonneg.mpr hsize)
  linarith

/-! ### Theorem 3: the sign count does not see the common volatility -/

/-- The event "the benchmark moved more than the candidate" is `UV > 0`, whatever the day's common
volatility factor `c > 0`. -/
theorem sign_event (c : ℝ) (hc : 0 < c) (v w y : Fin p → ℝ) :
    |w ⬝ᵥ (c • y)| < |v ⬝ᵥ (c • y)| ↔ 0 < ((v + w) ⬝ᵥ y) * ((v - w) ⬝ᵥ y) := by
  rw [← paired_score_factor, sub_pos, sq_lt_sq, dotProduct_smul, dotProduct_smul, smul_eq_mul,
    smul_eq_mul, abs_mul, abs_mul]
  exact mul_lt_mul_iff_right₀ (abs_pos.mpr hc.ne')

/-! ### Proposition 2(a): coverage after choosing the lowest -/

/-- For `p` independent draws with law `μ`, the smallest lies in `[a, b]` with probability
`μ[a,∞)^p − μ(b,∞)^p`. With `μ[a,∞) = 0.975` and `μ(b,∞) = 0.025` this is the coverage. -/
theorem prob_min_mem (μ : Measure ℝ) [IsProbabilityMeasure μ] (a b : ℝ) (hab : a ≤ b) :
    (Measure.pi fun _ : Fin p => μ) {x | (∀ j, a ≤ x j) ∧ ∃ j, x j ≤ b}
      = μ (Set.Ici a) ^ p - μ (Set.Ioi b) ^ p := by
  have hset : {x : Fin p → ℝ | (∀ j, a ≤ x j) ∧ ∃ j, x j ≤ b}
      = (Set.univ.pi fun _ => Set.Ici a) \ (Set.univ.pi fun _ => Set.Ioi b) := by
    ext x
    simp [Set.mem_univ_pi, not_forall, not_lt, Pi.le_def]
  have hsub : (Set.univ.pi fun _ : Fin p => Set.Ioi b) ⊆ Set.univ.pi fun _ => Set.Ici a :=
    Set.pi_mono fun _ _ => Set.Ioi_subset_Ici hab
  rw [hset, measure_sdiff hsub
      (MeasurableSet.univ_pi fun _ => measurableSet_Ioi).nullMeasurableSet (measure_ne_top _ _),
    Measure.pi_pi, Measure.pi_pi, prod_const, prod_const, card_univ, Fintype.card_fin]

/-! ### Proposition 4 and Theorem 4: identification -/

/-- The midpoint of the range of an unidentified claim has the smallest worst-case error. -/
theorem midpoint_minimax (a b z : ℝ) (hab : a ≤ b) :
    (b - a) / 2 ≤ max |z - a| |z - b| ∧ max |(a + b) / 2 - a| |(a + b) / 2 - b| = (b - a) / 2 := by
  constructor
  · have h1 := le_max_left |z - a| |z - b|
    have h2 := le_max_right |z - a| |z - b|
    have h3 := le_abs_self (z - a)
    have h4 := neg_le_abs (z - b)
    linarith
  · have h1 : (a + b) / 2 - a = (b - a) / 2 := by ring
    have h2 : (a + b) / 2 - b = -((b - a) / 2) := by ring
    rw [h1, h2, abs_neg, max_self, abs_of_nonneg (by linarith)]

/-- The condition `Q B = 0` for identifying the reduction from the known block forces `w = ±v`, or
both portfolios to stay inside the block. -/
theorem identified_only_if (Q : Matrix (Fin p) (Fin p) ℝ) (v w : Fin p → ℝ)
    (h : Q * (vecMulVec v v - vecMulVec w w) = 0) :
    w = v ∨ w = -v ∨ (Q *ᵥ v = 0 ∧ Q *ᵥ w = 0) := by
  rw [Matrix.mul_sub, sub_eq_zero, mul_vecMulVec, mul_vecMulVec] at h
  have hij : ∀ i j, (Q *ᵥ v) i * v j = (Q *ᵥ w) i * w j := fun i j => by
    simpa [vecMulVec_apply] using congrFun (congrFun h i) j
  by_cases hv : v = 0
  · have ha : Q *ᵥ v = 0 := by rw [hv, mulVec_zero]
    by_cases hw : w = 0
    · exact Or.inl (by rw [hw, hv])
    · obtain ⟨j, hj⟩ := Function.ne_iff.mp hw
      have hb : Q *ᵥ w = 0 := funext fun i => by
        have := hij i j
        rw [ha, Pi.zero_apply, zero_mul] at this
        exact (mul_eq_zero.mp this.symm).resolve_right (by simpa using hj)
      exact Or.inr (Or.inr ⟨ha, hb⟩)
  by_cases hind : LinearIndependent ℝ ![v, w]
  · have key : ∀ i, (Q *ᵥ v) i = 0 ∧ -((Q *ᵥ w) i) = 0 := fun i =>
      LinearIndependent.pair_iff.mp hind _ _ (by
        funext j
        simp [hij i j])
    exact Or.inr (Or.inr ⟨funext fun i => (key i).1, funext fun i => neg_eq_zero.mp (key i).2⟩)
  · rw [LinearIndependent.pair_iff' hv] at hind
    push Not at hind
    obtain ⟨c, hc⟩ := hind
    have hbc : Q *ᵥ w = c • (Q *ᵥ v) := by rw [← hc, mulVec_smul]
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hv
    have h2 : ∀ i, (1 - c ^ 2) * (Q *ᵥ v) i = 0 := fun i => by
      have h1 := hij i j
      rw [hbc, ← hc] at h1
      simp only [Pi.smul_apply, smul_eq_mul] at h1
      have h3 : (1 - c ^ 2) * (Q *ᵥ v) i * v j = 0 := by linear_combination h1
      exact (mul_eq_zero.mp h3).resolve_right (by simpa using hj)
    by_cases hc2 : c ^ 2 = 1
    · rcases sq_eq_one_iff.mp hc2 with h1 | h1
      · exact Or.inl (by rw [← hc, h1, one_smul])
      · exact Or.inr (Or.inl (by rw [← hc, h1, neg_one_smul]))
    · have ha : Q *ᵥ v = 0 := funext fun i =>
        (mul_eq_zero.mp (h2 i)).resolve_left (sub_ne_zero.mpr (Ne.symm hc2))
      exact Or.inr (Or.inr ⟨ha, by rw [hbc, ha, smul_zero]⟩)

/-! ### Theorem 5: the two-point bound -/

/-- If the data have the same law under both values of the shock, every estimator misses one of the
two targets on average by at least half their distance. -/
theorem two_point {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (T : Ω → ℝ) (hT : Integrable T μ) (q₀ q₁ : ℝ) :
    |q₁ - q₀| / 2 ≤ max (∫ ω, |T ω - q₀| ∂μ) (∫ ω, |T ω - q₁| ∂μ) := by
  have h0 : Integrable (fun ω => |T ω - q₀|) μ := (hT.sub (integrable_const q₀)).abs
  have h1 : Integrable (fun ω => |T ω - q₁|) μ := (hT.sub (integrable_const q₁)).abs
  have key : |q₁ - q₀| ≤ (∫ ω, |T ω - q₀| ∂μ) + ∫ ω, |T ω - q₁| ∂μ := by
    rw [← integral_add h0 h1]
    calc |q₁ - q₀| = ∫ _, |q₁ - q₀| ∂μ := by simp
      _ ≤ ∫ ω, (|T ω - q₀| + |T ω - q₁|) ∂μ := by
          refine integral_mono (integrable_const _) (h0.add h1) fun ω => ?_
          have := abs_sub_le q₁ (T ω) q₀
          rw [abs_sub_comm q₁ (T ω)] at this
          linarith
  have := le_max_left (∫ ω, |T ω - q₀| ∂μ) (∫ ω, |T ω - q₁| ∂μ)
  have := le_max_right (∫ ω, |T ω - q₀| ∂μ) (∫ ω, |T ω - q₁| ∂μ)
  linarith

/-! ### Proposition 1: overlapping windows -/

lemma sum_sq_succ (n : ℕ) :
    ∑ k ∈ range n, ((k : ℝ) + 1) ^ 2 = (n : ℝ) * ((n : ℝ) + 1) * (2 * (n : ℝ) + 1) / 6 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih]
    push_cast
    ring

/-- The variance inflation of overlapping `h`-day windows is `(2h² + 1)/(3h)`. -/
theorem overlap_inflation (h : ℕ) (hh : 0 < h) :
    1 + 2 * ∑ l ∈ Ico 1 h, (1 - (l : ℝ) / h) ^ 2 = (2 * (h : ℝ) ^ 2 + 1) / (3 * h) := by
  have hh' : (h : ℝ) ≠ 0 := by positivity
  have h1 : ∑ l ∈ range h, ((h : ℝ) - l) ^ 2 = (h : ℝ) * ((h : ℝ) + 1) * (2 * (h : ℝ) + 1) / 6 := by
    rw [← sum_sq_succ, ← sum_range_reflect (fun k : ℕ => ((k : ℝ) + 1) ^ 2) h]
    refine sum_congr rfl fun k hk => ?_
    have hk' : k < h := mem_range.mp hk
    have e : h - 1 - k + 1 = h - k := by omega
    have e' : ((h - 1 - k : ℕ) : ℝ) + 1 = (h : ℝ) - k := by
      rw [← Nat.cast_add_one, e, Nat.cast_sub hk'.le]
    rw [e']
  have h2 : ∑ l ∈ range h, ((h : ℝ) - l) ^ 2 = (h : ℝ) ^ 2 + ∑ l ∈ Ico 1 h, ((h : ℝ) - l) ^ 2 := by
    rw [range_eq_Ico, sum_eq_sum_Ico_succ_bot hh]
    simp
  have h3 : ∑ l ∈ Ico 1 h, (1 - (l : ℝ) / h) ^ 2
      = (∑ l ∈ Ico 1 h, ((h : ℝ) - l) ^ 2) / h ^ 2 := by
    rw [sum_div]
    refine sum_congr rfl fun l _ => ?_
    field_simp
  have h4 : ∑ l ∈ Ico 1 h, ((h : ℝ) - l) ^ 2
      = (h : ℝ) * ((h : ℝ) + 1) * (2 * (h : ℝ) + 1) / 6 - (h : ℝ) ^ 2 := by
    linarith
  rw [h3, h4]
  field_simp
  ring

end RiskClaim
