/-
  Coherence Time in Biological Oscillator Assemblies Bounds the Rate of State Registration
  Formal layer (core Lean 4.36 only: no Mathlib, no lake, every statement proved, no user axioms, no native_decide).

  Pins the central definitions and proves every claim of the published BioSystems article
  (Todd, 2026, BioSystems 263, 105755; coherence_time.tex) that is logic, counting, ordering,
  rational algebra, or finite combinatorics, together with honest finite shadows of the
  probabilistic claims and explicit counterexamples where a prose claim fails to hold.
-/

namespace CoherenceTime

/-! ## Helper lemmas for Rat and Nat→Rat arithmetic -/

private theorem nat_cast_succ (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  simp [Nat.cast]

private theorem nat_cast_nonneg : ∀ n : Nat, (0 : Rat) ≤ (n : Rat)
  | 0 => by simp [Nat.cast]
  | n + 1 => by
    rw [nat_cast_succ]
    have := nat_cast_nonneg n
    grind

private theorem nat_cast_pos {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  cases n with
  | zero => omega
  | succ k =>
    rw [nat_cast_succ]
    have := nat_cast_nonneg k
    grind

private theorem nat_cast_ne_zero {n : Nat} (h : 0 < n) : (n : Rat) ≠ 0 := by
  have := nat_cast_pos h
  grind

private theorem nat_cast_le {m n : Nat} (h : m ≤ n) : (m : Rat) ≤ (n : Rat) := by
  have heq : n = m + (n - m) := by omega
  rw [heq]
  induction (n - m) with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, nat_cast_succ]
    grind

private theorem nat_cast_lt {m n : Nat} (h : m < n) : (m : Rat) < (n : Rat) := by
  have h1 : m + 1 ≤ n := h
  have h2 := nat_cast_le h1
  rw [nat_cast_succ] at h2
  grind

private theorem rat_pow_pos {p : Rat} (hp : 0 < p) : ∀ k : Nat, 0 < p ^ k
  | 0 => by grind
  | k + 1 => by
    rw [Rat.pow_succ]
    exact Rat.mul_pos (rat_pow_pos hp k) hp

private theorem rat_pow_ne_zero {p : Rat} (hp : p ≠ 0) : ∀ k : Nat, p ^ k ≠ 0
  | 0 => by grind
  | k + 1 => by
    rw [Rat.pow_succ]
    have ih := rat_pow_ne_zero hp k
    grind

private theorem rat_pow_le_one {p : Rat} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : ∀ k : Nat, p ^ k ≤ 1
  | 0 => by grind
  | k + 1 => by
    rw [Rat.pow_succ]
    have ih := rat_pow_le_one hp0 hp1 k
    have h1 : p ^ k * p ≤ 1 * p := Rat.mul_le_mul_of_nonneg_right ih hp0
    grind

private theorem rat_pow_strict_anti_exp {p : Rat} (hp0 : 0 < p) (hp1 : p < 1) (k : Nat) :
    p ^ (k + 1) < p ^ k := by
  rw [Rat.pow_succ]
  have hpk : 0 < p ^ k := rat_pow_pos hp0 k
  have h := Rat.mul_lt_mul_of_pos_left hp1 hpk
  grind

private theorem rat_pow_strict_mono_base {p q : Rat} (hp0 : 0 < p) (hpq : p < q) :
    ∀ k : Nat, 0 < k → p ^ k < q ^ k
  | 0, hk => absurd hk (Nat.lt_irrefl 0)
  | 1, _ => by grind
  | k + 2, _ => by
    rw [Rat.pow_succ p (k + 1), Rat.pow_succ q (k + 1)]
    have ih : p ^ (k + 1) < q ^ (k + 1) := rat_pow_strict_mono_base hp0 hpq (k + 1) (Nat.succ_pos k)
    have hq0 : 0 < q := by grind
    have hpk : 0 < p ^ (k + 1) := rat_pow_pos hp0 (k + 1)
    have h1 : p ^ (k + 1) * p < p ^ (k + 1) * q := Rat.mul_lt_mul_of_pos_left hpq hpk
    have h2 : p ^ (k + 1) * q < q ^ (k + 1) * q := Rat.mul_lt_mul_of_pos_right ih hq0
    exact (by grind : p ^ (k + 1) * p < q ^ (k + 1) * q)

private theorem rat_div_lt_div_of_pos {a b c : Rat} (hc : 0 < c) (ha : 0 < a) (hab : a < b) :
    c / b < c / a := by
  have hb : 0 < b := by grind
  have h1 : c * a < c * b := Rat.mul_lt_mul_of_pos_left hab hc
  have h2 : (c / b) * (a * b) = c * a := by grind
  have h3 : (c / a) * (a * b) = c * b := by grind
  have hab_pos : 0 < a * b := Rat.mul_pos ha hb
  have h4 : (c / b) * (a * b) < (c / a) * (a * b) := by grind
  exact (Rat.mul_lt_mul_right hab_pos).mp h4

private theorem rat_div_lt_of_lt {a b c : Rat} (hc : 0 < c) (hab : a < b) :
    a / c < b / c := by
  have hL : (a / c) * c = a := by grind
  have hR : (b / c) * c = b := by grind
  have hstep : (a / c) * c < (b / c) * c := by grind
  exact (Rat.mul_lt_mul_right hc).mp hstep

private theorem rat_div_le_of_le {a b c : Rat} (hc : 0 < c) (hab : a ≤ b) :
    a / c ≤ b / c := by
  by_cases h : a = b
  · rw [h]; grind
  · have hlt : a < b := by grind
    have := rat_div_lt_of_lt hc hlt
    grind

/-! ## 1. Commit Event Definition & Dwell Detector (Definition 1, §1.2) -/

/-- Instantaneous aggregate state of `M` modules: within-module coherences `r_intra`
    and non-negative angular deviations `dev` from the circular mean phase. -/
structure ModuleState (M : Nat) where
  r_intra : Fin M → Rat
  dev     : Fin M → Rat

/-- Downstream readout criteria for a commit event (Definition 1). -/
structure CommitCriteria where
  r_thr : Rat
  eps   : Rat
  dwell : Nat

/-- Instantaneous alignment predicate: every module meets `r_thr` and lies within `eps / 2`
    of the circular mean phase (Definition 1, conditions 1–2). -/
def Aligned {M : Nat} (c : CommitCriteria) (s : ModuleState M) : Prop :=
  (∀ m : Fin M, c.r_thr ≤ s.r_intra m) ∧ (∀ m : Fin M, s.dev m ≤ c.eps / 2)

/-- Discrete-time commit at onset step `t`: alignment persists for `c.dwell` consecutive steps
    (Definition 1, condition 3; matches simulation detector in `kuramoto_coherence_time.py`). -/
def CommitAt {M : Nat} (c : CommitCriteria) (traj : Nat → ModuleState M) (t : Nat) : Prop :=
  ∀ k : Nat, k < c.dwell → Aligned c (traj (t + k))

/-- Loosening phase tolerance `eps` can only preserve alignment. -/
theorem aligned_mono_eps {M : Nat} {c₁ c₂ : CommitCriteria} {s : ModuleState M}
    (hr : c₁.r_thr = c₂.r_thr) (he : c₁.eps ≤ c₂.eps) (h : Aligned c₁ s) :
    Aligned c₂ s := by
  refine ⟨fun m => ?_, fun m => ?_⟩
  · rw [← hr]; exact h.1 m
  · have := h.2 m; grind

/-- Raising the within-module coherence threshold `r_thr` makes alignment harder. -/
theorem aligned_antimono_rthr {M : Nat} {c₁ c₂ : CommitCriteria} {s : ModuleState M}
    (hr : c₁.r_thr ≤ c₂.r_thr) (he : c₁.eps = c₂.eps) (h : Aligned c₂ s) :
    Aligned c₁ s := by
  refine ⟨fun m => ?_, fun m => ?_⟩
  · have := h.1 m; grind
  · rw [he]; exact h.2 m

/-- Requiring a longer dwell time makes committing strictly harder (or equal). -/
theorem commit_antimono_dwell {M : Nat} {c₁ c₂ : CommitCriteria} {traj : Nat → ModuleState M} {t : Nat}
    (hr : c₁.r_thr = c₂.r_thr) (he : c₁.eps = c₂.eps) (hd : c₁.dwell ≤ c₂.dwell)
    (h : CommitAt c₂ traj t) : CommitAt c₁ traj t := by
  intro k hk
  have h2 := h k (Nat.lt_of_lt_of_le hk hd)
  exact ⟨fun m => by rw [hr]; exact h2.1 m, fun m => by rw [he]; exact h2.2 m⟩

/-- An `(M + 1)`-module alignment always implies alignment on the first `M` modules:
    adding a coordination requirement cannot make alignment easier. -/
theorem aligned_restrict {M : Nat} (c : CommitCriteria) (s : ModuleState (M + 1))
    (h : Aligned c s) :
    Aligned c ⟨fun m => s.r_intra m.castSucc, fun m => s.dev m.castSucc⟩ :=
  ⟨fun m => h.1 m.castSucc, fun m => h.2 m.castSucc⟩

/-- First-passage monotonicity: if `Q` is a stricter event than `P` (`∀ t, Q t → P t`),
    then `P`'s first hit time `tP` never exceeds any hit time `tQ` of `Q`. -/
theorem first_hit_monotone (P Q : Nat → Prop) (hsub : ∀ t, Q t → P t)
    (tP tQ : Nat) (hfirst : ∀ s, s < tP → ¬ P s) (hQ : Q tQ) : tP ≤ tQ := by
  apply Nat.le_of_not_lt
  intro hlt
  exact hfirst tQ hlt (hsub tQ hQ)

/-- Quotient geometry (linearised/unwrapped phase coordinates): shifting every module phase by a
    common offset `Δ` leaves all pairwise differences `ψ_m - ψ_n` invariant. -/
theorem pairwise_offset_shift_invariant {M : Nat} (ψ : Fin M → Rat) (Δ : Rat) (m n : Fin M) :
    (ψ m + Δ) - (ψ n + Δ) = ψ m - ψ n := by
  grind

/-- Mean-centred deviations on the line are invariant under uniform phase shifts:
    removing the common mode absorbs one degree of freedom (`M - 1` independent coordinates). -/
def listSum (xs : List Rat) : Rat := xs.foldr (· + ·) 0

private theorem listSum_nil : listSum [] = 0 := rfl
private theorem listSum_cons (x : Rat) (l : List Rat) : listSum (x :: l) = x + listSum l := rfl

private theorem listSum_map_add (xs : List Rat) (Δ : Rat) :
    listSum (xs.map (· + Δ)) = listSum xs + (xs.length : Rat) * Δ := by
  induction xs with
  | nil => simp [listSum_nil]; grind
  | cons x l ih =>
    rw [List.map_cons, listSum_cons, listSum_cons, List.length_cons, nat_cast_succ, ih]
    grind

theorem mean_centered_shift_invariant (xs : List Rat) (x Δ : Rat) (hpos : 0 < xs.length) :
    (x + Δ) - listSum (xs.map (· + Δ)) / (xs.length : Rat) =
    x - listSum xs / (xs.length : Rat) := by
  rw [listSum_map_add]
  have hne : (xs.length : Rat) ≠ 0 := nat_cast_ne_zero hpos
  grind

/-- Target geometry distinction for `M = 2` (Remark in §2.1):
    Mean-centred alignment `|ψ₀ - (ψ₀+ψ₁)/2| ≤ ε/2 ∧ |ψ₁ - (ψ₀+ψ₁)/2| ≤ ε/2` is equivalent to
    `|ψ₁ - ψ₀| ≤ ε` (width `2ε` in relative phase `ψ₁ - ψ₀`), whereas anchored alignment
    `|ψ₁ - ψ₀| ≤ ε/2` has width `ε`. -/
theorem mean_centered_vs_anchored_M2 (ψ₀ ψ₁ ε : Rat) :
    let mean := (ψ₀ + ψ₁) / 2
    (-(ε / 2) ≤ ψ₀ - mean ∧ ψ₀ - mean ≤ ε / 2 ∧ -(ε / 2) ≤ ψ₁ - mean ∧ ψ₁ - mean ≤ ε / 2) ↔
    (-ε ≤ ψ₁ - ψ₀ ∧ ψ₁ - ψ₀ ≤ ε) := by
  grind

/-! ## 2. Unified Temporal Resolution Bound & Physical Hierarchy (Eq. 1, §2.1, §2.4, §3.1) -/

/-- Four-term maximum representing Eq. (1): `max[τ_QSL, τ_SNR, τ_coh, τ_power]`. -/
def max4 (a b c d : Rat) : Rat := max (max a b) (max c d)

theorem max4_ge_all (a b c d : Rat) :
    a ≤ max4 a b c d ∧ b ≤ max4 a b c d ∧ c ≤ max4 a b c d ∧ d ≤ max4 a b c d := by
  unfold max4
  grind

/-- Parallel (`max`) bound never exceeds the sequential (`sum`) bound for non-negative times (§2.1). -/
theorem max4_le_sum4 (a b c d : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    max4 a b c d ≤ a + b + c + d := by
  unfold max4
  grind

/-- Dominance theorem: when `τ_coh` exceeds the other three bounds, `max4` equals `τ_coh` (§2.1). -/
theorem max4_eq_coh_when_dominant (qsl snr coh pwr : Rat)
    (h1 : qsl ≤ coh) (h2 : snr ≤ coh) (h3 : pwr ≤ coh) :
    max4 qsl snr coh pwr = coh := by
  unfold max4
  grind

/-- Numerical hierarchy check for cortical visual processing (§2.4, §3.1):
    `τ_power_landauer (10⁻¹⁵ s) < τ_QSL (10⁻¹³ s) < τ_power_bio (10⁻⁸ s) < τ_SNR (5 ms) < τ_coh (27 ms)`,
    and `τ_coh / τ_QSL > 10¹¹` (eleven orders of magnitude). -/
theorem neural_hierarchy_order :
    let qsl : Rat := 1 / 10000000000000
    let pwr_landauer : Rat := 1 / 1000000000000000
    let pwr_bio : Rat := 1 / 100000000
    let snr : Rat := 5 / 1000
    let coh : Rat := 27 / 1000
    pwr_landauer < qsl ∧ qsl < pwr_bio ∧ pwr_bio < snr ∧ snr < coh ∧
    max4 qsl snr coh pwr_bio = coh ∧
    (100000000000 : Rat) < coh / qsl := by
  unfold max4
  grind

/-- Power bound `τ_power = λ_D * ΔD / P` (§2.1, §3.4): inversely proportional to sustained power `P`. -/
def tauPower (lamD dD P : Rat) : Rat := lamD * dD / P

theorem tauPower_strict_anti_P {lamD dD P₁ P₂ : Rat}
    (hnum : 0 < lamD * dD) (hP1 : 0 < P₁) (hP : P₁ < P₂) :
    tauPower lamD dD P₂ < tauPower lamD dD P₁ :=
  rat_div_lt_div_of_pos hnum hP1 hP

theorem tauPower_inverse_scaling {lamD dD P s : Rat} (hP : P ≠ 0) (hs : s ≠ 0) :
    tauPower lamD dD (s * P) = tauPower lamD dD P / s := by
  unfold tauPower
  grind

/-- Signal-to-noise bound `τ_SNR = ρ_min * N_0 / (2 * P_s)` (§2.1): decreases with signal power. -/
def tauSNR (rho N0 Ps : Rat) : Rat := rho * N0 / (2 * Ps)

theorem tauSNR_strict_anti_Ps {rho N0 P₁ P₂ : Rat}
    (hnum : 0 < rho * N0) (hP1 : 0 < P₁) (hP : P₁ < P₂) :
    tauSNR rho N0 P₂ < tauSNR rho N0 P₁ := by
  unfold tauSNR
  exact rat_div_lt_div_of_pos hnum (by grind) (by grind)

/-! ## 3. Coherence Time Formula, Exponential Scaling, & Speed–Flexibility Trade-off
        (Eqs. 2–4, Propositions 1–2, §2.1–2.3, §4.3) -/

/-- Joint alignment probability for `k` independent constraints of probability `p1` (Eq. 2). -/
def jointProb (p1 : Rat) (k : Nat) : Rat := p1 ^ k

/-- Coherence time formula for `k` effective constraints (`k = M - 1` when `α = 1`, Eq. 3–4). -/
def tauCoh (lam p1 : Rat) (k : Nat) : Rat := 1 / (lam * p1 ^ k)

/-- General heterogeneous constraint product `∏_{i=1}^k p_i` (§2.1, generalization). -/
def prodProb (ps : List Rat) : Rat := ps.foldr (· * ·) 1

theorem jointProb_pos_and_le_one {p1 : Rat} (hp0 : 0 < p1) (hp1 : p1 ≤ 1) (k : Nat) :
    0 < jointProb p1 k ∧ jointProb p1 k ≤ 1 :=
  ⟨rat_pow_pos hp0 k, rat_pow_le_one (by grind) hp1 k⟩

/-- Each additional semi-independent constraint strictly lowers alignment probability. -/
theorem jointProb_strict_anti_k {p1 : Rat} (hp0 : 0 < p1) (hp1 : p1 < 1) (k : Nat) :
    jointProb p1 (k + 1) < jointProb p1 k :=
  rat_pow_strict_anti_exp hp0 hp1 k

/-- Exponential scaling in coordination depth (Eq. 3–4): each added constraint multiplies `τ_coh`
    by the constant factor `1 / p1 > 1`. -/
theorem tauCoh_step_factor {lam p1 : Rat} (hlam : lam ≠ 0) (hp : p1 ≠ 0) (k : Nat) :
    tauCoh lam p1 (k + 1) = tauCoh lam p1 k / p1 := by
  unfold tauCoh
  rw [Rat.pow_succ]
  have hpk : p1 ^ k ≠ 0 := rat_pow_ne_zero hp k
  grind

theorem tauCoh_strict_mono_k {lam p1 : Rat} (hlam : 0 < lam) (hp0 : 0 < p1) (hp1 : p1 < 1) (k : Nat) :
    tauCoh lam p1 k < tauCoh lam p1 (k + 1) := by
  unfold tauCoh
  have hpk1 : 0 < p1 ^ (k + 1) := rat_pow_pos hp0 (k + 1)
  have hlt : p1 ^ (k + 1) < p1 ^ k := rat_pow_strict_anti_exp hp0 hp1 k
  exact rat_div_lt_div_of_pos (by grind : (0 : Rat) < 1) (Rat.mul_pos hlam hpk1)
    (Rat.mul_lt_mul_of_pos_left hlt hlam)

/-- Speed–Flexibility Trade-off part 2 (Proposition 2): higher coherence (`p1 < p1'`) strictly
    shortens `τ_coh` whenever at least one constraint (`k ≥ 1`) is active. -/
theorem tauCoh_strict_anti_p1 {lam p1 p1' : Rat} {k : Nat}
    (hlam : 0 < lam) (hp0 : 0 < p1) (hpp : p1 < p1') (hk : 0 < k) :
    tauCoh lam p1' k < tauCoh lam p1 k := by
  unfold tauCoh
  have hpk : 0 < p1 ^ k := rat_pow_pos hp0 k
  have hlt : p1 ^ k < p1' ^ k := rat_pow_strict_mono_base hp0 hpp k hk
  exact rat_div_lt_div_of_pos (by grind : (0 : Rat) < 1) (Rat.mul_pos hlam hpk)
    (Rat.mul_lt_mul_of_pos_left hlt hlam)

/-- Faster attempt rate strictly shortens `τ_coh`. -/
theorem tauCoh_strict_anti_lam {lam₁ lam₂ p1 : Rat} {k : Nat}
    (h1 : 0 < lam₁) (hl : lam₁ < lam₂) (hp0 : 0 < p1) :
    tauCoh lam₂ p1 k < tauCoh lam₁ p1 k := by
  unfold tauCoh
  have hpk : 0 < p1 ^ k := rat_pow_pos hp0 k
  exact rat_div_lt_div_of_pos (by grind : (0 : Rat) < 1) (Rat.mul_pos h1 hpk)
    (Rat.mul_lt_mul_of_pos_right hl hpk)

/-- Proposition 2 (Pareto frontier in `(k, p1)` space):
    At fixed `λ > 0`, increasing coordination depth (`k₁ < k₂`) without increasing `τ_coh`
    strictly forces higher single-module alignment probability (`p1₁ < p1₂`). -/
theorem pareto_frontier_forces_higher_p1 {lam p1₁ p1₂ : Rat} {k₁ k₂ : Nat}
    (hlam : 0 < lam) (hp1 : 0 < p1₁) (hp1_lt : p1₁ < 1) (hp2 : 0 < p1₂)
    (hk : k₁ < k₂) (hfast : tauCoh lam p1₂ k₂ ≤ tauCoh lam p1₁ k₁) :
    p1₁ < p1₂ := by
  have hk_step : ∀ d : Nat, tauCoh lam p1₁ k₁ < tauCoh lam p1₁ (k₁ + d + 1) := by
    intro d
    induction d with
    | zero => exact tauCoh_strict_mono_k hlam hp1 hp1_lt k₁
    | succ d ih =>
      have hnext := tauCoh_strict_mono_k hlam hp1 hp1_lt (k₁ + d + 1)
      grind
  have hmono : tauCoh lam p1₁ k₁ < tauCoh lam p1₁ k₂ := by
    have heq : k₂ = k₁ + (k₂ - k₁ - 1) + 1 := by omega
    rw [heq]
    exact hk_step (k₂ - k₁ - 1)
  have hlt2 : tauCoh lam p1₂ k₂ < tauCoh lam p1₁ k₂ := by grind
  by_cases hcmp : p1₁ < p1₂
  · exact hcmp
  · exfalso
    by_cases heq : p1₂ = p1₁
    · rw [heq] at hlt2; grind
    · have hlt_p : p1₂ < p1₁ := by grind
      have hgt := tauCoh_strict_anti_p1 hlam hp2 hlt_p (by omega : 0 < k₂)
      grind

private theorem prodProb_nonneg (ps : List Rat) (h : ∀ p ∈ ps, 0 ≤ p) : 0 ≤ prodProb ps := by
  induction ps with
  | nil => simp [prodProb]; grind
  | cons p l ih =>
    simp only [prodProb, List.foldr_cons]
    have hp : 0 ≤ p := h p (by simp)
    have hl : 0 ≤ prodProb l := ih (fun q hq => h q (by simp [hq]))
    exact Rat.mul_nonneg hp hl

/-- General heterogeneous constraint bound (§2.1 line 182 & 2026-edition Eq. 4):
    If every conditional constraint probability satisfies `0 ≤ p ≤ p_max`, then their product
    is bounded above by `p_max ^ k`. -/
theorem prodProb_le_pow (ps : List Rat) (p_max : Rat) (hmax : 0 ≤ p_max)
    (hbound : ∀ p ∈ ps, 0 ≤ p ∧ p ≤ p_max) :
    prodProb ps ≤ p_max ^ ps.length := by
  induction ps with
  | nil => simp [prodProb]
  | cons p l ih =>
    have hp := hbound p (by simp)
    have hl : prodProb l ≤ p_max ^ l.length :=
      ih (fun q hq => hbound q (by simp [hq]))
    have hl0 : 0 ≤ prodProb l := prodProb_nonneg l (fun q hq => (hbound q (by simp [hq])).1)
    have h1 : p * prodProb l ≤ p_max * prodProb l :=
      Rat.mul_le_mul_of_nonneg_right hp.2 hl0
    have h2 : p_max * prodProb l ≤ p_max * p_max ^ l.length :=
      Rat.mul_le_mul_of_nonneg_left hl hmax
    show p * prodProb l ≤ p_max ^ (l.length + 1)
    rw [Rat.pow_succ]
    grind

/-- Pre-commit occupancy fraction `1 - p1 ^ k` (§2.3 line 343) grows strictly with `k`
    for `0 < p1 < 1`. -/
theorem precommit_fraction_strict_mono {p1 : Rat} (hp0 : 0 < p1) (hp1 : p1 < 1) (k : Nat) :
    1 - jointProb p1 k < 1 - jointProb p1 (k + 1) := by
  have h := jointProb_strict_anti_k hp0 hp1 k
  grind

/-- Finite-horizon shadow of Proposition 1 (geometric waiting time / independent attempts):
    Sum of tail survival probabilities `∑_{n=0}^{N-1} Δ (1 - s)^n = (Δ / s) (1 - (1 - s)^N)`.
    As `N → ∞` with `0 < s ≤ 1`, `(1 - s)^N → 0`, recovering `E[T] = Δ / s = 1 / (λ s)`. -/
def geomWaitPartial (Δ s : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => geomWaitPartial Δ s n + Δ * (1 - s) ^ n

theorem geomWaitPartial_closed_form (Δ s : Rat) (hs : s ≠ 0) :
    ∀ N : Nat, geomWaitPartial Δ s N = (Δ / s) * (1 - (1 - s) ^ N)
  | 0 => by simp [geomWaitPartial]; grind
  | n + 1 => by
    simp only [geomWaitPartial]
    rw [geomWaitPartial_closed_form Δ s hs n, Rat.pow_succ]
    grind

/-- Honest check on §2.1 line 280 ("`q` does not alter the exponential-in-`M` scaling"):
    If each of `M` modules independently survives the dwell window with probability `q1 ∈ (0, 1)`,
    joint hold probability `q1 ^ M` strictly decreases with `M`, and the wait grows by factor
    `1 / (p1 * q1)` per module rather than `1 / p1`. -/
theorem independent_dwell_scales_exponentially_in_M {lam p1 q1 : Rat}
    (hlam : lam ≠ 0) (hp : p1 ≠ 0) (hq : q1 ≠ 0) (M : Nat) :
    let wait (m : Nat) := 1 / (lam * p1 ^ m * q1 ^ (m + 1))
    wait (M + 1) = wait M / (p1 * q1) := by
  intro wait
  show 1 / (lam * p1 ^ (M + 1) * q1 ^ (M + 2)) =
       (1 / (lam * p1 ^ M * q1 ^ (M + 1))) / (p1 * q1)
  rw [Rat.pow_succ p1 M, Rat.pow_succ q1 (M + 1)]
  have hpm : p1 ^ M ≠ 0 := rat_pow_ne_zero hp M
  have hqm : q1 ^ (M + 1) ≠ 0 := rat_pow_ne_zero hq (M + 1)
  grind

/-- Honest check on §4.3 line 530 ("20% frequency increase predicts 20% threshold reduction"):
    Under `τ(f) = C / f`, a 20% frequency increase (`f' = 6/5 * f`) yields `τ(f') = (5/6) τ(f)`,
    i.e., a `1/6` (16.67%) reduction, strictly less than `1/5` (20%). -/
theorem alpha_entrainment_20pct_gives_one_sixth (C f : Rat) (hC : 0 < C) (hf : 0 < f) :
    let tau (freq : Rat) := C / freq
    (tau f - tau ((6 / 5 : Rat) * f)) / tau f = 1 / 6 ∧ (1 / 6 : Rat) ≠ 1 / 5 := by
  grind

/-! ## 4. Participation Ratio, Circular Wrapping Counterexample, & Compound-Symmetry `D_eff(N, r)`
        (Eq. 5, Fig. 3, §2.1, §4.4.2) -/

def sumSq (xs : List Rat) : Rat := (xs.map fun x => x * x).foldr (· + ·) 0

private theorem sumSq_nil : sumSq [] = 0 := rfl
private theorem sumSq_cons (x : Rat) (l : List Rat) : sumSq (x :: l) = x * x + sumSq l := rfl

/-- Participation ratio `PR(λ) = (∑ λ_i)^2 / (∑ λ_i^2)` (Eq. 5). -/
def participationRatio (xs : List Rat) : Rat := (listSum xs) ^ 2 / sumSq xs

private theorem listSum_nonneg (xs : List Rat) (h : ∀ x ∈ xs, 0 ≤ x) : 0 ≤ listSum xs := by
  induction xs with
  | nil => rw [listSum_nil]; grind
  | cons x l ih =>
    rw [listSum_cons]
    have hx : 0 ≤ x := h x (by simp)
    have hl : 0 ≤ listSum l := ih (fun y hy => h y (by simp [hy]))
    grind

/-- Cauchy-Schwarz inequality for finite lists of rationals: `(∑ x_i)^2 ≤ n * ∑ x_i^2`. -/
theorem cauchy_schwarz_list (xs : List Rat) :
    (listSum xs) ^ 2 ≤ (xs.length : Rat) * sumSq xs := by
  induction xs with
  | nil => rw [listSum_nil, sumSq_nil]; simp; grind
  | cons x l ih =>
    rw [listSum_cons, sumSq_cons, List.length_cons, nat_cast_succ]
    have hdiff : 0 ≤ (l.length : Rat) * (x * x) - 2 * x * listSum l + sumSq l := by
      clear ih
      induction l with
      | nil => rw [listSum_nil, sumSq_nil]; simp; grind
      | cons y r ihr =>
        rw [listSum_cons, sumSq_cons, List.length_cons, nat_cast_succ]
        have hsq : 0 ≤ (x - y) * (x - y) := by
          by_cases h : 0 ≤ x - y
          · exact Rat.mul_nonneg h h
          · have hneg : 0 ≤ -(x - y) := by grind
            have h2 : (-(x - y)) * (-(x - y)) = (x - y) * (x - y) := by grind
            rw [← h2]; exact Rat.mul_nonneg hneg hneg
        grind
    grind

/-- For non-negative eigenvalues, `∑ λ_i^2 ≤ (∑ λ_i)^2`. -/
theorem sumSq_le_sq_listSum (xs : List Rat) (h : ∀ x ∈ xs, 0 ≤ x) :
    sumSq xs ≤ (listSum xs) ^ 2 := by
  induction xs with
  | nil => rw [listSum_nil, sumSq_nil]; grind
  | cons x l ih =>
    rw [listSum_cons, sumSq_cons]
    have hx : 0 ≤ x := h x (by simp)
    have hl_nonneg : 0 ≤ listSum l := listSum_nonneg l (fun y hy => h y (by simp [hy]))
    have hl : sumSq l ≤ (listSum l) ^ 2 := ih (fun y hy => h y (by simp [hy]))
    have hprod : 0 ≤ x * listSum l := Rat.mul_nonneg hx hl_nonneg
    grind

/-- Bounds on the participation ratio (Eq. 5, §2.1):
    For any list of non-negative eigenvalues with positive squared sum, `1 ≤ PR(λ) ≤ length(λ)`. -/
theorem participationRatio_bounds (xs : List Rat)
    (hnonneg : ∀ x ∈ xs, 0 ≤ x) (hpos : 0 < sumSq xs) :
    1 ≤ participationRatio xs ∧ participationRatio xs ≤ (xs.length : Rat) := by
  unfold participationRatio
  have hlo := sumSq_le_sq_listSum xs hnonneg
  have hhi := cauchy_schwarz_list xs
  constructor
  · have h1 := rat_div_le_of_le hpos hlo
    have h2 : sumSq xs / sumSq xs = 1 := by grind
    grind
  · have h1 := rat_div_le_of_le hpos hhi
    have h2 : (xs.length : Rat) * sumSq xs / sumSq xs = (xs.length : Rat) := by grind
    grind

private theorem listSum_replicate (k : Nat) (c : Rat) :
    listSum (List.replicate k c) = (k : Rat) * c := by
  induction k with
  | zero => simp [listSum_nil]
  | succ n ih =>
    rw [List.replicate_succ, listSum_cons, nat_cast_succ, ih]
    grind

private theorem sumSq_replicate (k : Nat) (c : Rat) :
    sumSq (List.replicate k c) = (k : Rat) * (c * c) := by
  induction k with
  | zero => simp [sumSq_nil]
  | succ n ih =>
    rw [List.replicate_succ, sumSq_cons, nat_cast_succ, ih]
    grind

/-- Uniform spectrum achieves maximum participation ratio `k` (§2.1 line 228). -/
theorem participationRatio_uniform (k : Nat) (c : Rat) (hk : 0 < k) (hc : c ≠ 0) :
    participationRatio (List.replicate k c) = (k : Rat) := by
  unfold participationRatio
  rw [listSum_replicate, sumSq_replicate]
  have hkne : (k : Rat) ≠ 0 := nat_cast_ne_zero hk
  grind

/-- Single dominant mode (`c > 0`, all other eigenvalues `0`) yields `PR = 1` (§2.1 line 228). -/
theorem participationRatio_single_mode (c : Rat) (zeros : Nat) (hc : c ≠ 0) :
    participationRatio (c :: List.replicate zeros 0) = 1 := by
  unfold participationRatio
  rw [listSum_cons, sumSq_cons, listSum_replicate, sumSq_replicate]
  grind

/-- Honest check on §2.1 line 242 ("PR provides an upper bound on the effective constraint dimension"):
    For two unequal positive eigenvalues `a ≠ b` (a nonsingular 2D Gaussian has asymptotic small-ε
    ball exponent `rank = 2`), the participation ratio is STRICTLY LESS than `2`. -/
theorem participationRatio_strictly_lt_rank_unequal (a b : Rat) (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b) :
    participationRatio [a, b] < 2 := by
  unfold participationRatio
  rw [listSum_cons, listSum_cons, listSum_nil, sumSq_cons, sumSq_cons, sumSq_nil]
  have hsq_pos : 0 < a * a + (b * b + 0) := by
    have h1 : 0 < a * a := Rat.mul_pos ha ha
    have h2 : 0 < b * b := Rat.mul_pos hb hb
    grind
  have hdiff_pos : 0 < (a - b) * (a - b) := by
    by_cases h : 0 < a - b
    · exact Rat.mul_pos h h
    · have hneg : 0 < -(a - b) := by grind
      have h2 : (-(a - b)) * (-(a - b)) = (a - b) * (a - b) := by grind
      rw [← h2]; exact Rat.mul_pos hneg hneg
  have hlt : (a + (b + 0)) ^ 2 < 2 * (a * a + (b * b + 0)) := by grind
  have hdiv := rat_div_lt_of_lt hsq_pos hlt
  have hcancel : 2 * (a * a + (b * b + 0)) / (a * a + (b * b + 0)) = 2 := by grind
  grind

/-- Honest check on §2.1 line 228 ("Because `δψ_m` are mean-centred (`∑_m δψ_m = 0`), `C` has rank
    at most `M - 1`"): for wrapped circular deviations `wrap(ψ_m - ψ̄) ∈ (-π, π]` (here in units
    of `π`, i.e. `(-1, 1]`), three unit vectors `(1,0), (1,0), (-1,0)` have well-defined mean
    resultant `(1/3, 0)` (angle `0`), yet wrapped deviations `[0, 0, 1]` sum to `1 ≠ 0`! -/
theorem wrapped_circular_deviations_nonzero_sum :
    let vx : Rat := (1 + 1 + (-1)) / 3
    let vy : Rat := (0 + 0 + 0) / 3
    let wrapped_devs_in_pi : List Rat := [0, 0, 1]
    vx > 0 ∧ vy = 0 ∧ listSum wrapped_devs_in_pi ≠ 0 := by
  simp only [listSum_cons, listSum_nil]
  grind

/-! ### Compound-symmetry `D_eff(N, r)` (Figure 3 caption, §4.4.2) -/

/-- Exact participation ratio of the `N × N` compound-symmetry covariance matrix
    `C_{ij} = (1/2)[(1 - r^2) δ_{ij} + r^2]` (Figure 3 caption, line 688). -/
def deffCompound (N : Nat) (r : Rat) : Rat :=
  (N : Rat) ^ 2 / ((1 + r ^ 2 * ((N : Rat) - 1)) ^ 2 + ((N : Rat) - 1) * (1 - r ^ 2) ^ 2)

/-- Exact algebraic denominator identity:
    `(1 + r^2 (N - 1))^2 + (N - 1)(1 - r^2)^2 = N * (r^4 * N + (1 - r^4))`. -/
theorem deffCompound_denom_eq (N : Nat) (r : Rat) :
    (1 + r ^ 2 * ((N : Rat) - 1)) ^ 2 + ((N : Rat) - 1) * (1 - r ^ 2) ^ 2 =
    (N : Rat) * (r ^ 4 * (N : Rat) + (1 - r ^ 4)) := by
  grind

/-- Simplified closed form: `D_eff(N, r) = N / (r^4 N + 1 - r^4)` for `N ≥ 1`. -/
theorem deffCompound_simplified (N : Nat) (r : Rat) (hN : 1 ≤ N) :
    deffCompound N r = (N : Rat) / (r ^ 4 * (N : Rat) + (1 - r ^ 4)) := by
  unfold deffCompound
  rw [deffCompound_denom_eq]
  have hNne : (N : Rat) ≠ 0 := nat_cast_ne_zero (by omega)
  by_cases hd : r ^ 4 * (N : Rat) + (1 - r ^ 4) = 0
  · rw [hd]; grind
  · grind

private theorem r4_bounds {r : Rat} (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 ≤ r ^ 4 ∧ r ^ 4 ≤ 1 := by
  have hr2_0 : 0 ≤ r ^ 2 := by
    have : r ^ 2 = r * r := by grind
    rw [this]; exact Rat.mul_nonneg hr0 hr0
  have hr4_0 : 0 ≤ r ^ 4 := by
    have : r ^ 4 = r ^ 2 * r ^ 2 := by grind
    rw [this]; exact Rat.mul_nonneg hr2_0 hr2_0
  exact ⟨hr4_0, rat_pow_le_one hr0 hr1 4⟩

private theorem r4_strict_bounds {r : Rat} (hr0 : 0 < r) (hr1 : r < 1) :
    0 < r ^ 4 ∧ r ^ 4 < 1 := by
  refine ⟨rat_pow_pos hr0 4, ?_⟩
  have h1 : r ^ 4 < r ^ 3 := rat_pow_strict_anti_exp hr0 hr1 3
  have h2 : r ^ 3 ≤ 1 := rat_pow_le_one (by grind) (by grind) 3
  grind

private theorem deff_denom_pos {N : Nat} {r : Rat} (hN : 1 ≤ N) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 < r ^ 4 * (N : Rat) + (1 - r ^ 4) := by
  have ⟨h0, h1⟩ := r4_bounds hr0 hr1
  have hN1 : (1 : Rat) ≤ (N : Rat) := nat_cast_le hN
  have hprod : r ^ 4 * 1 ≤ r ^ 4 * (N : Rat) := Rat.mul_le_mul_of_nonneg_left hN1 h0
  grind

/-- Independent oscillators (`r = 0`) have full dimensionality `D_eff = N` (Fig. 3A diagonal). -/
theorem deffCompound_r_zero (N : Nat) (hN : 1 ≤ N) : deffCompound N 0 = (N : Rat) := by
  rw [deffCompound_simplified N 0 hN]
  grind

/-- Perfect phase lockstep (`r = 1`) collapses dimensionality to `D_eff = 1` for ANY `N ≥ 1`
    (§4.4.2 line 608: "a million neurons in perfect phase lockstep (`r = 1`) have `D_eff = 1`"). -/
theorem deffCompound_r_one (N : Nat) (hN : 1 ≤ N) : deffCompound N 1 = 1 := by
  rw [deffCompound_simplified N 1 hN]
  have hNne : (N : Rat) ≠ 0 := nat_cast_ne_zero (by omega)
  grind

/-- Single oscillator always has `D_eff = 1`. -/
theorem deffCompound_N_one (r : Rat) : deffCompound 1 r = 1 := by
  rw [deffCompound_simplified 1 r (Nat.le_refl 1)]
  grind

/-- For all `N ≥ 1` and `r ∈ [0, 1]`, `1 ≤ D_eff(N, r) ≤ N`. -/
theorem deffCompound_bounds (N : Nat) (r : Rat) (hN : 1 ≤ N) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    1 ≤ deffCompound N r ∧ deffCompound N r ≤ (N : Rat) := by
  rw [deffCompound_simplified N r hN]
  have hd : 0 < r ^ 4 * (N : Rat) + (1 - r ^ 4) := deff_denom_pos hN hr0 hr1
  have ⟨h0, h1⟩ := r4_bounds hr0 hr1
  have hN1 : (1 : Rat) ≤ (N : Rat) := nat_cast_le hN
  have hleN : r ^ 4 * (N : Rat) + (1 - r ^ 4) ≤ (N : Rat) := by
    have hnn : 0 ≤ (1 - r ^ 4) * ((N : Rat) - 1) := Rat.mul_nonneg (by grind) (by grind)
    grind
  have hge1 : 1 ≤ r ^ 4 * (N : Rat) + (1 - r ^ 4) := by
    have hnn : 0 ≤ r ^ 4 * ((N : Rat) - 1) := Rat.mul_nonneg h0 (by grind)
    grind
  constructor
  · have hdiv := rat_div_le_of_le hd hleN
    have h1eq : (r ^ 4 * (N : Rat) + (1 - r ^ 4)) / (r ^ 4 * (N : Rat) + (1 - r ^ 4)) = 1 := by grind
    grind
  · have hN0 : (0 : Rat) ≤ (N : Rat) := by grind
    have hmul : (N : Rat) ≤ (N : Rat) * (r ^ 4 * (N : Rat) + (1 - r ^ 4)) := by
      have := Rat.mul_le_mul_of_nonneg_left hge1 hN0
      grind
    have hdiv := rat_div_le_of_le hd hmul
    have hNeq : (N : Rat) * (r ^ 4 * (N : Rat) + (1 - r ^ 4)) / (r ^ 4 * (N : Rat) + (1 - r ^ 4)) = (N : Rat) := by grind
    grind

/-- Saturation ceiling (Fig. 3A): for `0 < r < 1` and any `N ≥ 1`, `D_eff(N, r) < 1 / r^4`. -/
theorem deffCompound_lt_inv_r4 (N : Nat) (r : Rat) (hN : 1 ≤ N) (hr0 : 0 < r) (hr1 : r < 1) :
    deffCompound N r < 1 / r ^ 4 := by
  rw [deffCompound_simplified N r hN]
  have ⟨h0, h1⟩ := r4_strict_bounds hr0 hr1
  have hd : 0 < r ^ 4 * (N : Rat) + (1 - r ^ 4) := deff_denom_pos hN (by grind) (by grind)
  have hprod : 0 < (r ^ 4 * (N : Rat) + (1 - r ^ 4)) * r ^ 4 := Rat.mul_pos hd h0
  have hL : ((N : Rat) / (r ^ 4 * (N : Rat) + (1 - r ^ 4))) * ((r ^ 4 * (N : Rat) + (1 - r ^ 4)) * r ^ 4) =
            (N : Rat) * r ^ 4 := by grind
  have hR : (1 / r ^ 4) * ((r ^ 4 * (N : Rat) + (1 - r ^ 4)) * r ^ 4) =
            r ^ 4 * (N : Rat) + (1 - r ^ 4) := by grind
  have hstep : ((N : Rat) / (r ^ 4 * (N : Rat) + (1 - r ^ 4))) * ((r ^ 4 * (N : Rat) + (1 - r ^ 4)) * r ^ 4) <
               (1 / r ^ 4) * ((r ^ 4 * (N : Rat) + (1 - r ^ 4)) * r ^ 4) := by grind
  exact (Rat.mul_lt_mul_right hprod).mp hstep

/-- Spatial extent scaling (§4.4.2, Fig. 3A): at fixed `r ∈ (0, 1)`, `D_eff(N, r)` is strictly
    increasing in assembly size `N`. -/
theorem deffCompound_strict_mono_N {N₁ N₂ : Nat} {r : Rat}
    (h1 : 1 ≤ N₁) (hN : N₁ < N₂) (hr0 : 0 < r) (hr1 : r < 1) :
    deffCompound N₁ r < deffCompound N₂ r := by
  have h2 : 1 ≤ N₂ := by omega
  rw [deffCompound_simplified N₁ r h1, deffCompound_simplified N₂ r h2]
  have ⟨_, hlt1⟩ := r4_strict_bounds hr0 hr1
  have hd1 := deff_denom_pos (r := r) h1 (by grind) (by grind)
  have hd2 := deff_denom_pos (r := r) h2 (by grind) (by grind)
  have hprod := Rat.mul_pos hd1 hd2
  have hL : (N₁ : Rat) / (r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) *
            ((r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) * (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4))) =
            (N₁ : Rat) * (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4)) := by grind
  have hR : (N₂ : Rat) / (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4)) *
            ((r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) * (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4))) =
            (N₂ : Rat) * (r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) := by grind
  have hNlt : (N₁ : Rat) < (N₂ : Rat) := nat_cast_lt hN
  have hpos : 0 < ((N₂ : Rat) - (N₁ : Rat)) * (1 - r ^ 4) :=
    Rat.mul_pos (by grind) (by grind)
  have hstep : (N₁ : Rat) / (r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) *
               ((r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) * (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4))) <
               (N₂ : Rat) / (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4)) *
               ((r ^ 4 * (N₁ : Rat) + (1 - r ^ 4)) * (r ^ 4 * (N₂ : Rat) + (1 - r ^ 4))) := by grind
  exact (Rat.mul_lt_mul_right hprod).mp hstep

/-- Tighter coupling (`r₁ < r₂`) strictly reduces `D_eff(N, r)` for any assembly with `N ≥ 2`
    (§4.4.3 prediction 1 & Fig. 3A). -/
theorem deffCompound_strict_anti_r {N : Nat} {r₁ r₂ : Rat}
    (hN : 2 ≤ N) (hr1 : 0 ≤ r₁) (hrr : r₁ < r₂) (hr2 : r₂ ≤ 1) :
    deffCompound N r₂ < deffCompound N r₁ := by
  have hN1 : 1 ≤ N := by omega
  rw [deffCompound_simplified N r₁ hN1, deffCompound_simplified N r₂ hN1]
  have hd1 := deff_denom_pos hN1 hr1 (by grind)
  have hNpos : (0 : Rat) < (N : Rat) := nat_cast_pos (by omega)
  have hN2 : (2 : Rat) ≤ (N : Rat) := nat_cast_le hN
  have hr4_lt : r₁ ^ 4 < r₂ ^ 4 := by
    by_cases h0 : r₁ = 0
    · rw [h0]
      have hpos2 : 0 < r₂ := by grind
      have := rat_pow_pos hpos2 4
      grind
    · exact rat_pow_strict_mono_base (by grind) hrr 4 (by omega)
  have hpos := Rat.mul_pos (by grind : 0 < r₂ ^ 4 - r₁ ^ 4) (by grind : (0 : Rat) < (N : Rat) - 1)
  have hd_lt : r₁ ^ 4 * (N : Rat) + (1 - r₁ ^ 4) < r₂ ^ 4 * (N : Rat) + (1 - r₂ ^ 4) := by grind
  exact rat_div_lt_div_of_pos hNpos hd1 hd_lt

/-- Exact rational verification of Figure 3B biological comparison and Figure 3A saturation limits:
    - Gamma-like (`N = 50, r = 0.7`): `D_eff = 500000/127649 ≈ 3.917` (published: `3.9`)
    - Alpha-like (`N = 500, r = 0.3`): `D_eff = 5000000/50419 ≈ 99.169` (published: `99`)
    - Fold change `> 25` (`25.32`, published: `25×`)
    - Saturation limits: `1/0.3^4 = 10000/81 ≈ 123.5` (published `123`), `1/0.7^4 = 10000/2401 ≈ 4.16` (published `4.2`). -/
theorem deffCompound_fig3_values :
    deffCompound 50 (7 / 10) = 500000 / 127649 ∧
    deffCompound 500 (3 / 10) = 5000000 / 50419 ∧
    25 < deffCompound 500 (3 / 10) / deffCompound 50 (7 / 10) ∧
    (1 : Rat) / (3 / 10) ^ 4 = 10000 / 81 ∧
    (1 : Rat) / (7 / 10) ^ 4 = 10000 / 2401 := by
  unfold deffCompound
  grind

/-! ## 5. Phase Delta Regime Logic (Definition 2, §2.3, §4.3) -/

/-- Abstract finite-outcome state description for Definition 2 (Phase delta regime).
    `Outcome` is the set of discrete commit outcomes; `uncond` and `cond` give outcome weights
    unconditionally vs conditioned on the current phase-offset configuration. -/
structure PhaseDeltaState (M : Nat) (Outcome : Type) where
  state      : ModuleState M
  r_inter    : Rat
  structured : Prop
  uncond     : Outcome → Rat
  cond       : Outcome → Rat

/-- Definition 2: a system occupies the phase delta regime when it is not aligned (pre-commit),
    not locked (`r_inter < 1`), has structured phase offsets, and biases future commit outcomes. -/
def InPhaseDelta {M : Nat} {Outcome : Type} (c : CommitCriteria)
    (s : PhaseDeltaState M Outcome) : Prop :=
  ¬ Aligned c s.state ∧ s.structured ∧ s.r_inter < 1 ∧ ∃ o : Outcome, s.cond o ≠ s.uncond o

/-- Phase delta states are strictly disjoint from aligned (committed) states and locked (`r = 1`) states. -/
theorem phase_delta_disjoint_from_aligned_and_locked {M : Nat} {Outcome : Type}
    (c : CommitCriteria) (s : PhaseDeltaState M Outcome) (h : InPhaseDelta c s) :
    ¬ Aligned c s.state ∧ s.r_inter ≠ 1 :=
  ⟨h.1, by have := h.2.2.1; grind⟩

/-- Passive waiting (where current phase offsets carry no bias for future outcomes) cannot occupy
    the phase delta regime (§2.3, §4.3). -/
theorem passive_exploration_not_phase_delta {M : Nat} {Outcome : Type}
    (c : CommitCriteria) (s : PhaseDeltaState M Outcome)
    (hunbiased : ∀ o : Outcome, s.cond o = s.uncond o) :
    ¬ InPhaseDelta c s := by
  intro h
  obtain ⟨o, hne⟩ := h.2.2.2
  exact hne (hunbiased o)

/-- Two distinct 3-module configurations can share the exact same scalar inter-module coherence
    `r_inter` (mean resultant vector `(1/3, 0)`), while having different pairwise offsets
    (formalises why holding scalar `r_inter` fixed does not fix the offset pattern, §4.3). -/
theorem same_coherence_distinct_offsets :
    let u₁ : List (Rat × Rat) := [(1, 0), (1, 0), (-1, 0)]
    let u₂ : List (Rat × Rat) := [(1, 0), (-1, 0), (1, 0)]
    let meanVec (us : List (Rat × Rat)) : Rat × Rat :=
      (listSum (us.map Prod.fst) / (us.length : Rat),
       listSum (us.map Prod.snd) / (us.length : Rat))
    meanVec u₁ = meanVec u₂ ∧ u₁ ≠ u₂ := by
  constructor
  · simp only [List.map_cons, List.map_nil, listSum_cons, listSum_nil, List.length_cons, List.length_nil]
    grind
  · intro h
    cases h

/-! ## 6. Subjective Time Ansatz & Pharmacological Quadrants (Eq. 11, Fig. 4, §4.5) -/

/-- Phenomenological subjective-time scaling ansatz (Eq. 11): `τ_subj = D_eff / Γ_commit`. -/
def tauSubj (dEff gamma : Rat) : Rat := dEff / gamma

/-- Psychedelics quadrant (§4.5.2, Fig. 4): increasing `D_eff` and decreasing `Γ_commit`
    strictly increases `τ_subj` (time dilation). -/
theorem tauSubj_psychedelic_dilates {d d' g g' : Rat}
    (hd : 0 < d) (hdd : d < d') (hg' : 0 < g') (hgg : g' < g) :
    tauSubj d g < tauSubj d' g' := by
  unfold tauSubj
  have h1 : d / g < d / g' := rat_div_lt_div_of_pos hd hg' hgg
  have h2 : d / g' < d' / g' := rat_div_lt_of_lt hg' hdd
  grind

/-- Anaesthetics quadrant (§4.5.2, Fig. 4): decreasing `D_eff` at non-decreasing `Γ_commit`
    strictly decreases `τ_subj` (time compression). -/
theorem tauSubj_anaesthetic_compresses {d d' g g' : Rat}
    (hd' : 0 < d') (hdd : d' < d) (hg : 0 < g) (hgg : g ≤ g') :
    tauSubj d' g' < tauSubj d g := by
  unfold tauSubj
  have h1 : d' / g' ≤ d' / g := by
    by_cases heq : g = g'
    · rw [heq]; grind
    · have hlt : g < g' := by grind
      have := rat_div_lt_div_of_pos hd' hg hlt
      grind
  have h2 : d' / g < d / g := rat_div_lt_of_lt hg hdd
  grind

/-- Honest check on §4.5.2 line 795 (Stimulants):
    The text states stimulants increase `Γ_commit` without substantially altering `D_eff` and
    predicts "mild time expansion". Under Eq. (11) `τ_subj = D_eff / Γ_commit`, increasing `Γ_commit`
    at fixed `D_eff` STRICTLY DECREASES `τ_subj` (time compression, not expansion). -/
theorem tauSubj_stimulant_compresses_at_fixed_deff {d g g' : Rat}
    (hd : 0 < d) (hg : 0 < g) (hgg : g < g') :
    tauSubj d g' < tauSubj d g :=
  rat_div_lt_div_of_pos hd hg hgg

/-- Honest check on Figure 4's plotted drug coordinates (`generate_new_figures.py`):
    Normal waking `(5, 5.5)` gives `τ_subj = 10/11 ≈ 0.909`.
    - Psychedelics `(8.5, 2.0)` gives `17/4 = 4.25 > 10/11` (dilation, matches text).
    - Anaesthetics `(1.5, 3.5)` gives `3/7 ≈ 0.429 < 10/11` (compression, matches text).
    - Stimulants `(6.0, 9.0)` gives `2/3 ≈ 0.667 < 10/11` (compression, contradicts "mild time expansion" in §4.5.2).
    - Deliriants `(3.8, 2.0)` gives `19/10 = 1.90 > 10/11` (dilation on Eq. 11 contours, contradicts "without time dilation" in §4.5.2). -/
theorem fig4_drug_quadrant_ratios :
    let base := tauSubj 5 (11 / 2)
    tauSubj (17 / 2) 2 > base ∧
    tauSubj (3 / 2) (7 / 2) < base ∧
    tauSubj 6 9 < base ∧
    tauSubj (19 / 5) 2 > base := by
  unfold tauSubj
  grind

/-! ### Extension. Increasing the observation horizon

The horizon may change the size N and common coherence r of the assembly
being registered. This section concerns only the compound-symmetry model.
N is a population count, not the number of independent relative constraints.
-/

/-- Exact threshold for the compound-symmetry participation ratio. -/
theorem above_iff (N : Nat) (r B : Rat) (hN : 1 ≤ N) (lo : 0 ≤ r) (hi : r ≤ 1) :
    B < deffCompound N r ↔ B * (r^4 * (N : Rat) + (1-r^4)) < (N : Rat) := by
  rw [deffCompound_simplified N r hN]
  have hd := deff_denom_pos hN lo hi
  rw [← Rat.mul_lt_mul_right hd]
  have eq : ((N : Rat) / (r^4 * (N : Rat) + (1-r^4))) *
      (r^4 * (N : Rat) + (1-r^4)) = (N : Rat) := by grind
  rw [eq]

theorem necessary_for_dimension (N : Nat) (r B : Rat)
    (hN : 1 ≤ N) (lo : 0 ≤ r) (hi : r ≤ 1) (pos : 0 < B)
    (hit : B < deffCompound N r) : B < (N : Rat) ∧ B*r^4 < 1 := by
  have hn : (0 : Rat) < (N : Rat) := nat_cast_pos hN
  have lhs := (deffCompound_bounds N r hN lo hi).2
  have h := (above_iff N r B hN lo hi).mp hit
  have hle := (r4_bounds lo hi).2
  have spare := Rat.mul_nonneg (show 0 ≤ B by grind) (show 0 ≤ 1-r^4 by grind)
  refine ⟨by grind, (Rat.mul_lt_mul_right hn).mp ?_⟩
  grind

theorem sufficient_for_dimension (N : Nat) (r B : Rat)
    (hN : 1 ≤ N) (lo : 0 ≤ r) (hi : r ≤ 1) (pos : 0 < B)
    (many : 2*B < (N : Rat)) (weak : (2*B)*r^4 < 1) : B < deffCompound N r := by
  apply (above_iff N r B hN lo hi).mpr
  have hn : (0 : Rat) < (N : Rat) := nat_cast_pos hN
  have product := (Rat.mul_lt_mul_right hn).mpr weak
  have nonneg := Rat.mul_nonneg (show 0 ≤ B by grind) (r4_bounds lo hi).1
  grind

/-- Arbitrarily large effective dimension requires simultaneous growth of
the population and loss of common coherence along the same windows. -/
theorem unbounded_iff (N : Nat → Nat) (r : Nat → Rat)
    (size : ∀ t, 1 ≤ N t) (lo : ∀ t, 0 ≤ r t) (hi : ∀ t, r t ≤ 1) :
    (∀ B : Rat, 0 < B → ∃ t, B < deffCompound (N t) (r t)) ↔
    (∀ B : Rat, 0 < B → ∃ t, B < (N t : Rat) ∧ B*(r t)^4 < 1) := by
  constructor
  · intro h B pos
    obtain ⟨t, hit⟩ := h B pos
    exact ⟨t, necessary_for_dimension _ _ _ (size t) (lo t) (hi t) pos hit⟩
  · intro h B pos
    obtain ⟨t, many, weak⟩ := h (2*B) (by grind)
    exact ⟨t, sufficient_for_dimension _ _ _ (size t) (lo t) (hi t) pos many weak⟩

end CoherenceTime

#print axioms CoherenceTime.aligned_mono_eps
#print axioms CoherenceTime.aligned_antimono_rthr
#print axioms CoherenceTime.commit_antimono_dwell
#print axioms CoherenceTime.aligned_restrict
#print axioms CoherenceTime.first_hit_monotone
#print axioms CoherenceTime.pairwise_offset_shift_invariant
#print axioms CoherenceTime.mean_centered_shift_invariant
#print axioms CoherenceTime.mean_centered_vs_anchored_M2
#print axioms CoherenceTime.max4_ge_all
#print axioms CoherenceTime.max4_le_sum4
#print axioms CoherenceTime.max4_eq_coh_when_dominant
#print axioms CoherenceTime.neural_hierarchy_order
#print axioms CoherenceTime.tauPower_strict_anti_P
#print axioms CoherenceTime.tauPower_inverse_scaling
#print axioms CoherenceTime.tauSNR_strict_anti_Ps
#print axioms CoherenceTime.jointProb_pos_and_le_one
#print axioms CoherenceTime.jointProb_strict_anti_k
#print axioms CoherenceTime.tauCoh_step_factor
#print axioms CoherenceTime.tauCoh_strict_mono_k
#print axioms CoherenceTime.tauCoh_strict_anti_p1
#print axioms CoherenceTime.tauCoh_strict_anti_lam
#print axioms CoherenceTime.pareto_frontier_forces_higher_p1
#print axioms CoherenceTime.prodProb_le_pow
#print axioms CoherenceTime.precommit_fraction_strict_mono
#print axioms CoherenceTime.geomWaitPartial_closed_form
#print axioms CoherenceTime.independent_dwell_scales_exponentially_in_M
#print axioms CoherenceTime.alpha_entrainment_20pct_gives_one_sixth
#print axioms CoherenceTime.cauchy_schwarz_list
#print axioms CoherenceTime.sumSq_le_sq_listSum
#print axioms CoherenceTime.participationRatio_bounds
#print axioms CoherenceTime.participationRatio_uniform
#print axioms CoherenceTime.participationRatio_single_mode
#print axioms CoherenceTime.participationRatio_strictly_lt_rank_unequal
#print axioms CoherenceTime.wrapped_circular_deviations_nonzero_sum
#print axioms CoherenceTime.deffCompound_denom_eq
#print axioms CoherenceTime.deffCompound_simplified
#print axioms CoherenceTime.deffCompound_r_zero
#print axioms CoherenceTime.deffCompound_r_one
#print axioms CoherenceTime.deffCompound_N_one
#print axioms CoherenceTime.deffCompound_bounds
#print axioms CoherenceTime.deffCompound_lt_inv_r4
#print axioms CoherenceTime.deffCompound_strict_mono_N
#print axioms CoherenceTime.deffCompound_strict_anti_r
#print axioms CoherenceTime.deffCompound_fig3_values
#print axioms CoherenceTime.phase_delta_disjoint_from_aligned_and_locked
#print axioms CoherenceTime.passive_exploration_not_phase_delta
#print axioms CoherenceTime.same_coherence_distinct_offsets
#print axioms CoherenceTime.tauSubj_psychedelic_dilates
#print axioms CoherenceTime.tauSubj_anaesthetic_compresses
#print axioms CoherenceTime.tauSubj_stimulant_compresses_at_fixed_deff
#print axioms CoherenceTime.fig4_drug_quadrant_ratios
#print axioms CoherenceTime.above_iff
#print axioms CoherenceTime.necessary_for_dimension
#print axioms CoherenceTime.sufficient_for_dimension
#print axioms CoherenceTime.unbounded_iff
