/-!
The depth of a registration observable by a deadline.

At depth d, a fresh attempt chooses one of 2^d equiprobable relative bit
patterns. One registers. In a window of n independent attempts, every word
is equally likely. The all-miss words use only the 2^d - 1 other patterns.
Counting words avoids any rounding near the median. No assumptions about
the relation between clock time and the number of fresh attempts are made.
-/
namespace RegistrationHorizon

/-- At least half of the length-n words on m patterns register. -/
def Median (m n : Nat) : Prop := 2 * (m - 1)^n ≤ m^n
def Fits (n d : Nat) : Prop := Median (2^d) n

private theorem misses_upper (a n : Nat) :
    (a+1+n)*a^n ≤ (a+1)*(a+1)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have step : (a+1+(n+1))*a ≤ (a+1+n)*(a+1) := by grind
    calc
      _ = ((a+1+(n+1))*a)*a^n := by rw [Nat.pow_succ]; ac_rfl
      _ ≤ ((a+1+n)*(a+1))*a^n := Nat.mul_le_mul_right _ step
      _ = ((a+1+n)*a^n)*(a+1) := by ac_rfl
      _ ≤ ((a+1)*(a+1)^n)*(a+1) := Nat.mul_le_mul_right _ ih
      _ = _ := by rw [Nat.pow_succ]; ac_rfl

private theorem misses_lower (a n : Nat) :
    (a+1)*(a+1)^n ≤ (a+1)*a^n + n*(a+1)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := Nat.mul_le_mul_right a ih
    rw [Nat.pow_succ, Nat.pow_succ]
    grind

/-- There is a strict correction as soon as two chances can overlap. -/
private theorem misses_strict (a n : Nat) (hn : 1 < n) :
    (a+1)*(a+1)^n < (a+1)*a^n + n*(a+1)^n := by
  cases n with
  | zero => omega
  | succ n =>
    have h := Nat.mul_le_mul_right a (misses_lower a n)
    have hp : 0 < n*(a+1)^n := Nat.mul_pos (by omega) (Nat.pow_pos (by omega))
    rw [Nat.pow_succ, Nat.pow_succ]
    grind

theorem sufficient {m n : Nat} (pos : 0 < m) (enough : m ≤ n) : Median m n := by
  cases m with
  | zero => omega
  | succ a =>
    unfold Median
    rw [Nat.succ_sub_one]
    apply Nat.le_of_mul_le_mul_left _ pos
    calc
      _ = (a+1+(a+1))*a^n := by grind
      _ ≤ (a+1+n)*a^n := Nat.mul_le_mul_right _ (Nat.add_le_add_left enough _)
      _ ≤ _ := misses_upper a n

theorem necessary {m n : Nat} (hn : 1 < n) (pos : 0 < m) (hit : Median m n) :
    m < 2*n := by
  cases m with
  | zero => omega
  | succ a =>
    unfold Median at hit
    rw [Nat.succ_sub_one] at hit
    have h := misses_strict a n hn
    have cut := Nat.mul_le_mul_left (a+1) hit
    have endpt : (a+1)*(a+1)^n < (2*n)*(a+1)^n := by grind
    exact (Nat.mul_lt_mul_right (Nat.pow_pos pos)).mp endpt

/-- Doubling a dyadic window buys exactly one additional independent relative
bit at median reliability. At one attempt a single bit already fits. -/
theorem dyadic {k : Nat} (hk : 0 < k) (d : Nat) :
    Fits (2^k) d ↔ d ≤ k := by
  constructor
  · intro hit
    have hn : 1 < 2^k := Nat.lt_of_le_of_lt hk Nat.lt_two_pow_self
    have lt := necessary (m := 2^d) hn (Nat.pow_pos (by decide)) hit
    rw [Nat.mul_comm, ← Nat.pow_succ] at lt
    exact Nat.le_of_lt_succ ((Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp lt)
  · intro h
    exact sufficient (Nat.pow_pos (by decide)) (Nat.pow_le_pow_right (by decide) h)

theorem one_attempt (d : Nat) : Fits 1 d ↔ d ≤ 1 := by
  have h := Nat.lt_two_pow_self (n := d)
  unfold Fits Median
  simp only [Nat.pow_one]
  rw [← Nat.pow_le_pow_iff_right (by decide : 1 < 2) (n := d) (m := 1)]
  omega

theorem eventually_fits (d : Nat) : ∀ n, 2^d ≤ n → Fits n d :=
  fun _ hn => sufficient (Nat.pow_pos (by decide)) hn

theorem no_finite_window (n : Nat) : ∃ d, ¬ Fits n d := by
  by_cases h : 1 < n
  · refine ⟨2*n, fun fit => ?_⟩
    have lt := necessary (m := 2^(2*n)) h (Nat.pow_pos (by decide)) fit
    exact (Nat.lt_asymm lt (Nat.lt_two_pow_self (n := 2*n)))
  · have cases : n = 0 ∨ n = 1 := by omega
    rcases cases with rfl | rfl <;> exact ⟨2, by unfold Fits Median; decide⟩

/-- A perfectly repeated observation has the same per-visit frequencies but
only the first visit offers any new chance. -/
def Repeated (n d : Nat) : Prop := 0 < n ∧ Fits 1 d

theorem repetition_cap (n d : Nat) (hn : 0 < n) : Repeated n d ↔ d ≤ 1 := by
  simp [Repeated, hn, one_attempt]

end RegistrationHorizon

#print axioms RegistrationHorizon.sufficient
#print axioms RegistrationHorizon.necessary
#print axioms RegistrationHorizon.dyadic
#print axioms RegistrationHorizon.one_attempt
#print axioms RegistrationHorizon.eventually_fits
#print axioms RegistrationHorizon.no_finite_window
#print axioms RegistrationHorizon.repetition_cap
