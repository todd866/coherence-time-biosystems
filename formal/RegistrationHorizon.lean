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

/-! Resource accounting for the 2027 edition. Index j counts opportunities.
All amounts use the same arbitrary discrete energy unit. -/
namespace RegistrationHorizon

def total (a : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 => total a n + a n

/-- Balance through any finite prefix, with no assumption of steady power. -/
theorem balance (stock supply loss : Nat → Nat)
    (step : ∀ j, stock (j+1) + loss j = stock j + supply j) (n : Nat) :
    stock n + total loss n = stock 0 + total supply n := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    simp only [total]
    have := step n
    omega

/-- A lower charge per opportunity is a separate physical premise. -/
theorem budget (stock supply loss : Nat → Nat) (q n : Nat)
    (step : ∀ j, stock (j+1) + loss j = stock j + supply j)
    (charge : ∀ j, j < n → q ≤ loss j) :
    stock n + n*q ≤ stock 0 + total supply n := by
  rw [← balance stock supply loss step n]
  apply Nat.add_le_add_left
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.succ_mul, total]
    exact Nat.add_le_add (ih (fun j hj => charge j (by omega))) (charge n (by omega))

/-- For depth at least two, median success forces a strict expenditure bound.
The proof does not assume that the attempt count is dyadic. -/
theorem depth_cost (stock supply loss : Nat → Nat) {q n d : Nat}
    (step : ∀ j, stock (j+1) + loss j = stock j + supply j)
    (charge : ∀ j, j < n → q ≤ loss j) (pos : 0 < q)
    (deep : 2 ≤ d) (hit : Fits n d) :
    2^d*q + 2*stock n < 2*(stock 0 + total supply n) := by
  have hn : 1 < n := by
    apply Classical.byContradiction
    intro h
    have cases : n = 0 ∨ n = 1 := by omega
    rcases cases with rfl | rfl
    · simp [Fits, Median] at hit
    · have := (one_attempt d).mp hit
      omega
  have h := Nat.mul_lt_mul_of_pos_right
    (necessary (m := 2^d) hn (Nat.pow_pos (by decide)) hit) pos
  rw [Nat.mul_assoc] at h
  have := budget stock supply loss q n step charge
  omega

/-- A reversible two-phase motion carrying a persistent binary label. -/
def turn (x : Bool × Bool) : Bool × Bool := (x.1, !x.2)

theorem passive (x : Bool × Bool) :
    turn (turn x) = x ∧ turn x ≠ x ∧ (turn x).1 = x.1 := by
  rcases x with ⟨b, t⟩
  cases t <;> simp [turn]

def orbit (x : Bool × Bool) : Nat → Bool × Bool
  | 0 => x
  | n+1 => turn (orbit x n)

/-- Assign one stored unit to a true label, zero to false. -/
def stored (x : Bool × Bool) : Nat := if x.1 then 1 else 0

theorem free_hold (x : Bool × Bool) (n : Nat) :
    (orbit x n).1 = x.1 ∧ orbit x (n+1) ≠ orbit x n ∧
    stored (orbit x n) + total (fun _ => 0) n = stored x := by
  refine ⟨?_, (passive (orbit x n)).2.1, ?_⟩
  · induction n with
    | zero => rfl
    | succ n ih => exact ih
  · induction n with
    | zero => rfl
    | succ n ih => exact ih

end RegistrationHorizon

#print axioms RegistrationHorizon.balance
#print axioms RegistrationHorizon.budget
#print axioms RegistrationHorizon.depth_cost
#print axioms RegistrationHorizon.passive
#print axioms RegistrationHorizon.free_hold

/-! A record orders compatible histories without assigning them a duration. -/
namespace RegistrationHorizon

/-- Each position holds a durable outcome. Extension keeps the entire prefix. -/
def Extends (a b : List Bool) : Prop := ∃ suffix, b = a ++ suffix

theorem interval {a b c : List Bool} (ab : Extends a b) (bc : Extends b c) :
    Extends a c ∧ c.length - a.length =
      (b.length - a.length) + (c.length - b.length) := by
  obtain ⟨x, rfl⟩ := ab
  obtain ⟨y, rfl⟩ := bc
  exact ⟨⟨x ++ y, List.append_assoc a x y⟩, by simp only [List.length_append]; omega⟩

theorem strict_tick {a b : List Bool} (ab : Extends a b) (ne : a ≠ b) :
    a.length < b.length := by
  obtain ⟨x, rfl⟩ := ab
  cases x with
  | nil => simp at ne
  | cons => simp

theorem incompatible : ¬ Extends [true] [false] ∧ ¬ Extends [false] [true] := by
  simp [Extends]

end RegistrationHorizon

#print axioms RegistrationHorizon.interval
#print axioms RegistrationHorizon.strict_tick
#print axioms RegistrationHorizon.incompatible

namespace RegistrationHorizon

/-- The coarse necessary bound n > 4 leaves the case n = 5 undecided. -/
theorem three_minimum : Fits 6 3 ∧ ∀ n, n < 6 → ¬ Fits n 3 := by
  constructor
  · unfold Fits Median
    decide
  · intro n hn
    have cases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 := by omega
    rcases cases with rfl | rfl | rfl | rfl | rfl | rfl <;> unfold Fits Median <;> decide

/-- Visiting the same pattern n times hits exactly when the draw was a hit
and there was at least one visit. This is pointwise, before assigning a law. -/
theorem frozen_hit {α : Type} (x target : α) (n : Nat) :
    target ∈ List.replicate n x ↔ 0 < n ∧ x = target := by
  rw [List.mem_replicate]
  simp [Nat.pos_iff_ne_zero, eq_comm]

end RegistrationHorizon

#print axioms RegistrationHorizon.three_minimum
#print axioms RegistrationHorizon.frozen_hit
