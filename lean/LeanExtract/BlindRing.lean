import Mathlib

namespace BlindRing

abbrev State := Bool × Bool × Bool

def step (x : State) : State := (x.2.1, x.2.2, x.1 ^^ x.2.1)

def zero : State := (false, false, false)

/-- Closing the three-bit shift register after n steps. -/
theorem periodCriterion (n : ℕ) (s : State) :
    step^[n] s = s ↔ 7 ∣ n ∨ s = zero := by
  have seven : ∀ x : State, step^[7] x = x := by decide
  have small : ∀ k : Fin 7, ∀ x : State, step^[k.val] x = x ↔ k.val = 0 ∨ x = zero := by
    decide
  have multiple (q : ℕ) : step^[7 * q] s = s := by
    induction q with
    | zero => rfl
    | succ q ih => rw [Nat.mul_succ, Function.iterate_add_apply, seven, ih]
  have reduce : step^[n] s = step^[n % 7] s := by
    calc
      _ = step^[n % 7 + 7 * (n / 7)] s := by rw [Nat.mod_add_div]
      _ = _ := by rw [Function.iterate_add_apply, multiple]
  rw [reduce, Nat.dvd_iff_mod_eq_zero]
  exact small ⟨n % 7, Nat.mod_lt _ (by decide)⟩ s

/-- A labelled ring is a periodic word, with a distinguished position zero. -/
def Words (n : ℕ) := { w : ℕ → Bool //
    (∀ i, w (i + n) = w i) ∧ (∀ i, w (i + 3) = (w i ^^ w (i + 1))) }

def window (w : ℕ → Bool) (i : ℕ) : State := (w i, w (i + 1), w (i + 2))

theorem trace {n : ℕ} (w : Words n) (i : ℕ) :
    step^[i] (window w.val 0) = window w.val i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Function.iterate_succ_apply', ih]
    exact Prod.ext rfl (Prod.ext rfl (w.property.2 i).symm)

def wordEquiv (n : ℕ) : Words n ≃ {s : State // step^[n] s = s} where
  toFun w := ⟨window w.val 0, by
    rw [trace]
    exact Prod.ext (by simpa using w.property.1 0)
      (Prod.ext (by simpa [Nat.add_comm] using w.property.1 1)
        (by simpa [Nat.add_comm] using w.property.1 2))⟩
  invFun s := ⟨fun i => (step^[i] s.val).1, by
    constructor
    · intro i
      dsimp only
      rw [Function.iterate_add_apply, s.property]
    · intro i
      dsimp only
      rw [Nat.add_comm i 3, Nat.add_comm i 1, Function.iterate_add_apply,
        Function.iterate_add_apply]
      rfl⟩
  left_inv w := by
    apply Subtype.ext
    funext i
    exact congrArg Prod.fst (trace w i)
  right_inv _ := by
    apply Subtype.ext
    rfl

/-- Count all labelled periodic solutions, for every length simultaneously. -/
theorem card_words (n : ℕ) : Nat.card (Words n) = 2 ^ (if 7 ∣ n then 3 else 0 : ℕ) := by
  rw [Nat.card_congr (wordEquiv n)]
  have sets : {s : State | step^[n] s = s} = {s : State | 7 ∣ n ∨ s = zero} :=
    Set.ext (periodCriterion n)
  change Nat.card {s : State | step^[n] s = s} = _
  rw [sets]
  by_cases h : 7 ∣ n
  · simp [h, State]
  · simp [h]

end BlindRing
