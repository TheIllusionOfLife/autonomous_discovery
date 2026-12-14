import Std

namespace PeriodicScore

/-- An integer sequence expressed as a sum of waves of specified positive periods. -/
def Waves : List Nat → (Nat → Int) → Prop
  | [], f => ∀ i, f i = 0
  | p :: ps, f => 0 < p ∧ ∃ g : Nat → Int, (∀ i, g (i + p) = g i) ∧
      Waves ps (fun i => f i - g i)

/-- Taking differences preserves the representation, including for negative weights. -/
private theorem shifted {ps : List Nat} {f : Nat → Int} (h : Waves ps f) (t : Nat) :
    Waves ps (fun i => f (i + t) - f i) := by
  induction ps generalizing f with
  | nil =>
    change ∀ i, f i = 0 at h
    intro i
    simp [h]
  | cons p ps ih =>
    obtain ⟨hp, g, hg, rest⟩ := h
    refine ⟨hp, fun i => g (i+t) - g i, ?_, ?_⟩
    · intro i
      dsimp only
      rw [Nat.add_right_comm i p t, hg, hg]
    · have diff := ih rest
      have eq : (fun i => f (i+t) - g (i+t) - (f i - g i)) =
          (fun i => f (i+t) - f i - (g (i+t) - g i)) := by funext i; omega
      rw [eq] at diff
      exact diff

private theorem initialZero {ps : List Nat} {f : Nat → Int} (h : Waves ps f)
    (init : ∀ i, i < ps.sum → f i = 0) : ∀ i, f i = 0 := by
  induction ps generalizing f with
  | nil => exact h
  | cons p ps ih =>
    obtain ⟨hp, g, hg, rest⟩ := h
    rw [List.sum_cons] at init
    have periodic (i : Nat) : f (i+p) = f i := by
      have diff := shifted rest p
      have zero := ih diff (by
        intro j hj
        simp [hg, init j (by omega), init (j+p) (by omega)]) i
      simp only [hg] at zero
      omega
    intro n
    induction n using Nat.strongRecOn with
    | ind n smaller =>
      by_cases short : n < p
      · exact init n (by omega)
      · have eq := periodic (n-p)
        rw [Nat.sub_add_cancel (by omega : p ≤ n)] at eq
        exact eq.trans (smaller (n-p) (by omega))

/-- Apply with i=0 representing length 1. The target is one wave and the
negatives of all submitted terms are the remaining waves. -/
theorem prefixSuffices {periods : List Nat} {target prediction : Nat → Int}
    (h : Waves periods (fun i => target i - prediction i))
    (checked : ∀ i, i < periods.sum → target i = prediction i) :
    ∀ i, target i = prediction i := by
  intro n
  have eq := initialZero h (fun i hi => by simp [checked i hi]) n
  omega

end PeriodicScore
