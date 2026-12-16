import Std

namespace ProbeGuard

abbrev Rule := Nat → Nat → Nat → Nat → Nat → Prop

/-- A continuation requires budget for both the untouched odd contributions
and at least one more degree-k increment. It also fills the preceding layer. -/
def Safe (g : Rule) : Prop :=
  ∀ room pending degree last width, 0 < degree → degree ≤ width →
    pending + degree ≤ room → width ≤ last → ¬ g room pending degree last width

/-- For an odd order, the first multiplicity interval starts at 0 and has
width 1. Subsequent intervals start at 1,2,4,... with width equal to start. -/
def increment (t lo hi : Nat) := min t hi - min t lo

/-- A positive next layer would contain at least one continuing factor.
Here t is that factor's multiplicity. The two bounds charge its contributions
to the observed last layer and to the remaining budget, respectively. -/
theorem stop {g : Rule} (safe : Safe g) (room pending k last lo t : Nat)
    (pos : 0 < k)
    (seen : k * increment t lo (lo + max 1 lo) ≤ last)
    (budget : pending + k * increment t (lo + max 1 lo) (2 * (lo + max 1 lo)) ≤ room)
    (skip : g room pending k last (k * max 1 lo)) :
    increment t (lo + max 1 lo) (2 * (lo + max 1 lo)) = 0 := by
  apply Nat.eq_zero_of_not_pos
  intro more
  have le := Nat.mul_le_mul_left k more
  have wide := Nat.mul_le_mul_left k (Nat.le_max_left 1 lo)
  have full : increment t lo (lo + max 1 lo) = max 1 lo := by
    unfold increment at *
    omega
  rw [full] at seen
  exact safe _ _ _ _ _ pos (by omega) (by omega) seen skip

end ProbeGuard
