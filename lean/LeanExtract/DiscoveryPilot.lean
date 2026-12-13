import Mathlib

namespace DiscoveryPilot
universe u

/-- A map from a line to a plane need not cover its target. -/
theorem rankCounterexample :
    ¬ (∀ _f : ℚ →ₗ[ℚ] (ℚ × ℚ), Module.rank ℚ (ℚ × ℚ) ≤ Module.rank ℚ ℚ) := by
  intro h
  have impossible := h 0
  rw [rank_prod', Module.rank_self] at impossible
  norm_num at impossible

/-- The missing hypothesis is sufficient; the conclusion is already in Mathlib. -/
theorem rankWithSurjection {R : Type*} [Ring R] {M N : Type u}
    [AddCommGroup M] [Module R M] [AddCommGroup N] [Module R N]
    (f : M →ₗ[R] N) (hf : Function.Surjective f) : Module.rank R N ≤ Module.rank R M :=
  LinearMap.rank_le_of_surjective f hf

/-- The unchanged mathematical content of the archived field candidate. -/
theorem fieldDichotomy {α} [Field α] (a : α) : IsUnit a ∨ a = 0 := by
  by_cases h : a = 0
  · exact Or.inr h
  · exact Or.inl (isUnit_iff_ne_zero.mpr h)

end DiscoveryPilot
