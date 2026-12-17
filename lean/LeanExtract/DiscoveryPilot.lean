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

section
variable {ι : Type*} [Finite ι] [DecidableEq ι] {R : Type*} [Semiring R]
    {M : ι → Type*} [∀ i, AddCommMonoid (M i)] [∀ i, Module R (M i)]

/-- The two spans agree precisely when generators can be isolated coordinatewise. -/
theorem piSpanIff (s : ∀ i, Set (M i)) :
    Submodule.pi Set.univ (fun i => Submodule.span R (s i)) =
      Submodule.span R (Set.pi Set.univ s) ↔
    ∀ i, ∀ x ∈ s i, Pi.single i x ∈ Submodule.span R (Set.pi Set.univ s) := by
  constructor
  · intro h i x hx
    rw [← h]
    exact Submodule.le_comap_single_pi (fun j => Submodule.span R (s j))
      (i := i) (Submodule.subset_span hx)
  · intro h
    apply le_antisymm
    · rw [← Submodule.iSup_map_single]
      exact iSup_le fun i => Submodule.map_le_iff_le_comap.mpr
        (Submodule.span_le.mpr fun x hx => h i x hx)
    · exact Submodule.span_le.mpr fun _ hx i hi => Submodule.subset_span (hx i hi)

/-- Zero in every factor lets us turn off all the other coordinates. -/
theorem piSpanOfZero (s : ∀ i, Set (M i)) (h : ∀ i, 0 ∈ s i) :
    Submodule.pi Set.univ (fun i => Submodule.span R (s i)) =
      Submodule.span R (Set.pi Set.univ s) := by
  classical
  apply (piSpanIff s).mpr
  intro i x hx
  apply Submodule.subset_span
  intro j _
  rcases eq_or_ne j i with rfl | hji
  · simpa using hx
  · simpa [Pi.single_eq_of_ne hji] using h j

end

/-- Two singleton factors give a diagonal, not the entire plane. -/
theorem piSpanCounterexample :
    Submodule.pi Set.univ (fun _ : Bool => Submodule.span ℚ ({1} : Set ℚ)) ≠
      Submodule.span ℚ (Set.pi Set.univ (fun _ : Bool => ({1} : Set ℚ))) := by
  intro heq
  have h := (piSpanIff (R := ℚ) (M := fun _ : Bool => ℚ)
    (fun _ => ({1} : Set ℚ))).mp heq true 1 rfl
  have diagonal (x : Bool → ℚ)
      (hx : x ∈ Submodule.span ℚ (Set.pi Set.univ (fun _ : Bool => ({1} : Set ℚ)))) :
      x true = x false := by
    induction hx using Submodule.span_induction with
    | mem y hy =>
      exact (show y true = 1 from hy true trivial).trans
        (show y false = 1 from hy false trivial).symm
    | zero => rfl
    | add _ _ _ _ ha hb => exact congrArg₂ (· + ·) ha hb
    | smul c _ _ ha => exact congrArg (c • ·) ha
  have bad := diagonal _ h
  simp at bad

end DiscoveryPilot
