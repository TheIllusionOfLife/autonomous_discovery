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

section Scalar
variable {K ι : Type*} [Field K] [Finite ι]

/-- Over a field the sole obstruction is two coordinates fixed at nonzero values. -/
theorem scalarPiSpanIff (s : ι → Set K) (hs : ∀ i, (s i).Nonempty) :
    Submodule.pi Set.univ (fun i => Submodule.span K (s i)) =
        Submodule.span K (Set.pi Set.univ s) ↔
    ∀ i j, ∀ a b : K, s i = {a} → a ≠ 0 → s j = {b} → b ≠ 0 → i = j := by
  classical
  let P := Submodule.span K (Set.pi Set.univ s)
  rw [piSpanIff]
  constructor
  · intro h i j a b hi ha hj hb
    by_contra hij
    have relation (v : ι → K) (hv : v ∈ P) : v i * b = v j * a := by
      induction hv using Submodule.span_induction with
      | mem v hv =>
        have hi' := hv i trivial
        have hj' := hv j trivial
        rw [hi, Set.mem_singleton_iff] at hi'
        rw [hj, Set.mem_singleton_iff] at hj'
        rw [hi', hj', mul_comm]
      | zero => simp
      | add _ _ _ _ hx hy => simp only [Pi.add_apply, add_mul, hx, hy]
      | smul c _ _ hx => simp only [Pi.smul_apply, smul_eq_mul, mul_assoc, hx]
    have bad := relation _ (h i a (by simp [hi]))
    simp [Pi.single_eq_of_ne (Ne.symm hij), ha, hb] at bad
  · intro unique
    choose v hv using hs
    have base : v ∈ P := Submodule.subset_span (fun i _ => hv i)
    -- Changing just one coordinate gives an axis vector by subtraction.
    have obstruction (i : ι) (x : K) (hx : x ∈ s i) (bad : Pi.single i x ∉ P) :
        s i = {x} ∧ x ≠ 0 := by
      constructor
      · refine Set.eq_singleton_iff_unique_mem.mpr ⟨hx, ?_⟩
        intro y hy
        by_contra hne
        have upd (z : K) (hz : z ∈ s i) : Function.update v i z ∈ P := by
          apply Submodule.subset_span
          intro j _
          by_cases h : j = i
          · subst j; simpa using hz
          · simpa [Function.update_of_ne h] using hv j
        have diff := P.sub_mem (upd y hy) (upd x hx)
        apply bad
        have eq : Pi.single i x =
            (x / (y - x)) • (Function.update v i y - Function.update v i x) := by
          ext j
          by_cases h : j = i
          · subst j; simp [div_mul_cancel₀ _ (sub_ne_zero.mpr hne)]
          · simp [Pi.single_eq_of_ne h, Function.update_of_ne h]
        rw [eq]
        exact P.smul_mem _ diff
      · rintro rfl
        exact bad (by simp)
    intro i x hx
    by_contra bad
    obtain ⟨hi, hn⟩ := obstruction i x hx bad
    have hvi : v i = x := by simpa [hi] using hv i
    letI := Fintype.ofFinite ι
    have rest : (∑ j ∈ Finset.univ.erase i, Pi.single j (v j)) ∈ P := by
      apply P.sum_mem
      intro j hj
      by_contra missing
      obtain ⟨hj', hn'⟩ := obstruction j (v j) (hv j) missing
      exact (Finset.mem_erase.mp hj).1 (unique j i _ _ hj' hn' hi hn)
    have total : (∑ j ∈ Finset.univ.erase i, Pi.single j (v j)) + Pi.single i (v i) = v :=
      (Finset.sum_erase_add _ (fun j => Pi.single j (v j)) (Finset.mem_univ i)).trans
        (Finset.univ_sum_single v)
    rw [hvi, add_comm] at total
    apply bad
    rw [eq_sub_iff_add_eq.mpr total]
    exact P.sub_mem base rest

end Scalar

section Vector
variable {K ι : Type*} [Field K] [Finite ι] {V : ι → Type*}
    [∀ i, AddCommGroup (V i)] [∀ i, Module K (V i)]

/-- At most one factor can contribute a direction not generated by its differences. -/
theorem vectorPiSpanIff (s : ∀ i, Set (V i)) (hs : ∀ i, (s i).Nonempty) :
    let D := fun i => Submodule.span K (Set.image2 (· - ·) (s i) (s i))
    Submodule.pi Set.univ (fun i => Submodule.span K (s i)) =
        Submodule.span K (Set.pi Set.univ s) ↔
    ∀ i j, (∃ x ∈ s i, x ∉ D i) → (∃ y ∈ s j, y ∉ D j) → i = j := by
  classical
  intro D
  let P := Submodule.span K (Set.pi Set.univ s)
  rw [piSpanIff]
  constructor
  · intro h i j hi hj
    obtain ⟨x, hx, hnx⟩ := hi
    obtain ⟨y, hy, hny⟩ := hj
    by_contra hij
    -- All coordinates in a linear combination share the sum of its coefficients.
    have shared (v : ∀ k, V k) (hv : v ∈ P) :
        ∃ c : K, ∀ k, ∀ z ∈ s k, v k - c • z ∈ D k := by
      induction hv using Submodule.span_induction with
      | mem w hw =>
        refine ⟨1, fun k z hz => ?_⟩
        rw [one_smul]
        exact Submodule.subset_span ⟨_, hw k trivial, _, hz, rfl⟩
      | zero => exact ⟨0, by simp⟩
      | add a b _ _ ha hb =>
        obtain ⟨c, hc⟩ := ha
        obtain ⟨d, hd⟩ := hb
        refine ⟨c + d, fun k z hz => ?_⟩
        rw [Pi.add_apply, add_smul, add_sub_add_comm]
        exact (D k).add_mem (hc k z hz) (hd k z hz)
      | smul r _ _ ha =>
        obtain ⟨c, hc⟩ := ha
        refine ⟨r * c, fun k z hz => ?_⟩
        rw [Pi.smul_apply, mul_smul, ← smul_sub]
        exact (D k).smul_mem r (hc k z hz)
    obtain ⟨c, hc⟩ := shared _ (h i x hx)
    have right := hc j y hy
    rw [Pi.single_eq_of_ne (Ne.symm hij), zero_sub, Submodule.neg_mem_iff] at right
    by_cases hc0 : c = 0
    · exact hnx (by simpa [hc0] using hc i x hx)
    · exact hny (((D j).smul_mem_iff hc0).mp right)
  · intro unique
    choose v hv using hs
    have base : v ∈ P := Submodule.subset_span (fun k _ => hv k)
    have axis (i : ι) : D i ≤ P.comap (LinearMap.single K V i) := by
      apply Submodule.span_le.mpr
      rintro _ ⟨a, ha, b, hb, rfl⟩
      have shifted (z : V i) (hz : z ∈ s i) : Pi.single i (z - v i) ∈ P := by
        have update : Function.update v i z ∈ P := by
          apply Submodule.subset_span
          intro j _
          by_cases h : j = i
          · subst j; simpa using hz
          · simpa [Function.update_of_ne h] using hv j
        have eq : Pi.single i (z - v i) = Function.update v i z - v := by
          ext j
          by_cases h : j = i
          · subst j; simp
          · simp [Pi.single_eq_of_ne h, Function.update_of_ne h]
        rw [eq]
        exact P.sub_mem update base
      change LinearMap.single K V i (a - b) ∈ P
      rw [← sub_sub_sub_cancel_right a b (v i), map_sub]
      exact P.sub_mem (shifted a ha) (shifted b hb)
    intro i x hx
    by_cases isolated : x ∈ D i
    · exact axis i isolated
    letI := Fintype.ofFinite ι
    have rest : (∑ j ∈ Finset.univ.erase i, Pi.single j (v j)) ∈ P := by
      apply P.sum_mem
      intro j hj
      apply axis j
      by_contra missing
      exact (Finset.mem_erase.mp hj).1 (unique j i ⟨_, hv j, missing⟩ ⟨_, hx, isolated⟩)
    have total : (∑ j ∈ Finset.univ.erase i, Pi.single j (v j)) + Pi.single i (v i) = v :=
      (Finset.sum_erase_add _ (fun j => Pi.single j (v j)) (Finset.mem_univ i)).trans
        (Finset.univ_sum_single v)
    have single : Pi.single i (v i) ∈ P := by
      rw [add_comm] at total
      rw [eq_sub_iff_add_eq.mpr total]
      exact P.sub_mem base rest
    have diff : x - v i ∈ D i := Submodule.subset_span ⟨_, hx, _, hv i, rfl⟩
    have lift := axis i diff
    rw [Submodule.mem_comap, map_sub] at lift
    exact (P.sub_mem_iff_left single).mp lift

end Vector

end DiscoveryPilot
