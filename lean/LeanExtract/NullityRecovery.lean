import Std

namespace NullityRecovery

abbrev Weights := Nat → Nat

def indices (m : Nat) := List.range' 1 (2^m - 1)

def total (m : Nat) (w : Weights) := ((indices m).map w).sum

def response (m : Nat) (w : Weights) (q : Nat) :=
  total m (fun d => if d ∣ q then w d else 0)

/-- Conditions on a divisor sum. An odd order costs at least its degree.
Each noninitial layer needs a positive predecessor. -/
structure Model (m : Nat) (w : Weights) : Prop where
  budget : total m w ≤ m
  parent : ∀ b, 0 < w (2*b) → 0 < w b
  order : ∀ d ∈ indices m, d % 2 = 1 → 0 < w d →
    ∃ k, 0 < k ∧ k ≤ w d ∧ d ∣ 2^k - 1

/-- The rank is an elimination order on the proposed positive terms.
A proper divisor e is cleared either directly or via a missing ancestor b.
The clearing measurement can be any multiple of b with only earlier terms. -/
abbrev Eliminates (m : Nat) (w : Weights) (qs : List Nat) (rank : Nat → Nat) :=
  ∀ d ∈ indices m, 0 < w d →
    ∀ e ∈ indices m, e ∣ d → e ≠ d →
    ∃ b ∈ indices m, (b = e ∨ (w b = 0 ∧ ∃ j ∈ List.range (m+1), e = 2^j * b)) ∧
      ∃ q ∈ qs, b ∣ q ∧ ∀ u ∈ indices m, u ∣ q → 0 < w u → rank u < rank d

structure Certificate (m : Nat) (w : Weights) (qs : List Nat) : Prop where
  measured : ∀ d ∈ indices m, 0 < w d → d ∈ qs
  peel : ∃ rank, Eliminates m w qs rank
  cover : ∀ k, 0 < k → k + total m w ≤ m → ∃ q ∈ qs, 2^k - 1 ∣ q
  double : total m w < m → ∀ d ∈ indices m, 0 < w d → 2*d ∈ indices m → 2*d ∈ qs

private theorem gap (xs : List Nat) (a b : Weights)
    (le : ∀ i ∈ xs, a i ≤ b i) {d : Nat} (hd : d ∈ xs) :
    (xs.map a).sum + b d ≤ (xs.map b).sum + a d := by
  have mono (ys : List Nat) (h : ∀ i ∈ ys, a i ≤ b i) :
      (ys.map a).sum ≤ (ys.map b).sum := by
    induction ys with
    | nil => simp
    | cons x ys ih =>
      simp only [List.map_cons, List.sum_cons]
      exact Nat.add_le_add (h x (by simp)) (ih fun i hi => h i (by simp [hi]))
  induction xs with
  | nil => simp at hd
  | cons x xs ih =>
    have tail : ∀ i ∈ xs, a i ≤ b i := fun i hi => le i (by simp [hi])
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hd with eq | mem
    · subst x
      have := mono xs tail
      omega
    · have := ih tail mem
      have := le x (by simp)
      omega

/-- In an agreeing row every strict excess forces a deficit elsewhere. -/
private theorem balance {m q d : Nat} {a b : Weights}
    (eq : response m a q = response m b q)
    (hd : d ∈ indices m) (div : d ∣ q) (lt : a d < b d) :
    ∃ e ∈ indices m, e ∣ q ∧ b e < a e := by
  apply Classical.byContradiction
  intro no
  have h := gap (indices m) (fun i => if i ∣ q then a i else 0)
    (fun i => if i ∣ q then b i else 0) (by
      intro i hi
      by_cases hit : i ∣ q
      · simp only [if_pos hit]
        exact Nat.le_of_not_lt fun bad => no ⟨i, hi, hit, bad⟩
      · simp [hit]) hd
  simp only [if_pos div] at h
  unfold response total at eq
  omega

private theorem ancestor {m : Nat} {w : Weights} (h : Model m w) (b j : Nat)
    (pos : 0 < w (2^j*b)) : 0 < w b := by
  induction j with
  | zero => simpa using pos
  | succ j ih =>
    rw [Nat.pow_succ', Nat.mul_assoc] at pos
    exact ih (h.parent _ pos)

variable {m : Nat} {a w : Weights} {qs : List Nat}

private theorem dominated (h : Model m a) (c : Certificate m w qs)
    (agree : ∀ q ∈ qs, response m a q = response m w q) :
    ∀ d ∈ indices m, w d ≤ a d := by
  obtain ⟨rank, peel⟩ := c.peel
  suffices ∀ r, ∀ d ∈ indices m, rank d = r → w d ≤ a d from fun d hd => this _ d hd rfl
  intro r
  induction r using Nat.strongRecOn with
  | ind r ih =>
    intro d hd rd
    apply Nat.le_of_not_lt
    intro deficit
    have pd : 0 < w d := by omega
    obtain ⟨e, he, de, excess⟩ :=
      balance (agree d (c.measured d hd pd)) hd (Nat.dvd_refl _) deficit
    have ne : e ≠ d := by intro eq; subst e; omega
    obtain ⟨b, hb, path, q, hq, db, early⟩ := peel d hd pd e he de ne
    have more : w b < a b := by
      rcases path with eq | ⟨zero,j,_,eq⟩
      · exact eq.symm ▸ excess
      · rw [zero]
        apply ancestor h b j
        rw [← eq]
        omega
    obtain ⟨u, hu, du, loss⟩ := balance (agree q hq).symm hb db more
    have lt := early u hu du (by omega)
    exact Nat.not_le_of_gt loss (ih (rank u) (by omega) u hu rfl)

theorem uniqueWeights (h : Model m a) (c : Certificate m w qs)
    (agree : ∀ q ∈ qs, response m a q = response m w q) :
    ∀ d ∈ indices m, a d = w d := by
  have le := dominated h c agree
  have clear (d : Nat) (hd : d ∈ indices m) (more : w d < a d)
      (q : Nat) (hq : q ∈ qs) (div : d ∣ q) : False := by
    obtain ⟨e,he,_,bad⟩ := balance (agree q hq).symm hd div more
    exact Nat.not_le_of_gt bad (le e he)
  intro d
  induction d using Nat.strongRecOn with
  | ind d ih =>
    intro hd
    apply Nat.le_antisymm _ (le d hd)
    apply Nat.le_of_not_lt
    intro more
    have zero : w d = 0 := by
      exact Nat.eq_zero_of_not_pos fun p => clear d hd more d (c.measured d hd p) (Nat.dvd_refl _)
    have charge : total m w + a d ≤ total m a + w d := gap _ _ _ le hd
    have budget := h.budget
    by_cases odd : d % 2 = 1
    · obtain ⟨k,hk,cost,dvd⟩ := h.order d hd odd (by omega)
      obtain ⟨q,hq,hit⟩ := c.cover k hk (by omega)
      exact clear d hd more q hq (Nat.dvd_trans dvd hit)
    · have mem := hd
      simp only [indices, List.mem_range'] at mem
      have half : d/2 ∈ indices m := by
        simp only [indices, List.mem_range']
        exact ⟨d/2 - 1, by omega, by omega⟩
      have eq : 2*(d/2) = d := by omega
      have pos : 0 < w (d/2) := by
        rw [← ih _ (by omega) half]
        apply h.parent
        rw [eq]
        omega
      have hit := c.double (by omega) _ half pos (eq.symm ▸ hd)
      rw [eq] at hit
      exact clear d hd more d hit (Nat.dvd_refl _)

/-- Agreement on the certificate determines the response at every length,
even outside the measurement range. -/
theorem recover (h : Model m a) (c : Certificate m w qs)
    (agree : ∀ q ∈ qs, response m a q = response m w q) :
    ∀ n, response m a n = response m w n := by
  intro n
  unfold response total
  congr 1
  apply List.map_congr_left
  intro d hd
  rw [uniqueWeights h c agree d hd]

/-- Replay a concrete transcript using only finite, decidable obligations. -/
theorem replay {ys : List Nat} (h : Model m a) (seen : qs.map (response m a) = ys)
    (rank : Nat → Nat)
    (matchesData : qs.map (response m w) = ys)
    (measured : ∀ d ∈ indices m, 0 < w d → d ∈ qs)
    (peel : Eliminates m w qs rank)
    (cover : ∀ k ∈ List.range (m+1), 0 < k → k + total m w ≤ m → ∃ q ∈ qs, 2^k - 1 ∣ q)
    (double : total m w < m → ∀ d ∈ indices m, 0 < w d → 2*d ∈ indices m → 2*d ∈ qs) :
    ∀ n, response m a n = response m w n := by
  apply recover h ⟨measured, ⟨rank, peel⟩, ?_, double⟩
  · exact List.map_inj_left.mp (seen.trans matchesData.symm)
  · intro k pos cost
    exact cover k (List.mem_range.mpr (by omega)) pos cost

/-- Covering a degree by a multiple covers its entire odd-order group. -/
private theorem mersenneDvd {k i : Nat} (h : k ∣ i) : 2^k - 1 ∣ 2^i - 1 := by
  obtain ⟨t,rfl⟩ := h
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Nat.mul_succ, Nat.pow_add]
    have split : 2^(k*t)*2^k - 1 = 2^(k*t)*(2^k - 1) + (2^(k*t) - 1) := by
      have pos := Nat.pow_pos (by decide : 0 < 2) (n := k*t)
      have le := Nat.mul_le_mul_left (2^(k*t)) (Nat.pow_pos (by decide : 0 < 2) (n := k))
      rw [Nat.mul_sub, Nat.mul_one]
      omega
    rw [split]
    exact Nat.dvd_add (Nat.dvd_mul_left _ _) ih

/-- No restriction on the scoring function. A scan may be discharged by
an exhausted multiple, and only degrees affordable at termination matter. -/
theorem scheduleRecovery {scans : List Nat} (h : Model m a)
    (measured : ∀ d ∈ indices m, 0 < w d → d ∈ qs)
    (peel : ∃ rank, Eliminates m w qs rank)
    (double : total m w < m → ∀ d ∈ indices m, 0 < w d → 2*d ∈ indices m → 2*d ∈ qs)
    (halt : ∀ k, 0 < k → k ≤ m - total m w → ∃ i ∈ scans, k ∣ i)
    (paid : ∀ i ∈ scans, ∃ q ∈ qs, 2^i - 1 ∣ q)
    (agree : ∀ q ∈ qs, response m a q = response m w q) :
    ∀ n, response m a n = response m w n := by
  apply recover h ⟨measured, peel, ?_, double⟩ agree
  intro k pos cost
  obtain ⟨i,hi,d⟩ := halt k pos (by omega)
  obtain ⟨q,hq,multiple⟩ := paid i hi
  exact ⟨q,hq,Nat.dvd_trans (mersenneDvd d) multiple⟩

end NullityRecovery
