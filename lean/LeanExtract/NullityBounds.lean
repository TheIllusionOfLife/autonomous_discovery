import Std

namespace NullityBounds

def M (k : Nat) := 2^k - 1

private theorem positive {k : Nat} (h : 0 < k) : 0 < M k := by
  have p := Nat.pow_lt_pow_right (by decide : 1 < 2) h
  simp only [Nat.pow_zero] at p
  unfold M
  omega

private theorem split {k l : Nat} (h : k < l) :
    M l = 2^(l-k) * M k + M (l-k) := by
  have p := Nat.pow_pos (by decide : 0 < 2) (n := l-k)
  have q := Nat.mul_le_mul_left (2^(l-k)) (Nat.pow_pos (by decide : 0 < 2) (n := k))
  unfold M
  rw [Nat.mul_sub, Nat.mul_one, ← Nat.pow_add, Nat.sub_add_cancel (Nat.le_of_lt h)] at *
  omega

/-- A positive index below 2^b cannot hit two distinct upper-half orders. -/
theorem disjoint {b k l n : Nat} (half : b < 2*k) (kl : k < l) (lb : l ≤ b)
    (pos : 0 < n) (small : n < 2^b) (dk : M k ∣ n) (dl : M l ∣ n) : False := by
  obtain ⟨a,rfl⟩ := dl
  have ap : 0 < a := Nat.pos_of_mul_pos_left pos
  have p : 2^(l-1) ≤ M l := by
    have e : 2^l = 2^(l-1)*2 := by
      have : l = (l-1)+1 := by omega
      exact show 2^l = 2^(l-1)*2 from (congrArg (fun x => 2^x) this).trans (Nat.pow_succ _ _)
    unfold M
    have := Nat.pow_pos (by decide : 0 < 2) (n := l-1)
    omega
  have ae : a < 2^(b-l+1) := by
    apply Nat.lt_of_mul_lt_mul_left (a := 2^(l-1))
    rw [← Nat.pow_add, show l-1+(b-l+1) = b by omega]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right a p) small
  have lim : 2^(l-k)*a < 2^k := by
    have lt := Nat.mul_lt_mul_of_pos_left ae (Nat.pow_pos (by decide : 0 < 2) (n := l-k))
    rw [← Nat.pow_add] at lt
    exact Nat.lt_of_lt_of_le lt (Nat.pow_le_pow_right (by decide) (by omega))
  rw [split kl, Nat.add_mul] at dk
  have div : M k ∣ 2^(l-k)*M k*a := Nat.dvd_mul_right_of_dvd (Nat.dvd_mul_left _ _) _
  have d := (Nat.dvd_add_iff_right div).mpr dk
  have hp := Nat.mul_pos (positive (by omega : 0 < l-k)) ap
  have le := Nat.le_of_dvd hp d
  unfold M at le hp
  rw [Nat.sub_mul, Nat.one_mul] at le hp
  omega

private theorem pack {α : Type} (ps : List α) (qs : List Nat) (hit : α → Nat → Prop)
    (sep : ps.Pairwise fun x y => ∀ n ∈ qs, hit x n → hit y n → False)
    (cover : ∀ x ∈ ps, ∃ n ∈ qs, hit x n) : ps.length ≤ qs.length := by
  induction ps generalizing qs with
  | nil => simp
  | cons x ps ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp sep
    obtain ⟨n,hn,hx⟩ := cover x (by simp)
    have le := ih (qs.erase n)
      (tail.imp (fun h m hm => h m (List.mem_of_mem_erase hm))) (by
        intro y hy
        obtain ⟨m,hm,hitm⟩ := cover y (by simp [hy])
        have ne : m ≠ n := by
          intro e
          subst m
          exact head y hy n hn hx hitm
        exact ⟨m, (List.mem_erase_of_ne ne).mpr hm, hitm⟩)
    have pos := List.length_pos_of_mem hn
    rw [List.length_erase_of_mem hn] at le
    simp only [List.length_cons]
    omega

inductive Tree where
  | leaf (id : Nat)
  | ask (n : Nat) (next : Nat → Tree)

def Tree.guess : Tree → (Nat → Nat) → Nat
  | .leaf id, _ => id
  | .ask n next, f => (next (f n)).guess f

def Tree.zeros : Tree → List Nat
  | .leaf _ => []
  | .ask n next => n :: (next 0).zeros

def pulse (k n : Nat) := if M k ∣ n then k else 0

private theorem needs (t : Tree) (k : Nat)
    (ok : t.guess (fun _ => 0) ≠ t.guess (pulse k)) : ∃ n ∈ t.zeros, M k ∣ n := by
  induction t with
  | leaf _ => exact (ok rfl).elim
  | ask n next ih =>
    by_cases e : M k ∣ n
    · exact ⟨n,by simp [Tree.zeros],e⟩
    · have z : pulse k n = 0 := by simp [pulse,e]
      simp only [Tree.guess,z] at ok
      obtain ⟨m,h,d⟩ := ih _ ok
      exact ⟨m,List.mem_cons_of_mem _ h,d⟩

/-- Includes no assumption on how the tree chooses its next probe. -/
theorem adaptiveLower (m : Nat) (t : Tree)
    (ok : ∀ k, m < 2*k → k ≤ m → t.guess (fun _ => 0) ≠ t.guess (pulse k))
    (bounds : ∀ n ∈ t.zeros, 0 < n ∧ n < 2^m) : (m+1)/2 ≤ t.zeros.length := by
  let ks := List.range' (m/2+1) ((m+1)/2)
  have inside (k : Nat) (h : k ∈ ks) : m < 2*k ∧ k ≤ m := by
    obtain ⟨i,hi,rfl⟩ := List.mem_range'.mp h
    omega
  have ordered : ks.Pairwise (fun i j => i < j) := List.pairwise_lt_range'
  have sep : ks.Pairwise (fun k l => ∀ n ∈ t.zeros, M k ∣ n → M l ∣ n → False) := by
    apply ordered.imp_of_mem
    intro k l hk hl lt n hn
    exact disjoint (inside k hk).1 lt (inside l hl).2 (bounds n hn).1 (bounds n hn).2
  have le := pack ks t.zeros (fun k n => M k ∣ n) sep
    (fun k h => needs t k (ok k (inside k h).1 (inside k h).2))
  simpa [ks] using le

abbrev Witness := Nat × Nat

def separates (x : Witness) (n : Nat) := M x.1 ∣ n*x.2 ∧ ¬ M x.1 ∣ n

/-- A fixed schedule must pay once per witness. At equal degrees, coprimality
prevents sharing. Across degrees, enlarge the index by both multipliers. -/
theorem fixedLower (m r : Nat) (ps : List Witness) (qs : List Nat)
    (valid : ∀ x ∈ ps, m+2*r < 2*x.1 ∧ x.1 ≤ m ∧ 0 < x.2 ∧ x.2 ≤ 2^r)
    (cop : ps.Pairwise fun x y => x.1 = y.1 → Nat.gcd x.2 y.2 = 1)
    (bounds : ∀ n ∈ qs, 0 < n ∧ n < 2^m)
    (hits : ∀ x ∈ ps, ∃ n ∈ qs, separates x n) :
    ps.length ≤ qs.length := by
  apply pack ps qs separates _ hits
  apply cop.imp_of_mem
  intro x y hx hy rel n hn sx sy
  by_cases same : x.1 = y.1
  · have d := Nat.dvd_gcd sx.1 (show M x.1 ∣ n*y.2 by rw [same]; exact sy.1)
    rw [Nat.gcd_mul_left, rel same, Nat.mul_one] at d
    exact sx.2 d
  obtain ⟨ax,bx,cx,dx⟩ := valid x hx
  obtain ⟨ay,by',cy,dy⟩ := valid y hy
  obtain ⟨npos,lt⟩ := bounds n hn
  have pos := Nat.mul_pos (Nat.mul_pos npos cx) cy
  have small : n*x.2*y.2 < 2^(m+2*r) := by
    rw [show m+2*r = m+r+r by omega, Nat.pow_add, Nat.pow_add]
    exact Nat.mul_lt_mul_of_lt_of_le
      (Nat.mul_lt_mul_of_lt_of_le lt dx (Nat.pow_pos (by decide))) dy (Nat.pow_pos (by decide))
  have u := Nat.dvd_mul_right_of_dvd sx.1 y.2
  have v := Nat.dvd_mul_right_of_dvd sy.1 x.2
  rw [Nat.mul_right_comm] at v
  rcases Nat.lt_or_gt_of_ne same with h|h
  · exact disjoint ax h (by omega) pos small u v
  · exact disjoint ay h (by omega) pos small v u

end NullityBounds
