import Std

namespace ArithmeticRecovery

abbrev Kernel := Nat → Nat → Nat

def hit (n d : Nat) := if n % d = 0 then 1 else 0

def floors (n d : Nat) := n / d

def mix (f : Kernel) (a : Nat → Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | m+1, n => mix f a m n + a (m+1) * f n (m+1)

def Triangular (f : Kernel) : Prop :=
  (∀ n d, 0 < n → n < d → f n d = 0) ∧ (∀ n, 0 < n → f n n = 1)

private theorem hitTri : Triangular hit := by
  constructor
  · intro n d pos lt
    simp [hit, Nat.mod_eq_of_lt lt, Nat.ne_of_gt pos]
  · intro n _
    simp [hit]

private theorem floorTri : Triangular floors :=
  ⟨fun _ _ _ lt => Nat.div_eq_of_lt lt, fun _ pos => Nat.div_self pos⟩

private theorem trim {f : Kernel} (h : Triangular f) (a : Nat → Nat)
    {m n : Nat} (pos : 0 < n) (le : n ≤ m) :
    mix f a m n = mix f a n n := by
  induction m with
  | zero => omega
  | succ k ih =>
    by_cases e : n = k+1
    · rw [e]
    · simp [mix, h.1 n (k+1) pos (by omega), ih (by omega)]

private theorem equalSum {f : Kernel} {a b : Nat → Nat} {m : Nat}
    (agree : ∀ d, 0 < d → d ≤ m → a d = b d) (n : Nat) :
    mix f a m n = mix f b m n := by
  induction m with
  | zero => rfl
  | succ k ih =>
    rw [mix, mix, agree (k+1) (by omega) (by omega), ih (fun d p l => agree d p (by omega))]

private theorem recover {f : Kernel} (h : Triangular f) {m : Nat} {a b : Nat → Nat}
    (obs : ∀ n, 0 < n → n ≤ m → mix f a m n = mix f b m n) :
    ∀ n, 0 < n → n ≤ m → a n = b n := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro p l
    have eq := obs n p l
    rw [trim h a p l, trim h b p l] at eq
    cases n with
    | zero => omega
    | succ k =>
      have prev : ∀ d, 0 < d → d ≤ k → a d = b d :=
        fun d pd ld => ih d (by omega) pd (by omega)
      simpa only [mix, equalSum prev, h.2 (k+1) p, Nat.mul_one, Nat.add_left_cancel_iff] using eq

theorem hitRecovery {m : Nat} {a b : Nat → Nat}
    (obs : ∀ n, 0 < n → n ≤ m → mix hit a m n = mix hit b m n) :
    ∀ n, 0 < n → n ≤ m → a n = b n := recover hitTri obs

theorem floorRecovery {m : Nat} {a b : Nat → Nat}
    (obs : ∀ n, 0 < n → n ≤ m → mix floors a m n = mix floors b m n) :
    ∀ n, 0 < n → n ≤ m → a n = b n := recover floorTri obs

/-- The first shifted observation misses index one. Index 17 isolates that coefficient. -/
theorem shiftRecovery {a b : Nat → Nat}
    (obs : ∀ n, 0 < n → n ≤ 16 → mix hit a 16 (n+1) = mix hit b 16 (n+1)) :
    ∀ n, 0 < n → n ≤ 16 → a n = b n := by
  apply hitRecovery
  intro n p l
  by_cases e : n = 1
  · have eq : a 1 = b 1 := by
      simpa [mix, hit] using obs 16 (by decide) (by decide)
    rw [trim hitTri a p l, trim hitTri b p l, e]
    simp [mix,eq]
  · simpa [Nat.sub_add_cancel p] using obs (n-1) (by omega) (by omega)

theorem cumulativeStep (a : Nat → Nat) (m n : Nat) :
    mix floors a m (n+1) = mix floors a m n + mix hit a m (n+1) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    rw [mix, mix, mix, ih]
    simp only [floors, hit, Nat.succ_div, Nat.dvd_iff_mod_eq_zero, Nat.mul_add]
    omega

/-- Even nonnegative integer weights can agree for m-1 samples. -/
theorem shortPrefix {f : Kernel} (h : Triangular f) (m : Nat) :
    ∃ a b, (∀ n, 0 < n → n ≤ m → mix f a (m+1) n = mix f b (m+1) n) ∧
      mix f a (m+1) (m+1) ≠ mix f b (m+1) (m+1) := by
  let a := fun (_ : Nat) => 0
  let b := fun i => if i = m+1 then 1 else 0
  have prev : ∀ d, 0 < d → d ≤ m → a d = b d := by
    intro d _ le
    simp [a, b, show d ≠ m+1 by omega]
  refine ⟨a,b,?_,?_⟩
  · intro n p l
    rw [mix,mix,equalSum prev,h.1 n (m+1) p (by omega)]
    simp
  · rw [mix,mix,equalSum prev,h.2 (m+1) (by omega)]
    simp [a,b]

end ArithmeticRecovery
