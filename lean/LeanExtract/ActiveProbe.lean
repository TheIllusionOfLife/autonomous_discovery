import Std

namespace ActiveProbe

abbrev Law := Nat × Nat

def panel : List Law := [(0,0), (511,9), (341,10), (1023,10), (2047,11),
    (273,12), (315,12), (455,12), (585,12), (819,12), (1365,12), (4095,12)]

/-- Response after subtracting the common prefix model. -/
def pulse (a : Law) (n : Nat) : Nat := if a.1 ∣ n then a.2 else 0

inductive Tree where
  | leaf (answer : Law)
  | ask (n : Nat) (child : Nat → Tree)

def Tree.path : Tree → Law → List Nat
  | .leaf _, _ => []
  | .ask n next, a => n :: (next (pulse a n)).path a

def Tree.guess : Tree → Law → Law
  | .leaf b, _ => b
  | .ask n next, a => (next (pulse a n)).guess a

open Tree

def split (n : Nat) (yes no : Tree) := ask n fun v => if v = 0 then no else yes

private def plan (fallback : Tree) : Tree :=
  split 4095
    (split 819 (split 273 (leaf (273,12)) (leaf (819,12)))
      (split 1365 (split 455 (leaf (455,12)) (leaf (1365,12)))
        (split 315 (leaf (315,12)) (split 585 (leaf (585,12)) (leaf (4095,12))))))
    (split 1023 (split 341 (leaf (341,10)) (leaf (1023,10)))
      (split 511 (leaf (511,9)) (split 2047 (leaf (2047,11)) fallback)))

def tree : Tree := plan (leaf (0,0))

def extended : Tree := plan (split 8191 (leaf (8191,13)) (leaf (0,0)))

theorem extendedUpper : ∀ a ∈ (8191,13) :: panel, extended.guess a = a ∧
    (extended.path a).length ≤ 5 ∧
    ∀ n ∈ extended.path a, 256 < n ∧ n ≤ 8191 := by decide

def fixed := [315, 341, 455, 511, 585, 819, 1023, 1365, 2047, 4095]

theorem adaptiveUpper : ∀ a ∈ panel, tree.guess a = a ∧ (tree.path a).length ≤ 5 ∧
    ∀ n ∈ tree.path a, 256 < n ∧ n ≤ 4095 := by decide

set_option maxRecDepth 4096 in
theorem fixedUpper : fixed.length = 10 ∧ (∀ n ∈ fixed, 256 < n ∧ n ≤ 4095) ∧
    ∀ a ∈ panel, ∀ b ∈ panel, a ≠ b → ∃ n ∈ fixed, pulse a n ≠ pulse b n := by decide

private theorem distinguishes (t : Tree) (a b : Law) (h : t.guess a ≠ t.guess b) :
    ∃ n ∈ t.path a, pulse a n ≠ pulse b n := by
  induction t with
  | leaf x => exact (h rfl).elim
  | ask n next ih =>
    by_cases e : pulse a n = pulse b n
    · simp only [guess, ← e] at h
      obtain ⟨m,hm,ne⟩ := ih _ h
      exact ⟨m, List.mem_cons_of_mem _ hm, ne⟩
    · exact ⟨n, by simp [path], e⟩

/-- No adaptive strategy can tell the two laws apart without reaching the period. -/
theorem hiddenUntilPeriod (t : Tree) (d w : Nat)
    (short : ∀ n ∈ t.path (0,0), 0 < n ∧ n < d) :
    t.guess (0,0) = t.guess (d,w) := by
  apply Classical.byContradiction
  intro diff
  obtain ⟨n,hn,ne⟩ := distinguishes t _ _ diff
  obtain ⟨pos,lt⟩ := short n hn
  have h : ¬ d ∣ n := fun hd => Nat.not_le_of_lt lt (Nat.le_of_dvd pos hd)
  simp [pulse, h] at ne

abbrev Pair := Law × Law

private def apart (p q : Pair) : Prop :=
  (q.2.1 = p.1.1 ∧ q.1.2 = q.2.2) ∨
  4095 ≤ Nat.lcm p.1.1 q.1.1 ∧
  (pulse p.1 4095 = pulse p.2 4095 ∨ pulse q.1 4095 = pulse q.2 4095)

private instance (p q : Pair) : Decidable (apart p q) := by unfold apart; infer_instance

/-- Each pair needs a probe divisible by its smaller period. Two such
requirements cannot share a probe below the limit, or at the endpoint. -/
private theorem packing (ps : List Pair) (qs : List Nat)
    (div : ∀ p ∈ ps, p.1.1 ∣ p.2.1) (sep : ps.Pairwise apart)
    (bounds : ∀ n ∈ qs, 256 < n ∧ n ≤ 4095)
    (hits : ∀ p ∈ ps, ∃ n ∈ qs, pulse p.1 n ≠ pulse p.2 n) :
    ps.length ≤ qs.length := by
  have needed (p : Pair) (hp : p.1.1 ∣ p.2.1) (n : Nat)
      (hne : pulse p.1 n ≠ pulse p.2 n) : p.1.1 ∣ n := by
    apply Classical.byContradiction
    intro h
    have hb : ¬ p.2.1 ∣ n := fun e => h (Nat.dvd_trans hp e)
    simp [pulse, h, hb] at hne
  induction ps generalizing qs with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp sep
    obtain ⟨n,hn,diff⟩ := hits p (by simp)
    have cut := needed p (div p (by simp)) n diff
    have smaller := ih (qs.erase n) (fun q hq => div q (by simp [hq])) tail
      (fun m hm => bounds m (List.mem_of_mem_erase hm)) (by
        intro q hq
        obtain ⟨m,hm,other⟩ := hits q (by simp [hq])
        have ne : m ≠ n := by
          intro e
          subst m
          obtain ⟨lo,hi⟩ := bounds n hn
          have cut' := needed q (div q (by simp [hq])) n other
          rcases head q hq with ⟨eq,wt⟩ | ⟨size,last⟩
          · exact other (by simp [pulse, eq, cut, cut', wt])
          have le := Nat.le_of_dvd (by omega : 0 < n)
            (Nat.lcm_dvd cut cut')
          have endpoint : n = 4095 := by omega
          subst n
          exact last.elim diff other
        exact ⟨m, (List.mem_erase_of_ne ne).mpr hm, other⟩)
    have pos := List.length_pos_of_mem hn
    rw [List.length_erase_of_mem hn] at smaller
    simp only [List.length_cons]
    omega

private def hard : List Pair := [(315,12), (585,12), (819,12), (1365,12), (4095,12)].map
  fun a => (a, if a.1 = 4095 then (0,0) else (4095,12))

private def allPairs : List Pair := hard ++ [((511,9),(0,0)), ((2047,11),(0,0)),
  ((1023,10),(0,0)), ((341,10),(1023,10)), ((455,12),(1365,12))]

theorem adaptiveLower (t : Tree) (ok : ∀ a ∈ panel, t.guess a = a)
    (bound : ∀ n ∈ t.path (4095,12), 256 < n ∧ n ≤ 4095) :
    5 ≤ (t.path (4095,12)).length := by
  apply packing hard _ (by decide) (by decide) bound
  intro p hp
  have spec : ∀ q ∈ hard, q.1 ∈ panel ∧ q.2 ∈ panel ∧ q.1 ≠ q.2 ∧
      (q.1 = (4095,12) ∨ q.2 = (4095,12)) := by decide
  obtain ⟨ha,hb,ne,h⟩ := spec p hp
  have diff : t.guess p.1 ≠ t.guess p.2 := by rw [ok _ ha, ok _ hb]; exact ne
  rcases h with h|h
  · rw [← h]
    exact distinguishes t _ _ diff
  · rw [← h]
    obtain ⟨n,hn,d⟩ := distinguishes t _ _ (Ne.symm diff)
    exact ⟨n,hn,Ne.symm d⟩

theorem fixedLower (qs : List Nat) (bound : ∀ n ∈ qs, 256 < n ∧ n ≤ 4095)
    (ok : ∀ a ∈ panel, ∀ b ∈ panel, a ≠ b → ∃ n ∈ qs, pulse a n ≠ pulse b n) :
    10 ≤ qs.length := by
  apply packing allPairs _ (by decide) (by decide) bound
  intro p hp
  have spec : ∀ q ∈ allPairs, q.1 ∈ panel ∧ q.2 ∈ panel ∧ q.1 ≠ q.2 := by decide
  obtain ⟨ha,hb,ne⟩ := spec p hp
  exact ok _ ha _ hb ne

end ActiveProbe
