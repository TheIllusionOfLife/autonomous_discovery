import Std

namespace DoubledProbe

abbrev Law := List (Nat × Nat)

def response (a : Law) (n : Nat) : Nat :=
  (a.map fun p => if p.1 ∣ n then p.2 else 0).sum

inductive Tree where
  | leaf (answer : Law)
  | ask (n : Nat) (child : Nat → Tree)

def Tree.path : Tree → Law → List Nat
  | .leaf _, _ => []
  | .ask n next, a => n :: (next (response a n)).path a

def Tree.guess : Tree → Law → Law
  | .leaf b, _ => b
  | .ask n next, a => (next (response a n)).guess a

open Tree

-- Frozen from the 58 Python transcripts. The integration test checks each path.
def panel : List Law := [
  [], [(33, 10)], [(35, 12)], [(39, 12)],
  [(42, 6)], [(43, 14)], [(45, 12)], [(51, 8)],
  [(56, 3)], [(60, 4)], [(62, 5)], [(63, 6)],
  [(63, 12)], [(65, 12)], [(73, 9)], [(85, 8)],
  [(89, 11)], [(91, 12)], [(93, 10)], [(105, 12)],
  [(117, 12)], [(127, 7)], [(127, 14)], [(129, 14)],
  [(151, 15)], [(195, 12)], [(217, 15)], [(255, 8)],
  [(273, 12)], [(315, 12)], [(341, 10)], [(381, 14)],
  [(455, 12)], [(511, 9)], [(585, 12)], [(819, 12)],
  [(1023, 10)], [(1057, 15)], [(1365, 12)], [(2047, 11)],
  [(4095, 12)], [(4681, 15)], [(5461, 14)], [(8191, 13)],
  [(16383, 14)], [(32767, 15)], [(51, 8), (63, 6)], [(51, 8), (127, 7)],
  [(62, 5), (124, 5)], [(63, 6), (73, 9)], [(63, 6), (85, 8)], [(63, 6), (126, 6)],
  [(63, 6), (127, 7)], [(63, 6), (255, 8)], [(63, 6), (511, 9)], [(85, 8), (127, 7)],
  [(127, 7), (254, 7)], [(127, 7), (255, 8)]]

private def branch0 : Tree := ask 8191 fun v =>
  if v = 0 then (leaf []) else
  (leaf [(8191, 13)])

private def branch1 : Tree := ask 511 fun v =>
  if v = 0 then branch0 else
  (leaf [(511, 9)])

private def branch2 : Tree := ask 89 fun v =>
  if v = 0 then (leaf [(2047, 11)]) else
  (leaf [(89, 11)])

private def branch3 : Tree := ask 2047 fun v =>
  if v = 0 then branch1 else
  branch2

private def branch4 : Tree := ask 4681 fun v =>
  if v = 0 then (leaf [(32767, 15)]) else
  (leaf [(4681, 15)])

private def branch5 : Tree := ask 151 fun v =>
  if v = 0 then (leaf [(1057, 15)]) else
  (leaf [(151, 15)])

private def branch6 : Tree := ask 1057 fun v =>
  if v = 0 then branch4 else
  branch5

private def branch7 : Tree := ask 32767 fun v =>
  if v = 0 then branch3 else
  branch6

private def branch8 : Tree := ask 85 fun v =>
  if v = 0 then (leaf [(255, 8)]) else
  (leaf [(85, 8)])

private def branch9 : Tree := ask 51 fun v =>
  if v = 0 then branch8 else
  (leaf [(51, 8)])

private def branch10 : Tree := ask 18615 fun v =>
  if v = 0 then branch7 else
  if v = 8 then branch9 else
  (leaf [(73, 9)])

private def branch11 : Tree := ask 124 fun v =>
  if v = 5 then (leaf [(62, 5)]) else
  (leaf [(62, 5), (124, 5)])

private def branch12 : Tree := ask 341 fun v =>
  if v = 0 then (leaf [(1023, 10)]) else
  (leaf [(341, 10)])

private def branch13 : Tree := ask 93 fun v =>
  if v = 0 then branch12 else
  (leaf [(93, 10)])

private def branch14 : Tree := ask 33 fun v =>
  if v = 0 then branch13 else
  (leaf [(33, 10)])

private def branch15 : Tree := ask 14322 fun v =>
  if v = 0 then branch10 else
  if v = 5 then branch11 else
  if v = 10 then branch14 else
  (leaf [(217, 15)])

private def branch16 : Tree := ask 255 fun v =>
  if v = 0 then (leaf [(127, 7)]) else
  (leaf [(127, 7), (255, 8)])

private def branch17 : Tree := ask 85 fun v =>
  if v = 0 then branch16 else
  (leaf [(85, 8), (127, 7)])

private def branch18 : Tree := ask 12954 fun v =>
  if v = 7 then branch17 else
  if v = 14 then (leaf [(127, 7), (254, 7)]) else
  (leaf [(51, 8), (127, 7)])

private def branch19 : Tree := ask 381 fun v =>
  if v = 0 then (leaf [(16383, 14)]) else
  (leaf [(381, 14)])

private def branch20 : Tree := ask 129 fun v =>
  if v = 0 then branch19 else
  (leaf [(129, 14)])

private def branch21 : Tree := ask 127 fun v =>
  if v = 0 then (leaf [(5461, 14)]) else
  (leaf [(127, 14)])

private def branch22 : Tree := ask 43 fun v =>
  if v = 0 then branch21 else
  (leaf [(43, 14)])

private def branch23 : Tree := ask 5461 fun v =>
  if v = 0 then branch20 else
  branch22

private def branch24 : Tree := ask 16383 fun v =>
  if v = 0 then branch15 else
  if v = 7 then branch18 else
  branch23

private def branch25 : Tree := ask 511 fun v =>
  if v = 0 then (leaf [(63, 6)]) else
  (leaf [(63, 6), (511, 9)])

private def branch26 : Tree := ask 9271 fun v =>
  if v = 0 then branch25 else
  if v = 7 then (leaf [(63, 6), (127, 7)]) else
  (leaf [(63, 6), (73, 9)])

private def branch27 : Tree := ask 85 fun v =>
  if v = 0 then (leaf [(63, 6), (255, 8)]) else
  (leaf [(63, 6), (85, 8)])

private def branch28 : Tree := ask 51 fun v =>
  if v = 0 then branch27 else
  (leaf [(51, 8), (63, 6)])

private def branch29 : Tree := ask 3570 fun v =>
  if v = 0 then branch26 else
  if v = 6 then (leaf [(42, 6)]) else
  branch28

private def branch30 : Tree := ask 1365 fun v =>
  if v = 0 then (leaf [(4095, 12)]) else
  (leaf [(1365, 12)])

private def branch31 : Tree := ask 455 fun v =>
  if v = 0 then branch30 else
  (leaf [(455, 12)])

private def branch32 : Tree := ask 195 fun v =>
  if v = 0 then (leaf [(585, 12)]) else
  (leaf [(195, 12)])

private def branch33 : Tree := ask 65 fun v =>
  if v = 0 then branch32 else
  (leaf [(65, 12)])

private def branch34 : Tree := ask 585 fun v =>
  if v = 0 then branch31 else
  branch33

private def branch35 : Tree := ask 45 fun v =>
  if v = 0 then (leaf [(315, 12)]) else
  (leaf [(45, 12)])

private def branch36 : Tree := ask 35 fun v =>
  if v = 0 then (leaf [(105, 12)]) else
  (leaf [(35, 12)])

private def branch37 : Tree := ask 105 fun v =>
  if v = 0 then branch35 else
  branch36

private def branch38 : Tree := ask 315 fun v =>
  if v = 0 then branch34 else
  branch37

private def branch39 : Tree := ask 117 fun v =>
  if v = 0 then (leaf [(819, 12)]) else
  (leaf [(117, 12)])

private def branch40 : Tree := ask 63 fun v =>
  if v = 0 then branch39 else
  (leaf [(63, 12)])

private def branch41 : Tree := ask 91 fun v =>
  if v = 0 then (leaf [(273, 12)]) else
  (leaf [(91, 12)])

private def branch42 : Tree := ask 39 fun v =>
  if v = 0 then branch41 else
  (leaf [(39, 12)])

private def branch43 : Tree := ask 273 fun v =>
  if v = 0 then branch40 else
  branch42

private def branch44 : Tree := ask 819 fun v =>
  if v = 0 then branch38 else
  if v = 6 then (leaf [(63, 6), (126, 6)]) else
  branch43

private def branch45 : Tree := ask 32760 fun v =>
  if v = 0 then branch24 else
  if v = 3 then (leaf [(56, 3)]) else
  if v = 4 then (leaf [(60, 4)]) else
  if v = 6 then branch29 else
  branch44

def tree := branch45

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
theorem upper : ∀ a ∈ panel, tree.guess a = a ∧ (tree.path a).length ≤ 8 ∧
    ∀ n ∈ tree.path a, 32 < n ∧ n ≤ 32767 := by decide

/-- Each of these singletons must be ruled out along the empty law's path. -/
def required : Law :=
  [(255,8),(511,9),(1023,10),(2047,11),(4095,12),(8191,13),(16383,14),(32767,15)]

private theorem probe (t : Tree) (p : Nat × Nat) (h : t.guess [] ≠ t.guess [p]) :
    ∃ n ∈ t.path [], p.1 ∣ n := by
  induction t with
  | leaf _ => exact (h rfl).elim
  | ask n next ih =>
    by_cases e : p.1 ∣ n
    · exact ⟨n, by simp [path], e⟩
    · have same : response [p] n = response [] n := by simp [response,e]
      simp only [Tree.guess, same] at h
      obtain ⟨m,hm,div⟩ := ih _ h
      exact ⟨m, List.mem_cons_of_mem _ hm, div⟩

/-- No allowed probe can be a multiple of two of the required periods. -/
private theorem pack (ps : Law) (qs : List Nat)
    (sep : ps.Pairwise fun p q => 32767 < Nat.lcm p.1 q.1)
    (hits : ∀ p ∈ ps, ∃ n ∈ qs, p.1 ∣ n)
    (bounds : ∀ n ∈ qs, 32 < n ∧ n ≤ 32767) : ps.length ≤ qs.length := by
  induction ps generalizing qs with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp sep
    obtain ⟨n,hn,dvd⟩ := hits p (by simp)
    obtain ⟨lo,hi⟩ := bounds n hn
    have smaller := ih (qs.erase n) tail (by
      intro q hq
      obtain ⟨m,hm,other⟩ := hits q (by simp [hq])
      have ne : m ≠ n := by
        intro e
        subst m
        have lt := head q hq
        have le := Nat.le_of_dvd (by omega : 0 < n) (Nat.lcm_dvd dvd other)
        omega
      exact ⟨m, (List.mem_erase_of_ne ne).mpr hm, other⟩)
      (fun m hm => bounds m (List.mem_of_mem_erase hm))
    rw [List.length_erase_of_mem hn] at smaller
    have pos := List.length_pos_of_mem hn
    simp only [List.length_cons]
    omega

set_option maxRecDepth 4096 in
theorem lower (t : Tree) (ok : ∀ a ∈ panel, t.guess a = a)
    (bounds : ∀ n ∈ t.path [], 32 < n ∧ n ≤ 32767) :
    8 ≤ (t.path []).length := by
  apply pack required _ (by decide) _ bounds
  intro p hp
  have single : ∀ q ∈ required, [q] ∈ panel := by decide
  apply probe t p
  rw [ok [] (by decide), ok [p] (single p hp)]
  simp

end DoubledProbe
