"""Certify actively chosen pair expressions and their transferred rank laws."""

from pathlib import Path

from autonomous_discovery.proof_engine.active_features import Form
from autonomous_discovery.proof_engine.rank_synthesis import Expression
from autonomous_discovery.rank_experiment import verify_source


def certify_active(
    form: Form, rank: Expression, lifted: Expression, project: Path, output: Path
) -> None:
    """Put the measured coefficients in both theorem statements, including the lift."""
    u, v = form
    if type(u) is not int or type(v) is not int:
        raise ValueError("Expected integer coefficients")
    feature = f"pairSpan K ({u} : K) ({v} : K)"
    source = (
        (project / "DiscoveryPilot.lean").read_text()
        + f"""
namespace DiscoveryPilot
open Module
variable (K : Type*) [Field K] {{ι : Type*}} [Fintype ι] {{V : ι → Type*}}
    [∀ i, AddCommGroup (V i)] [∀ i, Module K (V i)]

theorem activeFeature {{W : Type*}} [AddCommGroup W] [Module K W] (t : Set W) :
    {feature} t = differences K t := by
  rw [pairSpanClass]
  norm_num

private theorem activeTotal (s : ∀ i, Set (V i)) :
    (∑ i, finrank K ({feature} (s i))) = ∑ i, finrank K (differences K (s i)) := by
  apply Finset.sum_congr rfl
  intro i _
  rw [activeFeature]

variable [∀ i, FiniteDimensional K (V i)]

theorem activeRank (s : ∀ i, Set (V i)) (hs : ∀ i, (s i).Nonempty) :
    let a := ∑ i, finrank K (Submodule.span K (s i))
    let b := ∑ i, finrank K ({feature} (s i))
    finrank K (Submodule.span K (Set.pi Set.univ s)) = {rank.lean()} := by
  dsimp only
  rw [activeTotal K s]
  apply transferRankLaw K s hs (fun a b r => r = {rank.lean()})
  intro a b r cap loss
  omega

theorem activeLift (s : ∀ i, Set (V i)) (hs : ∀ i, (s i).Nonempty) :
    let b := ∑ i, finrank K ({feature} (s i))
    finrank K (Submodule.span K ((fun x => ((1 : K), x)) '' Set.pi Set.univ s)) =
      {lifted.lean()} := by
  dsimp only
  rw [activeTotal K s, liftedProduct K s hs]
  omega

end DiscoveryPilot
"""
    )
    names = [
        f"DiscoveryPilot.{name}"
        for name in ("pairSpanClass", "liftedProduct", "activeFeature", "activeRank", "activeLift")
    ]
    source += "".join(f"#print axioms {name}\n" for name in names)
    verify_source(source, names, project, output, "Active.lean")
