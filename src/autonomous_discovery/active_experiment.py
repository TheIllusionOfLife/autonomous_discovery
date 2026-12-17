"""Certify actively chosen pair expressions and their transferred rank laws."""

import json
from dataclasses import asdict
from hashlib import sha256
from math import prod
from pathlib import Path
from random import Random
from statistics import median

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.active_features import (
    Form,
    candidates,
    design,
    fit,
    generated_design,
    panel,
    plan,
    query,
    run,
    transfer,
)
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
        for name in (
            "pairSpanClass",
            "pairSpanUniversal",
            "universalIntegerPair",
            "liftedProduct",
            "activeFeature",
            "activeRank",
            "activeLift",
        )
    ]
    source += "".join(f"#print axioms {name}\n" for name in names)
    verify_source(source, names, project, output, "Active.lean")


def evaluate(
    form: Form, rank: Expression, lifted: Expression, panels: list[tuple[int, int, int, int]]
) -> list[dict[str, int]]:
    """Score both frozen laws against independently row-reduced product matrices."""
    scores = []
    for p, width, count, cap in panels:
        tested = rank_errors = lift_errors = 0
        for probe in panel(p, width, count, cap):
            inputs = probe.inputs(form)
            rank_errors += rank.evaluate(inputs) != query(probe)
            lift_errors += lifted.evaluate(inputs) != query(probe, lifted=True)
            tested += 1
        scores.append(
            dict(
                p=p,
                width=width,
                count=count,
                cap=cap,
                tested=tested,
                rank_errors=rank_errors,
                lift_errors=lift_errors,
            )
        )
    return scores


def main() -> None:
    config = ProjectConfig()
    forms = candidates(30)
    models = fit(forms)
    pool = design()
    generated = generated_design(models)
    planned = plan(models, generated)
    if planned != plan(models, pool):
        raise RuntimeError("Coefficient-derived and reference panels disagree")
    limited = run(models, design((2, 3, 5)))
    greedy = run(models, pool)
    ordered = run(models, pool, active=False)
    if len(planned.path.remaining) != 1:
        raise RuntimeError(f"Unresolved: {planned.path.remaining}")
    (winner,) = planned.path.remaining
    filtered = run(models, pool, active=False, skip_unanimous=True)
    random_costs = []
    filtered_costs = []
    for seed in range(100):
        shuffled = Random(seed).sample(pool, len(pool))
        baseline = run(models, shuffled, active=False)
        reduced = run(models, shuffled, active=False, skip_unanimous=True)
        if baseline.remaining != [winner] or reduced.remaining != [winner]:
            raise RuntimeError("Random order changed the identified feature")
        random_costs.append(len(baseline.steps))
        filtered_costs.append(len(reduced.steps))
    if any(r.remaining != [winner] for r in (greedy, ordered, filtered)):
        raise RuntimeError("Designs disagree")
    rank = models[winner]
    lifted = transfer(winner)
    rival = max(f for f in limited.remaining if f != winner)
    scores = evaluate(
        winner,
        rank,
        lifted,
        [
            (3, 3, 2, 2),
            (5, 1, 5, 2),
            (37, 1, 2, 2),
        ],
    )
    if any(row["rank_errors"] or row["lift_errors"] for row in scores):
        raise RuntimeError(f"Validation failed: {scores}")
    # Post-evaluation stress test: hide a second candidate in every original field.
    alias = (prod({q.p for q in pool}) - 1, 1)
    challenge = fit([winner, alias])
    fixed = plan(challenge, pool)
    expanded = plan(challenge, generated_design(challenge))
    if len(fixed.path.remaining) != 2 or expanded.path.remaining != [winner]:
        raise RuntimeError("Expected a hidden alias resolved by a new field")
    report = {
        "leaf_budget": 30,
        "generated": len(forms),
        "binary_survivors": len(models),
        "binary_laws": sorted({expr.lean() for expr in models.values()}),
        "reference_probes": len(pool),
        "generated_fields": sorted({q.p for q in generated}),
        "generated_probes": len(generated),
        "post_eval_stress": {"fixed": asdict(fixed), "expanded": asdict(expanded)},
        "limited": asdict(limited),
        "planned": asdict(planned),
        "greedy": asdict(greedy),
        "ordered_queries": len(ordered.steps),
        "shuffle_seeds_0_to_99": random_costs,
        "shuffle_median": median(random_costs),
        "skip_unanimous": {
            "ordered_queries": len(filtered.steps),
            "shuffle_seeds_0_to_99": filtered_costs,
            "shuffle_median": median(filtered_costs),
        },
        "winner": winner,
        "rank": rank.lean(),
        "lift": lifted.lean(),
        "held_out": scores,
        "rival": rival,
        "rival_control": evaluate(rival, models[rival], lifted, [(37, 1, 2, 1)]),
    }
    result = json.dumps(report, indent=2) + "\n"
    digest = sha256(result.encode()).hexdigest()[:16]
    output = config.data_processed_dir / "active_features" / digest
    certify_active(winner, rank, lifted, config.lean_project_dir, output)
    (output / "history.json").write_text(result)
    print(output)
    print(
        f"{len(forms)} forms -> {len(models)} binary fits -> {len(limited.remaining)} "
        f"on 2,3,5 -> {winner} on full panel"
    )
    print(f"Rank {rank.lean()}, lift {lifted.lean()}")
    print(f"Out-of-budget alias {alias} resolved at p={expanded.path.steps[0].probe.p}")
    print(
        f"Ordered {len(ordered.steps)}, median shuffled {median(random_costs)}, "
        f"greedy {len(greedy.steps)}, planned {len(planned.path.steps)} "
        f"(minimax depth {planned.depth})"
    )
    print(
        f"Skip unanimous: ordered {len(filtered.steps)}, median shuffled {median(filtered_costs)}"
    )
    print(f"{sum(row['tested'] for row in scores)} products, both laws exact. Lean passed.")


if __name__ == "__main__":
    main()
