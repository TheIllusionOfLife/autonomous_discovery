"""Expand finite product experiments until their rank formulas admit Lean proofs."""

import json
import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.counterexample_filter.vector_span import examples
from autonomous_discovery.proof_engine.rank_synthesis import (
    Expression,
    Sample,
    Target,
    sample,
    select_feature,
    synthesize,
)

# Each row is a subset of the premises supplied by DiscoveryPilot.transferRankLaw.
_STEPS = ("clear cap loss", "clear loss", "clear cap", "")
_CONTEXT = """
namespace Synthesized
open DiscoveryPilot Module
variable (K : Type*) [Field K] {ι : Type*} [Fintype ι] {V : ι → Type*}
    [∀ i, AddCommGroup (V i)] [∀ i, Module K (V i)] [∀ i, FiniteDimensional K (V i)]
"""


@dataclass(frozen=True)
class Round:
    factors: int
    expression: Expression
    witness: Sample | None
    proof: str | None


def training_rows(count: int = 2) -> list[Sample]:
    return sorted({sample(r) for r in examples(2, 2, count)})


def _prove(target: Target, expr: Expression, project: Path) -> str | None:
    """Try arithmetic alone, each premise alone and finally both premises."""
    for clear in _STEPS:
        script = f"{clear}; omega" if clear else "omega"
        goal = (
            "import Std\nexample (a b r : Nat) (cap : r ≤ a) (loss : a-r = a-b-1) : "
            f"{target.value} = {expr.lean()} := by {script}\n"
        )
        result = subprocess.run(
            ["lean", "--stdin", "--json"], cwd=project, input=goal, capture_output=True, text=True
        )
        if result.returncode == 0:
            return script
        errors = [json.loads(line) for line in result.stdout.splitlines()]
        if not errors or not all(
            msg["data"].startswith("omega could not prove") for msg in errors
        ):
            raise RuntimeError(f"Lean tool failure: {result.stdout}{result.stderr}")
    return None


def refine(project: Path) -> dict[Target, list[Round]]:
    """Keep failed candidates and look for actual witnesses in larger products."""
    history: dict[Target, list[Round]] = {t: [] for t in Target}
    rows: set[Sample] = set()
    for count in (1, 2, 3):
        rows.update(training_rows(count))
        samples = sorted(rows)
        for target, steps in history.items():
            if steps and steps[-1].proof:
                continue
            witness = None
            if steps:
                previous = steps[-1].expression
                witness = next(
                    (r for r in samples if previous.evaluate(r) != target.value_at(r)), None
                )
                if witness is None:
                    continue
            expr = synthesize(samples, target).expression
            steps.append(Round(count, expr, witness, _prove(target, expr, project)))
        if all(steps[-1].proof for steps in history.values()):
            return history
    raise RuntimeError("Lean search exhausted without a proof for every target")


def _theorem(target: Target, expr: Expression, proof: str) -> str:
    equation = f"{target.value} = {expr.lean()}"
    return f"""
theorem generated{target.name} (s : ∀ i, Set (V i)) (hs : ∀ i, (s i).Nonempty) :
    let a := ∑ i, finrank K (Submodule.span K (s i))
    let b := ∑ i, finrank K (differences K (s i))
    let r := finrank K (Submodule.span K (Set.pi Set.univ s))
    {equation} := by
  apply transferRankLaw K s hs (fun a b r => {equation})
  intro a b r cap loss
  {proof}

#print axioms generated{target.name}
"""


def certify(laws: dict[Target, Expression], project: Path, output: Path) -> dict[Target, str]:
    """Reconstruct the proofs and publish only after checking the full dependency chain."""
    if not laws:
        raise ValueError("No candidate laws")
    proofs = {}
    source = (project / "DiscoveryPilot.lean").read_text() + _CONTEXT
    for target, expr in laws.items():
        proof = _prove(target, expr, project)
        if proof is None:
            raise RuntimeError(f"Lean rejected {target.name} = {expr.lean()}")
        proofs[target] = proof
        source += _theorem(target, expr, proof)
    source += "\nend Synthesized\n"
    names = [f"Synthesized.generated{t.name}" for t in laws]
    verify_source(source, names, project, output, "Ranks.lean")
    return proofs


def verify_source(
    source: str, names: list[str], project: Path, output: Path, filename: str
) -> None:
    """Check the actual theorem names and axioms before saving a certificate."""
    with TemporaryDirectory() as temp:
        candidate = Path(temp) / filename
        candidate.write_text(source)
        result = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", str(candidate)],
            cwd=project,
            capture_output=True,
            text=True,
        )
    if (
        result.returncode
        or "sorryAx" in result.stdout
        or not all(f"'{name}'" in result.stdout for name in names)
    ):
        raise RuntimeError(f"Lean certificate failed: {result.stdout}{result.stderr}")
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_text(source)


def main() -> None:
    config = ProjectConfig()
    selection = select_feature(
        chain(examples(2, 2, 1), examples(2, 2, 2), examples(3, 2, 2, max_size=3))
    )
    # The formal bridge interprets b as the sum of difference ranks only.
    if selection.survivors != ["difference_rank"]:
        raise RuntimeError(f"No unique supported feature: {selection.survivors}")
    history = refine(config.lean_project_dir)
    laws = {t: steps[-1].expression for t, steps in history.items()}
    rounds = {
        t.name: [
            {
                "factors": step.factors,
                "expr": step.expression.lean(),
                "witness": step.witness,
                "proof": step.proof,
            }
            for step in steps
        ]
        for t, steps in history.items()
    }
    checks = {}
    for p, width, count, cap in [(2, 3, 2, None), (3, 1, 4, None), (5, 2, 2, 2)]:
        tested = 0
        for row in examples(p, width, count, max_size=cap):
            observed = sample(row)
            for target, expr in laws.items():
                if expr.evaluate(observed) != target.value_at(observed):
                    raise RuntimeError(f"{target.name} disagrees with {row}")
            tested += 1
        checks[f"p={p},width={width},count={count},cap={cap}"] = tested
    report = {"selection": asdict(selection), "rounds": rounds, "held_out": checks}
    result = json.dumps(report, indent=2) + "\n"
    print(result, flush=True)
    digest = sha256(result.encode()).hexdigest()[:16]
    output = config.data_processed_dir / "rank_laws" / digest
    certify(laws, config.lean_project_dir, output)
    (output / "history.json").write_text(result)
    print(output / "Ranks.lean")


if __name__ == "__main__":
    main()
