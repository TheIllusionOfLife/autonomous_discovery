"""Check the degree-independent packing theorem without Mathlib or trusted evaluation."""

import subprocess
from pathlib import Path

import pytest

from autonomous_discovery.config import ProjectConfig


@pytest.mark.integration
def test_mersenne_packing(tmp_path: Path) -> None:
    project = ProjectConfig().lean_project_dir
    source = (project / "NullityBounds.lean").read_text()
    names = ["disjoint", "adaptiveLower", "fixedLower"]
    checks = tmp_path / "CheckNullity.lean"
    checks.write_text(source + "".join(f"\n#print axioms NullityBounds.{n}\n" for n in names))
    run = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "sorryAx" not in run.stdout
    assert all(f"'NullityBounds.{name}'" in run.stdout for name in names)


@pytest.mark.integration
def test_transcript_uniqueness(tmp_path: Path) -> None:
    project = ProjectConfig().lean_project_dir
    proof = (project / "NullityRecovery.lean").read_text()
    checks = tmp_path / "CheckRecovery.lean"
    checks.write_text(
        proof
        + """
open NullityRecovery
example (m : Nat) (actual predicted : Nat → Nat) (qs : List Nat)
    (model : Model m actual) (cert : Certificate m predicted qs)
    (agree : ∀ q ∈ qs, response m actual q = response m predicted q) :
    ∀ n, response m actual n = response m predicted n :=
  recover model cert agree
#print axioms NullityRecovery.recover
"""
    )
    run = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        capture_output=True,
        text=True,
    )
    output = run.stdout + run.stderr
    assert run.returncode == 0, output
    assert "'NullityRecovery.recover'" in output
    assert "sorryAx" not in output and "native_decide" not in output


@pytest.mark.integration
def test_lean_replays_python_eliminations(tmp_path: Path) -> None:
    """Lean checks the actual finite witnesses, then concludes for arbitrary lengths."""
    from autonomous_discovery.proof_engine.nullity_certificate import certify
    from autonomous_discovery.proof_engine.nullity_search import discover, nullity

    project = ProjectConfig().lean_project_dir
    proof = (project / "NullityRecovery.lean").read_text()
    cases = []
    for m, f in [(3, 1), (3, 7), (4, 19), (5, 21), (5, 27)]:
        answers = {}

        def observe(n):
            answers[n] = nullity(f, n)
            return answers[n]

        result = discover(m, observe, prune=True)
        order = certify(m, result.terms, answers)
        weights = "".join(f"if d = {d} then {w} else " for d, w in result.terms)
        cases.append(f"""
namespace Example{f}
def w : Weights := fun {"d" if weights else "_"} => {weights}0
def qs : List Nat := {list(answers)}
def ys : List Nat := {list(answers.values())}
theorem found (a : Weights) (h : Model {m} a) (seen : qs.map (response {m} a) = ys) :
    ∀ n, response {m} a n = response {m} w n := by
  apply replay h seen (fun d => List.idxOf d {list(order)})
  all_goals decide
#print axioms found
end Example{f}
""")
    checks = tmp_path / "Replay.lean"
    checks.write_text(proof + "\nopen NullityRecovery\n" + "".join(cases))
    run = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        capture_output=True,
        text=True,
    )
    output = run.stdout + run.stderr
    assert run.returncode == 0, output
    assert output.count(".found'") == len(cases)
    assert "sorryAx" not in output and "native_decide" not in output


@pytest.mark.integration
def test_selected_policy_can_emit_checked_all_length_proofs(tmp_path: Path) -> None:
    from autonomous_discovery.probe_trial import prove_small

    evidence = prove_small([0, 1, 1, 2, 0, 2, 0, 0], tmp_path)
    assert evidence["checked"] == 32
    source = (tmp_path / evidence["source"]).read_text()
    assert source.count("theorem found") == 32
    assert "∀ n, response 5 a n" in source
    assert "native_decide" not in source and "sorry" not in source
    with pytest.raises(ValueError):
        prove_small(["#eval"] * 8, tmp_path)
