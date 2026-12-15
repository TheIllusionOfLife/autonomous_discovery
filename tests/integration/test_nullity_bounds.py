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
