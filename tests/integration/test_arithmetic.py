"""Verify identifiability of the three selected features with the Lean kernel."""

import subprocess

import pytest

from autonomous_discovery.config import ProjectConfig


@pytest.mark.integration
def test_arithmetic_recovery(tmp_path) -> None:
    root = ProjectConfig().lean_project_dir
    names = ["hitRecovery", "floorRecovery", "shiftRecovery", "cumulativeStep", "shortPrefix"]
    path = tmp_path / "CheckArithmetic.lean"
    path.write_text(
        (root / "ArithmeticRecovery.lean").read_text()
        + "".join(f"\n#print axioms ArithmeticRecovery.{name}\n" for name in names)
    )
    run = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "sorryAx" not in run.stdout
    assert all(f"'ArithmeticRecovery.{name}'" in run.stdout for name in names)
