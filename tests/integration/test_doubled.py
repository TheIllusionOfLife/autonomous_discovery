"""Check the eight-query certificate against every generated adaptive path."""

import subprocess
from pathlib import Path

import pytest

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.doubled_trial import BUDGET, SOURCE, library
from autonomous_discovery.proof_engine.active_arithmetic import design, search


@pytest.mark.integration
def test_sharp_bounds(tmp_path: Path) -> None:
    panel = design(library(SOURCE))
    root = ProjectConfig().lean_project_dir
    source = (root / "DoubledProbe.lean").read_text()
    checks = tmp_path / "CheckDoubled.lean"
    with checks.open("w") as f:
        f.write(source + "\nopen DoubledProbe\n")
        f.write("#print axioms DoubledProbe.lower\n#print axioms DoubledProbe.upper\n")
        f.write(f"example : panel = {list(map(list, panel.laws))} := by decide\n")
        for law in panel.laws:
            result = search(
                panel, lambda n: sum(w for d, w in law if n % d == 0), "active", BUDGET
            )
            assert result.law == law and result.remaining == 1
            path = [n for n, _ in result.trace]
            f.write(f"example : tree.path {list(law)} = {path} := by decide\n")
    check = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert "sorryAx" not in check.stdout
    for name in ["lower", "upper"]:
        assert f"'DoubledProbe.{name}'" in check.stdout
