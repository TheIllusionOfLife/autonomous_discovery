"""Check the pilot against the local Mathlib snapshot."""

import subprocess
from pathlib import Path

import pytest

from autonomous_discovery.config import ProjectConfig


@pytest.mark.integration
def test_pilot_certificates(tmp_path: Path) -> None:
    project = ProjectConfig().lean_project_dir
    if not (project / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean").exists():
        pytest.skip("Requires a built Mathlib snapshot")
    certificate = project / "DiscoveryPilot.lean"
    checks = tmp_path / "Check.lean"
    names = [
        "rankCounterexample",
        "rankWithSurjection",
        "fieldDichotomy",
        "piSpanIff",
        "piSpanOfZero",
        "piSpanCounterexample",
    ]
    checks.write_text(
        certificate.read_text() + "".join(f"\n#print axioms DiscoveryPilot.{n}\n" for n in names)
    )
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for name in names:
        assert f"'DiscoveryPilot.{name}'" in result.stdout
    assert "sorryAx" not in result.stdout
