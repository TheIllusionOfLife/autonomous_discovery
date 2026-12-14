"""Check the pilot against the local Mathlib snapshot."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.conjecture_generator.models import ConjectureCandidate
from autonomous_discovery.lean_bridge.runner import LeanRunner
from autonomous_discovery.proof_engine.simple_engine import SimpleProofEngine
from autonomous_discovery.verifier.lean_verifier import LeanVerifier

pytestmark = pytest.mark.integration


@pytest.fixture
def project() -> Path:
    project = ProjectConfig().lean_project_dir
    if not (project / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean").exists():
        pytest.skip("Requires a built Mathlib snapshot")
    return project


def test_pilot_certificates(tmp_path: Path, project: Path) -> None:
    certificate = project / "DiscoveryPilot.lean"
    checks = tmp_path / "Check.lean"
    names = [
        "rankCounterexample",
        "rankWithSurjection",
        "fieldDichotomy",
        "piSpanIff",
        "piSpanOfZero",
        "piSpanCounterexample",
        "scalarPiSpanIff",
        "vectorPiSpanIff",
        "productRankLoss",
        "pairSpanUniversal",
        "universalIntegerPair",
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


def test_archived_statement_probe(tmp_path: Path, project: Path) -> None:
    """Replay only the reviewed headers, never arbitrary new model output."""
    archive = (
        ProjectConfig().project_root
        / "results/experiments/2026-02-13_initial-validation/phase2_ollama/phase2_attempts.jsonl"
    ).read_bytes()
    digest = "c97fe2b5772c36e62215afac8fb41ccf12ee9bc2b357da95c4b06ada5ae7091d"
    if hashlib.sha256(archive).hexdigest() != digest:
        pytest.fail("Review the changed archive before executing any Lean input")
    headers = dict.fromkeys(json.loads(line)["statement"] for line in archive.splitlines())
    assert len(headers) == 14
    lines = ["import Mathlib"]
    owners: dict[int, str] = {}
    for header in headers:
        name = header.split()[1]
        for line in (header + " := by skip").splitlines():
            lines.append(line)
            owners[len(lines)] = name
    probe = tmp_path / "Probe.lean"
    probe.write_text("\n".join(lines) + "\n")
    result = subprocess.run(
        ["lake", "env", "lean", "--json", str(probe)],
        cwd=project,
        text=True,
        capture_output=True,
    )
    # 'skip' deliberately leaves the proof open, so only additional errors count.
    assert result.returncode == 1, result.stderr
    seen, rejected = set(), set()
    for line in result.stdout.splitlines():
        msg = json.loads(line)
        if msg["severity"] != "error":
            continue
        name = owners[msg["pos"]["line"]]
        seen.add(name)
        if not msg["data"].startswith("unsolved goals"):
            rejected.add(name)
            print(name, msg["data"].splitlines()[0])
    assert seen == set(owners.values())
    assert seen - rejected == {"Ring.ofIsUnitOrEqZero"}


def test_fourth_attempt_solves_archived_field_goal(project: Path) -> None:
    candidate = ConjectureCandidate(
        gap_missing_decl="Ring.ofIsUnitOrEqZero",
        lean_statement="theorem Ring.ofIsUnitOrEqZero {α} [Field α] (a : α) : IsUnit a ∨ a = 0",
        rationale="Replay the only well-typed archived header.",
        model_id="gpt-oss:20b",
        temperature=0.0,
    )
    attempts = SimpleProofEngine().build_attempts(candidate, max_attempts=4)
    assert len(attempts) == 4
    verifier = LeanVerifier(runner=LeanRunner(project_dir=project), require_sandbox=False)
    result = verifier.verify(attempts[3].statement, attempts[3].proof_script)
    assert result.success, result.stderr


def test_synthesized_certificates(project: Path, tmp_path: Path) -> None:
    from autonomous_discovery.proof_engine.rank_synthesis import Sample, Target, synthesize
    from autonomous_discovery.rank_experiment import certify, training_rows

    rows = training_rows()
    laws = {target: synthesize(rows, target).expression for target in Target}
    proofs = certify(laws, project, tmp_path)
    assert set(proofs) == set(Target)
    certificate = (tmp_path / "Ranks.lean").read_text()
    assert "sorry" not in certificate
    assert "first\n" not in certificate
    # One zero sample admits a spurious conjecture. Lean must reject it.
    spurious = synthesize([Sample(0, 0, 0)], Target.RANK).expression
    bad = tmp_path / "bad"
    with pytest.raises(RuntimeError, match="Lean"):
        certify({Target.RANK: spurious}, project, bad)
    assert not (bad / "Ranks.lean").exists()


def test_lean_rejection_expands_the_experiment() -> None:
    from autonomous_discovery.proof_engine.rank_synthesis import Target
    from autonomous_discovery.rank_experiment import refine

    rounds = refine(ProjectConfig().lean_project_dir)
    for target in Target:
        history = rounds[target]
        assert len(history) >= 2
        assert history[0].proof is None
        assert history[-1].proof is not None
        assert history[0].expression != history[-1].expression
        assert history[1].witness is not None


def test_generated_feature_and_lifted_rank(project: Path, tmp_path: Path) -> None:
    from autonomous_discovery.active_experiment import certify_active
    from autonomous_discovery.proof_engine.active_features import candidates, fit, transfer

    models = fit(candidates(2))
    rank = models[(1, -1)]
    lifted = transfer((1, -1))
    certify_active((1, -1), rank, lifted, project, tmp_path)
    certificate = (tmp_path / "Active.lean").read_text()
    for name in ("pairSpanClass", "liftedProduct", "activeRank", "activeLift"):
        assert f"#print axioms DiscoveryPilot.{name}" in certificate
    assert "sorry" not in certificate
    bad = tmp_path / "bad"
    # The sum has exactly the same training predictions over F2.
    with pytest.raises(RuntimeError, match="Lean"):
        certify_active((1, 1), rank, lifted, project, bad)
    assert not (bad / "Active.lean").exists()


def test_blind_ring_certificate(project: Path, tmp_path: Path) -> None:
    source = (project / "BlindRing.lean").read_text()
    names = ["BlindRing.card_words", "BlindRing.periodCriterion"]
    checks = tmp_path / "CheckBlind.lean"
    checks.write_text(source + "".join(f"\n#print axioms {n}\n" for n in names))
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sorryAx" not in result.stdout
    assert all(f"'{name}'" in result.stdout for name in names)


def test_periodic_scoring_bound(project: Path, tmp_path: Path) -> None:
    """The score claims all-length equality after only a finite prefix."""
    source = (project / "PeriodicScore.lean").read_text()
    checks = tmp_path / "CheckPeriods.lean"
    name = "PeriodicScore.prefixSuffices"
    checks.write_text(source + f"\n#print axioms {name}\n")
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=project,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sorryAx" not in result.stdout and f"'{name}'" in result.stdout


def test_active_probe_bounds(tmp_path: Path) -> None:
    """Check both sharp bounds and tie the Lean upper certificates to Python."""
    from autonomous_discovery.proof_engine.refutation import ALL, PANEL, extend, fixed, pulse, run

    root = ProjectConfig().lean_project_dir
    names = ["adaptiveUpper", "adaptiveLower", "fixedUpper", "fixedLower"]
    names += ["hiddenUntilPeriod", "extendedUpper"]
    source = (root / "ActiveProbe.lean").read_text()
    checks = tmp_path / "CheckProbes.lean"
    with checks.open("w") as f:
        f.write(source + "\nopen ActiveProbe\n")
        for name in names:
            f.write(f"#print axioms ActiveProbe.{name}\n")
        f.write(f"example : panel = {list(PANEL)} := by decide\n")
        f.write(f"example : fixed = {list(fixed(10))} := by decide\n")
        for i in ALL:
            path = [n for n, _ in run((), lambda n: pulse(i, n), "adaptive", 5).trace]
            f.write(f"example : tree.path {PANEL[i]} = {path} := by decide\n")
        for d, w in (*PANEL, (8191, 13)):

            def observe(n: int) -> int:
                return w if d and n % d == 0 else 0

            actual = extend(run((), observe, "adaptive", 5), (8191, 13), observe)
            path = [n for n, _ in actual.trace]
            f.write(f"example : extended.path {(d, w)} = {path} := by decide\n")
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(checks)],
        cwd=root,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sorryAx" not in result.stdout
    assert all(f"'ActiveProbe.{n}'" in result.stdout for n in names)
