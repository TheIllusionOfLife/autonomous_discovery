from autonomous_discovery.lean_bridge.runner import LeanResult
from autonomous_discovery.verifier.lean_verifier import LeanVerifier


class FakeRunner:
    def __init__(self, *, available: bool, result: LeanResult) -> None:
        self.available = available
        self.result = result
        self.commands: list[list[str]] = []

    def check_lean_available(self) -> bool:
        return self.available

    def run_command(
        self, cmd: list[str], *, timeout: int | None = None, cwd: str | None = None
    ) -> LeanResult:
        self.commands.append(cmd)
        return self.result


def test_lean_verifier_returns_unavailable_result_when_lean_missing() -> None:
    verifier = LeanVerifier(
        runner=FakeRunner(available=False, result=LeanResult("", "", 0, False)),
        require_sandbox=False,
    )

    result = verifier.verify("theorem T : True", "by\n  trivial")

    assert result.success is False
    assert "not available" in result.stderr.lower()


def test_lean_verifier_executes_runner_and_maps_success() -> None:
    runner = FakeRunner(available=True, result=LeanResult("", "", 0, False))
    verifier = LeanVerifier(runner=runner, require_sandbox=False)

    result = verifier.verify("theorem T : True", "by\n  trivial")

    assert result.success is True
    assert runner.commands
    assert runner.commands[0][:3] == ["lake", "env", "lean"]


def test_lean_verifier_propagates_failure_status_from_runner() -> None:
    runner = FakeRunner(available=True, result=LeanResult("", "error", 1, False))
    verifier = LeanVerifier(runner=runner, require_sandbox=False)

    result = verifier.verify("theorem T : True", "by\n  trivial")

    assert result.success is False
    assert "error" in result.stderr


def test_lean_verifier_runtime_status_trusted_mode_ignores_sandbox() -> None:
    verifier = LeanVerifier(
        runner=FakeRunner(available=True, result=LeanResult("", "", 0, False)),
        require_sandbox=False,
        sandbox_command_prefix=("definitely-not-installed-sandbox",),
    )

    status = verifier.runtime_status()

    assert status["lean_available"] is True
    assert status["sandbox_available"] is False
    assert status["runtime_ready"] is True


def test_lean_verifier_runtime_status_empty_sandbox_prefix_is_unavailable() -> None:
    verifier = LeanVerifier(
        runner=FakeRunner(available=True, result=LeanResult("", "", 0, False)),
        require_sandbox=True,
        sandbox_command_prefix=("",),
    )

    status = verifier.runtime_status()

    assert status["sandbox_available"] is False
    assert status["runtime_ready"] is False


def test_failed_proof_keeps_lean_stdout_alongside_lake_stderr() -> None:
    runner = FakeRunner(
        available=True,
        result=LeanResult("Candidate.lean:3:2: error: type mismatch", "lake warning", 1, False),
    )
    result = LeanVerifier(runner=runner, require_sandbox=False).verify(
        "theorem T : False", "by\n  trivial"
    )
    assert not result.success
    assert "type mismatch" in result.stderr
    assert "lake warning" in result.stderr
