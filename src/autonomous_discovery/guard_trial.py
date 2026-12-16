"""Synthesize dyadic omission predicates on the first frozen #25 schedule."""

import subprocess
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, nullity
from autonomous_discovery.proof_engine.probe_guard import Guard, State
from autonomous_discovery.proof_engine.probe_policy import Policy

POLICY = Policy.parse([2, 3, 1, 4, -1, 3, 0, 1])
type Rows = list[tuple[State, int]]


def training() -> Rows:
    rows = []
    for m in range(5, 10):
        for f in range(1, 2 ** (m + 1), 2):
            discover(m, lambda q: nullity(f, q), policy=POLICY, prune=True, trace=rows)
    return rows


@cache
def _examples() -> tuple[State, ...]:
    return tuple(
        State(r, p, k, last, w)
        for r in range(1, 11)
        for k in range(1, r + 1)
        for p in range(r - k + 1)
        for w in range(k, 11)
        for last in range(w, 11)
    )


def fit(source: str, rows: Rows) -> dict:
    """The finite screen is cheap feedback. Only Lean can pass the general gate."""
    try:
        guard = Guard.parse(source)
    except ValueError:
        return dict(rejected="syntax")
    saved = 0
    for state, answer in rows:
        if guard(state):
            if answer:
                return dict(rejected="observed", witness=dict(**state._asdict(), next=answer))
            saved += 1
    for state in _examples():
        if guard(state):
            return dict(rejected="abstract", witness=state._asdict())
    return dict(saved=saved)


def _check(expressions: list[str]) -> bool:
    project = ProjectConfig().lean_project_dir
    source = (
        project / "ProbeGuard.lean"
    ).read_text() + "\nopen ProbeGuard\n#print axioms ProbeGuard.stop\n"
    for i, expression in enumerate(expressions):
        names = " ".join(x if x in expression else "_" for x in State._fields)
        source += f"""
theorem guard{i} : Safe (fun {names} => {expression}) := by
  unfold Safe
  intros
  omega
#print axioms guard{i}
"""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "Guards.lean"
        path.write_text(source)
        run = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
            cwd=project,
            text=True,
            capture_output=True,
            timeout=120,
        )
    log = run.stdout + run.stderr
    if run.returncode and "omega could not prove" not in log:
        raise RuntimeError(log[:1500])
    return (
        run.returncode == 0
        and "sorryAx" not in log
        and "'ProbeGuard.stop'" in log
        and all(f"'guard{i}'" in log for i in range(len(expressions)))
    )


def prove(guards: list[Guard]) -> list[bool]:
    """Batch safe candidates, isolating a failing expression by bisection."""
    if not guards:
        return []
    if _check([guard.lean() for guard in guards]):
        return [True] * len(guards)
    if len(guards) == 1:
        return [False]
    mid = len(guards) // 2
    return prove(guards[:mid]) + prove(guards[mid:])


def evaluate(m: int, inputs: Iterable[int], guards: dict[str, Guard]) -> dict:
    """Run without the omitted answers and audit the result against a separate full run."""
    stats = {key: dict(saved=0, improved=0, total=0, worst=0) for key in guards}
    total = count = 0
    for f in inputs:
        if not 0 < f < 2 ** (m + 1) or not f & 1:
            raise ValueError("Input outside the model")
        answers = {}

        def observe(n):
            if n in answers or not 0 < n < 2**m:
                raise ArithmeticError("Repeated or invalid probe")
            answers[n] = nullity(f, n)
            return answers[n]

        baseline = discover(m, observe, prune=True, policy=POLICY)
        certify(m, baseline.terms, answers)
        total += baseline.queries
        count += 1
        for key, guard in guards.items():
            # Each path pays for every call. The baseline never supplies the learner's answers.
            seen = {}

            def measure(q):
                if q in seen or not 0 < q < 2**m:
                    raise ArithmeticError("Repeated or invalid probe")
                seen[q] = nullity(f, q)
                return seen[q]

            result = discover(m, measure, prune=True, policy=POLICY, guard=guard)
            if (
                result.terms != baseline.terms
                or not seen.keys() <= answers.keys()
                or result.probes != tuple(n for n in baseline.probes if n in seen)
                or any(n % 2 for n in answers.keys() - seen.keys())
            ):
                raise ArithmeticError(f"Invalid elimination {m=} {f=} {key=}")
            saved = baseline.queries - result.queries
            row = stats[key]
            row["saved"] += saved
            row["total"] += result.queries
            row["improved"] += int(saved > 0)
            row["worst"] = max(row["worst"], result.queries)
    return dict(tested=count, baseline=total, **stats)
