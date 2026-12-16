"""Synthesize dyadic omission predicates on the first frozen #25 schedule."""

import argparse
import json
import subprocess
from collections.abc import Callable, Iterable
from functools import cache
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import httpx

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, nullity
from autonomous_discovery.proof_engine.probe_guard import Guard, State
from autonomous_discovery.proof_engine.probe_policy import Policy
from autonomous_discovery.revision_trial import HOST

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


MODEL = "gemma4:26b"
PROMPT = """Invent four short different Boolean predicates predicting when the next observation
is guaranteed to be ZERO. Maximize saved measurements with zero mistakes. A repeated irreducible
factor of degree k and multiplicity t contributes k*min(t,2^j) at layer j. We observe increments
from all such factors of the same odd order, and pay their total mass from a finite budget.
We just observed a positive increment. Can the next increment be skipped?
Available nonnegative integers:
room = remaining total budget after all increments already counted
pending = largest mass of other still unseen odd contributions in any measured row
degree = k for this odd order
last = increment just observed
width = degree times the number of multiplicity slots in the last interval (1,1,2,4,8,... slots)
Use ONLY those variable names, +, <, <=, ==, >, >=, and, or, parentheses, literals 0 and 1.
Each expression up to 160 characters and tree depth 5. Return a JSON array of four expressions,
no commentary. Improve the best by adding safe cases. A witness is an observed positive next
increment or a possible state under a relaxed mathematical model. Avoid repeating expressions.
Earlier attempts and scores: """


def propose(prompt: str, seed: int) -> list[str]:
    response = httpx.post(
        HOST + "/api/chat",
        timeout=180,
        trust_env=False,
        json=dict(
            model=MODEL,
            messages=[dict(role="user", content=prompt)],
            think=False,
            stream=False,
            format=dict(type="array", items=dict(type="string"), minItems=4, maxItems=4),
            options=dict(seed=seed, temperature=0.75, num_ctx=4096, num_predict=1024),
        ),
    )
    response.raise_for_status()
    body = response.json()
    if body.get("done_reason") != "stop":
        raise RuntimeError("Incomplete guard proposal")
    return json.loads(body["message"]["content"])


def search(generate: Callable, seed: int) -> dict:
    rows = training()
    attempts = []
    for step in range(3):
        batch = generate(PROMPT + json.dumps(attempts), seed + step)
        if (
            not isinstance(batch, list)
            or len(batch) != 4
            or not all(isinstance(x, str) for x in batch)
        ):
            raise ValueError("Expected four expressions")
        for source in batch:
            attempts.append(dict(source=source, **fit(source, rows)))
    candidates = [r for r in attempts if "saved" in r]
    proofs = prove([Guard.parse(r["source"]) for r in candidates])
    for r, valid in zip(candidates, proofs, strict=True):
        if not valid:
            r.pop("saved")
            r["rejected"] = "proof"
    best = max(
        (r for r in attempts if r.get("saved", 0) > 0),
        key=lambda x: x["saved"],
        default=dict(source=None, saved=0),
    )
    return dict(
        seed=seed, attempts=attempts, winner=best["source"], saved=best["saved"], rows=len(rows)
    )


def replay(record: dict) -> Callable:
    sources = [a["source"] for a in record["attempts"]]
    if len(sources) != 12:
        raise ValueError("Expected twelve expressions")

    def batch(_, seed):
        offset = 4 * (seed - record["seed"])
        return sources[offset : offset + 4]

    return batch


def random_batch(seed: int) -> Callable:
    """Match proposal count with short comparisons, sums and disjunctions."""
    rng = Random(seed)

    def batch(*_):
        def atom():
            a, b, c = rng.sample(State._fields, 3)
            return rng.choice([f"{a} < {b}", f"{a} < {b} + {c}", f"{a} + {b} < {c}"])

        return [atom(), atom(), atom() + " or " + atom(), atom() + " and " + atom()]

    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=261216)
    parser.add_argument("--replay", help="JSON list of twelve proposal strings")
    args = parser.parse_args()
    source = propose
    if args.replay:
        source = replay(
            dict(seed=args.seed, attempts=[dict(source=x) for x in json.loads(args.replay)])
        )
    report = dict(
        model=MODEL,
        schedule=[*POLICY.weights, int(POLICY.direct), int(POLICY.reverse)],
        search=search(source, args.seed),
        control=search(random_batch(args.seed), args.seed),
    )
    root = ProjectConfig().data_processed_dir / "guards"
    root.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, sort_keys=True) + "\n"
    path = root / (sha256(data.encode()).hexdigest()[:16] + ".json")
    path.write_text(data)
    for key in ("search", "control"):
        r = report[key]
        print(args.seed, key, r["winner"], r["saved"], flush=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
