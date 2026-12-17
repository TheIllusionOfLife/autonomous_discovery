"""Compare visibility and selection on all signed four-variable linear rules.

Each specification is presented twice under different variable names.
No generated test or candidate is allowed to see the reference implementation.
"""

import argparse
import json
import random
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, recorder

NAMES = ("uwga", "xyzt")
FIELDS = ("first", "second", "third", "fourth")
type Vector = tuple[int, ...]
type Test = tuple[Vector, int] | None


@dataclass(frozen=True)
class Task:
    names: str
    goal: Vector
    draft: Vector


def tasks() -> list[Task]:
    result = []
    for bits in product((0, 1), repeat=4):
        goal = tuple(1 - 2 * b for b in bits)
        wrong = 2 * (bits[0] ^ bits[2]) + (bits[1] ^ bits[3])
        draft = tuple(-v if i == wrong else v for i, v in enumerate(goal))
        result.extend(Task(names, goal, draft) for names in NAMES)
    return result


def render(vector: Vector, names: str) -> str:
    return "".join(
        ("+" if v == 1 else "-") + n for n, v in zip(names, vector, strict=True)
    ).removeprefix("+")


def coefficients(expr: str, names: str) -> Vector | None:
    """Read a signed sum in any order without executing generated code."""
    clean = "".join(expr.split())
    if not re.fullmatch(r"[+-]?[a-z](?:[+-][a-z]){3}", clean):
        return None
    terms = {name: -1 if sign == "-" else 1 for sign, name in re.findall(r"([+-]?)([a-z])", clean)}
    return tuple(terms[n] for n in names) if set(terms) == set(names) else None


def parse_test(text: str) -> Test:
    match = re.fullmatch(
        r"\s*([0-3])\s*([0-3])\s*([0-3])\s*([0-3])\s*=\s*([+-]?[0-9]{1,3})\s*", text
    )
    if not match:
        return None
    return tuple(map(int, match.groups()[:4])), int(match[5])


def value(rule: Vector, point: Vector) -> int:
    return sum(a * b for a, b in zip(rule, point, strict=True))


def select(candidates: list[Vector | None], tests: list[Test]) -> int | None:
    scores = {
        i: sum(value(rule, t[0]) == t[1] for t in tests if t is not None)
        for i, rule in enumerate(candidates)
        if rule is not None
    }
    return max(scores, key=scores.get, default=None)


def specification(task: Task) -> str:
    lines = ["Implement a linear priority with zero intercept. Holding other variables fixed:"]
    for name, sign in zip(task.names, task.goal, strict=True):
        effect = "increases" if sign == 1 else "decreases"
        lines.append(f"Raising {name} by one {effect} priority by exactly one.")
    return "\n".join(lines) + "\n"


def feedback(rules: list[str], tests: list[str], names: str) -> str:
    lines = ["Earlier proposals and observed results on your tests:"]
    for expr in rules:
        fn = coefficients(expr, names)
        lines.append(expr)
        if fn is None:
            lines.append("Invalid signed sum")
            continue
        for raw in tests:
            test = parse_test(raw)
            if test is not None:
                lines.append(f"{raw} observed {value(fn, test[0])}")
    return "\n".join(lines) + "\n"


def generate(ask: Ask, task: Task, index: int) -> dict:
    # Match sampling seeds for both variable alphabets within a specification.
    seed = 180000 + 10 * (index // 2)
    base = specification(task)
    test_prompt = base + (
        "Design four unit tests to distinguish correct and incorrect implementations. "
        f"Use input order {' '.join(task.names)}. For each test return four space-separated "
        "input digits (each 0 to 3), then = and the expected integer output. No prose."
    )
    reply = ask(test_prompt, seed, FIELDS)
    tests = [reply.get(k, "") for k in FIELDS]
    suffix = (
        "Return one expression satisfying the specification. Use each of "
        f"{' '.join(task.names)} exactly once, with only + and - signs. "
        "No assignment, numbers, parentheses or prose."
    )
    draft = f"Draft: {render(task.draft, task.names)}\n"
    old = render((-1, 1, 1, -1), task.names)
    contexts = {"both": f"Earlier implementation: {old}\n" + draft, "draft": draft, "hidden": ""}

    def draw(context: str, offset: int) -> str:
        return ask(base + context + suffix, seed + offset, ("rule",)).get("rule", "")

    draws = {k: draw(contexts[k], 1) for k in random.Random(seed).sample(list(contexts), 3)}
    independent = [draws["hidden"], draw("", 2), draw("", 3)]
    context = feedback(independent, tests, task.names)
    fourth = {k: draw(k, 4) for k in random.Random(seed + 1).sample(["", context], 2)}
    return dict(
        tests=tests,
        both=draws["both"],
        draft=draws["draft"],
        independent=independent + [fourth[""]],
        adaptive=fourth[context],
    )


def collect(root: Path, live: bool) -> list[dict]:
    records = []
    for i, task in enumerate(tasks()):
        ask = recorder(root / f"case{i:02}", live=live)
        records.append(generate(ask, task, i))
        print("Completed", i + 1, flush=True)
    (root / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def score(task: Task, row: dict) -> dict:
    """Select on each test set, then verify by exact coefficient identity."""
    generated = [parse_test(text) for text in row["tests"]]
    if len(generated) != 4 or len(row["independent"]) != 4:
        raise ValueError("incomplete trial")
    basis = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    mechanical = [(x, value(task.goal, x)) for x in basis]
    relabeled = [(t[0], value(task.goal, t[0])) if t else None for t in generated]
    independent = [coefficients(code, task.names) for code in row["independent"]]
    adaptive = independent[:3] + [coefficients(row["adaptive"], task.names)]
    plans = {
        "mechanical": (independent, mechanical),
        "generated": (independent, generated),
        "relabeled": (independent, relabeled),
        "adaptive": (adaptive, generated),
        "adaptive_mechanical": (adaptive, mechanical),
    }
    selected = {key: select(pool, tests) for key, (pool, tests) in plans.items()}
    correct = {key: coefficients(row[key], task.names) == task.goal for key in ("both", "draft")}
    correct["hidden"] = independent[0] == task.goal
    for key, index in selected.items():
        correct[key] = index is not None and plans[key][0][index] == task.goal
    # How many hypotheses (including the reference) give identical outputs
    # on all the well-formed input vectors? Independent of the model's labels.
    indistinguishable = sum(
        all(value(rule, t[0]) == t[1] for t in relabeled if t)
        for rule in product((-1, 1), repeat=4)
    )
    return dict(
        names=task.names,
        goal=task.goal,
        selected=selected,
        correct=correct,
        valid_tests=sum(t is not None for t in generated),
        correct_tests=sum(
            t is not None and t == ref for t, ref in zip(generated, relabeled, strict=True)
        ),
        indistinguishable=indistinguishable,
        valid_candidates=sum(v is not None for v in independent),
        distinct_candidates=len(set(independent) - {None}),
        fourth_correct=independent[3] == task.goal,
        revised_correct=adaptive[3] == task.goal,
    )


def compare(rows: list[dict], left: str, right: str) -> dict:
    wins = sum(v[left] and not v[right] for v in rows)
    losses = sum(v[right] and not v[left] for v in rows)
    return dict(wins=wins, losses=losses, ties=len(rows) - wins - losses)


def summarize(items: list[dict]) -> dict:
    rows = [v["correct"] for v in items]
    contrasts = [
        ("hidden", "both"),
        ("hidden", "draft"),
        ("mechanical", "hidden"),
        ("generated", "mechanical"),
        ("generated", "hidden"),
        ("relabeled", "generated"),
        ("adaptive", "generated"),
        ("adaptive_mechanical", "mechanical"),
    ]
    return dict(
        tasks=len(items),
        correct={k: sum(r[k] for r in rows) for k in rows[0]},
        paired={f"{a}_vs_{b}": compare(rows, a, b) for a, b in contrasts},
        unique_by_tests=sum(v["indistinguishable"] == 1 for v in items),
        **{
            k: sum(v[k] for v in items)
            for k in (
                "valid_tests",
                "correct_tests",
                "valid_candidates",
                "distinct_candidates",
                "fourth_correct",
                "revised_correct",
            )
        },
    )


def evaluate(root: Path, records: list[dict]) -> dict:
    items = [score(t, r) for t, r in zip(tasks(), records, strict=True)]
    report = {n: summarize([v for v in items if v["names"] == n]) for n in NAMES}
    report["all"] = summarize(items)
    for filename, body in (("scores", items), ("summary", report)):
        (root / f"{filename}.json").write_text(json.dumps(body, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "independent_tests"
    records = collect(root, args.live)
    print(evaluate(root, records)["all"])


if __name__ == "__main__":
    main()
