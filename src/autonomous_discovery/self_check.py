"""Can measured behavior help Gemma implement its own proposed changes?

Reuse the 72 fixed decisions in diagnosis. Declare intent before showing
candidate formulas. Pair one revision with and without execution evidence.
"""

import argparse
import json
import random
from functools import cache
from itertools import product
from pathlib import Path

from autonomous_discovery import cross_domain as trial
from autonomous_discovery import diagnosis
from autonomous_discovery import representation as rep
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, recorder

INTENTS = ["".join(chars) for chars in product("IDN?", repeat=4)]
KEY = """Describe how priority should respond when one variable increases
while the others stay fixed. Use four characters in order u,w,g,a.
I = should increase, D = should decrease, N = should have no effect,
? = unspecified or mixed. Flat stretches are allowed for I and D."""


def read_panel(archive: Path, block: int, target: str) -> list[dict]:
    path = archive / f"block{block}" / target / "decisions.json"
    rows = json.loads(path.read_text())
    if len(rows) != 4 or {(v["arm"], v["generation"]) for v in rows} != set(
        product(diagnosis.ARMS, (1, 2))
    ):
        raise ValueError(f"incomplete or duplicated cases in {path}")
    return rows


def declare(folder: Path, live: bool, row: dict, seed: int) -> str:
    prompt = (
        diagnosis.TASK
        + row["parent"]
        + "\nYour proposed change: "
        + row["advice"]
        + "\nFor your intended replacement policy: "
        + KEY
    )
    ask = recorder(folder, live=live, choices={"intent": INTENTS})
    intent = ask(prompt, seed, ("intent",)).get("intent", "")
    if intent not in INTENTS:
        raise ValueError("missing declaration")
    return intent


def declarations(root: Path, live: bool) -> list[dict]:
    results = []
    for block in range(rep.BLOCKS):
        for d in trial.DOMAINS:
            for row in read_panel(root.parent / "diagnosis", block, d):
                index = len(results)
                folder = root / f"case{index:02}" / "intent"
                intent = declare(folder, live, row, 130000 + index)
                results.append(dict(block=block, target=d, intent=intent, **row))
        print("Declared", len(results), flush=True)
    (root / "intents.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


@cache
def probes(hidden: bool) -> tuple[tuple[int, ...], ...]:
    """Synthetic coordinate checks, not a sample of on-policy trajectories."""
    rng = random.Random(140000 + hidden)
    points = []
    for _ in range(128 if hidden else 24):
        u = rng.randint(3, 28)
        w = rng.randint(1, u - 1)
        points.append(
            (u, w, rng.randint(5, 800), rng.randint(0, 24), rng.randint(0, 10), rng.randint(1, 20))
        )
    return tuple(points)


def inspect_rule(rule: str, intent: str, *, hidden: bool) -> dict:
    try:
        fn = trial.compile_rule(rule, extended=True)
    except ValueError as exc:
        error = str(exc) or "invalid expression or unsupported syntax"
        if not rule.strip():
            error = "no complete expression"
        elif len(rule) > 160:
            error = "over 160 characters"
        return dict(valid=False, actual=None, match=False, message=error)
    signs = [set() for _ in range(4)]
    for point in probes(hidden):
        env = dict(zip("uwgasr", point, strict=True))
        baseline = fn(**env)
        for name, step, seen in zip("uwga", (1, 1, 10, 1), signs, strict=True):
            delta = fn(**{**env, name: env[name] + step}) - baseline
            if delta:
                seen.add("I" if delta > 0 else "D")
    actual = "".join("M" if len(s) > 1 else next(iter(s), "N") for s in signs)
    match = any(c in "ID" for c in intent) and all(
        want in ("?", observed) for want, observed in zip(intent, actual, strict=True)
    )
    return dict(
        valid=True, actual=actual, match=match, message=f"Measured response: {actual} (M = mixed)."
    )


def revise(ask: Ask, row: dict, seed: int) -> dict[str, str]:
    intent = row["intent"]
    audit = inspect_rule(row["rule"], intent, hidden=False)
    context = (
        diagnosis.TASK
        + row["parent"]
        + "\nIdea: "
        + row["advice"]
        + "\n"
        + KEY
        + "\nYour declared intent: "
        + intent
        + "\nDraft expression: "
        + repr(row["rule"])
        + "\n"
    )
    answers = {}
    for arm in random.Random(seed).sample(["retry", "tested"], 2):
        evidence = "Execution check: " + audit["message"] + "\n" if arm == "tested" else ""
        prompt = (
            context
            + evidence
            + "Check your draft against your intent. Repair errors if needed. "
            + diagnosis.SYNTAX
            + " Return only the expression in the rule field."
        )
        answers[arm] = ask(prompt, seed, ("rule",)).get("rule", "")
    return answers


def revisions(root: Path, live: bool, cases: list[dict]) -> list[dict]:
    results = []
    for i, row in enumerate(cases):
        ask = recorder(root / f"case{i:02}" / "repair", live=live)
        answers = revise(ask, row, 150000 + i)
        results.append(dict(original=row["rule"], **answers))
        if (i + 1) % 6 == 0:
            print("Revised", i + 1, flush=True)
    (root / "revisions.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--declare-only", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "self_check"
    cases = declarations(root, args.live)
    if not args.declare_only:
        revisions(root, args.live, cases)


if __name__ == "__main__":
    main()
