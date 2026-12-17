"""Can measured behavior help Gemma implement its own proposed changes?

Reuse the 72 fixed decisions in diagnosis. Declare intent before showing
candidate formulas. Pair one revision with and without execution evidence.
"""

import argparse
import json
import random
from collections.abc import Callable
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from autonomous_discovery import cross_domain as trial
from autonomous_discovery import diagnosis
from autonomous_discovery import representation as rep
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, compact, recorder

TEST = range(17000, 17256)
ARMS = ("original", "retry", "tested")
INTENTS = ["".join(chars) for chars in product("IDN?", repeat=4)]
KEY = """Describe how priority should respond when one variable increases
while the others stay fixed. Use four characters in order u,w,g,a.
I = should increase, D = should decrease, N = should have no effect,
? = unspecified or mixed. Flat stretches are allowed for I and D."""


FEATURES = ("attempts", "successes", "gain", "age")
WORDS = {"I": "increase", "D": "decrease", "N": "unchanged", "?": "unspecified", "M": "mixed"}
NAMED_KEY = """For each variable, state how the priority should change when that
variable alone increases. attempts = u, successes = w, gain = g, age = a.
Use increase, decrease, unchanged, or unspecified for mixed or unknown.
Flat stretches are allowed for increase and decrease."""


def describe(code: str) -> str:
    return ", ".join(f"{key}={WORDS[val]}" for key, val in zip(FEATURES, code, strict=True))


def read_panel(archive: Path, block: int, target: str) -> list[dict]:
    path = archive / f"block{block}" / target / "decisions.json"
    rows = json.loads(path.read_text())
    if len(rows) != 4 or {(v["arm"], v["generation"]) for v in rows} != set(
        product(diagnosis.ARMS, (1, 2))
    ):
        raise ValueError(f"incomplete or duplicated cases in {path}")
    return rows


def declare(folder: Path, live: bool, row: dict, seed: int, *, named: bool = False) -> str:
    prompt = (
        diagnosis.TASK
        + row["parent"]
        + "\nYour proposed change: "
        + row["advice"]
        + "\nFor your intended replacement policy: "
        + (NAMED_KEY if named else KEY)
    )
    if named:
        mapping = {WORDS[c]: c for c in "IDN?"}
        ask = recorder(folder, live=live, choices={k: list(mapping) for k in FEATURES})
        answers = ask(prompt, seed, FEATURES)
        intent = "".join(mapping.get(answers.get(k), "") for k in FEATURES)
    else:
        ask = recorder(folder, live=live, choices={"intent": INTENTS})
        intent = ask(prompt, seed, ("intent",)).get("intent", "")
    if intent not in INTENTS:
        raise ValueError("missing declaration")
    return intent


def declarations(root: Path, live: bool, *, named: bool = False) -> list[dict]:
    archive = (root.parent.parent if named else root.parent) / "diagnosis"
    results = []
    for block in range(rep.BLOCKS):
        for d in trial.DOMAINS:
            for row in read_panel(archive, block, d):
                index = len(results)
                folder = root / f"case{index:02}" / "intent"
                intent = declare(folder, live, row, 130000 + index, named=named)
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


def revise(ask: Ask, row: dict, seed: int, *, named: bool = False) -> dict[str, str]:
    intent = row["intent"]
    audit = inspect_rule(row["rule"], intent, hidden=False)
    context = (
        diagnosis.TASK
        + row["parent"]
        + "\nIdea: "
        + row["advice"]
        + "\n"
        + (NAMED_KEY if named else KEY)
        + "\nYour declared intent: "
        + (describe(intent) if named else intent)
        + "\nDraft expression: "
        + repr(row["rule"])
        + "\n"
    )
    message = describe(audit["actual"]) if named and audit["valid"] else audit["message"]
    answers = {}
    for arm in random.Random(seed).sample(["retry", "tested"], 2):
        evidence = "Execution check: " + message + "\n" if arm == "tested" else ""
        prompt = (
            context
            + evidence
            + "Check your draft against your intent. Repair errors if needed. "
            + diagnosis.SYNTAX
            + " Return only the expression in the rule field."
        )
        answers[arm] = ask(prompt, seed, ("rule",)).get("rule", "")
    return answers


def revisions(root: Path, live: bool, cases: list[dict], *, named: bool = False) -> list[dict]:
    results = []
    for i, row in enumerate(cases):
        ask = recorder(root / f"case{i:02}" / "repair", live=live)
        answers = revise(ask, row, 150000 + i, named=named)
        results.append(dict(original=row["rule"], **answers))
        if (i + 1) % 6 == 0:
            print("Revised", i + 1, flush=True)
    (root / "revisions.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def panel(target: str, block: int) -> list[tuple[str, int]]:
    others = [d for d in trial.DOMAINS if d != target]
    return [(others[i % 2], 16000 + 24 * block + i) for i in range(24)]


def grader(target: str, block: int) -> Callable[[str], float]:
    return diagnosis.grader([trial.problem(d, seed, 16) for d, seed in panel(target, block)])


def screen(
    cases: list[dict],
    answers: list[dict],
    factory: Callable[[str, int], Callable[[str], float]] = grader,
) -> list[dict]:
    """Test every revised draft against its own archived winner on new source cases."""
    make_grade = cache(factory)
    rows = []
    for case, rules in zip(cases, answers, strict=True):
        target, block = case["target"], case["block"]
        grade = make_grade(target, block)
        checks = {k: inspect_rule(rules[k], case["intent"], hidden=True) for k in ARMS}
        original = case["next"]
        chosen = {"original": original}
        decisions = {}
        for arm in ("retry", "tested"):
            decisions[arm] = diagnosis.select(original, rules[arm], grade)
            chosen[arm] = decisions[arm]["next"]
        rows.append(
            dict(target=target, block=block, checks=checks, chosen=chosen, decisions=decisions)
        )
    return rows


def fidelity(rows: list[dict]) -> dict:
    result = {}
    for arm in ARMS:
        result[arm] = dict(
            valid=sum(v["checks"][arm]["valid"] for v in rows),
            match=sum(v["checks"][arm]["match"] for v in rows),
            promoted=sum(v["chosen"][arm] != v["chosen"]["original"] for v in rows),
        )
    matched = {k: np.array([v["checks"][k]["match"] for v in rows]) for k in ("retry", "tested")}
    blocks = np.array([v["block"] for v in rows])
    for a, b in (("retry", "tested"), ("tested", "retry")):
        result[f"only_{a}"] = int((matched[a] & ~matched[b]).sum())
    # The four drafts per target share ancestors. Resample complete blocks.
    block_means = [
        np.array([[vals[blocks == b].mean()] for b in range(rep.BLOCKS)])
        for vals in (matched["tested"], matched["retry"])
    ]
    result["tested_vs_retry"] = rep.paired(*block_means)
    return result


def evaluate(root: Path, rows: list[dict]) -> dict:
    arms = (*ARMS, "balanced")
    groups = {
        (d, b): [v["chosen"] for v in rows if v["target"] == d and v["block"] == b]
        for d in trial.DOMAINS
        for b in range(rep.BLOCKS)
    }
    if len(rows) != 4 * len(groups) or any(len(v) != 4 for v in groups.values()):
        raise ValueError("incomplete decision panels")
    panels = {}
    for d in trial.DOMAINS:
        codes = {a: [[v[a] for v in groups[d, b]] for b in range(rep.BLOCKS)] for a in ARMS}
        codes["balanced"] = [["-u"] for _ in range(rep.BLOCKS)]
        rules = sorted({rule for blocks in codes.values() for items in blocks for rule in items})
        data = []
        for seed in TEST:
            task = trial.problem(d, seed, 16)
            outputs = {rule: trial.solve(task, rule, extended=True) for rule in rules}
            if d == "compression":
                raw, pairs = trial.corpus(seed, 16)
                for row in outputs.values():
                    payload = trial.pack(raw, pairs, row["order"])
                    if len(payload) != row["cost"] or trial.unpack(payload) != raw:
                        raise ValueError("compression audit failed")
            data.append(dict(seed=seed, outcomes=outputs))
        (root / f"test_{d}.json").write_text(compact(data) + "\n")
        values = {r: np.array([trial.reduction(x["outcomes"][r]) for x in data]) for r in rules}
        panels[d] = {
            a: np.array([np.mean([values[r] for r in items], axis=0) for items in codes[a]])
            for a in arms
        }
    panels["mean"] = {a: np.mean([p[a] for p in panels.values()], axis=0) for a in arms}
    report = {"behavior": fidelity(rows)}
    for d, p in panels.items():
        report[d] = dict(
            reduction={k: float(v.mean()) for k, v in p.items()},
            paired={
                f"{a}_vs_{b}": rep.paired(p[a], p[b])
                for a, b in (
                    ("tested", "retry"),
                    ("tested", "original"),
                    ("retry", "original"),
                    ("tested", "balanced"),
                )
            },
        )
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def calibrate(root: Path, live: bool, *, named: bool = False) -> dict:
    """Separate positive control with explicit, fully specified directions."""
    items = []
    for i, signs in enumerate(product("ID", repeat=4)):
        advice = "\n".join(
            f"Higher {name} should {verb} priority."
            for name, verb in zip(
                "uwga", ("increase" if c == "I" else "decrease" for c in signs), strict=True
            )
        )
        row = dict(parent="g+w-a-u", advice=advice)
        actual = declare(root / "calibration" / f"{i:02}", live, row, 160000 + i, named=named)
        items.append(dict(expected="".join(signs), actual=actual, advice=advice))
    report = dict(
        exact=sum(x["actual"] == x["expected"] for x in items),
        per_feature=[sum(x["actual"][j] == x["expected"][j] for x in items) for j in range(4)],
        items=items,
    )
    (root / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def planted(root: Path, live: bool) -> dict:
    """Known intent, one wrong coefficient. Balance coordinate and sign jointly."""
    items = []
    for i, bits in enumerate(product((0, 1), repeat=4)):
        intent = "".join("ID"[b] for b in bits)
        wrong = 2 * (bits[0] ^ bits[2]) + (bits[1] ^ bits[3])
        draft = "".join(
            "+-"[bit ^ (j == wrong)] + symbol
            for j, (symbol, bit) in enumerate(zip("uwga", bits, strict=True))
        ).removeprefix("+")
        row = dict(
            intent=intent,
            rule=draft,
            parent="g+w-a-u",
            advice="Implement a linear priority with the specified responses.",
        )
        ask = recorder(root / "planted" / f"{i:02}", live=live)
        answers = revise(ask, row, 170000 + i, named=True)
        checks = {k: inspect_rule(expr, intent, hidden=True) for k, expr in answers.items()}
        items.append(dict(**row, wrong=FEATURES[wrong], answers=answers, checks=checks))
    report = dict(
        items=items,
        match={arm: sum(v["checks"][arm]["match"] for v in items) for arm in ("retry", "tested")},
    )
    (root / "planted.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--named", action="store_true", help="use named fields for the separate follow-up"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--declare-only", action="store_true")
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--planted", action="store_true", help="test named, known sign errors")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "self_check"
    if args.named or args.planted:
        root = root / "named"
    if args.planted:
        print("Known intent", planted(root, args.live)["match"])
        return
    if args.calibrate:
        result = calibrate(root, args.live, named=args.named)
        print("Calibration", result["exact"], result["per_feature"])
        return
    cases = declarations(root, args.live, named=args.named)
    if not args.declare_only:
        answers = revisions(root, args.live, cases, named=args.named)
        rows = screen(cases, answers)
        (root / "frozen.json").write_text(json.dumps(rows, indent=2) + "\n")
        report = evaluate(root, rows)
        print("Behavior", report["behavior"])
        print("Transfer", report["mean"])


if __name__ == "__main__":
    main()
