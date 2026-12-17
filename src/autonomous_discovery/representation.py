"""Compare four ways of proposing search policies with exactly four novel codes each.

Primary contrast: principle minus blind on new 16-element targets. Each of six
independent proposal blocks produces one source-selected policy per arm and target.
"""

import argparse
import json
import math
import random
from collections.abc import Callable
from itertools import product
from pathlib import Path
from statistics import mean

from autonomous_discovery import cross_domain as trial
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import compact, recorder

BLOCKS = 6
TEST = range(8000, 8256)
CODES = [
    "".join(map(str, digits))
    for digits in product(range(5), repeat=4)
    if math.gcd(*(d - 2 for d in digits)) == 1
]
type Draw = Callable[[str, int, list[str] | None], str]
type Grade = Callable[[str], int]
TASK = """Design a black-box permutation search policy for new tasks.
Choose the move type with the highest weighted sum at each step. Try swap,
insert, reversal and block rotation once each, then adapt. Accept only cost
decreases. Budget 64 attempts. Maximize mean fractional cost reduction.
Four weights in order multiply these per-type features:
average gain (thousandths of initial cost), success rate (percent),
steps since last use, number of attempts. First two divide by attempts plus one.
A four-digit code uses 0 for -2, 1 for -1, 2 for zero, 3 for +1, 4 for +2.
Scores if given are basis points of reduction. Higher is better.
"""
OUTPUT = "Propose one new four-digit code."


def rule(code: str) -> str:
    g, w, a, u = (int(d) - 2 for d in code)
    return f"{g}*(g//(u+1))+{w}*(100*w//(u+1))+{a}*a+{u}*u"


def panel(target: str, block: int, phase: str) -> list[tuple[str, int]]:
    others = [d for d in trial.DOMAINS if d != target]
    start = 7000 + block * 48 + {"train": 0, "select": 24}[phase]
    return [(others[i % 2], start + i) for i in range(24)]


def grader(target: str, block: int, phase: str) -> Grade:
    tasks = [trial.problem(d, seed, 8) for d, seed in panel(target, block, phase)]

    def grade(code: str) -> int:
        return round(10000 * mean(trial.reduction(trial.solve(t, rule(code))) for t in tasks))

    return grade


def archive_for(block: int) -> list[str]:
    return random.Random(91000 + block).sample(CODES, 8)


def proposal(draw: Draw, block: int, previous: list[str], context: str) -> str:
    excluded = set(archive_for(block) + previous)
    allowed = [c for c in CODES if c not in excluded]
    seed = 92000 + 100 * block + len(previous)
    code = draw(TASK + context + OUTPUT, seed, allowed)
    if code not in allowed:
        raise ValueError(f"unavailable code at {seed}: {code!r}")
    return code


def blind(draw: Draw, block: int) -> list[str]:
    codes = []
    for _ in range(4):
        codes.append(proposal(draw, block, codes, ""))
    return codes


def propose(draw: Draw, block: int, fresh: list[str], train: Grade, select: Grade) -> dict:
    archive = {c: train(c) for c in archive_for(block)}
    history = f"Past codes and scores: {compact(archive)}\n"
    advice = draw(
        TASK + history + "Infer one short qualitative principle. Omit all codes and numbers.",
        93000 + block,
        None,
    )
    if not advice.strip() or any(c in advice for c in archive):
        raise ValueError("missing principle or copied archive code")
    codes = {"blind": fresh, "history": [], "principle": [], "update": []}
    grades = {}
    for step in range(4):
        # The first update candidate is exactly the first history candidate.
        arms = ["history", "principle"] + (["update"] if step else [])
        random.Random(94000 + 100 * block + step).shuffle(arms)
        for arm in arms:
            context = history
            if arm == "principle":
                context = f"Principle: {advice}\n"
            elif arm == "update":
                feedback = {c: grades[c] for c in codes[arm]}
                best = max(feedback, key=feedback.get)
                context += (
                    f"New results: {compact(feedback)}\nIncumbent: {best}. "
                    "Revise this policy using the results.\n"
                )
            code = proposal(draw, block, codes[arm], context)
            codes[arm].append(code)
            if code not in grades:
                grades[code] = train(code)
        if not step:
            codes["update"].append(codes["history"][0])
    codes["random"] = random.Random(95000 + block).sample(
        [c for c in CODES if c not in archive], 4
    )
    rows = {}
    chosen = {}
    for arm, items in codes.items():
        if len(items) != 4 or len(set(items) - archive.keys()) != 4:
            raise ValueError("unmatched proposal budget")
        rows[arm] = [
            dict(code=c, train=grades[c] if c in grades else train(c), select=select(c))
            for c in items
        ]
        chosen[arm] = max(rows[arm], key=lambda r: r["select"])["code"]
    return dict(archive=archive, advice=advice, rows=rows, chosen=chosen)


def recorded_draw(folder: Path, live: bool) -> Draw:
    index = 0

    def draw(prompt: str, seed: int, allowed: list[str] | None) -> str:
        nonlocal index
        key = "code" if allowed else "advice"
        choices = {"code": allowed} if allowed else None
        ask = recorder(folder / f"{index:02}", live=live, choices=choices)
        index += 1
        return ask(prompt, seed, (key,)).get(key, "")

    return draw


def fit(root: Path, live: bool) -> dict:
    frozen = {d: [] for d in trial.DOMAINS}
    for b in range(BLOCKS):
        folder = root / f"block{b}"
        fresh = blind(recorded_draw(folder / "blind", live), b)
        for d in trial.DOMAINS:
            run = propose(
                recorded_draw(folder / d, live),
                b,
                fresh,
                grader(d, b, "train"),
                grader(d, b, "select"),
            )
            (folder / f"{d}.json").write_text(json.dumps(run, indent=2) + "\n")
            frozen[d].append(run["chosen"])
            print(b, d, run["chosen"], flush=True)
    (root / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "representation"
    fit(root, args.live)


if __name__ == "__main__":
    main()
