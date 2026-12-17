"""Does showing raw trials improve a model's own search policies?

Primary contrast: second-generation records vs rule alone, paired across
six parent blocks and 256 unseen tasks in each of three fixed domains.
"""

import argparse
import json
import random
from collections.abc import Callable
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np

from autonomous_discovery import cross_domain as trial
from autonomous_discovery import representation as rep
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, compact, recorder

# The update arm in #31's representation/frozen.json, indexed by held-out domain.
PARENTS = {
    "route": ["3443", "4120", "3222", "1022", "1213", "3224"],
    "schedule": ["3121", "3121", "0214", "2123", "1020", "2233"],
    "compression": ["3421", "1321", "2213", "2213", "1011", "3221"],
}
TEST = range(15000, 15256)
ARMS = ("records", "alone")
TASK = """Improve a black-box permutation optimizer for new tasks.
There are 64 steps. Each step tries one move: swap, insert, reverse or
block rotation. Only strict decreases in cost are accepted. After trying
each type once, select the type with the HIGHEST priority (random ties).
For each type u = attempts, w = successes, g = total gain in thousandths
of initial cost, a = steps since last use. Global s = consecutive failures,
r = remaining steps. Maximize mean fractional reduction from initial cost.
Current priority (Python integer arithmetic): """
QUESTION = """Identify the main weakness and propose one specific change to
the priority function. State your reasoning in up to 35 words."""
SYNTAX = """Implement your idea as a replacement priority. Output one short
integer expression using only u,w,g,a,s,r and integer literals 0..1000.
Allowed: + - * abs(x) min(x,y) max(x,y) and // by a positive integer or
(variable + positive integer). No assignments, conditionals, prose or decimals."""


def panel(target: str, block: int, generation: int, split: str) -> list[tuple[str, int]]:
    others = [d for d in trial.DOMAINS if d != target]
    start = 12000 + 64 * block + 32 * generation
    indices = {"show": range(8), "select": range(8, 32)}[split]
    return [(others[i % 2], start + i) for i in indices]


def observations(tasks: list[trial.Problem], rule: str) -> list[list]:
    logs = []
    for task in tasks:
        trace = []
        row = trial.solve(task, rule, extended=True, trace=trace)
        logs.append([row["initial"], row["cost"], "".join(trace)])
    return logs


def propose(ask: Ask, parent: str, seed: int, logs: list, show: bool) -> dict:
    base = TASK + parent + "\n"
    context = ""
    if show:
        context = (
            "Runs [initial cost, final cost, steps]. Letters a,b,c,d denote moves "
            "in the listed order. Uppercase means accepted.\n" + compact(logs) + "\n"
        )
    advice = ask(base + context + QUESTION, seed, ("advice",)).get("advice", "")
    rule = ask(base + "Your idea: " + advice + "\n" + SYNTAX, seed + 1, ("rule",)).get("rule", "")
    return dict(advice=advice, rule=rule)


def select(parent: str, child: str, grade: Callable[[str], float]) -> dict:
    original = grade(parent)
    try:
        trial.compile_rule(child, extended=True)
    except ValueError:
        score = None
    else:
        score = grade(child)
    winner = child if score is not None and score > original else parent
    return dict(parent=parent, parent_score=original, candidate_score=score, next=winner)


def grader(tasks: list[trial.Problem]) -> Callable[[str], float]:
    @cache
    def grade(rule: str) -> float:
        return mean(trial.reduction(trial.solve(task, rule, extended=True)) for task in tasks)

    return grade


def fit(root: Path, live: bool) -> dict:
    frozen = {d: [] for d in trial.DOMAINS}
    for b in range(rep.BLOCKS):
        for i, d in enumerate(trial.DOMAINS):
            start = rep.rule(PARENTS[d][b])
            rules = {"parent": start}
            folder = root / f"block{b}" / d
            ask = recorder(folder, live=live)
            runs = []
            for g in range(2):
                shown = [trial.problem(k, j, 16) for k, j in panel(d, b, g, "show")]
                grade = grader([trial.problem(k, j, 16) for k, j in panel(d, b, g, "select")])
                seed = 110000 + 100 * b + 10 * i + 2 * g
                for arm in random.Random(seed).sample(ARMS, 2):
                    parent = rules.get(f"{arm}{g}", start)
                    logs = observations(shown, parent) if arm == "records" else []
                    reply = propose(ask, parent, seed, logs, arm == "records")
                    decision = select(
                        parent, reply["rule"] if reply["advice"].strip() else "", grade
                    )
                    runs.append(dict(generation=g + 1, arm=arm, logs=logs, **reply, **decision))
                    rules[f"{arm}{g + 1}"] = decision["next"]
            (folder / "decisions.json").write_text(json.dumps(runs, indent=2) + "\n")
            frozen[d].append(rules)
            print(
                b,
                d,
                [
                    (v["arm"], v["candidate_score"] is not None, v["next"] != v["parent"])
                    for v in runs
                ],
                flush=True,
            )
    (root / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def evaluate(root: Path, frozen: dict) -> dict:
    panels = {}
    for target in trial.DOMAINS:
        blocks = frozen[target]
        if len(blocks) != rep.BLOCKS:
            raise ValueError("incomplete blocks")
        arms = {arm: [b[arm] for b in blocks] for arm in blocks[0]}
        # The previous hand-built control is never part of the model context.
        arms["cap"] = [f"({p.replace('+-', '-')})-100*100*(u//32)" for p in arms["parent"]]
        arms["balanced"] = ["-u"] * len(blocks)
        rules = sorted({rule for items in arms.values() for rule in items})
        data = []
        for seed in TEST:
            task = trial.problem(target, seed, 16)
            rows = {p: trial.solve(task, p, extended=True) for p in rules}
            if any(max(rows[p]["uses"]) > 32 for p in arms["cap"]):
                raise ValueError("cap violated")
            if target == "compression":
                raw, pairs = trial.corpus(seed, 16)
                for row in rows.values():
                    payload = trial.pack(raw, pairs, row["order"])
                    if len(payload) != row["cost"] or trial.unpack(payload) != raw:
                        raise ValueError("invalid compression")
            data.append(dict(seed=seed, outcomes=rows))
        (root / f"test_{target}.json").write_text(compact(data) + "\n")
        panels[target] = {
            name: np.array(
                [
                    [
                        (trial.reduction(row), max(row["uses"]) >= 48)
                        for row in (v["outcomes"][rule] for v in data)
                    ]
                    for rule in items
                ]
            )
            for name, items in arms.items()
        }
    panels["mean"] = {
        name: np.mean([panel[name] for panel in panels.values()], axis=0)
        for name in panels[trial.DOMAINS[0]]
    }
    contrasts = [
        ("records2", "alone2"),
        ("records1", "alone1"),
        ("records2", "parent"),
        ("alone2", "parent"),
        ("records2", "records1"),
        ("alone2", "alone1"),
        ("records2", "cap"),
        ("records2", "balanced"),
        ("cap", "parent"),
    ]
    report = {}
    for d, values in panels.items():
        report[d] = dict(
            reduction={k: float(v[:, :, 0].mean()) for k, v in values.items()},
            heavy={k: float(v[:, :, 1].mean()) for k, v in values.items()},
            paired={
                f"{a}_vs_{b}": rep.paired(values[a][:, :, 0], values[b][:, :, 0])
                for a, b in contrasts
            },
        )
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "diagnosis"
    frozen = fit(root, args.live)
    for d, result in evaluate(root, frozen).items():
        print(d, result["paired"]["records2_vs_alone2"], flush=True)


if __name__ == "__main__":
    main()
