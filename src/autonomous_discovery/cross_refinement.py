"""Offline follow-up: inherit or restart edits, then transfer at twice the size.

One-source results average the two individual source policies per target instance.
A two-source policy uses twelve cases from each source. No best-source oracle.
"""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np

from autonomous_discovery import cross_domain as trial
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import compact
from autonomous_discovery.probe_evolution import mutate

# The four first draws after applying the predeclared fallback to invalid ones.
STARTS = [
    "max(0, (r * (w + 1)) // (u + 1)) - a - s",
    "max(0, (r * (w + 1)) // (u + 1)) - s - a",
    "-u",
    "-u",
]
# Excluding failed runs changed just one pooled finalist relative to STARTS[0].
VALID_ROUTE_POOL = "r * (w + 1) // (u + 1) - a - s * 2 + g"


def edit(parent: str, seed: int) -> str:
    # The existing mutator selects one of two components. Both start identical.
    pair = mutate((parent, parent), seed, leaves=("u", "w", "g", "a", "s", "r", "1", "2"))
    return pair[random.Random(seed).randrange(2)]


def evolve(
    start: str, grade: Callable[[str], int], run: int, patch: Callable[[str, int], str] = edit
) -> dict:
    first = dict(rule=start, score=grade(start))
    arms = {"restart": [first], "inherit": [first]}
    for i in range(12):
        for name, rows in arms.items():
            parent = 0
            if name == "inherit":
                parent = max(
                    (j for j, r in enumerate(rows) if r["score"] is not None),
                    key=lambda j: rows[j]["score"],
                )
            child = patch(rows[parent]["rule"], 57100 + 100 * run + i)
            try:
                trial.compile_rule(child)
            except ValueError:
                score = None
            else:
                score = grade(child)
            rows.append(dict(parent=parent, rule=child, score=score))
    return arms


def fit(folder: Path, pooled: bool) -> dict:
    result = {}
    for d in trial.DOMAINS:
        grade = trial.grader(d, "train", pooled=pooled)
        select = trial.grader(d, "select", pooled=pooled)
        runs = [evolve(start, grade, i) for i, start in enumerate(STARTS)]
        result[d] = {k: trial.select_runs([run[k] for run in runs], select) for k in runs[0]}
        label = "pool" if pooled else "single"
        (folder / f"{label}_{d}.json").write_text(compact(runs) + "\n")
    return result


def arms_for(target: str, single: dict, pooled: dict) -> dict[str, list[str]]:
    others = [d for d in trial.DOMAINS if d != target]
    arms = {k: [v] for k, v in trial.CONTROLS.items()}
    if "inherit" in pooled[target]:
        arms["unselected"] = STARTS
        arms["valid_single"] = [STARTS[0]]
        arms["valid_pool"] = [VALID_ROUTE_POOL if target == "route" else STARTS[0]]
    for k in pooled[target]:
        arms[f"single_{k}"] = [single[d][k] for d in others]
        arms[f"pool_{k}"] = [pooled[target][k]]
        for source in others:
            arms[f"{source}_{k}"] = [single[source][k]]
    return arms


def paired(left: list[float], right: list[float]) -> dict:
    """Descriptive 95% paired bootstrap over target cases, conditional on selection."""
    diff = np.array([100 * (a - b) for a, b in zip(left, right, strict=True)])
    rng = np.random.default_rng(7711)
    means = rng.choice(diff, (4000, len(diff))).mean(axis=1)
    return dict(
        delta_pp=round(float(diff.mean()), 5),
        interval_pp=np.quantile(means, [0.025, 0.975]).round(5).tolist(),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def confirm(
    folder: Path, target: str, arms: dict[str, list[str]], *, extended: bool = False
) -> dict:
    codes = sorted({c for rules in arms.values() for c in rules})
    reductions = {k: [] for k in arms}
    data = []
    for seed in trial.seeds("extended" if extended else "confirm"):
        task = trial.problem(target, seed, 16)
        outcomes = {c: trial.solve(task, c, extended=extended) for c in codes}
        if target == "compression":
            raw, pairs = trial.corpus(seed, 16)
            for row in outcomes.values():
                payload = trial.pack(raw, pairs, row["order"])
                if len(payload) != row["cost"] or trial.unpack(payload) != raw:
                    raise ValueError("invalid compressed result")
        for k, rules in arms.items():
            reductions[k].append(mean(trial.reduction(outcomes[c]) for c in rules))
        data.append(dict(seed=seed, outcomes=outcomes))
    (folder / f"confirm_{target}.json").write_text(compact(data) + "\n")
    final, base = ("memory", "fresh") if extended else ("inherit", "restart")
    comparisons = [
        (f"pool_{final}", f"single_{final}"),
        (f"pool_{final}", f"pool_{base}"),
        (f"single_{final}", f"single_{base}"),
        (f"pool_{final}", "balanced"),
        (f"single_{final}", "balanced"),
    ]
    if not extended:
        comparisons.extend([("valid_pool", "valid_single"), ("valid_single", "balanced")])
    for d in trial.DOMAINS:
        if d != target:
            comparisons.extend([(f"{d}_{final}", "balanced"), (f"{d}_{final}", f"{d}_{base}")])
    return dict(
        reduction={k: mean(vals) for k, vals in reductions.items()},
        paired={
            f"{left}_vs_{right}": paired(reductions[left], reductions[right])
            for left, right in comparisons
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="test the new grammar on reserved cases"
    )
    parser.add_argument(
        "--valid-only", action="store_true", help="exclude failed runs in the extended replay"
    )
    args = parser.parse_args()
    if args.valid_only and not args.extended:
        parser.error("--valid-only requires --extended")
    root = ProjectConfig().data_processed_dir / "cross_domain"
    if args.valid_only:
        archive = root / "extended"

        def reselect(source: Path, pooled: bool) -> dict:
            runs = [
                json.loads((source / f"run{i}" / "history.json").read_text()) for i in range(4)
            ]
            return trial.select_histories(runs, pooled=pooled, extended=True, valid_only=True)

        single = reselect(archive, False)
        pooled = reselect(archive / "pool", True)
        folder = archive / "valid_only"
        folder.mkdir(exist_ok=True)
    elif args.extended:
        folder = root / "extended"
        single = json.loads((folder / "rules.json").read_text())
        pooled = json.loads((folder / "pool" / "rules.json").read_text())
    else:
        folder = root / "refine"
        folder.mkdir(exist_ok=True, parents=True)
        single = fit(folder, False)
        pooled = fit(folder, True)
    frozen = {d: arms_for(d, single, pooled) for d in trial.DOMAINS}
    (folder / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("Frozen", single, pooled, flush=True)
    report = {}
    for target, arms in frozen.items():
        report[target] = confirm(folder, target, arms, extended=args.extended)
        print(target, next(iter(report[target]["paired"].values())), flush=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
