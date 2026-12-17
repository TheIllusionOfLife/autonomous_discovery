"""Train parent-ranking and edit-depth programs on arithmetic tasks.

The primary comparison is feedback vs fresh proposals on paired new panels.
Search budget is 32 children, including invalid proposals. The fitness function,
mutation primitive and evaluation of the highest fitness child stay fixed.
"""

import argparse
import json
import random
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from autonomous_discovery import probe_evolution as evo
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, compact, expression, recorder

type Rule = tuple[str, str]
type Table = tuple[np.ndarray, evo.Cases]
type Fitness = Callable[[Rule], int]
GREEDY = ("f", "1")
RESTART = ("0", "1")
DOMAINS = ("subsets", "locations")
# Four distinct initial states from the preceding pilot, including its fallback.
STARTS = (
    ("n * (c - 1) + t", "c * t"),
    evo.FALLBACK,
    ("n * (c // 2) + t", "c * t"),
    ("n * (c // 2) + t", "c * c + n"),
)
PROMPT = """Design a search algorithm for evolving short measurement programs.
Each run starts with one program and tests 32 children. Each step you rank
all valid earlier programs. HIGHEST rank becomes parent (ties: oldest).
Then choose depth, how many successive random local syntax edits to apply
to this parent before scoring the child. Depth is clamped to 1..3.
Write two short integer Python expressions, rank and depth. Variables:
f = candidate's fitness (exact hits out of 48), b = best fitness so far,
a = candidate age in steps, u = times used as parent, l = character length,
s = steps since best improved, r = steps left including this one.
Use ONLY these variables, small integers, + - * abs(x) min(x,y) max(x,y).
No assignments, conditions, comments or prose. The best fitness program
is returned. Objective: total correct on four unseen panels of 96 cases.
If given your earlier proposals and total scores, try to improve them."""


def validate(rule: Rule) -> None:
    for code in rule:
        if any(symbol in code for symbol in "/%^#"):
            raise ValueError("invalid policy operator")
        expression(code)(f=1, b=1, a=1, u=0, l=1, s=0, r=32)


def optimize(
    rule: Rule, start: evo.Program, assess: Fitness, run: int, *, limit_edits: bool = False
) -> list[dict]:
    validate(rule)
    rank, depth = map(expression, rule)
    rows = [dict(program=start, score=assess(start), uses=0)]
    high = rows[0]["score"]
    improved = 0
    remaining = 32
    for step in range(1, 33):
        if remaining == 0:
            break
        states = {
            j: dict(
                f=row["score"],
                b=high,
                a=step - j,
                u=row["uses"],
                l=sum(map(len, row["program"])),
                s=step - 1 - improved,
                r=33 - step,
            )
            for j, row in enumerate(rows)
            if row["score"] is not None
        }
        parent = max(states, key=lambda j: rank(**states[j]))
        count = max(1, min(3, depth(**states[parent])))
        if limit_edits:
            count = min(count, remaining)
            remaining -= count
        rows[parent]["uses"] += 1
        child = rows[parent]["program"]
        for edit in range(count):
            child = evo.mutate(child, 90000 + 100 * run + step - 1 + 100000 * edit)
        try:
            evo.validate(child)
        except ValueError:
            score = None
        else:
            score = assess(child)
            if score > high:
                high, improved = score, step
        rows.append(dict(parent=parent, depth=count, program=child, score=score, uses=0))
    return rows


def propose(ask: Ask, assess: Fitness, run: int) -> dict:
    arms = {"fresh": [], "memory": []}
    for i in range(4):
        seed = 110000 + 100 * run + i
        order = random.Random(seed).sample(list(arms), 2) if i else ["fresh"]
        for arm in order:
            prompt = PROMPT
            if arm == "memory":
                prompt += "\nPrior rules and total hits (null = invalid): " + compact(arms[arm])
            reply = ask(prompt, seed, ("rank", "depth"))
            rule = (reply.get("rank", ""), reply.get("depth", ""))
            try:
                validate(rule)
            except ValueError:
                score = None
            else:
                score = assess(rule)
            rows = dict(program=rule, score=score)
            arms[arm].append(rows)
            if not i:
                arms["memory"].append(rows)
    return arms


def freeze(runs: list[dict], assess: Fitness) -> dict[str, Rule]:
    result = {}
    for arm in ("fresh", "memory"):
        candidates = []
        for run in runs:
            valid = [row for row in run[arm] if row["score"] is not None]
            candidates.append(evo.best(valid) if valid else GREEDY)
        result[arm] = max(candidates, key=assess)
    return result


def panels(domain: str, run: int) -> tuple[Table, Table]:
    """Independent sets of 18 experiments, with all 256 secrets tested at the end."""
    rng = random.Random(210000 + 100 * DOMAINS.index(domain) + run)

    def table(fit: bool) -> Table:
        if domain == "subsets":
            # A measurement counts how many of the chosen bits are present.
            probes = rng.sample(range(1, 256), 18)
            values = np.array([[(x & p).bit_count() for p in probes] for x in range(256)])
        else:
            # Coarse Manhattan distances to landmarks on a 16 by 16 grid.
            probes = rng.sample(range(256), 18)
            values = np.array(
                [
                    [(abs(x // 16 - p // 16) + abs(x % 16 - p % 16)) // 6 for p in probes]
                    for x in range(256)
                ]
            )
        targets = rng.sample(range(256), 48) if fit else range(256)
        return values, [(t, (0, 1, 2)) for t in targets]

    return table(True), table(False)


def contest(
    fit: Table, test: Table, run: int, *, limit_edits: bool = False
) -> Callable[[Rule], dict]:
    """A new search for every rule on a common founder and common random edits."""

    @cache
    def fitness(program: evo.Program) -> int:
        return sum(r["hit"] for r in evo.evaluate(*fit, program))

    @cache
    def outcome(program: evo.Program) -> list[dict]:
        return evo.evaluate(*test, program)

    @cache
    def play(rule: Rule) -> dict:
        history = optimize(rule, STARTS[run % 4], fitness, run, limit_edits=limit_edits)
        program = evo.best(history)
        rows = outcome(program)
        return dict(program=program, score=sum(r["hit"] for r in rows), history=history, rows=rows)

    return play


def grade(space: evo.Space, offset: int) -> Fitness:
    fits = evo.cases(space, "dev")
    tests = evo.cases(space, "selection")
    group = []
    for i in range(offset, offset + 4):
        # Non-overlapping subsets for proposal feedback and final selection.
        fit = (space.values, fits[i::8][:48])
        test = (space.values, tests[i::8][:96])
        group.append(contest(fit, test, i))

    @cache
    def total(rule: Rule) -> int:
        return sum(play(rule)["score"] for play in group)

    return total


def learn(folder: Path, live: bool) -> dict:
    space = evo.catalogue()
    develop = grade(space, 0)
    select = grade(space, 4)
    runs = []
    for i in range(4):
        path = folder / f"run{i}"
        run = propose(recorder(path, live=live), develop, i)
        runs.append(run)
        (path / "proposals.json").write_text(json.dumps(run, indent=2) + "\n")
        print("Completed policy search", i, flush=True)
    frozen = freeze(runs, select)
    summary = dict(rules=frozen, selection={k: select(v) for k, v in frozen.items()})
    (folder / "frozen.json").write_text(json.dumps(summary, indent=2) + "\n")
    return frozen


def transfer(
    folder: Path, frozen: dict[str, Rule], *, limit_edits: bool = False, cohort: int = 0
) -> dict:
    rank, depth = frozen["memory"]
    rules = dict(
        **frozen,
        greedy=GREEDY,
        restart=RESTART,
        double=("f", "2"),
        triple=("f", "3"),
        rank_only=(rank, "1"),
        depth_only=("f", depth),
    )
    if cohort == 2:
        rules["original"] = PINNED
    report = {}
    for domain in DOMAINS:
        results = {k: [] for k in [*rules, "collision", "previous"]}
        for i in range(16):
            fit, test = panels(domain, i + 16 * cohort)
            play = contest(
                fit,
                test,
                run_seed(domain, i + 16 * cohort),
                limit_edits=limit_edits,
            )
            runs = {k: play(rule) for k, rule in rules.items()}
            for name, program in (
                ("collision", evo.COLLISION),
                ("previous", evo.FROZEN["inherit"]),
            ):
                rows = evo.evaluate(*test, program)
                runs[name] = dict(program=program, score=sum(r["hit"] for r in rows), rows=rows)
            for k, v in runs.items():
                results[k].append(v["score"])
            (folder / f"{domain}{i}.json").write_text(compact(runs) + "\n")
        report[domain] = dict(
            totals={k: sum(v) for k, v in results.items()},
            panels=results,
            memory_vs={k: evo.paired(results["memory"], v) for k, v in results.items()},
        )
    return report


# Both arms independently selected this exact rule. Pin it for offline transfer.
PINNED = ("b - f + a - u + l + s", "min(3, max(1, abs(f - b) + s))")


ALPHABET = ("f", "b", "a", "u", "l", "s", "r", "1", "2")


def refine(assess: Fitness, run: int) -> dict:
    """Apply the same local edits at the outer level, using policy variables."""
    first = dict(program=PINNED, score=assess(PINNED))
    arms = {"fresh": [first], "memory": [first]}
    for i in range(12):
        for arm, rows in arms.items():
            parent = 0
            if arm == "memory":
                parent = max(
                    (j for j, r in enumerate(rows) if r["score"] is not None),
                    key=lambda j: rows[j]["score"],
                )
            rule = evo.mutate(rows[parent]["program"], 310000 + run * 100 + i, leaves=ALPHABET)
            try:
                validate(rule)
            except ValueError:
                score = None
            else:
                score = assess(rule)
            rows.append(dict(program=rule, score=score, parent=parent))
    return arms


def refine_and_freeze(folder: Path) -> dict[str, Rule]:
    space = evo.catalogue()
    develop, select = grade(space, 0), grade(space, 4)
    runs = []
    for i in range(4):
        runs.append(refine(develop, i))
        (folder / f"search{i}.json").write_text(json.dumps(runs[-1], indent=2) + "\n")
        print("Completed outer search", i, flush=True)
    frozen = freeze(runs, select)
    summary = dict(rules=frozen, selection={k: select(v) for k, v in frozen.items()})
    (folder / "frozen.json").write_text(json.dumps(summary, indent=2) + "\n")
    return frozen


# Panels 0..31 cross the budgets from the original comparison. Reserve
# 48..79 for replication. Panels 32..47 were used for outer refinement.
PAIRED = (*range(32), *range(48, 80))
PAIRED_RULES = {
    "greedy": GREEDY,
    "gemma": PINNED,
    "rank_only": (PINNED[0], "1"),
    "depth_only": ("f", PINNED[1]),
    "outer_restart": ("b - f + a - u * s + l + s", PINNED[1]),
    "outer_inherit": ("b - f + s - u * s + l + s", PINNED[1]),
}


def run_seed(domain: str, index: int) -> int:
    cohort, i = divmod(index, 16)
    return 100 + 32 * cohort + 16 * DOMAINS.index(domain) + i


def paired_panel(domain: str, index: int) -> dict:
    fit, test = panels(domain, index)
    result = {}
    for key in ("children", "edits"):
        play = contest(fit, test, run_seed(domain, index), limit_edits=key == "edits")
        metrics = {}
        for name, rule in PAIRED_RULES.items():
            trial = play(rule)
            history = trial["history"][1:]
            metrics[name] = dict(
                score=trial["score"],
                program=list(trial["program"]),
                candidates=len(history),
                edits=sum(r["depth"] for r in history),
            )
        result[key] = metrics
    return result


def compare(rows: list[dict]) -> dict:
    return {
        name: dict(
            hits=sum(r[name]["score"] for r in rows),
            edits=sum(r[name]["edits"] for r in rows),
            candidates=sum(r[name]["candidates"] for r in rows),
            **evo.paired([r[name]["score"] for r in rows], [r["greedy"]["score"] for r in rows]),
        )
        for name in rows[0]
    }


def paired_trial(folder: Path) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    report = {}
    for domain in DOMAINS:
        rows = {}
        for i in PAIRED:
            rows[i] = paired_panel(domain, i)
            if (i + 1) % 16 == 0:
                print("Completed", domain, i + 1, flush=True)
        (folder / f"{domain}.json").write_text(compact(rows) + "\n")
        report[domain] = {
            split: {key: compare([rows[i][key] for i in indices]) for key in ("children", "edits")}
            for split, indices in (("crossover", PAIRED[:32]), ("replication", PAIRED[32:]))
        }
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for domain, groups in report.items():
        for split, results in groups.items():
            for key, scores in results.items():
                print(domain, split, key, {k: v["hits"] for k, v in scores.items()})


def capacity(values: np.ndarray, fixed: int, budget: int) -> int:
    """Maximum exact hits over all rows, with a fixed prefix and adaptive suffix.

    Each leaf can identify exactly one secret. Merge equal rows, then maximize
    the sum of attainable leaves over all outputs of the next probe. Previously
    queried probes are constant on each child and never need to be tracked.
    """
    unique = np.unique(values, axis=0).tolist()
    groups = {}
    for i, row in enumerate(unique):
        groups.setdefault(tuple(row[:fixed]), []).append(i)

    @cache
    def leaves(ids: tuple[int, ...], remaining: int) -> int:
        if remaining == 0 or len(ids) == 1:
            return 1
        best = 1
        for p in range(fixed, values.shape[1]):
            parts = {}
            for i in ids:
                parts.setdefault(unique[i][p], []).append(i)
            if len(parts) == 1:
                continue
            count = (
                len(parts)
                if remaining == 1
                else sum(leaves(tuple(part), remaining - 1) for part in parts.values())
            )
            best = max(best, count)
            if best == len(ids):
                break
        return best

    return sum(leaves(tuple(group), budget) for group in groups.values())


def ceilings(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        results = {}
        for i in PAIRED:
            _, test = panels(domain, i)
            results[i] = dict(
                optimum=capacity(test[0], 3, 3),
                distinguishable=len(np.unique(test[0], axis=0)),
                collision=sum(r["hit"] for r in evo.evaluate(*test, evo.COLLISION)),
                previous=sum(r["hit"] for r in evo.evaluate(*test, evo.FROZEN["inherit"])),
            )
        (folder / f"{domain}.json").write_text(compact(results) + "\n")
        for indices in (PAIRED[:32], PAIRED[32:]):
            print(domain, indices[0], {k: sum(results[i][k] for i in indices) for k in results[0]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--pinned", action="store_true", help="reproduce transfer without Ollama")
    mode.add_argument(
        "--edit-budget",
        action="store_true",
        help="pinned sensitivity run on fresh panels with 32 total edits",
    )
    mode.add_argument("--refine", action="store_true", help="evolve the pinned search policy")
    mode.add_argument(
        "--paired", action="store_true", help="compare both budgets on common panels"
    )
    mode.add_argument("--ceilings", action="store_true", help="exact finite identification limits")
    args = parser.parse_args()
    folder = ProjectConfig().data_processed_dir / "search_policy"
    if args.ceilings:
        ceilings(folder / "ceilings")
        return
    if args.paired:
        paired_trial(folder / "paired")
        return
    if args.refine:
        folder = folder / "refine"
        folder.mkdir(parents=True, exist_ok=True)
        frozen = refine_and_freeze(folder)
    elif args.pinned or args.edit_budget:
        frozen = {"fresh": PINNED, "memory": PINNED}
        folder = folder / ("edits" if args.edit_budget else "pinned")
        folder.mkdir(parents=True, exist_ok=True)
    else:
        frozen = learn(folder, args.live)
    print("Frozen", frozen, flush=True)
    report = transfer(
        folder,
        frozen,
        limit_edits=args.edit_budget,
        cohort=2 if args.refine else int(args.edit_budget),
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for domain, stats in report.items():
        print(domain, stats["totals"])


if __name__ == "__main__":
    main()
