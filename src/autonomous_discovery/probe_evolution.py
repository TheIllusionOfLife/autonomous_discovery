"""Can prior scores improve the next generation of measurement programs?

One common initial proposal, then paired fresh and feedback requests. Rank by
development hits within seed and by selection hits between seeds. Only frozen
champions see test outcomes. The two holdouts have distinct target identities.
"""

import argparse
import ast
import json
import random
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_curve import Space, catalogue, partition, survivors
from autonomous_discovery.experience_trial import Ask, compact, expression, recorder

SPLITS = ("dev", "selection", "test", "transfer")
ROUNDS = 6
RUNS = 5
COLLISION = ("-c*c", "0")
FALLBACK = ("0", "0")
CONTROLS = {
    "first": FALLBACK,
    "collision": COLLISION,
    "distinct": ("1", "0"),
    "distinct_balance": ("1", "-c*c"),
}
type Program = tuple[str, str]
type Cases = list[tuple[int, tuple[int, ...]]]


def cases(space: Space, split: str) -> Cases:
    if split == "transfer":
        excluded = {t for block in range(32) for t in partition(space, block)[0]}
        pools = []
        for i, op in enumerate(("+", "-", "*")):
            pool = sorted(set(np.flatnonzero(space.roots == op).tolist()) - excluded)
            pools.append(random.Random(81100 + i).sample(pool, 640))
        result = []
        for block in range(16):
            start = tuple(random.Random(83100 + block).sample(range(121), 3))
            for pool in pools:
                result.extend((t, start) for t in pool[40 * block : 40 * block + 40])
        return result
    blocks = {"dev": range(4), "selection": range(16, 32), "test": range(32, 48)}[split]
    result = []
    for block in blocks:
        start = tuple(random.Random(2100 + block).sample(range(121), 121)[:3])
        result.extend((t, start) for t in partition(space, block)[1])
    return result


def validate(program: Program) -> None:
    for code in program:
        fn = expression(code)
        for node in ast.walk(ast.parse(code.strip(), mode="eval")):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or node.right.value <= 0
                ):
                    raise ValueError("only positive literal divisors")
        fn(c=1, n=2, t=1)


@cache
def scorer(code: str) -> Callable[..., int]:
    return expression(code)


def choose(values: np.ndarray, points: list[int], program: Program, t: int) -> int:
    """Group predictions independently at each probe. No secret index is available."""
    n = len(values)
    if n == 1 or program == FALLBACK:
        return points[0]
    # Encode (column, predicted value) pairs, then count how many buckets
    # have each size per column. Evaluate generated code only on distinct sizes.
    width = int(np.ptp(values)) + 1
    keys = values[:, points] + width * np.arange(len(points))
    unique, counts = np.unique(keys.ravel(), return_counts=True)
    columns = (unique - int(values.min())) // width
    sizes, inverse = np.unique(counts, return_inverse=True)
    eligible = np.arange(len(points))
    for code in program:
        fn = scorer(code)
        weights = [fn(c=int(c), n=n, t=t) for c in sizes]
        dtype = object if max(map(abs, weights)) * n >= 2**62 else np.int64
        totals = np.zeros(len(points), dtype=dtype)
        np.add.at(totals, columns, np.array(weights, dtype=dtype)[inverse])
        eligible = eligible[totals[eligible] == totals[eligible].max()]
        if len(eligible) == 1:
            break
    return points[int(eligible[0])]


def evaluate(values: np.ndarray, data: Cases, program: Program) -> list[dict]:
    validate(program)
    rows = []
    for target, initial in data:
        points = list(initial)
        remaining = [p for p in range(values.shape[1]) if p not in points]
        ids = survivors(values, target, points)
        for t in (3, 2, 1):
            p = choose(values[ids], remaining, program, t)
            points.append(p)
            remaining.remove(p)
            ids = ids[values[ids, p] == values[target, p]]
        answer = int(ids[0])
        rows.append(dict(target=target, answer=answer, points=points, hit=answer == target))
    return rows


PROMPT = """Invent a scoring program to identify one unknown integer function.
After three initial measurements, you can choose three more, one at a time.
For each possible next measurement, the n remaining functions are partitioned
by predicted output. For EACH nonempty bucket of size c, compute your integer
primary expression. SUM across buckets. Choose the measurement with MAXIMUM
total. For ties maximize the sum of your secondary expression, then first index.
Variable t is measurements left including this one (3,2,1). After observing the
true output keep only its bucket. Final guess is the first surviving function.
Goal: maximize exact hits on 480 development tasks. Return two short Python
integer expressions using ONLY c,n,t, small integer literals, + - * abs(a)
min(a,b) max(a,b) and // or % by positive integer literals. No assignments,
powers, comments or prose. If prior results are present improve on them by
trying a different rule. Return keys primary and secondary."""


def search(ask: Ask, assess: Callable[[Program], int], run: int) -> dict:
    arms = {"fresh": [], "memory": []}
    for i in range(ROUNDS):
        seed = 73100 + 100 * run + i
        for arm in random.Random(seed).sample(list(arms), 2):
            if i == 0 and arms["fresh"]:
                arms["memory"].append(arms["fresh"][0])
                continue
            if i == 0 and arms["memory"]:
                arms["fresh"].append(arms["memory"][0])
                continue
            prompt = PROMPT
            if arm == "memory" and i:
                prompt += "\nPrior programs and exact hits (null means invalid): " + compact(
                    arms[arm]
                )
            reply = ask(prompt, seed, ("primary", "secondary"))
            program = (reply.get("primary", ""), reply.get("secondary", ""))
            try:
                validate(program)
            except ValueError:
                score = None
            else:
                score = assess(program)
            arms[arm].append(dict(program=program, score=score))
    return arms


def best(rows: list[dict]) -> Program:
    valid = [row for row in rows if row["score"] is not None]
    return max(valid, key=lambda row: row["score"])["program"] if valid else FALLBACK


def paired(left: list[int], right: list[int]) -> dict:
    return dict(
        wins=sum(a > b for a, b in zip(left, right, strict=True)),
        losses=sum(a < b for a, b in zip(left, right, strict=True)),
    )


def freeze_and_test(runs: list[dict], hits: Callable[[str, Program], list[int]]) -> dict:
    finalists = {}
    frozen = {}
    for arm in ("fresh", "memory"):
        finalists[arm] = []
        for run in runs:
            program = best(run[arm])
            finalists[arm].append(dict(program=program, score=sum(hits("selection", program))))
        frozen[arm] = best(finalists[arm])
    result = dict(finalists=finalists, frozen=frozen)
    for split in ("test", "transfer"):
        scores = {name: hits(split, program) for name, program in (CONTROLS | frozen).items()}
        result[split] = dict(
            hits={k: sum(v) for k, v in scores.items()},
            memory_vs={k: paired(scores["memory"], v) for k, v in scores.items() if k != "memory"},
            per_seed={
                k: [sum(hits(split, row["program"])) for row in v] for k, v in finalists.items()
            },
        )
    return result


def experiment(root: Path, live: bool) -> dict:
    space = catalogue()
    data = {s: cases(space, s) for s in SPLITS}

    @cache
    def hits(split: str, program: Program) -> list[int]:
        rows = evaluate(space.values, data[split], program)
        return [int(r["hit"]) for r in rows]

    runs = []
    for run in range(RUNS):
        folder = root / f"seed{run}"
        ask = recorder(folder, live=live)
        result = search(ask, lambda p: sum(hits("dev", p)), run)
        runs.append(result)
        (folder / "run.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Completed search", run, flush=True)
    summary = freeze_and_test(runs, hits)
    for split in ("test", "transfer"):
        traces = {
            name: evaluate(space.values, data[split], program)
            for name, program in (CONTROLS | summary["frozen"]).items()
        }
        (root / f"{split}.json").write_text(compact(traces) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "evolution"
    report = json.dumps(experiment(root, args.live), indent=2)
    (root / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
