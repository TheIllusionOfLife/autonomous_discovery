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


def cases(space: Space, split: str, *, replicate: bool = False) -> Cases:
    if split == "transfer":
        excluded = {t for block in range(32) for t in partition(space, block)[0]}
        pools = []
        for i, op in enumerate(("+", "-", "*")):
            pool = sorted(set(np.flatnonzero(space.roots == op).tolist()) - excluded)
            # Preserve the first sample exactly (random.sample may depend on k).
            rng = random.Random(81100 + i)
            original = rng.sample(pool, 640)
            pools.append(
                rng.sample(sorted(set(pool) - set(original)), 640) if replicate else original
            )
        result = []
        for block in range(16):
            start = tuple(random.Random(83100 + block + 16 * replicate).sample(range(121), 3))
            for pool in pools:
                result.extend((t, start) for t in pool[40 * block : 40 * block + 40])
        return result
    blocks = {"dev": range(4), "selection": range(16, 32), "test": range(32, 48)}[split]
    result = []
    for block in blocks:
        if replicate and split == "test":
            block += 16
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


def initial(reply: dict[str, str]) -> Program:
    program = reply.get("primary", ""), reply.get("secondary", "")
    try:
        validate(program)
    except ValueError:
        return FALLBACK
    return program


def mutate(parent: Program, seed: int, *, leaves: tuple[str, ...] | None = None) -> Program:
    """Locally replace a random AST subtree or extend it with one operation."""
    rng = random.Random(seed)
    index = rng.randrange(2)
    tree = ast.parse(parent[index], mode="eval")
    nodes = [
        (owner, key)
        for owner in ast.walk(tree)
        for key, child in ast.iter_fields(owner)
        if isinstance(child, ast.expr)
    ]
    if leaves is not None:
        # The outer language edits arithmetic arguments, never the function
        # names. Keep the original node ordering for old experiment replays.
        nodes = [(o, k) for o, k in nodes if k != "func"]
        nodes.extend(
            (o.args, i)
            for o in ast.walk(tree)
            if isinstance(o, ast.Call)
            for i in range(len(o.args))
        )
    owner, key = rng.choice(nodes)
    original = owner[key] if isinstance(owner, list) else getattr(owner, key)
    leaf = ast.parse(rng.choice(leaves or ("c", "n", "t", "1", "2")), mode="eval").body
    op = rng.choice([ast.Add, ast.Sub, ast.Mult])()
    replacement = rng.choice(
        [
            leaf,
            ast.BinOp(original, op, leaf),
            ast.BinOp(leaf, op, original),
            ast.UnaryOp(ast.USub(), original),
        ]
    )
    if isinstance(owner, list):
        owner[key] = replacement
    else:
        setattr(owner, key, replacement)
    parts = list(parent)
    parts[index] = ast.unparse(tree)
    return parts[0], parts[1]


def mutate_search(
    start: Program,
    assess: Callable[[Program], int],
    run: int,
    patch: Callable[[Program, int], Program] = mutate,
) -> dict:
    first = dict(program=start, score=assess(start))
    arms = {"fresh": [first], "memory": [first]}
    for i in range(32):
        for arm in ("fresh", "memory"):
            parent = start if arm == "fresh" else best(arms[arm])
            candidate = patch(parent, 90000 + 100 * run + i)
            try:
                validate(candidate)
            except ValueError:
                score = None
            else:
                score = assess(candidate)
            arms[arm].append(dict(program=candidate, score=score))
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


def experiment(root: Path, live: bool, *, mutations: bool = False) -> dict:
    space = catalogue()
    data = {s: cases(space, s, replicate=mutations) for s in SPLITS}
    output = root / "mutations" if mutations else root
    output.mkdir(exist_ok=True, parents=True)

    @cache
    def hits(split: str, program: Program) -> list[int]:
        rows = evaluate(space.values, data[split], program)
        return [int(r["hit"]) for r in rows]

    runs = []
    for run in range(RUNS):
        folder = root / f"seed{run}"
        ask = recorder(folder, live=live)

        def assess(p: Program) -> int:
            return sum(hits("dev", p))

        if mutations:
            reply = ask(PROMPT, 73100 + 100 * run, ("primary", "secondary"))
            start = initial(reply)
            result = mutate_search(start, assess, run)
        else:
            result = search(ask, assess, run)
        runs.append(result)
        target = output / f"seed{run}"
        target.mkdir(exist_ok=True)
        (target / "run.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Completed search", run, flush=True)
    summary = freeze_and_test(runs, hits)
    for split in ("test", "transfer"):
        traces = {
            name: evaluate(space.values, data[split], program)
            for name, program in (CONTROLS | summary["frozen"]).items()
        }
        (output / f"{split}.json").write_text(compact(traces) + "\n")
    return summary


# Pin the four winners before opening a final pair of cohorts. This comparison
# can run independently of Ollama and the original local generation records.
FROZEN = {
    "fresh": ("n * (c // 2) + t", "c * t"),
    "memory": ("n * c * t + (c % 2)", "c * c + t"),
    "restart": ("n * (c - -1) + t", "c * t"),
    "inherit": ("c * n * ((t - c) // 2) * c + t", "c * 2 + n"),
    "collision": COLLISION,
}


def confirmation_cases(space: Space, split: str) -> Cases:
    if split == "test":
        return [
            (target, tuple(random.Random(2100 + b).sample(range(121), 121)[:3]))
            for b in range(64, 75)
            for target in partition(space, b)[1]
        ]
    used = {t for b in range(32) for t in partition(space, b)[0]}
    for replicate in (False, True):
        used.update(t for t, _ in cases(space, "transfer", replicate=replicate))
    tasks = []
    for i, op in enumerate(("+", "-", "*")):
        pool = sorted(set(np.flatnonzero(space.roots == op).tolist()) - used)
        chosen = random.Random(94000 + i).sample(pool, 440)
        for b in range(11):
            start = tuple(random.Random(95000 + b).sample(range(121), 3))
            tasks.extend((t, start) for t in chosen[40 * b : 40 * b + 40])
    return tasks


def confirm(root: Path) -> dict:
    space = catalogue()
    root.mkdir(exist_ok=True, parents=True)
    report = {}
    for split in ("test", "transfer"):
        data = confirmation_cases(space, split)
        rows = {k: evaluate(space.values, data, program) for k, program in FROZEN.items()}
        (root / f"{split}.json").write_text(compact(rows) + "\n")
        scores = {k: [int(r["hit"]) for r in traces] for k, traces in rows.items()}
        report[split] = dict(
            hits={k: sum(v) for k, v in scores.items()},
            inherit_vs={
                k: paired(scores["inherit"], v) for k, v in scores.items() if k != "inherit"
            },
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm", action="store_true", help="score pinned rules without a model"
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--mutations", action="store_true", help="secondary search using first proposals"
    )
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "evolution"
    if args.confirm:
        root = root / "confirmation"
        result = confirm(root)
    else:
        result = experiment(root, args.live, mutations=args.mutations)
        if args.mutations:
            root = root / "mutations"
    report = json.dumps(result, indent=2)
    (root / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
