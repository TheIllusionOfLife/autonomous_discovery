"""Transfer a learned move-selection rule between three permutation problems.

Primary outcome: paired difference in mean fractional cost reduction between
feedback and equally screened blind proposals on each unseen target domain.
The independent large-instance cohort doubles the permutation length.
"""

import argparse
import ast
import json
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from itertools import permutations
from pathlib import Path
from statistics import mean

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import Ask, compact, expression, recorder

DOMAINS = ("route", "schedule", "compression")
DIRECTIONS = tuple(permutations(DOMAINS, 2))
MOVES = ("swap", "insert", "reverse", "rotate")
CONTROLS = {"balanced": "-u", "success": "100*w//(u+1)+a", **{m: m for m in MOVES}}
type Order = tuple[int, ...]


def seeds(split: str) -> range:
    start, size = {
        "train": (1000, 24),
        "select": (2000, 24),
        "test": (3000, 64),
        "large": (4000, 64),
        "confirm": (5000, 256),
        "extended": (6000, 256),
    }[split]
    return range(start, start + size)


def route(points: tuple[tuple[int, int], ...], order: Order) -> int:
    return sum(
        math.ceil(math.dist(points[i], points[j]))
        for i, j in zip((-1,) + order, order + (-1,), strict=True)
    )


def tardiness(jobs: tuple[tuple[int, int, int], ...], order: Order) -> int:
    elapsed = total = 0
    for i in order:
        duration, due, weight = jobs[i]
        elapsed += duration
        total += weight * max(0, elapsed - due)
    return total


def corpus(seed: int, n: int) -> tuple[bytes, tuple[bytes, ...]]:
    """ASCII motifs and the n most frequent adjacent pairs, before replacements."""
    rng = random.Random(seed)
    alphabet = b"ABCDE" if n == 8 else b"ABCDEFG"
    motifs = [bytes(rng.choices(alphabet, k=rng.randint(3, 9))) for _ in range(24)]
    raw = b"".join(rng.choices(motifs, k=80))
    freq = Counter(raw[i : i + 2] for i in range(len(raw) - 1))
    for a in alphabet:
        for b in alphabet:
            freq[bytes((a, b))] += 0
    return raw, tuple(pair for pair, _ in freq.most_common(n))


def pack(raw: bytes, pairs: tuple[bytes, ...], order: Order) -> bytes:
    """Replace literal pairs in priority order. Include the entire decode table."""
    header = bytes((len(pairs),)) + b"".join(pairs)
    for i in order:
        raw = raw.replace(pairs[i], bytes((128 + i,)))
    return header + raw


def unpack(payload: bytes) -> bytes:
    end = 1 + 2 * payload[0]
    data = payload[end:]
    for i in range(payload[0]):
        data = data.replace(bytes((128 + i,)), payload[1 + 2 * i : 3 + 2 * i])
    return data


@dataclass(frozen=True)
class Problem:
    cost: Callable[[Order], int]
    start: Order
    seed: int


def problem(domain: str, seed: int, n: int) -> Problem:
    rng = random.Random(seed)
    if domain == "route":
        points = tuple((rng.randrange(1000), rng.randrange(1000)) for _ in range(n + 1))
        cost = partial(route, points)
    elif domain == "schedule":
        times = [rng.randint(1, 50) for _ in range(n)]
        total = sum(times)
        jobs = tuple(
            (t, rng.randint(total // 5, 9 * total // 10), rng.randint(1, 10)) for t in times
        )
        cost = partial(tardiness, jobs)
    elif domain == "compression":
        raw, pairs = corpus(seed, n)

        def cost(order: Order) -> int:
            return len(pack(raw, pairs, order))
    else:
        raise ValueError(domain)
    return Problem(cost, tuple(random.Random(seed + 10000).sample(range(n), n)), seed)


def optimum(task: Problem) -> int:
    if len(task.start) != 8:
        raise ValueError("exhaustive scoring only for eight elements")
    return min(map(task.cost, permutations(task.start)))


def move(order: Order, op: str, i: int, j: int, cuts: tuple[int, int, int]) -> Order:
    if op == "rotate":
        a, b, c = cuts
        return order[:a] + order[b:c] + order[a:b] + order[c:]
    items = list(order)
    if op == "swap":
        items[i], items[j] = items[j], items[i]
    elif op == "insert":
        items.insert(j, items.pop(i))
    elif op == "reverse":
        a, b = sorted((i, j))
        items[a : b + 1] = reversed(items[a : b + 1])
    else:
        raise ValueError(op)
    return tuple(items)


@cache
def compile_rule(code: str, *, extended: bool = False) -> Callable[..., int]:
    fn = expression(code, max_literal=1000 if extended else 100)
    if "#" in code or "^" in code or "%" in code:
        raise ValueError
    for node in ast.walk(ast.parse(code.strip(), mode="eval")):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv):
            divisor = node.right
            if ast.unparse(divisor) == "u + 1":
                continue
            if (
                extended
                and isinstance(divisor, ast.BinOp)
                and isinstance(divisor.op, ast.Add)
                and isinstance(divisor.left, ast.Name)
                and divisor.left.id in {"u", "w", "g", "a", "s", "r"}
            ):
                # All the state variables are nonnegative throughout the search.
                divisor = divisor.right
            if not (
                isinstance(divisor, ast.Constant)
                and type(divisor.value) is int
                and divisor.value > 0
            ):
                raise ValueError("unsafe or unsupported divisor")
    fn(u=0, w=0, g=0, a=0, s=0, r=64)
    return fn


def solve(
    task: Problem, rule: str, *, extended: bool = False, trace: list[str] | None = None
) -> dict:
    """Every step draws all random choices regardless of policy or acceptance."""
    rng = random.Random(task.seed + 20000)
    order = task.start
    initial = cost = task.cost(order)
    used = [0] * 4
    wins = [0] * 4
    gains = [0] * 4
    last = [-1] * 4
    stale = 0
    fixed = MOVES.index(rule) if rule in MOVES else None
    fn = compile_rule(rule, extended=extended) if fixed is None else None
    for t in range(64):
        priority = rng.sample(range(4), 4)
        i, j = rng.sample(range(len(order)), 2)
        cuts = tuple(sorted(rng.sample(range(len(order) + 1), 3)))
        if fixed is not None:
            k = fixed
        elif t < 4:
            k = next(x for x in priority if used[x] == 0)
        else:
            k = max(
                priority,
                key=lambda x: fn(
                    u=used[x], w=wins[x], g=gains[x], a=t - last[x] - 1, s=stale, r=64 - t
                ),
            )
        candidate = move(order, MOVES[k], i, j, cuts)
        value = task.cost(candidate)
        if trace is not None:
            trace.append(("ABCD" if value < cost else "abcd")[k])
        used[k] += 1
        last[k] = t
        stale += 1
        if value < cost:
            gains[k] += 1000 * (cost - value) // initial
            wins[k] += 1
            stale = 0
            cost, order = value, candidate
    return dict(initial=initial, cost=cost, order=order, uses=used)


def reduction(row: dict) -> float:
    return (row["initial"] - row["cost"]) / max(1, row["initial"])


def metrics(rows: list[dict]) -> dict:
    result = dict(reduction=mean(map(reduction, rows)))
    if rows[0]["optimum"] is not None:
        gaps = [
            (r["initial"] - r["cost"]) / (r["initial"] - r["optimum"])
            for r in rows
            if r["initial"] > r["optimum"]
        ]
        result.update(
            gap_closed=mean(gaps) if gaps else None,
            solved=sum(r["cost"] == r["optimum"] for r in rows),
            at_optimum_initially=len(rows) - len(gaps),
        )
    return result


PROMPT = """Invent one integer priority expression for black-box permutation search.
Each step chooses the move type with the HIGHEST priority. The four types
are swap, insert, reverse and block rotation. Try each once then adapt.
Only strict cost decreases are accepted. 64 attempts total. For each type:
u = attempts, w = accepted attempts, g = total gains in thousandths of initial
cost, a = steps since last use. Global s = consecutive failures, r = steps left.
Goal: maximize mean fractional cost reduction. Previous scores if given are
basis points (higher better, null invalid). Try improving earlier formulas.
Return just the rule using u,w,g,a,s,r, small integer literals, + - * abs(x)
min(x,y) max(x,y) and // with divisor (u+1) or a positive literal. No other
variables, decimals, assignments, conditionals or prose."""


def proposals(
    ask: Ask,
    scores: dict[str, Callable[[str], int]],
    run: int,
    *,
    blind: list[str] | None = None,
    extended: bool = False,
) -> dict:
    histories = {d: dict(fresh=[], memory=[]) for d in DOMAINS}
    for step in range(4):
        seed = 45100 + run * 100 + step
        for source in random.Random(seed).sample([None, *DOMAINS], 4) if step else [None]:
            prompt = PROMPT
            if extended:
                prompt = prompt.replace(
                    "small integer literals", "integer literals 0 through 1000"
                ).replace(
                    "(u+1) or a positive literal",
                    "a positive integer literal or (variable + positive integer literal)",
                )
            if source:
                prompt += "\nPrior rules and scores: " + compact(histories[source]["memory"])
            code = (
                blind[step]
                if source is None and blind is not None
                else ask(prompt, seed, ("rule",)).get("rule", "")
            )
            try:
                compile_rule(code, extended=extended)
            except ValueError:
                valid = False
            else:
                valid = True
            for d in [source] if source else DOMAINS:
                row = dict(rule=code, score=scores[d](code) if valid else None)
                histories[d]["memory" if source else "fresh"].append(row)
                if not step:
                    histories[d]["memory"].append(row)
    return histories


def winner(rows: list[dict]) -> str:
    valid = [r for r in rows if r["score"] is not None]
    return max(valid, key=lambda r: r["score"])["rule"] if valid else "-u"


def initial_rules(draws: list[str]) -> list[str]:
    result = []
    for code in draws:
        try:
            compile_rule(code)
        except ValueError:
            code = "-u"
        result.append(code)
    return result


def pool(target: str, split: str) -> list[tuple[str, int]]:
    others = [d for d in DOMAINS if d != target]
    return [(others[i % 2], seed) for i, seed in enumerate(seeds(split))]


def select_runs(
    runs: list[list[dict]], select: Callable[[str], int], *, valid_only: bool = False
) -> str | None:
    finalists = [
        winner(rows)
        for rows in runs
        if not valid_only or any(r["score"] is not None for r in rows)
    ]
    return max(finalists, key=select, default=None)


def grader(
    domain: str, split: str, *, pooled: bool = False, extended: bool = False
) -> Callable[[str], int]:
    cases = pool(domain, split) if pooled else [(domain, i) for i in seeds(split)]
    tasks = [problem(d, i, 8) for d, i in cases]

    @cache
    def grade(rule: str) -> int:
        return round(10000 * mean(reduction(solve(p, rule, extended=extended)) for p in tasks))

    return grade


def select_histories(
    runs: list[dict], *, pooled: bool, extended: bool, valid_only: bool = False
) -> dict:
    frozen = {}
    for d in DOMAINS:
        select = grader(d, "select", pooled=pooled, extended=extended)
        frozen[d] = {}
        for arm in ("fresh", "memory"):
            rule = select_runs([r[d][arm] for r in runs], select, valid_only=valid_only)
            if rule is None:
                raise ValueError(f"no valid proposals for {d} {arm}")
            frozen[d][arm] = rule
    return frozen


def learn(
    root: Path, live: bool, *, blind_runs: list[list[str]] | None = None, extended: bool = False
) -> dict:
    pooled = blind_runs is not None
    train = {d: grader(d, "train", pooled=pooled, extended=extended) for d in DOMAINS}
    runs = []
    for i in range(4):
        folder = root / f"run{i}"
        run = proposals(
            recorder(folder, live=live),
            train,
            i,
            blind=blind_runs[i] if pooled else None,
            extended=extended,
        )
        runs.append(run)
        (folder / "history.json").write_text(json.dumps(run, indent=2) + "\n")
        print("Finished proposal block", i, flush=True)
    frozen = select_histories(runs, pooled=pooled, extended=extended)
    (root / "rules.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def evaluate(root: Path, frozen: dict) -> dict:
    rules = dict(CONTROLS)
    for source in DOMAINS:
        for arm, code in frozen[source].items():
            rules[f"{source}_{arm}"] = code
    report = {}
    for split, n in (("test", 8), ("large", 16)):
        report[split] = {}
        for target in DOMAINS:
            data = []
            for seed in seeds(split):
                task = problem(target, seed, n)
                exact = optimum(task) if n == 8 else None
                outputs = {code: solve(task, code) for code in set(rules.values())}
                rows = {k: dict(**outputs[code], optimum=exact) for k, code in rules.items()}
                if target == "compression":
                    raw, pairs = corpus(seed, n)
                    for row in outputs.values():
                        payload = pack(raw, pairs, row["order"])
                        if len(payload) != row["cost"] or unpack(payload) != raw:
                            raise ValueError("compression audit failed")
                data.append(dict(seed=seed, rows=rows))
            (root / f"{split}_{target}.json").write_text(compact(data) + "\n")
            report[split][target] = {k: metrics([x["rows"][k] for x in data]) for k in rules}
            print("Finished", split, target, flush=True)
        for source, target in DIRECTIONS:
            scores = report[split][target]
            print(
                split,
                source,
                "->",
                target,
                *(
                    round(100 * scores[f"{source}_{a}"]["reduction"], 3)
                    for a in ("fresh", "memory")
                ),
                flush=True,
            )
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--extended", action="store_true", help="new grammar, both source conditions"
    )
    mode.add_argument(
        "--pool", action="store_true", help="reuse the blind draws on two-source histories"
    )
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "cross_domain"
    if args.pool or args.extended:
        if args.extended:
            root = root / "extended"
        # The original pool always replays the original blind draws.
        learn(root, args.live and args.extended, extended=args.extended)
        blind = [
            [
                row["rule"]
                for row in json.loads((root / f"run{i}" / "history.json").read_text())["route"][
                    "fresh"
                ]
            ]
            for i in range(4)
        ]
        print(
            "Pooled by excluded target",
            learn(root / "pool", args.live, blind_runs=blind, extended=args.extended),
        )
        return
    frozen = learn(root, args.live)
    print("Frozen", frozen, flush=True)
    evaluate(root, frozen)


if __name__ == "__main__":
    main()
