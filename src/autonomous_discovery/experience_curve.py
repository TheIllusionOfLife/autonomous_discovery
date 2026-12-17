"""Secondary closed-world probe learning. No LLM, no target scores used in design.

A solver returns the first program consistent with six observations. It learns
three of the six locations from earlier mistakes, given full verification on
source tasks. The catalogue (including targets) is known to every strategy.
The outer operator is that of the first representative, not an invariant.
"""

import json
import random
from dataclasses import dataclass
from itertools import product

import numpy as np

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import GRID

HELD = ("min", "max", "//", "%", "^")
BLOCKS = 16


@dataclass(frozen=True)
class Space:
    values: np.ndarray
    formulas: list[str]
    roots: np.ndarray


def catalogue() -> Space:
    """All functions expressible with two layers of binary operations on the grid."""
    x, y = np.array(GRID, dtype=np.int32).T
    entries = {}

    def add(name: str, row: np.ndarray, root: str) -> None:
        entries.setdefault(row.tobytes(), (name, row, root))

    add("x", x, "leaf")
    add("y", y, "leaf")
    for i in range(6):
        add(str(i), np.full_like(x, i), "leaf")
    ops = {
        "+": np.add,
        "-": np.subtract,
        "*": np.multiply,
        "min": np.minimum,
        "max": np.maximum,
        "//": np.floor_divide,
        "%": np.remainder,
        "^": np.bitwise_xor,
    }
    for _ in range(2):
        parts = list(entries.values())
        for (a, u, _), (b, v, _) in product(parts, repeat=2):
            for op, fn in ops.items():
                if op in ("//", "%") and not v.all():
                    continue
                name = f"{op}({a},{b})" if op in ("min", "max") else f"({a}{op}{b})"
                add(name, fn(u, v), op)
    names, values, roots = zip(*entries.values(), strict=True)
    return Space(np.stack(values), list(names), np.array(roots))


def partition(space: Space, block: int) -> tuple[list[int], list[int]]:
    train = np.flatnonzero(np.isin(space.roots, ["+", "-", "*"])).tolist()
    source = random.Random(1500 + block).sample(train, 128)
    test = []
    for i, op in enumerate(HELD):
        ids = np.flatnonzero(space.roots == op).tolist()
        random.Random(700 + i).shuffle(ids)
        test.extend(ids[24 * block : 24 * (block + 1)])
    return source, test


def survivors(values: np.ndarray, target: int, initial: list[int]) -> np.ndarray:
    ids = np.arange(len(values))
    for p in initial:
        ids = ids[values[ids, p] == values[target, p]]
    return ids


def mistakes(values: np.ndarray, source: list[int], initial: list[int]) -> np.ndarray:
    """Record which probes would have falsified the first matching program."""
    rows = []
    for task in source:
        first = survivors(values, task, initial)[0]
        if first != task:
            rows.append(values[first] != values[task])
    return np.array(rows, dtype=bool).reshape(-1, values.shape[1])


def design(memory: np.ndarray, order: list[int], budget: int) -> list[int]:
    """Greedy coverage with common random ordering for ties and empty memory."""
    choices = order.copy()
    selected = []
    for _ in range(budget):
        counts = memory.sum(axis=0)
        point = max(choices, key=counts.__getitem__)
        choices.remove(point)
        selected.append(point)
        memory = memory[~memory[:, point]]
    return selected


def diverse(values: np.ndarray, initial: list[int], choices: list[int], budget: int) -> list[int]:
    """Without experience, greedily maximize distinguishable catalogue signatures."""
    ids = np.zeros(len(values), dtype=np.int64)
    width = int(np.ptp(values)) + 1

    def signatures(point: int) -> np.ndarray:
        return ids * width + values[:, point]

    for p in initial:
        ids = np.unique(signatures(p), return_inverse=True)[1]
    order = choices.copy()
    selected = []
    for _ in range(budget):
        point = max(order, key=lambda p: len(np.unique(signatures(p))))
        ids = np.unique(signatures(point), return_inverse=True)[1]
        order.remove(point)
        selected.append(point)
    return selected


def identify(
    values: np.ndarray,
    task: int,
    initial: list[int],
    extra: list[int],
    *,
    active: bool = False,
    trace: list[int] | None = None,
    preference: list[int] | None = None,
) -> int:
    ids = survivors(values, task, initial)
    remaining = [p for p in range(values.shape[1]) if p not in initial]
    if preference:
        remaining = preference + [p for p in remaining if p not in preference]
    for p in extra:
        if active and len(ids) > 1:
            # Minimize expected surviving set size for a uniform candidate prior.
            def collisions(point: int) -> int:
                _, counts = np.unique(values[ids, point], return_counts=True)
                return int(counts @ counts)

            p = min(remaining, key=collisions)
        elif p not in remaining:
            p = remaining[0]
        remaining.remove(p)
        if trace is not None:
            trace.append(p)
        ids = ids[values[ids, p] == values[task, p]]
    return int(ids[0])


def evaluate(space: Space, block: int) -> dict:
    source, test = partition(space, block)
    rng = random.Random(2100 + block)
    order = rng.sample(range(len(GRID)), len(GRID))
    initial, choices = order[:3], order[3:]
    strategies = {}
    sizes = {"0": 0, "8": 8, "32": 32, "128": 128, "shuffled": 128, "active": 0}
    if block >= BLOCKS:
        sizes.update(diverse=0, active_memory=128)
    for label, n in sizes.items():
        memory = mistakes(space.values, source[:n], initial)
        if label == "shuffled":
            # Relabel locations jointly, preserving all overlap between failure sets.
            memory[:, choices] = memory[:, rng.sample(choices, len(choices))]
        extra = (
            diverse(space.values, initial, choices, 3)
            if label == "diverse"
            else design(memory, choices, 3)
        )
        correct, probes = [], []
        for task in test:
            trace = initial.copy()
            answer = identify(
                space.values,
                task,
                initial,
                extra,
                active=label in ("active", "active_memory"),
                trace=trace,
                preference=extra if label == "active_memory" else None,
            )
            correct.append(task == answer)
            probes.append(trace)
        strategies[label] = dict(correct=correct, probes=probes, errors=len(memory))
    return dict(source=source, test=test, strategies=strategies)


def run(space: Space, start: int, name_prefix: str) -> None:
    blocks = [evaluate(space, b) for b in range(start, start + BLOCKS)]
    summary = {}
    for name in blocks[0]["strategies"]:
        counts = np.array([b["strategies"][name]["correct"] for b in blocks])
        summary[name] = dict(
            solved=int(counts.sum()),
            tasks=counts.size,
            blocks=counts.sum(axis=1).tolist(),
            families=dict(
                zip(HELD, counts.reshape(-1, 5, 24).sum(axis=(0, 2)).tolist(), strict=True)
            ),
        )
    root = ProjectConfig().data_processed_dir / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    result = dict(programs=len(space.formulas), summary=summary, blocks=blocks)
    (root / f"{name_prefix}.json").write_text(json.dumps(result) + "\n")
    print(name_prefix, len(space.formulas), "programs")
    print(json.dumps(summary, indent=2))


def main() -> None:
    space = catalogue()
    run(space, 0, "curve")
    run(space, BLOCKS, "replication")


if __name__ == "__main__":
    main()
