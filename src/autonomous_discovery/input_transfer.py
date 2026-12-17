"""Learn which measurement inputs separate rules from earlier tasks.

Only inputs transfer across alphabets. The new task supplies exact outputs.
The score is unique identification in a fixed catalogue, separate from the
model's ability to propose or implement a rule.
"""

import json
import random
from collections import Counter
from functools import cache
from itertools import combinations, product
from statistics import mean

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.independent_tests import NAMES, Vector, parse_test, tasks, value

RULES = tuple(product((-1, 1), repeat=4))
type Inputs = tuple[Vector, ...]


def folds() -> tuple[list[Vector], list[Vector]]:
    pairs = [(r, tuple(-v for v in r)) for r in RULES if r[0] == 1]
    random.Random(193201).shuffle(pairs)
    return [r for pair in pairs[:4] for r in pair], [r for pair in pairs[4:] for r in pair]


def responses(rule: Vector, suite: Inputs) -> Vector:
    return tuple(value(rule, x) for x in suite)


def winners(history: tuple[Vector, ...], inputs: dict[Vector, Inputs]) -> list[Vector]:
    """Pick suites distinguishing the most pairs within the observed history."""
    scores = {}
    for source in history:
        seen = [responses(rule, inputs[source]) for rule in history]
        scores[source] = sum(a != b for a, b in combinations(seen, 2))
    best = max(scores.values())
    return [r for r, s in scores.items() if s == best]


@cache
def identifies(rule: Vector, suite: Inputs) -> bool:
    observed = responses(rule, suite)
    return all(responses(other, suite) != observed for other in RULES if other != rule)


def curve(inputs: dict[Vector, Inputs], targets: list[Vector]) -> dict[str, float]:
    result = {}
    for k in (1, 2, 4, 8):
        if k > len(inputs):
            break
        scores = []
        for subset in combinations(inputs, k):
            best = winners(subset, inputs)
            scores.append(mean(identifies(t, inputs[s]) for s in best for t in targets))
        result[str(k)] = mean(scores)
    return result


@cache
def uniform_rate(points: Inputs) -> float:
    """Exact identification probability for four uniform draws with replacement."""
    success = 0
    for target in RULES:
        matches = Counter(
            frozenset(r for r in RULES if value(r, x) == value(target, x)) for x in points
        )
        states = Counter({frozenset(RULES): 1})
        for _ in range(4):
            updated = Counter()
            for remaining, count in states.items():
                for possible, frequency in matches.items():
                    updated[remaining & possible] += count * frequency
            states = updated
        success += states[frozenset([target])]
    return success / (len(RULES) * len(points) ** 4)


def run(records: list[dict]) -> dict:
    pools = {name: {} for name in NAMES}
    for task, record in zip(tasks(), records, strict=True):
        if len(record["tests"]) != 4:
            raise ValueError("four test slots required")
        # Charge unparseable slots. Discard all generated labels.
        pools[task.names][task.goal] = tuple(
            t[0] for raw in record["tests"] if (t := parse_test(raw))
        )
    left, right = folds()
    panels = {}
    for source, destination in ((NAMES[0], NAMES[1]), (NAMES[1], NAMES[0])):
        for i, (train, held) in enumerate(((left, right), (right, left))):
            pool = {r: pools[source][r] for r in train}
            panels[f"{source}_to_{destination}_{i}"] = curve(pool, held)
    return dict(
        folds=[left, right],
        uniform=uniform_rate(tuple(product(range(4), repeat=4))),
        panels=panels,
        mean={k: mean(panel[k] for panel in panels.values()) for k in ("1", "2", "4", "8")},
    )


def main() -> None:
    root = ProjectConfig().data_processed_dir / "independent_tests"
    report = run(json.loads((root / "records.json").read_text()))
    (root / "input_transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["panels"], report["mean"], report["uniform"])


if __name__ == "__main__":
    main()
