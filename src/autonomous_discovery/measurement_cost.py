"""Estimate future measurement costs from historical greedy decision trees.

Each panel is a known binary prediction table. The secret is uniform over its
distinct rows. A policy only observes the surviving set, never the row index.
Costs inside the recursion are sums over secrets, divided by N at reporting.
"""

import argparse
import json
import random
from collections import defaultdict
from statistics import mean

from autonomous_discovery.config import ProjectConfig

DOMAINS = ("threshold", "switches", "rectangles")
type Feature = tuple[int, int, int]
type Example = tuple[Feature, int]
type Model = dict[Feature, float]


def lower(n: int) -> int:
    """Total depth of an optimally balanced unrestricted binary tree."""
    height = (n - 1).bit_length()
    return n * (height + 1) - (1 << height)


def fit(rows: list[Example]) -> Model:
    residuals = defaultdict(list)
    for key, error in rows:
        residuals[key].append(error)
    return {k: sum(v) / (1 + len(v)) for k, v in residuals.items()}


def shuffle_labels(rows: list[Example], seed: int) -> list[Example]:
    groups = defaultdict(list)
    for key, error in rows:
        groups[key[0]].append(error)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    return [(k, groups[k[0]].pop()) for k, _ in rows]


class Board:
    def __init__(self, size: int, probes: tuple[int, ...]) -> None:
        self.size = size
        self.root = (1 << size) - 1
        self.probes = probes
        signatures = {tuple((p >> i) & 1 for p in probes) for i in range(size)}
        if size < 2 or len(signatures) != size:
            raise ValueError("need at least two distinguishable candidates")
        self._splits: dict[int, list[tuple[int, int]]] = {}
        self._features: dict[int, Feature] = {}
        self._greedy: dict[int, int] = {}

    def splits(self, state: int) -> list[tuple[int, int]]:
        if state not in self._splits:
            pairs = []
            for p in self.probes:
                a = state & p
                b = state ^ a
                if a and b:
                    pairs.append((a, b) if a < b else (b, a))
            # Stable sort keeps original question order on balance ties.
            pairs.sort(key=lambda pair: -min(pair[0].bit_count(), pair[1].bit_count()))
            self._splits[state] = pairs
        return self._splits[state]

    def feature(self, state: int) -> Feature:
        if state not in self._features:
            splits = self.splits(state)
            best = min(x.bit_count() for x in splits[0])
            self._features[state] = (state.bit_count(), best, len(set(splits)))
        return self._features[state]

    def estimate(self, state: int, model: Model) -> float:
        if state.bit_count() == 1:
            return 0
        n, small, distinct = self.feature(state)
        bound = n + lower(small) + lower(n - small)
        return bound + model.get((n, small, distinct), 0)

    def greedy(self, state: int) -> int:
        if state.bit_count() == 1:
            return 0
        if state not in self._greedy:
            a, b = self.splits(state)[0]
            self._greedy[state] = state.bit_count() + self.greedy(a) + self.greedy(b)
        return self._greedy[state]

    def experience(self) -> list[Example]:
        """Simulate each first question, then balance. Count each reached state once."""
        reached = set()

        def visit(state: int) -> None:
            if state.bit_count() < 2 or state in reached:
                return
            reached.add(state)
            for child in self.splits(state)[0]:
                visit(child)

        for pair in self.splits(self.root):
            for child in pair:
                visit(child)
        return [
            (self.feature(s), self.greedy(s) - int(self.estimate(s, {}))) for s in sorted(reached)
        ]

    def depths(self, policy: str, model: Model | None = None) -> list[int]:
        """Evaluate one adaptive tree for all secrets, stopping at uniqueness."""
        depths = [0] * self.size

        if policy in ("learned", "tie", "covered") and model is None:
            raise ValueError("missing model")

        def cost(child: int) -> float:
            if policy == "rollout":
                return self.greedy(child)
            if policy == "two_step":
                return self.estimate(child, {})
            if policy in ("learned", "tie", "covered") and model is not None:
                return self.estimate(child, model)
            raise ValueError("unknown policy or missing model")

        def visit(state: int, depth: int) -> None:
            if state.bit_count() == 1:
                depths[state.bit_length() - 1] = depth
                return
            choices = self.splits(state)
            if policy in ("tie", "covered"):
                bounds = [self.estimate(a, {}) + self.estimate(b, {}) for a, b in choices]
                best = min(bounds)
                choices = [
                    pair for pair, bound in zip(choices, bounds, strict=True) if bound == best
                ]
                # When any tied option has an unseen child, keep the two-step choice.
                if policy == "covered" and any(
                    self.feature(x) not in model
                    for pair in choices
                    for x in pair
                    if x.bit_count() > 1
                ):
                    choices = choices[:1]
            pair = (
                choices[0]
                if policy == "balance"
                else min(choices, key=lambda ab: cost(ab[0]) + cost(ab[1]))
            )
            for child in pair:
                visit(child, depth + 1)

        visit(self.root, 0)
        return depths

    def _exact(self, uniform: bool) -> float:
        totals: dict[int, float] = {}

        def solve(state: int) -> float:
            if state.bit_count() == 1:
                return 0
            if state not in totals:
                costs = [solve(a) + solve(b) for a, b in self.splits(state)]
                totals[state] = state.bit_count() + (mean(costs) if uniform else min(costs))
            return totals[state]

        return solve(self.root) / self.size

    def optimal(self) -> float:
        return self._exact(False)

    def random_cost(self) -> float:
        return self._exact(True)


class InsufficientPatternsError(ValueError):
    """The fixed sampling budget did not yield enough distinct responses."""


def panel(domain: str, seed: int, *, sparse: bool = False, size: int = 16) -> Board:
    """Sample distinct response patterns on 18 binary experiments."""
    rng = random.Random(seed)
    if domain == "threshold":
        # A signed dot product above zero (above eight in the sparse follow-up).
        cutoff = 20 if sparse else 24
        inputs = [rng.getrandbits(48) for _ in range(18)]

        def sample() -> tuple[bool, ...]:
            weights = rng.getrandbits(48)
            return tuple((weights ^ x).bit_count() < cutoff for x in inputs)

    elif domain == "switches":
        tests = [set(rng.sample(range(64), 2 if sparse else 8)) for _ in range(18)]

        def sample() -> tuple[bool, ...]:
            switches = set(rng.sample(range(64), 3))
            return tuple(bool(switches & test) for test in tests)

    elif domain == "rectangles":
        boxes = [
            sorted(rng.sample(range(1024), 2)) + sorted(rng.sample(range(1024), 2))
            for _ in range(18)
        ]

        def sample() -> tuple[bool, ...]:
            x, y = rng.randrange(1024), rng.randrange(1024)
            return tuple(a <= x <= b and c <= y <= d for a, b, c, d in boxes)

    else:
        raise ValueError(domain)

    patterns = {}
    for _ in range(4096):
        patterns[sample()] = None
        if len(patterns) == size:
            probes = tuple(
                sum(bit << i for i, bit in enumerate(col)) for col in zip(*patterns, strict=True)
            )
            return Board(size, probes)
    raise InsufficientPatternsError(f"insufficient distinct patterns for {domain} seed {seed}")


def summarize(panels: list[dict], blocks: int) -> dict:
    summary = {}
    for arm in panels[0]["costs"]:
        costs = [p["costs"][arm] for p in panels]
        deltas = [p["costs"][arm] - p["costs"]["two_step"] for p in panels]
        summary[arm] = dict(
            mean=mean(costs),
            wins=sum(d < 0 for d in deltas),
            ties=deltas.count(0),
            losses=sum(d > 0 for d in deltas),
            block_deltas=[
                mean(d for d, p in zip(deltas, panels, strict=True) if p["block"] == i)
                for i in range(blocks)
            ],
        )
    return summary


def run(
    blocks: int = 16,
    per_domain: int = 8,
    sizes: tuple[int, ...] = (1, 8, 64),
    *,
    sparse: bool = False,
    guarded: bool = False,
) -> dict:
    if guarded and not sparse:
        raise ValueError("tie controls require sparse tasks")
    offset = 10000000 * (int(sparse) + int(guarded))
    training, panels = [], []
    for block in range(blocks):
        seeds = [offset + 73000000 + block * 10000 + j for j in range(max(sizes))]
        rows = []
        models = {}
        for j, seed in enumerate(seeds, 1):
            rows.extend(panel("threshold", seed, sparse=sparse).experience())
            if j in sizes:
                models[f"learned_{j}"] = fit(rows)
        models["shuffled"] = fit(shuffle_labels(rows, offset + 74000000 + block))
        if sparse:
            # Same seeds, number of source panels and simulation algorithm.
            dense = [e for seed in seeds for e in panel("threshold", seed).experience()]
            models["dense"] = fit(dense)
        training.append(dict(seeds=seeds, states=len(rows), positive=sum(y > 0 for _, y in rows)))
        for i, domain in enumerate(DOMAINS):
            for j in range(per_domain):
                seed = offset + 75000000 + block * 10000 + i * 1000 + j
                board = panel(domain, seed, sparse=sparse)
                depths = {arm: board.depths(arm) for arm in ("balance", "two_step", "rollout")}
                depths.update({k: board.depths("learned", v) for k, v in models.items()})
                if guarded:
                    model = models[f"learned_{max(sizes)}"]
                    depths["tie"] = board.depths("tie", model)
                    depths["covered"] = board.depths("covered", model)
                    depths["shuffled_tie"] = board.depths("tie", models["shuffled"])
                costs = {k: mean(v) for k, v in depths.items()}
                costs.update(optimal=board.optimal(), random=board.random_cost())
                panels.append(
                    dict(block=block, domain=domain, seed=seed, costs=costs, depths=depths)
                )
    summary = {d: summarize([p for p in panels if p["domain"] == d], blocks) for d in DOMAINS}
    return dict(training=training, panels=panels, summary=summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse", action="store_true", help="run the rare-positive follow-up")
    parser.add_argument(
        "--guarded", action="store_true", help="new sparse blocks with tie controls"
    )
    args = parser.parse_args()
    if args.guarded:
        report = run(blocks=32, per_domain=16, sparse=True, guarded=True)
        filename = "guarded.json"
    elif args.sparse:
        report = run(blocks=32, per_domain=16, sparse=True)
        filename = "sparse.json"
    else:
        report = run()
        filename = "report.json"
    root = ProjectConfig().data_processed_dir / "measurement_cost"
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_text(json.dumps(report, indent=2) + "\n")
    for domain, summary in report["summary"].items():
        print(domain)
        for policy, row in summary.items():
            print(policy, round(row["mean"], 5), row["wins"], row["ties"], row["losses"])


if __name__ == "__main__":
    main()
