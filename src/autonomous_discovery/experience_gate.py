"""Learn when to follow a frozen ranker instead of the two-step choice.

Primary comparisons: gate_64 vs two_step and the manual tie-only policy.
One training example replaces a single baseline action, then resumes the
baseline. At evaluation the gate makes a fresh decision at every node.
"""

import argparse
import json
import random
from dataclasses import asdict, dataclass
from functools import cache
from itertools import groupby
from statistics import mean

import numpy as np

from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm
from autonomous_discovery.config import ProjectConfig

type Features = tuple[float, ...]
type Example = tuple[Features, int]
FEATURES = (
    "remaining",
    "options",
    "rank_margin",
    "bound_gap",
    "ideal_gap",
    "square_gap",
    "best_gap",
    *(f"histogram_gap_{i}" for i in range(1, 9)),
)


@dataclass(frozen=True)
class Gate:
    column: int | None
    cutoff: float
    left: bool

    def accept(self, features: Features) -> bool:
        if self.column is None:
            return self.left
        return (features[self.column] <= self.cutoff) == self.left


NEVER = Gate(None, 0, False)
ALWAYS = Gate(None, 0, True)
EQUAL_GAP = Gate(FEATURES.index("bound_gap"), 0, True)


def fit(rows: list[Example]) -> Gate:
    """Exhaust all one-feature thresholds. Prefer fewer overrides on equal gain."""
    if not rows:
        return NEVER
    total = sum(y for _, y in rows)
    best = ALWAYS if total > 0 else NEVER
    score = (total, -len(rows)) if total > 0 else (0, 0)
    for i in range(len(rows[0][0])):
        ordered = sorted((x[i], y) for x, y in rows)
        gain = count = 0
        for value, group in groupby(ordered, key=lambda item: item[0]):
            for _, y in group:
                gain += y
                count += 1
            if count == len(rows):
                break
            for left, candidate in (
                (True, (gain, -count)),
                (False, (total - gain, count - len(rows))),
            ):
                if candidate > score:
                    score = candidate
                    best = Gate(i, value, left)
    return best


@dataclass(frozen=True)
class Decision:
    base: pm.Split
    rank: pm.Split
    features: Features


class Trial:
    def __init__(self, board: mc.Board, weights: np.ndarray) -> None:
        self.board = board
        self.engine = pm.Decisions(board)
        self.weights = weights
        self._choices: dict[int, Decision] = {}
        self._baseline: dict[int, int] = {}

    def decision(self, state: int) -> Decision:
        if state not in self._choices:
            pairs, x = self.engine.choices(state)
            scores = (x @ self.weights).round(10)
            a = int(np.argmin(x[:, 0]))
            b = int(np.lexsort((x[:, 0], scores))[0])
            features = (
                state.bit_count(),
                len(pairs),
                float(scores[a] - scores[b]),
                *(x[b] - x[a]).tolist(),
            )
            self._choices[state] = Decision(pairs[a], pairs[b], features)
        return self._choices[state]

    def baseline(self, state: int) -> int:
        """Total remaining depth across the possible secrets in this state."""
        if state.bit_count() == 1:
            return 0
        if state not in self._baseline:
            self._baseline[state] = state.bit_count() + sum(
                self.baseline(c) for c in self.decision(state).base
            )
        return self._baseline[state]

    def examples(self) -> list[Example]:
        rows = []

        def visit(state: int) -> None:
            if state.bit_count() == 1:
                return
            choice = self.decision(state)
            if choice.base != choice.rank:
                gain = sum(self.baseline(c) for c in choice.base) - sum(
                    self.baseline(c) for c in choice.rank
                )
                rows.append((choice.features, gain))
            for child in choice.base:
                visit(child)

        visit(self.board.root)
        return rows

    def play(self, gate: Gate) -> dict:
        depths = [0] * self.board.size
        switches = conflicts = strict = 0

        def visit(state: int, depth: int) -> None:
            nonlocal switches, conflicts, strict
            if state.bit_count() == 1:
                depths[state.bit_length() - 1] = depth
                return
            d = self.decision(state)
            chosen = d.base
            if d.base != d.rank:
                conflicts += 1
                if gate.accept(d.features):
                    chosen = d.rank
                    switches += 1
                    strict += int(not EQUAL_GAP.accept(d.features))
            for child in chosen:
                visit(child, depth + 1)

        visit(self.board.root, 0)
        return dict(depths=depths, switches=switches, conflicts=conflicts, strict=strict)

    def oracle(self) -> float:
        """Evaluation-only best achievable depth when restricted to the two proposals."""

        @cache
        def solve(state: int) -> int:
            if state.bit_count() == 1:
                return 0
            d = self.decision(state)
            return state.bit_count() + min(solve(a) + solve(b) for a, b in (d.base, d.rank))

        return solve(self.board.root) / self.board.size


def train(
    base: int, sizes: tuple[int, ...], scale: bool
) -> tuple[np.ndarray, dict[str, Gate], dict]:
    rank_seeds = list(range(base, base + max(sizes)))
    gate_seeds = list(range(base + 1000, base + 1000 + (512 if scale else len(rank_seeds))))
    states = [e for s in rank_seeds for e in pm.history(mc.panel("threshold", s, sparse=True))]
    weights = pm.rank(states)
    gates = dict(two_step=NEVER, rank=ALWAYS, equal_gap=EQUAL_GAP)
    if scale:
        sizes = (*sizes, 512)
        gates["balance_gate"] = Gate(FEATURES.index("square_gap"), 0, True)
        gates["ideal_gate"] = Gate(FEATURES.index("ideal_gap"), 0, True)
    rows = []
    for j, seed in enumerate(gate_seeds, 1):
        rows.extend(Trial(mc.panel("threshold", seed, sparse=True), weights).examples())
        if j in sizes:
            gates[f"gate_{j}"] = fit(rows)
    labels = [y for _, y in rows]
    random.Random(base + 2000).shuffle(labels)
    gates["shuffled"] = fit([(x, y) for (x, _), y in zip(rows, labels, strict=True)])
    log = dict(
        rank_seeds=rank_seeds,
        gate_seeds=gate_seeds,
        weights=weights.tolist(),
        gates={name: asdict(g) for name, g in gates.items()},
        conflicts=len(rows),
        informative=sum(y != 0 for y in labels),
    )
    return weights, gates, log


def run(
    cohort: int,
    blocks: int = 32,
    per_domain: int = 16,
    sizes: tuple[int, ...] = (1, 8, 64),
    *,
    scale: bool = False,
) -> dict:
    if scale and (cohort < 2 or sizes != (1, 8, 64)):
        raise ValueError("scale follow-up requires fresh blocks and fixed rank training")
    if not (
        cohort >= 0
        and 1 <= blocks <= 100
        and 1 <= per_domain <= 1000
        and sizes
        and 1 <= min(sizes) <= max(sizes) <= 1000
    ):
        raise ValueError("invalid cohort dimensions")
    training, panels = [], []
    for block in range(blocks):
        base = 210_000_000 + cohort * 1_000_000 + block * 10_000
        weights, gates, log = train(base, sizes, scale)
        training.append(log)
        for i, domain in enumerate(mc.DOMAINS):
            for j in range(per_domain):
                seed = base + 3000 + i * 1000 + j
                board = mc.panel(domain, seed, sparse=True)
                trial = Trial(board, weights)
                plays = {name: trial.play(g) for name, g in gates.items()}
                costs = {name: mean(play["depths"]) for name, play in plays.items()}
                # The manual rule can choose a third action, the best within a tie.
                costs["manual"] = mean(trial.engine.play(weights, ties_only=True)[0])
                costs["rollout"] = mean(board.depths("rollout"))
                costs["oracle"] = trial.oracle()
                costs["optimal"] = board.optimal()
                panels.append(
                    dict(block=block, seed=seed, domain=domain, plays=plays, costs=costs)
                )
    summary = {
        d: mc.summarize([p for p in panels if p["domain"] == d], blocks) for d in mc.DOMAINS
    }
    summary["all"] = mc.summarize(panels, blocks)
    return dict(
        cohort=cohort, features=FEATURES, training=training, panels=panels, summary=summary
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replicate", action="store_true")
    group.add_argument("--scale", action="store_true")
    args = parser.parse_args()
    cohort = 2 if args.scale else int(args.replicate)
    result = run(cohort, scale=args.scale)
    root = ProjectConfig().data_processed_dir / "experience_gate"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"cohort_{cohort}.json").write_text(json.dumps(result) + "\n")
    print("policy, mean depth, wins/ties/losses vs two_step")
    for name, row in result["summary"]["all"].items():
        print(name, round(row["mean"], 6), row["wins"], row["ties"], row["losses"])


if __name__ == "__main__":
    main()
