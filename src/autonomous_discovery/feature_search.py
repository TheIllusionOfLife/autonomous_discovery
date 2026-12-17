"""Induce a switching feature from raw counts on the frozen pair of #37 proposals.

The primary endpoint is mean total depth of search minus supplied, paired
within blocks. The independent variable is the gate's candidate feature set.
"""

import argparse
import json
import random
from dataclasses import asdict, replace
from itertools import product
from statistics import mean

import numpy as np

from autonomous_discovery import experience_gate as eg
from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm
from autonomous_discovery.config import ProjectConfig

POOL = ("sum", "min", "max", "range")
BINARY = (*POOL, "product")
OFFSET = len(eg.FEATURES)


def names() -> list[str]:
    """Compose symmetric reductions. Product is restricted to binary axes."""
    first = [f"{op}(branch)" for op in BINARY]
    nested = [
        f"{outer}_{axis}({inner}_{other}({op}(outcome)))"
        for axis, other, inside, outside in (
            ("branch", "probe", POOL, BINARY),
            ("probe", "branch", BINARY, POOL),
        )
        for op, inner, outer in product(BINARY, inside, outside)
    ]
    return first + nested


def reduce_axis(x: np.ndarray, axis: int, binary: bool) -> np.ndarray:
    """Append reductions in the same order as the expression grammar."""
    lo, hi = x.min(axis), x.max(axis)
    columns = [x.sum(axis), lo, hi, hi - lo]
    if binary:
        columns.append(lo * hi)
    return np.stack(columns, axis=-1)


def describe(board: mc.Board, pair: pm.Split) -> np.ndarray:
    """Count outcomes on both branches, including constant columns on each branch."""
    sizes = np.array([c.bit_count() for c in pair])
    yes = np.array([[(q & c).bit_count() for q in board.probes] for c in pair])
    counts = np.stack((yes, sizes[:, None] - yes), axis=-1)
    outcome = reduce_axis(counts, 2, True)
    adaptive = reduce_axis(reduce_axis(outcome, 1, False), 0, True)
    shared = reduce_axis(reduce_axis(outcome, 0, True), 0, False)
    return np.concatenate((reduce_axis(sizes, 0, True), adaptive.ravel(), shared.ravel()))


class SearchTrial(eg.Trial):
    """Keep the original measurements and gains. Extend only the available signals."""

    def decision(self, state: int) -> eg.Decision:
        if state not in self._choices:
            d = super().decision(state)
            if d.base != d.rank:
                delta = describe(self.board, d.rank) - describe(self.board, d.base)
                self._choices[state] = replace(d, features=(*d.features, *delta.tolist()))
        return self._choices[state]


def select(rows: list[eg.Example], columns: list[int]) -> eg.Gate:
    """Fit exactly the previous solver on the eligible columns only."""
    restricted = [(tuple(x[i] for i in columns), gain) for x, gain in rows]
    gate = eg.fit(restricted)
    if gate.column is None:
        return gate
    return replace(gate, column=columns[gate.column])


def train(base: int, history: int) -> tuple[np.ndarray, dict[str, eg.Gate], dict]:
    rank_seeds = list(range(base, base + 64))
    gate_seeds = list(range(base + 1000, base + 1000 + history))
    weights = pm.rank(
        [e for s in rank_seeds for e in pm.history(mc.panel("threshold", s, sparse=True))]
    )
    rows = []
    generated = list(range(OFFSET, OFFSET + len(names())))
    random_columns = sorted(random.Random(base + 2000).sample(generated, OFFSET))
    gates = {
        "two_step": eg.NEVER,
        "rank": eg.ALWAYS,
        "balance": eg.Gate(eg.FEATURES.index("square_gap"), 0, True),
    }
    for j, seed in enumerate(gate_seeds, 1):
        rows.extend(SearchTrial(mc.panel("threshold", seed, sparse=True), weights).examples())
        if j == 64:
            gates["search_64"] = select(rows, generated)
            gates["supplied_64"] = select(rows, list(range(OFFSET)))
    gates["supplied"] = select(rows, list(range(OFFSET)))
    gates["first"] = select(rows, generated[: len(BINARY)])
    gates["random15"] = select(rows, random_columns)
    gates["search"] = select(rows, generated)
    labels = [y for _, y in rows]
    random.Random(base + 2001).shuffle(labels)
    shuffled = [(x, y) for (x, _), y in zip(rows, labels, strict=True)]
    gates["shuffled"] = select(shuffled, generated)
    log = dict(
        rank_seeds=rank_seeds,
        gate_seeds=gate_seeds,
        weights=weights.tolist(),
        random_columns=random_columns,
        conflicts=len(rows),
        informative=sum(y != 0 for y in labels),
        gates={k: asdict(v) for k, v in gates.items()},
    )
    return weights, gates, log


def run(cohort: int, blocks: int = 32, per_domain: int = 16, history: int = 512) -> dict:
    if not (
        cohort >= 0 and 1 <= blocks <= 100 and 1 <= per_domain <= 1000 and 1 <= history <= 1000
    ):
        raise ValueError("invalid cohort dimensions")
    training, panels = [], []
    for block in range(blocks):
        base = 310_000_000 + cohort * 1_000_000 + block * 10_000
        weights, gates, log = train(base, history)
        training.append(log)
        for i, domain in enumerate(mc.DOMAINS):
            for j in range(per_domain):
                seed = base + 3000 + i * 1000 + j
                board = mc.panel(domain, seed, sparse=True)
                trial = SearchTrial(board, weights)
                plays = {name: trial.play(g) for name, g in gates.items()}
                costs = {name: mean(p["depths"]) for name, p in plays.items()}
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
        cohort=cohort,
        features=[*eg.FEATURES, *names()],
        training=training,
        panels=panels,
        summary=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=int, choices=(0, 1, 2), default=0)
    cohort = parser.parse_args().cohort
    result = run(cohort)
    root = ProjectConfig().data_processed_dir / "feature_search"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"cohort_{cohort}.json").write_text(json.dumps(result) + "\n")
    print("policy, mean depth, wins/ties/losses vs two_step")
    for name, row in result["summary"]["all"].items():
        print(name, round(row["mean"], 6), row["wins"], row["ties"], row["losses"])


if __name__ == "__main__":
    main()
