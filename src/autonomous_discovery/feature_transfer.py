"""Post-hoc transfer of the modal feature to all actions, with optional gate replay.

Use new panels. The 16-candidate panel is a prefix of the 32-candidate
panel. Report and exclude both sizes if the larger sample cannot be formed.
"""

import argparse
import json
from statistics import mean

import numpy as np

from autonomous_discovery import experience_gate as eg
from autonomous_discovery import feature_search as fs
from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.pairwise_measurements import Split


def capacity(board: mc.Board, state: int) -> int:
    """Maximum product of yes/no counts over the next measurement."""
    if state.bit_count() == 1:
        return 0
    n, small, _ = board.feature(state)
    return small * (n - small)


def play(board: mc.Board, policy: str) -> list[int]:
    depths = [0] * board.size

    def key(pair: Split) -> tuple[float, float]:
        a, b = (capacity(board, c) for c in pair)
        bound = sum(board.estimate(c, {}) for c in pair)
        if policy == "direct":
            return -a * b, bound
        if policy == "tie_product":
            return bound, -a * b
        if policy == "tie_sum":
            return bound, -(a + b)
        raise ValueError(policy)

    def visit(state: int, depth: int) -> None:
        if state.bit_count() == 1:
            depths[state.bit_length() - 1] = depth
            return
        for child in min(board.splits(state), key=key):
            visit(child, depth + 1)

    visit(board.root, 0)
    return depths


def frozen_gate() -> eg.Gate:
    """Index the generated suffix from the end, independent of rank histogram size."""
    expressions = fs.names()
    i = expressions.index("product_branch(max_probe(product(outcome)))")
    return eg.Gate(i - len(expressions), -2, False)


def evaluate(board: mc.Board, weights: np.ndarray | None = None) -> dict:
    depths = {k: play(board, k) for k in ("direct", "tie_product", "tie_sum")}
    depths.update({k: board.depths(k) for k in ("two_step", "rollout")})
    if weights is not None:
        trial = fs.SearchTrial(board, weights)
        depths["frozen"] = trial.play(frozen_gate())["depths"]
        depths["balance"] = trial.play(eg.Gate(eg.FEATURES.index("square_gap"), 0, True))["depths"]
        depths["manual"] = trial.engine.play(weights, ties_only=True)[0]
    return dict(depths=depths, costs={k: mean(v) for k, v in depths.items()})


def run(blocks: int = 32, per_domain: int = 16, *, with_gate: bool = False) -> dict:
    if not (1 <= blocks <= 100 and 1 <= per_domain <= 1000):
        raise ValueError("invalid transfer dimensions")
    panels, excluded, training = [], [], []
    for block in range(blocks):
        models = {}
        if with_gate:
            start = 510_000_000 + block * 1000
            seeds = list(range(start, start + 64))
            for size in (16, 32):
                models[size] = pm.rank(
                    [
                        e
                        for seed in seeds
                        for e in pm.history(mc.panel("threshold", seed, sparse=True, size=size))
                    ]
                )
            training.append(dict(seeds=seeds, weights={k: v.tolist() for k, v in models.items()}))
        for i, domain in enumerate(mc.DOMAINS):
            for j in range(per_domain):
                seed = 410_000_000 + block * 10_000 + i * 1000 + j
                row = dict(block=block, domain=domain, seed=seed)
                try:
                    large = mc.panel(domain, seed, sparse=True, size=32)
                except mc.InsufficientPatternsError:
                    excluded.append(row)
                    continue
                small = mc.Board(16, tuple(p & 0xFFFF for p in large.probes))
                panels.append(
                    {
                        **row,
                        "16": evaluate(small, models.get(16)),
                        "32": evaluate(large, models.get(32)),
                    }
                )
    report = dict(panels=panels, excluded=excluded)
    if with_gate:
        report["training"] = training
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true", help="include size-specific rank models")
    with_gate = parser.parse_args().gate
    result = run(with_gate=with_gate)
    filename = "gate.json" if with_gate else "transfer.json"
    root = ProjectConfig().data_processed_dir / "feature_search"
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_text(json.dumps(result) + "\n")
    print("paired panels", len(result["panels"]), "excluded", len(result["excluded"]))
    for size in ("16", "32"):
        rows = [p[size]["costs"] for p in result["panels"]]
        for name in rows[0]:
            print(size, name, round(mean(row[name] for row in rows), 6))


if __name__ == "__main__":
    main()
