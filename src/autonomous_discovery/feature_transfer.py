"""Post-hoc transfer of the modal feature to all actions, without learned weights.

Use new panels. The 16-candidate panel is a prefix of the 32-candidate
panel. Report and exclude both sizes if the larger sample cannot be formed.
"""

import json
from statistics import mean

from autonomous_discovery import measurement_cost as mc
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


def evaluate(board: mc.Board) -> dict:
    depths = {k: play(board, k) for k in ("direct", "tie_product", "tie_sum")}
    depths.update({k: board.depths(k) for k in ("two_step", "rollout")})
    return dict(depths=depths, costs={k: mean(v) for k, v in depths.items()})


def run(blocks: int = 32, per_domain: int = 16) -> dict:
    panels, excluded = [], []
    for block in range(blocks):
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
                panels.append({**row, "16": evaluate(small), "32": evaluate(large)})
    return dict(panels=panels, excluded=excluded)


def main() -> None:
    result = run()
    root = ProjectConfig().data_processed_dir / "feature_search"
    root.mkdir(parents=True, exist_ok=True)
    (root / "transfer.json").write_text(json.dumps(result) + "\n")
    print("paired panels", len(result["panels"]), "excluded", len(result["excluded"]))
    for size in ("16", "32"):
        rows = [p[size]["costs"] for p in result["panels"]]
        for name in rows[0]:
            print(size, name, round(mean(row[name] for row in rows), 6))


if __name__ == "__main__":
    main()
