"""Learn to compare measurements using sparse binary panels from measurement_cost.

Primary contrast: rank_64 minus two_step in mean total depth. Also evaluate
absolute cost regression with the same features, labels and training states.
The first-action teacher always uses balanced splits after the chosen action.
"""

import argparse
import json
import random
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from autonomous_discovery import measurement_cost as mc
from autonomous_discovery.config import ProjectConfig

type Split = tuple[int, int]
type State = tuple[np.ndarray, np.ndarray]


def preferences(states: list[State]) -> np.ndarray:
    """Orient differences from a worse measurement to a better one, within state."""
    rows = []
    for x, y in states:
        worse, better = np.nonzero(y[:, None] > y)
        rows.append(x[worse] - x[better])
    return np.vstack(rows)


def rank(states: list[State]) -> np.ndarray:
    """L2 regularized pairwise logistic loss. Lower scores are better."""
    delta = preferences(states)

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = delta @ w
        return float(np.logaddexp(0, -z).sum() + w @ w / 2), w - expit(-z) @ delta

    result = minimize(loss, np.zeros(delta.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def regress(states: list[State]) -> np.ndarray:
    """Ridge regression. The common intercept drops out when choosing a minimum."""
    x, y = zip(*states, strict=True)
    features, labels = np.vstack(x), np.concatenate(y)
    centered = features - features.mean(axis=0)
    return np.linalg.solve(
        centered.T @ centered + np.eye(centered.shape[1]), centered.T @ (labels - labels.mean())
    )


class Decisions:
    """Represent the available measurements without access to outcomes or teacher scores."""

    def __init__(self, board: mc.Board) -> None:
        self.board = board
        self.children: dict[int, np.ndarray] = {}
        self.options: dict[int, tuple[list[Split], np.ndarray]] = {}

    def profile(self, state: int) -> np.ndarray:
        if state not in self.children:
            n = state.bit_count()
            splits = set(self.board.splits(state))
            # Histogram of attainable minority sizes among distinct partitions.
            histogram = [0] * (self.board.size // 2 + 1)
            for a, b in splits:
                histogram[min(a.bit_count(), b.bit_count())] += 1
            best = max((i for i, v in enumerate(histogram) if v), default=0)
            self.children[state] = np.array(
                [
                    self.board.estimate(state, {}),
                    mc.lower(n),
                    n * n / self.board.size,
                    best,
                    *histogram[1:],
                ]
            )
        return self.children[state]

    def choices(self, state: int) -> tuple[list[Split], np.ndarray]:
        if state not in self.options:
            pairs = list(dict.fromkeys(self.board.splits(state)))
            x = np.stack([self.profile(a) + self.profile(b) for a, b in pairs])
            self.options[state] = pairs, x
        return self.options[state]

    def play(self, weights: np.ndarray, *, ties_only: bool = False) -> tuple[list[int], Split]:
        depths = [0] * self.board.size

        def visit(state: int, depth: int) -> Split:
            pairs, x = self.choices(state)
            scores = (x @ weights).round(10)
            # Break score ties by the two-step bound, then balance, then column order.
            primary, secondary = (x[:, 0], scores) if ties_only else (scores, x[:, 0])
            choice = pairs[np.lexsort((secondary, primary))[0]]
            for child in choice:
                if child.bit_count() == 1:
                    depths[child.bit_length() - 1] = depth + 1
                else:
                    visit(child, depth + 1)
            return choice

        first = visit(self.board.root, 0)
        return depths, first


def history(board: mc.Board) -> list[State]:
    """Try every distinct action at each nontrivial node of a balanced policy tree."""
    engine = Decisions(board)
    states = []

    def visit(state: int) -> None:
        if state.bit_count() < 3:
            return
        choices, x = engine.choices(state)
        y = np.array([board.greedy(a) + board.greedy(b) for a, b in choices])
        states.append((x, y))
        for child in choices[0]:
            visit(child)

    visit(board.root)
    return states


def evaluate(board: mc.Board, models: dict[str, np.ndarray], previous: mc.Model) -> dict:
    engine = Decisions(board)
    depths, first = {}, {}
    for name, weights in models.items():
        depths[name], first[name] = engine.play(weights, ties_only=name.startswith("tie_"))

    # Freeze all learned actions before consulting the evaluation teacher.
    choices = list(dict.fromkeys(board.splits(board.root)))
    teacher = {pair: sum(board.greedy(c) for c in pair) for pair in choices}
    best = min(teacher.values())
    for name in ("two_step", "previous", "balance", "rollout"):
        if name == "balance":
            first[name] = choices[0]
        elif name == "rollout":
            first[name] = min(choices, key=teacher.__getitem__)
        else:
            model = previous if name == "previous" else {}
            first[name] = min(
                choices, key=lambda pair: sum(board.estimate(c, model) for c in pair)
            )
        depths[name] = (
            board.depths("learned", previous) if name == "previous" else board.depths(name)
        )
    regret = {k: (teacher[p] - best) / board.size for k, p in first.items()}
    costs = {name: mean(d) for name, d in depths.items()}
    costs["optimal"] = board.optimal()
    return dict(depths=depths, first=first, costs=costs, regret=regret)


def summarize(panels: list[dict], blocks: int) -> dict:
    summary = mc.summarize(panels, blocks)
    for name in panels[0]["regret"]:
        regret = [p["regret"][name] for p in panels]
        summary[name].update(first_rate=mean(r == 0 for r in regret), regret=mean(regret))
    return summary


def run(
    cohort: int,
    blocks: int = 32,
    per_domain: int = 16,
    sizes: tuple[int, ...] = (1, 8, 64),
    *,
    controls: bool = False,
) -> dict:
    if controls and cohort < 2:
        raise ValueError("tie-break controls require a fresh cohort")
    if not (
        0 <= cohort
        and 1 <= blocks <= 100
        and 1 <= per_domain <= 1000
        and sizes
        and 1 <= min(sizes) <= max(sizes) <= 1000
    ):
        raise ValueError("invalid cohort dimensions")
    training, panels = [], []
    for block in range(blocks):
        base = 110_000_000 + cohort * 1_000_000 + block * 10_000
        seeds = list(range(base, base + max(sizes)))
        states, old, models = [], [], {}
        for j, seed in enumerate(seeds, 1):
            board = mc.panel("threshold", seed, sparse=True)
            states.extend(history(board))
            old.extend(board.experience())
            if j in sizes:
                models[f"rank_{j}"] = rank(states)
                models[f"regress_{j}"] = regress(states)
        models[f"tie_{max(sizes)}"] = models[f"rank_{max(sizes)}"]
        rng = random.Random(base + 1000)
        shuffled = [(x, np.array(rng.sample(y.tolist(), len(y)))) for x, y in states]
        models["shuffled"] = rank(shuffled)
        if controls:
            for k in sizes:
                models[f"tie_{k}"] = models[f"rank_{k}"]
            models["tie_shuffled"] = models["shuffled"]
            models["tie_regress"] = models[f"regress_{max(sizes)}"]
            # Distill the observed tendency to favor larger available splits.
            fixed = np.zeros_like(models["shuffled"])
            fixed[4:] = -np.arange(1, len(fixed) - 3)
            models["tie_fixed"] = fixed
        previous = mc.fit(old)
        training.append(
            dict(
                seeds=seeds,
                states=len(states),
                pairs=len(preferences(states)),
                weights={k: v.tolist() for k, v in models.items()},
            )
        )
        for i, domain in enumerate(mc.DOMAINS):
            for j in range(per_domain):
                seed = base + 2000 + i * 1000 + j
                record = evaluate(mc.panel(domain, seed, sparse=True), models, previous)
                panels.append(dict(block=block, seed=seed, domain=domain, **record))
    summary = {d: summarize([p for p in panels if p["domain"] == d], blocks) for d in mc.DOMAINS}
    summary["all"] = summarize(panels, blocks)
    return dict(cohort=cohort, training=training, panels=panels, summary=summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replicate", action="store_true")
    group.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    cohort = 2 if args.controls else int(args.replicate)
    report = run(cohort, controls=args.controls)
    root = ProjectConfig().data_processed_dir / "pairwise_measurements"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"cohort_{cohort}.json").write_text(json.dumps(report) + "\n")
    print("policy, mean depth, best first rate, wins/ties/losses vs two_step")
    for name, row in report["summary"]["all"].items():
        rate = f"{row['first_rate']:.3%}" if "first_rate" in row else "-"
        print(name, round(row["mean"], 6), rate, row["wins"], row["ties"], row["losses"])


if __name__ == "__main__":
    main()
