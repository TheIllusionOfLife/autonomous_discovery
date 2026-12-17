"""Learn arithmetic features on anonymous traces and transfer to new sizes."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

from autonomous_discovery.blind_trial import Case, measure, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.arithmetic import (
    LEAVES,
    OPS,
    PREFIX,
    enumerate_tables,
    fit,
    table,
)
from autonomous_discovery.revision_evaluation import held_out
from autonomous_discovery.revision_trial import MODEL, propose

RANDOM_SEEDS = (153, 457, 761)
POINTS = (*range(1, 257), *(2**j - 1 for j in range(9, 15)))
type System = tuple[str, Case]


def systems(test: bool) -> list[System]:
    rows = []
    for case in held_out(order=1, labels=15 if test else 8):
        if case.family == "ring":
            continue
        rows.append((case.family, case))
        if case.family == "permutation":
            rows.append(("cumulative", case))
    if test:
        rows.extend(
            ("ring", case) for case in Random(1512).sample(held_out(order=14, labels=1), 128)
        )
    return rows


def data(cases: list[System], points: Sequence[int]) -> np.ndarray:
    def value(kind: str, case: Case, n: int) -> int:
        if kind == "cumulative":
            return sum(d * count * (n // d) for d, count in spectrum(case))
        return truth(case, n)

    rows = []
    for kind, case in cases:
        row = [value(kind, case, n) for n in points]
        raw = [measure(case, n) for n in range(1, PREFIX + 1)]
        if kind == "cumulative":
            raw = np.cumsum(raw).tolist()
        if row[:PREFIX] != raw:
            raise ValueError("Independent measurements disagree")
        rows.append(row)
    return np.array(rows, dtype=np.int64)


def portfolio(programs: Iterable[str], dev: np.ndarray) -> tuple[list[dict], list[str]]:
    """Choose up to three templates by marginal development coverage."""
    scores = []
    masks = []
    for p in programs:
        try:
            a = table(p, range(1, dev.shape[1] + 1))
        except ValueError:
            scores.append(dict(source=p, invalid=True))
            masks.append(np.zeros(len(dev), dtype=bool))
            continue
        w, ok = fit(a[:PREFIX], dev[:, :PREFIX])
        mask = ok & (w @ a.T == dev).all(axis=1)
        scores.append(dict(source=p, fit=int(ok.sum()), exact=int(mask.sum())))
        masks.append(mask)
    selected = []
    covered = np.zeros(len(dev), dtype=bool)
    for _ in range(min(len(scores), 3)):
        i = max(range(len(scores)), key=lambda j: int((masks[j] & ~covered).sum()))
        if not (masks[i] & ~covered).any():
            break
        selected.append(scores[i]["source"])
        covered |= masks[i]
    return scores, selected


def evaluate(programs: list[str], rows: np.ndarray, points: Sequence[int]) -> dict:
    """Commit the sparsest prefix fit per row, breaking ties by selection order."""
    predictions = [None] * len(rows)
    best = np.full(len(rows), 17)
    for source in programs:
        w, ok = fit(table(source, points[:PREFIX]), rows[:, :PREFIX])
        terms = np.count_nonzero(w, axis=1)
        for i in np.flatnonzero(ok & (terms < best)):
            predictions[i] = (source, w[i].tolist())
            best[i] = terms[i]
    matrices = {p: table(p, points[PREFIX:]) for p in programs}
    status = []
    for choice, row in zip(predictions, rows, strict=True):
        if choice is None:
            status.append("rejected")
        else:
            p, weights = choice
            match = np.array_equal(matrices[p] @ weights, row[PREFIX:])
            status.append("exact" if match else "wrong")
    return dict(predictions=predictions, status=status)


def random_programs(seed: int) -> list[str]:
    rng = Random(seed)

    def sample(k: int) -> str:
        if not k:
            return rng.choice(LEAVES)
        j = rng.randrange(k)
        return f"({sample(j)}{rng.choice(list(OPS.values()))}{sample(k - j - 1)})"

    return [sample(rng.randint(1, 3)) for _ in range(9)]


def collect(dev: np.ndarray, replay: list[dict] | None = None) -> list[dict]:
    calls = []
    if replay is not None and len(replay) != 9:
        raise ValueError("Incomplete trial")
    for seed in RANDOM_SEEDS:
        history = []
        for step in range(3):
            message = (
                "Suggest exactly 3 different Python arithmetic expressions f(n,x) as programs. "
                "Only leaves n, x, 0, 1. At most 3 binary operations total per expression "
                "chosen from + - * // % == <. Parentheses allowed. Comparisons yield 0 or 1. "
                "Division or remainder by zero yields 0. No calls, assignment or indexing. "
                "Each row is modelled by ONE expression summed over x=1..16 with fitted "
                "nonnegative integer weights of total at most 16. n starts at 1. "
                "Maximize the number of rows exactly extrapolated. Keep diagnosis brief. "
                "Some raw rows follow.\n"
                + json.dumps(dev[::7, :24].tolist())
                + "\nEarlier proposals and number of exact rows out of "
                + str(len(dev))
                + ": "
                + json.dumps(history)
            )
            meta = dict(model=MODEL, seed=seed + step, prompt=message)
            if replay is None:
                response = propose(message, seed + step, MODEL)
            else:
                record = replay[len(calls)]
                if any(record.get(k) != v for k, v in meta.items()):
                    raise ValueError("Replay mismatch")
                response = record["response"]
            programs = response["reply"]["programs"]
            if (
                not isinstance(programs, list)
                or len(programs) != 3
                or not all(isinstance(p, str) for p in programs)
            ):
                raise ValueError("Incomplete proposals")
            history.extend(portfolio(programs, dev)[0])
            calls.append(dict(**meta, response=response))
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    dev = data(systems(False), range(1, 65))
    calls = collect(dev, json.loads(args.replay.read_text()) if args.replay else None)
    root = ProjectConfig().data_processed_dir / "arithmetic"
    payload = json.dumps(calls, sort_keys=True, indent=2) + "\n"
    folder = root / sha256(payload.encode()).hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "calls.json").write_text(payload)
    arms = {"constant": ["1"], "prior": ["n % x == 0", "(n + 1) % x == 0"]}
    for i, seed in enumerate(RANDOM_SEEDS):
        arms[f"random-{seed}"] = random_programs(seed)
        arms[f"model-{seed}"] = [
            p for call in calls[3 * i : 3 * i + 3] for p in call["response"]["reply"]["programs"]
        ]
    arms["symbolic"] = [s for s, _ in enumerate_tables(3)]
    frozen = {}
    for name, programs in arms.items():
        scores, chosen = portfolio(programs, dev)
        frozen[name] = dict(scores=scores, chosen=chosen)
        print(name, len(scores), chosen, flush=True)
    (folder / "frozen.json").write_text(json.dumps(frozen, sort_keys=True) + "\n")
    cases = systems(True)
    rows = data(cases, POINTS)
    report = {}
    for name, arm in frozen.items():
        result = evaluate(arm["chosen"], rows, POINTS)
        counts = {
            k: dict(
                Counter(
                    y for (kind, _), y in zip(cases, result["status"], strict=True) if k == kind
                )
            )
            for k in sorted({kind for kind, _ in cases})
        }
        report[name] = dict(**result, counts=counts)
        print(name, Counter(result["status"]), counts)
    (folder / "report.json").write_text(json.dumps(report, sort_keys=True) + "\n")
    print(folder)


if __name__ == "__main__":
    main()
