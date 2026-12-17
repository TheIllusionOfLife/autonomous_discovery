"""Freeze generator choices on the previous pilot before a separate size-transfer exam."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random

from autonomous_discovery.audit_transfer import _partitions
from autonomous_discovery.blind_trial import Case
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.revision import BASE, Dictionary, compile_program, predict
from autonomous_discovery.revision_trial import (
    ARMS,
    ROUNDS,
    WIDTH,
    Example,
    batch,
    fit_all,
    pilot_cases,
    select,
)

WIDER = "sum_of(12, 12, [n % d == 0 for d in range(1, 257)])"


def control_sources() -> list[str]:
    """Matched number of random proposals from a small, authored affine family."""
    rng = Random(20261214)
    sources = []
    for _ in range(WIDTH * ROUNDS):
        k, hi, b = rng.randint(1, 12), rng.randint(2, 257), rng.randint(-8, 8)
        sources.append(
            f"sum_of({k}, 12, [n % d == 0 for d in range(1, {hi})], "
            f"[(n + {b}) % d == 0 for d in range(1, {hi})])"
        )
    return sources


def counterexample_bound(parent: str, data: list[Example], size: int) -> int:
    """Fit on 64 measurements. Suggest the latest first mismatch in the remaining data."""
    decoder = Dictionary(compile_program(parent), 64)
    first = []
    for row in data:
        rule = decoder.fit(row.values[:64])
        if rule is not None:
            for n, y in enumerate(row.values[64:], 65):
                if predict(rule, n) != y:
                    first.append(n)
                    break
    return max((n for n in first if n > size), default=size * 2)


def edit_search(data: list[Example], *, generations: int = 2, guided: bool = False) -> list[dict]:
    """Exploratory comparator: double one bound or compose one arithmetic operation."""

    def render(terms: int, weight: int, size: int, features: tuple[str, ...]) -> str:
        lists = ", ".join(f"[{x} % d == 0 for d in range(1, {size + 1})]" for x in features)
        return f"sum_of({terms}, {weight}, {lists})"

    state = (3, 12, 16, ("n",))
    if render(*state) != BASE:
        raise ValueError("Edit seed differs from baseline")
    parent = fit_all(BASE, data)
    rounds = []
    for _ in range(generations):
        k, w, size, features = state
        growth = counterexample_bound(parent.source, data, size) if guided else size * 2
        variants = [
            (k * 2, w, size, features),
            (k, w * 2, size, features),
            (k, w, growth, features),
            *(
                (k, w, size, features + (f"({features[-1]} {op})",))
                for op in ("+ 1", "- 1", "* 2")
            ),
        ]
        proposals = [fit_all(render(*v), data) for v in variants]
        winner = select([parent, *proposals])
        rounds.append(
            dict(
                parent=parent.source,
                proposals=[p.summary() for p in proposals],
                winner=winner.summary(),
            )
        )
        if winner is not parent:
            state = variants[proposals.index(winner)]
        parent = winner
    return rounds


def frozen_sources(records: dict[str, list[str]], dev: list[Case]) -> dict[str, str]:
    if set(records) != set(ARMS) or not all(
        isinstance(v, list) and len(v) == WIDTH * ROUNDS and all(isinstance(s, str) for s in v)
        for v in records.values()
    ):
        raise ValueError("Incomplete proposal collection")
    data = batch(dev, 64)
    baseline = fit_all(BASE, data)
    frozen = {"original": BASE, "wider": WIDER}
    for arm, proposals in {**records, "random": control_sources()}.items():
        history = [baseline] + [fit_all(p, data) for p in proposals]
        frozen[arm] = select(history).source
        if arm in ARMS:
            frozen[arm + "_first"] = select(history[: WIDTH + 1]).source
    frozen["edits"] = edit_search(data)[-1]["winner"]["program"]
    return frozen


def held_out(*, order: int = 10, labels: int = 11) -> list[Case]:
    """All binary stencils and nonidentity cycle types at the specified sizes."""
    cases = [
        Case("ring", (0, *(j for j in range(1, order) if mask & (1 << (j - 1))), order))
        for mask in range(1 << (order - 1))
    ]
    for lengths in _partitions(labels):
        if max(lengths) == 1:
            continue
        perm = []
        for k in lengths:
            start = len(perm)
            perm.extend(range(start + 1, start + k))
            perm.append(start)
        cases.extend(Case(kind, tuple(perm)) for kind in ("permutation", "shifted"))
    return cases


def exam(frozen: dict[str, str], cases: list[Case]) -> dict:
    observations = batch(cases, 256)
    report = {}
    for horizon in (64, 256):
        data = [Example(row.values[:horizon], row.cycle) for row in observations]
        results = {p: fit_all(p, data) for p in dict.fromkeys(frozen.values())}
        baseline = results[frozen["original"]].outcomes
        exact = {i for i, item in enumerate(baseline) if item.status == "exact"}
        blocks = {}
        for name, source in frozen.items():
            result = results[source]
            if result.error:
                raise ValueError(result.error)
            recovered = {i for i, item in enumerate(result.outcomes) if item.status == "exact"}
            blocks[name] = {
                "counts": result.counts,
                "by_family": {
                    kind: dict(
                        Counter(
                            item.status
                            for case, item in zip(cases, result.outcomes, strict=True)
                            if case.family == kind
                        )
                    )
                    for kind in sorted({c.family for c in cases})
                },
                "gained": sorted(recovered - exact),
                "lost": sorted(exact - recovered),
                "outputs": [asdict(o) for o in result.outcomes],
            }
        report[str(horizon)] = blocks
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "proposals", type=Path, nargs="?", help="JSON mapping each arm to 12 programs"
    )
    mode.add_argument("--follow-up", action="store_true")
    args = parser.parse_args()
    dev = pilot_cases()
    if args.follow_up:
        data = batch(dev, 256)
        histories = {
            k: edit_search(data, generations=3, guided=k == "guided") for k in ("double", "guided")
        }
        frozen = {"original": BASE, "wider": WIDER}
        frozen.update({k: h[-1]["winner"]["program"] for k, h in histories.items()})
        cases = held_out(order=11, labels=10)
        metadata = {"histories": histories}
    else:
        raw = args.proposals.read_bytes()
        frozen = frozen_sources(json.loads(raw), dev)
        cases = held_out()
        metadata = {"proposals": sha256(raw).hexdigest()}
    print(json.dumps(frozen, indent=2), flush=True)
    results = exam(frozen, cases)
    report = dict(**metadata, frozen=frozen, cases=[asdict(c) for c in cases], results=results)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out = (
        ProjectConfig().data_processed_dir / "revision" / sha256(payload.encode()).hexdigest()[:16]
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam.json").write_text(payload)
    for horizon, blocks in results.items():
        for arm, block in blocks.items():
            print(
                horizon,
                arm,
                block["counts"],
                "gained",
                len(block["gained"]),
                "lost",
                len(block["lost"]),
            )
    print(out / "exam.json")


if __name__ == "__main__":
    main()
