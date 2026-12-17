"""Learn falsification probes on old mistakes, then test on a disjoint complement."""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random

from autonomous_discovery.blind_trial import (
    END,
    HORIZON,
    TRAINING,
    Case,
    audit,
    classify,
    measure,
    predict,
    protocol,
    spectrum,
    truth,
    witness,
)
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.blind_search import Law, Library, Policy

PILOT = "af06ea9ece77be88"


def _partitions(n: int, minimum: int = 1) -> Iterator[tuple[int, ...]]:
    if not n:
        yield ()
    for k in range(minimum, n + 1):
        for rest in _partitions(n - k, k):
            yield (k, *rest)


def complement(previous: list[Case]) -> list[Case]:
    seen = set(previous)
    old_types = {spectrum(c) for c in previous if c.family == "permutation"}
    cases = []
    for d in range(3, 10):
        for mask in range(1 << (d - 1)):
            taps = (0, *(i for i in range(1, d) if mask & (1 << (i - 1))), d)
            case = Case("ring", taps)
            if case not in seen:
                cases.append(case)
    for lengths in _partitions(12):
        if max(lengths) == 1:
            continue
        perm = []
        for k in lengths:
            start = len(perm)
            perm.extend(range(start + 1, start + k))
            perm.append(start)
        case = Case("permutation", tuple(perm))
        if spectrum(case) not in old_types:
            cases.extend([case, Case("shifted", case.system)])
    return cases


@dataclass(frozen=True)
class Failure:
    law: Law
    probes: frozenset[int]


def _case(row: dict) -> Case:
    return Case(row["case"]["family"], tuple(row["case"]["system"]))


def train(rows: list[dict]) -> list[Failure]:
    """Only use old unique proposals and their measured mismatches through 256."""
    failures = []
    for row in rows:
        proposal = row["trials"][Policy.BALANCED]["before"]["law"]
        if proposal is not None:
            law = tuple((d, w) for d, w in proposal)
            case = _case(row)
            mismatches = frozenset(
                n for n in range(1, END + 1) if measure(case, n) != predict(law, n)
            )
            if mismatches:
                failures.append(Failure(law, mismatches))
    return failures


def audit_pair(errors: list[Failure], law: Law, pool: tuple[int, ...]) -> tuple[int, int]:
    """Maximize past failures exposed, prioritizing those with this proposal."""
    matched = sum(1 << i for i, error in enumerate(errors) if error.law == law)
    masks = {n: sum(1 << i for i, e in enumerate(errors) if n in e.probes) for n in pool}

    def score(pair: tuple[int, int]) -> tuple[int, int]:
        covered = masks[pair[0]] | masks[pair[1]]
        return (covered & matched).bit_count(), covered.bit_count()

    return max(combinations(pool, 2), key=score)


def detection(case: Case, law: Law, pool: tuple[int, ...], pair: tuple[int, int]) -> dict:
    """Score the fixed pair first, then integrate over all uniform pairs offline."""
    observed = [measure(case, n) for n in pair]
    caught = any(y != predict(law, n) for n, y in zip(pair, observed, strict=True))
    hits = sum(truth(case, n) != predict(law, n) for n in pool)
    return {
        "pair": pair,
        "observed": observed,
        "caught": caught,
        "random_probability": 1 - comb(len(pool) - hits, 2) / comb(len(pool), 2),
        "invisible": hits == 0,
    }


def _freeze(lib: Library, errors: list[Failure], order: list[int], case: Case) -> dict:
    state = lib.start()
    history = []
    for _ in range(TRAINING):
        n = state.ask(order, Policy.BALANCED)
        if n is None:
            break
        y = measure(case, n)
        state.observe(n, y)
        history.append((n, y))
    proposal = state.decision()
    designs = {}
    if proposal.law is not None:
        for stop in (HORIZON, END):
            pool = tuple(n for n in range(1, stop + 1) if n not in state.seen)
            designs[stop] = audit_pair(errors, proposal.law, pool)
    return dict(
        case=asdict(case),
        history=history,
        decision=asdict(proposal),
        status=proposal.status,
        designs=designs,
    )


def follow_up(previous: list[dict], seed: str) -> list[dict]:
    old = [_case(r) for r in previous]
    cases = complement(old)
    errors = train(previous)
    lib = Library(**protocol()["grammar"])
    rng = Random(seed)
    schedules = {}
    rows = []
    for case in cases:
        key = case.system
        order = schedules.setdefault(key, rng.sample(range(1, HORIZON + 1), HORIZON))
        rows.append(_freeze(lib, errors, order, case))
    # No audit measurements or scores are computed until all choices are frozen.
    audit(cases)
    seen = {(c.family, spectrum(c)) for c in old}
    for case, row in zip(cases, rows, strict=True):
        row["group"] = "ring9" if case.family == "ring" and case.system[-1] == 9 else case.family
        row["new_signature"] = (case.family, spectrum(case)) not in seen
        row["correct"] = classify(case)
        law = row["decision"]["law"]
        if law is None:
            continue
        row["witness"] = witness(case, law)
        row["status"] = "exact" if row["witness"] is None else "wrong"
        for stop, pair in row.pop("designs").items():
            used = {n for n, _ in row["history"]}
            pool = tuple(n for n in range(1, stop + 1) if n not in used)
            row[str(stop)] = detection(case, law, pool, pair)
            if row["status"] == "exact" and row[str(stop)]["caught"]:
                raise ArithmeticError("Audit contradicted an exact law")
    return rows


def summarize(rows: list[dict]) -> dict:
    results = {}
    for group in sorted({r["group"] for r in rows}):
        selected = [r for r in rows if r["group"] == group]
        wrong = [r for r in selected if r["status"] == "wrong"]
        counts = {
            s: sum(r["status"] == s for r in selected)
            for s in ("exact", "wrong", "unresolved", "rejected")
        }
        for key in (str(HORIZON), str(END)):
            counts[key] = {
                "caught": sum(r[key]["caught"] for r in wrong),
                "expected_uniform": sum(r[key]["random_probability"] for r in wrong),
                "invisible": sum(r[key]["invisible"] for r in wrong),
            }
        results[group] = counts
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True)
    seed = parser.parse_args().seed
    parent = ProjectConfig().data_processed_dir / "blind_trial"
    raw = (parent / PILOT / "trial.json").read_bytes()
    if sha256(raw).hexdigest()[:16] != PILOT:
        raise ValueError("Pilot digest mismatch")
    previous = json.loads(raw)["records"]
    rows = follow_up(previous, seed)
    report = dict(
        seed=seed,
        pilot=PILOT,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        all=summarize(rows),
        new_signatures=summarize([r for r in rows if r["new_signature"]]),
    )
    print(json.dumps(report, indent=2))
    report["records"] = rows
    data = json.dumps(report, sort_keys=True, indent=2) + "\n"
    folder = parent / sha256(data.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "follow_up.json"
    path.write_text(data)
    print(path)


if __name__ == "__main__":
    main()
