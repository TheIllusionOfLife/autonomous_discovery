"""Census after extending the residual family to repeated factors."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations_with_replacement
from math import isqrt

from autonomous_discovery.active_trial import _cycle, _prefix, cohorts, measurement
from autonomous_discovery.blind_trial import Case, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.active_arithmetic import (
    MASS,
    Law,
    Panel,
    design,
    search,
    vector,
)
from autonomous_discovery.proof_engine.arithmetic import PREFIX
from autonomous_discovery.proof_engine.revision import Atom, first_error, predict
from autonomous_discovery.revision_evaluation import held_out

SOURCE = "2**k-1"
BUDGET = 8


def library(source: str) -> tuple[Law, ...]:
    """Authored follow-up to the two misses. For a component of weight k
    repeated t times, hypothesize cumulative weight k*min(2^j,t) at level j.
    Charge k*t even when some increments are already visible in the prefix.
    """
    costs: dict[Law, int] = {}
    for k, high in enumerate(vector(source), 1):
        indices = {v for i in range(1, isqrt(high) + 1) if high % i == 0 for v in (i, high // i)}
        for d in indices:
            for t in range(1, MASS // k + 1):
                terms = []
                level = 1
                while True:
                    if level * d > PREFIX:
                        terms.append((level * d, k * (min(level, t) - level // 2)))
                    if level >= t:
                        break
                    level *= 2
                if terms:
                    row = tuple(terms)
                    costs[row] = min(k * t, costs.get(row, MASS + 1))
    if 3 * min(costs.values()) <= MASS:
        raise ValueError("Pair closure would be insufficient")
    laws = {(), *costs}
    for x, y in combinations_with_replacement(costs, 2):
        if costs[x] + costs[y] <= MASS:
            merged = Counter()
            for d, w in x + y:
                merged[d] += w
            laws.add(tuple(sorted(merged.items())))
    return tuple(sorted(laws, key=lambda law: (len(law), law)))


def population() -> dict[Case, str]:
    seen = {c for cases in cohorts().values() for c in cases}
    mirrors = {Case("ring", tuple(c.system[-1] - i for i in reversed(c.system))) for c in seen}
    return {
        case: "seen" if case in seen else "mirror" if case in mirrors else "fresh"
        for degree in (14, 15)
        for case in held_out(order=degree, labels=1)
    }


def check(case: Case, panel: Panel, cache: dict) -> dict:
    base = _prefix(case)

    def observe(n: int) -> int:
        return measurement(case, n) - predict(base, n)

    results = {mode: search(panel, observe, mode, BUDGET) for mode in ("active", "fixed")}
    signature = spectrum(case)
    record = {}
    for mode, result in results.items():
        for n, y in result.trace:
            if y + predict(base, n) != truth(case, n):
                raise ArithmeticError("Inconsistent response")
        witness = None
        if result.law is not None:
            full = base + tuple((Atom(d, (0,)), w) for d, w in result.law)
            # truth is completely determined by the cycle histogram for rings.
            key = (signature, full)
            if key not in cache:
                cache[key] = first_error(full, _cycle(case))
            witness = cache[key]
        status = "rejected" if result.law is None else "wrong" if witness else "exact"
        record[mode] = dict(**asdict(result), witness=witness, status=status)
    return record


def main() -> None:
    panel = design(library(SOURCE))
    seen_scores = {}
    counts = Counter()
    lengths = Counter()
    root = ProjectConfig().data_processed_dir / "active_arithmetic"
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for case, group in population().items():
        result = check(case, panel, seen_scores)
        degree = case.system[-1]
        for arm, row in result.items():
            counts[degree, group, arm, row["status"]] += 1
            lengths[degree, group, arm] += len(row["trace"])
        records.append(dict(case=case.system, group=group, runs=result))
        if len(records) % 4096 == 0:
            print(len(records), flush=True)
    report = dict(source=SOURCE, budget=BUDGET, laws=panel.laws, records=records)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    out = root / sha256(payload.encode()).hexdigest()[:16]
    out.mkdir(exist_ok=True)
    (out / "census.json").write_text(payload)
    for key, count in sorted(counts.items()):
        print(*key, count)
    print(lengths)
    print(out / "census.json")


if __name__ == "__main__":
    main()
