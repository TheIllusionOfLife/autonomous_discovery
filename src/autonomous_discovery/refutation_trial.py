"""Replay the last exam, then transfer the same probe designs to larger systems."""

import json
from collections import Counter
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from math import lcm
from random import Random

from autonomous_discovery.blind_trial import Case, measure, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.refutation import (
    MENU,
    PANEL,
    POLICIES,
    PREFIX,
    Result,
    recover_prefix,
    run,
)
from autonomous_discovery.proof_engine.revision import (
    Dictionary,
    Rule,
    compile_program,
    first_error,
)
from autonomous_discovery.revision_evaluation import held_out
from autonomous_discovery.revision_trial import Outcome

# Exact winner from the preceding three-generation development run.
PREVIOUS = (
    "sum_of(6, 12, [n % d == 0 for d in range(1, 256)], [(n + 1) % d == 0 for d in range(1, 256)])"
)
SEED = 20261214
BUDGET = 5


def cohorts() -> dict[str, list[Case]]:
    return {
        "previous": held_out(order=11, labels=10),
        "transfer": held_out(order=12, labels=9),
        "stress": Random(SEED).sample(held_out(order=13, labels=1), 128),
    }


def _submit(case: Case, decoder: Dictionary) -> tuple[dict[str, Result], dict[int, int]]:
    # Cache only within a system. Each policy is charged for all its own queries.
    measured = {}

    def observe(n: int) -> int:
        if n not in measured:
            measured[n] = measure(case, n)
        return measured[n]

    prefix = [observe(n) for n in range(1, PREFIX + 1)]
    old = decoder.fit(prefix)
    base = recover_prefix(prefix) if old is None else old
    runs = {"previous": Result((), (), old), "prefix": Result((), (), base)}
    seed = int.from_bytes(sha256(str((SEED, prefix)).encode()).digest())
    for name in (*POLICIES, "fixed10"):
        policy, limit = ("fixed", 10) if name == "fixed10" else (name, BUDGET)
        runs[name] = (
            run(base, observe, policy, limit, seed) if base is not None else Result((), (), None)
        )
    return runs, measured


def _audit(case: Case, runs: dict[str, Result], measured: dict[int, int]) -> dict:
    # Construct the hidden reference only after all methods have submitted.
    period = lcm(*(d for d, _ in spectrum(case)))
    cycle = tuple(truth(case, n) for n in range(1, period + 1))
    if any(y != cycle[(n - 1) % period] for n, y in measured.items()):
        raise ArithmeticError("Measurement and reference disagree")

    @cache
    def score(rule: Rule | None) -> Outcome:
        return Outcome(rule, first_error(rule, cycle) if rule is not None else None)

    return {
        name: dict(**asdict(r), status=score(r.rule).status, witness=score(r.rule).witness)
        for name, r in runs.items()
    }


def evaluate(cases: list[Case]) -> dict:
    decoder = Dictionary(compile_program(PREVIOUS), PREFIX)
    records = []
    for case in cases:
        runs, measured = _submit(case, decoder)
        records.append(dict(case=asdict(case), runs=_audit(case, runs, measured)))

    summary = {}
    old = [r["runs"]["previous"]["status"] for r in records]
    for name in ("previous", "prefix", *POLICIES, "fixed10"):
        rows = [r["runs"][name] for r in records]
        changes = Counter((a, r["status"]) for a, r in zip(old, rows, strict=True))
        summary[name] = dict(
            counts=dict(Counter(r["status"] for r in rows)),
            unique=sum(len(r["live"]) == 1 for r in rows),
            queries=sum(len(r["trace"]) for r in rows),
            total_lengths=sum(n for r in rows for n, _ in r["trace"]),
            corrected=changes["wrong", "exact"],
            lost=sum(v for (a, b), v in changes.items() if a == "exact" and b != "exact"),
        )
    return dict(summary=summary, records=records)


def main() -> None:
    for name, cases in cohorts().items():
        report = dict(
            cohort=name,
            prefix=PREFIX,
            prior=PANEL,
            menu=MENU,
            budget=BUDGET,
            seed=SEED,
            program=PREVIOUS,
            **evaluate(cases),
        )
        payload = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
        digest = sha256(payload.encode()).hexdigest()[:16]
        out = ProjectConfig().data_processed_dir / "refutation" / digest
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.json"
        path.write_text(payload)
        print(path)
        for arm, row in report["summary"].items():
            print(arm, row, flush=True)


if __name__ == "__main__":
    main()
