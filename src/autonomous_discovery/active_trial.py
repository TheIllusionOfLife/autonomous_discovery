"""Learn missing feature indices on the old mistakes, then actively test rival sums."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from math import lcm
from pathlib import Path
from random import Random

from autonomous_discovery.arithmetic_trial import RANDOM_SEEDS, data, portfolio, systems
from autonomous_discovery.blind_trial import Case, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.active_arithmetic import (
    LIMIT,
    MASS,
    Law,
    Panel,
    build,
    choose,
    design,
    generate,
    search,
)
from autonomous_discovery.proof_engine.arithmetic import PREFIX, enumerate_tables
from autonomous_discovery.proof_engine.refutation import recover_prefix
from autonomous_discovery.proof_engine.revision import Atom, Rule, first_error, predict
from autonomous_discovery.revision_evaluation import held_out
from autonomous_discovery.revision_trial import MODEL, propose

SEED = 20261215


def cohorts() -> dict[str, list[Case]]:
    dev = [case for kind, case in systems(True) if kind == "ring"]
    seen = {case.system for case in dev}

    def sample(order: int) -> list[Case]:
        pool = [
            case
            for case in held_out(order=order, labels=1)
            if case.system not in seen
            and case.system < tuple(order - i for i in reversed(case.system))
            and tuple(order - i for i in reversed(case.system)) not in seen
        ]
        return Random(SEED + order).sample(pool, 256)

    return dict(dev=dev, same=sample(14), larger=sample(15))


def _rem(a: int, b: int) -> int:
    while a and a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def measurement(case: Case, n: int) -> int:
    """Nullity of cyclic convolution equals deg gcd(f, X^n+1) over GF(2).

    After cancelling the gcd, every kernel word is a multiple of the remaining
    modulus. Square and reduce to avoid allocating a large elimination matrix.
    """
    if case.family != "ring" or not 1 <= n <= LIMIT:
        raise ValueError("Invalid measurement")
    f = sum(1 << i for i in case.system)
    p = 1
    for bit in bin(n)[2:]:
        square = sum(1 << (2 * i) for i in range(p.bit_length()) if p >> i & 1)
        p = _rem(square << int(bit), f)
    p ^= 1
    while p:
        f, p = p, _rem(f, p)
    return f.bit_length() - 1


def _cycle(case: Case) -> tuple[int, ...]:
    period = lcm(*(d for d, _ in spectrum(case)))
    return tuple(truth(case, n) for n in range(1, period + 1))


def _prefix(case: Case) -> Rule:
    result = recover_prefix([measurement(case, n) for n in range(1, PREFIX + 1)])
    if result is None:
        raise ValueError("Outside the learned nonnegative feature family")
    return result


def hidden_terms(case: Case) -> Law:
    """Development only: repeatedly expose the first missing triangular column."""
    rule = _prefix(case)
    cycle = _cycle(case)
    terms = []
    while (n := first_error(rule, cycle)) is not None:
        w = measurement(case, n) - predict(rule, n)
        if n <= PREFIX or w <= 0 or sum(a for _, a in rule) + w > MASS:
            raise ValueError("Invalid development correction")
        terms.append((n, w))
        rule += ((Atom(n, (0,)), w),)
    return tuple(terms)


def proposals(targets: dict[int, int], replay: list[dict] | None) -> list[dict]:
    prompt = (
        "Infer a function g(k) from these noisy (k, g(k)) pairs: "
        + json.dumps(sorted(targets.items()))
        + ". Give three different Python arithmetic expressions as programs. "
        "Each expression may use only k and constants 1, 2, with at most two binary "
        "operations from + - * // **. No assignments or calls. Maximize exact matches, "
        "allow outliers, and keep the diagnosis very short."
    )
    if replay is not None and len(replay) != len(RANDOM_SEEDS):
        raise ValueError("Incomplete replay")
    calls = []
    for i, seed in enumerate(RANDOM_SEEDS):
        meta = dict(model=MODEL, prompt=prompt, seed=seed)
        if replay is not None:
            if any(replay[i].get(k) != v for k, v in meta.items()):
                raise ValueError("Replay mismatch")
            response = replay[i]["response"]
        else:
            response = propose(prompt, seed, MODEL)
        programs = response["reply"]["programs"]
        if (
            not isinstance(programs, list)
            or len(programs) != 3
            or not all(isinstance(p, str) for p in programs)
        ):
            raise ValueError("Invalid programs")
        calls.append(dict(**meta, response=response))
    return calls


def experiment(case: Case, panels: dict[str, Panel], seed: int) -> dict:
    base = _prefix(case)

    @cache
    def residual(n: int) -> int:
        return measurement(case, n) - predict(base, n)

    runs = {"base": dict(law=(), trace=(), remaining=None)}
    for name, panel in panels.items():
        for policy in ("active", "fixed", "random"):
            for budget in (5, 10):
                result = search(panel, residual, policy, budget, seed)
                runs[f"{name}-{policy}-{budget}"] = asdict(result)
    # No spectra or labels until every query and prediction is committed.
    cycle = _cycle(case)
    for n in {*range(1, PREFIX + 1), *(n for row in runs.values() for n, _ in row["trace"])}:
        if measurement(case, n) != cycle[(n - 1) % len(cycle)]:
            raise ValueError("Independent checks disagree")

    @cache
    def witness(law: Law) -> int | None:
        return first_error(base + tuple((Atom(d, (0,)), w) for d, w in law), cycle)

    for row in runs.values():
        law = row["law"]
        row["witness"] = witness(law) if law is not None else None
        row["status"] = "rejected" if law is None else "wrong" if row["witness"] else "exact"
    return runs


def freeze(dev: list[Case], replay: list[dict] | None) -> tuple[dict, dict[str, Panel]]:
    _, kernel = portfolio(
        (s for s, _ in enumerate_tables(3)), data([("ring", c) for c in dev], range(1, 65))
    )
    # Specialize the decoder to the supported feature only if reselected on the old data.
    if kernel != ["(0==(n%x))"]:
        raise ValueError(f"Unsupported learned kernel: {kernel}")
    corrections = [hidden_terms(case) for case in dev]
    seen = set(term for row in corrections for term in row)
    targets = {w: max(d for d, k in seen if k == w) for _, w in seen}
    calls = proposals(targets, replay)
    space = list(generate())
    choices = {"enumerated": choose(space, targets)}
    for call in calls:
        choices[f"model-{call['seed']}"] = choose(call["response"]["reply"]["programs"], targets)
    for seed in range(30):
        choices[f"random-{seed}"] = choose(Random(seed).sample(space, 3), targets)
    panels = {}
    aliases = {}

    def add(name: str, source: str | None, divisors: bool) -> None:
        laws = build(seen, source, divisors)
        for key, panel in panels.items():
            if panel.laws == laws:
                aliases[name] = key
                return
        panels[name] = design(laws)
        aliases[name] = name

    add("observed", None, False)
    for name, (expr, _) in choices.items():
        add(name, expr, False)
        add(name + "-divisors", expr, True)
    meta = dict(
        kernel=kernel,
        corrections=corrections,
        targets=targets,
        calls=calls,
        choices=choices,
        aliases=aliases,
        laws={name: p.laws for name, p in panels.items()},
    )
    return meta, panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    cohorts_by_name = cohorts()
    replay = json.loads(args.replay.read_text())["calls"] if args.replay else None
    meta, panels = freeze(cohorts_by_name["dev"], replay)
    payload = json.dumps(meta, sort_keys=True) + "\n"
    folder = (
        ProjectConfig().data_processed_dir
        / "active_arithmetic"
        / sha256(payload.encode()).hexdigest()[:16]
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "frozen.json").write_text(payload)
    print(folder, meta["targets"], list(meta["choices"].items())[:4], flush=True)
    for name, cases in cohorts_by_name.items():
        records = [
            dict(case=c.system, runs=experiment(c, panels, SEED + i)) for i, c in enumerate(cases)
        ]
        summary = {}
        for arm in records[0]["runs"]:
            rows = [r["runs"][arm] for r in records]
            summary[arm] = dict(
                counts=dict(Counter(r["status"] for r in rows)),
                queries=sum(len(r["trace"]) for r in rows),
                total_length=sum(n for r in rows for n, _ in r["trace"]),
                unique=sum(r["remaining"] == 1 for r in rows),
            )
        report = dict(records=records, summary=summary)
        (folder / f"{name}.json").write_text(json.dumps(report, sort_keys=True) + "\n")
        print(name, {k: v["counts"] for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
