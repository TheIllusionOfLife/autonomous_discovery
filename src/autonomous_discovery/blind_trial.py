"""Fixed-budget identification of unknown ring and permutation experiments."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from math import lcm
from pathlib import Path
from random import Random

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.blind_search import Decision, Law, Library, Policy

BOUND = 16
WEIGHT = 12
TERMS = 3
HORIZON = 64
TRAINING = 8
AUDITS = 2
COUNT = 48
END = 256


def protocol() -> dict:
    return {
        "grammar": dict(bound=BOUND, weight=WEIGHT, terms=TERMS, horizon=HORIZON),
        "training": TRAINING,
        "audits": AUDITS,
        "per_family": COUNT,
        "audit_through": END,
        "policies": list(Policy),
        "primary": "exact after audit on all positive n, counted over all cases per family",
        "secondary": "wrong, unresolved, rejected, first witness, measurements and support",
    }


@dataclass(frozen=True)
class Case:
    family: str
    system: tuple[int, ...]


def _cycles(mapping: tuple[int, ...]) -> tuple[int, ...]:
    unseen = set(range(len(mapping)))
    lengths = []
    while unseen:
        x = start = next(iter(unseen))
        size = 0
        while x in unseen:
            unseen.remove(x)
            size += 1
            x = mapping[x]
        if x != start:
            raise ValueError("Expected an invertible state transition")
        lengths.append(size)
    return tuple(sorted(lengths))


def draw(seed: int) -> list[Case]:
    """No replacement for stencils or permutation cycle types. Keep paired controls."""
    rng = Random(seed)
    stencils = [
        (0, *(j for j in range(1, d) if mask & (1 << (j - 1))), d)
        for d in range(3, 9)
        for mask in range(1 << (d - 1))
    ]
    cases = [Case("ring", taps) for taps in rng.sample(stencils, COUNT)]
    types = set()
    while len(types) < COUNT:
        perm = tuple(rng.sample(range(12), 12))
        lengths = _cycles(perm)
        if max(lengths) > 1 and lengths not in types:
            types.add(lengths)
            cases.extend(Case(k, perm) for k in ("permutation", "shifted"))
    rng.shuffle(cases)
    return cases


def measure(case: Case, n: int) -> int:
    """Black-box measurement by binary elimination or explicit repeated composition."""
    if n < 1:
        raise ValueError("Expected a positive length")
    if case.family == "ring":
        basis = {}
        for i in range(n):
            row = 0
            for tap in case.system:
                row ^= 1 << ((i + tap) % n)
            while row:
                pivot = row.bit_length()
                if pivot not in basis:
                    basis[pivot] = row
                    break
                row ^= basis[pivot]
        return n - len(basis)
    if case.family not in ("permutation", "shifted"):
        raise ValueError("Unknown experiment")
    state = list(range(len(case.system)))
    for _ in range(n + (case.family == "shifted")):
        state = [case.system[x] for x in state]
    return sum(x == i for i, x in enumerate(state))


@cache
def spectrum(case: Case) -> tuple[tuple[int, int], ...]:
    """Independent evaluator. A periodic word is determined by its first d bits.

    The oldest bit and the newly appended bit occur once, so the shift is
    invertible. Closing the word after n steps is equivalent to a fixed state.
    """
    mapping = case.system
    if case.family == "ring":
        d = case.system[-1]
        taps = sum(1 << i for i in case.system[:-1])
        mapping = tuple(
            (x >> 1) | (((x & taps).bit_count() % 2) << (d - 1)) for x in range(1 << d)
        )
    return tuple(sorted(Counter(_cycles(mapping)).items()))


def truth(case: Case, n: int) -> int:
    moves = n + (case.family == "shifted")
    fixed = sum(d * count for d, count in spectrum(case) if moves % d == 0)
    if case.family != "ring":
        return fixed
    if fixed <= 0 or fixed & (fixed - 1):
        raise ArithmeticError("Binary kernel size is not a power of two")
    return fixed.bit_length() - 1


def audit(cases: list[Case]) -> None:
    for case in cases:
        for n in range(1, END + 1):
            if measure(case, n) != truth(case, n):
                raise ArithmeticError(f"Oracles disagree for {case} at {n}")


def predict(law: Law, n: int) -> int:
    return sum(w for d, w in law if n % d == 0)


def witness(case: Case, law: Law) -> int | None:
    """Both sequences repeat after this common multiple, including shifted controls."""
    period = lcm(*(d for d, _ in spectrum(case)), *(d for d, _ in law))
    return next((n for n in range(1, period + 1) if truth(case, n) != predict(law, n)), None)


@cache
def prefix_law(case: Case) -> Law | None:
    """Independent membership test. At n=d every smaller coefficient is known."""
    law: Law = ()
    for n in range(1, BOUND + 1):
        weight = truth(case, n) - predict(law, n)
        if weight < 0:
            return None
        if weight:
            law += ((n, weight),)
    if len(law) > TERMS or sum(w for _, w in law) > WEIGHT:
        return None
    if any(truth(case, n) != predict(law, n) for n in range(BOUND + 1, HORIZON + 1)):
        return None
    return law


@cache
def classify(case: Case) -> Law | None:
    law = prefix_law(case)
    return law if law is not None and witness(case, law) is None else None


@dataclass(frozen=True)
class Trial:
    queries: tuple[int, ...]
    audit: tuple[int, ...]
    observations: tuple[int, ...]
    before: Decision
    after: Decision


def play(lib: Library, case: Case, policy: Policy, seed: int) -> Trial:
    """Expose only the available query numbers and the requested answers to search."""
    order = Random(seed).sample(range(1, lib.horizon + 1), lib.horizon)
    checks, pool = order[:AUDITS], order[AUDITS:]
    search = lib.start()
    queries = []
    answers = []
    for _ in range(TRAINING):
        n = search.ask(pool, policy)
        if n is None:
            break
        queries.append(n)
        answers.append(measure(case, n))
        search.observe(n, answers[-1])
    before = search.decision()
    for n in checks:
        answers.append(measure(case, n))
        search.observe(n, answers[-1])
    return Trial(tuple(queries), tuple(checks), tuple(answers), before, search.decision())


def evaluate(case: Case, trial: Trial) -> dict:
    correct = classify(case)

    def score(decision: Decision) -> str:
        if decision.law is None:
            return decision.status
        return "exact" if decision.law == correct else "wrong"

    law = trial.after.law
    first = None if law is None else witness(case, law)
    if law is not None and (first is None) != (correct == law):
        raise ArithmeticError("Membership and periodic replay disagree")
    return {
        "supported": correct is not None,
        "before": score(trial.before),
        "after": score(trial.after),
        "witness": first,
        "unseen_errors": None
        if law is None
        else sum(truth(case, n) != predict(law, n) for n in range(HORIZON + 1, END + 1)),
    }


def record(cases: list[Case], lib: Library, seed: int) -> list[dict]:
    """Freeze all transcripts before scoring. Pair permutations with shifted controls."""
    rng = Random(seed)
    schedules: dict[tuple[int, ...], int] = {}
    frozen = []
    for case in cases:
        schedule = schedules.setdefault(case.system, rng.getrandbits(128))
        frozen.append({p: play(lib, case, p, schedule) for p in Policy})
    audit(cases)
    rows = []
    for case, trials in zip(cases, frozen, strict=True):
        rows.append(
            {
                "case": asdict(case),
                "cycles": spectrum(case),
                "prefix": prefix_law(case),
                "correct": classify(case),
                "trials": {p: asdict(t) for p, t in trials.items()},
                "scores": {p: evaluate(case, t) for p, t in trials.items()},
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    results = {}
    for family in sorted({r["case"]["family"] for r in rows}):
        group = [r for r in rows if r["case"]["family"] == family]
        results[family] = {}
        for p in Policy:
            scores = [r["scores"][p] for r in group]
            results[family][p] = {
                "cases": len(group),
                "supported": sum(s["supported"] for s in scores),
                "invisible": sum(r["prefix"] is not None and r["correct"] is None for r in group),
                "measurements": sum(
                    len(r["trials"][p]["queries"]) + len(r["trials"][p]["audit"]) for r in group
                ),
                "before": dict(Counter(s["before"] for s in scores)),
                "after": dict(Counter(s["after"] for s in scores)),
                "wrong_beyond_window": sum(
                    s["after"] == "wrong" and s["witness"] > HORIZON for s in scores
                ),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, help="Public seed, originally the frozen Git SHA")
    seed = parser.parse_args().seed
    metadata = protocol()
    sources = [Path(__file__), Path(__file__).parent / "proof_engine" / "blind_search.py"]
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}
    lib = Library(**metadata["grammar"])
    rng = Random(seed)
    cases = draw(rng.getrandbits(128))
    rows = record(cases, lib, rng.getrandbits(128))
    summary = summarize(rows)
    report = dict(
        seed=seed,
        sources=hashes,
        protocol=metadata,
        hypotheses=len(lib.laws),
        summary=summary,
        records=rows,
    )
    raw = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    digest = sha256(raw.encode()).hexdigest()[:16]
    folder = ProjectConfig().data_processed_dir / "blind_trial" / digest
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "trial.json"
    path.write_text(raw)
    print(path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
