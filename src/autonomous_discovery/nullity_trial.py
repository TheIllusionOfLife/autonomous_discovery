"""Exhaustive small checks and compact disjoint-pair certificates for fixed probes."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import isqrt, lcm, prod
from statistics import mean

from autonomous_discovery.active_trial import _cycle
from autonomous_discovery.blind_trial import Case, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, factors, nullity
from autonomous_discovery.proof_engine.revision import Atom, first_error

type Pair = tuple[int, int]


def _period(pair: Pair) -> int:
    k, p = pair
    return ((1 << k) - 1) // p


def _realizable(k: int, d: int) -> bool:
    # Exact order k of 2 modulo d. The conventions here never need d=1.
    return d > 1 and pow(2, k, d) == 1 and all(pow(2, k // q, d) != 1 for q in set(factors(k)))


def _apart(limit: int, x: Pair, y: Pair) -> bool:
    n = lcm(_period(x), _period(y))
    return n > limit or n % ((1 << x[0]) - 1) == 0 or n % ((1 << y[0]) - 1) == 0


def verify_packing(m: int, pairs: list[Pair]) -> int:
    """A witness (k,p) needs n divisible by M_k/p but not by M_k."""
    for k, p in pairs:
        if not (
            1 <= k <= m and p > 1 and ((1 << k) - 1) % p == 0 and _realizable(k, _period((k, p)))
        ):
            raise ValueError("Unrealizable witness")
    if not all(_apart((1 << m) - 1, x, y) for x, y in combinations(pairs, 2)):
        raise ValueError("Two witnesses share an allowed separating probe")
    return len(pairs)


def fixed_witnesses(m: int) -> list[Pair]:
    """Small primes and greedy packing give a checkable, not necessarily tight bound."""
    limit = (1 << m) - 1
    sieve = bytearray([1]) * 65536
    for i in range(2, isqrt(len(sieve) - 1) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytes(len(sieve[i * i :: i]))
    candidates = []
    for p in range(3, len(sieve), 2):
        if not sieve[p]:
            continue
        d = 1
        for k in range(1, m + 1):
            d = 2 * d % p
            if d == 1:
                candidates.extend(
                    (i, p) for i in range(k, m + 1, k) if _realizable(i, _period((i, p)))
                )
                break
    selected = []
    for x in sorted(candidates, key=_period, reverse=True):
        if all(_apart(limit, x, y) for y in selected):
            selected.append(x)
    return selected


def adaptive_upper(m: int, *, prune: bool = False) -> int:
    """Maximize a conservative query charge over all feasible degree allocations.

    One distinct odd order of degree k costs k*t degree units, where t is
    the largest multiplicity at that order. Distinct orders divide M_k. Remove
    the divisors first appearing at proper divisors of k to count available slots.
    This verifier uses trial division and is deliberately limited to small m.
    """
    if not 1 <= m <= 60:
        raise ValueError("The finite bound checker supports degrees 1 through 60")
    counts: dict[int, int] = {}
    groups: dict[int, list[int]] = {}
    for k in range(1, m + 1):
        primes = factors((1 << k) - 1)
        total = prod(e + 1 for e in Counter(primes).values())
        counts[k] = total - sum(v for i, v in counts.items() if k % i == 0)
        # First scanned multiple of k is k*multiplier. Successful reductions
        # strip multiplier. Failed tests repeat at most once per distinct
        # prime of k because equal primes are adjacent and probes are cached.
        multiplier = m // (2 * k) + 1
        groups.setdefault(k * multiplier, []).append(k)

    # best[b] is the worst cost of the suffix when at most b degrees remain.
    # Prepend a whole scan group before charging for entry to that group.
    best = [0] * (m + 1)
    for i in sorted(groups, reverse=True):
        degrees = groups[i]
        for k in degrees:
            primes = factors((1 << k) - 1)
            setup = len(factors(i // k)) + len(set(factors(k)))
            for slot in range(min(counts[k], m // k)):
                overhead = setup if slot == 0 else 0
                for budget in range(m, k - 1, -1):
                    for t in range(1, budget // k + 1):
                        # The odd value is already known. Each positive layer
                        # can lead to at most one additional query, even the last.
                        charge = overhead + len(primes) + 1 + (t - 1).bit_length()
                        best[budget] = max(best[budget], best[budget - k * t] + charge)
        for budget in range(min(degrees) if prune else 0, m + 1):
            best[budget] += 1
    return best[m]


def census(m: int) -> dict:
    """Validate every odd binary polynomial below 2^(m+1) at one common ceiling."""
    if not 1 <= m <= 18:
        raise ValueError("Exponential validation is limited to 18; discovery has no such cap")
    hist = Counter()
    pruned = Counter()
    improved = 0
    hardest = None
    certified = set()
    laws = set()
    worst = None
    for f in range(1, 1 << (m + 1), 2):
        seen = {}

        def measure(n: int) -> int:
            if n in seen or not 1 <= n < 1 << m:
                raise ValueError("Invalid or repeated measurement")
            seen[n] = nullity(f, n)
            return seen[n]

        result = discover(m, measure)
        if result.queries > result.bound or sum(w for _, w in result.terms) != f.bit_length() - 1:
            raise ArithmeticError("Query or dimension invariant failed")
        if f == 1:
            if result.terms:
                raise ArithmeticError("The constant polynomial has no kernel")
        else:
            case = Case("ring", tuple(i for i in range(f.bit_length()) if f >> i & 1))
            if any(truth(case, n) != y for n, y in seen.items()):
                raise ArithmeticError(f"Scalar disagreement at polynomial {f}")
            key = (spectrum(case), result.terms)
            if key not in certified:
                rule = tuple((Atom(d, (0,)), w) for d, w in result.terms)
                if first_error(rule, _cycle(case)) is not None:
                    raise ArithmeticError(f"Incomplete recovery for {f}")
                certified.add(key)
        # Separate oracle, no observations shared between the two runs.
        original = seen
        seen = {}
        shorter = discover(m, measure, prune=True)
        if shorter.terms != result.terms or not seen.keys() <= original.keys():
            raise ArithmeticError("Pruning changed recovery or introduced a probe")
        order = certify(m, shorter.terms, seen)
        pruned[shorter.queries] += 1
        improved += shorter.queries < result.queries
        if hardest is None or shorter.queries > len(hardest["answers"]):
            hardest = dict(polynomial=f, answers=seen, law=shorter.terms, order=order)
        hist[result.queries] += 1
        laws.add(result.terms)
        if worst is None or result.queries > len(worst["probes"]):
            worst = dict(polynomial=f, probes=result.probes, law=result.terms)
        if f % 8192 == 8191:
            print("checked", (f + 1) // 2, flush=True)
    return dict(
        budget=m,
        tested=hist.total(),
        distinct_laws=len(laws),
        queries=dict(min=min(hist), max=max(hist), mean=mean(hist.elements())),
        histogram=dict(hist),
        worst=worst,
        pruned=dict(
            certified=pruned.total(),
            improved=improved,
            queries=dict(min=min(pruned), max=max(pruned), mean=mean(pruned.elements())),
            histogram=dict(pruned),
            worst=hardest,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=15)
    parser.add_argument("--bounds-only", action="store_true")
    args = parser.parse_args()
    certificates = {}
    for m in (15, 24, 32, 48, 60, 96, 128):
        pairs = fixed_witnesses(m)
        certificates[m] = pairs
        print("fixed lower bound", m, verify_packing(m, pairs), flush=True)
    upper = {m: adaptive_upper(m) for m in certificates if m <= 60}
    pruned_upper = {m: adaptive_upper(m, prune=True) for m in upper}
    print("adaptive upper bounds", upper, "pruned", pruned_upper, flush=True)
    report = None if args.bounds_only else census(args.degree)
    payload = (
        json.dumps(
            dict(census=report, certificates=certificates, upper=upper, pruned_upper=pruned_upper),
            sort_keys=True,
        )
        + "\n"
    )
    path = (
        ProjectConfig().data_processed_dir / "nullity" / sha256(payload.encode()).hexdigest()[:16]
    )
    path.mkdir(parents=True, exist_ok=True)
    (path / "result.json").write_text(payload)
    if report is not None:
        print(report)
    print(path / "result.json")


if __name__ == "__main__":
    main()
