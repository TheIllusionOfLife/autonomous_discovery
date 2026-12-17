"""Search for scalar product-span criteria over small prime fields."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations, product
from math import isqrt

type Factors = tuple[tuple[int, ...], ...]
type Case = tuple[Factors, bool]


def check_prime(p: int) -> None:
    if p < 2 or any(p % divisor == 0 for divisor in range(2, isqrt(p) + 1)):
        raise ValueError("Expected a prime modulus")


def span_equal(p: int, factors: Factors) -> bool:
    """Compare the product span rank to the sum of the individual ranks."""
    check_prime(p)
    for s in factors:
        if not s or len(set(s)) != len(s) or not all(0 <= x < p for x in s):
            raise ValueError("Each factor must be a nonempty set of canonical residues")

    target = sum(any(s) for s in factors)
    return modular_rank(p, product(*factors), target) == target


def modular_rank(p: int, rows: Iterable[tuple[int, ...]], upper_bound: int) -> int:
    """Rank over a checked prime field, stopping at a known dimension bound."""
    # Stream the product through modular row reduction. Independent rows
    # suffice because the product span is contained in the product of spans.
    basis: dict[int, list[int]] = {}
    for vector in rows:
        row = list(vector)
        for i in range(len(row)):
            a = row[i]
            if a == 0:
                continue
            if i not in basis:
                inv = pow(a, -1, p)
                basis[i] = [x * inv % p for x in row]
                break
            row = [(x - a * y) % p for x, y in zip(row, basis[i], strict=True)]
        if len(basis) == upper_bound:
            break
    return len(basis)


def cases(p: int, dimension: int) -> Iterator[Case]:
    """Enumerate ordered products of nonempty subsets, including repeats."""
    check_prime(p)
    if dimension < 1:
        raise ValueError("Expected a prime modulus and positive dimension")
    subsets = [s for k in range(1, p + 1) for s in combinations(range(p), k)]
    for factors in product(subsets, repeat=dimension):
        yield factors, span_equal(p, factors)


@dataclass(frozen=True)
class Rule:
    """Count coordinates matching any selected (singleton, contains zero) pair."""

    kinds: tuple[tuple[bool, bool], ...]
    limit: int

    def predict(self, factors: Factors) -> bool:
        return sum((len(s) == 1, 0 in s) in self.kinds for s in factors) <= self.limit


def discover(training: list[Case]) -> list[Rule]:
    """Keep every counting rule consistent with the supplied observations."""
    kinds = list(product((False, True), repeat=2))
    max_dim = max(len(s) for s, _ in training)
    candidates = (
        Rule(selected, limit)
        for size in range(1, len(kinds) + 1)
        for selected in combinations(kinds, size)
        for limit in range(max_dim + 1)
    )
    return [r for r in candidates if all(r.predict(s) == truth for s, truth in training)]


def main() -> None:
    training = list(cases(3, 2))
    print("First counterexample:", next(s for s, truth in training if not truth))
    rules = discover(training)
    print(f"{len(training)} observations, {len(rules)} matching rules")
    for rule in rules:
        print(rule)
        for p, dim in [(2, 4), (3, 3), (5, 3), (7, 2)]:
            errors = 0
            failures = 0
            total = 0
            for factors, truth in cases(p, dim):
                total += 1
                failures += not truth
                if rule.predict(factors) != truth:
                    if not errors:
                        print("First mismatch:", factors)
                    errors += 1
            print(f"p={p} dim={dim} total={total} unequal={failures} errors={errors}")


if __name__ == "__main__":
    main()
