"""Search for sparse divisibility laws without access to the system being queried."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

import numpy as np

type Law = tuple[tuple[int, int], ...]


class Policy(StrEnum):
    ORDERED = "ordered"
    SHUFFLED = "shuffled"
    BALANCED = "balanced"


@dataclass(frozen=True)
class Decision:
    remaining: int
    law: Law | None

    @property
    def status(self) -> str:
        if self.remaining == 0:
            return "rejected"
        return "unresolved" if self.law is None else "proposed"


def _laws(bound: int, weight: int, terms: int) -> Iterator[Law]:
    """Successive gaps between increasing partial sums encode positive weights."""
    for count in range(min(bound, weight, terms) + 1):
        for periods in combinations(range(1, bound + 1), count):
            for sums in combinations(range(1, weight + 1), count):
                yield tuple(
                    (d, sums[i] - (sums[i - 1] if i else 0)) for i, d in enumerate(periods)
                )


class Library:
    def __init__(self, bound: int, weight: int, terms: int, horizon: int) -> None:
        if min(bound, weight, terms) < 1 or horizon < bound or weight > 255:
            raise ValueError("Invalid grammar or query horizon")
        self.laws = list(_laws(bound, weight, terms))
        self.weight = weight
        self.horizon = horizon
        coeffs = np.zeros((len(self.laws), bound), dtype=np.uint8)
        for i, law in enumerate(self.laws):
            for d, w in law:
                coeffs[i, d - 1] = w
        mask = np.arange(1, horizon + 1) % np.arange(1, bound + 1)[:, None] == 0
        self.values = np.asfortranarray(coeffs @ mask)
        self.values.flags.writeable = False

    def start(self) -> "Search":
        return Search(self)


class Search:
    def __init__(self, library: Library) -> None:
        self.library = library
        self.live = np.arange(len(library.laws))
        self.seen: set[int] = set()

    def observe(self, n: int, y: int) -> None:
        if not 1 <= n <= self.library.horizon or n in self.seen:
            raise ValueError("Invalid or repeated probe")
        self.seen.add(n)
        if not 0 <= y <= self.library.weight:
            self.live = self.live[:0]
        else:
            self.live = self.live[self.library.values[self.live, n - 1] == y]

    def ask(self, pool: list[int], policy: Policy) -> int | None:
        """All policies skip unanimous queries. Ties share the supplied order."""
        if len(self.live) <= 1:
            return None
        best = None
        worst = len(self.live)
        for n in sorted(pool) if policy == Policy.ORDERED else pool:
            if not 1 <= n <= self.library.horizon:
                raise ValueError("Invalid probe")
            if n in self.seen:
                continue
            votes = self.library.values[self.live, n - 1]
            if policy != Policy.BALANCED:
                if votes.min() != votes.max():
                    return n
                continue
            largest = int(np.bincount(votes).max())
            if largest < worst:
                best, worst = n, largest
        return best

    def decision(self) -> Decision:
        size = len(self.live)
        return Decision(size, self.library.laws[self.live[0]] if size == 1 else None)
