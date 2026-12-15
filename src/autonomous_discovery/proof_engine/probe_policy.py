"""A closed scheduling language for comparing local and random proposers."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Self


@dataclass(frozen=True)
class Policy:
    weights: tuple[int, ...]
    direct: bool
    reverse: bool

    @classmethod
    def parse(cls, raw: object) -> Self:
        if (
            not isinstance(raw, list)
            or len(raw) != 8
            or any(type(x) is not int or abs(x) > 4 for x in raw)
            or any(x not in (0, 1) for x in raw[6:])
        ):
            raise ValueError("Expected six integer weights in [-4,4] and two binary flags")
        return cls(tuple(raw[:6]), bool(raw[6]), bool(raw[7]))

    @lru_cache(maxsize=8192)
    def choose(self, m: int, spare: int, scanned: tuple[int, ...]) -> int | None:
        """Maximize a linear score, breaking ties toward the smaller exponent."""
        pending = {k for k in range(1, spare + 1) if all(i % k != 0 for i in scanned)}
        if not pending:
            return None
        best = None
        for i in range(1, m + 1):
            degrees = _divisors(i)
            new = [k for k in degrees if k in pending]
            if new:
                features = (i, len(new), new[0], new[-1], max(0, i - spare), len(degrees))
                score = sum(a * b for a, b in zip(self.weights, features, strict=True))
                if best is None or score > best[0]:
                    best = score, i
        assert best is not None
        return best[1]


@lru_cache(maxsize=256)
def _divisors(i: int) -> tuple[int, ...]:
    return tuple(k for k in range(1, i + 1) if i % k == 0)
