"""Synthesize natural-number expressions from directly measured ranks."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from operator import add
from typing import NamedTuple

from autonomous_discovery.counterexample_filter.vector_span import (
    FEATURES,
    Observation,
    statistics,
)


class Sample(NamedTuple):
    total: int
    differences: int
    rank: int


def sample(row: Observation) -> Sample:
    stats = [statistics(row.p, factor) for factor in row.factors]
    total = sum(x["rank"] for x in stats)
    return Sample(total, sum(x["difference_rank"] for x in stats), total - row.deficit)


@dataclass(frozen=True)
class Conflict:
    p: int
    inputs: tuple[int, int]
    left_rank: int
    right_rank: int


@dataclass(frozen=True)
class Selection:
    survivors: list[str]
    eliminated: dict[str, Conflict]
    examined: int


def select_feature(rows: Iterable[Observation]) -> Selection:
    """Eliminate a feature when identical inputs imply two distinct outputs."""
    seen: dict[str, dict[tuple[int, int], int]] = {key: {} for key in FEATURES}
    eliminated = {}
    examined = 0
    for row in rows:
        examined += 1
        stats = [statistics(row.p, factor) for factor in row.factors]
        total = sum(item["rank"] for item in stats)
        rank = total - row.deficit
        for key in list(seen):
            inputs = (total, sum(item[key] for item in stats))
            previous = seen[key].setdefault(inputs, rank)
            if previous != rank:
                eliminated[key] = Conflict(row.p, inputs, previous, rank)
                del seen[key]
        if len(seen) <= 1:
            break
    return Selection(list(seen), eliminated, examined)


class Target(StrEnum):
    RANK = "r"
    LOSS = "(a - r)"
    GAIN = "(r - b)"

    def value_at(self, row: Sample) -> int:
        if self is Target.RANK:
            return row.rank
        if self is Target.LOSS:
            return row.total - row.rank
        return row.rank - row.differences


def _sub(x: int, y: int) -> int:
    return max(0, x - y)  # Lean Nat.sub


_OPERATIONS = {"+": add, "-": _sub, "min": min, "max": max}
_ATOMS = ("0", "1", "a", "b")


@dataclass(frozen=True)
class Expression:
    op: str
    children: tuple["Expression", ...] = ()

    def __post_init__(self) -> None:
        if self.op in _ATOMS and not self.children:
            return
        if self.op not in _OPERATIONS or len(self.children) != 2:
            raise ValueError("Unsupported operation or arity")

    def evaluate(self, row: Sample) -> int:
        if not self.children:
            return (0, 1, row.total, row.differences)[_ATOMS.index(self.op)]
        return _OPERATIONS[self.op](*(node.evaluate(row) for node in self.children))

    def lean(self) -> str:
        if not self.children:
            return self.op
        x, y = (node.lean() for node in self.children)
        if self.op in ("min", "max"):
            return f"({self.op} {x} {y})"
        return f"({x} {self.op} {y})"


def _enumerate(rows: list[Sample], max_nodes: int) -> Iterator[Expression]:
    """Keep one smallest expression per output vector on the current witnesses."""
    levels: dict[int, list[Expression]] = {1: []}
    seen = set()
    for size in range(1, max_nodes + 1, 2):
        levels[size] = []
        if size == 1:
            candidates = (Expression(atom) for atom in _ATOMS)
        else:
            candidates = (
                Expression(op, (x, y))
                for n in range(1, size, 2)
                for x, y, op in product(levels[n], levels[size - n - 1], _OPERATIONS)
            )
        for expr in candidates:
            outputs = tuple(expr.evaluate(r) for r in rows)
            if outputs not in seen:
                seen.add(outputs)
                levels[size].append(expr)
                yield expr


@dataclass(frozen=True)
class Search:
    expression: Expression
    rejections: list[tuple[Expression, Sample]]


def synthesize(rows: list[Sample], target: Target, max_nodes: int = 7) -> Search:
    """Restart on each new witness so previously indistinguishable terms can split."""
    if not rows:
        raise ValueError("No measurements")
    if len({(r.total, r.differences) for r in rows}) != len(set(rows)):
        raise ValueError("Conflicting measurements for the same features")
    rejections = []
    witnesses = []
    while True:
        expr = next(
            (
                e
                for e in _enumerate(witnesses, max_nodes)
                if all(e.evaluate(w) == target.value_at(w) for w in witnesses)
            ),
            None,
        )
        if expr is None:
            raise LookupError("Expression budget exhausted")
        failed = next((r for r in rows if expr.evaluate(r) != target.value_at(r)), None)
        if failed is None:
            return Search(expr, rejections)
        witnesses.append(failed)
        rejections.append((expr, failed))
