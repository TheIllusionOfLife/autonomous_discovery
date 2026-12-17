"""Propose missing feature indices, then separate rival corrections by scalar probes."""

import ast
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import isqrt
from operator import add, floordiv, mul, sub
from random import Random

import numpy as np

from autonomous_discovery.proof_engine.arithmetic import PREFIX

MASS = 15
LIMIT = 32767
LEAVES = ("1", "2", "k")
OPERATORS = {"+": add, "-": sub, "*": mul, "//": floordiv, "**": pow}
type Law = tuple[tuple[int, int], ...]


def generate(size: int | None = None) -> Iterator[str]:
    if size is None:
        for k in range(3):
            yield from generate(k)
    elif size == 0:
        yield from LEAVES
    else:
        for i in range(size):
            for a in generate(i):
                for b in generate(size - i - 1):
                    for op in OPERATORS:
                        yield f"({a}{op}{b})"


def vector(source: str) -> tuple[int, ...]:
    """Evaluate all inputs up front. Never run text returned by a proposer."""
    if not isinstance(source, str) or len(source) > 80 or not source.isascii():
        raise ValueError("Invalid expression")
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Invalid syntax") from exc
    if sum(isinstance(x, ast.BinOp) for x in ast.walk(tree)) > 2:
        raise ValueError("Too many operations")

    def evaluate(node: ast.AST, k: int) -> int:
        match node:
            case ast.Name(id="k"):
                return k
            case ast.Constant(value=c) if type(c) is int and c in (1, 2):
                return c
            case ast.BinOp(left=l, op=op, right=r):
                symbol = {
                    ast.Add: "+",
                    ast.Sub: "-",
                    ast.Mult: "*",
                    ast.FloorDiv: "//",
                    ast.Pow: "**",
                }.get(type(op))
                a, b = evaluate(l, k), evaluate(r, k)
                if (
                    not symbol
                    or (symbol == "**" and not 0 <= b <= 16)
                    or (symbol == "//" and b == 0)
                ):
                    raise ValueError("Invalid operation")
                value = OPERATORS[symbol](a, b)
                if abs(value) > 65536:
                    raise ValueError("Out of bounds")
                return value
        raise ValueError("Invalid expression")

    return tuple(evaluate(tree, k) for k in range(1, MASS + 1))


def choose(sources: Iterable[str], targets: dict[int, int]) -> tuple[str | None, int]:
    """Require agreement at two distinct development inputs. Prefer earlier ties."""
    best, hits = None, 1
    for source in sources:
        try:
            values = vector(source)
        except ValueError:
            continue
        score = sum(values[k - 1] == v for k, v in targets.items())
        if score > hits:
            best, hits = source, score
    return best, hits if best else 0


def build(seen: set[tuple[int, int]], source: str | None, divisors: bool) -> tuple[Law, ...]:
    atoms = set(seen)
    if source is not None:
        for w, d in enumerate(vector(source), 1):
            if PREFIX < d <= LIMIT:
                atoms.add((d, w))
                if divisors:
                    for i in range(1, isqrt(d) + 1):
                        if d % i == 0:
                            atoms.update((j, w) for j in (i, d // i) if j > PREFIX)
    laws: set[Law] = {(), *((atom,) for atom in atoms)}
    for (d, w), (e, v) in combinations_with_replacement(sorted(atoms), 2):
        if w + v <= MASS:
            laws.add(((d, w + v),) if d == e else ((d, w), (e, v)))
    return tuple(sorted(laws, key=lambda law: (len(law), law)))


@dataclass(eq=False)
class Panel:
    laws: tuple[Law, ...]
    points: tuple[int, ...]
    votes: np.ndarray


def design(laws: tuple[Law, ...]) -> Panel:
    """Compress lengths with identical predictions for all corrections."""
    values = np.zeros((LIMIT + 1, len(laws)), dtype=np.int16)
    for i, law in enumerate(laws):
        for d, w in law:
            values[d::d, i] += w
    reps = {}
    for n in np.flatnonzero(values.any(axis=1)):
        reps.setdefault(values[n].tobytes(), int(n))
    points = tuple(reps.values())
    return Panel(laws, points, values[list(points)])


def _cost(votes: np.ndarray) -> int:
    counts = np.bincount(votes)
    return int(counts @ counts)


@lru_cache(maxsize=64)
def schedule(panel: Panel, budget: int) -> tuple[int, ...]:
    """Greedily minimize indistinguishable pairs, without observing any outcomes."""
    groups = np.zeros(len(panel.laws), dtype=np.int64)
    result = []
    for _ in range(min(budget, len(panel.points))):
        options = [i for i, n in enumerate(panel.points) if n not in result]
        j = min(options, key=lambda i: _cost(groups * (MASS + 1) + panel.votes[i]))
        result.append(panel.points[j])
        _, groups = np.unique(groups * (MASS + 1) + panel.votes[j], return_inverse=True)
    return tuple(result)


@lru_cache(maxsize=2048)
def _next(panel: Panel, live: tuple[int, ...]) -> int:
    return min(range(len(panel.points)), key=lambda j: _cost(panel.votes[j, list(live)]))


@dataclass(frozen=True)
class Result:
    law: Law | None
    remaining: int
    trace: tuple[tuple[int, int], ...]


def search(
    panel: Panel, observe: Callable[[int], int], policy: str, budget: int, seed: int = 0
) -> Result:
    """Observe residuals only. Resolve ties by sparsity then lexicographic order."""
    if policy == "fixed":
        plan = schedule(panel, budget)
    elif policy == "random":
        plan = Random(seed).sample(panel.points, min(budget, len(panel.points)))
    elif policy == "active":
        plan = ()
    else:
        raise ValueError("Unknown policy")
    live = tuple(range(len(panel.laws)))
    trace = []
    for step in range(min(budget, len(panel.points))):
        if policy == "active":
            if len(live) <= 1:
                break
            j = _next(panel, live)
        else:
            j = panel.points.index(plan[step])
        n = panel.points[j]
        y = observe(n)
        trace.append((n, y))
        live = tuple(i for i in live if panel.votes[j, i] == y)
    return Result(panel.laws[live[0]] if live else None, len(live), tuple(trace))
