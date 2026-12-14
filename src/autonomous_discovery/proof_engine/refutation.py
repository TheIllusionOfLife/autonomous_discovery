"""Actively test a prefix fit against one additional long divisibility term."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from random import Random

from autonomous_discovery.proof_engine.revision import Atom, Rule, predict

PREFIX = 256
LIMIT = 2**12 - 1
# Structural prior: one unseen component of degree k and order dividing 2^k-1.
# This is a hypothesis class, not a claim that every system has this form.
PANEL = ((0, 0),) + tuple(
    (d, k) for k in range(1, 13) for d in range(PREFIX + 1, 2**k) if (2**k - 1) % d == 0
)
ALL = tuple(range(len(PANEL)))
POLICIES = ("consecutive", "shuffled", "singles", "fixed", "adaptive")


def pulse(i: int, n: int) -> int:
    d, w = PANEL[i]
    return w if d and n % d == 0 else 0


def _menu() -> tuple[int, ...]:
    columns = {}
    for n in range(PREFIX + 1, LIMIT + 1):
        column = tuple(pulse(i, n) for i in ALL)
        if any(column):
            columns.setdefault(column, n)
    return tuple(columns.values())


MENU = _menu()


@cache
def adaptive(live: tuple[int, ...]) -> tuple[int, int, int]:
    """Minimize worst depth, breaking ties by subtree path sum and probe size."""
    if len(live) <= 1:
        return 0, 0, 0
    plans = []
    for n in MENU:
        groups: dict[int, list[int]] = {}
        for i in live:
            groups.setdefault(pulse(i, n), []).append(i)
        if len(groups) > 1:
            children = [adaptive(tuple(group)) for group in groups.values()]
            plans.append(
                (1 + max(c[0] for c in children), len(live) + sum(c[1] for c in children), n)
            )
    return min(plans)


@cache
def fixed(budget: int, singles: bool = False) -> tuple[int, ...]:
    """Exhaust all subsets, optimizing for singleton predictions or split balance."""

    def cost(points: tuple[int, ...]) -> tuple[int, int, int]:
        counts = Counter(tuple(pulse(i, n) for n in points) for i in ALL)
        if singles:
            return -sum(x == 1 for x in counts.values()), counts[(0,) * budget], sum(points)
        return (
            sum(x * x for x in counts.values()),
            -sum(x == 1 for x in counts.values()),
            sum(points),
        )

    return min(combinations(MENU, budget), key=cost)


def recover_prefix(values: list[int]) -> Rule | None:
    """On a rejected fit try triangular inversion, one positive term per divisor."""
    rule: Rule = ()
    for n, y in enumerate(values, 1):
        residual = y - predict(rule, n)
        if residual < 0:
            return None
        if residual:
            rule += ((Atom(n, (0,)), residual),)
    return rule


@dataclass(frozen=True)
class Result:
    live: tuple[int, ...]
    trace: tuple[tuple[int, int], ...]
    rule: Rule | None


def run(
    base: Rule, observe: Callable[[int], int], policy: str, budget: int, seed: int = 0
) -> Result:
    """Only the scalar response crosses the measurement boundary."""
    if policy not in POLICIES or not 0 <= budget <= len(MENU):
        raise ValueError("Invalid query protocol")
    schedule = ()
    if policy in ("fixed", "singles"):
        schedule = fixed(budget, policy == "singles")
    elif policy == "shuffled":
        schedule = Random(seed).sample(MENU, budget)
    elif policy == "consecutive":
        schedule = range(PREFIX + 1, PREFIX + budget + 1)
    live = ALL
    trace = []
    for step in range(budget):
        if policy == "adaptive":
            if len(live) <= 1:
                break
            n = adaptive(live)[2]
        else:
            n = schedule[step]
        y = observe(n)
        trace.append((n, y))
        delta = y - predict(base, n)
        live = tuple(i for i in live if pulse(i, n) == delta)
    # Keep the incumbent only while consistent. Never guess between new terms.
    rule = base if 0 in live else None
    if len(live) == 1 and live[0] != 0:
        d, w = PANEL[live[0]]
        rule = base + ((Atom(d, (0,)), w),)
    return Result(live, tuple(trace), rule)


def extend(result: Result, term: tuple[int, int], observe: Callable[[int], int]) -> Result:
    """A period beyond the original horizon was invisible on the entire zero path."""
    d, w = term
    if d <= LIMIT or w <= 0:
        raise ValueError("Expected a positive pulse beyond the original query range")
    if result.live != (0,) or result.rule is None:
        return result
    y = observe(d)
    delta = y - predict(result.rule, d)
    trace = (*result.trace, (d, y))
    if delta == 0:
        return Result((0,), trace, result.rule)
    if delta == w:
        return Result((len(PANEL),), trace, result.rule + ((Atom(d, (0,)), w),))
    return Result((), trace, None)
