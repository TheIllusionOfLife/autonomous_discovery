"""Observation guards cannot read the oracle or mutate the current state."""

import pytest

from autonomous_discovery.proof_engine.nullity_search import discover, nullity
from autonomous_discovery.proof_engine.probe_guard import Guard, State

RULE = "room < pending + degree or last < width"


@pytest.mark.parametrize(
    "expr",
    [
        "room",
        "False",
        "degree if room else last",
        "room.__class__ < degree",
        "pending * last > 0",
        "__import__('os')",
        "0 < room < 1",
        "last < True",
        "0 or room < degree",
        "last < (room and degree)",
        "unknown <= 1",
        "room < degree" + " or last == 1" * 64,
    ],
)
def test_guard_language_is_closed(expr) -> None:
    with pytest.raises(ValueError):
        Guard.parse(expr)


def test_strict_thresholds_and_dyadic_boundary() -> None:
    guard = Guard.parse(RULE)
    assert not guard(State(room=6, pending=3, degree=3, last=3, width=3))
    assert guard(State(room=5, pending=3, degree=3, last=3, width=3))
    assert guard(State(room=7, pending=0, degree=1, last=1, width=2))
    assert not guard(State(room=7, pending=0, degree=1, last=2, width=2))


def test_only_real_queries_are_charged_and_no_guessing_when_uncertain() -> None:
    # Order 3 has degree two. With ceiling 3 there is no room for its square.
    old = discover(3, lambda n: nullity(7, n), prune=True)
    calls = {}

    def observe(n):
        assert n != 6 and n not in calls
        calls[n] = nullity(7, n)
        return calls[n]

    result = discover(3, observe, prune=True, guard=Guard.parse(RULE))
    assert result.terms == old.terms
    assert tuple(calls) == result.probes == tuple(q for q in old.probes if q != 6)
    assert 6 in old.probes
    with pytest.raises(ValueError, match="unsafe"):
        discover(4, lambda n: nullity(21, n), prune=True, guard=Guard.parse("room <= degree"))


def test_partial_layer_and_unseen_odd_mass() -> None:
    # (x+1)^5 has increments 1,1,2,1. A fifth layer cannot follow.
    old = discover(10, lambda n: nullity(51, n), prune=True)
    short = discover(10, lambda n: nullity(51, n), prune=True, guard=Guard.parse("last < width"))
    assert old.terms == short.terms
    assert 16 in old.probes and 16 not in short.probes
    # (x+1)(x^2+x+1) fills the entire budget. The first odd row already knows both.
    old = discover(3, lambda n: nullity(9, n), prune=True)
    short = discover(
        3, lambda n: nullity(9, n), prune=True, guard=Guard.parse("room < pending + degree")
    )
    assert old.terms == short.terms
    assert 2 in old.probes and 2 not in short.probes
