"""Identification from a measured prefix and a bounded number of scalar queries."""

from itertools import product

import pytest

from autonomous_discovery.proof_engine.refutation import (
    MENU,
    PANEL,
    POLICIES,
    adaptive,
    fixed,
    recover_prefix,
    run,
)
from autonomous_discovery.proof_engine.revision import Atom, predict


def test_menu_retains_every_nonconstant_split() -> None:
    assert len(PANEL) == 12 and PANEL[0] == (0, 0)
    assert len(MENU) == 11
    signatures = {}
    for n in range(257, 4096):
        column = tuple(w if d and n % d == 0 else 0 for d, w in PANEL)
        if any(column):
            signatures.setdefault(column, n)
    assert tuple(signatures.values()) == MENU


def test_optimal_depth_and_fixed_separating_length() -> None:
    assert adaptive(tuple(range(len(PANEL))))[0] == 5
    assert len(fixed(10)) == 10
    for policy, limit in [("adaptive", 5), ("fixed", 10)]:
        traces = []
        for d, w in PANEL:
            calls = []

            def query(n: int) -> int:
                calls.append(n)
                return int(n % 3 == 0) + (w if d and n % d == 0 else 0)

            base = ((Atom(3, (0,)), 1),)
            result = run(base, query, policy, limit)
            assert result.live == (PANEL.index((d, w)),)
            assert result.rule == (base + ((Atom(d, (0,)), w),) if d else base)
            assert calls == [n for n, _ in result.trace]
            assert len(set(calls)) == len(calls) <= limit
            assert all(256 < n <= 4095 for n in calls)
            traces.append(tuple(calls))
        assert max(map(len, traces)) == limit
        if policy == "adaptive":
            assert len(set(traces)) > 1
        else:
            assert len(set(traces)) == 1


def test_short_budget_does_not_confuse_ambiguity_with_refutation() -> None:
    for policy in POLICIES:
        result = run((), lambda n: 0, policy, 1)
        assert len(result.live) > 1 and result.rule == ()
    contradictory = run((), lambda n: -1, "adaptive", 5)
    assert contradictory.rule is None and not contradictory.live
    assert len(contradictory.trace) == 1
    positive = run((), lambda n: 12 if n % 4095 == 0 else 0, "adaptive", 1)
    assert 0 not in positive.live and len(positive.live) > 1 and positive.rule is None
    with pytest.raises(ValueError):
        run((), lambda n: 0, "typo", 1)


def test_prefix_extension_is_exact_or_abstains() -> None:
    for weights in product((0, 1, 2), repeat=3):
        values = [
            sum(w for w, d in zip(weights, (2, 7, 256)) if n % d == 0) for n in range(1, 257)
        ]
        rule = recover_prefix(values)
        assert [predict(rule, n) for n in range(1, 257)] == values
    assert recover_prefix([1, 0] * 128) is None


def test_new_pulse_only_refines_the_old_zero_branch() -> None:
    from autonomous_discovery.proof_engine.refutation import extend

    calls = []

    def probe(n: int) -> int:
        calls.append(n)
        return 17

    base = run((), lambda n: 0, "adaptive", 5)
    new = extend(base, (5003, 17), probe)
    assert new.rule == ((Atom(5003, (0,)), 17),)
    assert len(new.trace) == 5
    other = run((), lambda n: 11 if n % 2047 == 0 else 0, "adaptive", 5)
    assert extend(other, (5003, 17), probe) == other
    assert calls == [5003]
    assert extend(base, (5003, 17), lambda n: 0).rule == ()
    assert extend(base, (5003, 17), lambda n: 16).rule is None
    with pytest.raises(ValueError):
        extend(base, (1023, 10), probe)
