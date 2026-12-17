"""Learn new columns from residuals, then separate their predictions by measurement."""

import pytest

from autonomous_discovery.proof_engine.active_arithmetic import (
    build,
    choose,
    design,
    generate,
    schedule,
    search,
    vector,
)


def test_closed_grammar_and_consensus_extrapolation() -> None:
    for expr in ["exec(k)", "3", "k.real", "k**(k**k)", "2**k+k+1", "k//(k-1)", "True"]:
        with pytest.raises(ValueError):
            vector(expr)
    assert vector("2**k-1")[-1] == 32767
    target = {1: 3, 2: 5, 3: 7, 4: 9, 5: 66}
    assert choose(generate(), target)[0] == "(1+(2*k))"
    assert choose(["k", "k+1", "oops"], target)[0] is None


def test_library_contains_recombination_and_optional_divisor_completion() -> None:
    seen = {(37, 5), (65, 8)}
    raw = build(seen, None, False)
    assert () in raw and ((37, 5), (65, 8)) in raw
    assert ((37, 10),) in raw and ((65, 16),) not in raw
    assert ((32767, 15),) not in raw
    plain = build(seen, "2**k-1", False)
    expanded = build(seen, "2**k-1", True)
    assert ((32767, 15),) in plain
    assert ((341, 10),) in expanded and ((341, 10),) not in plain
    assert len(expanded) == len(set(expanded))


def test_active_observation_separates_and_stops_when_inconsistent() -> None:
    laws = build({(37, 9), (41, 10), (43, 11)}, None, False)
    panel = design(laws)
    fixed = schedule(panel, 5)
    paths = set()
    for law in laws:
        calls = []

        def observe(n):
            calls.append(n)
            return sum(w for d, w in law if n % d == 0)

        run = search(panel, observe, "active", 5)
        assert run.law == law and run.remaining == 1
        assert len(calls) == len(set(calls)) <= 5
        assert all(32 < n <= 32767 for n in calls)
        assert tuple(calls) == tuple(n for n, _ in run.trace)
        paths.add(tuple(calls))
        other = search(panel, observe, "fixed", 5)
        assert tuple(n for n, _ in other.trace) == fixed
    assert len(paths) > 1
    bad = search(panel, lambda n: -1, "active", 5)
    assert bad.law is None and bad.remaining == 0 and len(bad.trace) == 1
    assert search(panel, lambda n: 1 // 0, "active", 0).law == ()
