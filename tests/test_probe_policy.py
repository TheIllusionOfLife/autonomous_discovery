"""Proposers choose only numeric scheduling parameters, never executable code."""

import pytest

from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, nullity
from autonomous_discovery.proof_engine.probe_policy import Policy


@pytest.mark.parametrize(
    "raw",
    [
        [1] * 7,
        [1] * 9,
        [1] * 6 + [0, 2],
        [-5] + [0] * 7,
        [True] + [0] * 7,
        ["print(1)"] * 8,
        {"index": 1},
    ],
)
def test_bounded_grammar(raw) -> None:
    with pytest.raises(ValueError):
        Policy.parse(raw)


def test_recompute_eligible_degrees_after_each_scan() -> None:
    p = Policy.parse([0, 1, 0, 0, 0, 0, 0, 0])
    assert p.choose(7, 7, ()) == 6
    assert p.choose(7, 5, (6,)) == 4
    assert p.choose(7, 3, (6,)) is None
    assert p.choose(7, 5, (6, 4)) == 5
    with pytest.raises(ValueError):
        discover(4, lambda n: 0, policy=p)


@pytest.mark.parametrize("direct,reverse", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_alternative_paths_certify_even_without_free_data(direct, reverse) -> None:
    p = Policy.parse([-1, 2, -2, 1, -3, 0, direct, reverse])
    for f in range(1, 512, 2):
        raw = {}

        def observe(n):
            assert 0 < n < 256 and n not in raw
            raw[n] = nullity(f, n)
            return raw[n]

        result = discover(8, observe, prune=True, policy=p)
        assert result.terms == discover(8, lambda n: nullity(f, n), prune=True).terms
        assert result.probes == tuple(raw)
        assert result.queries <= result.bound
        certify(8, result.terms, raw)
