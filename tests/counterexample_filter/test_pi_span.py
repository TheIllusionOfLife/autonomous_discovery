"""Independent checks for the finite-field product experiment."""

from itertools import product

import pytest

from autonomous_discovery.counterexample_filter.pi_span import cases, discover, span_equal


def test_binary_and_ternary_cases_match_explicit_span_closure() -> None:
    for p in (2, 3):
        for factors, result in cases(p, 2):
            vectors = {(0, 0)}
            for v in product(*factors):
                vectors = {
                    tuple((x + c * y) % p for x, y in zip(w, v, strict=True))
                    for w in vectors
                    for c in range(p)
                }
            axis_sizes = [len({c * x % p for c in range(p) for x in s}) for s in factors]
            assert result == (len(vectors) == axis_sizes[0] * axis_sizes[1])


def test_counterexamples_and_boundary() -> None:
    assert not span_equal(5, ((1,), (2,)))
    assert span_equal(5, ((1,), (2, 3), (0,)))
    with pytest.raises(ValueError):
        span_equal(4, ((2,), (1,)))
    with pytest.raises(ValueError):
        span_equal(3, ((), (1,)))


def test_search_and_transfer() -> None:
    training = list(cases(3, 2))
    assert len(training) == 49
    rules = discover(training)
    assert len(rules) == 1
    rule = rules[0]
    assert all(rule.predict(s) == truth for s, truth in cases(2, 4))
    assert all(rule.predict(s) == truth for s, truth in cases(5, 2))
