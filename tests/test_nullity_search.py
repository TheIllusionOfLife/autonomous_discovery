"""The learner gets only a degree ceiling and scalar answers."""

from itertools import combinations
from math import lcm

import pytest

from autonomous_discovery.blind_trial import Case, measure
from autonomous_discovery.proof_engine.nullity_search import (
    discover,
    nullity,
    roots,
    value,
)


def test_repeated_components_and_nontrivial_suborders() -> None:
    # Both 3 and 15 divide 255. Order 3 needs to be peeled before probing 15.
    # A triple factor contributes at d, 2d and 4d.
    expected = ((3, 2), (6, 2), (12, 2), (15, 4), (31, 5))
    calls = []

    def oracle(n):
        assert 1 <= n < 2**15 and n not in calls
        calls.append(n)
        return value(expected, n)

    result = discover(15, oracle)
    assert result.terms == expected
    assert list(result.probes) == calls
    assert result.queries <= result.bound


def test_all_short_binary_stencils_and_every_future_period() -> None:
    for f in range(1, 512, 2):
        case = Case("ring", tuple(i for i in range(f.bit_length()) if f >> i & 1))
        result = discover(8, lambda n: nullity(f, n))
        assert result.queries <= result.bound
        assert sum(w for _, w in result.terms) == f.bit_length() - 1
        for n in range(1, 65):
            assert value(result.terms, n) == measure(case, n) == nullity(f, n)


def test_upper_half_packs_and_covers_even_with_slack() -> None:
    for m in range(1, 80):
        probes = roots(m)
        assert len(probes) == (m + 1) // 2
        assert all(lcm(a, b) >= 2**m for a, b in combinations(probes, 2))
        assert all(any(n % (2**k - 1) == 0 for n in probes) for k in range(1, m + 1))
        assert discover(m, lambda n: 0).probes == probes
    assert discover(3, lambda n: nullity(0b111, n)).terms == ((3, 2),)
    with pytest.raises(ValueError):
        discover(0, lambda n: 0)
    with pytest.raises(ValueError):
        discover(4, lambda n: 5)


def test_large_indices_and_saturated_multiplicity() -> None:
    # (X+1)^32
    f = 2**32 + 1
    result = discover(32, lambda n: nullity(f, n))
    assert result.terms == ((1, 1), (2, 1), (4, 2), (8, 4), (16, 8), (32, 16))
    assert max(result.probes) == 2**32 - 1
    assert nullity(1, 2**80 - 1) == 0
    with pytest.raises(ValueError):
        nullity(2, 1)


def test_pruning_uses_remaining_degree_without_knowing_the_polynomial() -> None:
    # At m=6 order 15 is detected on the first scan. The remaining budget
    # is 2, and degrees 1 and 2 have already been covered by 2^4-1.
    partial = discover(6, lambda n: 4 * (n % 15 == 0), prune=True)
    assert partial.terms == ((15, 4),)
    assert 31 not in partial.probes and 63 not in partial.probes
    assert 30 in partial.probes
    # With one more degree available we must still check for order 7.
    loose = discover(7, lambda n: 4 * (n % 15 == 0), prune=True)
    assert 63 in loose.probes and 31 not in loose.probes
    assert discover(4, lambda n: 4 * (n % 15 == 0), prune=True).terms == ((15, 4),)


def test_pruned_transcripts_are_subsets_with_independent_certificates() -> None:
    from autonomous_discovery.proof_engine.nullity_certificate import certify

    for m in range(1, 11):
        for f in range(1, 1 << (m + 1), 2):
            answers = {}

            def ask(n):
                assert n not in answers
                answers[n] = nullity(f, n)
                return answers[n]

            result = discover(m, ask, prune=True)
            baseline = discover(m, lambda n: nullity(f, n))
            assert result.terms == baseline.terms
            assert result.probes == tuple(answers)
            assert answers.keys() <= set(baseline.probes)
            certify(m, result.terms, answers)
