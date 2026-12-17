"""The follow-up freezes the correction family before running the full population."""

from collections import Counter

from autonomous_discovery.active_trial import cohorts
from autonomous_discovery.doubled_trial import check, library, population
from autonomous_discovery.proof_engine.active_arithmetic import design, search


def test_complete_family_identified_in_eight_even_with_no_order_hint() -> None:
    laws = library("2**k-1")
    assert len(laws) == len(set(laws)) == 58
    assert ((60, 4),) in laws and ((63, 6), (126, 6)) in laws
    assert ((126, 6),) not in laws
    panel = design(laws)
    depths = []
    for target in panel.laws:
        result = search(panel, lambda n: sum(w for d, w in target if n % d == 0), "active", 8)
        assert result.remaining == 1 and result.law == target
        depths.append(len(result.trace))
    assert max(depths) == 8


def test_full_census_tracks_both_prior_queries_and_reversals() -> None:
    cases = population()
    assert len(cases) == 24576
    assert Counter(c.system[-1] for c in cases) == {14: 8192, 15: 16384}
    seen = set(sum(cohorts().values(), []))
    assert {c for c, group in cases.items() if group == "seen"} == seen
    for case, group in cases.items():
        rev = type(case)("ring", tuple(case.system[-1] - i for i in reversed(case.system)))
        assert (group == "fresh") == (case not in seen and rev not in seen)


def test_independent_all_length_check_on_both_old_exceptions() -> None:
    from autonomous_discovery.blind_trial import Case

    panel = design(library("2**k-1"))
    for taps in [(0, 1, 2, 3, 7, 10, 11, 12, 14), (0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14)]:
        case = Case("ring", taps)
        row = check(case, panel, {})
        assert row["active"]["status"] == "exact"
        assert len(row["active"]["trace"]) <= 8
        assert len(row["fixed"]["trace"]) == 8


def test_fixed_bound_checks_every_length_and_rejects_broken_certificates() -> None:
    import pytest

    from autonomous_discovery.fixed_bound import PAIRS, POINTS, verify

    assert verify(POINTS, PAIRS) == (17, 49, 3)
    with pytest.raises(ValueError):
        verify(POINTS[:-1], PAIRS)
    with pytest.raises(ValueError):
        verify(POINTS, PAIRS[:-1])
    with pytest.raises(ValueError):
        verify(POINTS, [*PAIRS, PAIRS[0]])
