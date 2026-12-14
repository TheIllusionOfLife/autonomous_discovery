"""Check independent oracles, matched budgets, scoring and replay before the blind draw."""

from random import Random

import pytest

from autonomous_discovery.blind_trial import (
    Case,
    audit,
    classify,
    draw,
    evaluate,
    measure,
    play,
    protocol,
    truth,
)
from autonomous_discovery.proof_engine.blind_search import Library, Policy


def test_ring_tracks_cancellation_and_periodic_state_counts() -> None:
    # x[i]+x[i+1]+x[i+2]=0 gives a two-dimensional kernel at multiples of 3.
    case = Case("ring", (0, 1, 2))
    for n in range(1, 50):
        assert measure(case, n) == truth(case, n) == 2 * int(n % 3 == 0)
    assert classify(case) == ((3, 2),)
    assert measure(Case("ring", (0, 2)), 1) == 1


def test_shifted_permutation_cannot_be_fit_or_hidden_by_skipping() -> None:
    perm = (1, 0, 3, 4, 2)
    case = Case("permutation", perm)
    shifted = Case("shifted", perm)
    assert classify(case) == ((2, 2), (3, 3))
    assert classify(shifted) is None
    for n in range(1, 50):
        assert truth(shifted, n) == measure(shifted, n) == measure(case, n + 1)
    assert truth(case, 6) == 5
    assert classify(Case("permutation", tuple(range(1, 17)) + (0,))) is None


def test_finite_agreement_does_not_prove_a_law() -> None:
    case = Case("permutation", tuple(range(1, 67)) + (0,))
    assert all(measure(case, n) == 0 for n in range(1, 65))
    assert classify(case) is None
    trial = play(Library(3, 3, 2, 64), case, Policy.ORDERED, 100)
    score = evaluate(case, trial)
    assert score["after"] == "wrong"
    assert score["witness"] == 67


def test_blind_design_is_paired_and_replayable() -> None:
    cases = draw(101)
    assert cases == draw(101) and cases != draw(202)
    assert len(cases) == len(set(cases)) == 144
    assert protocol()["training"] == 8
    lib = Library(4, 5, 3, 64)
    trial = play(lib, cases[0], Policy.BALANCED, 999)
    assert trial == play(lib, cases[0], Policy.BALANCED, 999)
    controls = [play(lib, cases[0], p, 999) for p in Policy]
    assert all(t.audit == trial.audit for t in controls)
    for t in controls:
        assert len(t.queries) <= 8 and len(set(t.audit)) == 2
        assert not set(t.queries).intersection(t.audit)
        assert all(1 <= n <= 64 for n in t.queries + t.audit)
    # Audit all labels independently of the search.
    audit(cases[:3])
    with pytest.raises(ValueError):
        measure(cases[0], 0)


def test_independent_count_matches_direct_ranks_on_small_random_systems() -> None:
    rng = Random(17)
    for _ in range(10):
        taps = (0, *(i for i in range(1, 6) if rng.randrange(2)), 6)
        case = Case("ring", taps)
        for n in (1, 2, 7, 16, 63, 129):
            assert truth(case, n) == measure(case, n)


def test_recording_preserves_decisions_and_every_denominator() -> None:
    from autonomous_discovery.blind_trial import record, summarize

    # All groups are scored even if no proposal survives.
    cases = [Case("ring", (0, 1, 2)), Case("permutation", (1, 0)), Case("shifted", (1, 0))]
    lib = Library(3, 3, 2, 64)
    rows = record(cases, lib, 77)
    assert record(cases, lib, 77) == rows
    assert len(rows) == len(cases)
    assert rows[1]["trials"]["ordered"]["audit"] == rows[2]["trials"]["ordered"]["audit"]
    summaries = summarize(rows)
    for group in summaries.values():
        for policy in Policy:
            block = group[policy]
            assert sum(block["after"].values()) == sum(block["before"].values()) == 1
    assert summaries["shifted"]["balanced"]["after"]["rejected"] == 1
    assert summaries["permutation"]["balanced"]["after"]["exact"] == 1


def test_long_cycle_cannot_be_detected_from_the_permitted_window() -> None:
    from autonomous_discovery.blind_trial import prefix_law

    long = Case("permutation", tuple(range(1, 67)) + (0,))
    assert prefix_law(long) == ()
    assert classify(long) is None
    assert prefix_law(Case("shifted", (1, 0))) is None
