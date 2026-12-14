"""The searcher sees only probe numbers and returned integers."""

import pytest

from autonomous_discovery.proof_engine.blind_search import Library, Policy


def test_library_contains_every_bounded_sparse_sum_once() -> None:
    lib = Library(bound=3, weight=3, terms=2, horizon=6)
    assert len(lib.laws) == 1 + 3 * 3 + 3 * 3
    assert ((1, 1), (3, 2)) in lib.laws
    assert ((1, 2), (2, 2)) not in lib.laws
    assert len(set(lib.laws)) == len(lib.laws)
    assert len({tuple(row) for row in lib.values}) == len(lib.laws)
    with pytest.raises(ValueError):
        Library(bound=4, weight=2, terms=2, horizon=3)


def test_greedy_minimizes_largest_group_and_random_skips_unanimous() -> None:
    lib = Library(bound=3, weight=2, terms=2, horizon=6)
    trial = lib.start()
    pool = [4, 3, 6, 1, 2, 5]
    q = trial.ask(pool, Policy.BALANCED)
    scores = {
        n: max(sum(row[n - 1] == k for row in lib.values) for k in range(3))
        for n in pool
    }
    assert scores[q] == min(scores.values())
    trial.observe(1, 0)
    assert trial.ask([1, 5, 3, 2], Policy.SHUFFLED) == 3
    assert trial.ask([1, 5, 3, 2], Policy.ORDERED) == 2
    assert trial.ask([5], Policy.BALANCED) is None
    assert trial.decision().status == "unresolved"


def test_reject_after_a_unanimous_error_even_if_unique() -> None:
    lib = Library(bound=3, weight=3, terms=2, horizon=6)
    trial = lib.start()
    trial.observe(1, 1)
    trial.observe(2, 1)
    trial.observe(3, 3)
    assert trial.decision().law == ((1, 1), (3, 2))
    assert trial.ask([4, 5, 6], Policy.BALANCED) is None
    trial.observe(4, 2)
    assert trial.decision().status == "rejected"
    assert trial.decision().law is None


def test_invalid_measurements_cannot_wrap_or_repeat() -> None:
    trial = Library(bound=3, weight=3, terms=2, horizon=6).start()
    for n in (0, 7):
        with pytest.raises(ValueError):
            trial.observe(n, 1)
    trial.observe(1, 0)
    with pytest.raises(ValueError):
        trial.observe(1, 0)
    trial.observe(2, 256)
    assert trial.decision().status == "rejected"
