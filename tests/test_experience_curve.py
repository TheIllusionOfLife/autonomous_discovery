"""Secondary closed-world transfer experiment, distinct from model inference."""

import numpy as np
import pytest

from autonomous_discovery import experience_curve as curve
from autonomous_discovery.experience_trial import GRID, expression


@pytest.fixture(scope="module")
def space():
    return curve.catalogue()


def test_canonical_programs_and_disjoint_trials(space) -> None:
    assert space.values.shape == (len(space.formulas), 121)
    assert len(set(map(bytes, space.values))) == len(space.formulas)
    for j in range(0, len(space.formulas), 401):
        fn = expression(space.formulas[j])
        assert [fn(x=x, y=y) for x, y in GRID] == space.values[j].tolist()
    seen = set()
    for block in range(16):
        source, test = curve.partition(space, block)
        assert len(source) == 128 and len(test) == 5 * 24
        assert not set(space.roots[source]) & set(space.roots[test])
        assert set(space.roots[test]) == {"min", "max", "//", "%", "^"}
        assert not seen.intersection(test)
        seen.update(test)


def test_failure_memory_uses_only_source_and_records_first_wrong_guess() -> None:
    # Same first observation. Point 1 rules out the first guess for both tasks.
    values = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 1]])
    memory = curve.mistakes(values, [0, 1, 2], [0])
    assert memory.tolist() == [[False, True, False, False], [False, True, True, False]]
    values[3] = 8
    assert np.array_equal(memory, curve.mistakes(values, [0, 1, 2], [0]))
    assert curve.design(memory, [3, 2, 1], 2) == [1, 3]
    assert curve.design(memory[:0], [3, 2, 1], 2) == [3, 2]


def test_adaptive_baseline_and_exact_identification() -> None:
    values = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    assert curve.identify(values, 2, [0], [1]) == 0
    assert curve.identify(values, 2, [0], [1, 2]) == 2
    assert curve.identify(values, 2, [0], [1, 2], active=True) == 2


def test_locked_curve_keeps_common_budget_and_targets(space) -> None:
    result = curve.evaluate(space, 0)
    assert set(result["strategies"]) == {"0", "8", "32", "128", "shuffled", "active"}
    for row in result["strategies"].values():
        assert len(row["correct"]) == 120
        assert len(row["probes"]) == 120
        assert all(len(p) == len(set(p)) == 6 for p in row["probes"])
    assert result == curve.evaluate(space, 0)


def test_fresh_replication_and_strong_no_history_design(space) -> None:
    first = {j for b in range(16) for j in curve.partition(space, b)[1]}
    fresh = [j for b in range(16, 32) for j in curve.partition(space, b)[1]]
    assert len(set(fresh)) == 1920 and first.isdisjoint(fresh)
    # Point 1 is redundant with 0, point 2 creates two additional signatures.
    values = np.array([[0, 0, 1], [0, 0, 2], [1, 1, 1], [1, 1, 2]])
    assert curve.diverse(values, [0], [1, 2], 1) == [2]
    result = curve.evaluate(space, 16)
    arms = result["strategies"]
    assert set(arms) == {"0", "8", "32", "128", "shuffled", "active", "diverse", "active_memory"}
    assert len(set(map(tuple, arms["diverse"]["probes"]))) == 1
    assert all(
        p[:3] == arms["0"]["probes"][0][:3] and len(set(p)) == 6
        for arm in arms.values()
        for p in arm["probes"]
    )


def test_memory_breaks_active_ties_only() -> None:
    values = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    trace = []
    curve.identify(values, 2, [0], [2], active=True, trace=trace, preference=[2, 1])
    assert trace == [2]
