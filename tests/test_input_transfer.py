"""History may reveal which four measurements distinguish signed rules."""

import pytest

from autonomous_discovery import independent_tests as rules
from autonomous_discovery import input_transfer as transfer


def test_folds_keep_sign_reversals_and_renamings_together() -> None:
    left, right = transfer.folds()
    assert len(left) == len(right) == 8
    assert set(left).isdisjoint(right)
    assert set(left + right) == {c.goal for c in rules.tasks()}
    assert all(tuple(-x for x in row) in left for row in left)


def test_rank_uses_known_rules_only_and_retains_ties() -> None:
    a, b, c = (1, 1, 1, 1), (-1, 1, 1, 1), (1, -1, 1, 1)
    inputs = {a: ((1, 0, 0, 0),), b: ((0, 1, 0, 0),), c: ()}
    assert transfer.winners((a,), inputs) == [a]
    assert transfer.winners((a, b), inputs) == [a]
    assert transfer.winners((a, b, c), inputs) == [a, b]
    assert not transfer.identifies(a, inputs[a])
    assert transfer.identifies(a, ((1, 1, 1, 1),))
    assert not transfer.identifies(b, ((1, 1, 1, 1),))


def test_curve_averages_all_subsets_and_honors_missing_measurements() -> None:
    a, b = (1, 1, 1, 1), (-1, 1, 1, 1)
    assert transfer.curve({a: ((1, 1, 1, 1),), b: ()}, [a]) == {"1": 0.5, "2": 1.0}
    records = [
        dict(tests=["1 0 0 0 = 90", "0 1 0 0 = 9", "0 0 1 0 = 1", "0 0 0 1 = -1"])
        for _ in rules.tasks()
    ]
    report = transfer.run(records)
    assert report["mean"] == dict.fromkeys(("1", "2", "4", "8"), 1)
    for row in records:
        row["tests"][-1] = "bad"
    assert transfer.run(records)["mean"] == dict.fromkeys(("1", "2", "4", "8"), 0)
    with pytest.raises(ValueError):
        transfer.run(records[:-1])


def test_random_measurement_baseline_matches_complete_small_enumeration() -> None:
    from itertools import product
    from statistics import mean

    points = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 1, 1))
    expected = mean(
        transfer.identifies(r, s) for r in transfer.RULES for s in product(points, repeat=4)
    )
    assert transfer.uniform_rate(points) == expected
    assert transfer.uniform_rate(points[:4]) == 24 / 256
