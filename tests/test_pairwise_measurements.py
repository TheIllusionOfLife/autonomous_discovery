"""Compare ranking within decisions to predicting the cost of each choice."""

from statistics import mean

import numpy as np
import pytest

from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm


def test_training_pairs_stay_within_decisions_and_ignore_equal_labels() -> None:
    x = np.array([[0, 1], [1, 0], [2, 0]], dtype=float)
    states = [(x, np.array([9, 9, 8])), (x, np.array([12, 12, 12]))]
    np.testing.assert_array_equal(pm.preferences(states), [[-2, 1], [-1, 0]])
    assert (pm.preferences(states) @ pm.rank(states) > 0).all()
    np.testing.assert_array_equal(pm.rank(states[1:]), np.zeros(2))
    # Only ordinal information enters the ranker.
    np.testing.assert_allclose(pm.rank([(x, np.array([30, 30, 1]))]), pm.rank(states))
    assert np.argmin(x @ pm.regress(states)) == 2


def test_training_labels_and_features_do_not_depend_on_secret_or_duplicate_probes() -> None:
    board = mc.Board(8, (15, 23, 17, 40, 66))
    x, y = pm.history(board)[0]
    assert y[0] == 18
    assert y[1] == 16
    assert min(y) + 8 == 8 * board.optimal()
    duplicate = mc.Board(8, board.probes + (15, 240, 0))
    other_x, other_y = pm.history(duplicate)[0]
    np.testing.assert_array_equal(x, other_x)
    np.testing.assert_array_equal(y, other_y)


def test_policy_only_needs_prediction_table_at_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    board = mc.panel("switches", 331, sparse=True)
    model = pm.rank(pm.history(mc.panel("threshold", 332, sparse=True)))
    expected = board.depths("two_step")
    monkeypatch.setattr(board, "greedy", lambda _: pytest.fail("consulted teacher"))
    monkeypatch.setattr(board, "optimal", lambda: pytest.fail("consulted oracle"))
    engine = pm.Decisions(board)
    assert engine.play(np.zeros_like(model))[0] == expected
    depths, first = engine.play(model, ties_only=True)
    assert sum(2**-d for d in depths) == 1

    def bound(p: pm.Split) -> float:
        return sum(board.estimate(c, {}) for c in p)

    assert bound(first) == min(map(bound, board.splits(board.root)))


def test_scores_match_independent_reference_and_retain_pairs() -> None:
    board = mc.panel("rectangles", 341, sparse=True)
    weights = pm.rank(pm.history(mc.panel("threshold", 342, sparse=True)))
    record = pm.evaluate(board, {"rank": weights}, {})
    assert record["costs"]["two_step"] == mean(board.depths("two_step"))
    assert record["costs"]["previous"] == record["costs"]["two_step"]
    assert record["costs"]["rollout"] == mean(board.depths("rollout"))
    assert record["regret"]["rollout"] == 0
    assert record["costs"]["optimal"] == board.optimal()
    for name, depths in record["depths"].items():
        assert record["costs"][name] == mean(depths) >= board.optimal()
        assert record["regret"][name] >= 0


def test_frozen_paired_cohorts_and_summary() -> None:
    pilot = pm.run(7, blocks=2, per_domain=1, sizes=(1, 2))
    assert pilot == pm.run(7, blocks=2, per_domain=1, sizes=(1, 2))
    used = set()
    for report in [pilot, pm.run(8, blocks=2, per_domain=1, sizes=(1, 2))]:
        assert len(report["panels"]) == 6
        for panel in report["panels"]:
            assert panel["seed"] not in used
            used.add(panel["seed"])
        for block in report["training"]:
            assert used.isdisjoint(block["seeds"])
            used.update(block["seeds"])
            assert len(block["seeds"]) == 2
        for arm in ("rank_1", "rank_2", "regress_2", "tie_2", "shuffled", "previous"):
            row = report["summary"]["all"][arm]
            assert row["wins"] + row["ties"] + row["losses"] == 6
            assert len(row["block_deltas"]) == 2
            assert row["first_rate"] == mean(p["regret"][arm] == 0 for p in report["panels"])


def test_new_holdout_compares_histories_with_fixed_split_rule_and_shuffled_labels() -> None:
    r = pm.run(2, blocks=1, per_domain=1, sizes=(1, 3), controls=True)
    trained = r["training"][0]["weights"]
    assert trained["tie_1"] == trained["rank_1"]
    assert trained["tie_3"] == trained["rank_3"]
    assert trained["tie_shuffled"] == trained["shuffled"]
    assert trained["tie_regress"] == trained["regress_3"]
    for row in r["panels"]:
        board = mc.panel(row["domain"], row["seed"], sparse=True)

        def key(pair: pm.Split) -> tuple[float, int]:
            # Resolve ties by summing smaller-side counts of distinct next splits.
            return sum(board.estimate(c, {}) for c in pair), -sum(
                min(a.bit_count(), b.bit_count())
                for child in pair
                for a, b in set(board.splits(child))
            )

        choices = board.splits(board.root)
        assert row["first"]["tie_fixed"] == min(choices, key=key)
        for arm in ("tie_1", "tie_3", "tie_shuffled", "tie_fixed", "tie_regress"):
            assert key(row["first"][arm])[0] == min(map(key, choices))[0]
    with pytest.raises(ValueError):
        pm.run(0, blocks=1, per_domain=1, controls=True)
