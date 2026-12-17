"""Train a switching rule on the benefit of a single counterfactual action."""

from itertools import product
from statistics import mean

import numpy as np
import pytest

from autonomous_discovery import experience_gate as eg
from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm


def test_stump_minimizes_measurements_not_error_count_and_keeps_ties_intact() -> None:
    rows = [((0, 1), -2), ((1, 1), -2), ((2, 1), 9), ((3, 1), -6)]
    gate = eg.fit(rows)
    assert [gate.accept(x) for x, _ in rows] == [True, True, True, False]
    assert eg.fit([]) == eg.NEVER
    assert eg.fit([((0,), 5), ((0,), -5)]) == eg.NEVER
    assert eg.fit([((0,), 3), ((1,), 1)]) == eg.ALWAYS
    xs = [(0, 1), (0, 2), (1, 2), (1, 3)]
    for ys in product((-2, 0, 1), repeat=4):
        data = list(zip(xs, ys, strict=True))
        learned = eg.fit(data)
        exhaustive = [0, sum(ys)]
        for i in (0, 1):
            for t in {x[i] for x in xs}:
                for side in (False, True):
                    exhaustive.append(sum(y for x, y in data if (x[i] <= t) == side))
        assert sum(y for x, y in data if learned.accept(x)) == max(exhaustive)


def test_gain_counts_all_remaining_candidates_after_one_switch() -> None:
    board = mc.Board(8, (15, 23, 17, 40, 66))
    # A zero score would favor the bound. Force the first balanced question.
    weights = np.zeros(8)
    weights[0] = -1
    lab = eg.Trial(board, weights)
    rows = lab.examples()
    assert rows and rows[0][1] < 0
    decision = lab.decision(board.root)
    assert decision.base != decision.rank
    assert rows[0][1] == sum(board.depths("two_step")) - (
        8 + sum(lab.baseline(c) for c in decision.rank)
    )


def test_switches_reproduce_existing_policies_without_oracle_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = mc.panel("switches", 438, sparse=True)
    weights = pm.rank(pm.history(mc.panel("threshold", 601, sparse=True)))
    engine = pm.Decisions(board)
    lab = eg.Trial(board, weights)
    monkeypatch.setattr(board, "optimal", lambda: pytest.fail("consulted optimal"))
    monkeypatch.setattr(board, "greedy", lambda _: pytest.fail("consulted teacher"))
    monkeypatch.setattr(lab, "baseline", lambda _: pytest.fail("consulted training label"))
    for gate, expected in (
        (eg.NEVER, board.depths("two_step")),
        (eg.ALWAYS, engine.play(weights)[0]),
    ):
        assert lab.play(gate)["depths"] == expected
    assert lab.play(eg.NEVER)["switches"] == 0


def test_new_cohorts_separate_rank_fit_gate_fit_and_frozen_evaluation() -> None:
    used = set()
    for cohort in (7, 8):
        result = eg.run(cohort, blocks=2, per_domain=1, sizes=(1, 4))
        assert result == eg.run(cohort, blocks=2, per_domain=1, sizes=(1, 4))
        assert len(result["panels"]) == 6
        for b in result["training"]:
            for key in ("rank_seeds", "gate_seeds"):
                assert len(set(b[key])) == 4
                assert used.isdisjoint(b[key])
                used.update(b[key])
        for row in result["panels"]:
            assert row["seed"] not in used
            used.add(row["seed"])
            costs = row["costs"]
            for arm in ("gate_1", "gate_4", "shuffled", "two_step", "rank", "equal_gap"):
                assert costs["oracle"] <= costs[arm] == mean(row["plays"][arm]["depths"])
            assert costs["optimal"] <= min(costs.values())
        stats = result["summary"]["all"]["gate_4"]
        assert stats["wins"] + stats["ties"] + stats["losses"] == 6
        assert len(stats["block_deltas"]) == 2


def test_scale_only_changes_gate_history_and_checks_distilled_rules() -> None:
    normal = eg.run(3, blocks=1, per_domain=1)
    extended = eg.run(3, blocks=1, per_domain=1, scale=True)
    a, b = normal["training"][0], extended["training"][0]
    assert a["rank_seeds"] == b["rank_seeds"]
    assert a["weights"] == b["weights"]
    assert a["gate_seeds"] == b["gate_seeds"][:64]
    assert len(b["gate_seeds"]) == 512
    assert b["gates"]["gate_64"] == a["gates"]["gate_64"]
    for row, old in zip(extended["panels"], normal["panels"], strict=True):
        assert row["seed"] == old["seed"]
        assert row["plays"]["gate_64"] == old["plays"]["gate_64"]
        assert row["costs"]["oracle"] <= row["costs"]["gate_512"]
        assert row["plays"]["balance_gate"]["strict"] >= 0
        assert "ideal_gate" in row["costs"]
    assert b["gates"]["balance_gate"] == dict(
        column=eg.FEATURES.index("square_gap"), cutoff=0, left=True
    )
    with pytest.raises(ValueError):
        eg.run(0, blocks=1, per_domain=1, scale=True)
