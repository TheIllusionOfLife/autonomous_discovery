"""Learn how many measurements remain from earlier simulated experiments."""

from itertools import product
from statistics import mean

import pytest

from autonomous_discovery import measurement_cost as mc


def mask(*ids: int) -> int:
    return sum(1 << i for i in ids)


def test_balanced_split_can_leave_two_hard_subproblems() -> None:
    probes = (15, mask(0, 1, 2, 4), mask(0, 4), mask(3, 5), mask(1, 6))
    board = mc.Board(8, probes)
    assert board.depths("balance") == [3, 4, 4, 2, 2, 3, 4, 4]
    assert mean(board.depths("two_step")) == 3
    assert mean(board.depths("learned", {})) == 3
    assert mean(board.depths("rollout")) == 3
    assert board.optimal() == 3
    assert mc.lower(8) == 24
    assert mc.lower(5) == 12
    with pytest.raises(ValueError):
        mc.Board(3, (1, 1, 6))


def test_random_excludes_constant_tests_and_weights_distinct_columns() -> None:
    board = mc.Board(4, (0, 3, 1, 14, 4))
    # One balanced question or three singleton splits, then inevitable 1+2 splits.
    assert board.random_cost() == (2 + 3 * 2.25) / 4
    assert board.optimal() == 2
    assert sorted(board.depths("balance")) == [2] * 4


def test_training_uses_mean_residual_with_one_zero_pseudocount() -> None:
    a, b = (6, 2, 5), (6, 1, 6)
    rows = [(a, 1), (b, 0), (a, 2)]
    assert mc.fit(rows) == {a: 1.0, b: 0.0}
    assert mc.fit([]) == {}
    board = mc.Board(8, tuple(1 << i for i in range(8)))
    assert mean(board.depths("balance")) == 35 / 8
    assert ((7, 1, 7), 27 - (7 + mc.lower(6))) in board.experience()
    scrambled = mc.shuffle_labels([*rows, ((7, 1, 7), 42)], 22)
    assert [x for x, _ in scrambled] == [a, b, a, (7, 1, 7)]
    assert sorted(y for _, y in scrambled[:3]) == [0, 1, 2]
    assert scrambled[-1][1] == 42


def test_generated_boards_and_held_out_report_are_reproducible() -> None:
    for domain in mc.DOMAINS:
        board = mc.panel(domain, 123)
        assert board.probes == mc.panel(domain, 123).probes
        assert board.probes != mc.panel(domain, 124).probes
        costs = [mean(board.depths(p)) for p in ("balance", "two_step", "rollout")]
        assert 4 <= board.optimal() <= min(costs) <= board.random_cost()
    result = mc.run(blocks=2, per_domain=2, sizes=(1, 2))
    assert result == mc.run(blocks=2, per_domain=2, sizes=(1, 2))
    assert len(result["panels"]) == 4 * len(mc.DOMAINS)
    assert len({p["seed"] for p in result["panels"]}) == len(result["panels"])
    assert not {p["seed"] for p in result["panels"]}.intersection(
        s for block in result["training"] for s in block["seeds"]
    )
    for domain, arm in product(mc.DOMAINS, ("learned_1", "learned_2", "shuffled")):
        stats = result["summary"][domain][arm]
        assert stats["wins"] + stats["ties"] + stats["losses"] == 4
        assert len(stats["block_deltas"]) == 2
        assert stats["mean"] >= result["summary"][domain]["optimal"]["mean"]


def test_sparse_experiment_uses_fresh_panels_and_matched_dense_control() -> None:
    dense = mc.run(blocks=1, per_domain=1, sizes=(1, 8))
    sparse = mc.run(blocks=1, per_domain=1, sizes=(1, 8), sparse=True)
    assert sparse["training"][0]["positive"] > 0
    assert set(dense["training"][0]["seeds"]).isdisjoint(sparse["training"][0]["seeds"])
    for a, b in zip(dense["panels"], sparse["panels"], strict=True):
        assert a["seed"] != b["seed"]
        assert "dense" in b["costs"]
        board = mc.panel(b["domain"], b["seed"], sparse=True)
        if b["domain"] != "rectangles":
            assert sum(p.bit_count() for p in board.probes) < 16 * 18 // 4
        for name, depths in b["depths"].items():
            assert len(depths) == 16
            assert b["costs"][name] == mean(depths) >= b["costs"]["optimal"]
    rows = [
        e
        for seed in sparse["training"][0]["seeds"]
        for e in mc.panel("threshold", seed).experience()
    ]
    assert sparse["panels"][0]["depths"]["dense"] == mc.panel(
        "threshold", sparse["panels"][0]["seed"], sparse=True
    ).depths("learned", mc.fit(rows))


def test_three_tests_exhaustive_bound_and_balanced_exact_values() -> None:
    for probes in [(1, 2, 4), (3, 5, 6), (3, 1, 4)]:
        board = mc.Board(4, probes)
        assert board.optimal() == (2.25 if probes == (1, 2, 4) else 2)
        assert board.optimal() <= board.random_cost()
        assert board.depths("learned", {}) == board.depths("two_step")


def test_history_tiebreak_does_not_override_a_strict_two_step_preference() -> None:
    board = mc.Board(8, (15, 51, 85, 1))
    model = {board.feature(15): 100, board.feature(240): 100}
    assert mean(board.depths("learned", model)) > 3
    assert mean(board.depths("tie", model)) == 3
    assert mean(board.depths("covered", model)) == 3
    with pytest.raises(ValueError):
        board.depths("tie")


def test_guarded_comparison_is_on_a_third_cohort() -> None:
    follow = mc.run(blocks=1, per_domain=1, sizes=(1,), sparse=True, guarded=True)
    assert follow["training"][0]["seeds"][0] >= 93000000
    for p in follow["panels"]:
        assert p["seed"] >= 95000000
        for arm in ("tie", "covered", "shuffled_tie"):
            assert p["costs"][arm] >= p["costs"]["optimal"]
    with pytest.raises(ValueError):
        mc.run(blocks=1, per_domain=1, sizes=(1,), guarded=True)
