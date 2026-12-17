"""Test the frozen expression directly as a policy, without a trained gate."""

from statistics import mean

import pytest

from autonomous_discovery import feature_search as fs
from autonomous_discovery import feature_transfer as ft
from autonomous_discovery import measurement_cost as mc


def test_larger_board_preserves_first_sixteen_patterns() -> None:
    for d in mc.DOMAINS:
        old = mc.panel(d, 141, sparse=True)
        large = mc.panel(d, 141, sparse=True, size=32)
        assert large.size == 32
        assert tuple(p & old.root for p in large.probes) == old.probes
    with pytest.raises(mc.InsufficientPatternsError):
        mc.panel("rectangles", 51, size=4097)


def test_frozen_product_is_exactly_the_most_frequent_generated_expression() -> None:
    board = mc.panel("switches", 713, sparse=True)
    index = fs.names().index("product_branch(max_probe(product(outcome)))")
    for state in (board.root, *board.splits(board.root)[0]):
        for pair in board.splits(state):
            a, b = (ft.capacity(board, child) for child in pair)
            assert a * b == fs.describe(board, pair)[index]
    assert ft.capacity(board, 1) == 0


def test_policies_score_all_candidates_without_teacher_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = mc.panel("threshold", 921, sparse=True)
    floor = board.optimal()
    monkeypatch.setattr(board, "greedy", lambda _: pytest.fail("consulted teacher"))
    monkeypatch.setattr(board, "optimal", lambda: pytest.fail("consulted oracle"))
    for policy in ("direct", "tie_product", "tie_sum"):
        depths = ft.play(board, policy)
        assert len(depths) == 16
        assert mean(depths) >= floor
        assert sum(2**-d for d in depths) == 1


def test_transfer_is_reproducible_and_reports_missing_pairs() -> None:
    report = ft.run(blocks=2, per_domain=2)
    assert report == ft.run(blocks=2, per_domain=2)
    assert len(report["panels"]) + len(report["excluded"]) == 12
    for p in report["panels"]:
        assert p["seed"] >= 410_000_000
        for size in ("16", "32"):
            for policy, values in p[size]["depths"].items():
                assert len(values) == int(size)
                assert p[size]["costs"][policy] == mean(values)


def test_frozen_gate_uses_generated_expression_even_when_rank_input_grows() -> None:
    from autonomous_discovery import pairwise_measurements as pm

    for size in (16, 32):
        board = mc.panel("switches", 875, sparse=True, size=size)
        weights = pm.rank(pm.history(mc.panel("threshold", 870, sparse=True, size=size)))
        trial = fs.SearchTrial(board, weights)
        gate = ft.frozen_gate()
        conflicts = 0
        for state in [board.root, *(c for pair in board.splits(board.root) for c in pair)]:
            if state.bit_count() == 1:
                continue
            decision = trial.decision(state)
            if decision.base == decision.rank:
                continue
            conflicts += 1

            def score(pair: ft.Split) -> int:
                return ft.capacity(board, pair[0]) * ft.capacity(board, pair[1])

            gap = score(decision.rank) - score(decision.base)
            assert decision.features[gate.column] == gap
            assert gate.accept(decision.features) == (gap > -2)
        assert conflicts > 0


def test_gate_reuses_paired_evaluation_but_trains_only_on_separate_seeds() -> None:
    original = ft.run(blocks=1, per_domain=1)
    with_gate = ft.run(blocks=1, per_domain=1, with_gate=True)
    for p, q in zip(original["panels"], with_gate["panels"], strict=True):
        assert p["seed"] == q["seed"]
        for size in ("16", "32"):
            assert p[size]["costs"].items() <= q[size]["costs"].items()
            assert len(q[size]["depths"]["frozen"]) == int(size)
            assert q[size]["costs"]["frozen"] == mean(q[size]["depths"]["frozen"])
    seeds = with_gate["training"][0]["seeds"]
    assert len(set(seeds)) == 64 and min(seeds) >= 510_000_000
