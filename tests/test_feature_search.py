"""Generated gate signals must use counts alone and transfer to fresh boards."""

from itertools import product

import numpy as np
import pytest

from autonomous_discovery import experience_gate as eg
from autonomous_discovery import feature_search as fs
from autonomous_discovery import measurement_cost as mc
from autonomous_discovery import pairwise_measurements as pm


def test_symbolic_primitives_match_scalar_evaluation_and_respect_symmetries() -> None:
    board = mc.Board(6, (7, 9, 19, 32))
    pair = (7, 56)
    names = fs.names()
    values = fs.describe(board, pair)
    assert len(names) == len(set(names)) == len(values)
    assert len(names) == 205
    assert np.array_equal(values, fs.describe(board, pair[::-1]))
    flipped = mc.Board(6, tuple(63 ^ q for q in reversed(board.probes)))
    assert np.array_equal(values, fs.describe(flipped, pair))
    assert values[names.index("product(branch)")] == 9
    for op, agg in product(("sum", "min", "max"), repeat=2):
        fn = {"sum": sum, "min": min, "max": max}
        rows = [
            [min((c & q).bit_count(), (c & ~q).bit_count()) for q in board.probes] for c in pair
        ]
        assert values[names.index(f"{op}_branch({agg}_probe(min(outcome)))")] == fn[op](
            fn[agg](row) for row in rows
        )
        assert values[names.index(f"{agg}_probe({op}_branch(min(outcome)))")] == fn[agg](
            fn[op](col) for col in zip(*rows, strict=True)
        )


def test_generated_gates_are_blind_to_supplied_features_and_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = mc.panel("threshold", 1142, sparse=True)
    w = pm.rank(pm.history(mc.panel("threshold", 1143, sparse=True)))
    original = eg.Trial(b, w)
    trial = fs.SearchTrial(b, w)
    n = len(eg.FEATURES)
    rows = trial.examples()
    assert [(x[:n], y) for x, y in rows] == original.examples()
    assert rows
    gate = fs.select(rows, [n, n + 1, n + 2])
    assert gate.column in (None, n, n + 1, n + 2)
    assert fs.select([((999, *x[1:]), y) for x, y in rows], [n, n + 1, n + 2]) == gate
    assert fs.select([], [n]) == eg.NEVER
    # A newly constructed trial cannot use training labels or optimal continuations.
    fresh = fs.SearchTrial(b, w)
    monkeypatch.setattr(fresh, "baseline", lambda _: pytest.fail("outcome leaked"))
    monkeypatch.setattr(b, "optimal", lambda: pytest.fail("oracle leaked"))
    assert fresh.play(gate) == trial.play(gate)


def test_identical_labels_budget_and_disjoint_blocks() -> None:
    used = set()
    for cohort in (7, 8):
        result = fs.run(cohort, blocks=2, per_domain=1, history=8)
        assert result == fs.run(cohort, blocks=2, per_domain=1, history=8)
        assert len(result["panels"]) == 6
        for b in result["training"]:
            assert len(b["random_columns"]) == len(set(b["random_columns"])) == 15
            assert len(b["rank_seeds"]) == 64
            assert len(b["gate_seeds"]) == 8
            for seed in b["rank_seeds"] + b["gate_seeds"]:
                assert seed not in used
                used.add(seed)
            raw = [
                e
                for s in b["gate_seeds"]
                for e in eg.Trial(
                    mc.panel("threshold", s, sparse=True), np.array(b["weights"])
                ).examples()
            ]
            assert eg.Gate(**b["gates"]["supplied"]) == eg.fit(raw)
            for arm in ("search", "random15", "first", "shuffled"):
                col = b["gates"][arm]["column"]
                assert col is None or col >= len(eg.FEATURES)
        for row in result["panels"]:
            assert row["seed"] not in used
            used.add(row["seed"])
            assert row["costs"]["optimal"] <= min(row["costs"].values())
            assert row["costs"]["oracle"] <= row["costs"]["search"]
        stats = result["summary"]["all"]["search"]
        assert stats["wins"] + stats["ties"] + stats["losses"] == 6
        assert len(stats["block_deltas"]) == 2
