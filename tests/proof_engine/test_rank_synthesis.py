"""End-to-end numerical search, including a case where samples are insufficient."""

import pytest

from autonomous_discovery.counterexample_filter.vector_span import examples
from autonomous_discovery.proof_engine.rank_synthesis import (
    Sample,
    Target,
    sample,
    synthesize,
)


def test_observe_rank_with_two_obstructions() -> None:
    rows = {sample(r) for r in examples(2, 1, 2)}
    assert Sample(2, 0, 1) in rows
    assert Sample(2, 2, 2) in rows


@pytest.mark.parametrize("target", list(Target))
def test_synthesis_transfers_to_larger_products(target: Target) -> None:
    rows = sorted({sample(r) for r in examples(2, 2, 3)})
    result = synthesize(rows, target)
    assert result.rejections
    for expr, witness in result.rejections:
        assert expr.evaluate(witness) != target.value_at(witness)
        assert result.expression.evaluate(witness) == target.value_at(witness)
    for row in examples(3, 1, 4):
        observed = sample(row)
        assert result.expression.evaluate(observed) == target.value_at(observed)


def test_inconsistent_data_and_exhausted_budget_fail_closed() -> None:
    with pytest.raises(ValueError):
        synthesize([], Target.RANK)
    with pytest.raises(ValueError):
        synthesize([Sample(2, 0, 1), Sample(2, 0, 2)], Target.RANK)
    with pytest.raises(LookupError):
        synthesize([Sample(4, 2, 3)], Target.RANK, max_nodes=1)


def test_select_feature_requires_changing_characteristic() -> None:
    from itertools import chain

    from autonomous_discovery.proof_engine.rank_synthesis import select_feature

    binary = list(chain(examples(2, 2, 1), examples(2, 2, 2)))
    partial = select_feature(binary)
    assert set(partial.survivors) == {"sum_rank", "difference_rank"}
    full = select_feature(chain(binary, examples(3, 2, 2, max_size=3)))
    assert full.survivors == ["difference_rank"]
    assert full.examined > len(binary)
    for conflict in full.eliminated.values():
        assert conflict.left_rank != conflict.right_rank
    assert full.eliminated["sum_rank"].p == 3


def test_expression_parser_cannot_embed_lean_directives() -> None:
    from autonomous_discovery.proof_engine.rank_synthesis import Expression

    with pytest.raises(ValueError):
        Expression("a; sorry")
    with pytest.raises(ValueError):
        Expression("min", (Expression("a"),))
