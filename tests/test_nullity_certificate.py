"""Certificate construction cannot consult the stencil or issue a new probe."""

import pytest

from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, nullity, value


def test_order_uses_cleared_multiples_and_ancestors() -> None:
    terms = ((3, 2), (6, 2), (12, 2), (15, 4), (30, 4))
    qs = discover(15, lambda n: value(terms, n)).probes
    answers = {n: value(terms, n) for n in qs}
    order = certify(15, terms, answers)
    assert set(order) == {3, 6, 12, 15, 30}
    assert order.index(3) < order.index(15) < order.index(30)
    with pytest.raises(ValueError, match="disagree"):
        certify(15, terms, {**answers, 15: 5})


def test_independent_failures_of_the_three_uniqueness_conditions() -> None:
    # With just y(3)=2, a term of weight 2 at 1 is another explanation.
    with pytest.raises(ValueError, match="elimination"):
        certify(2, ((3, 2),), {3: 2})
    # y(2) distinguishes x+1 and its square.
    with pytest.raises(ValueError, match="double"):
        certify(2, ((1, 1),), {1: 1, 3: 1})
    # y(7) is needed to exclude a cubic order-seven component.
    with pytest.raises(ValueError, match="degree"):
        certify(3, (), {3: 0})
    assert certify(2, ((3, 2),), {1: 0, 3: 2}) == (3,)
    assert certify(3, (), {3: 0, 7: 0}) == ()


@pytest.mark.parametrize(
    "terms,answers",
    [
        (((1, 1), (1, 1)), {1: 2}),
        (((0, 1),), {1: 0}),
        (((1, 0),), {1: 0}),
        (((1, 3),), {1: 3}),
        ((), {3: 0, 4: 0}),
        (((1, 1),), {2: 1, 3: 1}),
    ],
)
def test_reject_malformed_transcripts(terms, answers) -> None:
    with pytest.raises(ValueError):
        certify(2, terms, answers)


def test_original_search_also_produces_sufficient_transcripts() -> None:
    for f in range(1, 1024, 2):
        result = discover(9, lambda n: nullity(f, n))
        answers = {n: nullity(f, n) for n in result.probes}
        assert len(certify(9, result.terms, answers)) == len(result.terms)
