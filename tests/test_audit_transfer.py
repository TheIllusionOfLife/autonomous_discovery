"""Can a two-probe audit learned on old errors detect unseen failures?"""

from math import comb

from autonomous_discovery.audit_transfer import (
    Failure,
    audit_pair,
    complement,
    detection,
    train,
)
from autonomous_discovery.blind_trial import Case, draw, predict


def test_complete_complement_excludes_old_systems_and_old_permutation_types() -> None:
    original = draw(41)
    remaining = complement(original)
    assert len(set(remaining)) == len(remaining) == 204 + 28 + 28 + 256
    assert set(original).isdisjoint(remaining)
    for case in remaining:
        if case.family == "ring":
            assert case.system[-1] <= 9


def test_pair_coverage_is_exact_and_uses_no_hidden_labels() -> None:
    # Greedy picks 1 first but misses one error. A global pair covers all six.
    errors = [
        Failure((), frozenset(w))
        for w in [(1, 2), (1, 2), (1, 3), (1, 3), (2,), (3,)]
    ]
    assert audit_pair(errors, (), (1, 2, 3, 4)) == (2, 3)
    assert audit_pair(errors, (), (1, 3, 4)) == (1, 3)
    assert audit_pair(errors, ((7, 1),), (1, 2, 3, 4)) == (2, 3)


def test_matched_proposals_break_a_global_preference() -> None:
    proposal = ((1, 2),)
    errors = [Failure((), frozenset([i])) for i in (1, 2, 1, 2)]
    errors.append(Failure(proposal, frozenset([3])))
    assert 3 in audit_pair(errors, proposal, (1, 2, 3))


def test_same_pool_random_pair_control_and_invisible_error() -> None:
    case = Case("permutation", (1, 0))
    pool = (1, 2, 3, 4, 5)
    check = detection(case, (), pool, (1, 2))
    assert check["caught"]
    assert check["random_probability"] == 1 - comb(3, 2) / comb(5, 2)
    assert not check["invisible"]
    small = detection(case, (), (1, 3, 5), (1, 3))
    assert small["invisible"] and not small["caught"]
    law = ((2, 2),)
    assert predict(law, 4) == 2
    assert not detection(case, law, pool, (1, 2))["caught"]


def test_train_only_with_actual_prior_falsifications() -> None:
    from autonomous_discovery.blind_trial import record
    from autonomous_discovery.proof_engine.blind_search import Library

    old = [Case("permutation", tuple(range(1, 67)) + (0,)), Case("permutation", (1, 0))]
    history = record(old, Library(3, 3, 2, 64), 10)
    assert train(history) == [Failure((), frozenset((67, 134, 201)))]
