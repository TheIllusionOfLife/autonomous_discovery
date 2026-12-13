"""Blind queries, finite-field aliases and transfer to a different matrix."""

from itertools import product

import pytest

from autonomous_discovery.proof_engine.active_features import (
    Probe,
    candidates,
    choose,
    design,
    fit,
    query,
    run,
)

FIXED = ((1,),)
MOVING = ((0,), (1,))
DIFF = (1, -1)


def test_generate_only_up_to_swap_and_global_sign() -> None:
    assert set(candidates(2)) == {(1, 0), (0, 0), (2, 0), (1, 1), DIFF}
    expected = {
        (max(abs(x), abs(y)), min(abs(x), abs(y)) * (-1 if x * y < 0 else 1))
        for x, y in product(range(-7, 8), repeat=2)
        if abs(x) + abs(y) <= 7
    }
    assert set(candidates(7)) == expected
    with pytest.raises(ValueError):
        candidates(0)


def test_fit_cannot_use_legacy_features_and_preserves_aliases() -> None:
    assert not fit(candidates(1))
    models = fit(candidates(30))
    assert {DIFF, (1, 1), (29, 1), (3, -3)} <= models.keys()
    assert all(a % 2 and b % 2 for a, b in models)
    assert len({expr.lean() for expr in models.values()}) == 1
    for p in (2, 3, 5, 7):
        probe = Probe(p, (FIXED, FIXED))
        assert query(probe) == 1
        assert probe.predict(DIFF, models[DIFF]) == 1
        assert probe.predict((29, 1), models[29, 1]) == (1 if p < 7 else 2)


def test_design_uses_predictions_only_and_handles_ambiguity() -> None:
    models = fit(candidates(2))
    binary = Probe(2, (FIXED, FIXED))
    odd = Probe(3, (FIXED, FIXED))
    assert choose(models, [binary]) is None
    assert choose(models, [binary, odd]) == odd
    result = run(models, [binary])
    assert len(result.remaining) == 2
    assert not result.steps
    with pytest.raises(ValueError):
        Probe(4, (FIXED, FIXED))


def test_every_elimination_has_a_replayable_disagreement() -> None:
    models = fit(candidates(30))
    small = run(models, design((2, 3, 5)))
    assert {DIFF, (29, 1)} <= set(small.remaining)
    full = run(models, design())
    assert full.remaining == [DIFF]
    assert len(full.steps) < len(design())
    live = dict(models)
    for step in full.steps:
        assert step.probe == choose(live, design())
        assert step.observed == query(step.probe)
        for form in step.eliminated:
            assert step.probe.predict(form, live.pop(form)) != step.observed
    assert list(live) == [DIFF]
    assert live[DIFF].evaluate(Probe(7, (MOVING,) * 4).inputs(DIFF)) == 4


def test_frozen_feature_transfers_to_augmented_rows() -> None:
    from autonomous_discovery.proof_engine.active_features import transfer

    law = transfer(DIFF)
    assert law.lean() in {"(1 + b)", "(b + 1)"}
    for factors in [(FIXED,) * 3, (MOVING,) * 3, (FIXED, MOVING)]:
        probe = Probe(7, factors)
        assert probe.predict(DIFF, law) == query(probe, lifted=True)
    assert query(Probe(3, (MOVING,) * 3), lifted=True) == 4
    with pytest.raises(ValueError, match="Conflicting"):
        transfer((1, 0))
