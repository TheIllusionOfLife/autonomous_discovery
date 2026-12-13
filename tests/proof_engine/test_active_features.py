"""Blind queries, finite-field aliases and transfer to a different matrix."""

from itertools import product

import pytest

from autonomous_discovery.proof_engine.active_features import (
    Probe,
    candidates,
    choose,
    design,
    fit,
    generated_design,
    plan,
    query,
    run,
    transfer,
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
    law = transfer(DIFF)
    assert law.lean() in {"(1 + b)", "(b + 1)"}
    for factors in [(FIXED,) * 3, (MOVING,) * 3, (FIXED, MOVING)]:
        probe = Probe(7, factors)
        assert probe.predict(DIFF, law) == query(probe, lifted=True)
    assert query(Probe(3, (MOVING,) * 3), lifted=True) == 4
    with pytest.raises(ValueError, match="Conflicting"):
        transfer((1, 0))


def test_minimax_design_preserves_indistinguishable_forms() -> None:
    models = fit(candidates(30))
    small = design((2, 3, 5))
    result = plan(models, small)
    assert result.depth >= len(result.path.steps)
    assert set(result.path.remaining) == set(run(models, small).remaining)
    assert result.classes < len(models)
    full = plan(models, design())
    assert full.classes == 22
    assert full.path.remaining == [DIFF]
    assert len(full.path.steps) <= full.depth <= 11
    assert plan(dict(reversed(models.items())), design()) == full
    assert plan(models, []).depth == 0
    with pytest.raises(ValueError):
        plan({}, design())


def test_minimax_matches_exhaustive_binary_tree() -> None:
    models = fit(candidates(10))
    probes = design((3, 5, 7))
    signatures = {tuple(q.predict(f, expr) for q in probes) for f, expr in models.items()}

    def depth(group: set[tuple[int, ...]]) -> int:
        if len(group) <= 1:
            return 0
        return 1 + min(
            max(depth({r for r in group if r[i] == y}) for y in answers)
            for i in range(len(probes))
            if len(answers := {r[i] for r in group}) > 1
        )

    assert plan(models, probes).depth == depth(signatures)


def test_evaluation_uses_unseen_primes_and_detects_wrong_feature() -> None:
    from autonomous_discovery.active_experiment import evaluate

    rank = fit(candidates(2))[DIFF]
    scores = evaluate(DIFF, rank, transfer(DIFF), [(37, 1, 2, 1), (3, 2, 3, 1)])
    assert sum(row["tested"] for row in scores) == 37**2 + 9**3
    assert all(row["rank_errors"] == row["lift_errors"] == 0 for row in scores)
    bad = evaluate((29, 1), rank, transfer(DIFF), [(37, 1, 2, 1)])
    assert bad[0]["rank_errors"] == 36**2
    assert bad[0]["lift_errors"] == 37**2 - 1


def test_generate_experiment_outside_entire_original_panel() -> None:
    from math import prod

    original = design()
    alias = (prod({q.p for q in original}) - 1, 1)
    models = fit([DIFF, alias])
    assert plan(models, original).classes == 1
    expanded = generated_design(models)
    challenge = plan(models, expanded)
    assert challenge.depth == 1
    assert challenge.path.remaining == [DIFF]
    assert challenge.path.steps[0].probe.p == 37
    # A vanishing common scale requires a moving factor and a divisor of the scale.
    scaled = fit([DIFF, (41, -41)])
    result = plan(scaled, generated_design(scaled))
    assert result.path.steps[0].probe.p == 41
    assert result.path.remaining == [DIFF]


def test_characteristic_panel_recovers_all_response_classes() -> None:
    models = fit(candidates(30))
    proposed = generated_design(models)
    assert {q.p for q in proposed} == {2, 3, 5, 7, 11, 13, 17}
    assert plan(models, proposed) == plan(models, design())
    assert not generated_design({})


def test_informative_baseline_skips_only_unanimous_votes() -> None:
    from random import Random

    models = fit(candidates(30))
    probes = design()
    for order in (probes, Random(42).sample(probes, len(probes))):
        full = run(models, order, active=False)
        reduced = run(models, order, active=False, skip_unanimous=True)
        expected = [step for step in full.steps if step.eliminated]
        assert reduced.steps == expected
        assert reduced.remaining == full.remaining
        assert len(reduced.steps) < len(full.steps)
