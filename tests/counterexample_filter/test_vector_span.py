"""Independent span closure and adversarial examples for vector factors."""

from itertools import product

import pytest

from autonomous_discovery.counterexample_filter.vector_span import (
    Hypothesis,
    discover,
    examples,
    measure,
    parse_proposal,
    statistics,
)


def closure(p, vectors):
    points = {tuple(0 for _ in vectors[0])}
    for v in vectors:
        points = {
            tuple((x + c * y) % p for x, y in zip(point, v, strict=True))
            for point in points
            for c in range(p)
        }
    return points


def test_binary_plane_matches_explicit_closure() -> None:
    rows = list(examples(2, 2, 2))
    assert len(rows) == 225
    for row in rows:
        left, right = row.factors
        direct = closure(2, [x + y for x, y in product(left, right)])
        assert row.equal == (len(direct) == len(closure(2, left)) * len(closure(2, right)))


def test_old_features_cannot_distinguish_these_sets() -> None:
    line = ((1, 0), (1, 1), (1, 2))
    triangle = ((1, 0), (1, 1), (2, 0))
    assert not measure(3, (line, line)).equal
    assert measure(3, (line, triangle)).equal
    for key in ("size", "nonzero", "rank"):
        assert statistics(3, line)[key] == statistics(3, triangle)[key]


def test_refinement_rejects_the_scalar_rule_and_transfers() -> None:
    initial = Hypothesis("fixed", "eq", "one", 1)
    result = discover(list(examples(3, 2, 2, max_size=3)), initial)
    assert result.trace[0].counterexample is not None
    assert result.trace[-1].counterexample is None
    assert result.winner is not None
    assert all(result.winner.predict(r) == r.equal for r in examples(2, 2, 3))


def test_proposal_cannot_supply_executable_code_or_invalid_thresholds() -> None:
    data = {"left": "rank", "op": "gt", "right": "size", "limit": 1}
    assert parse_proposal(data) == Hypothesis("rank", "gt", "size", 1)
    for invalid in ({"left": "exec()"}, {"limit": True}, {"limit": -1}, {"extra": 0}):
        with pytest.raises(ValueError):
            parse_proposal(data | invalid)


@pytest.mark.parametrize(
    "p, factors",
    [
        (4, (((1,),),)),
        (2, ()),
        (2, ((),)),
        (2, (((1,), (1,)),)),
        (2, (((1,), (1, 0)),)),
        (3, (((3,),),)),
    ],
)
def test_invalid_cases(p, factors) -> None:
    with pytest.raises(ValueError):
        measure(p, factors)


def test_refinement_fails_closed_on_unknown_or_contradictory_data() -> None:
    from dataclasses import replace

    row = measure(2, (((1,),), ((1,),)))
    initial = Hypothesis("fixed", "eq", "one", 1)
    with pytest.raises(ValueError):
        discover([], initial)
    assert discover([row, replace(row, deficit=0)], initial).winner is None


def test_proposal_feedback_contains_only_rejected_trials() -> None:
    from autonomous_discovery.vector_experiment import INITIAL, feedback

    result = discover(list(examples(3, 2, 2, max_size=3)), INITIAL)
    assert result.winner is not None
    prompt = feedback(result.trace[:1])
    assert "fixed" in prompt and "false" in prompt
    assert "difference_rank" in prompt
    assert str(result.winner) not in prompt
    with pytest.raises(ValueError):
        feedback(result.trace)


def test_held_out_scoring_distinguishes_baseline_from_repair() -> None:
    from autonomous_discovery.vector_experiment import INITIAL, score

    rows = list(examples(3, 2, 2, max_size=3))
    winner = discover(rows, INITIAL).winner
    assert winner
    results = score(examples(2, 2, 3), {"prior": INITIAL, "found": winner})
    assert results["total"] == 3375
    assert results["errors"]["prior"] > 0
    assert results["errors"]["found"] == 0


def test_hybrid_resumes_after_duplicate_rejected_proposals() -> None:
    from autonomous_discovery.vector_experiment import INITIAL

    training = list(examples(3, 2, 2, max_size=3))
    proposal = Hypothesis("rank", "eq", "size", 1)
    run = discover(training, INITIAL, proposals=[proposal, proposal])
    assert run.winner
    assert sum(t.rule == proposal for t in run.trace) == 1
    for i, trial in enumerate(run.trace):
        for old in run.trace[:i]:
            witness = old.counterexample
            assert witness and trial.rule.predict(witness) == witness.equal


def test_extrapolate_deficit_to_four_factors() -> None:
    from autonomous_discovery.vector_experiment import INITIAL

    training = list(examples(3, 2, 2, max_size=3))
    winner = discover(training, INITIAL).winner
    assert winner
    fixed = ((1, 0), (0, 1))
    row = measure(2, (fixed,) * 4)
    assert row.deficit == 3
    assert winner.predict_deficit(row) == row.deficit
    for other in examples(2, 1, 4):
        assert winner.predict_deficit(other) == other.deficit


def test_replay_rejects_empty_and_untrusted_trace_before_model_access(tmp_path) -> None:
    import json

    from autonomous_discovery.vector_experiment import read_replay

    path = tmp_path / "results.json"
    for model in ({}, {"name": "a", "trace": []}, {"name": "b", "trace": [{}]}):
        path.write_text(json.dumps({"model": model}))
        with pytest.raises(ValueError):
            read_replay(path)


def test_report_names_are_distinct_and_content_addressed(tmp_path) -> None:
    from autonomous_discovery.vector_experiment import save_report

    a = save_report(tmp_path, {"run": 1})
    b = save_report(tmp_path, {"run": 2})
    assert a != b
    assert a.read_text() != b.read_text()
    assert a == save_report(tmp_path, {"run": 1})
