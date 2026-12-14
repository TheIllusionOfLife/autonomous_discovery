"""Program selection uses development observations only."""

import pytest

from autonomous_discovery.blind_trial import Case
from autonomous_discovery.proof_engine.revision import BASE
from autonomous_discovery.revision_trial import (
    batch,
    feedback,
    fit_all,
    prompt,
    select,
)

SHIFT = BASE.replace("n %", "(n+1) %")
BOTH = BASE[:-1] + ", " + SHIFT[SHIFT.index("[") :]


def test_identical_decoder_and_examples_change_the_winner() -> None:
    cases = [Case("permutation", (1, 0)), Case("shifted", (1, 0))]
    data = batch(cases, 64)
    base = fit_all(BASE, data)
    assert base.counts == {"exact": 1, "rejected": 1}
    assert select([base, fit_all(SHIFT, data)]).source == BASE
    winner = select([base, fit_all(BOTH, data), fit_all("broken", data)])
    assert winner.source == BOTH and winner.counts == {"exact": 2}
    assert winner == select([winner, winner])


def test_hidden_disagreement_counted_even_if_no_training_error() -> None:
    long = Case("permutation", tuple(range(1, 67)) + (0,))
    result = fit_all(BASE, batch([long], 64))
    assert result.counts == {"wrong": 1}
    assert result.outcomes[0].witness == 67
    assert result.outcomes[0].rule == ()
    assert fit_all(BASE, batch([long], 128)).counts == {"rejected": 1}


def test_feedback_never_contains_hidden_system_and_control_gets_only_scores() -> None:
    data = batch([Case("shifted", (1, 0))], 64)
    baseline = fit_all(BASE, data)
    failures = feedback(baseline, data)
    assert failures and "shifted" not in str(failures)
    assert set(failures[0]) == {"values", "witness", "status"}
    control = prompt([baseline], [])
    treatment = prompt([baseline], failures)
    assert BASE in control and BASE in treatment
    assert "values" not in control and "values" in treatment
    assert "shifted" not in treatment


def test_reject_invalid_programs_without_rewarding_abstention() -> None:
    data = batch([Case("ring", (0, 1, 3))], 64)
    invalid = fit_all("1/0", data)
    assert invalid.error and not invalid.outcomes
    with pytest.raises(ValueError):
        select([invalid])


def test_partial_inference_log_resumes_only_matching_history(tmp_path) -> None:
    from autonomous_discovery.revision_trial import checkpoint

    path = tmp_path / "calls.jsonl"
    prior = {"prompt": "first", "arm": "scores", "seed": 1, "response": {"reply": {}}}
    assert checkpoint(path, 0, "scores", 1, "first") is None
    import json

    path.write_text(json.dumps(prior) + "\n")
    assert checkpoint(path, 0, "scores", 1, "first") == prior["response"]
    assert checkpoint(path, 1, "failures", 1, "next") is None
    with pytest.raises(ValueError):
        checkpoint(path, 0, "scores", 1, "changed")


def test_export_only_submitted_programs_in_original_order() -> None:
    from autonomous_discovery.revision_trial import ARMS, ROUNDS, WIDTH, submissions

    calls = [
        {"arm": arm, "response": {"reply": {"programs": [BASE] * WIDTH}}}
        for _ in range(ROUNDS)
        for arm in ARMS
    ]
    recorded = {"calls": calls, "winners": {"scores": "not a program"}}
    assert submissions(recorded) == {arm: [BASE] * (WIDTH * ROUNDS) for arm in ARMS}
    calls.pop()
    with pytest.raises(ValueError):
        submissions(recorded)


def test_replaying_another_model_preserves_identity_and_refuses_relabelling() -> None:
    from autonomous_discovery.revision_trial import resolve_model

    trace = {"model": "gemma4:26b"}
    assert resolve_model(None, trace) == "gemma4:26b"
    assert resolve_model(None, None) == "gemma4:e4b"
    assert resolve_model("gemma4:26b", None) == "gemma4:26b"
    with pytest.raises(ValueError):
        resolve_model("gemma4:e4b", trace)
