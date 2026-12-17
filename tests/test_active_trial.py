"""The measurement interface never supplies cycle factors to the search."""

import pytest

from autonomous_discovery.active_trial import (
    cohorts,
    experiment,
    hidden_terms,
    measurement,
    proposals,
)
from autonomous_discovery.blind_trial import Case, measure
from autonomous_discovery.proof_engine.active_arithmetic import build, design


def test_fresh_cases_and_counts() -> None:
    sets = cohorts()
    assert {k: len(v) for k, v in sets.items()} == {"dev": 128, "same": 256, "larger": 256}
    assert len(set(sum(sets.values(), []))) == 640
    assert all(c.system[-1] == 15 for c in sets["larger"])
    # Reversing the ring gives a trivially equivalent task.
    for c in sets["same"]:
        assert Case("ring", tuple(14 - j for j in reversed(c.system))) not in sets["dev"]


def test_polynomial_observations_match_binary_elimination() -> None:
    for case in [Case("ring", (0, 3, 5)), Case("ring", (0, 2, 4)), *cohorts()["dev"][:3]]:
        for n in [1, 2, 3, 4, 31, 32, 63, 127, 8191]:
            assert measurement(case, n) == measure(case, n)
    with pytest.raises(ValueError):
        measurement(Case("ring", (0, 1)), 0)


def test_only_development_uses_independent_counterexamples() -> None:
    case = Case("ring", (0, 1, 6))
    assert hidden_terms(case) == ((63, 6),)
    panel = design(build({(63, 6), (37, 8)}, None, False))
    record = experiment(case, {"test": panel}, 1)
    assert record["base"]["witness"] == 63
    assert record["test-active-5"]["witness"] is None
    assert record["test-active-5"]["status"] == "exact"
    assert record["test-active-5"]["law"] == ((63, 6),)
    assert record["test-fixed-5"]["status"] == "exact"
    assert all(len(row["trace"]) <= 10 for row in record.values())


def test_extrapolation_and_replay_do_not_prompt_with_the_answer(monkeypatch) -> None:
    def model(prompt, seed, name):
        assert "2**" not in prompt and "ring" not in prompt
        return {"reply": {"programs": ["k", "k+1", "k*2"]}}

    monkeypatch.setattr("autonomous_discovery.active_trial.propose", model)
    targets = {3: 7, 4: 15, 5: 31}
    calls = proposals(targets, None)
    assert len(calls) == 3
    monkeypatch.setattr("autonomous_discovery.active_trial.propose", None)
    assert proposals(targets, calls) == calls
    with pytest.raises(ValueError):
        proposals({4: 15}, calls)
    with pytest.raises(ValueError):
        proposals(targets, [])
