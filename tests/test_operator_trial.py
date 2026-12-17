"""Separate proposing operators from assigning leaves and parentheses."""

from collections import Counter

import pytest

from autonomous_discovery.arithmetic_trial import data, systems
from autonomous_discovery.operator_trial import complete, contest, expand, followup, schedule


def test_expansion_cost_and_order_do_not_depend_on_operator_choice() -> None:
    for ops, count in [(["+"], 16), (["+", "-"], 128), (["*", "+", "//"], 1280)]:
        assert len(set(expand(ops))) == count
    with pytest.raises(ValueError):
        list(expand(["**"]))
    with pytest.raises(ValueError):
        list(expand(["+", "-", "*", "%"]))
    with pytest.raises(ValueError):
        schedule(["+"] * 5)


def test_same_budget_recovers_a_useful_feature_without_an_explicit_template() -> None:
    dev = data(systems(False), range(1, 65))
    row = complete(schedule(["//", "%", "==", "+", "%", "=="]), dev)
    assert row["cost"] == 1424
    assert row["solved"] == 63
    assert len(row["chosen"]) == 3
    new = followup()
    assert Counter(k for k, _ in new) == {"permutation": 230, "shifted": 230, "cumulative": 230}
    assert not set(new).intersection(systems(True))


def test_blinded_feedback_and_replay(monkeypatch) -> None:
    seen = []

    def ask(prompt, seed):
        assert not any(
            s in prompt.lower() for s in ["cycle", "divisib", "period", "permutation", "shift"]
        )
        seen.append(prompt)
        return ["+"] * 6

    monkeypatch.setattr("autonomous_discovery.operator_trial.ask", ask)
    dev = data(systems(False), range(1, 65))
    trace = contest(dev, 153, False)
    scrambled = contest(dev, 153, True)
    assert trace[0]["prompt"] != scrambled[0]["prompt"]
    assert len(trace) == 3 and trace[-1]["cost"] == 4272
    assert contest(dev, 153, False, trace) == trace
    assert len(seen) == 6
    with pytest.raises(ValueError):
        contest(dev, 153, True, trace)


def test_order_audit_crosses_both_lists_without_moving_examples(monkeypatch) -> None:
    from autonomous_discovery.operator_trial import OPTIONS, order_audit

    calls = []

    def ask(prompt, seed, options):
        choices = tuple(prompt.split("Choices: ")[1].split(".")[0].split())
        calls.append((choices, tuple(options), seed, prompt.split("Examples: ")[1]))
        return ["+"] * 6

    monkeypatch.setattr("autonomous_discovery.operator_trial.ask", ask)
    dev = data(systems(False), range(1, 65))
    trial = order_audit(dev)
    assert len(calls) == len(trial) == 49
    assert len({(a[0], b[0]) for a, b, _, _ in calls}) == 49
    assert len({(s, x) for _, _, s, x in calls}) == 1
    assert calls[0][:2] == (OPTIONS, OPTIONS)
    assert order_audit(dev, trial) == trial and len(calls) == 49
    trial[1]["schema"] = list(OPTIONS)
    with pytest.raises(ValueError):
        order_audit(dev, trial)
