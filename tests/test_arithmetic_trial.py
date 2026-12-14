"""Proposal generation and selection cannot see the transfer systems or test suffixes."""

import json

import numpy as np
import pytest

from autonomous_discovery.arithmetic_trial import (
    RANDOM_SEEDS,
    collect,
    data,
    evaluate,
    portfolio,
    random_programs,
    systems,
)


def test_protocol_is_disjoint_and_includes_nonrepeating_targets() -> None:
    train, test = systems(False), systems(True)
    assert len(train) == 63 and len(test) == 653 and set(train).isdisjoint(test)
    assert sum(kind == "ring" for kind, _ in test) == 128
    assert all(
        case.system[-1] == 14 if kind == "ring" else len(case.system) == 15 for kind, case in test
    )
    rows = data(train, range(1, 65))
    assert rows.shape == (63, 64)
    assert any(max(row) > 100 for row in rows)
    for seed in RANDOM_SEEDS:
        assert len(random_programs(seed)) == 9


def test_selection_and_submission_do_not_tune_on_targets() -> None:
    dev = data(systems(False), range(1, 65))
    scores, selected = portfolio(["__import__('os')", "n//x", "(n%x)==0", "((n+1)%x)==0"], dev)
    assert scores[0]["invalid"] and len(selected) == 3
    target = np.array([[i // 3 for i in range(1, 65)]])
    a = evaluate(selected, target, range(1, 65))
    target[0, 32:] += 1
    b = evaluate(selected, target, range(1, 65))
    assert a["predictions"] == b["predictions"]
    assert a["status"] == ["exact"] and b["status"] == ["wrong"]
    assert evaluate([], target, range(1, 65))["status"] == ["rejected"]


def test_raw_prompt_and_offline_replay(monkeypatch) -> None:
    def fake(message, seed, model):
        for word in ["period", "cycle", "divisib", "permutation", "ring", "n %", "n //", "shift"]:
            assert word not in message.lower()
        return {"reply": {"programs": ["n", "x", "0"]}}

    monkeypatch.setattr("autonomous_discovery.arithmetic_trial.propose", fake)
    dev = data(systems(False), range(1, 65))
    trace = collect(dev)
    assert len(trace) == 9
    monkeypatch.setattr("autonomous_discovery.arithmetic_trial.propose", None)
    assert collect(dev, json.loads(json.dumps(trace))) == trace
    trace[0]["prompt"] += "extra"
    with pytest.raises(ValueError):
        collect(dev, trace)
    with pytest.raises(ValueError):
        collect(dev, [])
