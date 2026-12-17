"""Locked pilot design. The unit of comparison is one held-out law within a block."""

import json

import pytest

from autonomous_discovery import experience_trial as trial


def test_split_disjoint_even_by_truth_table() -> None:
    tables = set()
    for block in range(3):
        history, near, far = trial.split(block)
        assert (len(history), len(near), len(far)) == (6, 3, 12)
        assert {t.family for t in near} == {t.family for t in history}
        assert len({t.family for t in far}) == 4
        assert not {t.family for t in far} & {t.family for t in history}
        for task in history + near + far:
            assert len(task.values) == 121
            assert task.values not in tables
            tables.add(task.values)
    assert trial.split(0) == trial.split(0)


def test_bounded_expressions_and_unobserved_counterexample() -> None:
    law = trial.Law("secret", tuple(x + y for x, y in trial.GRID))
    assert trial.score(law, "abs(x-y)+2*min(x,y)") == (121, None)
    assert trial.score(law, "(x+y)%20") == (120, (10, 10, 20))
    for text in ("exec('x')", "x or y", "x**999", "1//y", "True", "9*" * 90 + "1"):
        assert trial.score(law, text) == (0, "invalid")


def test_program_is_causal_and_fallback_is_visible() -> None:
    law = trial.Law("secret", tuple(x + y for x, y in trial.GRID))
    samples, repairs = trial.observe(law, ("i", "z+1"))
    assert samples[:3] == [(0, 1, 1), (1, 2, 3), (2, 4, 6)]
    assert repairs == 0
    for program in (("0", "0"), ("bad", "1")):
        samples, repairs = trial.observe(law, program)
        assert len({(x, y) for x, y, _ in samples}) == 8
        assert repairs >= 7


def test_one_repair_only_and_no_truth_or_family_in_prompt() -> None:
    law = trial.Law("secret", tuple(x + y for x, y in trial.GRID))
    calls = []

    def ask(prompt, seed, fields):
        calls.append(prompt)
        return {"formula": "(x+y)%20" if len(calls) == 1 else "x+y"}

    row = trial.solve(ask, law, 99, "notes", trial.DEFAULT)
    assert len(calls) == 2
    assert "secret" not in "".join(calls) and "notes" in calls[0]
    assert "10,10,20" in calls[1].replace(" ", "")
    assert row["scores"] == [120, 121]
    assert trial.solve(ask, law, 99, "", trial.DEFAULT)["scores"] == [121]


def test_memory_blinding_pairing_and_no_target_updates() -> None:
    calls = []

    def ask(prompt, seed, fields):
        calls.append((prompt, seed, fields))
        if "advice" in fields:
            return {"advice": "learned" if "TRACE" in prompt else "generic"}
        if "px" in fields:
            return {"px": "i", "py": "0"}
        return {"formula": "TRACE" if len(calls) <= 12 else "TARGET"}

    result = trial.run_block(ask, 0)
    assert len(result["history"]) == 6
    rows = result["rows"]
    assert len(rows) == 15 * 6
    assert len(calls) == 12 + 4 + 15 * 6 * 2
    assert all("TARGET" not in p for p, _, _ in calls[16::2])
    for i in range(0, len(rows), 6):
        group = rows[i : i + 6]
        assert len({r["seed"] for r in group}) == 1
        assert len({r["task"] for r in group}) == 1
        prompts = {r["arm"]: calls[16 + 2 * (i + j)][0] for j, r in enumerate(group)}
        assert set(prompts) == set("ABCDEF")
        for arm, prompt in prompts.items():
            assert ("TRACE" in prompt) == (arm == "B")
            assert ("learned" in prompt) == (arm in "CD")
            assert ("generic" in prompt) == (arm in "EF")
        assert len({str(r["samples"]) for r in group if r["arm"] in "ABCE"}) == 1
    rows[0]["scores"] = [121]
    summary = trial.summarize(rows)
    assert summary["near"]["arms"][rows[0]["arm"]]["solved"] == 1
    assert summary["far"]["arms"]["A"]["tasks"] == 12
    with pytest.raises(ValueError):
        trial.summarize(rows[:-1])


def test_replay_rejects_prompt_drift_and_missing_calls(tmp_path) -> None:
    ask = trial.recorder(tmp_path, live=False)
    with pytest.raises(FileNotFoundError):
        ask("original", 1, ("formula",))
    payload = trial.request("original", 1, ("formula",))
    record = {
        "request": payload,
        "digest": trial.DIGEST,
        "response": {
            "message": {"content": '{"formula":"x"}'},
            "done_reason": "stop",
            "eval_count": 6,
            "prompt_eval_count": 4,
        },
    }
    (tmp_path / "0000.json").write_text(json.dumps(record))
    assert trial.recorder(tmp_path, live=False)("original", 1, ("formula",)) == {"formula": "x"}
    with pytest.raises(ValueError):
        trial.recorder(tmp_path, live=False)("changed", 1, ("formula",))
    del record["digest"]
    (tmp_path / "0000.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        trial.recorder(tmp_path, live=False)("original", 1, ("formula",))


def test_costs_and_observational_equivalence(tmp_path) -> None:
    def ask(prompt, seed, fields):
        return {"px": "3*i+12", "py": "i*i+2*i+3", "formula": "bad", "advice": "none"}

    block = trial.run_block(ask, 0)
    summary = trial.summarize(block["rows"])
    assert summary["far"]["arms"]["D"]["changed_samples"] == 0
    assert summary["far"]["arms"]["D"]["invalid"] == 24
    assert summary["far"]["arms"]["D"]["point_accuracy"] == 0
    for index in range(196):
        data = {"response": dict(eval_count=6, prompt_eval_count=4, done_reason="stop")}
        (tmp_path / f"{index:04}.json").write_text(json.dumps(data))
    costs = trial.costs(tmp_path, block)
    assert costs["history"]["calls"] == 12
    assert costs["learned"]["calls"] == costs["generic"]["calls"] == 2
    assert costs["A"]["input"] == 120 and costs["D"]["output"] == 180
    assert sum(c["calls"] for c in costs.values()) == 196
    (tmp_path / "0196.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        trial.costs(tmp_path, block)


def test_easier_diagnostic_is_separate_from_the_locked_pilot() -> None:
    original = {t.values for b in range(3) for tasks in trial.split(b) for t in tasks}
    source, near, far = trial.calibration()
    assert (len(source), len(near), len(far)) == (6, 2, 8)
    assert len({t.values for t in source + near + far} - original) == 16
    assert not {t.family for t in source} & {t.family for t in far}

    def ask(prompt, seed, fields):
        return {"advice": "test", "px": "i", "py": "0", "formula": "x"}

    data = trial.run_block(ask, 3, diagnostic=True)
    assert len(data["rows"]) == 60
    assert data["history"][0]["scores"] == [121]
    assert trial.summarize(data["rows"])["far"]["arms"]["A"]["tasks"] == 8
