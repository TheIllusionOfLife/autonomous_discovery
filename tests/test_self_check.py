"""Keep a policy's intended behavior independent of the candidate and its test results."""

import pytest

from autonomous_discovery import self_check as sc


def test_declaration_is_blind_to_rule_and_outcomes(tmp_path, monkeypatch) -> None:
    calls = []

    def recorder(folder, live, choices):
        assert len(choices["intent"]) == 256

        def ask(prompt, seed, fields):
            calls.append(prompt)
            return {"intent": "IDN?"}

        return ask

    monkeypatch.setattr(sc, "recorder", recorder)
    row = dict(
        advice="reward gain",
        parent="a",
        rule="SECRET",
        next="WINNER",
        candidate_score=98765,
        logs=["PRIVATE"],
    )
    assert sc.declare(tmp_path, False, row, 42) == "IDN?"
    assert "reward gain" in calls[0]
    assert all(k not in calls[0] for k in ("SECRET", "WINNER", "98765", "PRIVATE"))


def test_archive_has_exactly_one_case_per_arm_and_generation(tmp_path) -> None:
    import json

    folder = tmp_path / "block0/route"
    folder.mkdir(parents=True)
    rows = [
        dict(arm=a, generation=g, parent="u", next="u", advice="idea", rule="u")
        for a in ("records", "alone")
        for g in [1, 2]
    ]
    path = folder / "decisions.json"
    path.write_text(json.dumps(rows))
    assert sc.read_panel(tmp_path, 0, "route") == rows
    path.write_text(json.dumps(rows[:-1] + rows[:1]))
    with pytest.raises(ValueError):
        sc.read_panel(tmp_path, 0, "route")


def test_behavior_probes_distinguish_null_terms_wrong_sign_and_reversals() -> None:
    assert set(sc.probes(False)).isdisjoint(sc.probes(True))
    for hidden in [False, True]:
        assert sc.inspect_rule("g + w - a", "NIID", hidden=hidden)["match"]
        zero = sc.inspect_rule("100*(w//(u+1))", "?I??", hidden=hidden)
        assert zero["actual"] == "NNNN" and not zero["match"] and zero["valid"]
        assert not sc.inspect_rule("-a", "???I", hidden=hidden)["match"]
        assert sc.inspect_rule("abs(a-8)", "???D", hidden=hidden)["actual"][-1] == "M"
        assert not sc.inspect_rule("1//0", "????", hidden=hidden)["valid"]
        assert not sc.inspect_rule("0", "NNNN", hidden=hidden)["match"]
        assert not sc.inspect_rule("u", "????", hidden=hidden)["match"]


def test_matched_repair_prompts_only_treatment_gets_public_measurements() -> None:
    calls = []

    def ask(prompt, seed, fields):
        calls.append((prompt, seed, fields))
        return {"rule": "-u"}

    row = dict(
        intent="DNNN",
        parent="a",
        advice="REWARD",
        rule="u",
        target="SECRET",
        candidate_score=54321,
        next="FORBIDDEN",
    )
    revised = sc.revise(ask, row, 23)
    assert len(calls) == 2 and calls[0][1:] == calls[1][1:]
    assert set(revised) == {"retry", "tested"}
    assert all(r == "-u" for r in revised.values())
    assert sum("INNN" in p for p, _, _ in calls) == 1
    for prompt, _, _ in calls:
        assert "REWARD" in prompt and "DNNN" in prompt
        assert all(x not in prompt for x in ("SECRET", "54321", "FORBIDDEN"))
