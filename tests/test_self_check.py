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
