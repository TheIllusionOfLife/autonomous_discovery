"""Use identical proposal counts, hidden target tasks and source-only experience."""

import json

import pytest

from autonomous_discovery import experience_trial as llm
from autonomous_discovery import representation as rep


def test_choice_constraint_is_recorded_and_replay_detects_drift(tmp_path) -> None:
    choices = {"code": ["2111", "2321"]}
    payload = llm.request("test", 1, ("code",))
    payload["format"]["properties"]["code"]["enum"] = choices["code"]
    response = dict(done_reason="stop", message=dict(content='{"code":"2111"}'))
    record = dict(request=payload, response=response, digest=llm.DIGEST)
    (tmp_path / "0000.json").write_text(json.dumps(record))
    ask = llm.recorder(tmp_path, live=False, choices=choices)
    assert ask("test", 1, ("code",)) == {"code": "2111"}
    with pytest.raises(ValueError, match="mismatch"):
        llm.recorder(tmp_path, live=False)("test", 1, ("code",))


def test_space_has_no_zero_or_positive_rescalings() -> None:
    assert len(set(rep.CODES)) == len(rep.CODES) == 544
    assert "2222" not in rep.CODES and "4444" not in rep.CODES
    assert "3333" in rep.CODES
    for code in rep.CODES:
        rep.trial.compile_rule(rep.rule(code))
    fn = rep.trial.compile_rule(rep.rule("3221"))
    assert fn(g=35, w=2, u=4, a=1, s=0, r=3) == 7 - 4


def test_training_panels_are_disjoint_and_exclude_target() -> None:
    seen = set()
    for block in range(rep.BLOCKS):
        for phase in ("train", "select"):
            panel = rep.panel("schedule", block, phase)
            assert len(panel) == 24
            assert sorted(d for d, seed in panel) == ["compression"] * 12 + ["route"] * 12
            ids = {seed for d, seed in panel}
            assert len(ids) == 24 and not ids.intersection(seen)
            assert not ids.intersection(rep.TEST)
            seen.update(ids)


def test_equal_novel_counts_and_no_scores_in_blind_or_distilled_prompts() -> None:
    calls = []

    def draw(prompt, seed, choices):
        calls.append((prompt, seed, choices))
        if choices is None:
            return "Reward infrequently tried moves."
        return choices[seed % len(choices)]

    archive = rep.archive_for(0)
    fresh = rep.blind(draw, 0)
    assert len(calls) == 4 and all("98765" not in p for p, _, _ in calls)
    calls.clear()
    run = rep.propose(draw, 0, fresh, lambda c: 98765, lambda c: 0)
    assert len(calls) == 12
    for arm in ("blind", "history", "principle", "update", "random"):
        rows = run["rows"][arm]
        assert len(set(r["code"] for r in rows) - set(archive)) == 4
        assert run["chosen"][arm] == rows[0]["code"]
    assert run["rows"]["history"][0] == run["rows"]["update"][0]
    advice = [p for p, _, c in calls if c is not None and "infrequently" in p]
    assert len(advice) == 4 and all("98765" not in p for p in advice)
    assert all("98765" in p for p, _, _ in calls if p not in advice)
    updates = [p for p, _, _ in calls if "Incumbent" in p]
    assert len(updates) == 3 and run["rows"]["update"][0]["code"] in updates[0]


def test_invalid_choices_abort_instead_of_substituting_or_retrying() -> None:
    with pytest.raises(ValueError):
        rep.blind(lambda p, s, codes: "2222", 1)
    with pytest.raises(ValueError):
        rep.blind(lambda p, s, codes: "2123", 1)
