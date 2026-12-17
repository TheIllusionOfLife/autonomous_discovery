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
    run = rep.propose(draw, 0, fresh, lambda c: 98765, lambda c: 0, ("no data", fresh))
    assert len(calls) == 12
    for arm in ("blind", "history", "principle", "update", "random", "generic"):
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


def test_uncertainty_resamples_seeds_and_proposal_blocks_as_pairs() -> None:
    # Matrices are proposal blocks by target seeds, in fractional units.
    a = rep.np.array([[0.1, 0.2], [0.5, 0.6]])
    fixed = rep.paired(a + 0.02, a)
    assert fixed["delta_pp"] == 2
    assert fixed["interval_pp"] == [2, 2]
    assert fixed["blocks_pp"] == [2, 2]
    variable = rep.paired(a, rep.np.zeros_like(a))
    assert variable["delta_pp"] == 35
    assert variable["interval_pp"] == [10, 60]
    assert variable["blocks_pp"] == [15, 55]
    assert variable == rep.paired(a, rep.np.zeros_like(a))


def test_evaluate_frozen_policies_on_all_unseen_tasks_and_roundtrip(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rep, "TEST", range(8000, 8003))
    monkeypatch.setattr(rep, "BLOCKS", 2)
    chosen = dict(
        blind="2221",
        generic="2221",
        principle="2221",
        update="2232",
        history="2223",
        random="2231",
    )
    frozen = {d: [chosen, chosen] for d in rep.trial.DOMAINS}
    result = rep.evaluate(tmp_path, frozen)
    for domain in (*rep.trial.DOMAINS, "mean"):
        assert result[domain]["paired"]["principle_vs_blind"]["delta_pp"] == 0
        assert result[domain]["reduction"]["blind"] == result[domain]["reduction"]["balanced"]
        assert result[domain]["paired"]["principle_vs_generic"]["delta_pp"] == 0
        assert len(result[domain]["paired"]["update_vs_history"]["blocks_pp"]) == 2
    data = json.loads((tmp_path / "test_compression.json").read_text())
    assert [v["seed"] for v in data] == list(rep.TEST)
    assert all(sum(r["uses"]) == 64 for v in data for r in v["outcomes"].values())
    monkeypatch.setattr(rep.trial, "unpack", lambda buf: b"")
    with pytest.raises(ValueError, match="compression"):
        rep.evaluate(tmp_path, frozen)


def test_generic_advice_has_same_budget_and_seeds_without_source_results() -> None:
    calls = []

    def draw(prompt, seed, choices):
        calls.append((prompt, seed, choices))
        if choices is None:
            return "Explore unused moves"
        return choices[0]

    advice, codes = rep.generic(draw, 2)
    assert len(set(codes) - set(rep.archive_for(2))) == 4
    assert [seed for p, seed, c in calls] == [93002, 92200, 92201, 92202, 92203]
    assert all("Past codes" not in p for p, seed, c in calls)
    assert all(advice in p for p, seed, c in calls[1:])
    assert "Infer one short qualitative principle" in calls[0][0]
    assert all("Explore unused moves" in p for p, _, _ in calls[1:])
