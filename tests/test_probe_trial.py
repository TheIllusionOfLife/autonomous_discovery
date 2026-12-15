"""A proposer must never receive evaluation inputs or self-reported scores."""

import pytest

from autonomous_discovery.probe_trial import assess, compare, propose, search

ASCENDING = [-1, 0, 0, 0, 0, 0, 0, 0]
COVER = [0, 1, 0, 0, 0, 0, 0, 0]


def test_feedback_rejects_bad_proposals_and_recomputes_costs() -> None:
    history = []

    def generate(prompt, seed):
        history.append(prompt)
        return [ASCENDING, COVER, ["bad"], COVER]

    result = search(generate, ceilings=(4, 5), rounds=2)
    assert len(history) == 2
    assert "rejected" in history[1] and "regression" in history[1]
    assert len(result["attempts"]) == 8
    assert result["attempts"][2]["rejected"]
    assert result["winner"] in (ASCENDING, COVER)
    assert result["score"] == min(assess(x, (4, 5))["total"] for x in (ASCENDING, COVER))
    assert result == search(generate, ceilings=(4, 5), rounds=2)
    with pytest.raises(ValueError):
        search(lambda *_: [["bad"]] * 4, ceilings=(4,), rounds=1)


def test_compare_retains_regressions_and_certifies_each_method() -> None:
    rows = compare({"linear": ASCENDING, "greedy": COVER}, 7, range(1, 256, 2))
    assert rows["baseline"]["tested"] == 128
    for name in ("linear", "greedy"):
        row = rows[name]
        assert row["wins"] + row["ties"] + row["losses"] == row["tested"] == 128
        assert row["certified"] == 128
        assert row["total"] == assess(row["policy"], (7,))["total"]
    assert rows["linear"]["losses"] > 0
    assert rows["linear"]["regression"]["extra"] > 0


def test_incomplete_generation_cannot_be_counted(monkeypatch) -> None:
    import httpx

    def truncated(url, **kwargs):
        assert kwargs["trust_env"] is False
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"done_reason": "length"}
        )

    monkeypatch.setattr("autonomous_discovery.probe_trial.httpx.post", truncated)
    with pytest.raises(RuntimeError, match="Incomplete"):
        propose("prompt", 1)


def test_seed_controls_training_only_and_panel_covers_new_exact_degrees() -> None:
    from autonomous_discovery.probe_trial import panel

    calls = []
    search(lambda _, seed: calls.append(seed) or [COVER] * 4, ceilings=(4,), rounds=2, seed=31)
    assert calls == [31, 32]
    cases = dict(panel())
    assert cases == dict(panel())
    assert set(cases) == set(range(17, 33))
    for m, inputs in cases.items():
        assert len(set(inputs)) == len(inputs) == 128
        assert all(f.bit_length() == m + 1 and f % 2 == 1 for f in inputs)


@pytest.mark.parametrize("tag", ["gemma4:e4b", "gemma4:26b"])
def test_selected_local_model_is_used_and_recorded(monkeypatch, tmp_path, tag) -> None:
    import json
    import sys
    from types import SimpleNamespace

    import httpx

    from autonomous_discovery import probe_trial

    requests = []

    def generate(url, **kwargs):
        requests.append(kwargs["json"]["model"])
        item = dict(zip(probe_trial.FIELDS, COVER, strict=True))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"done_reason": "stop", "message": {"content": json.dumps([item] * 4)}},
        )

    monkeypatch.setattr(probe_trial.httpx, "post", generate)
    monkeypatch.setattr(
        probe_trial, "ProjectConfig", lambda: SimpleNamespace(data_processed_dir=tmp_path)
    )
    monkeypatch.setattr(probe_trial, "panel", lambda: [(4, [7])])
    monkeypatch.setattr(probe_trial, "assess", lambda *_: dict(total=1, worst=1, losses=0))
    args = ["probe_trial", "--panel"]
    if tag == "gemma4:26b":
        args.extend(["--model", tag])
    monkeypatch.setattr(sys, "argv", args)
    probe_trial.main()
    assert requests == [tag] * probe_trial.ROUNDS
    reports = [json.loads(f.read_text()) for f in tmp_path.rglob("*.json")]
    assert len(reports) == 2 and all(r["model"] == tag for r in reports)
