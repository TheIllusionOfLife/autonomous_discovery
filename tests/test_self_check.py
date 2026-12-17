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


def test_source_only_selection_requires_strict_gain_independent_of_intent() -> None:
    assert not set(sc.TEST).intersection(sc.diagnosis.TEST)
    used = set(sc.TEST)
    for b in range(6):
        panel = sc.panel("route", b)
        assert len(panel) == 24 and {d for d, s in panel} == {"schedule", "compression"}
        ids = {s for d, s in panel}
        assert len(ids) == 24 and not used & ids
        used.update(ids)
    cases = [dict(block=0, target="route", intent="NI??", next="a")]
    revisions = [dict(original="w", retry="bad", tested="g")]
    results = sc.screen(cases, revisions, lambda d, b: {"a": 2, "w": 2, "g": 3}.__getitem__)
    row = results[0]
    assert row["chosen"] == dict(original="a", retry="a", tested="g")
    assert row["checks"]["original"]["match"]
    assert not row["checks"]["tested"]["match"]
    assert not row["checks"]["retry"]["valid"]
    tied = sc.screen(cases, revisions, lambda d, b: lambda expr: 2)
    assert tied[0]["chosen"]["tested"] == "a"


def test_paired_results_keep_invalid_revisions_and_average_within_block(
    tmp_path, monkeypatch
) -> None:
    import json

    monkeypatch.setattr(sc.rep, "BLOCKS", 2)
    monkeypatch.setattr(sc, "TEST", range(17000, 17004))
    cases = [
        dict(block=b, target=d, intent="D???", next="u")
        for b in range(2)
        for d in sc.trial.DOMAINS
        for _ in range(4)
    ]
    answers = [dict(original="u", retry="invalid", tested="-u") for c in cases]
    results = sc.screen(cases, answers, lambda d, b: lambda p: int(p == "-u"))
    report = sc.evaluate(tmp_path, results)
    assert report["behavior"]["tested"] == dict(valid=24, match=24, promoted=24)
    assert report["behavior"]["retry"] == dict(valid=0, match=0, promoted=0)
    assert report["behavior"]["only_tested"] == 24
    assert report["behavior"]["only_retry"] == 0
    assert report["mean"]["paired"]["retry_vs_original"]["delta_pp"] == 0
    assert report["mean"]["reduction"]["tested"] == report["mean"]["reduction"]["balanced"]
    assert len(report["mean"]["paired"]["tested_vs_retry"]["blocks_pp"]) == 2
    assert json.loads((tmp_path / "summary.json").read_text()) == report
    with pytest.raises(ValueError, match="incomplete"):
        sc.evaluate(tmp_path, results[:-1])
    monkeypatch.setattr(sc.trial, "unpack", lambda payload: b"")
    with pytest.raises(ValueError, match="compression"):
        sc.evaluate(tmp_path, results)


def test_calibration_balances_each_sign_and_keeps_order_explicit(tmp_path, monkeypatch) -> None:
    observed = []

    def declare(folder, live, row, seed, *, named):
        assert "intent" not in row and "rule" not in row
        observed.append((folder, seed))
        return "".join("I" if "increase" in line else "D" for line in row["advice"].splitlines())

    monkeypatch.setattr(sc, "declare", declare)
    result = sc.calibrate(tmp_path, False)
    assert len(set(observed)) == len(observed) == 16
    assert result["exact"] == 16 and result["per_feature"] == [16] * 4
    assert len({v["expected"] for v in result["items"]}) == 16
    monkeypatch.setattr(sc, "declare", lambda *args, **kwargs: "DDID")
    result = sc.calibrate(tmp_path, False)
    assert result["exact"] == 1 and result["per_feature"] == [8] * 4


def test_named_answers_are_mapped_by_feature_not_output_order(monkeypatch, tmp_path) -> None:
    def recorder(folder, live, choices):
        assert list(choices) == ["attempts", "successes", "gain", "age"]

        def ask(prompt, seed, fields):
            assert "four characters" not in prompt
            return {
                "gain": "unchanged",
                "age": "unspecified",
                "attempts": "increase",
                "successes": "decrease",
            }

        return ask

    monkeypatch.setattr(sc, "recorder", recorder)
    row = dict(parent="w", advice="favor attempts")
    assert sc.declare(tmp_path, False, row, 1, named=True) == "IDN?"
    row.update(rule="g", intent="IDN?")

    def ask(prompt, seed, fields):
        assert "four characters" not in prompt and "IDN?" not in prompt
        assert "attempts=increase" in prompt and "gain=unchanged" in prompt
        if "Execution check" in prompt:
            assert "gain=increase" in prompt and "age=unchanged" in prompt
        return {"rule": "w"}

    sc.revise(ask, row, 1, named=True)


def test_planted_sign_mistakes_are_balanced_and_intent_is_given(tmp_path, monkeypatch) -> None:
    from collections import Counter

    errors = Counter()
    seen = set()

    def revise(ask, row, seed, *, named):
        assert named
        want = row["intent"]
        seen.add(want)
        draft = sc.inspect_rule(row["rule"], want, hidden=True)
        assert draft["valid"] and not draft["match"]
        positions = [
            i for i, (a, b) in enumerate(zip(want, draft["actual"], strict=True)) if a != b
        ]
        assert len(positions) == 1
        i = positions[0]
        errors[i, want[i]] += 1
        actual = "".join(("+" if c == "I" else "-") + v for v, c in zip("uwga", want, strict=True))
        return {"retry": row["rule"], "tested": actual.removeprefix("+")}

    monkeypatch.setattr(sc, "revise", revise)
    monkeypatch.setattr(sc, "recorder", lambda *args, **kwargs: None)
    report = sc.planted(tmp_path, False)
    assert len(seen) == 16 and len(errors) == 8 and set(errors.values()) == {2}
    assert report["match"] == {"retry": 0, "tested": 16}
