import pytest

from autonomous_discovery.guard_trial import evaluate, fit, training
from autonomous_discovery.proof_engine.probe_guard import Guard


def test_feedback_retains_observed_and_abstract_counterexamples() -> None:
    rows = training()
    assert rows and any(t for _, t in rows)
    assert all(s.possible() for s, t in rows if t)
    bad = fit("room >= 1", rows)
    assert bad["rejected"] == "observed" and bad["witness"]["next"] > 0
    assert fit("degree > 1+1+1+1+1", rows)["rejected"] == "abstract"
    assert fit("import os", rows)["rejected"] == "syntax"
    assert fit("room < degree", rows)["saved"] > 0


def test_evaluation_accounts_for_every_omitted_measurement() -> None:
    r = evaluate(
        8, range(1, 512, 2), {"strong": Guard.parse("room < pending+degree or last < width")}
    )
    assert r["tested"] == 256
    assert r["strong"]["saved"] > 0
    assert r["baseline"] == r["strong"]["total"] + r["strong"]["saved"]
    assert r["strong"]["improved"] > 0
    with pytest.raises(ValueError, match="unsafe"):
        evaluate(8, [5], {"bad": Guard.parse("room > 0")})


def test_feedback_search_and_replay_keep_model_text_out_of_proofs(monkeypatch) -> None:
    from autonomous_discovery import guard_trial as trial

    history = []

    def generate(prompt, seed):
        history.append(prompt)
        return ["degree > room", "room >= 1", "not code", "last < width"]

    monkeypatch.setattr(trial, "prove", lambda expressions: [True] * len(expressions))
    report = trial.search(generate, seed=12)
    assert len(history) == 3 and "witness" in history[1]
    assert "room < pending + degree" not in history[0]
    assert len(report["attempts"]) == 12
    assert report["winner"] == "degree > room"
    assert report["attempts"][1]["rejected"] == "observed"
    assert report["attempts"][2]["rejected"] == "syntax"
    assert report == trial.search(trial.replay(report), seed=12)


def test_no_proven_suggestion_means_no_omission(monkeypatch) -> None:
    from autonomous_discovery import guard_trial as trial

    monkeypatch.setattr(trial, "prove", lambda expressions: [False] * len(expressions))
    report = trial.search(lambda *_: ["room < degree"] * 4, seed=1)
    assert report["winner"] is None and report["saved"] == 0
    with pytest.raises(ValueError):
        trial.search(lambda *_: ["degree < room"], seed=1)


def test_audit_rejects_unproved_winners_and_preserves_failed_seeds(monkeypatch) -> None:
    from autonomous_discovery import guard_trial as trial

    def entry(source):
        return {"seed": 1, "winner": source}

    record = dict(
        model=trial.MODEL,
        schedule=[*trial.POLICY.weights, 0, 1],
        search=entry(None),
        control=entry("degree > room"),
    )
    monkeypatch.setattr(trial, "prove", lambda rules: [True] * len(rules))
    result = trial.audit([record], [(4, [5, 7, 9])])
    assert result[4]["search-1"]["saved"] == 0
    assert result[4]["control-1"]["saved"] <= result[4]["limit"]["saved"]
    with pytest.raises(ValueError):
        trial.audit([record, record], [])
    monkeypatch.setattr(trial, "prove", lambda rules: [False] * len(rules))
    with pytest.raises(ValueError, match="proof"):
        trial.audit([record], [])


def test_symbolic_search_combines_complementary_conditions_without_holdout() -> None:
    from autonomous_discovery.guard_trial import synthesize

    solution = synthesize(training())
    assert solution["atoms"] == 80
    assert solution["pairs"] == 3160
    assert solution["single_saved"] == 516
    assert solution["saved"] == 596
    assert fit(solution["winner"], training()) == {"saved": 596}
    assert " or " in solution["winner"]
