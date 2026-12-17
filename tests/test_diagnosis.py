"""Discovery without revealing the prior hypothesis or the withheld objective."""

from collections import Counter

from autonomous_discovery import cross_domain as trial


def test_recording_raw_steps_does_not_change_search() -> None:
    task = trial.problem("route", 12000, 16)
    baseline = trial.solve(task, "-u")
    steps = []
    assert trial.solve(task, "-u", trace=steps) == baseline
    assert len(steps) == 64
    assert Counter("".join(steps).lower()) == dict.fromkeys("abcd", 16)
    assert any(c.isupper() for c in steps) == (baseline["cost"] < baseline["initial"])
    assert all(c.lower() == "b" for c in record_fixed(task))


def record_fixed(task):
    steps = []
    trial.solve(task, "insert", trace=steps)
    return steps


def test_disjoint_source_only_panels_and_pinned_parents() -> None:
    from autonomous_discovery import diagnosis as study

    assert study.PARENTS["schedule"][2] == "0214"
    for target in trial.DOMAINS:
        assert len(study.PARENTS[target]) == 6
        used = set(study.TEST)
        for b in range(6):
            for g in range(2):
                for split, count in (("show", 8), ("select", 24)):
                    cases = study.panel(target, b, g, split)
                    assert len(cases) == count
                    assert set(d for d, _ in cases) == set(trial.DOMAINS) - {target}
                    ids = {seed for _, seed in cases}
                    assert len(ids) == count and not ids & used
                    used.update(ids)


def test_diagnosis_precedes_implementation_and_only_treatment_gets_records() -> None:
    from autonomous_discovery import diagnosis as study

    calls = []

    def ask(prompt, seed, fields):
        calls.append((prompt, seed, fields))
        return {"advice": "My own idea", "rule": "-u"}

    for show in [True, False]:
        study.propose(ask, "w", 5, ["SECRET"], show)
    assert calls[0][2] == ("advice",) and calls[1][2] == ("rule",)
    assert calls[0][1:] == calls[2][1:] and calls[1][1:] == calls[3][1:]
    for i, (p, _, _) in enumerate(calls):
        assert ("SECRET" in p) == (i == 0)
        assert ("My own idea" in p) == (i % 2 == 1)
        assert all(
            term not in p.lower()
            for term in ("cap", "32", "balanc", "divers", "overuse", "bias", "explor", "frequen")
        )
    assert calls[1][0] == calls[3][0]


def test_selection_keeps_parent_on_ties_invalid_or_lower_score_and_inherits_winner() -> None:
    from autonomous_discovery import diagnosis as study

    scores = {"w": 2, "g": 3, "a": 3, "s": 1}
    first = study.select("w", "g", scores.__getitem__)
    assert first["next"] == "g"
    for child in ("a", "s", "import os", "1//0", ""):
        result = study.select(first["next"], child, scores.__getitem__)
        assert result["next"] == "g"
        assert (result["candidate_score"] is None) == (child not in scores)
