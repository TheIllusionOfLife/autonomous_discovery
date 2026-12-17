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
