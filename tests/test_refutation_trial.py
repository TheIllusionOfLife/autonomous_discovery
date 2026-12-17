"""Lock the comparisons before inspecting previously unused sizes."""

from autonomous_discovery.blind_trial import Case
from autonomous_discovery.proof_engine.refutation import PANEL, run
from autonomous_discovery.revision_evaluation import held_out


def test_strong_fixed_control_identifies_at_least_five_candidates() -> None:
    outcomes = [run((), lambda n: w if d and n % d == 0 else 0, "singles", 5) for d, w in PANEL]
    assert sum(len(r.live) == 1 for r in outcomes) >= 5
    assert len({tuple(n for n, _ in r.trace) for r in outcomes}) == 1


def test_protocol_disjointness_and_new_size_stress() -> None:
    from autonomous_discovery.refutation_trial import cohorts

    sets = cohorts()
    assert sets["previous"] == held_out(order=11, labels=10)
    assert sets["transfer"] == held_out(order=12, labels=9)
    assert len(sets["transfer"]) == 2106
    assert len(sets["stress"]) == 128
    assert all(c.family == "ring" and c.system[-1] == 13 for c in sets["stress"])
    rows = [*held_out(), *(c for cases in sets.values() for c in cases)]
    assert len(set(rows)) == len(rows)


def test_audit_catches_unmodelled_period_and_reports_true_query_cost() -> None:
    from autonomous_discovery.refutation_trial import evaluate

    # Both experiments hide a long cycle. Only one is in the panel.
    def perm(n: int) -> Case:
        return Case("permutation", tuple(range(1, n)) + (0,))

    cases = [Case("shifted", (1, 0)), perm(257)]
    result = evaluate(cases)
    stats = result["summary"]
    assert stats["previous"]["counts"] == {"exact": 1, "wrong": 1}
    assert stats["adaptive"]["counts"] == {"exact": 1, "wrong": 1}
    assert stats["adaptive"]["queries"] == 8
    assert stats["adaptive"]["unique"] == 2
    assert result["records"][1]["runs"]["adaptive"]["witness"] == 257
    assert stats["consecutive"]["counts"] == {"exact": 1, "rejected": 1}
    assert stats["fixed"]["queries"] == stats["singles"]["queries"] == 10
    assert stats["fixed10"]["queries"] == 20


def test_continuation_learns_one_repeatable_extension_and_never_reuses_stress() -> None:
    from autonomous_discovery.refutation_trial import cohorts, continuation, learn

    dev = cohorts()["stress"]
    new = continuation(dev)
    assert not set(dev).intersection(new)
    assert len(set(new)) == len(new) == 3968
    assert learn([(5003, 17), (5003, 17)]) == (5003, 17)
    import pytest

    with pytest.raises(ValueError):
        learn([(5003, 17), (5004, 17)])
    small = [Case("permutation", (1, 0))]
    from autonomous_discovery.refutation_trial import evaluate

    row = evaluate(small, (5003, 17))["summary"]
    assert row["extended"]["queries"] == 5
    assert row["adaptive"]["queries"] == 4
    assert row["extended"]["counts"] == {"exact": 1}
