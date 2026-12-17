"""Hold out every transfer target when selecting mutation winners."""

from autonomous_discovery import cross_refinement as ref


def test_equal_attempts_and_strict_inheritance() -> None:
    calls = []

    def increment(parent, seed):
        calls.append((parent, seed))
        return str(int(parent) + 1)

    run = ref.evolve("0", lambda r: 10 - abs(int(r) - 2), 0, increment)
    assert len(run["restart"]) == len(run["inherit"]) == 13
    assert all(row["rule"] == "1" for row in run["restart"][1:])
    assert run["inherit"][2]["rule"] == "2"
    assert all(row["parent"] == 2 for row in run["inherit"][3:])
    assert all(calls[i][1] == calls[i + 1][1] for i in range(0, 24, 2))


def test_invalid_edits_are_charged_and_never_inherited() -> None:
    run = ref.evolve("-u", lambda r: 1, 0, lambda p, s: "bad")
    for rows in run.values():
        assert len(rows) == 13
        assert all(row["score"] is None and row["parent"] == 0 for row in rows[1:])


def test_only_other_sources_used_for_each_target_and_baselines_averaged() -> None:
    single = {d: {"inherit": d} for d in ("route", "schedule", "compression")}
    pooled = {d: {"inherit": "except_" + d} for d in single}
    arms = ref.arms_for("schedule", single, pooled)
    assert arms["single_inherit"] == ["route", "compression"]
    assert arms["pool_inherit"] == ["except_schedule"]
    assert "schedule" not in [s for rules in arms.values() for s in rules]


def test_uncertainty_resamples_the_same_instances_for_both_arms() -> None:
    report = ref.paired([0.2, 0.5, 0.3], [0.1, 0.4, 0.2])
    assert report["wins"] == 3 and report["losses"] == 0
    assert report["delta_pp"] == 10
    assert report["interval_pp"] == [10, 10]
