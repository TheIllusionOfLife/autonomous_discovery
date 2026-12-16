"""Frozen score-program search on the catalogue from the experience pilot."""

import numpy as np
import pytest

from autonomous_discovery import experience_curve as old
from autonomous_discovery import probe_evolution as evo


def test_locked_splits_do_not_recycle_old_targets_or_arithmetic_sources() -> None:
    space = old.catalogue()
    earlier = [old.partition(space, i) for i in range(32)]
    used = {t for pair in earlier for tasks in pair for t in tasks}
    dev, selection, test, transfer = (evo.cases(space, s) for s in evo.SPLITS)
    assert [len(s) for s in (dev, selection, test, transfer)] == [480, 1920, 1920, 1920]
    ids = [{t for t, _ in cases} for cases in (dev, selection, test, transfer)]
    assert not (ids[2] | ids[3]) & used
    assert set(space.roots[list(ids[3])]) == {"+", "-", "*"}
    assert len(set.union(*ids)) == 6240
    assert all(len(set(points)) == 3 for _, points in test + transfer)


def test_uniform_collision_control_matches_original_and_uses_six_distinct_points() -> None:
    space = old.catalogue()
    data = evo.cases(space, "dev")[::21]
    results = evo.evaluate(space.values, data, evo.COLLISION)
    for (t, start), row in zip(data, results, strict=True):
        previous = list(start)
        winner = old.identify(space.values, t, list(start), [0, 1, 2], active=True, trace=previous)
        assert winner == row["answer"]
        assert len(set(row["points"])) == 6
        assert row["points"][:3] == list(start)
    assert evo.evaluate(space.values, data, ("-c*c", "0")) == results


def test_bucket_scores_use_only_the_current_partition() -> None:
    # Queries split candidates 3+1 or 2+2. Primary ties, secondary prefers balance.
    values = np.array([[0, 0], [0, 1], [0, 0], [1, 1]])
    assert evo.choose(values, [0, 1], ("1", "-c*c"), 3) == 1
    assert evo.choose(values, [0, 1], ("1", "0"), 3) == 0
    assert evo.choose(values, [0, 1], ("c*c", "0"), 3) == 0
    for code in ("n//0", "open('x')", "label", "c**2", "c//(t-1)"):
        with pytest.raises(ValueError):
            evo.validate((code, "0"))


def test_identical_first_generation_then_isolated_feedback_and_no_invalid_retry() -> None:
    calls = []

    def ask(prompt, seed, fields):
        calls.append((prompt, seed))
        return {"primary": "c" if len(calls) == 1 else "bad", "secondary": "0"}

    def assess(program):
        return 23

    result = evo.search(ask, assess, 0)
    assert len(calls) == 2 * evo.ROUNDS - 1
    assert "23" not in calls[0][0]
    assert len(result["fresh"]) == len(result["memory"]) == evo.ROUNDS
    assert result["fresh"][0] == result["memory"][0]
    for i in range(1, evo.ROUNDS):
        pair = calls[2 * i - 1 : 2 * i + 1]
        assert pair[0][1] == pair[1][1]
        assert sum("23" in p for p, _ in pair) == 1
        assert sum(calls[0][0] == p for p, _ in pair) == 1
        assert result["fresh"][i]["score"] is None
        assert result["memory"][i]["score"] is None


def test_selection_uses_earliest_best_and_paired_outcomes() -> None:
    rows = [dict(program=("1", "0"), score=1), dict(program=("2", "0"), score=1)]
    assert evo.best(rows) == ("1", "0")
    assert evo.best([dict(program=("bad", ""), score=None)]) == evo.FALLBACK
    assert evo.paired([1, 0, 1, 1], [0, 1, 1, 0]) == dict(wins=2, losses=1)
    with pytest.raises(ValueError):
        evo.paired([1], [])


def test_full_shuffle_prefix_and_selection_before_final_scores() -> None:
    import random

    test = evo.cases(old.catalogue(), "test")
    assert test[7 * 120][1] == tuple(random.Random(2139).sample(range(121), 121)[:3])
    runs = [
        {arm: [dict(program=(str(i), "0"), score=10)] for arm in ("fresh", "memory")}
        for i in range(5)
    ]
    events = []

    def hits(split, program):
        events.append(split)
        return [int(program[0] == "3" if split == "selection" else program[0] == "1")]

    result = evo.freeze_and_test(runs, hits)
    assert events[:10] == ["selection"] * 10
    assert "selection" not in events[10:]
    assert result["frozen"]["memory"] == ("3", "0")
    assert result["test"]["hits"]["memory"] == 0
    assert result["transfer"]["per_seed"]["fresh"] == [0, 1, 0, 0, 0]


def test_extra_holdouts_are_fresh_and_have_matching_sizes() -> None:
    space = old.catalogue()
    first = {t for s in evo.SPLITS for t, _ in evo.cases(space, s)}
    second = {t for s in ("test", "transfer") for t, _ in evo.cases(space, s, replicate=True)}
    assert not first & second
    assert len(second) == 3840


def test_inheritance_changes_only_the_parent_and_never_replaces_with_worse() -> None:
    calls = []

    def patch(parent, seed):
        calls.append((parent, seed))
        return (str(int(parent[0]) + 1), "0")

    def hits(program):
        return 2 if program[0] == "2" else 1 if program[0] == "1" else 0

    run = evo.mutate_search(("0", "0"), hits, 1, patch)
    assert len(run["memory"]) == len(run["fresh"]) == 33
    assert evo.best(run["memory"]) == ("2", "0")
    assert evo.best(run["fresh"]) == ("1", "0")
    assert all(calls[j][1] == calls[j + 1][1] for j in range(0, len(calls), 2))
    assert calls[-1][0] == ("2", "0")
    assert calls[-2][0] == ("0", "0")


def test_seeded_mutations_are_reproducible_expressions() -> None:
    start = ("n * (c - 1) + t", "c*t")
    population = [evo.mutate(start, i) for i in range(100)]
    assert population == [evo.mutate(start, i) for i in range(100)]
    assert len(set(population)) > 20
    for p in population:
        evo.validate(p)


def test_invalid_initial_program_uses_same_first_index_fallback_without_resampling() -> None:
    def assess(program):
        evo.validate(program)
        return 1

    for reply in ({}, {"primary": "c // (t+1)", "secondary": "c"}):
        rows = evo.mutate_search(evo.initial(reply), assess, 2)
        assert rows["fresh"][0]["program"] == rows["memory"][0]["program"] == evo.FALLBACK


def test_frozen_confirmation_cannot_reuse_either_holdout_or_prior_tasks() -> None:
    space = old.catalogue()
    used = {t for block in range(32) for tasks in old.partition(space, block) for t in tasks}
    for s in ("test", "transfer"):
        for second in (False, True):
            used.update(t for t, _ in evo.cases(space, s, replicate=second))
    for s in ("test", "transfer"):
        data = evo.confirmation_cases(space, s)
        targets = {t for t, _ in data}
        assert len(targets) == len(data) == 1320
        assert not used & targets
        used.update(targets)
