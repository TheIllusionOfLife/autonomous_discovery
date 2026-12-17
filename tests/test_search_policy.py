"""Executable search policies, paired search budgets and blinded transfer."""

import numpy as np
import pytest

from autonomous_discovery import probe_evolution as evo
from autonomous_discovery import search_policy as policy


def test_greedy_and_restart_are_exact_previous_searches() -> None:
    def assess(p):
        return len(p[0]) % 13

    start = ("n * (c - 1) + t", "c * t")
    old = evo.mutate_search(start, assess, 3)
    for rule, key in ((policy.GREEDY, "memory"), (policy.RESTART, "fresh")):
        trace = policy.optimize(rule, start, assess, 3)
        assert len(trace) == 33
        assert [(r["program"], r["score"]) for r in trace] == [
            (r["program"], r["score"]) for r in old[key]
        ]


def test_policy_changes_parent_and_edit_count_without_extra_scores() -> None:
    calls = []

    def assess(p):
        calls.append(p)
        return 2

    trace = policy.optimize(("a * -1", "4"), ("1", "0"), assess, 7)
    assert trace[1]["depth"] == 3
    assert trace[2]["parent"] == 1
    assert 1 <= len(calls) <= 33
    assert all(row["parent"] < i for i, row in enumerate(trace[1:], 1))
    for rule in (("score", "1"), ("f", "c"), ("open('x')", "1"), ("f//a", "1")):
        with pytest.raises(ValueError):
            policy.validate(rule)


def test_proposals_receive_only_own_prior_scores_and_consume_invalid_slots() -> None:
    calls = []

    def ask(prompt, seed, fields):
        calls.append((prompt, seed))
        return {"rank": "f", "depth": "2"} if len(calls) == 1 else {}

    runs = policy.propose(ask, lambda p: 719, 1)
    assert len(calls) == 7
    assert "719" not in calls[0][0]
    for i in (1, 3, 5):
        pair = calls[i : i + 2]
        assert pair[0][1] == pair[1][1]
        assert sum("719" in p for p, _ in pair) == 1
        assert sum(p == calls[0][0] for p, _ in pair) == 1
    assert runs["memory"][0] == runs["fresh"][0]
    assert all(len(v) == 4 and v[1]["score"] is None for v in runs.values())


def test_panels_are_independent_and_full_evaluation_charges_six_probes() -> None:
    tables = set()
    for name in policy.DOMAINS:
        for run in range(16):
            fit, test = policy.panels(name, run)
            assert fit[0].shape == test[0].shape == (256, 18)
            assert len(fit[1]) == 48 and len(test[1]) == 256
            for table, data in (fit, test):
                assert {p for _, p in data} == {(0, 1, 2)}
                assert table.tobytes() not in tables
                tables.add(table.tobytes())
        assert np.array_equal(policy.panels(name, 15)[1][0], test[0])
        rows = evo.evaluate(*test, evo.COLLISION)
        assert all(len(set(r["points"])) == 6 for r in rows)
        assert [r["target"] for r in rows] == list(range(256))


def test_selection_freezes_on_validation_only() -> None:
    runs = [
        {arm: [dict(program=(str(i), "1"), score=1)] for arm in ("memory", "fresh")}
        for i in range(4)
    ]
    frozen = policy.freeze(runs, lambda p: int(p[0] == "2"))
    assert frozen["memory"] == frozen["fresh"] == ("2", "1")
    assert (
        policy.freeze(
            [{arm: [dict(program=("bad", ""), score=None)] for arm in ("memory", "fresh")}],
            lambda p: 0,
        )["memory"]
        == policy.GREEDY
    )


def test_secondary_equal_edit_budget_follows_same_steps_until_last_clip() -> None:
    start = policy.STARTS[0]

    def assess(p):
        return len(p[0]) % 11

    for depth, last in ((1, 1), (2, 2), (3, 2)):
        rule = ("f", str(depth))
        full = policy.optimize(rule, start, assess, 61)
        fixed = policy.optimize(rule, start, assess, 61, limit_edits=True)
        assert sum(r["depth"] for r in fixed[1:]) == 32
        assert fixed[-1]["depth"] == last and len(fixed) == 1 + (32 + depth - 1) // depth
        assert [r["program"] for r in fixed[:-1]] == [r["program"] for r in full[: len(fixed) - 1]]


def test_transfer_never_sees_outcomes_on_scoring_panel() -> None:
    train, test = policy.panels("subsets", 12)
    constant = (np.zeros_like(test[0]), test[1])
    left = policy.contest(train, test, 1)(policy.GREEDY)
    right = policy.contest(train, constant, 1)(policy.GREEDY)
    assert left["history"] == right["history"] and left["program"] == right["program"]
    assert right["score"] == 1 and left["score"] > 1


def test_outer_loop_changes_search_rules_not_measurement_programs() -> None:
    def score(rule):
        policy.validate(rule)
        return len(rule[0]) + len(rule[1])

    runs = policy.refine(score, 0)
    assert len(runs["fresh"]) == len(runs["memory"]) == 13
    assert runs["fresh"][:2] == runs["memory"][:2]
    assert runs["fresh"][0]["program"] == policy.PINNED
    assert all(r["parent"] == 0 for r in runs["fresh"][1:])
    for i, row in enumerate(runs["memory"][1:], 1):
        parents = runs["memory"][:i]
        assert parents[row["parent"]]["program"] == evo.best(parents)
    assert runs["memory"] != runs["fresh"]


def test_new_mutation_alphabet_preserves_old_seed_schedule() -> None:
    for seed in range(100):
        assert evo.mutate(policy.STARTS[0], seed) == evo.mutate(
            policy.STARTS[0], seed, leaves=("c", "n", "t", "1", "2")
        )
        policy.validate(evo.mutate(policy.PINNED, seed, leaves=policy.ALPHABET))


def test_paired_budgets_reuse_exact_environments_and_preserve_seed_schedule() -> None:
    assert list(policy.PAIRED) == list(range(32)) + list(range(48, 80))
    for domain in policy.DOMAINS:
        for i in (0, 15, 16, 31, 48, 79):
            assert (
                policy.run_seed(domain, i)
                == 100 + 32 * (i // 16) + 16 * policy.DOMAINS.index(domain) + i % 16
            )
    result = policy.paired_panel("locations", 1)
    assert result["children"]["greedy"] == result["edits"]["greedy"]
    assert result["children"]["rank_only"] == result["edits"]["rank_only"]
    for rule, row in result["children"].items():
        assert row["candidates"] == 32
        assert result["edits"][rule]["edits"] == 32
        assert 0 <= row["score"] <= 256
    assert result["children"]["gemma"]["program"] == list(
        policy.contest(*policy.panels("locations", 1), 117)(policy.PINNED)["program"]
    )


def test_paired_report_aggregates_by_panel_not_target() -> None:
    a = {"score": 100, "edits": 40, "candidates": 32}
    b = {"score": 98, "edits": 32, "candidates": 32}
    result = policy.compare(
        [{"greedy": a, "gemma": b}, {"greedy": b, "gemma": a}, {"greedy": a, "gemma": a}]
    )
    assert result["gemma"] == dict(hits=298, edits=112, candidates=96, wins=1, losses=1)


def test_optimal_identifications_allow_adaptive_branches_and_collapse_aliases() -> None:
    # First feature selects which of the other two questions to ask.
    # No fixed pair can distinguish all four unique secrets.
    values = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 0, 1]])
    assert policy.capacity(values, 0, 0) == 1
    assert policy.capacity(values, 0, 1) == 2
    assert policy.capacity(values, 0, 2) == 4
    assert policy.capacity(values, 2, 0) == 3
    assert policy.capacity(values, 1, 1) == 4
    assert policy.capacity(values, 3, 0) == 4


def test_optimal_identifications_bound_greedy_for_both_domains() -> None:
    for domain in policy.DOMAINS:
        _, test = policy.panels(domain, 0)
        count = sum(r["hit"] for r in evo.evaluate(*test, evo.COLLISION))
        assert count <= policy.capacity(test[0], 3, 3) <= len(np.unique(test[0], axis=0))
