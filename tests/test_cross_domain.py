"""Pre-specified transfer comparisons for three permutation objectives."""

from itertools import permutations

import pytest

from autonomous_discovery import cross_domain as trial


def test_actual_costs_and_reversible_pair_priority() -> None:
    assert trial.route(((3, 0), (0, 4), (0, 0)), (1, 0)) == 12
    # Jobs last 3 and 2 units. Weighted tardiness in this order is 2+6.
    assert trial.tardiness(((3, 2, 2), (2, 3, 3)), (0, 1)) == 8
    raw = b"ABCD" * 10
    pairs = (b"AB", b"BC", b"CD")
    left = trial.pack(raw, pairs, (0, 1, 2))
    right = trial.pack(raw, pairs, (1, 2, 0))
    assert len(left) == 27 and len(right) == 37
    assert trial.unpack(left) == trial.unpack(right) == raw
    for n in (8, 16):
        data, dictionary = trial.corpus(311, n)
        assert len(dictionary) == len(set(dictionary)) == n
        assert trial.unpack(trial.pack(data, dictionary, tuple(reversed(range(n))))) == data


def test_locked_splits_and_exhaustive_reference() -> None:
    sets = [set(trial.seeds(s)) for s in ("train", "select", "test", "large")]
    assert list(map(len, sets)) == [24, 24, 64, 64]
    assert len(set.union(*sets)) == 176
    for name in trial.DOMAINS:
        task = trial.problem(name, 725, 8)
        assert trial.optimum(task) == min(task.cost(p) for p in permutations(range(8)))


def test_every_search_charges_64_moves_and_keeps_a_permutation() -> None:
    for domain in trial.DOMAINS:
        for n in (8, 16):
            task = trial.problem(domain, 500, n)
            for rule in ("g-u", "-u", *trial.MOVES):
                out = trial.solve(task, rule)
                assert sum(out["uses"]) == 64
                assert sorted(out["order"]) == list(range(n))
                assert out["cost"] == task.cost(out["order"]) <= out["initial"]
                if rule not in trial.MOVES:
                    assert min(out["uses"]) >= 1
                assert trial.solve(trial.problem(domain, 500, n), rule) == out
    assert trial.solve(task, "-u")["uses"] == [16] * 4


def test_rules_are_total_and_do_not_see_domain_or_objective() -> None:
    trial.compile_rule("g//(u+1) + w*2 - s + a")
    for code in ("domain", "g/u", "1//s", "cost", "open('x')", "2**40", "1.2", "g//(u-1)"):
        with pytest.raises(ValueError):
            trial.compile_rule(code)


def test_shared_blind_draws_and_feedback_isolation() -> None:
    prompts = []

    def ask(prompt, seed, fields):
        prompts.append((prompt, seed))
        return {"rule": "s" if len(prompts) == 1 else "bad"}

    scores = {d: (lambda p, i=i: 70000 + i) for i, d in enumerate(trial.DOMAINS)}
    runs = trial.proposals(ask, scores, 0)
    assert len(prompts) == 13
    assert all(str(70000 + i) not in prompts[0][0] for i in range(3))
    for i, domain in enumerate(trial.DOMAINS):
        for arm in ("fresh", "memory"):
            rows = runs[domain][arm]
            assert len(rows) == 4 and rows[0] == dict(rule="s", score=70000 + i)
            assert all(row["score"] is None for row in rows[1:])
        assert sum(str(70000 + i) in p for p, _ in prompts) == 3
    for seed in set(s for _, s in prompts[1:]):
        batch = [p for p, s in prompts if s == seed]
        assert len(batch) == 4
        assert sum(p == prompts[0][0] for p in batch) == 1
        assert all(sum(str(70000 + i) in p for i in range(3)) <= 1 for p in batch)


def test_selection_and_six_directed_comparisons() -> None:
    assert trial.winner([dict(rule="bad", score=None)]) == "-u"
    assert trial.winner([dict(rule="a", score=1), dict(rule="g", score=1)]) == "a"
    assert len(trial.DIRECTIONS) == 6
    assert all(a != b for a, b in trial.DIRECTIONS)
    rows = [{"initial": 20, "cost": 15, "optimum": 10}, {"initial": 10, "cost": 10, "optimum": 10}]
    stats = trial.metrics(rows)
    assert stats["solved"] == 1 and stats["at_optimum_initially"] == 1
    assert stats["gap_closed"] == 0.5
    assert stats["reduction"] == 0.125
