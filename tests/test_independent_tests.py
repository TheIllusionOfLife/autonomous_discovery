"""Compare implementation visibility and generated tests on signed linear rules."""

from autonomous_discovery import independent_tests as study


def test_balanced_fixtures_and_signed_formula_parser() -> None:
    cases = study.tasks()
    assert len(cases) == 32
    for names in study.NAMES:
        rows = [c for c in cases if c.names == names]
        assert len({c.goal for c in rows}) == 16
        for j in range(4):
            flips = [c.goal[j] for c in rows if c.goal[j] != c.draft[j]]
            assert sorted(flips) == [-1, -1, 1, 1]
        for c in rows:
            assert sum(a != b for a, b in zip(c.goal, c.draft, strict=True)) == 1
            assert study.coefficients(study.render(c.draft, names), names) == c.draft
    assert study.coefficients("g + w - a - u", "uwga") == (-1, 1, 1, -1)
    for expr in ("g+w+u", "g+w+w+u", "g+w+u+z", "g+w-u-a+0", "abs(w)+u+g+a", "g+w-u*a", ""):
        assert study.coefficients(expr, "uwga") is None


def test_four_test_slots_are_charged_and_never_silently_corrected() -> None:
    assert study.parse_test(" 1 2 3 0 = -7 ") == ((1, 2, 3, 0), -7)
    assert study.parse_test("1230=+3") == ((1, 2, 3, 0), 3)
    for invalid in ("", "4 2 0 0 = -2", "1111=4 trailing", "-1111=3", "2222=2.1"):
        assert study.parse_test(invalid) is None
    tests = [((1, 0, 0, 0), 1), ((0, 1, 0, 0), -1), None, None]
    assert study.select([None, (-1, -1, -1, -1), (1, -1, -1, -1)], tests) == 2
    assert study.select([None, (1, 1, 1, 1), (1, 1, -1, 1)], tests) == 1
    assert study.select([None, None], tests) is None


def test_generation_order_isolation_and_equal_budgets() -> None:
    seen = []

    def ask(prompt, seed, fields):
        seen.append((prompt, seed, fields))
        if len(fields) > 1:
            return dict.fromkeys(fields, "1 0 0 0 = 1")
        return {"rule": "-u-w-g-a"}

    row = study.generate(ask, study.tasks()[0], 0)
    assert len(seen) == 8 and len(seen[0][2]) == 4
    assert len(row["independent"]) == 4
    assert len({s for p, s, f in seen[1:4]}) == 1
    assert len({s for p, s, f in seen[4:7]}) == 3
    assert seen[6][1] == seen[7][1]
    assert sum("Draft:" in p for p, s, f in seen) == 2
    assert sum("Earlier implementation:" in p for p, s, f in seen) == 1
    assert all("1 0 0 0 = 1" not in p for p, s, f in seen[:6])
    (adaptive,) = [p for p, s, f in seen[6:] if "observed" in p]
    assert "1 0 0 0 = 1" in adaptive and "-u-w-g-a" in adaptive
    assert sum(p == seen[4][0] for p, s, f in seen[6:]) == 1
    assert all("Draft:" not in p and "Earlier implementation:" not in p for p, s, f in seen[4:])


def test_generated_tests_select_without_reference_and_allow_bad_advice() -> None:
    task = study.tasks()[0]
    row = dict(
        both="?",
        draft="-u+w+g+a",
        tests=["1 0 0 0 = -1"] * 4,
        independent=["-u+w+g+a", "u+w+g+a", "bad", "-u+w+g+a"],
        adaptive="u+w+g+a",
    )
    report = study.score(task, row)
    assert report["valid_tests"] == 4 and report["correct_tests"] == 0
    assert report["distinct_candidates"] == 2
    assert report["correct"] == dict(
        both=False,
        draft=False,
        hidden=False,
        mechanical=True,
        generated=False,
        relabeled=True,
        adaptive=False,
        adaptive_mechanical=True,
    )
    assert report["selected"]["generated"] == 0 and report["selected"]["mechanical"] == 1
    assert report["indistinguishable"] == 8


def test_no_test_or_candidate_fallback_manufactures_success() -> None:
    row = dict(both="", draft="", tests=[""] * 4, independent=[""] * 4, adaptive="u+w+g+a")
    report = study.score(study.tasks()[0], row)
    assert report["valid_tests"] == 0 and report["indistinguishable"] == 16
    assert report["selected"]["mechanical"] is None and not report["correct"]["generated"]
    assert report["selected"]["adaptive"] == 3 and report["correct"]["adaptive_mechanical"]


def test_paired_counts_preserve_matched_outcomes_and_both_alphabets() -> None:
    rows = [
        dict(hidden=True, both=True),
        dict(hidden=False, both=True),
        dict(hidden=True, both=False),
        dict(hidden=True, both=False),
    ]
    assert study.compare(rows, "hidden", "both") == dict(wins=2, losses=1, ties=1)


def test_old_prompt_ablation_keeps_draft_and_only_removes_parent_or_rephrases_intent() -> None:
    from autonomous_discovery import prompt_ablation as ab
    from autonomous_discovery import self_check

    for i, task in enumerate(study.tasks()[::2]):
        prompts = ab.prompts(task, i)
        assert len(set(prompts.values())) == 4
        assert all(
            f"Draft expression: {study.render(task.draft, task.names)!r}" in p
            for p in prompts.values()
        )
        assert (
            prompts["original"].replace(
                "Current priority (Python integer arithmetic): g+w-a-u\n", ""
            )
            == prompts["hidden"]
        )
        assert (
            prompts["explicit"].replace(
                "Current priority (Python integer arithmetic): g+w-a-u\n", ""
            )
            == prompts["explicit_hidden"]
        )
        assert "attempts=" in prompts["original"] and "attempts=" not in prompts["explicit"]
        assert prompts["explicit"].count("Raising ") == 4
        assert all("Execution check" not in p for p in prompts.values())
        expected = "".join("I" if s > 0 else "D" for s in task.goal)
        assert self_check.describe(expected) in prompts["original"]
