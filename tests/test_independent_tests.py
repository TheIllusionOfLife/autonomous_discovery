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
