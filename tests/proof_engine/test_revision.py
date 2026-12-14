"""Generated programs are data, never executable Python."""

from itertools import product
from math import lcm

import pytest

from autonomous_discovery.proof_engine.revision import (
    BASE,
    Dictionary,
    compile_program,
    first_error,
    predict,
)

SHIFT = "sum_of(4, 12, [n % d == 0 for d in range(1, 17)], [(n+1) % d == 0 for d in range(1, 17)])"


def test_model_can_add_generated_features_and_keep_previous_ones() -> None:
    old = Dictionary(compile_program(BASE), 64)
    revised = Dictionary(compile_program(SHIFT), 64)
    for delta in (0, 1):
        ys = [int((n + delta) % 5 == 0) * 4 for n in range(1, 65)]
        assert (old.fit(ys) is None) == bool(delta)
        fit = revised.fit(ys)
        assert fit is not None
        assert all(predict(fit, n) == int((n + delta) % 5 == 0) * 4 for n in range(1, 201))
    assert old.fit([0] * 64) == ()
    assert old.fit([13] * 64) is None
    assert old.fit([sum(n % j == 0 for j in (1, 2, 3, 5)) for n in range(1, 65)]) is None


@pytest.mark.parametrize(
    "source",
    [
        "open('bad')",
        BASE + "; import os",
        BASE.replace("n %", "f(n) %"),
        BASE.replace("d == 0", "n == 0"),
        BASE.replace("17", "10000000"),
        BASE.replace("n %", "n**n %"),
        BASE.replace("== 0", "== n"),
        BASE.replace("range", "__import__"),
        BASE.replace("n %", "n.real %"),
        BASE.replace("n %", "n % 2 %"),
        BASE.replace("n %", "(x := n) %"),
        BASE.replace("3,", "True,"),
        BASE.replace("1, 17", "0, 17"),
    ],
)
def test_reject_programs_outside_the_bounded_language(source: str) -> None:
    with pytest.raises(ValueError):
        compile_program(source)


def test_polynomial_atoms_are_periodic_and_scoring_finds_far_witnesses() -> None:
    model = compile_program("sum_of(3, 9, [(n*n + d) % (d+1) == 1 for d in range(2, 9)])")
    assert any(a.period == 7 for a in model.atoms)
    assert all(a.period != 8 for a in model.atoms)  # No square is 2 modulo 8.
    for a in model.atoms:
        for n in range(1, 80):
            d = a.period - 1
            assert a.at(n) == ((n * n + d) % (d + 1) == 1)
    for a, b in product(model.atoms, repeat=2):
        law = ((a, 1), (b, 2))
        ys = (0, 1, 2, 1)
        want = next(
            (
                n
                for n in range(1, lcm(4, a.period, b.period) + 1)
                if predict(law, n) != ys[(n - 1) % 4]
            ),
            None,
        )
        assert first_error(law, ys) == want
    assert first_error((), (0,) * 510 + (9,)) == 511
    assert first_error((), (0,)) is None
