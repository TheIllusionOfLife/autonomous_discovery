"""Only the arithmetic primitives are built in. The decoder fits integer weights."""

import numpy as np
import pytest

from autonomous_discovery.proof_engine.arithmetic import (
    enumerate_tables,
    fit,
    table,
)


def test_closed_integer_interpreter_and_total_operations() -> None:
    for bad in ["n ** x", "n.__class__", "sum([n])", "2", "n+x+x+x+x", "n < x < 1", "True"]:
        with pytest.raises(ValueError):
            table(bad, [1, 2])
    assert table("n // 0", [1, 3]).tolist() == [[0] * 16] * 2
    assert table("n % x == 0", [1, 6])[1, :7].tolist() == [1, 1, 1, 0, 0, 1, 0]
    assert table("(n < x) * (n + 1)", [2])[0, :3].tolist() == [0, 0, 3]
    assert table("n*n*n*n", [16383])[0, 0] == 16383**4


def test_semantic_search_includes_compound_expressions_and_prunes_duplicates() -> None:
    keys = set()
    for expression, values in enumerate_tables(2):
        assert np.array_equal(table(expression, range(1, 33)), values)
        assert values.tobytes() not in keys
        keys.add(values.tobytes())
    for target in ("n//x", "n%x==0", "(n+1)*x"):
        assert table(target, range(1, 33)).tobytes() in keys
    assert table("(n+1)%x==0", range(1, 33)).tobytes() not in keys


def test_integer_fit_verifies_all_points_and_never_uses_the_suffix() -> None:
    x = table("n // x", range(1, 33))
    y = 3 * x[:, 2] + 7 * x[:, 6]
    weights, ok = fit(x, np.stack([y, y + 1, -y]))
    assert ok.tolist() == [True, False, False]
    assert weights[0].tolist() == [0, 0, 3, 0, 0, 0, 7] + [0] * 9
    assert not fit(2 * x, np.stack([y]))[1].any()
