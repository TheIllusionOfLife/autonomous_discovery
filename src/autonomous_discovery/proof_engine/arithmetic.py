"""Synthesize short arithmetic features without built-in families of sequences."""

import ast
from collections.abc import Iterator, Sequence
from hashlib import sha256

import numpy as np

PREFIX = 32
WIDTH = 16
OPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Eq: "==",
    ast.Lt: "<",
}
LEAVES = ("0", "1", "n", "x")


def _apply(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if op == "//" or op == "%":
        fn = np.floor_divide if op == "//" else np.remainder
        return fn(a, b, out=np.zeros_like(a), where=b != 0)
    if op == "==":
        return (a == b).astype(np.int64)
    if op == "<":
        return (a < b).astype(np.int64)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError("Unsupported operation")


def table(source: str, points: Sequence[int]) -> np.ndarray:
    """At most four leaves bounded by 16383, hence products fit in signed int64."""
    if not isinstance(source, str) or not 1 <= len(source) <= 128 or not source.isascii():
        raise ValueError("Invalid expression")
    if not points or min(points) < 1 or max(points) > 16383:
        raise ValueError("Invalid index")
    try:
        root = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid syntax") from exc
    shape = (len(points), WIDTH)
    count = 0

    def visit(node: ast.AST) -> np.ndarray:
        nonlocal count
        match node:
            case ast.Name(id="n"):
                return np.broadcast_to(np.array(points, dtype=np.int64)[:, None], shape)
            case ast.Name(id="x"):
                return np.broadcast_to(np.arange(1, WIDTH + 1, dtype=np.int64), shape)
            case ast.Constant(value=c) if type(c) is int and c in (0, 1):
                return np.full(shape, c, dtype=np.int64)
            case (
                ast.Compare(left=a, ops=[op], comparators=[b]) | ast.BinOp(left=a, op=op, right=b)
            ):
                count += 1
                if count > 3 or type(op) not in OPS:
                    raise ValueError("Outside the expression grammar")
                return _apply(OPS[type(op)], visit(a), visit(b))
        raise ValueError("Expected an arithmetic expression")

    return visit(root)


def enumerate_tables(depth: int) -> Iterator[tuple[str, np.ndarray]]:
    """One shortest representative per training table, sorted by operator count."""
    if depth not in range(4):
        raise ValueError("Invalid operation count")
    seen = set()
    levels: list[list[tuple[str, np.ndarray]]] = []

    def generate(k: int) -> Iterator[tuple[str, np.ndarray]]:
        if k == 0:
            for atom in LEAVES:
                yield atom, table(atom, range(1, PREFIX + 1))
            return
        for i in range(k):
            for left, a in levels[i]:
                for right, b in levels[k - 1 - i]:
                    for op in OPS.values():
                        yield f"({left}{op}{right})", _apply(op, a, b)

    for k in range(depth + 1):
        levels.append([])
        for source, values in generate(k):
            key = sha256(values.tobytes()).digest()
            if key not in seen:
                seen.add(key)
                if k < depth:
                    levels[k].append((source, values))
                yield source, values


def fit(matrix: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerical proposal only. Accept with exact integer reconstruction and bounded mass."""
    coeff = np.linalg.lstsq(matrix, rows.T, rcond=None)[0].T.round()
    bounded = ((0 <= coeff) & (coeff <= WIDTH)).all(axis=1) & (coeff.sum(axis=1) <= WIDTH)
    weights = np.where(bounded[:, None], coeff, 0).astype(np.int64)
    ok = bounded & (weights @ matrix.T == rows).all(axis=1)
    return weights, ok
