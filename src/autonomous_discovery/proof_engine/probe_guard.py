"""Small typed expressions for deciding whether the next doubling can be omitted."""

import ast
from dataclasses import dataclass
from functools import lru_cache
from operator import add, eq, ge, gt, le, lt
from typing import NamedTuple, Self


class State(NamedTuple):
    room: int
    pending: int
    degree: int
    last: int
    width: int

    def possible(self) -> bool:
        """Necessary conditions, not a test that the next layer actually exists."""
        return self.room >= self.pending + self.degree and self.last >= self.width


@lru_cache(maxsize=4096)
def odd_degree(odd: int, m: int) -> int:
    for k in range(1, m + 1):
        if ((1 << k) - 1) % odd == 0:
            return k
    raise ValueError("Unsupported odd order")


_OPS = {
    ast.Add: ("+", add),
    ast.Lt: ("<", lt),
    ast.LtE: ("≤", le),
    ast.Gt: (">", gt),
    ast.GtE: ("≥", ge),
    ast.Eq: ("=", eq),
    ast.And: ("∧", all),
    ast.Or: ("∨", any),
}


@dataclass(frozen=True)
class Guard:
    # Only validated operator types, field names and small literals survive parsing.
    op: type | str | int
    children: tuple["Guard", ...] = ()

    @classmethod
    def parse(cls, source: str) -> Self:
        if not isinstance(source, str) or not 0 < len(source) <= 160:
            raise ValueError("Expected a short expression")
        try:
            node = ast.parse(source.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ValueError("Invalid expression") from exc

        def build(x: ast.AST, boolean: bool, depth: int) -> Self:
            if depth > 5:
                raise ValueError("Expression too deep")
            if boolean:
                if isinstance(x, ast.BoolOp):
                    return cls(type(x.op), tuple(build(y, True, depth + 1) for y in x.values))
                if isinstance(x, ast.Compare) and len(x.ops) == 1 and type(x.ops[0]) in _OPS:
                    return cls(
                        type(x.ops[0]),
                        tuple(build(y, False, depth + 1) for y in (x.left, *x.comparators)),
                    )
            else:
                if isinstance(x, ast.Name) and x.id in State._fields:
                    return cls(x.id)
                if isinstance(x, ast.Constant) and type(x.value) is int and x.value in (0, 1):
                    return cls(x.value)
                if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add):
                    return cls(
                        ast.Add, tuple(build(y, False, depth + 1) for y in (x.left, x.right))
                    )
            raise ValueError("Invalid operator or operand")

        return build(node, True, 0)

    def __call__(self, state: State) -> bool | int:
        if isinstance(self.op, str):
            return getattr(state, self.op)
        if isinstance(self.op, int):
            return self.op
        fn = _OPS[self.op][1]
        args = (c(state) for c in self.children)
        return fn(args) if self.op in (ast.And, ast.Or) else fn(*args)

    def lean(self) -> str:
        if not self.children:
            return str(self.op)
        sep = " " + _OPS[self.op][0] + " "
        return "(" + sep.join(c.lean() for c in self.children) + ")"
