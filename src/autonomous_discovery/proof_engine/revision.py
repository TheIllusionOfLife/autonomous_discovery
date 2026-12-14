"""Compile small hypothesis generators into finite periodic indicator tables."""

import ast
from dataclasses import dataclass
from operator import add, mul, sub

import numpy as np

BASE = "sum_of(3, 12, [n % d == 0 for d in range(1, 17)])"


@dataclass(frozen=True)
class Atom:
    period: int
    residues: tuple[int, ...]

    def at(self, n: int) -> bool:
        return n % self.period in self.residues


type Rule = tuple[tuple[Atom, int], ...]


@dataclass(frozen=True)
class Program:
    terms: int
    mass: int
    atoms: tuple[Atom, ...]


def _integer(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 513:
        return node.value
    raise ValueError("Expected a bounded integer literal")


def _poly(node: ast.AST, d: int, n: int | None = None) -> int:
    match node:
        case ast.Constant():
            return _integer(node)
        case ast.Name(id="n") if n is not None:
            return n
        case ast.Name(id="d"):
            return d
        case ast.UnaryOp(op=ast.USub(), operand=x):
            return -_poly(x, d, n)
        case ast.BinOp(left=x, op=op, right=y) if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
            fn = {ast.Add: add, ast.Sub: sub, ast.Mult: mul}[type(op)]
            return fn(_poly(x, d, n), _poly(y, d, n))
    raise ValueError("Expected an integer polynomial in the allowed variables")


def _family(node: ast.AST) -> list[Atom]:
    match node:
        case ast.ListComp(
            elt=ast.Compare(
                left=ast.BinOp(left=poly, op=ast.Mod(), right=divisor),
                ops=[ast.Eq()],
                comparators=[rhs],
            ),
            generators=[
                ast.comprehension(
                    target=ast.Name(id="d"),
                    ifs=[],
                    is_async=0,
                    iter=ast.Call(func=ast.Name(id="range"), args=[start, stop], keywords=[]),
                )
            ],
        ):
            lo, hi = _integer(start), _integer(stop)
        case _:
            raise ValueError("Expected a list of modular equalities generated over d")
    if lo >= hi:
        raise ValueError("Empty index range")
    atoms = []
    for d in range(lo, hi):
        period = _poly(divisor, d)
        target = _poly(rhs, d)
        if not 1 <= period <= 512:
            raise ValueError("Invalid modulus")
        residues = tuple(n for n in range(period) if _poly(poly, d, n) % period == target)
        if residues:
            atoms.append(Atom(period, residues))
    return atoms


def compile_program(source: str) -> Program:
    """Interpret only whitelisted syntax. Never eval, import or run generated code."""
    if not isinstance(source, str) or len(source) > 800 or not source.isascii():
        raise ValueError("Invalid program text")
    try:
        expr = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid syntax") from exc
    if sum(1 for _ in ast.walk(expr)) > 160:
        raise ValueError("Program too large")
    match expr:
        case ast.Call(func=ast.Name(id="sum_of"), args=[size, mass, *families], keywords=[]):
            terms, weight = _integer(size), _integer(mass)
        case _:
            raise ValueError("Expected sum_of")
    if not (1 <= terms <= 32 and 1 <= weight <= 64 and 1 <= len(families) <= 4):
        raise ValueError("Program exceeds resource limits")
    atoms = tuple(dict.fromkeys(a for family in families for a in _family(family)))
    if not atoms:
        raise ValueError("No nonzero features")
    return Program(terms, weight, atoms)


class Dictionary:
    """Common decoder for every proposal. Prefer broad, then earlier, feasible atoms."""

    def __init__(self, program: Program, horizon: int) -> None:
        if horizon < 1:
            raise ValueError("Missing measurements")
        self.program = program
        self.horizon = horizon
        x = np.arange(1, horizon + 1)
        matrix = np.array([np.isin(x % a.period, a.residues) for a in program.atoms])
        self.order = np.argsort(-matrix.sum(axis=1), kind="stable")
        self.columns = matrix[self.order]

    def fit(self, values: list[int]) -> Rule | None:
        if len(values) != self.horizon or min(values) < 0:
            raise ValueError("Invalid measurement vector")
        remaining = self.program.mass
        if max(values) > remaining:
            return None
        residual = np.array(values)
        rule = []
        for index, mask in zip(self.order, self.columns, strict=True):
            if not residual.any():
                return tuple(rule)
            if not mask.any() or len(rule) == self.program.terms:
                break
            coefficient = int(residual[mask].min())
            if coefficient:
                remaining -= coefficient
                if remaining < 0:
                    return None
                residual[mask] -= coefficient
                rule.append((self.program.atoms[index], coefficient))
        return None if residual.any() else tuple(rule)


def predict(rule: Rule, n: int) -> int:
    return sum(w for atom, w in rule if atom.at(n))


def first_error(rule: Rule, cycle: tuple[int, ...]) -> int | None:
    """The difference is annihilated by the product of (shift^period - 1)
    over the target and all atoms. Its monic recurrence has order at most the
    sum of these periods, so that many initial zeros imply equality forever.
    """
    if not cycle:
        raise ValueError("Missing reference cycle")
    bound = len(cycle) + sum(a.period for a, _ in rule)
    return next(
        (n for n in range(1, bound + 1) if predict(rule, n) != cycle[(n - 1) % len(cycle)]), None
    )
