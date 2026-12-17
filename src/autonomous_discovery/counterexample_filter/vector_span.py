"""Counterexample-guided search over products of finite vector sets."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, combinations, product
from operator import eq, gt, lt
from types import MappingProxyType

from autonomous_discovery.counterexample_filter.pi_span import check_prime, modular_rank

type Factor = tuple[tuple[int, ...], ...]
type Factors = tuple[Factor, ...]

BASE = ("one", "fixed", "size", "nonzero", "rank")
TRANSFORMS = ("sum", "difference")
FEATURES = BASE + tuple(f"{op}_{f}" for op in TRANSFORMS for f in ("size", "rank"))
OPS = {"eq": eq, "lt": lt, "gt": gt}


@lru_cache(maxsize=4096)
def statistics(p: int, s: Factor) -> Mapping[str, int]:
    """Summarize one factor without using labels or any other coordinates."""
    check_prime(p)
    if not s or not s[0] or len(set(s)) != len(s):
        raise ValueError("Expected a nonempty set of distinct positive-dimensional vectors")
    width = len(s[0])
    if any(len(v) != width or any(not 0 <= x < p for x in v) for v in s):
        raise ValueError("Invalid vector width or residue")
    stats = {
        "one": 1,
        "fixed": int(len(s) == 1 and any(s[0])),
        "size": len(s),
        "nonzero": sum(any(v) for v in s),
        "rank": modular_rank(p, s, width),
    }
    for op, sign in zip(TRANSFORMS, (1, -1), strict=True):
        transformed = {
            tuple((a + sign * b) % p for a, b in zip(x, y, strict=True))
            for x, y in product(s, repeat=2)
        }
        stats[f"{op}_size"] = len(transformed)
        stats[f"{op}_rank"] = modular_rank(p, transformed, width)
    return MappingProxyType(stats)


@dataclass(frozen=True)
class Observation:
    p: int
    factors: Factors
    deficit: int

    @property
    def equal(self) -> bool:
        return self.deficit == 0


def measure(p: int, factors: Factors) -> Observation:
    """Compute the actual product rank independently of the candidate rule."""
    if not factors:
        raise ValueError("Expected at least one factor")
    target = sum(statistics(p, s)["rank"] for s in factors)
    vectors = (tuple(chain.from_iterable(v)) for v in product(*factors))
    return Observation(p, factors, target - modular_rank(p, vectors, target))


def examples(
    p: int, width: int, count: int, *, max_size: int | None = None
) -> Iterator[Observation]:
    check_prime(p)
    if min(width, count) < 1 or (max_size is not None and max_size < 1):
        raise ValueError("Expected positive dimensions and set size")
    space = list(product(range(p), repeat=width))
    limit = min(max_size or len(space), len(space))
    subsets = [s for k in range(1, limit + 1) for s in combinations(space, k)]
    for factors in product(subsets, repeat=count):
        yield measure(p, factors)


@dataclass(frozen=True)
class Hypothesis:
    left: str
    op: str
    right: str
    limit: int

    def predict_deficit(self, row: Observation) -> int:
        """Extrapolate a threshold excess to a quantitative dimension loss."""
        stats = (statistics(row.p, s) for s in row.factors)
        count = sum(OPS[self.op](x[self.left], x[self.right]) for x in stats)
        return max(0, count - self.limit)

    def predict(self, row: Observation) -> bool:
        return self.predict_deficit(row) == 0


def parse_proposal(data: object) -> Hypothesis:
    """Only interpret a closed vocabulary of feature comparisons from the model."""
    if not isinstance(data, dict) or set(data) != {"left", "op", "right", "limit"}:
        raise ValueError("Expected one feature comparison")
    if (
        data["left"] not in FEATURES
        or data["right"] not in FEATURES
        or not isinstance(data["op"], str)
        or data["op"] not in OPS
        or type(data["limit"]) is not int
        or data["limit"] < 0
    ):
        raise ValueError("Invalid comparison")
    return Hypothesis(**data)


@dataclass(frozen=True)
class Trial:
    rule: Hypothesis
    counterexample: Observation | None


@dataclass(frozen=True)
class Result:
    trace: list[Trial]

    @property
    def winner(self) -> Hypothesis | None:
        last = self.trace[-1]
        return last.rule if last.counterexample is None else None


def _rules(max_limit: int) -> Iterator[Hypothesis]:
    # First exhaust comparisons of raw features, then allow pairwise transforms.
    for pool in (BASE, FEATURES):
        for left, right in combinations(pool, 2):
            if pool == FEATURES and right in BASE:
                continue
            for op, limit in product(OPS, range(max_limit + 1)):
                yield Hypothesis(left, op, right, limit)


def discover(
    rows: list[Observation], initial: Hypothesis, *, proposals: Iterable[Hypothesis] = ()
) -> Result:
    if not rows:
        raise ValueError("No training observations")
    trace = []
    witnesses = []
    fallback = _rules(max(len(r.factors) for r in rows))
    for rule in chain([initial], proposals, fallback):
        if any(rule.predict(w) != w.equal for w in witnesses):
            continue
        witness = next((r for r in rows if rule.predict(r) != r.equal), None)
        trace.append(Trial(rule, witness))
        if witness is None:
            break
        witnesses.append(witness)
    return Result(trace)
