"""Generate pair expressions from raw points and request discriminating rank labels."""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import chain, combinations, combinations_with_replacement, product

from autonomous_discovery.counterexample_filter.pi_span import check_prime, modular_rank
from autonomous_discovery.counterexample_filter.vector_span import Factor, Factors
from autonomous_discovery.proof_engine.rank_synthesis import Expression, Sample, Target, synthesize

type Form = tuple[int, int]
type Models = dict[Form, Expression]


def candidates(leaves: int) -> list[Form]:
    """Grow expressions by adding or subtracting x or y, modulo sign and exchange.

    Every +- tree expands to a signed sum of leaves. Swapping x,y or negating
    the entire sum preserves the measured rank, and also preserves the growth rules.
    """
    if leaves < 1:
        raise ValueError("Expected a positive leaf budget")
    found = frontier = {(1, 0)}
    for _ in range(1, leaves):
        new = set()
        for (a, b), (dx, dy) in product(frontier, [(1, 0), (-1, 0), (0, 1), (0, -1)]):
            x, y = a + dx, b + dy
            u, v = sorted((abs(x), abs(y)), reverse=True)
            new.add((u, -v if x * y < 0 else v))
        frontier = new - found
        found = found | frontier
    return sorted(found, key=lambda f: (abs(f[0]) + abs(f[1]), f))


@lru_cache(maxsize=8192)
def _rank(p: int, factor: Factor, a: int, b: int) -> int:
    if (a, b) == (1, 0):
        return modular_rank(p, factor, len(factor[0]))
    vectors = (
        tuple((a * u + b * v) % p for u, v in zip(x, y, strict=True))
        for x, y in product(factor, repeat=2)
    )
    return modular_rank(p, vectors, len(factor[0]))


@dataclass(frozen=True)
class Probe:
    """An unlabeled design. Candidate predictions cannot access the product matrix."""

    p: int
    factors: Factors

    def __post_init__(self) -> None:
        check_prime(self.p)
        if not self.factors:
            raise ValueError("Missing factors")
        for s in self.factors:
            if not s or not s[0] or len(set(s)) != len(s):
                raise ValueError("Expected a nonempty set of vectors")
            if any(len(v) != len(s[0]) or any(not 0 <= x < self.p for x in v) for v in s):
                raise ValueError("Invalid vector width or residue")

    def inputs(self, form: Form) -> Sample:
        def total(a: int, b: int) -> int:
            return sum(_rank(self.p, s, a % self.p, b % self.p) for s in self.factors)

        # The expression grammar reads only a and b. No measured output is present.
        return Sample(total(1, 0), total(*form), 0)

    def predict(self, form: Form, expr: Expression) -> int:
        return expr.evaluate(self.inputs(form))


def query(probe: Probe, *, lifted: bool = False) -> int:
    """Independent oracle. Measure the full matrix, optionally prepending a constant."""
    prefix = (1,) if lifted else ()
    rows = (prefix + tuple(chain.from_iterable(xs)) for xs in product(*probe.factors))
    return modular_rank(probe.p, rows, len(prefix) + sum(len(s[0]) for s in probe.factors))


def panel(p: int, width: int, count: int, cap: int) -> Iterator[Probe]:
    check_prime(p)
    if min(width, count, cap) < 1:
        raise ValueError("Invalid panel dimensions")
    points = list(product(range(p), repeat=width))
    sets = [s for n in range(1, min(cap, len(points)) + 1) for s in combinations(points, n)]
    for factors in product(sets, repeat=count):
        yield Probe(p, factors)


def _data(lifted: bool) -> list[tuple[Probe, int]]:
    return [(q, query(q, lifted=lifted)) for n in (1, 2) for q in panel(2, 2, n, 4)]


def _samples(data: list[tuple[Probe, int]], form: Form) -> list[Sample]:
    return sorted({q.inputs(form)._replace(rank=r) for q, r in data})


def fit(forms: Iterable[Form]) -> Models:
    """Fit a compact law per binary residue class, retaining all integer forms."""
    data = _data(False)
    models = {}
    cache = {}
    for form in forms:
        key = (form[0] % 2, form[1] % 2)
        if key not in cache:
            rows = _samples(data, form)
            if len({row[:2] for row in rows}) != len(rows):
                cache[key] = None
            else:
                cache[key] = synthesize(rows, Target.RANK).expression
        if cache[key] is not None:
            models[form] = cache[key]
    return models


def transfer(form: Form) -> Expression:
    """Freeze the representation and infer a new law for homogeneous coordinates."""
    return synthesize(_samples(_data(True), form), Target.RANK).expression


def design(primes: Iterable[int] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)) -> list[Probe]:
    """Use all unordered pairs of nonempty subsets of the two scalars 0, 1."""
    sets = [((0,),), ((1,),), ((0,), (1,))]
    pairs = list(combinations_with_replacement(sets, 2))
    return [Probe(p, pair) for p, pair in product(primes, pairs)]


def generated_design(models: Models) -> list[Probe]:
    """Choose characteristics from coefficients using the proved pairSpanClass.

    Except at divisors of a nonzero a+b (or a when a+b is zero), each
    transformation is always in its generic case. Add one generic prime too.
    """
    if not models:
        return []
    primes: set[int] = set()
    for a, b in models:
        n = abs(a + b) or abs(a)
        divisor = 2
        while divisor * divisor <= n:
            if n % divisor == 0:
                primes.add(divisor)
                while n % divisor == 0:
                    n //= divisor
            divisor += 1
        if n > 1:
            primes.add(n)
    # The first integer > 1 with no factor in primes must itself be prime.
    fresh = 2
    while any(fresh % p == 0 for p in primes):
        fresh += 1
    return design(sorted(primes | {fresh}))


def choose(models: Models, pool: list[Probe]) -> Probe | None:
    """Minimize the largest surviving vote group, without querying the oracle."""
    best = None
    bound = len(models)
    for probe in pool:
        votes = Counter(probe.predict(f, expr) for f, expr in models.items())
        worst = max(votes.values(), default=0)
        if worst < bound:
            best, bound = probe, worst
    return best


@dataclass(frozen=True)
class Step:
    probe: Probe
    observed: int
    eliminated: list[Form]


@dataclass(frozen=True)
class Result:
    remaining: list[Form]
    steps: list[Step]


def run(
    models: Models, pool: list[Probe], *, active: bool = True, skip_unanimous: bool = False
) -> Result:
    """Compare greedy and ordered selection. Skipping assumes a realizable target."""
    live = dict(models)
    steps = []
    pending = list(pool)
    while len(live) > 1 and pending:
        probe = choose(live, pending) if active else pending[0]
        if probe is None:
            break
        pending.remove(probe)
        predictions = {f: probe.predict(f, expr) for f, expr in live.items()}
        if skip_unanimous and len(set(predictions.values())) == 1:
            continue
        observed = query(probe)
        eliminated = [f for f, value in predictions.items() if value != observed]
        for f in eliminated:
            del live[f]
        steps.append(Step(probe, observed, eliminated))
    return Result(list(live), steps)


@dataclass(frozen=True)
class Plan:
    classes: int
    depth: int
    path: Result


def plan(models: Models, pool: list[Probe]) -> Plan:
    """Minimize worst-case queries over distinguishable prediction signatures.

    Finite exact decision-tree search. The oracle is used only to walk the
    selected path. If all models err, return an empty survivor set.
    """
    if not models:
        raise ValueError("Expected at least one model")
    by_form = {f: tuple(q.predict(f, models[f]) for q in pool) for f in sorted(models)}
    signatures = sorted(set(by_form.values()))
    # Queries giving the same partition are interchangeable in any subtree.
    partitions: dict[frozenset[frozenset[int]], int] = {}
    for j, column in enumerate(zip(*signatures, strict=True)):
        groups: dict[int, set[int]] = {}
        for i, y in enumerate(column):
            groups.setdefault(y, set()).add(i)
        if len(groups) > 1:
            partitions.setdefault(frozenset(map(frozenset, groups.values())), j)

    @cache
    def solve(live: frozenset[int]) -> tuple[int, int]:
        if len(live) <= 1:
            return 0, -1
        options = []
        for groups, j in partitions.items():
            parts = [g & live for g in groups if g & live]
            if len(parts) > 1:
                options.append(
                    (1 + max(solve(part)[0] for part in parts), max(map(len, parts)), j)
                )
        depth, _, index = min(options)
        return depth, index

    live = frozenset(range(len(signatures)))
    depth, j = solve(live)
    remaining = list(by_form)
    steps = []
    while j >= 0:
        observed = query(pool[j])
        eliminated = [f for f in remaining if by_form[f][j] != observed]
        steps.append(Step(pool[j], observed, eliminated))
        remaining = [f for f in remaining if by_form[f][j] == observed]
        live = frozenset(i for i in live if signatures[i][j] == observed)
        _, j = solve(live)
    return Plan(len(signatures), depth, Result(remaining, steps))
