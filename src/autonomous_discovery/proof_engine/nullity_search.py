"""Identify n -> deg gcd(f,X^n+1) with only a binary degree ceiling.

The cost is the number of distinct scalar queries. Factoring 2^k-1 is local
computation and may dominate wall time. No free prefix or exact degree is used.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache

from autonomous_discovery.proof_engine.probe_guard import Guard, State, odd_degree
from autonomous_discovery.proof_engine.probe_policy import Policy

type Law = tuple[tuple[int, int], ...]


def _rem(a: int, b: int) -> int:
    while a and a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def nullity(f: int, n: int) -> int:
    """Oracle implementation only. Bit i of f is the coefficient of X^i."""
    if n < 1 or f < 1 or not f & 1:
        raise ValueError("Expected a positive length and constant coefficient one")
    p = 1
    for bit in bin(n)[2:]:
        square = sum(1 << (2 * i) for i in range(p.bit_length()) if p >> i & 1)
        p = _rem(square << int(bit), f)
    p ^= 1
    while p:
        f, p = p, _rem(f, p)
    return f.bit_length() - 1


def value(terms: Law, n: int) -> int:
    return sum(w for d, w in terms if n % d == 0)


def roots(m: int) -> tuple[int, ...]:
    if m < 1:
        raise ValueError("Positive degree ceiling required")
    return tuple((1 << i) - 1 for i in range(m // 2 + 1, m + 1))


@cache
def factors(n: int) -> tuple[int, ...]:
    """Prime factors with multiplicity, by trial division for modest inputs."""
    if n < 1:
        raise ValueError("Positive argument required")
    result = []
    p = 2
    while p * p <= n:
        while n % p == 0:
            result.append(p)
            n //= p
        p = 3 if p == 2 else p + 2
    if n > 1:
        result.append(n)
    return tuple(result)


@dataclass(frozen=True)
class Discovery:
    terms: Law
    probes: tuple[int, ...]
    bound: int

    @property
    def queries(self) -> int:
        return len(self.probes)


def discover(
    m: int,
    observe: Callable[[int], int],
    *,
    prune: bool = False,
    policy: Policy | None = None,
    guard: Guard | None = None,
    trace: list[tuple[State, int]] | None = None,
) -> Discovery:
    """Peel minimal odd orders and all their dyadic contributions.

    For an odd order d the degree k is ord_d(2), with k=1 for d=1.
    First minimize k on the divisor lattice of the scan exponent. Then
    minimize d among the divisors of 2^k-1. This second pass is charged to
    the actual degree k, not to a possibly much larger multiple.
    """
    if (policy is not None or guard is not None or trace is not None) and not prune:
        raise ValueError("Adaptive schedules require budget pruning")
    scan = roots(m)
    limit = scan[-1]
    raw: dict[int, int] = {}
    weights: dict[int, int] = {}
    bound = len(scan) if policy is None else 0
    spent = 0
    exhausted: set[int] = set()
    # Minimum degree first covered at each scan exponent. A degree k occurs
    # precisely at multiples of k. Later scans cannot have a larger budget.
    cheapest: dict[int, int] = {}
    if prune and policy is None:
        for k in range(1, m + 1):
            cheapest.setdefault(k * (m // (2 * k) + 1), k)

    def remaining(n: int) -> int:
        if prune and (spent == m or any(q % n == 0 for q in exhausted)):
            return 0
        state = None
        if n not in raw:
            if n % 2 == 0 and (guard is not None or trace is not None):
                # Only the doubling loop asks even queries. The previous layer
                # has just been peeled and odd rows never contain an even layer.
                prev = n // 2
                scale = prev & -prev
                degree = odd_degree(prev // scale, m)
                pending = max(
                    (
                        y - sum(w for d, w in weights.items() if q % d == 0)
                        for q, y in raw.items()
                        if q % 2
                    ),
                    default=0,
                )
                state = State(
                    m - spent, pending, degree, weights[prev], degree * max(1, scale // 2)
                )
                if guard is not None and guard(state):
                    if state.possible():
                        raise ValueError(f"unsafe omission at {state}")
                    exhausted.add(n)
                    return 0
            y = observe(n)
            if not 0 <= y <= m:
                raise ValueError("Invalid nullity")
            raw[n] = y
        residual = raw[n] - sum(w for d, w in weights.items() if n % d == 0)
        if residual < 0:
            raise ValueError("Inconsistent measurements")
        if trace is not None and state is not None:
            trace.append((state, residual))
        if prune and not residual:
            exhausted.add(n)
        return residual

    def minimize(start: int, decode: Callable[[int], int]) -> int:
        nonlocal bound
        result = start
        primes = factors(start)
        bound += len(primes)
        for p in reversed(primes) if policy and policy.reverse else primes:
            if remaining(decode(result // p)):
                result //= p
        return result

    def mersenne(k: int) -> int:
        return (1 << k) - 1

    def schedule() -> Iterator[int]:
        if policy is None:
            for root in scan:
                if not prune or cheapest[root.bit_length()] <= m - spent:
                    yield root
            return
        scanned = ()
        while (i := policy.choose(m, m - spent, scanned)) is not None:
            yield mersenne(i)
            scanned += (i,)

    for root in schedule():
        if policy is not None:
            bound += 1
        while remaining(root):
            group = (
                root
                if policy and policy.direct
                else mersenne(minimize(root.bit_length(), mersenne))
            )
            while remaining(group):
                d = minimize(group, int)
                # A positive layer at 2^j*d requires all lower layers.
                # Proper odd divisors have already been completely removed.
                while d <= limit and (w := remaining(d)):
                    if d in weights or spent + w > m:
                        raise ValueError("Inconsistent divisor weights")
                    weights[d] = w
                    spent += w
                    d *= 2
                    bound += 1
    return Discovery(tuple(sorted(weights.items())), tuple(raw), bound)
