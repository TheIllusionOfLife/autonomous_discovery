"""Construct the elimination order in NullityRecovery.lean from observations alone."""

from collections import Counter
from collections.abc import Mapping
from functools import cache

from autonomous_discovery.proof_engine.nullity_search import Law, factors


@cache
def _proper(d: int) -> tuple[int, ...]:
    divisors = [1]
    for p, multiplicity in Counter(factors(d)).items():
        divisors = [a * p**j for a in divisors for j in range(multiplicity + 1)]
    return tuple(i for i in divisors if i != d)


def certify(m: int, terms: Law, answers: Mapping[int, int]) -> tuple[int, ...]:
    """Return a sufficient uniqueness certificate or raise ValueError.

    Soundness assumes an underlying nonnegative divisor sum satisfying Model.
    Failure only means this sufficient criterion did not certify the transcript.
    """
    if type(m) is not int or m < 1:
        raise ValueError("Invalid degree ceiling")
    limit = 1 << m
    if any(
        type(q) is not int or not 0 < q < limit or type(y) is not int for q, y in answers.items()
    ):
        raise ValueError("Invalid measurement")
    if any(
        type(d) is not int or d not in answers or type(w) is not int or w <= 0 for d, w in terms
    ):
        raise ValueError("Invalid or unmeasured term")
    weights = dict(terms)
    spare = m - sum(weights.values())
    if len(weights) != len(terms) or spare < 0:
        raise ValueError("Invalid support or budget")

    rows = {q: {d for d in weights if q % d == 0} for q in answers}
    if any(sum(weights[d] for d in row) != answers[q] for q, row in rows.items()):
        raise ValueError("Prediction and answers disagree")
    if spare and any(2 * d < limit and 2 * d not in answers for d in weights):
        raise ValueError("Missing double")
    for k in range(1, spare + 1):
        if not any(q % ((1 << k) - 1) == 0 for q in answers):
            raise ValueError(f"Uncovered degree {k}")

    # A row is cleared when every proposed positive divisor has smaller rank.
    # Any ordering of the currently eligible terms is safe: clearing is monotone.
    order: list[int] = []
    pending = set(weights)

    def covered(e: int, cleared: list[int]) -> bool:
        if any(q % e == 0 for q in cleared):
            return True
        while e % 2 == 0:
            e //= 2
            if e not in weights and any(q % e == 0 for q in cleared):
                return True
        return False

    while pending:
        cleared = [q for q, row in rows.items() if row.isdisjoint(pending)]
        layer = sorted(d for d in pending if all(covered(e, cleared) for e in _proper(d)))
        if not layer:
            raise ValueError("No elimination order")
        order.extend(layer)
        pending.difference_update(layer)
    return tuple(order)
