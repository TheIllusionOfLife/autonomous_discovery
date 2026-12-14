"""Check a nonadaptive identification certificate independently of the greedy planner.

A covering integer program supplied the lengths. A fractional packing of pairs
supplied the lower bound, scaled by three. Verification needs no optimizer.
"""

import numpy as np

from autonomous_discovery.doubled_trial import SOURCE, library
from autonomous_discovery.proof_engine.active_arithmetic import LIMIT, Law
from autonomous_discovery.proof_engine.arithmetic import PREFIX

POINTS = [
    455,
    2047,
    5461,
    8191,
    8456,
    9945,
    11481,
    15015,
    16380,
    17391,
    18724,
    22995,
    25389,
    27813,
    28985,
    32766,
    32767,
]

# A fixed schedule must distinguish every listed pair at least once.
PAIRS: list[tuple[Law, Law, int]] = [
    ((), ((255, 8),), 1),
    ((), ((511, 9),), 2),
    ((), ((1023, 10),), 2),
    ((), ((2047, 11),), 3),
    ((), ((4095, 12),), 3),
    ((), ((8191, 13),), 3),
    ((), ((16383, 14),), 3),
    ((), ((32767, 15),), 3),
    (((33, 10),), ((1023, 10),), 1),
    (((43, 14),), ((5461, 14),), 1),
    (((45, 12),), ((585, 12),), 1),
    (((51, 8),), ((255, 8),), 1),
    (((62, 5),), ((62, 5), (124, 5)), 1),
    (((65, 12),), ((195, 12),), 1),
    (((73, 9),), ((511, 9),), 1),
    (((85, 8),), ((255, 8),), 1),
    (((89, 11),), ((2047, 11),), 2),
    (((93, 10),), ((1023, 10),), 1),
    (((127, 14),), ((381, 14),), 1),
    (((151, 15),), ((1057, 15),), 1),
    (((195, 12),), ((1365, 12),), 1),
    (((341, 10),), ((1023, 10),), 1),
    (((381, 14),), ((16383, 14),), 2),
    (((455, 12),), ((1365, 12),), 1),
    (((585, 12),), ((4095, 12),), 1),
    (((819, 12),), ((4095, 12),), 2),
    (((1057, 15),), ((32767, 15),), 3),
    (((1365, 12),), ((4095, 12),), 2),
    (((4681, 15),), ((32767, 15),), 1),
    (((5461, 14),), ((16383, 14),), 2),
]


def verify(points: list[int], pairs: list[tuple[Law, Law, int]]) -> tuple[int, int, int]:
    laws = library(SOURCE)
    if any(type(n) is not int or not PREFIX < n <= LIMIT for n in points):
        raise ValueError("Invalid probe")
    lengths = np.arange(PREFIX + 1, LIMIT + 1)
    values = {}
    for law in laws:
        response = np.zeros_like(lengths)
        for d, w in law:
            response += w * (lengths % d == 0)
        values[law] = response
    indices = np.array(points, dtype=int) - (PREFIX + 1)
    if len({tuple(v[indices]) for v in values.values()}) != len(laws):
        raise ValueError("Schedule leaves a collision")
    total = 0
    loads = np.zeros_like(lengths)
    for a, b, w in pairs:
        if a not in values or b not in values or a == b or type(w) is not int or w < 1:
            raise ValueError("Invalid witness")
        total += w
        if total > np.iinfo(loads.dtype).max:
            raise ValueError("Weight overflow")
        loads += w * (values[a] != values[b])
    capacity = int(loads.max())
    if not capacity or (len(points) - 1) * capacity >= total:
        raise ValueError("Packing does not prove optimality")
    return len(points), total, capacity


if __name__ == "__main__":
    print(verify(POINTS, PAIRS))
