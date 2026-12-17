import pytest

from autonomous_discovery.nullity_trial import (
    census,
    fixed_witnesses,
    verify_packing,
)


def test_fixed_certificate_counts_distinct_witness_pairs() -> None:
    # Exact multiplicative order ensures both pulses are realizable.
    for m in (15, 24, 32, 48, 60):
        pairs = fixed_witnesses(m)
        assert verify_packing(m, pairs) == len(pairs) > 0
        with pytest.raises(ValueError):
            verify_packing(m, [*pairs, pairs[0]])
    with pytest.raises(ValueError):
        verify_packing(15, [(4, 5)])  # the second order must still have degree 4


def test_complete_census_checks_constant_and_loose_degree_ceiling() -> None:
    report = census(7)
    assert report["tested"] == 128 and report["distinct_laws"] < 128
    assert report["budget"] == 7
    assert report["queries"]["min"] == 4
    assert report["queries"]["max"] <= 127
    assert sum(report["histogram"].values()) == 128
    assert all(0 < n < 128 for n in report["worst"]["probes"])


def test_finite_gap_uses_a_uniform_upper_and_realizable_lower() -> None:
    from autonomous_discovery.nullity_trial import adaptive_upper

    assert adaptive_upper(60) == 92
    assert verify_packing(60, fixed_witnesses(60)) == 98
    for m in range(1, 9):
        assert census(m)["queries"]["max"] <= adaptive_upper(m)
    with pytest.raises(ValueError):
        adaptive_upper(0)


def test_paired_census_counts_only_independently_certified_savings() -> None:
    report = census(9)
    assert report["pruned"]["certified"] == report["tested"] == 512
    assert 0 < report["pruned"]["improved"] < report["tested"]
    assert report["pruned"]["queries"]["mean"] < report["queries"]["mean"]
    assert report["pruned"]["queries"]["max"] <= report["queries"]["max"]


def test_scan_order_upper_counts_only_affordable_roots() -> None:
    from autonomous_discovery.nullity_trial import adaptive_upper

    for m in range(1, 11):
        pruned = adaptive_upper(m, prune=True)
        assert census(m)["pruned"]["queries"]["max"] <= pruned <= adaptive_upper(m)
    assert adaptive_upper(60, prune=True) < 92
