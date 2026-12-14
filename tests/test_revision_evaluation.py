"""The final exam receives frozen programs and never chooses among them."""

from collections import Counter

import pytest

from autonomous_discovery.blind_trial import Case
from autonomous_discovery.proof_engine.revision import BASE
from autonomous_discovery.revision_evaluation import (
    control_sources,
    exam,
    frozen_sources,
    held_out,
)
from autonomous_discovery.revision_trial import ARMS, ROUNDS, WIDTH

GEN = BASE.replace("17", "25")


def test_holdout_cannot_overlap_either_previous_system_size() -> None:
    cases = held_out()
    assert len(cases) == len(set(cases)) == 622
    assert Counter(c.family for c in cases) == {"ring": 512, "permutation": 55, "shifted": 55}
    assert all(c.system[-1] == 10 if c.family == "ring" else len(c.system) == 11 for c in cases)


def test_recompute_winners_without_trusting_tallies_or_rerunning_models() -> None:
    records = {a: [GEN] * WIDTH * ROUNDS for a in ARMS}
    dev = [Case("ring", (0, 1, 3))]
    selected = frozen_sources(records, dev)
    assert selected["scores"] == selected["failures"] == BASE
    assert len(control_sources()) == WIDTH * ROUNDS
    records["scores"].pop()
    with pytest.raises(ValueError):
        frozen_sources(records, dev)


def test_matched_budgets_report_exact_recovery_and_lost_cases() -> None:
    cases = [Case("permutation", (1, 0)), Case("shifted", (1, 0))]
    report = exam({"original": BASE, "mutation": BASE.replace("n %", "(n+1) %")}, cases)
    for horizon in ("64", "256"):
        results = report[horizon]
        assert results["original"]["counts"] == {"exact": 1, "rejected": 1}
        assert results["mutation"]["gained"] == [1]
        assert results["mutation"]["lost"] == [0]
        assert len(results["mutation"]["outputs"]) == len(cases)


def test_local_edits_accumulate_without_changing_the_decoder() -> None:
    from autonomous_discovery.revision_evaluation import edit_search
    from autonomous_discovery.revision_trial import batch

    # One edit cannot cover both a missing residue and the four-term case.
    cases = [Case("permutation", (0, 2, 1, 4, 5, 3, 7, 8, 9, 6)), Case("shifted", (1, 0))]
    rounds = edit_search(batch(cases, 64))
    assert len(rounds) == 2
    assert all(len(r["proposals"]) == 6 for r in rounds)
    assert rounds[0]["winner"]["counts"]["exact"] == 1
    assert rounds[1]["winner"]["counts"]["exact"] == 2
    assert rounds[1]["parent"] == rounds[0]["winner"]["program"]
