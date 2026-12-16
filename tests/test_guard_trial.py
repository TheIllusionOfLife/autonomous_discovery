import pytest

from autonomous_discovery.guard_trial import evaluate, fit, training
from autonomous_discovery.proof_engine.probe_guard import Guard


def test_feedback_retains_observed_and_abstract_counterexamples() -> None:
    rows = training()
    assert rows and any(t for _, t in rows)
    assert all(s.possible() for s, t in rows if t)
    bad = fit("room >= 1", rows)
    assert bad["rejected"] == "observed" and bad["witness"]["next"] > 0
    assert fit("room >= 1 and degree > 1+1+1+1+1", rows)["rejected"] == "abstract"
    assert fit("import os", rows)["rejected"] == "syntax"
    assert fit("room < degree", rows)["saved"] > 0


def test_evaluation_accounts_for_every_omitted_measurement() -> None:
    r = evaluate(
        8, range(1, 512, 2), {"strong": Guard.parse("room < pending+degree or last < width")}
    )
    assert r["tested"] == 256
    assert r["strong"]["saved"] > 0
    assert r["baseline"] == r["strong"]["total"] + r["strong"]["saved"]
    assert r["strong"]["improved"] > 0
    with pytest.raises(ValueError, match="unsafe"):
        evaluate(8, [5], {"bad": Guard.parse("room > 0")})
