import pytest


@pytest.mark.integration
def test_universal_filter_rejects_overfit_and_handles_boolean_rules() -> None:
    from autonomous_discovery.guard_trial import prove
    from autonomous_discovery.proof_engine.probe_guard import Guard

    names = ["room < pending + degree or last < width", "room <= degree", "room + 1 < degree"]
    evidence = prove([Guard.parse(x) for x in names])
    assert evidence == [True, False, True]
