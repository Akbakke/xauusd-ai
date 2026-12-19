"""Synthetic CURRENT observation of the paired route with retained price-fact history."""

import json
from pathlib import Path

import pytest

from tests.test_collect_gx1_handover_readonly import (
    _price_fact_observation_fixture,
    fixture as fixture,
)


def _passage(repo, role, stage):
    reader, path, policy, _, _ = _price_fact_observation_fixture(repo)
    current = policy["current_work"]
    node = current["direction_low_adverse_work"]
    old = current["latest_terminal"]
    target = repo.parent / stage / "TERMINAL.json"
    target.parent.mkdir()
    target.write_bytes(Path(old["path"]).read_bytes())
    binding = dict(old, path=str(target))
    policy["status"] = "FIRST_PASSAGE_" + role.upper() + "_COMPLETE_NO_ACTIVE_TRAINING"
    for layer in (current, node):
        layer.update(latest_terminal_role="paired_passage_" + role, latest_terminal=binding)
    node[stage.lower()] = policy[stage.lower()] = dict(
        terminal=binding,
        state="COMPLETE_CONSUMED",
        remaining_invocations=0,
        execution_authorized=False,
        TEST_authorized=False,
    )
    path.write_text(json.dumps(policy))
    return reader, path, policy, target


@pytest.mark.parametrize(
    ("role", "stage"),
    [
        ("extension", "M5_FIRST_PASSAGE_EXTEND_20261219_002"),
        ("diagnosis", "M5_FIRST_PASSAGE_DIAGNOSIS_20261219_001"),
        ("gradient", "M5_FIRST_PASSAGE_GRADIENT_20261219_001"),
    ],
)
def test_passage_precedes_historical_price_fact(fixture, monkeypatch, role, stage):
    reader, _, _, target = _passage(fixture, role, stage)
    monkeypatch.setattr(reader, "_current_processes", lambda _: [])
    monkeypatch.setattr(reader, "next_run_readiness", lambda _: pytest.fail("legacy fallback"))
    view = reader.handover_view(reader.current_status(fixture))
    assert "active_price_fact" not in view
    assert view["historical_price_fact"]["initial_acceptance_metadata_verified"] is True
    assert view["active_passage"]["terminal_stage"] == stage.lower()
    assert view["active_passage"]["run_authority"] is False
    assert view["next_run"]["scope"] == "native_m5_first_passage"
    assert view["next_run"]["run_authority"] is False
    assert view["next_run"]["decision"] == "BLOCKED"
    target.write_text("{}")
    with pytest.raises(ValueError, match="CURRENT_TERMINAL_HASH_MISMATCH"):
        reader.current_status(fixture)
    source_only = reader.current_status(fixture, source_only=True)
    assert source_only["active_passage"]["run_authority"] is False
    assert "next_run" not in source_only


@pytest.mark.parametrize("fault", ["role", "mirror", "remaining", "test"])
def test_passage_refuses_unbound_history(fixture, fault):
    name = "M5_FIRST_PASSAGE_EXTEND_20261219_002"
    reader, path, policy, _ = _passage(fixture, "extension", name)
    if fault == "role":
        policy["current_work"]["latest_terminal_role"] = "paired_passage_diagnosis"
    elif fault == "mirror":
        policy[name.lower()] = {}
    elif fault == "remaining":
        policy[name.lower()]["remaining_invocations"] = False
    else:
        policy[name.lower()]["TEST_authorized"] = True
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="CURRENT_PASSAGE_TERMINAL_"):
        reader.current_status(fixture, source_only=True)
