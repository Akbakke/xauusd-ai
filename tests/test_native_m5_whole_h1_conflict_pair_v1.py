"""The projected checkpoint stays a bounded native continuation with disjoint scoring."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as route
from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair


def test_exact_conflict_scout_fit_and_policy_scope():
    stage = route.CONFLICT_SCOUT
    assert route._scope(stage) == {"original_checkpoint_cursor": 256, "baseline_borrowed_cursor": 512,
                                  "optimizer_updates": 256, "TRAIN_score_UTC_issue_months": list(pair.SCORE_MONTHS),
                                  "TRAIN_only": True}
    assert route._method(stage) == pair.METHOD
    assert set(stage.outputs) - set(route.PUBLIC_OUTPUTS) == {
        pair.CAPSULE + ".pt", pair.CAPSULE + "_RECEIPT.json", pair.BASELINE_FORECAST, pair.PROJECTED_FORECAST}
    lane = {"plan": {"name": stage.name}, "state": "ACTIVE", "training_authorized": True,
            "execution_authorized": True, "research_fit_authorized": True, "scientific_fit_authorized": True,
            "TEST_authorized": False, "relaunch_allowed": False, "remaining_invocations": 1}
    node = {stage.key: lane, "prepared_plan": None, "active_plan": lane["plan"], "active_stage": stage.key,
            "latest_terminal": {"sha256": "d" * 64}, "TEST_authorized": False}
    current = {**node, "direction_low_adverse_work": node}
    flags = dict.fromkeys(route.host.FLAGS, False)
    policy = {**flags, "training_enabled": True, "tf32_allowed": False, stage.key: lane, "current_work": current}
    plan = {"previous_terminal": current["latest_terminal"], "scope": route._scope(stage)}
    assert route.policy_binding(stage, policy, plan, lane["plan"], active=True) == lane
    policy["full_epoch_training_allowed"] = True
    with pytest.raises(ValueError, match="EXACT_SCIENTIFIC_TRAIN_ONLY_POLICY"):
        route.policy_binding(stage, policy, plan, lane["plan"], active=True)


def test_later_score_partition_checks_physical_bar_selection_and_maturity(monkeypatch):
    monkeypatch.setattr(pair.whole, "BATCH", 1)
    monkeypatch.setattr(pair, "STOP", 2)
    monkeypatch.setattr(pair, "SCORE_DISTINCT_BARS", 2)
    issue = np.array(["2021-11-08T09:00", "2021-11-09T09:00", "2022-01-05T09:00",
                      "2022-02-07T09:00"], dtype="datetime64[ns]").astype(np.int64)
    source = np.arange(len(issue), dtype=np.int64)
    h1 = pair.bars.H1
    start = np.zeros((len(issue), 5), dtype=np.int64)
    start[:, h1] = issue + 3600_000_000_000
    truth = {"target_start_ns": start, "validity_ns": start + 3600_000_000_000}
    ctx = {"target": {"issue_ns": issue, "source_rows": source, "state_truth": truth},
           "h1_up": np.array([True, False, True, False]), "h1_known": np.ones(len(issue), dtype=np.bool_)}
    control = {"selection_proof": {k: pair.bars.digest(v) for k, v in zip(pair.persist.SELECTED_PROOFS,
                                    (start[:, h1], issue, source), strict=True)}}
    for axis in pair._score_axis(ctx, control):
        np.testing.assert_array_equal(axis, [2, 3])
    truth["validity_ns"][1, h1] = issue[2]
    with pytest.raises(ValueError, match="FIT_LABELS_MATURE_BEFORE_SCORE"):
        pair._score_axis(ctx, control)


def test_registered_cli_accepts_only_exact_conflict_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(route.host, "EVIDENCE", tmp_path)
    stage = route.CONFLICT_SCOUT
    plan = {"name": stage.name, "role": stage.role, "output_root": str(stage.root),
            "schema_version": route.SCHEMA, "routing": pair.METHOD, "scope": route._scope(stage),
            "output_names": stage.outputs, "execution": route._execution(stage),
            "maximum_invocations": 1, "scientific_fit_authorized": True, "TEST_authorized": False}
    stage.plan.write_text(json.dumps(plan))
    assert route.launch_facts(stage.plan, route.host.file_ref(stage.plan)["sha256"]) == ("scientific", 4500, 4470)
    plan["scope"]["optimizer_updates"] *= 2
    stage.plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="EXACT_SIGNED_LAUNCHER_PLAN"):
        route.launch_facts(stage.plan, route.host.file_ref(stage.plan)["sha256"])
