"""Exercise the matched five-side training path and its launch budget."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_five_side_pair_work_v1 as scout
from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as route
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS
from tests.test_native_m5_price_fact_whole_h1_mechanics_v1 import TRAIN_M, _fixture


def test_joint_step_connects_all_five_and_preserves_unsupported_slot(monkeypatch):
    whole = scout.whole
    model, features, truth, known, up = _fixture()
    model.trainable_named_parameters = model.named_parameters
    model.trainable_parameters = model.parameters
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    monkeypatch.setattr(whole.price, "_price_forward", lambda model, _, take, __: model(features[take]))
    ctx = {"price_statistics": {"fit_cutoff_ns": TRAIN_UPPER_NS, "global_TRAIN_M": TRAIN_M},
           "price_truth": truth, "price_rms": torch.ones(len(PRICE_FACT_HORIZONS), dtype=torch.float64),
           "h1_known": known, "h1_up": up}
    parameters = whole._readout_parameters(model, extra_heads=scout.EXTRA)
    counts = dict.fromkeys(whole.COUNT_KEYS, 0)
    before = dict.fromkeys(scout.EXTRA, 0)
    take = np.arange(len(known))
    d1_parameters = tuple(model.readout.state.side_heads["D1"].parameters())
    for index in range(3):
        all_known = np.repeat(known[:, None], len(scout.TIMEFRAMES), axis=1)
        all_up = np.repeat(up[:, None], len(scout.TIMEFRAMES), axis=1)
        if index == 1:
            d1_state = whole.mechanics._h1_state(optimizer, d1_parameters)
            all_known[:, -1] = all_up[:, -1] = False
        expected = {tf: {"known": int(all_known[:, j].sum()), "UP": int(all_up[:, j].sum()),
                         "DOWN": int((all_known[:, j] & ~all_up[:, j]).sum())}
                    for j, tf in enumerate(scout.TIMEFRAMES) if tf in scout.EXTRA}
        extra_side = {"known": all_known, "up": all_up, "before": before, "expected": expected}
        record = whole._step(model, optimizer, ctx, parameters, take, counts, index=index,
                             h1_before=index, expected_known=int(known.sum()), extra_side=extra_side)
        witness = record["extra_side_gradient_witness"]
        if index == 0:
            assert set(witness) == set(scout.EXTRA)
            assert all(row["shared_projection_gradient_L2"] == 0 for row in witness.values())
        elif index == 1:
            assert set(witness) == set(scout.EXTRA) - {"D1"}
            assert whole.mechanics._h1_state(optimizer, d1_parameters) == d1_state
        else:
            assert witness["D1"]["shared_projection_gradient_L2"] > 0
        before = {tf: before[tf] + int(expected[tf]["known"] > 0) for tf in scout.EXTRA}
    assert counts["optimizer_updates"] == 3 and counts["autograd_grad_calls"] == 8
    assert before == {"M5": 3, "M15": 3, "H4": 3, "D1": 2}


def test_scout_is_single_scientific_continuation():
    stage = route.FIVE_SIDE_SCOUT
    assert stage.five_side_scout and stage.scientific
    assert stage.updates == scout.pair.STOP - scout.pair.START == 256
    assert stage.limits["MAX_WALL_SECONDS"] == 4500


def test_replay_route_locks_repeated_batches_and_disallows_full_epoch(monkeypatch):
    stage = route.FIVE_SIDE_REPLAY
    scope = route._scope(stage)
    assert scope["original_checkpoint_cursor"] == 512
    assert scope["replay_logical_stop_cursor"] == 768
    assert scope["repeated_canonical_fit_batches"] == [256, 512]
    assert scope["new_TRAIN_rows"] == 0
    binding = {"path": str(stage.plan), "sha256": "a" * 64}
    plan = {"schema_version": route.SCHEMA, "name": stage.name, "role": stage.role,
            "output_root": str(stage.root), "routing": route._method(stage), "scope": scope,
            "output_names": stage.outputs, "execution": route._execution(stage),
            "maximum_invocations": 1, "scientific_fit_authorized": True, "TEST_authorized": False,
            "previous_terminal": {"path": "/synthetic/TERMINAL.json", "sha256": "b" * 64}}
    monkeypatch.setattr(route.host, "read", lambda _: plan)
    assert route.launch_facts(stage.plan, binding["sha256"]) == ("scientific", 4500, 4470)
    plan["scope"] = {**scope, "repeated_canonical_fit_batches": [257, 513]}
    with pytest.raises(ValueError, match="EXACT_SIGNED_LAUNCHER_PLAN"):
        route.launch_facts(stage.plan, binding["sha256"])
    plan["scope"] = scope

    lane = {"state": "ACTIVE", "plan": binding, "remaining_invocations": 1, "training_authorized": True,
            "execution_authorized": True, "research_fit_authorized": True, "scientific_fit_authorized": True,
            "TEST_authorized": False, "relaunch_allowed": False}
    active = {"prepared_plan": None, "active_plan": binding, "active_stage": stage.key}
    policy = {
        **{flag: flag == "training_enabled" for flag in route.host.FLAGS},
        "tf32_allowed": False, stage.key: lane,
        "current_work": {**active, "latest_terminal": plan["previous_terminal"],
                         "direction_low_adverse_work": {**active, stage.key: lane, "TEST_authorized": False}},
    }
    assert route.policy_binding(stage, policy, plan, binding, active=True) == lane
    policy["full_epoch_training_allowed"] = True
    with pytest.raises(ValueError, match="EXACT_SCIENTIFIC_TRAIN_ONLY_POLICY"):
        route.policy_binding(stage, policy, plan, binding, active=True)
