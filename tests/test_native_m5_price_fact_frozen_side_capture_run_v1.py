"""Policy guards for the read-only AUX0 capture witness."""

from copy import deepcopy

import pytest

from gx1.audit import native_m5_price_fact_frozen_side_capture_run_v1 as run


def _ref(path, sha="a"):
    return {"path": str(path), "sha256": sha * 64}


def _policy(active):
    binding = _ref(run.PLAN)
    lane = {
        "state": "ACTIVE" if active else "PREPARED",
        "execution_authorized": active,
        "research_fit_authorized": False,
        "TEST_authorized": False,
        "training_authorized": False,
        "remaining_invocations": 1,
        "plan": binding,
    }
    if active:
        lane.update(preflight=_ref(run.PREFLIGHT), SOURCE_backup=_ref(run.SOURCE_RECEIPT))
    owners = {
        "active_plan": binding if active else None,
        "active_stage": run.KEY if active else None,
        "prepared_plan": None if active else binding,
    }
    work = {**owners, "TEST_authorized": False, run.KEY: deepcopy(lane)}
    return {
        **dict.fromkeys(run.CLOSED_FLAGS, False),
        run.KEY: lane,
        "current_work": {
            **owners,
            "latest_terminal": deepcopy(run.PREVIOUS),
            "direction_low_adverse_work": work,
        },
    }, binding


@pytest.mark.parametrize("active", [False, True])
def test_policy_accepts_exact_one_use_no_fit_capture(active):
    policy, binding = _policy(active)
    lane = policy["current_work"]["direction_low_adverse_work"][run.KEY]
    assert run.policy_binding(policy, binding, active=active) == lane


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", "PREPARED"),
        ("execution_authorized", False),
        ("research_fit_authorized", True),
        ("TEST_authorized", True),
        ("training_authorized", True),
        ("remaining_invocations", 0),
        ("remaining_invocations", True),
        ("plan", _ref("/tmp/wrong_plan.json")),
        ("preflight", _ref("/tmp/wrong_preflight.json")),
        ("SOURCE_backup", _ref("/tmp/wrong_source.receipt.json")),
    ],
)
def test_policy_rejects_mirrored_wrong_active_lane(field, value):
    policy, binding = _policy(active=True)
    policy[run.KEY][field] = value
    policy["current_work"]["direction_low_adverse_work"][run.KEY][field] = value
    with pytest.raises(ValueError):
        run.policy_binding(policy, binding, active=True)


@pytest.mark.parametrize("flag", ["training_enabled", "tf32_allowed"])
def test_policy_rejects_any_open_global_flag(flag):
    policy, binding = _policy(active=False)
    policy[flag] = True
    with pytest.raises(ValueError):
        run.policy_binding(policy, binding, active=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [("active_plan", None), ("active_stage", "unrelated"), ("prepared_plan", _ref("/tmp/pending.json"))],
)
def test_policy_rejects_wrong_active_stage_ownership(field, value):
    policy, binding = _policy(active=True)
    policy["current_work"]["direction_low_adverse_work"][field] = value
    with pytest.raises(ValueError):
        run.policy_binding(policy, binding, active=True)


def test_policy_rejects_stale_terminal_or_split_brain_lane():
    policy, binding = _policy(active=False)
    policy["current_work"]["latest_terminal"] = _ref(run.PREVIOUS["path"], "b")
    with pytest.raises(ValueError):
        run.policy_binding(policy, binding, active=False)

    policy, binding = _policy(active=False)
    policy[run.KEY]["extra_top_level_only_field"] = True
    with pytest.raises(ValueError):
        run.policy_binding(policy, binding, active=False)


def test_capture_completion_requires_exact_work_and_no_outcome_load():
    measured = {
        "counts": {"NN_forwards": run.FORWARDS, "provider_packet_gathers": run.FORWARDS, "forward_rows": run.ROWS},
        "exact_backbone_and_up_input_bytes": True,
        "updates": 0,
        "optimizer_constructions": 0,
        "fit_calls": 0,
        "june_outcome_arrays_decoded": 0,
        "cuda_initialized": False,
        "test_data_used": False,
    }
    arrays = {name: range(run.ROWS) for name in ("issue_ns", "source_rows", "hidden")}
    run.require_capture(measured, arrays)
    with pytest.raises(ValueError, match="EXACT_CPU_CAPTURE_WORK"):
        run.require_capture({**measured, "june_outcome_arrays_decoded": 1}, arrays)
    with pytest.raises(ValueError, match="EXACT_CPU_CAPTURE_WORK"):
        run.require_capture(measured, {**arrays, "hidden": range(run.ROWS - 1)})
