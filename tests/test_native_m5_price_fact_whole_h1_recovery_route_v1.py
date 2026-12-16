from copy import deepcopy

import pytest

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as route


DIGEST = "a" * 64


def _plan(stage):
    return {
        "schema_version": route.SCHEMA, "name": stage.name, "role": stage.role,
        "output_root": str(stage.root), "routing": route.METHOD, "scope": route._scope(stage),
        "output_names": stage.outputs, "execution": route._execution(stage),
        "maximum_invocations": 1, "scientific_fit_authorized": True, "TEST_authorized": False,
    }


def test_recovery_uses_the_same_scientific_recipe_with_one_lower_configured_ceiling(monkeypatch):
    original, recovery = route.SCI, route.SCI002
    assert route._scope(original) == route._scope(recovery)
    assert original.outputs == recovery.outputs
    assert original.updates == recovery.updates == 3694
    assert original.limits["GPU_MAX_POWER_LIMIT_W"] == 200
    assert recovery.limits == {**original.limits, "GPU_MAX_POWER_LIMIT_W": 160}
    assert recovery.limits["GPU_MAX_POWER_DRAW_W"] == 210
    assert recovery.context.previous_terminal == original.context.previous_terminal

    for stage in (original, recovery):
        plan = _plan(stage)
        monkeypatch.setattr(route.host, "read", lambda _: plan)
        assert route._launch_stage(stage.plan, DIGEST) is stage
        assert route.launch_facts(stage.plan, DIGEST) == ("scientific", 45030, 45000)
    with pytest.raises(ValueError, match="EXACT_SIGNED_LAUNCHER_PLAN"):
        route.launch_facts(original.plan, DIGEST)
    plan["execution"] = route._execution(original)
    with pytest.raises(ValueError, match="EXACT_SIGNED_LAUNCHER_PLAN"):
        route.launch_facts(recovery.plan, DIGEST)


@pytest.mark.parametrize("active", [False, True])
def test_recovery_requires_both_exact_lane_ownership_and_closed_original(active):
    original, recovery = route.SCI, route.SCI002
    binding = {"path": str(recovery.plan), "sha256": DIGEST}
    authorization_flags = ("training_authorized", "execution_authorized", "research_fit_authorized",
                           "scientific_fit_authorized")
    original_lane = {
        **dict.fromkeys(authorization_flags, False), "state": "FAILED_CONSUMED",
        "TEST_authorized": False, "relaunch_allowed": False, "remaining_invocations": 0,
        "guard_stop": route.boot.WHOLE_H1_SCI_RECOVERY_STOP, "claim": route.boot.WHOLE_H1_SCI_RECOVERY_CLAIM,
        "failed_FINAL_receipt": route.boot.WHOLE_H1_SCI_RECOVERY_FINAL,
        "terminal": None, "result": None, "checkpoint_count": 0,
    }
    recovery_lane = {
        **dict.fromkeys(authorization_flags, active), "plan": binding,
        "state": "ACTIVE" if active else "PREPARED", "TEST_authorized": False,
        "relaunch_allowed": False, "remaining_invocations": 1,
    }
    owners = {"active_stage": recovery.key if active else None, "active_plan": binding if active else None,
              "prepared_plan": None if active else binding}
    policy = {
        **{key: active and key in {"training_enabled", "full_epoch_training_allowed"} for key in route.host.FLAGS},
        "tf32_allowed": False, original.key: original_lane, recovery.key: recovery_lane,
        "current_work": {**owners, "latest_terminal": recovery.context.previous_terminal,
                         "direction_low_adverse_work": {**owners, original.key: original_lane,
                                                        recovery.key: recovery_lane, "TEST_authorized": False}},
    }
    plan = {**_plan(recovery), "previous_terminal": recovery.context.previous_terminal}
    assert route.policy_binding(recovery, policy, plan, binding, active=active) is recovery_lane
    for key, value in (("remaining_invocations", 1), ("execution_authorized", True), ("failed_FINAL_receipt", None)):
        changed = deepcopy(policy)
        changed[original.key][key] = value
        changed["current_work"]["direction_low_adverse_work"][original.key][key] = value
        with pytest.raises(ValueError, match="EXACT_CONSUMED_SCI001"):
            route.policy_binding(recovery, changed, plan, binding, active=active)


def test_recovery_profile_requires_the_same_boot_device_and_restored_disk(monkeypatch):
    stage = route.SCI002
    path = stage.sidecar("_160W_PROFILE.json")
    binding = {"path": str(path), "sha256": DIGEST}
    runtime = {"physical_windows_boot_id": 75, "gpu": {"uuid": "GPU-bound"}}
    proof = {"schema_version": "gx1_whole_h1_recovery_160w_profile_v1",
             "status": "PASS_SCOPED_LIVE_160W_BASELINE_ON_DISK_RESTORED",
             "configured_power_limit_w": 160, "original_disk_configuration_restored": True,
             "physical_windows_boot_id": 75, "gpu_uuid": "GPU-bound"}
    monkeypatch.setattr(route.host, "file_ref", lambda _: binding)

    def read(ref, expected_path):
        assert ref == binding and expected_path == path
        return proof

    monkeypatch.setattr(route.host, "read", read)
    assert route._recovery_profile(stage, runtime) == binding
    for key, value in (("physical_windows_boot_id", 74), ("gpu_uuid", "GPU-other"),
                       ("configured_power_limit_w", 200), ("original_disk_configuration_restored", False)):
        previous = proof[key]
        proof[key] = value
        with pytest.raises(ValueError, match="EXACT_RECOVERY_HARDWARE_PROFILE"):
            route._recovery_profile(stage, runtime)
        proof[key] = previous
