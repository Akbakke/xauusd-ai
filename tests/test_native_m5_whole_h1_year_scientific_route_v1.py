from copy import deepcopy

import pytest

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as route


@pytest.mark.parametrize("stage", (route.YEAR_EARLIER, route.YEAR_REPEAT,
                                   route.FIVE_SIDE_YEAR_EARLIER, route.FIVE_SIDE_YEAR_REPEAT))
def test_exact_year_scientific_launch_and_power_limits(stage, monkeypatch):
    plan = {
        "schema_version": route.SCHEMA, "name": stage.name, "role": stage.role,
        "output_root": str(stage.root), "routing": route._method(stage), "scope": route._scope(stage),
        "output_names": stage.outputs, "execution": route._execution(stage),
        "maximum_invocations": 1, "scientific_fit_authorized": True, "TEST_authorized": False,
    }
    monkeypatch.setattr(route.host, "read", lambda _: plan)
    assert route.launch_facts(stage.plan, "a" * 64) == ("scientific", 45030, 45000)
    assert stage.updates == 5171 and stage.outputs[-1] == "FINAL005171_RECEIPT.json"
    for key, value in (("GPU_MAX_POWER_LIMIT_W", 160), ("GPU_MAX_POWER_DRAW_W", 210),
                       ("MAX_WALL_SECONDS", 45030), ("MODEL_MAX_WALL_SECONDS", 45000)):
        monkeypatch.setenv("GX1_TRAINER_" + key, str(value))
    monkeypatch.setattr(route.guards, "_signed_cuda_power_limit_proof", lambda _, target: target)
    proof = route.guards.require_whole_h1_year_scientific_power_proof
    assert proof({"plan_value": plan}) == 160
    for key, value in (("optimizer_updates", 3694), ("year_arm", "wrong"), ("frozen_TRAIN_scoring_rows", 496275)):
        wrong = deepcopy(plan)
        wrong["scope"][key] = value
        with pytest.raises(RuntimeError, match="YEAR_SCIENTIFIC_EXACT_SIGNED_RESOURCE_SCOPE"):
            proof({"plan_value": wrong})

    if stage.five_side_year:
        assert plan["scope"]["frozen_TRAIN_scoring_rows"] == 70922
        assert plan["scope"]["prefix_price_optimizer_updates"] == 1477
        assert "PREFIX_2025.npz" in stage.outputs and "FINAL_2025.npz" in stage.outputs
        wrong = deepcopy(plan)
        wrong["scope"]["certified_side_supervision"] = ["H1"]
        with pytest.raises(RuntimeError, match="YEAR_SCIENTIFIC_EXACT_SIGNED_RESOURCE_SCOPE"):
            proof({"plan_value": wrong})


def test_five_side_recovery_uses_only_the_remaining_exact_scope(monkeypatch):
    stage = route.FIVE_SIDE_YEAR_RESUME
    scope = route._scope(stage)
    assert stage.updates == 3694
    assert scope["restored_logical_cursor"] + scope["optimizer_updates"] == scope["logical_total_optimizer_updates"] == 5171
    assert "PREFIX001477.pt" not in stage.outputs and "PREFIX_2025.npz" not in stage.outputs
    plan = {"name": stage.name, "role": stage.role, "routing": route._method(stage),
            "scope": scope, "execution": route._execution(stage),
            "scientific_fit_authorized": True, "TEST_authorized": False}
    for key, value in (("GPU_MAX_POWER_LIMIT_W", 160), ("GPU_MAX_POWER_DRAW_W", 210),
                       ("MAX_WALL_SECONDS", 45030), ("MODEL_MAX_WALL_SECONDS", 45000)):
        monkeypatch.setenv("GX1_TRAINER_" + key, str(value))
    monkeypatch.setattr(route.guards, "_signed_cuda_power_limit_proof", lambda _, target: target)
    proof = route.guards.require_whole_h1_year_scientific_power_proof
    assert proof({"plan_value": plan}) == 160
    wrong = deepcopy(plan)
    wrong["scope"]["optimizer_updates"] = 5171
    with pytest.raises(RuntimeError, match="YEAR_SCIENTIFIC_EXACT_SIGNED_RESOURCE_SCOPE"):
        proof({"plan_value": wrong})
