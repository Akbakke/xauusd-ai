from copy import deepcopy

import pytest

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as route


@pytest.mark.parametrize("stage,updates", ((route.YEAR_WARM, 3), (route.YEAR_COLD, 1)))
def test_year_boundary_launcher_and_power_scope(stage, updates, monkeypatch):
    plan = {
        "schema_version": route.SCHEMA, "name": stage.name, "role": stage.role,
        "output_root": str(stage.root), "routing": route.METHOD, "scope": route._scope(stage),
        "output_names": stage.outputs, "execution": route._execution(stage),
        "maximum_invocations": 1, "scientific_fit_authorized": False, "TEST_authorized": False,
    }
    assert stage.updates == updates
    assert plan["scope"]["warm_batch_order"] == [0, 1476, 1477]
    assert plan["scope"]["replay_batch_order"] == [1477]
    monkeypatch.setattr(route.host, "read", lambda _: plan)
    assert route.launch_facts(stage.plan, "a" * 64) == (stage.role, 900, 870)
    for key, val in (("GPU_MAX_POWER_LIMIT_W", 160), ("GPU_MAX_POWER_DRAW_W", 210),
                     ("MAX_WALL_SECONDS", 900), ("MODEL_MAX_WALL_SECONDS", 870)):
        monkeypatch.setenv("GX1_TRAINER_" + key, str(val))
    monkeypatch.setattr(route.guards, "_signed_cuda_power_limit_proof",
                        lambda bound, target: {"signed": target, "role": bound["plan_value"]["role"]})
    proof = route.guards.require_whole_h1_year_boundary_power_proof
    assert proof({"plan_value": plan}) == {"signed": 160, "role": stage.role}
    for section, key, value in (("scope", "warm_batch_order", [0, 1477, 1476]),
                                ("scope", "replay_batch_order", [1476, 1477]),
                                ("scope", "optimizer_updates", updates + 1)):
        changed = deepcopy(plan)
        changed[section][key] = value
        with pytest.raises(RuntimeError, match="YEAR_BOUNDARY_EXACT_SIGNED_RESOURCE_SCOPE"):
            proof({"plan_value": changed})
    monkeypatch.setenv("GX1_TRAINER_GPU_MAX_POWER_LIMIT_W", "200")
    with pytest.raises(RuntimeError, match="YEAR_BOUNDARY_EXACT_SIGNED_RESOURCE_SCOPE"):
        proof({"plan_value": plan})
