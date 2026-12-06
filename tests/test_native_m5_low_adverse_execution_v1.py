"""Synthetic gate/launcher fragments only: no data, model, CUDA or jobs."""
import copy
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import pytest

from gx1.contracts import native_m5_low_adverse_execution_v1 as gate

REPO = Path(__file__).resolve().parents[1]


def fixture(monkeypatch, tmp_path, role="warm", preflight=False):
    monkeypatch.setattr(gate, "EVIDENCE", tmp_path)
    label = "SCI" if role == "scientific" else role.upper()
    name = "M5_LOW_ADVERSE_" + label + "_20261205_001"
    path = tmp_path / (name + "_PLAN.json")
    plan = {"schema_version": gate.SCHEMA, "kind": "native_m5_low_adverse_mean",
            "model_function": gate.MODEL_FUNCTION, "profile": gate.PROFILE,
            "role": role, "name": name, "stage": name.lower(), "output_root": str(tmp_path / name),
            "execution": gate.execution_profile(role), "max_invocations": 1,
            "training_authorized": role != "initial", "M1_used": False, "GC_used": False,
            "TEST_read_allowed": False, "Entry_Exit_broker_orders_spending_promotion_authority": False,
            "limits": gate.required_limits(role), "metadata": {"runtime": {
                "observed_utc": "synthetic-plan-time", "gpu": {"uuid": "synthetic-GPU"},
                "physical_windows_boot_id": 8, "wsl_boot_id": "synthetic-current-boot"}}}
    bound = {"plan_value": plan, "output_root": plan["output_root"], "preflight": preflight,
             "policy": {"path": "/tmp/synthetic_policy.json", "sha256": "b" * 64},
             "payload_guard": {}, "live_runtime": copy.deepcopy(plan["metadata"]["runtime"])}
    bound["live_runtime"]["observed_utc"] = "synthetic-live-time"
    events = []
    def trainer():
        events.append("unchanged_resource_guard")
        return {"synthetic_resource_proof": True}
    def power(value):
        assert value is bound
        events.append("unchanged_signed_NVML_power")
        return {"target_power_limit_w": 200, "exact_power_verified_before_NN": True}
    ctx = {"path": path, "plan": plan, "bound": bound, "events": events, "role": role,
           "trainer": trainer, "power": power, "preflight": preflight}
    sync(ctx)
    return ctx


def sync(ctx):
    ctx["path"].write_text(json.dumps(ctx["plan"], allow_nan=False))
    sha = hashlib.sha256(ctx["path"].read_bytes()).hexdigest()
    ctx["sha"] = sha
    ctx["bound"]["plan"] = {"path": str(ctx["path"]), "sha256": sha}
    ctx["env"] = gate.environment_binding(ctx["path"], sha, ctx["role"])
    ctx["argv"] = [str(REPO / gate.WORKER), "--plan-json", str(ctx["path"]),
                   "--plan-sha256", sha] + (["--preflight"] if ctx["preflight"] else [])


def invoke(ctx, **kwargs):
    params = dict(bound_metadata=ctx["bound"], environ=ctx["env"], argv=ctx["argv"],
                  executable=str(REPO / ".venv/bin/python"), cwd=REPO,
                  trainer_check=ctx["trainer"], power_check=ctx["power"])
    params.update(kwargs)
    return gate.require_execution(ctx["path"], ctx["sha"], ctx["role"], **params)


@pytest.mark.parametrize("role", gate.ROLES)
@pytest.mark.parametrize("preflight", [False, True])
def test_exact_role_metadata_then_unchanged_actual_start_guards(monkeypatch, tmp_path, role, preflight):
    c = fixture(monkeypatch, tmp_path, role, preflight)
    result = invoke(c)
    assert c["events"] == ["unchanged_resource_guard", "unchanged_signed_NVML_power"]
    assert result["actual_start_verified_before_NN"] is True
    assert result["bound_metadata"] is c["bound"]
    assert result["training_authority_granted"] is (role != "initial" and not preflight)
    assert result["scientific_fit_authority_granted"] is (role == "scientific" and not preflight)
    assert result["main_fit_authority_granted"] is False
    if role == "warm":
        assert c["plan"]["limits"]["loss_only_probe_rows"] == 6
        assert c["plan"]["limits"]["loss_only_forward_calls"] == 1
    assert result["optimizer_update_limit"] == {"initial": 0, "warm": 2, "cold": 1, "scientific": 1472}[role]


@pytest.mark.parametrize("change", ["schema", "kind", "profile", "function", "role", "name", "stage", "output",
    "training", "max_bool", "resources", "resource_bool", "M1", "GC", "TEST", "authority",
    "forwards", "rows", "updates", "backward", "head_forward", "head_grad", "SCORE", "HPO", "count_bool"])
def test_bad_plan_stops_before_any_resource_or_power_work(monkeypatch, tmp_path, change):
    c = fixture(monkeypatch, tmp_path)
    p = c["plan"]
    mapping = {"schema": "schema_version", "kind": "kind", "profile": "profile", "function": "model_function",
               "role": "role", "name": "name", "stage": "stage", "output": "output_root"}
    if change in mapping: p[mapping[change]] = "wrong"
    elif change == "training": p["training_authorized"] = False
    elif change == "max_bool": p["max_invocations"] = True
    elif change == "resources": p["execution"]["memory"] = "21G"
    elif change == "resource_bool": p["execution"]["watchdog_interval_seconds"] = True
    elif change in ("M1", "GC", "TEST", "authority"):
        p[{"M1": "M1_used", "GC": "GC_used", "TEST": "TEST_read_allowed",
           "authority": "Entry_Exit_broker_orders_spending_promotion_authority"}[change]] = True
    else:
        key = {"forwards": "NN_forwards", "rows": "forward_rows", "updates": "optimizer_updates",
               "backward": "backward_calls", "head_forward": "loss_only_forward_calls", "head_grad": "loss_only_autograd_grad_calls",
               "SCORE": "SCORE_rows", "HPO": "HPO_trials", "count_bool": "model_constructions"}[change]
        p["limits"][key] = True if change == "count_bool" else p["limits"][key] + 1
    sync(c)
    with pytest.raises(RuntimeError): invoke(c)
    assert c["events"] == []


@pytest.mark.parametrize("change", ["flag", "extra", "python", "cwd", "worker", "sha", "bound", "runtime", "missing_env", "raised_cap", "unknown_env", "mixed_env"])
def test_cli_metadata_and_environment_boundaries(monkeypatch, tmp_path, change):
    c = fixture(monkeypatch, tmp_path)
    args = {}
    if change == "flag": c["argv"][1] = "--plan"
    elif change == "extra": c["argv"].append("--device=cuda")
    elif change == "python": args["executable"] = "/usr/bin/python3"
    elif change == "cwd": args["cwd"] = tmp_path
    elif change == "worker": c["argv"][0] = str(REPO / "gx1/audit/native_m5_full_direction_study_v1.py")
    elif change == "sha": c["path"].write_text("{}")
    elif change == "bound": c["bound"]["preflight"] = True
    elif change == "runtime": c["bound"]["live_runtime"]["physical_windows_boot_id"] = 7
    elif change == "missing_env": c["env"].pop(gate.PREFIX + "_ROLE")
    elif change == "raised_cap": c["env"]["GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB"] = "24576"
    elif change == "unknown_env": c["env"][gate.PREFIX + "_UNBOUND"] = ""
    elif change == "mixed_env": c["env"]["GX1_NATIVE_FULL_DIRECTION_CUDA_SCIENTIFIC"] = "true"
    with pytest.raises(RuntimeError): invoke(c, **args)
    assert c["events"] == []


def test_power_failure_or_false_proof_never_grants_authority(monkeypatch, tmp_path):
    c = fixture(monkeypatch, tmp_path)
    def failed(_): raise RuntimeError("synthetic_power_failure")
    with pytest.raises(RuntimeError): invoke(c, power_check=failed)
    assert c["events"] == ["unchanged_resource_guard"]
    with pytest.raises(RuntimeError): invoke(c, power_check=lambda _: {"target_power_limit_w": 250, "exact_power_verified_before_NN": True})


def test_duplicate_keys_and_symlink_plan_are_rejected(monkeypatch, tmp_path):
    c = fixture(monkeypatch, tmp_path)
    c["path"].write_text('{"kind":1,"kind":2}')
    c["sha"] = hashlib.sha256(c["path"].read_bytes()).hexdigest()
    c["argv"][-1] = c["sha"]
    with pytest.raises(RuntimeError, match="DUPLICATE_JSON_KEY"): invoke(c)
    original = c["path"].with_suffix(".original")
    c["path"].rename(original); c["path"].symlink_to(original)
    with pytest.raises(RuntimeError, match="CANONICAL_PLAN"): invoke(c)
    assert c["events"] == []


def shell_case(tmp_path, role="WARM", change="success"):
    root = tmp_path / "synthetic_evidence"; root.mkdir()
    name = "M5_LOW_ADVERSE_" + role + "_20261205_001"
    path = root / (name + "_PLAN.json"); path.write_text("{}\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    module = gate.MODULE; mode = "trainer"; memory = "20G"
    if change == "sha": sha = "b" * 64
    elif change == "module": module = "gx1.audit.native_m5_full_direction_study_v1"
    elif change == "class": mode = "producer"
    elif change == "memory": memory = "21G"
    elif change == "symlink": path.rename(root / "original"); path.symlink_to(root / "original")
    elif change == "existing_output": (root / name).mkdir()
    args = [str(REPO / ".venv/bin/python"), "-m", module, "--plan-json", str(path), "--plan-sha256", sha]
    if change == "preflight": args += ["--preflight"]
    elif change == "extra": args += ["--extra"]
    elif change == "wrong_flag": args[3] = "--plan"
    fragment = gate.SHELL_INSERTIONS[1][1].replace(str(Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")), str(root))
    prelude = "\n".join(["set -euo pipefail", "REPO_ROOT=" + shlex.quote(str(REPO)),
        "CANONICAL_TRAINER_PYTHON=" + shlex.quote(str(REPO / ".venv/bin/python")),
        "JOB_CLASS=" + mode, "MEM=" + memory, "SWAP=512M", "ATTENDED_SMOKE=false", "CUDA_PRODUCER_GUARD=false",
        "POWER_BENCHMARK_SCOPE_JSON=", "POWER_BENCHMARK_SCOPE_SHA256="])
    code = prelude + "\n" + fragment + "\nconfigure_m5_low_adverse " + shlex.join(args)
    code += '\necho "$NATIVE_M5_LOW_ADVERSE_ROLE/$TRAINER_MAX_WALL_SECONDS/$TRAINER_MODEL_MAX_WALL_SECONDS/$TRAINER_GPU_MAX_MEMORY_USED_MIB/$TRAINER_GPU_MAX_POWER_DRAW_W"\n'
    return subprocess.run(["bash", "-c", code], cwd=REPO, text=True, capture_output=True)


@pytest.mark.parametrize("role", ["INITIAL", "WARM", "COLD", "SCI"])
@pytest.mark.parametrize("change", ["success", "preflight"])
def test_exact_shell_routes_keep_all_hardware_caps(tmp_path, role, change):
    result = shell_case(tmp_path, role, change)
    assert result.returncode == 0, result.stderr
    expected = "scientific/9000/8970" if role == "SCI" else role.lower() + "/900/870"
    assert result.stdout.strip() == expected + "/12288/250"


@pytest.mark.parametrize("change", ["sha", "module", "class", "memory", "symlink", "existing_output", "extra", "wrong_flag"])
def test_bad_shell_routes_fail_before_any_launcher_or_guard(tmp_path, change):
    result = shell_case(tmp_path, change=change)
    assert result.returncode == 75 and "FATAL:" in result.stderr


def test_source_projection_restores_exact_legacy_shell_and_rejects_unscoped_changes():
    source = (REPO / "scripts/gx1_capped_run.sh").read_text()
    # Later launch additions never become accepted by the historical default.
    with pytest.raises(RuntimeError, match="SOURCE_INSERTION"):
        gate.source_projection(source)
    historical = gate._ablation_source_before(source)
    assert hashlib.sha256(historical.encode()).hexdigest() == "98d3c28f09629e76b0c5242588f0daf797b8ea04655767c9b310fd59abca021f"
    restored = gate.source_projection(historical)
    assert hashlib.sha256(restored.encode()).hexdigest() == gate.SHELL_BEFORE_SHA256
    for changed in (historical + "\n", historical.replace("TRAINER_GPU_MAX_MEMORY_USED_MIB=12288", "TRAINER_GPU_MAX_MEMORY_USED_MIB=12289", 1)):
        with pytest.raises(RuntimeError): gate.source_projection(changed)


@pytest.mark.parametrize("change", ["clean", "ambient_true", "ambient_role"])
def test_fresh_outer_shell_rejects_ambient_candidate_authority(change):
    fragment = gate.SHELL_INSERTIONS[0][1]
    prefix = "set -euo pipefail\n"
    if change == "ambient_true": prefix += "GX1_NATIVE_M5_LOW_ADVERSE=true\n"
    elif change == "ambient_role": prefix += "GX1_NATIVE_M5_LOW_ADVERSE_ROLE=warm\n"
    result = subprocess.run(["bash", "-c", prefix + fragment], text=True, capture_output=True, env={"PATH": "/usr/bin:/bin"})
    assert result.returncode == (0 if change == "clean" else 75)


def test_data_dispatch_remains_generic_and_old_worker_is_not_intercepted():
    fragment = gate.SHELL_INSERTIONS[2][1]
    for module, name in [(gate.MODULE, "M5_LOW_ADVERSE_DATA_20261205_001_PLAN.json"),
                         ("gx1.audit.native_m5_full_direction_study_v1", "NATIVE_FULL_DIRECTION_CUDA_WARM_20261204_001_PLAN.json")]:
        code = 'JOB_CLASS=producer\nconfigure_m5_low_adverse(){ exit 99; }\ndispatch(){\n' + fragment + "echo PASSTHROUGH\n}\n"
        code += "dispatch " + shlex.join(["python", "-m", module, "--plan-json", name, "--plan-sha256", "a" * 64])
        result = subprocess.run(["bash", "-c", code], text=True, capture_output=True)
        assert result.returncode == 0 and result.stdout.strip() == "PASSTHROUGH"


@pytest.mark.parametrize("change", ["success", "role", "plan", "sha", "budget", "inactive_plan"])
def test_nested_shell_requires_exact_protected_parent_binding(change):
    state = {"NATIVE_M5_LOW_ADVERSE": "true", "NATIVE_M5_LOW_ADVERSE_ROLE": "warm",
             "NATIVE_M5_LOW_ADVERSE_PLAN_JSON": "/tmp/synthetic_PLAN.json",
             "NATIVE_M5_LOW_ADVERSE_PLAN_SHA256": "a" * 64,
             "TRAINER_MAX_WALL_SECONDS": "900", "TRAINER_MODEL_MAX_WALL_SECONDS": "870",
             "GX1_NATIVE_M5_LOW_ADVERSE": "true", "GX1_NATIVE_M5_LOW_ADVERSE_ROLE": "warm",
             "GX1_NATIVE_M5_LOW_ADVERSE_PLAN_JSON": "/tmp/synthetic_PLAN.json",
             "GX1_NATIVE_M5_LOW_ADVERSE_PLAN_SHA256": "a" * 64,
             "GX1_TRAINER_EXECUTION_MODE": "canonical", "GX1_TRAINER_MAX_WALL_SECONDS": "900",
             "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "870"}
    if change == "role": state["GX1_NATIVE_M5_LOW_ADVERSE_ROLE"] = "cold"
    elif change == "plan": state["GX1_NATIVE_M5_LOW_ADVERSE_PLAN_JSON"] = "/tmp/other.json"
    elif change == "sha": state["GX1_NATIVE_M5_LOW_ADVERSE_PLAN_SHA256"] = "b" * 64
    elif change == "budget": state["GX1_TRAINER_MAX_WALL_SECONDS"] = "9000"
    elif change == "inactive_plan":
        state["NATIVE_M5_LOW_ADVERSE"] = state["GX1_NATIVE_M5_LOW_ADVERSE"] = "false"
    code = "set -euo pipefail\n" + "\n".join(k + "=" + shlex.quote(v) for k, v in state.items())
    result = subprocess.run(["bash", "-c", code + "\n" + gate.SHELL_INSERTIONS[3][1]], text=True, capture_output=True)
    assert result.returncode == (0 if change == "success" else 75)


def test_old_guard_contract_and_runtime_wrapper_remain_byte_exact():
    expected = {"gx1/contracts/gx1_capped_execution_v1.py": "cbd9f2519f9d4bcf41043090fd29f7e1f56d3573d395e1554da93348c0a95db2",
                "scripts/gx1_guarded_trainer_exec.sh": "8d528853c90071daf4b8fa3bbb639d01ef75138767dbdc64e6c80c932ba2a66d"}
    assert all(hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha for path, sha in expected.items())


def ablation_fixture(monkeypatch, tmp_path, role="warm", preflight=False):
    from gx1.audit.native_m5_low_adverse_no_direct_lower_loss_v1 import objective_contract
    c = fixture(monkeypatch, tmp_path, role, preflight)
    c["path"].unlink()
    name = gate.ABLATION_NAMES[role]
    c["path"] = tmp_path / (name + "_PLAN.json")
    c["plan"].update(name=name, stage=name.lower(), output_root=str(tmp_path / name),
                     inputs={"design": copy.deepcopy(gate.ABLATION_DESIGN)})
    c["plan"]["metadata"]["model_contract"] = {
        "loss_variant": gate.ABLATION_LOSS_VARIANT, "training_objective": objective_contract()}
    c["bound"]["output_root"] = c["plan"]["output_root"]
    sync(c)
    return c


@pytest.mark.parametrize("role", gate.ROLES)
@pytest.mark.parametrize("preflight", [False, True])
def test_exact_ablation_keeps_original_limits_and_actual_start_guards(monkeypatch, tmp_path, role, preflight):
    c = ablation_fixture(monkeypatch, tmp_path, role, preflight)
    proof = invoke(c)
    assert c["events"] == ["unchanged_resource_guard", "unchanged_signed_NVML_power"]
    assert proof["execution"] == gate.execution_profile(role)
    assert proof["forward_limit"] == {"initial": 736, "warm": 3, "cold": 1, "scientific": 2301}[role]
    assert proof["optimizer_update_limit"] == {"initial": 0, "warm": 2, "cold": 1, "scientific": 1472}[role]
    assert proof["training_authority_granted"] is (role != "initial" and not preflight)
    assert proof["scientific_fit_authority_granted"] is (role == "scientific" and not preflight)
    assert proof["main_fit_authority_granted"] is False


@pytest.mark.parametrize("change", ["missing_variant", "wrong_variant", "old_name", "other_fresh_name",
    "missing_objective", "objective_extra", "objective_bool", "missing_design", "old_design", "wrong_design_sha"])
def test_ablation_needs_exact_new_name_objective_and_design_before_guards(monkeypatch, tmp_path, change):
    c = ablation_fixture(monkeypatch, tmp_path)
    model = c["plan"]["metadata"]["model_contract"]
    if change == "missing_variant": model.pop("loss_variant")
    elif change == "wrong_variant": model["loss_variant"] = "unknown_loss"
    elif change in ("old_name", "other_fresh_name"):
        c["path"].unlink()
        name = "M5_LOW_ADVERSE_WARM_" + ("20261205_001" if change == "old_name" else "20261206_002")
        c["path"] = tmp_path / (name + "_PLAN.json")
        c["plan"].update(name=name, stage=name.lower(), output_root=str(tmp_path / name))
        c["bound"]["output_root"] = c["plan"]["output_root"]
    elif change == "missing_objective": model.pop("training_objective")
    elif change == "objective_extra": model["training_objective"]["extra"] = False
    elif change == "objective_bool": model["training_objective"]["loss_divisor"] = True
    elif change == "missing_design": c["plan"]["inputs"].pop("design")
    elif change == "old_design": c["plan"]["inputs"]["design"]["path"] = str(gate.EVIDENCE / "old.json")
    elif change == "wrong_design_sha": c["plan"]["inputs"]["design"]["sha256"] = "0" * 64
    sync(c)
    with pytest.raises(RuntimeError, match="ABLATION"):
        invoke(c)
    assert c["events"] == []


def test_exact_ablation_source_bridge_returns_same_legacy_bytes_and_binds_provenance():
    source = (REPO / "scripts/gx1_capped_run.sh").read_text()
    projected = gate.source_projection(source, loss_variant=gate.ABLATION_LOSS_VARIANT)
    assert hashlib.sha256(source.encode()).hexdigest() == gate.ABLATION_SHELL_SHA256
    assert hashlib.sha256(projected.encode()).hexdigest() == gate.SHELL_BEFORE_SHA256
    assert len(gate.ABLATION_SOURCE_BRIDGE_REFS) == 4
    for ref in gate.ABLATION_SOURCE_BRIDGE_REFS.values():
        assert Path(ref["path"]).suffix == ".json"
        assert hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() == ref["sha256"]
    assert gate.ABLATION_DESIGN["path"].endswith("_001_V003.json")
    assert hashlib.sha256(Path(gate.ABLATION_DESIGN["path"]).read_bytes()).hexdigest() == gate.ABLATION_DESIGN["sha256"]


@pytest.mark.parametrize("change", ["extra_byte", "hardware_cap", "unknown_variant", "wrong_json_sha"])
def test_ablation_source_bridge_never_weakens_exact_hashes(monkeypatch, change):
    source = (REPO / "scripts/gx1_capped_run.sh").read_text()
    variant = gate.ABLATION_LOSS_VARIANT
    if change == "extra_byte": source += "\n"
    elif change == "hardware_cap":
        source = source.replace("TRAINER_GPU_MAX_MEMORY_USED_MIB=12288", "TRAINER_GPU_MAX_MEMORY_USED_MIB=12289", 1)
    elif change == "unknown_variant": variant = "unknown_loss"
    else:
        refs = copy.deepcopy(gate.ABLATION_SOURCE_BRIDGE_REFS)
        refs["ablation_optimizer_launch_delta"]["sha256"] = "0" * 64
        monkeypatch.setattr(gate, "ABLATION_SOURCE_BRIDGE_REFS", refs)
    with pytest.raises(RuntimeError): gate.source_projection(source, loss_variant=variant)


@pytest.mark.parametrize("role,forwards,rows,updates,backward,outer,inner", [
    ("initial", 736, 70579, 0, 0, 900, 870),
    ("warm", 3, 211, 2, 3, 900, 870),
    ("cold", 1, 19, 1, 1, 900, 870),
    ("scientific", 2301, 353197, 1472, 1472, 9000, 8970)])
def test_original_role_limits_and_profile_are_unchanged(role, forwards, rows, updates, backward, outer, inner):
    expected = dict.fromkeys(("normalization_fits", "raw_feature_materializations", "target_statistics_fits",
        "TEST_rows", "prior_fits", "calibration_fits", "additional_model_fits", "HPO_trials", "M1_rows", "GC_rows"), 0)
    expected.update(model_constructions=1, NN_forwards=forwards, provider_packet_gathers=forwards,
        forward_rows=rows, optimizer_constructions=int(role != "initial"), optimizer_updates=updates,
        backward_calls=backward, loss_only_forward_calls=int(role == "warm"),
        loss_only_autograd_grad_calls=3 * int(role == "warm"), loss_only_probe_rows=6 * int(role == "warm"),
        SCORE_rows=70881 * int(role == "scientific"), model_fits=int(role == "scientific"))
    assert gate.required_limits(role) == expected
    assert gate.execution_profile(role) == {**gate.guards.full_direction_cuda_probe_execution(),
        "outer_seconds": outer, "internal_seconds": inner}


# Exact inactive values emitted by the current cap, independent of gate internals.
PARKED_CAP_ENV = {
    "GX1_NATIVE_M5_LOW_ADVERSE_FROZEN": "false",
    "GX1_NATIVE_M5_LOW_ADVERSE_FROZEN_ROLE": "",
    "GX1_NATIVE_M5_LOW_ADVERSE_FROZEN_PLAN_JSON": "",
    "GX1_NATIVE_M5_LOW_ADVERSE_FROZEN_PLAN_SHA256": "",
    "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT": "false",
    "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_ROLE": "",
    "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_JSON": "",
    "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_SHA256": "",
}


def test_actual_cap_parked_siblings_allow_exact_initial_preflight_then_original_guards(monkeypatch, tmp_path):
    c = ablation_fixture(monkeypatch, tmp_path, role="initial", preflight=True)
    assert c["plan"]["name"] == "M5_LOW_ADVERSE_INITIAL_20261206_002"
    c["env"].update(PARKED_CAP_ENV)
    result = invoke(c)
    assert c["events"] == ["unchanged_resource_guard", "unchanged_signed_NVML_power"]
    assert result["actual_start_verified_before_NN"] is True
    assert result["evaluation_authority_granted"] is False
    assert result["training_authority_granted"] is False
    assert result["optimizer_authority_granted"] is False


@pytest.mark.parametrize("key", [*PARKED_CAP_ENV, "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_UNKNOWN"])
def test_active_nonempty_or_unknown_siblings_stop_before_guards(monkeypatch, tmp_path, key):
    c = ablation_fixture(monkeypatch, tmp_path, role="initial", preflight=True)
    c["env"].update(PARKED_CAP_ENV)
    c["env"][key] = "" if key.endswith("_UNKNOWN") else ("true" if PARKED_CAP_ENV.get(key) == "false" else "unbound")
    with pytest.raises(RuntimeError, match="UNKNOWN_ENV"):
        invoke(c)
    assert c["events"] == []


def test_canonical_default_still_rejects_even_exactly_parked_siblings(monkeypatch, tmp_path):
    c = fixture(monkeypatch, tmp_path, role="initial", preflight=True)
    c["env"].update(PARKED_CAP_ENV)
    with pytest.raises(RuntimeError, match="UNKNOWN_ENV"):
        invoke(c)
    assert c["events"] == []


def test_superseded_initial001_cannot_use_new_variant(monkeypatch, tmp_path):
    c = ablation_fixture(monkeypatch, tmp_path, role="initial", preflight=True)
    c["path"].unlink()
    name = "M5_LOW_ADVERSE_INITIAL_20261206_001"
    c["path"] = tmp_path / (name + "_PLAN.json")
    c["plan"].update(name=name, stage=name.lower(), output_root=str(tmp_path / name))
    c["bound"]["output_root"] = c["plan"]["output_root"]
    sync(c)
    with pytest.raises(RuntimeError, match="EXACT_ABLATION_VARIANT_NAME"):
        invoke(c)
    assert c["events"] == []
