"""Synthetic execution and launcher bindings; no market payload, CUDA or jobs."""
import copy
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import pytest

from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as owner

REPO = Path(__file__).resolve().parents[1]


def _case(monkeypatch, tmp_path, preflight=False, name=owner.NAME):
    monkeypatch.setattr(owner, "EVIDENCE", tmp_path)
    path = tmp_path / (name + "_PLAN.json")
    runtime = {"observed_utc": "planned", "version": "fixed", "boot": 8}
    plan = {
        "schema_version": owner.plan_name_spec(name)["schema_version"], "kind": owner.KIND,
        "model_function": owner.MODEL_FUNCTION, "profile": owner.PROFILE,
        "role": owner.ROLE, "name": name, "stage": name.lower(),
        "output_root": str(tmp_path / name), "execution": owner.execution_profile(),
        "max_invocations": 1, "limits": owner.required_limits(name=name),
        "metadata": {
            "runtime": runtime, "gradient_panel": copy.deepcopy(owner.GRADIENT_PANEL),
            "panel_known_counts": [96] * 7, "panel_issue_ns_sha256": "1" * 64,
            "panel_source_rows_sha256": "2" * 64,
        },
        **{k: False for k in (
            "training_authorized", "scientific_fit_authorized", "M1_used", "GC_used",
            "TEST_read_allowed", "Entry_Exit_broker_orders_spending_promotion_authority")},
    }
    if name == owner.OPTIMIZER_NAME:
        design = {"path": str(tmp_path / "OPTIMIZER_DESIGN.json"), "sha256": "4" * 64}
        plan["inputs"] = {"design": copy.deepcopy(design), "optimizer_geometry_design": copy.deepcopy(design)}
        plan["metadata"].update(optimizer_geometry_design=copy.deepcopy(design),
                                optimizer_direction_mode=owner.OPTIMIZER_DIRECTION_MODE)
    bound = {
        "plan_value": plan, "output_root": plan["output_root"], "preflight": preflight,
        "policy": {"path": "/tmp/synthetic_policy.json", "sha256": "3" * 64},
        "payload_guard": {}, "live_runtime": {**runtime, "observed_utc": "live"},
    }
    events = []
    def trainer():
        events.append("unchanged_resource_guard")
        return {"synthetic_resource_proof": True}
    def power(value):
        assert value is bound
        events.append("unchanged_signed_NVML_power")
        return {"exact_power_verified_before_NN": True, "target_power_limit_w": 200}
    case = {"path": path, "plan": plan, "bound": bound, "events": events,
            "preflight": preflight, "trainer": trainer, "power": power}
    _sync(case)
    return case


def _sync(case):
    case["path"].write_text(json.dumps(case["plan"], allow_nan=False))
    sha = hashlib.sha256(case["path"].read_bytes()).hexdigest()
    case["sha"] = sha
    case["bound"]["plan"] = {"path": str(case["path"]), "sha256": sha}
    case["env"] = owner.environment_binding(case["path"], sha)
    case["argv"] = [str(REPO / owner.WORKER), "--plan-json", str(case["path"]),
                    "--plan-sha256", sha] + (["--preflight"] if case["preflight"] else [])


def _invoke(case, **overrides):
    params = {
        "bound_metadata": case["bound"], "environ": case["env"], "argv": case["argv"],
        "executable": str(REPO / ".venv/bin/python"), "cwd": REPO,
        "trainer_check": case["trainer"], "power_check": case["power"],
    }
    params.update(overrides)
    return owner.require_execution(case["path"], case["sha"], **params)


@pytest.mark.parametrize("preflight", [False, True])
def test_gradient_execution_uses_existing_guards_once_without_training(monkeypatch, tmp_path, preflight):
    case = _case(monkeypatch, tmp_path, preflight)
    result = _invoke(case)
    assert case["events"] == ["unchanged_resource_guard", "unchanged_signed_NVML_power"]
    assert result["metadata_verified"] is result["actual_start_verified_before_NN"] is True
    assert result["preflight"] is preflight
    assert result["forward_limit"] == 1 and result["forward_row_limit"] == 96
    assert result["autograd_grad_call_limit"] == 6 and result["optimizer_update_limit"] == 0
    assert all(result[k] is False for k in (
        "training_authority_granted", "optimizer_authority_granted",
        "scientific_fit_authority_granted", "main_fit_authority_granted"))
    assert not any(k == owner.previous.PREFIX or k.startswith(owner.previous.PREFIX + "_")
                   for k in case["env"] if not k.startswith(owner.PREFIX))


@pytest.mark.parametrize("bad", [
    "schema", "kind", "function", "profile", "role", "name", "stage", "output", "max_bool",
    "training", "scientific", "M1", "GC", "TEST", "trade", "resources", "resource_bool",
    "forward", "rows", "autograd", "backward", "optimizer", "fit", "score", "npz_output",
    "count_bool", "negative_extra", "noninteger_extra", "panel_start", "panel_rows",
    "panel_mode", "panel_FIT_population", "panel_FIT_known", "panel_known", "panel_known_bool",
    "panel_issue_hash", "panel_source_hash",
])
def test_gradient_bad_plan_stops_before_hardware(monkeypatch, tmp_path, bad):
    case = _case(monkeypatch, tmp_path)
    p = case["plan"]; m = p["metadata"]
    mapping = {"schema": "schema_version", "kind": "kind", "function": "model_function",
               "profile": "profile", "role": "role", "name": "name", "stage": "stage",
               "output": "output_root"}
    authority = {"training": "training_authorized", "scientific": "scientific_fit_authorized",
                 "M1": "M1_used", "GC": "GC_used", "TEST": "TEST_read_allowed",
                 "trade": "Entry_Exit_broker_orders_spending_promotion_authority"}
    counts = {"forward": "NN_forwards", "rows": "forward_rows", "autograd": "autograd_grad_calls",
              "backward": "backward_calls", "optimizer": "optimizer_updates", "fit": "model_fits",
              "score": "SCORE_rows", "npz_output": "output_npz_writes", "count_bool": "model_restores"}
    if bad in mapping: p[mapping[bad]] = "wrong"
    elif bad in authority: p[authority[bad]] = True
    elif bad == "max_bool": p["max_invocations"] = True
    elif bad == "resources": p["execution"]["memory"] = "21G"
    elif bad == "resource_bool": p["execution"]["watchdog_interval_seconds"] = True
    elif bad in counts:
        key = counts[bad]; p["limits"][key] = True if bad == "count_bool" else p["limits"][key] + 1
    elif bad == "negative_extra": p["limits"]["own_extra_IO_count"] = -1
    elif bad == "noninteger_extra": p["limits"]["own_extra_IO_count"] = 1.0
    elif bad == "panel_start": m["gradient_panel"]["axis_positions"]["start"] = 1
    elif bad == "panel_rows": m["gradient_panel"]["axis_positions"]["stop"] = 95
    elif bad == "panel_mode": m["gradient_panel"]["mode"] = "train"
    elif bad == "panel_FIT_population": m["gradient_panel"]["FIT_rows"] = 70684
    elif bad == "panel_FIT_known": m["gradient_panel"]["FIT_known_counts"][0] = 70310
    elif bad == "panel_known": m["panel_known_counts"][0] = 95
    elif bad == "panel_known_bool": m["panel_known_counts"][0] = True
    elif bad == "panel_issue_hash": m["panel_issue_ns_sha256"] = "bad"
    else: m["panel_source_rows_sha256"] = "bad"
    _sync(case)
    with pytest.raises(RuntimeError): _invoke(case)
    assert case["events"] == []


@pytest.mark.parametrize("bad", [
    "python", "cwd", "argv_extra", "argv_worker", "argv_sha", "metadata", "runtime",
    "missing_env", "raised_time", "unknown_env", "mixed_env", "role", "sha",
])
def test_gradient_cli_env_and_runtime_cannot_bypass_metadata(monkeypatch, tmp_path, bad):
    case = _case(monkeypatch, tmp_path); overrides = {}
    if bad == "python": overrides["executable"] = "/usr/bin/python3"
    elif bad == "cwd": overrides["cwd"] = "/tmp"
    elif bad == "argv_extra": case["argv"].append("--extra")
    elif bad == "argv_worker": case["argv"][0] = str(REPO / owner.previous.WORKER)
    elif bad == "argv_sha": case["argv"][-1] = "b" * 64
    elif bad == "metadata": case["bound"]["plan_value"] = {}
    elif bad == "runtime": case["bound"]["live_runtime"]["boot"] = 9
    elif bad == "missing_env": case["env"].pop("GX1_CAPPED_MEMORY_BYTES")
    elif bad == "raised_time": case["env"]["GX1_TRAINER_MAX_WALL_SECONDS"] = "901"
    elif bad == "unknown_env": case["env"][owner.PREFIX + "_RELAX"] = "true"
    elif bad == "mixed_env": case["env"]["GX1_NATIVE_OTHER"] = "true"
    elif bad == "role": overrides["role"] = "inference"
    else: case["sha"] = "0" * 64
    with pytest.raises(RuntimeError): _invoke(case, **overrides)
    assert case["events"] == []


def test_gradient_additional_exact_worker_IO_counters_are_allowed(monkeypatch, tmp_path):
    case = _case(monkeypatch, tmp_path)
    case["plan"]["limits"].update(exact_worker_input_hashes=4, exact_worker_JSON_reads=12)
    _sync(case)
    assert _invoke(case)["optimizer_update_limit"] == 0


@pytest.mark.parametrize("raw", ['{"duplicate": 1, "duplicate": 2}', '{"not_finite": NaN}'])
def test_gradient_malformed_JSON_rejected_before_guard(monkeypatch, tmp_path, raw):
    case = _case(monkeypatch, tmp_path)
    case["path"].write_text(raw)
    case["sha"] = hashlib.sha256(raw.encode()).hexdigest()
    with pytest.raises(RuntimeError): _invoke(case)
    assert case["events"] == []


@pytest.mark.parametrize("value", [False, None, 250, True])
def test_gradient_power_guard_remains_fail_closed(monkeypatch, tmp_path, value):
    case = _case(monkeypatch, tmp_path)
    if value in (False, None):
        def power(_): return {"exact_power_verified_before_NN": value, "target_power_limit_w": 200}
    else:
        def power(_): return {"exact_power_verified_before_NN": True, "target_power_limit_w": value}
    with pytest.raises(RuntimeError): _invoke(case, power_check=power)


def _fragment(label):
    source = (REPO / "scripts/gx1_capped_run.sh").read_text()
    begin = "# BEGIN GX1 M5 TRAIN96 GRADIENT " + label + " 20261206\n"
    end = "# END GX1 M5 TRAIN96 GRADIENT " + label + " 20261206\n"
    assert source.count(begin) == source.count(end) == 1
    return source[source.index(begin):source.index(end) + len(end)]


@pytest.mark.parametrize("bad", ["wrong_module", "wrong_python", "wrong_cwd", "extra", "wrong_name", "wrong_sha", "audit_class", "raised_memory", "used_output", "symlink_plan"])
def test_gradient_launcher_rejects_wrong_or_used_binding(tmp_path, bad):
    script = _fragment("MATCHERS")
    root = tmp_path / "repo"; root.mkdir()
    evidence = tmp_path / "evidence"; evidence.mkdir()
    path = evidence / (owner.NAME + "_PLAN.json"); path.write_text("{}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    script = script.replace(str(owner.EVIDENCE), str(evidence))
    python = str(root / ".venv/bin/python")
    args = [python, "-m", owner.MODULE, "--plan-json", str(path), "--plan-sha256", digest]
    cwd = root; job = "trainer"; memory = "20G"
    if bad == "wrong_module": args[2] = "gx1.audit.other"
    elif bad == "wrong_python": args[0] = "/usr/bin/python3"
    elif bad == "wrong_cwd": cwd = tmp_path
    elif bad == "extra": args.append("--extra")
    elif bad == "wrong_name":
        other = evidence / "M5_FINAL_TRAIN96_GRADIENT_20261206_003_PLAN.json"; other.write_text("{}"); args[4] = str(other)
    elif bad == "wrong_sha": args[-1] = "0" * 64
    elif bad == "audit_class": job = "audit"
    elif bad == "raised_memory": memory = "21G"
    elif bad == "used_output": (evidence / owner.NAME).mkdir()
    else:
        target = evidence / "real.json"; path.rename(target); path.symlink_to(target)
    setup = f"REPO_ROOT={shlex.quote(str(root))}\nCANONICAL_TRAINER_PYTHON={shlex.quote(python)}\nJOB_CLASS={job}\nMEM={memory}\nSWAP=512M\nATTENDED_SMOKE=false\nCUDA_PRODUCER_GUARD=false\nPOWER_BENCHMARK_SCOPE_JSON=\nPOWER_BENCHMARK_SCOPE_SHA256=\n"
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + setup + script +
                             "\nconfigure_m5_low_adverse_gradient_diagnosis " + shlex.join(args)],
                            cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 75


@pytest.mark.parametrize("name", [owner.NAME, owner.OPTIMIZER_NAME, owner.PRICE_NAME])
@pytest.mark.parametrize("preflight", [False, True])
def test_gradient_launcher_binds_exact_900_870_profile(tmp_path, preflight, name):
    root = tmp_path / "repo"; root.mkdir()
    evidence = tmp_path / "evidence"; evidence.mkdir()
    path = evidence / (name + "_PLAN.json"); path.write_text("{}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    python = str(root / ".venv/bin/python")
    args = [python, "-m", owner.MODULE, "--plan-json", str(path), "--plan-sha256", digest]
    if preflight: args.append("--preflight")
    script = _fragment("MATCHERS").replace(str(owner.EVIDENCE), str(evidence))
    setup = f"REPO_ROOT={shlex.quote(str(root))}\nCANONICAL_TRAINER_PYTHON={shlex.quote(python)}\nJOB_CLASS=trainer\nMEM=20G\nSWAP=512M\nATTENDED_SMOKE=false\nCUDA_PRODUCER_GUARD=false\nPOWER_BENCHMARK_SCOPE_JSON=\nPOWER_BENCHMARK_SCOPE_SHA256=\n"
    verify = "\n[[ $NATIVE_M5_LOW_ADVERSE_GRADIENT == true && $NATIVE_M5_LOW_ADVERSE_GRADIENT_ROLE == gradient && $TRAINER_MAX_WALL_SECONDS == 900 && $TRAINER_MODEL_MAX_WALL_SECONDS == 870 && $TRAINER_GPU_MAX_POWER_LIMIT_W == 250 && $TRAINER_GPU_MAX_MEMORY_USED_MIB == 12288 ]]\n"
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + setup + script +
                             "\nconfigure_m5_low_adverse_gradient_diagnosis " + shlex.join(args) + verify],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("suffix,value", [("", "true"), ("_ROLE", "gradient"), ("_PLAN_JSON", "/tmp/plan"), ("_EXTRA", "true")])
def test_gradient_launcher_rejects_fresh_ambient_authority(suffix, value):
    env = {owner.PREFIX + suffix: value}
    import os
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + _fragment("STATE")],
                            env={**os.environ, **env, "GX1_CAPPED_CLASS": "",
                                 "GX1_CAPPED_MEMORY_BYTES": "", "GX1_CAPPED_SWAP_BYTES": "",
                                 "GX1_CAPPED_TASKS_MAX": ""}, capture_output=True, text=True)
    assert result.returncode == 75


@pytest.mark.parametrize("change", ["mode", "role", "plan", "sha", "time", "inactive_fields"])
def test_gradient_nested_route_cannot_inherit_changed_authority(change):
    setup = {
        "NATIVE_M5_LOW_ADVERSE_GRADIENT": "true", "NATIVE_M5_LOW_ADVERSE_GRADIENT_ROLE": "gradient",
        "NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_JSON": "/exact/plan", "NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_SHA256": "a" * 64,
        "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT": "true", "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_ROLE": "gradient",
        "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_JSON": "/exact/plan", "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT_PLAN_SHA256": "a" * 64,
        "GX1_TRAINER_EXECUTION_MODE": "canonical", "TRAINER_MAX_WALL_SECONDS": "900",
        "TRAINER_MODEL_MAX_WALL_SECONDS": "870", "GX1_TRAINER_MAX_WALL_SECONDS": "900",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "870",
    }
    field = {"mode": owner.PREFIX, "role": owner.PREFIX + "_ROLE", "plan": owner.PREFIX + "_PLAN_JSON",
             "sha": owner.PREFIX + "_PLAN_SHA256", "time": "GX1_TRAINER_MAX_WALL_SECONDS"}.get(change)
    if field: setup[field] = "changed"
    else:
        setup["NATIVE_M5_LOW_ADVERSE_GRADIENT"] = setup[owner.PREFIX] = "false"
    shell = "\n".join(k + "=" + shlex.quote(v) for k, v in setup.items()) + "\n"
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + shell + _fragment("NESTED")],
                            capture_output=True, text=True)
    assert result.returncode == 75


@pytest.mark.parametrize("preflight", [False, True])
def test_optimizer_geometry_successor_is_exact_separate_zero_update_authority(monkeypatch, tmp_path, preflight):
    case = _case(monkeypatch, tmp_path, preflight, name=owner.OPTIMIZER_NAME)
    result = _invoke(case)
    assert result["preflight"] is preflight
    assert result["optimizer_update_limit"] == 0
    assert result["training_authority_granted"] is result["optimizer_authority_granted"] is False
    assert case["plan"]["schema_version"] == owner.OPTIMIZER_SCHEMA
    assert case["plan"]["limits"]["optimizer_geometry_calls"] == 1
    assert case["plan"]["limits"]["optimizer_moment_reads"] == 1
    unchanged = {k: v for k, v in owner.required_limits(name=owner.OPTIMIZER_NAME).items()
                 if k not in ("optimizer_geometry_calls", "optimizer_moment_reads")}
    assert unchanged == owner.required_limits()
    assert case["events"] == ["unchanged_resource_guard", "unchanged_signed_NVML_power"]


@pytest.mark.parametrize("bad", [
    "old_schema", "geometry_zero", "moment_zero", "geometry_bool", "moment_bool",
    "metadata_missing", "input_missing", "different_input", "different_parent_design",
    "relative_ref", "parent_ref", "non_json_ref", "extra_ref_key", "bad_ref_hash", "wrong_mode",
])
def test_optimizer_geometry_rejects_relaxed_or_crossed_design_bindings(monkeypatch, tmp_path, bad):
    case = _case(monkeypatch, tmp_path, name=owner.OPTIMIZER_NAME)
    p = case["plan"]; metadata = p["metadata"]
    if bad == "old_schema": p["schema_version"] = owner.SCHEMA
    elif bad == "geometry_zero": p["limits"]["optimizer_geometry_calls"] = 0
    elif bad == "moment_zero": p["limits"]["optimizer_moment_reads"] = 0
    elif bad == "geometry_bool": p["limits"]["optimizer_geometry_calls"] = True
    elif bad == "moment_bool": p["limits"]["optimizer_moment_reads"] = True
    elif bad == "metadata_missing": metadata.pop("optimizer_geometry_design")
    elif bad == "input_missing": p["inputs"].pop("optimizer_geometry_design")
    elif bad == "different_input": p["inputs"]["optimizer_geometry_design"]["sha256"] = "5" * 64
    elif bad == "different_parent_design": p["inputs"]["design"]["sha256"] = "5" * 64
    elif bad == "wrong_mode": metadata["optimizer_direction_mode"] = "restore_or_update"
    else:
        ref = metadata["optimizer_geometry_design"]
        if bad == "relative_ref": ref["path"] = "OPTIMIZER_DESIGN.json"
        elif bad == "parent_ref": ref["path"] = "/tmp/../OPTIMIZER_DESIGN.json"
        elif bad == "non_json_ref": ref["path"] = "/tmp/OPTIMIZER_DESIGN.pt"
        elif bad == "extra_ref_key": ref["authority"] = True
        else: ref["sha256"] = "bad"
        p["inputs"]["design"] = p["inputs"]["optimizer_geometry_design"] = copy.deepcopy(ref)
    _sync(case)
    with pytest.raises(RuntimeError): _invoke(case)
    assert case["events"] == []


def test_original_gradient_plan_cannot_use_successor_schema(monkeypatch, tmp_path):
    case = _case(monkeypatch, tmp_path)
    case["plan"]["schema_version"] = owner.OPTIMIZER_SCHEMA
    _sync(case)
    with pytest.raises(RuntimeError): _invoke(case)
    assert case["events"] == []


@pytest.mark.parametrize("name", [
    "M5_FINAL_TRAIN96_GRADIENT_20261206_000", "M5_FINAL_TRAIN96_GRADIENT_20261206_003",
    "M5_FINAL_TRAIN96_GRADIENT_20261207_002", "M5_FINAL_TRAIN96_GRADIENT_20261206_002_EXTRA",
    True, None,
])
def test_only_the_two_exact_plan_names_have_execution_specs(name):
    with pytest.raises(RuntimeError): owner.plan_name_spec(name)
    with pytest.raises(RuntimeError): owner.required_limits(name=name)


def _price_metadata_plan():
    return {'name':owner.PRICE_NAME,'schema_version':owner.PRICE_SCHEMA,'kind':owner.KIND,
        'model_function':owner.PRICE_MODEL_FUNCTION,'profile':owner.PROFILE,'role':owner.ROLE,
        'stage':owner.PRICE_NAME.lower(),'output_root':str(owner.EVIDENCE/owner.PRICE_NAME),
        'max_invocations':1,'limits':owner.price_limits(),'execution':owner.execution_profile(),
        'inputs':{'parent_scientific_plan':copy.deepcopy(owner.PRICE_SCI_PLAN)},
        'metadata':{'panels':owner.price_panels(),'checkpoint_labels':[c[0] for c in owner.PRICE_CHECKPOINTS],
            'TRAIN_rows':owner.PRICE_TRAIN_ROWS,'frozen_TRAIN_M':owner.PRICE_GLOBAL_M,
            'components':list(owner.PRICE_COMPONENTS),'factory_reference_is_new_NN_INITIAL':False},
        **{k:False for k in ('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
            'M1_used','GC_used','TEST_authorized','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')}}


def test_price_exact_prebound_original_checkpoints_and_source_clock_panels():
    p=_price_metadata_plan()
    assert owner.require_price_plan(p) is p
    assert [v['canonical_batch'] for v in p['metadata']['panels']]==[0,923,1846,2769,3692]
    assert p['limits']['NN_forwards']==15 and p['limits']['autograd_grad_calls']==45
    assert p['limits']['optimizer_updates']==p['limits']['backward_calls']==p['limits']['initial_prediction_archive_decodes']==0
    with pytest.raises(RuntimeError,match='EXACT_PLAN_NAME'):
        owner.plan_name_spec(owner.PRICE_NAME)


@pytest.mark.parametrize('bad',['function','panel','checkpoint','rows','M','NN','VJP','optimizer',
    'INITIAL_decode','INITIAL_claim','counterbool','panelbool','training','TEST','resources','parent','name003','consumed001'])
def test_price_metadata_rejects_any_extra_or_reselected_work(bad):
    p=_price_metadata_plan()
    if bad=='function':p['model_function']='native_m5_low_adverse_mean'
    elif bad=='panel':p['metadata']['panels'][1]['start']+=1
    elif bad=='checkpoint':p['metadata']['checkpoint_labels'][1]='CURSOR001792'
    elif bad=='rows':p['metadata']['TRAIN_rows']-=1
    elif bad=='M':p['metadata']['frozen_TRAIN_M']-=1
    elif bad=='NN':p['limits']['NN_forwards']+=1
    elif bad=='VJP':p['limits']['autograd_grad_calls']+=1
    elif bad=='optimizer':p['limits']['optimizer_constructions']=1
    elif bad=='INITIAL_decode':p['limits']['initial_prediction_archive_decodes']=1
    elif bad=='INITIAL_claim':p['metadata']['factory_reference_is_new_NN_INITIAL']=True
    elif bad=='counterbool':p['limits']['model_constructions']=True
    elif bad=='panelbool':p['metadata']['panels'][0]['start']=False
    elif bad=='training':p['training_authorized']=True
    elif bad=='TEST':p['TEST_read_allowed']=True
    elif bad=='resources':p['execution']['memory']='21G'
    elif bad=='parent':p['inputs']['parent_scientific_plan']['sha256']='f'*64
    elif bad=='name003':p['name']=p['name'].removesuffix('_002')+'_003'
    elif bad=='consumed001':p['name']=owner.PRICE_CONSUMED_NAME
    with pytest.raises(RuntimeError,match='M5_GRADIENT_EXECUTION_PRICE_'):
        owner.require_price_plan(p)


@pytest.mark.parametrize('preflight',[False,True])
def test_price_execution_uses_same_guards_and_exact_CLI_without_optimizer(monkeypatch,tmp_path,preflight):
    monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    plan=_price_metadata_plan();plan['metadata']['runtime']={'observed_utc':'planned','version':'fixed'}
    path=tmp_path/(owner.PRICE_NAME+'_PLAN.json');path.write_text(json.dumps(plan))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    bound={'plan_value':plan,'output_root':plan['output_root'],'preflight':preflight,
        'plan':{'path':str(path),'sha256':sha},'policy':{'path':'/tmp/policy.json','sha256':'0'*64},
        'payload_guard':{},'live_runtime':{'observed_utc':'live','version':'fixed'}}
    events=[]
    def trainer():events.append('resource');return {}
    def power(value):
        assert value is bound;events.append('power')
        return {'exact_power_verified_before_NN':True,'target_power_limit_w':200}
    argv=[str(REPO/owner.WORKER),'--plan-json',str(path),'--plan-sha256',sha]+(['--preflight']if preflight else[])
    result=owner.require_price_execution(path,sha,bound_metadata=bound,
        environ=owner.environment_binding(path,sha),argv=argv,executable=str(REPO/'.venv/bin/python'),
        cwd=REPO,trainer_check=trainer,power_check=power)
    assert events==['resource','power'] and result['forward_limit']==15
    assert result['autograd_grad_call_limit']==45 and result['optimizer_update_limit']==0
    events.clear()
    with pytest.raises(RuntimeError,match='PRICE_CLI'):
        owner.require_price_execution(path,sha,bound_metadata=bound,
            environ=owner.environment_binding(path,sha),argv=argv+['--fit'],executable=str(REPO/'.venv/bin/python'),
            cwd=REPO,trainer_check=trainer,power_check=power)
    assert events==[]


@pytest.mark.parametrize('bad',['003','consumed001','function','memory'])
def test_price_launcher_rejects_unadmitted_name_function_or_raised_resources(tmp_path,bad):
    root=tmp_path/'repo';root.mkdir();evidence=tmp_path/'evidence';evidence.mkdir()
    name=(owner.PRICE_CONSUMED_NAME if bad=='consumed001' else
        owner.PRICE_NAME.removesuffix('_002')+'_003' if bad=='003' else owner.PRICE_NAME)
    path=evidence/(name+'_PLAN.json');path.write_text('{}');sha=hashlib.sha256(path.read_bytes()).hexdigest()
    python=str(root/'.venv/bin/python');module=owner.MODULE if bad!='function' else 'gx1.audit.native_m5_price_fact_study_v1'
    args=[python,'-m',module,'--plan-json',str(path),'--plan-sha256',sha]
    script=_fragment('MATCHERS').replace(str(owner.EVIDENCE),str(evidence))
    setup=f'REPO_ROOT={shlex.quote(str(root))}\nCANONICAL_TRAINER_PYTHON={shlex.quote(python)}\nJOB_CLASS=trainer\nMEM={"21G" if bad=="memory" else "20G"}\nSWAP=512M\nATTENDED_SMOKE=false\nCUDA_PRODUCER_GUARD=false\nPOWER_BENCHMARK_SCOPE_JSON=\nPOWER_BENCHMARK_SCOPE_SHA256=\n'
    result=subprocess.run(['bash','-c','set -euo pipefail\n'+setup+script+'\nconfigure_m5_low_adverse_gradient_diagnosis '+shlex.join(args)],cwd=root,capture_output=True,text=True)
    assert result.returncode==75
