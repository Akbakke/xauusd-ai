"""One-use frozen FINAL/TRAIN96 component-gradient diagnosis; no fit or updates."""
from __future__ import annotations

_DIRECTION_FIREWALL = None
if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL = install_native_m5_direction_io_firewall()

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_low_adverse_frozen_eval_v1 as frozen
from gx1.audit import native_m5_low_adverse_study_v1 as study
from gx1.audit import native_m5_low_adverse_runtime_v1 as previous_runtime
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as contract

SCHEMA, KIND, ROLE, NAME = contract.SCHEMA, contract.KIND, contract.ROLE, contract.NAME
EVIDENCE, WORK, NODE = contract.EVIDENCE, "direction_low_adverse_work", "next_M5_gradient_diagnosis"
SELF = contract.WORKER
NEW_SOURCES = {
    SELF, "tests/test_native_m5_low_adverse_gradient_diagnosis_v1.py",
    "gx1/audit/native_m5_low_adverse_gradient_runtime_v1.py",
    "tests/test_native_m5_low_adverse_gradient_runtime_v1.py",
    "gx1/audit/native_m5_low_adverse_gradient_metrics_v1.py",
    "tests/test_native_m5_low_adverse_gradient_metrics_v1.py",
    "gx1/contracts/native_m5_low_adverse_gradient_diagnosis_v1.py",
    "tests/test_native_m5_low_adverse_gradient_diagnosis_contract_v1.py",
}
SCOPE = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_GRADIENT_SCOPE_20261206_001.json"),
         "sha256": "1092cfce7d0d8127ad470ff07d904cd78677d556f473cfceb62860ccc078bc89"}
DESIGN = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_GRADIENT_DESIGN_20261206_001.json"),
          "sha256": "0c01d15fa568692cf912b601245e9b3044ed1909c04d6f0a1310d008f5e0bcc0"}
LAUNCH_DELTA = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_GRADIENT_LAUNCH_ONLY_DELTA_20261206_001.json"),
                "sha256": "e9d59b895e602f6e0e7dd34f9babfbe833a65ceba752ae0ee647b0775615a2b1"}
OPTIMIZER_SCOPE = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_OPTIMIZER_SCOPE_20261206_002.json"),
    "sha256": "6deb52512f36ba7ba7eeb431d89644e8e62acd4ba44cacfacb5e192d6d174902"}
OPTIMIZER_DESIGN = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_OPTIMIZER_DESIGN_20261206_002_V003.json"),
    "sha256": "7edc62978c6af723d1bcc6e3efaf2f33db4cb02c8371d5e4e18d33ce314b15cc"}
OPTIMIZER_DELTA = {"path": str(EVIDENCE / "M5_FINAL_TRAIN96_OPTIMIZER_EXTENSION_DELTA_20261206_002_V002.json"),
    "sha256": "c3c429cd5d96680ed73999749d001a59d47d54f66499bf4a4659f05adbd3ccaf"}
OPTIMIZER_NEW_SOURCES = {
    "gx1/audit/native_m5_low_adverse_optimizer_geometry_v1.py",
    "tests/test_native_m5_low_adverse_optimizer_geometry_v1.py",
    "tests/test_native_m5_low_adverse_optimizer_probe_v1.py",
}
OPTIMIZER_CHANGED_SOURCES = {SELF,
    "gx1/audit/native_m5_low_adverse_gradient_runtime_v1.py",
    "gx1/contracts/native_m5_low_adverse_gradient_diagnosis_v1.py",
    "tests/test_native_m5_low_adverse_gradient_diagnosis_contract_v1.py",
    "tests/test_native_m5_low_adverse_gradient_diagnosis_v1.py",
    "scripts/gx1_capped_run.sh"}


def _settings(name=NAME):
    spec = contract.plan_name_spec(name)
    optimizer = name == contract.OPTIMIZER_NAME
    return {**spec, "node": "next_M5_optimizer_direction_diagnosis" if optimizer else NODE,
        "scope": OPTIMIZER_SCOPE if optimizer else SCOPE,
        "design": OPTIMIZER_DESIGN if optimizer else DESIGN,
        "launch_delta": OPTIMIZER_DELTA if optimizer else LAUNCH_DELTA}


OUTPUTS = ("CLAIM.json", "INPUT_QUALIFICATION.json", "CHECKPOINT_AUTHENTICATION.json",
           "GRADIENT_DIAGNOSIS.json", "RESULT.json", "TERMINAL.json")
PAYLOAD_KEYS = ("feature_archive", "native_fit_arrays", "fit_arrays", "checkpoint")


def need(ok, reason):
    if not bool(ok):
        raise RuntimeError("M5_FINAL_TRAIN96_GRADIENT_" + reason)


def _read(ref):
    return frozen._read(ref)


@contextmanager
def metadata_only():
    with frozen.metadata_only():
        yield


def _scope(policy, name=NAME):
    spec = _settings(name)
    node = policy["current_work"][WORK][spec["node"]]
    need(node.get("scope_authorization") == spec["scope"] and node.get("design") == spec["design"]
         and node.get("source_preparation_authorized") is True
         and node.get("training_authorized") is False and node.get("TEST_authorized") is False, "OWN_SCOPE")
    auth = _read(spec["scope"])
    need(auth.get("training_authorized") is False and auth.get("TEST_authorized") is False, "SCOPE_NO_TRAINING")
    return node


def source_compatibility(parent, current):
    need(type(parent) is dict and len(parent) == 260
         and type(current) is dict and set(current) == set(parent) | NEW_SOURCES, "EXACT_260_PLUS_8_SOURCES")
    shell = "scripts/gx1_capped_run.sh"
    need(all(current[k] == v for k, v in parent.items() if k != shell), "PREVIOUS259_BYTES_UNCHANGED")
    value = _read(LAUNCH_DELTA)
    source = (base.REPO / shell).read_text()
    fragments = value.get("fragments")
    need(value.get("schema_version") == "gx1_M5_gradient_exact_launch_only_source_delta_v1"
         and type(fragments) is list and len(fragments) == 5
         and all(type(v) is dict and set(v) == {"label", "exact_text"}
                 and type(v["label"]) is str and v["label"]
                 and type(v["exact_text"]) is str and v["exact_text"] for v in fragments)
         and len({v["label"] for v in fragments}) == len({v["exact_text"] for v in fragments}) == 5
         and hashlib.sha256(source.encode()).hexdigest() == current[shell] == value.get("after_sha256"),
         "EXACT_LAUNCH_DELTA")
    before = source
    for fragment in fragments:
        text = fragment["exact_text"]
        need(before.count(text) == 1, "EXACT_UNIQUE_LAUNCH_FRAGMENT")
        before = before.replace(text, "", 1)
    need(hashlib.sha256(before.encode()).hexdigest() == parent[shell] == value.get("before_sha256"),
         "RECONSTRUCT_PARENT_LAUNCH_BYTES")
    return {"previous_owners": 260, "unchanged_nonlauncher_sources": 259,
            "exact_additive_launch_fragments": 5, "new_owners": 8,
            "previous_model_runtime_and_guards_unchanged": True}


def _optimizer_source_compatibility(parent, current):
    need(type(parent) is dict and len(parent) == 268 and type(current) is dict
         and set(current) == set(parent) | OPTIMIZER_NEW_SOURCES, "EXACT_268_PLUS_3_SOURCES")
    need(all(current[k] == v for k, v in parent.items() if k not in OPTIMIZER_CHANGED_SOURCES),
         "PREVIOUS262_BYTES_UNCHANGED")
    value = _read(OPTIMIZER_DELTA)
    shell = "scripts/gx1_capped_run.sh"
    source = (base.REPO / shell).read_text()
    fragments = value.get("fragments")
    need(value.get("schema_version") == "gx1_M5_optimizer_exact_extension_delta_v1"
         and type(fragments) is list and len(fragments) == 1
         and set(fragments[0]) == {"before", "after"}
         and all(type(v) is str and v for v in fragments[0].values())
         and hashlib.sha256(source.encode()).hexdigest() == current[shell] == value.get("after_sha256"),
         "EXACT_OPTIMIZER_LAUNCH_DELTA")
    fragment = fragments[0]
    need(source.count(fragment["after"]) == 1, "EXACT_OPTIMIZER_LAUNCH_FRAGMENT")
    before = source.replace(fragment["after"], fragment["before"], 1)
    need(hashlib.sha256(before.encode()).hexdigest() == parent[shell] == value.get("before_sha256"),
         "RECONSTRUCT_GRADIENT001_LAUNCH_BYTES")
    return {"previous_owners": 268, "unchanged_nonextension_sources": 262,
        "changed_extension_sources": sorted(OPTIMIZER_CHANGED_SOURCES), "new_owners": 3,
        "exact_capped_matcher_replacement": 1, "original_model_input_target_loss_training_and_guards_unchanged": True}


def _facts(policy, source_owners, name=NAME):
    spec = _settings(name)
    _scope(policy, name)
    design = _read(spec["design"])
    need(design.get("schema_version") == "gx1_M5_FINAL_TRAIN96_gradient_design_v1"
         and design.get("scope_authorization") == spec["scope"] and design.get("name") == name
         and design.get("gradient_panel") == contract.GRADIENT_PANEL
         and design.get("panel_known_counts") == [96] * 7
         and design.get("forward_count") == 1 and design.get("autograd_grad_calls") == 6
         and design.get("fit_or_optimizer_updates") == 0, "FIXED_DESIGN")
    work = policy["current_work"][WORK]
    original_jobs = work["next_M5_primary_protocol"]["jobs"]
    chosen = (("data", original_jobs["data"]),
              ("scientific", original_jobs["scientific"]),
              ("warm", original_jobs["warm"]),
              ("frozen2023", work["next_M5_frozen_2023_evaluation"]["jobs"]["inference"]))
    inputs, parents = {}, {}
    for label, job in chosen:
        refs, plan, result, pairs = frozen._closed(policy, job, label)
        inputs.update(refs)
        parents[label] = (plan, result, pairs)
    sp, sr, scientific_pairs = parents["scientific"]
    _, data_result, data_pairs = parents["data"]
    fp, _, _ = parents["frozen2023"]
    _, warm, _ = parents["warm"]
    if name == contract.OPTIMIZER_NAME:
        refs, gradient_plan, gradient_result, gradient_pairs = frozen._closed(policy,
            work["next_M5_gradient_diagnosis"]["jobs"][ROLE], "gradient001")
        need(refs["parent_gradient001_plan"] == design["parent_gradient_plan"]
             and gradient_plan["name"] == NAME and gradient_result["checkpoint_full10_preserved"] is True,
             "ORIGINAL_GRADIENT001_COMPLETE")
        inputs.update(refs)
        compat = _optimizer_source_compatibility(gradient_plan["source_owners"], source_owners)
    else:
        compat = source_compatibility(fp["source_owners"], source_owners)
    need(all(fp["source_owners"].get(k) == v for k, v in sp["source_owners"].items()
             if k != "scripts/gx1_capped_run.sh"), "ORIGINAL_SCIENTIFIC_MODEL_SOURCES")
    # Only these three FIT/feature archives may be opened. SCORE refs in the
    # immutable fold manifest remain metadata lineage, never payload inputs.
    keys = ("fold_manifest", "fit_arrays", "target_certificate", "task_contract",
            "fit_statistics", "normalization", "input_binding", "source_snapshot",
            "feature_archive", "native_fit_arrays", "native_fit_certificate")
    inputs.update({key: sp["inputs"][key] for key in keys})
    m = study.data.metadata(inputs["fold_manifest"])
    fold, qualified = m["manifest_value"], m["qualified_plan"]
    from gx1.contracts.native_future_state_provider_hlc_v1 import require_all_tf_provider_hlc_certificate_ref
    observation_binding = require_all_tf_provider_hlc_certificate_ref(fold["source_observation_certificate"])
    need(fold["fold_id"] == "F1" and fold["fit"]["rows"] == 70579
         and fold["fit"]["arrays"] == inputs["native_fit_arrays"]
         and fold["fit"]["certificate"] == inputs["native_fit_certificate"]
         and fold["normalization"] == inputs["normalization"]
         and fold["input_binding_ref"] == inputs["input_binding"]
         and fold["source_snapshot"] == inputs["source_snapshot"], "EXACT_F1_METADATA")
    inputs.update(OOF_plan=fold["OOF_plan"], source_dataset=fold["source_dataset"],
                  source_observation_certificate={k: observation_binding[k] for k in ("path", "sha256")},
                  native_prior=fold["prior"], native_score_certificate=fold["score"]["certificate"],
                  population_count_helper=qualified["lineage"]["immutable_population_count_helper"])
    helper = inputs["population_count_helper"]
    need(Path(helper["path"]).suffix == ".py" and base.ref(helper["path"]) == helper, "IMMUTABLE_HELPER_BYTES")
    dataset = _read(inputs["source_dataset"])
    need(dataset["target_observation_certificate_ref"] == observation_binding,
         "ORIGINAL_OBSERVATION_CERTIFICATE")
    for key in ("OOF_plan", "source_dataset", "source_observation_certificate",
                "native_prior", "native_score_certificate"):
        _read(inputs[key])
    task, cert, stats = targets.require_model_data(
        _read(inputs["task_contract"]), _read(inputs["target_certificate"]), _read(inputs["fit_statistics"]))
    snapshot = _read(inputs["source_snapshot"])
    need(snapshot["archive"] == inputs["feature_archive"] and len(snapshot["arrays"]) == 27
         and task["rows"] == cert["rows"] == 70579
         and cert["known_counts"] == contract.GRADIENT_PANEL["FIT_known_counts"]
         and sp["metadata"]["model_contract"]["input_binding"] == fold["input_binding"], "OWN_F1_MODEL_DATA")
    for key in ("fit_arrays", "target_certificate", "task_contract", "fit_statistics"):
        ref = inputs[key]
        need((ref["path"], ref["sha256"]) in data_pairs["FINAL"], "ORIGINAL_DATA_FINAL_MEMBER:" + key)
    checkpoint = sr["checkpoints"]["FINAL001472"]
    inputs.update(checkpoint=checkpoint["checkpoint"], checkpoint_receipt=checkpoint["receipt"])
    need(inputs["checkpoint"] == design["checkpoint"]
         and all((ref["path"], ref["sha256"]) in scientific_pairs["FINAL"]
                 for ref in (inputs["checkpoint"], inputs["checkpoint_receipt"])), "ORIGINAL_FINAL_MEMBER")
    receipt = _read(inputs["checkpoint_receipt"])
    need(receipt == checkpoint["receipt_document"] and receipt["cursor"] == 1472
         and receipt["checkpoint"] == inputs["checkpoint"]
         and receipt["plan"] == inputs["parent_scientific_plan"], "ORIGINAL_FINAL_RECEIPT")
    panel = warm["steps"][0]
    need(panel["canonical_batch"] == 0 and panel["rows"] == 96
         and panel["known_counts"] == design["panel_known_counts"]
         and all(panel[k] == design["panel_" + k] for k in ("issue_ns_sha256", "source_rows_sha256")),
         "ORIGINAL_GENUINE_CONTACT_PANEL")
    inputs.update(design=spec["design"], scope_authorization=spec["scope"], launch_source_delta=spec["launch_delta"])
    metadata = {"model_contract": sp["metadata"]["model_contract"],
        "factory": sp["factory"], "checkpoint_trajectory": sr["trajectory"],
        "checkpoint_proof": receipt["proof"], "checkpoint_outside": receipt["outside"],
        "normalization_contract_sha256": sp["metadata"]["normalization_contract_sha256"],
        "input_binding_contract_sha256": sp["metadata"]["input_binding_contract_sha256"],
        "native_descriptor": fold["fit"], "native_target_contract": fold["target_contract"],
        "source_observation_certificate_binding": observation_binding,
        "feature_headers": snapshot["arrays"], "FIT_target_headers": cert["array_headers"],
        "gradient_panel": design["gradient_panel"], "panel_known_counts": design["panel_known_counts"],
        "panel_issue_ns_sha256": design["panel_issue_ns_sha256"],
        "panel_source_rows_sha256": design["panel_source_rows_sha256"],
        "source_compatibility": compat}
    if name == contract.OPTIMIZER_NAME:
        geometry = design["optimizer_geometry"]
        need(geometry["mode"] == contract.OPTIMIZER_DIRECTION_MODE
             and geometry["all_components_share_canonical_clipping_and_denominator"] is True
             and geometry["optimizer_construct_restore_step_parameter_update_count"] == 0,
             "OPTIMIZER_READ_ONLY_DESIGN")
        for source in geometry["installed_sources"]:
            need(base.ref(source["installed"]["path"]) == source["installed"]
                 and source["copy"]["sha256"] == source["installed"]["sha256"], "INSTALLED_OPTIMIZER_SOURCE")
            inputs["optimizer_" + source["kind"] + "_source"] = source["copy"]
        need(len(geometry["installed_sources"]) == 2, "TWO_INSTALLED_OPTIMIZER_OWNERS")
        inputs.update(optimizer_geometry_design=spec["design"], parent_gradient_review=design["parent_gradient_review"])
        metadata.update(optimizer_geometry_design=spec["design"], optimizer_direction_mode=geometry["mode"])
    return inputs, metadata, sp


def limits(name=NAME):
    return {**contract.required_limits(name=name), "context_loads": 1}


def physical_io(plan):
    return {"per_path_open_counts": {plan["inputs"][k]["path"]: 4 for k in PAYLOAD_KEYS},
            "total_payload_opens": 16, "input_container_loads": 4,
            "input_file_SHA_calls": 12, "output_binary_writes": 0,
            "own_FIT_after_decode_SHA_added": 1}


def build_plan(*, name, role, source_owners, design, runtime):
    spec = _settings(name)
    need(role == ROLE and design == spec["design"], "EXACT_NAME_ROLE_DESIGN")
    need(type(source_owners) is dict and all(type(k) is str and not Path(k).is_absolute()
         and ".." not in Path(k).parts and type(v) is str and len(v) == 64
         and set(v) <= set("0123456789abcdef") for k, v in source_owners.items()), "SOURCE_BINDINGS")
    with metadata_only():
        policy = json.loads(base.POLICY.read_text())
        inputs, metadata, scientific = _facts(policy, source_owners, name)
    need(type(runtime) is dict, "FRESH_RUNTIME_REQUIRED")
    core.future_cuda_require_runtime(runtime)
    train.runtime_compatible(metadata["checkpoint_trajectory"]["runtime_compatibility"], runtime)
    metadata["runtime"] = runtime
    plan = {"schema_version": spec["schema_version"], "kind": KIND, "model_function": contract.MODEL_FUNCTION,
        "profile": contract.PROFILE, "name": name, "stage": name.lower(), "role": role,
        "source_commit": base.git("rev-parse", "HEAD"), "source_owners": dict(source_owners),
        "inputs": inputs, "metadata": metadata, "architecture": scientific["architecture"],
        "recipe": scientific["recipe"], "payload_keys": list(PAYLOAD_KEYS),
        "payload_stat": {k: old.payload_stat(inputs[k]) for k in PAYLOAD_KEYS},
        "limits": limits(name), "execution": contract.execution_profile(),
        "output_root": str(EVIDENCE / name), "output_names": list(OUTPUTS), "max_invocations": 1,
        "training_authorized": False, "scientific_fit_authorized": False, "TEST_read_allowed": False,
        "M1_used": False, "GC_used": False,
        "Entry_Exit_broker_orders_spending_promotion_authority": False}
    plan["physical_io"] = physical_io(plan)
    return plan


def validate_gate(policy, plan, binding, *, admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), "GLOBAL_FLAGS")
    spec = _settings(plan["name"])
    node = _scope(policy, plan["name"])
    gate, job = policy.get(plan["stage"], {}), node.get("jobs", {}).get(ROLE, {})
    need(job.get("stage") == plan["stage"] and job.get("plan") == binding
         and node.get("source_qualification", {}).get(spec["schema_version"]) == gate.get("source_qualification"), "OWN_JOB")
    need(gate.get("status") == ("ADMITTED_ONE_USE" if admitted else "PREPARED_NOT_ADMITTED")
         and gate.get("execution_authorized") is admitted and gate.get("plan") == binding
         and all(gate.get(k) is False for k in ("training_authorized", "scientific_fit_authorized",
                                              "relaunch_authorized", "TEST_authorized"))
         and all(type(gate.get(k)) is int and gate[k] == v for k, v in {
             "max_invocations": 1, "claimed_invocations": 0, "completed_invocations": 0,
             "remaining_invocations": int(admitted)}.items()), "ONE_USE_GATE")
    q = _read(gate["source_qualification"])
    need(q.get("status") == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q.get("source_owner_scopes", {}).get(spec["schema_version"]) == plan["source_owners"], "SOURCE_QUALIFICATION")
    if admitted:
        work = policy["current_work"][WORK]
        need(work.get("active_stage") == plan["stage"] and work.get("active_plan") == binding
             and work.get("prepared_plan") is None and gate.get("SOURCE_backup_verified") is True, "ACTIVE_SOURCE")
        receipt, manifest = (_read(gate["SOURCE_backup"][k]) for k in ("receipt", "manifest"))
        need(receipt.get("label") == "SOURCE" and receipt.get("plan") == manifest.get("plan") == binding
             and receipt.get("manifest_sha256") == gate["SOURCE_backup"]["manifest"]["sha256"]
             and all(receipt.get(k) is True for k in ("separate_mac_disk", "F_FULLFSYNC", "independent_member_readback"))
             and type(receipt.get("members_verified")) is int
             and receipt["members_verified"] == len(manifest["files"]), "PHYSICAL_SOURCE")
        pairs = {(v["path"], v["sha256"]) for v in manifest["files"]}
        required = [binding, gate["source_qualification"]]
        required += [v for v in plan["inputs"].values() if Path(v["path"]).suffix in (".json", ".py")]
        required += [{"path": str(base.REPO / k), "sha256": v} for k, v in plan["source_owners"].items()]
        need(all((v["path"], v["sha256"]) in pairs for v in required), "SOURCE_MEMBERS")


def payload_guard(plan):
    allowed = {plan["inputs"][k]["path"] for k in PAYLOAD_KEYS}
    suffixes = (".npz", ".npy", ".pt", ".parquet", ".safetensors")
    state = {"allowed_payload_paths": sorted(allowed), "denied_attempts": 0, "physical_payload_opens": {}}
    def check(event, args):
        if event != "open" or not args or isinstance(args[0], int):
            return
        try:
            path = os.fsdecode(os.fspath(args[0]))
        except TypeError:
            return
        candidate = Path(path)
        if candidate.suffix.lower() not in suffixes and not any(s + "." in candidate.name.lower() for s in suffixes):
            return
        mode, flags = args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wa+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
        if path not in allowed or path != str(candidate) or writing:
            state["denied_attempts"] += 1
            raise PermissionError("M5_FINAL_TRAIN96_GRADIENT_UNBOUND_OR_WRITABLE_PAYLOAD:" + path)
        state["physical_payload_opens"][path] = state["physical_payload_opens"].get(path, 0) + 1
    sys.addaudithook(check)
    return state


def inspect(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO
         and base.git("branch", "--show-current") == "work/gx1-current", "CURRENT")
    binding = {"path": str(path), "sha256": sha256}
    with metadata_only():
        path = Path(path)
        need(path.is_file() and not path.is_symlink() and path.resolve() == path, "CANONICAL_PLAN_FILE")
        plan = _read(binding)
        root = Path(plan["output_root"])
        spec = _settings(plan.get("name"))
        name = spec["name"]
        need(plan.get("schema_version") == spec["schema_version"]
             and plan.get("source_commit") == base.git("rev-parse", "HEAD")
             and path == EVIDENCE / (name + "_PLAN.json") and root == EVIDENCE / name
             and root.resolve() == root and not root.exists() and not root.is_symlink(), "FRESH_CANONICAL")
        dirty = set(base.git("diff", "--name-only").splitlines()) | set(base.git("diff", "--cached", "--name-only").splitlines())
        need(dirty <= {"CURRENT_HANDOVER.md", "NEXT_RUN_POLICY.json"}
             and all(base.sha(base.REPO / k) == v for k, v in plan["source_owners"].items()), "FROZEN_SOURCE")
        policy_ref = base.ref(base.POLICY)
        policy = _read(policy_ref)
        validate_gate(policy, plan, binding, admitted=admitted)
        rebuilt = build_plan(name=name, role=ROLE, source_owners=plan["source_owners"],
                             design=plan["inputs"]["design"], runtime=plan["metadata"]["runtime"])
        need(plan == rebuilt and not torch.cuda.is_initialized(), "CANONICAL_NO_PAYLOAD_NO_CUDA")
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    return {"plan": binding, "plan_value": plan, "policy": policy_ref, "output_root": str(root),
            "preflight": not admitted, "live_runtime": live, "payload_guard": payload_guard(plan)}


@contextmanager
def no_training(counts):
    import torch
    def forbidden(*args, **kwargs):
        raise RuntimeError("M5_FINAL_TRAIN96_GRADIENT_TRAINING_OR_WRITE_FORBIDDEN")
    actual_grad, actual_load = torch.autograd.grad, torch.load
    def gradient(*args, **kwargs):
        counts["autograd_grad_calls"] += 1
        need(counts["autograd_grad_calls"] <= 6, "AUTOGRAD_LIMIT")
        return actual_grad(*args, **kwargs)
    def load(*args, **kwargs):
        counts["checkpoint_loads"] += 1
        need(counts["checkpoint_loads"] <= 1, "CHECKPOINT_LOAD_LIMIT")
        return actual_load(*args, **kwargs)
    with patch.object(torch, "save", forbidden), patch.object(torch.optim.Optimizer, "__init__", forbidden), \
         patch.object(torch.Tensor, "backward", forbidden), patch.object(torch.autograd, "backward", forbidden), \
         patch.object(torch.autograd, "grad", gradient), patch.object(torch, "load", load), \
         patch.object(targets, "fit_statistics", forbidden):
        yield


def qualify_context(plan, counts):
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as feature_owner
    from gx1.contracts import entry_model_native_input_normalization_v1 as norm
    from gx1.features import htf_features as htf
    ctx, target, stats = study.context_loader(plan)("fit", counts)
    # This original loader hashes own FIT before decode but has no after-hash.
    # Add its missing decode bookend explicitly; the old helper stays unchanged.
    need(base.ref(plan["inputs"]["fit_arrays"]["path"]) == plan["inputs"]["fit_arrays"], "OWN_FIT_AFTER_DECODE_SHA")
    provider, rows, issue = ctx["provider"], ctx["source_rows"], target["issue_ns"]
    need(ctx["population"] == "fit" and ctx["rows"] == len(rows) == len(issue) == 70579
         and np.array_equal(rows, target["source_rows"])
         and np.array_equal(ctx["truth"]["issue_ns"], issue)
         and np.all(np.diff(rows) > 0) and rows[0] >= 0 and rows[-1] < len(provider.issue_ns)
         and np.array_equal(provider.issue_ns[rows], issue)
         and np.array_equal(provider.source_row[rows], rows)
         and target["target_mask"].sum(axis=0).tolist() == [70311] * 7, "WHOLE_F1_FIT_AXES")
    ready, support = provider.readiness_report(rows), provider.support_report(rows)
    need(ready["input_not_ready"] == 0 and all(v == 0 for v in ready["failed_conditions"].values()), "ALL_FIT_INPUT_READY")
    need(all(all(v == r["physical_rows"] for v in r["observed_counts"])
             for r in support["surfaces"].values()), "PHYSICAL_WINDOWS_OBSERVED")
    normalization = ctx["normalization"]
    positions = provider._feature_positions(rows)
    categories = provider.surfaces["ctx_cat"][positions]
    domain = normalization["ctx_cat"]
    need(all(np.isin(categories[:, i], domain["domains"][name]).all()
             for i, name in enumerate(domain["field_names"])), "CATEGORY_DOMAINS")
    causal = {}
    for tf in provider.tf_tails:
        tails = provider.tf_tails[tf][rows]
        left = tails - feature_owner.WINDOWS[tf] + 1
        need(np.all(left >= 0)
             and np.all(provider.tf_times[tf][tails] + int(htf.MULTI_TF_SHIFT[tf].value) <= issue)
             and np.all(provider.tf_source_rows[tf][tails] - provider.tf_source_rows[tf][left]
                        == feature_owner.WINDOWS[tf] - 1), "CAUSAL_NATIVE_WINDOW:" + tf)
        causal[tf] = {"rows": len(rows), "window": feature_owner.WINDOWS[tf]}
    surfaces = [
        ("signal", provider.surfaces["signal"], provider._feature_positions(
            feature_owner._window_union(rows, feature_owner.MODEL_NATIVE_SEQ_LEN, len(provider.issue_ns)))),
        ("ctx_cont", provider.surfaces["ctx_cont"], positions)]
    for tf in provider.tf_tails:
        take = feature_owner._window_union(provider.tf_tails[tf][rows], feature_owner.WINDOWS[tf], len(provider.tf_times[tf]))
        surfaces.append(("mtf_" + tf.lower(), provider.tf_values[tf], take))
    physical = {}
    for name, matrix, take in surfaces:
        for left in range(0, len(take), 2048):
            norm.apply_surface_normalization(matrix[take[left:left + 2048]], normalization["surfaces"][name])
        physical[name] = len(take)
    take = np.arange(96, dtype=np.int64)
    need(all(base.digest(target[key][take]) == plan["metadata"]["panel_" + key + "_sha256"]
             for key in ("issue_ns", "source_rows"))
         and target["target_mask"][take].sum(axis=0).tolist() == [96] * 7, "EXACT_ORIGINAL_TRAIN96_PANEL")
    counts.update(input_npz_decodes=3, source_arrays_decoded=47, feature_fields_decoded=27, full_input_qualifications=1)
    return ctx, target, stats, {
        "rows": len(rows), "full_FIT_axis_authenticated": True, "SCORE_payload_used": False,
        "issue_ns_sha256": base.digest(issue), "source_rows_sha256": base.digest(rows),
        "readiness": ready, "support": support, "causal_windows": causal,
        "frozen_transform_domain_physical_rows": physical, "category_domain_all_rows": True,
        "panel_issue_ns_sha256": base.digest(issue[take]), "panel_source_rows_sha256": base.digest(rows[take]),
        "panel_known_counts": [96] * 7, "provider_gathers_before_model": 0,
        "model_constructed_at_qualification": False}


def diagnose(plan, binding, root, counts):
    import torch
    from gx1.models import native_m5_low_adverse_mean_v1 as means
    from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as runtime
    ctx, target, stats, proof = qualify_context(plan, counts)
    input_proof = base.publish_json(root, "INPUT_QUALIFICATION.json", {"plan": binding, **proof})
    current_runtime = core.future_cuda_seed_and_runtime(plan)
    model = means.build_model(input_normalization=ctx["normalization"], input_binding=ctx["input_binding"],
        architecture=plan["architecture"], task_contract=ctx["task_contract"],
        target_certificate=ctx["target_certificate"], fit_statistics=stats, device=torch.device("cuda:0"))
    counts["model_constructions"] += 1
    need(model.research_objective == plan["metadata"]["model_contract"]
         and old.cuda_state(model) == plan["metadata"]["factory"]["factory_state"]
         and old._qualification_outside(model) == plan["metadata"]["factory"]["outside"], "ORIGINAL_FACTORY_CONTRACT")
    need(base.ref(plan["inputs"]["checkpoint"]["path"]) == plan["inputs"]["checkpoint"], "CHECKPOINT_FILE_BEFORE")
    checkpoint = torch.load(plan["inputs"]["checkpoint"]["path"], map_location="cpu", weights_only=True)
    restored = frozen.restore_frozen(model, checkpoint, plan, plan["metadata"]["runtime"])
    counts["model_restores"] += 1
    need(base.ref(plan["inputs"]["checkpoint"]["path"]) == plan["inputs"]["checkpoint"], "CHECKPOINT_FILE_AFTER")
    authentication = base.publish_json(root, "CHECKPOINT_AUTHENTICATION.json", {"plan": binding, **restored})
    before, outside = old.cuda_state(model), old._qualification_outside(model)
    if plan["name"] == contract.OPTIMIZER_NAME:
        from gx1.audit.native_m5_low_adverse_optimizer_geometry_v1 import optimizer_geometry
        counts["optimizer_moment_reads"] += 1
        # Full10 is authenticated by restore_frozen above, before any moment read.
        optimizer_state = checkpoint["optimizer_state"]
        optimizer_names = checkpoint["optimizer_parameter_names"]
        def geometry(**kwargs):
            counts["optimizer_geometry_calls"] += 1
            need(counts["optimizer_geometry_calls"] == 1, "SINGLE_OPTIMIZER_GEOMETRY")
            return optimizer_geometry(**kwargs, optimizer_state=optimizer_state,
                optimizer_parameter_names=optimizer_names, recipe=plan["recipe"])
        report = runtime.audit(model, ctx, target, plan, counts, optimizer_geometry=geometry)
    else:
        report = runtime.audit(model, ctx, target, plan, counts)
    need(old.cuda_state(model) == before and old._qualification_outside(model) == outside
         and train.checkpoint_proof(checkpoint) == plan["metadata"]["checkpoint_proof"],
         "FINAL_MODEL_RNG_MODES_OUTSIDE_FULL10_BOOKENDS")
    diagnosis = base.publish_json(root, "GRADIENT_DIAGNOSIS.json", {"plan": binding, **report})
    return {"diagnosis": diagnosis, "input_qualification": input_proof,
        "checkpoint_authentication": authentication, "runtime": current_runtime,
        "state_RNG_modes_preserved": True, "checkpoint_full10_preserved": True,
        "scientific_qualification": "MECHANICAL_PANEL_DIAGNOSIS_NOT_PREDICTIVE_UTILITY"}


def _final_bookends(plan, policy_ref, guard):
    if plan["name"] == contract.OPTIMIZER_NAME:
        for source in _read(plan["inputs"]["design"])["optimizer_geometry"]["installed_sources"]:
            need(base.ref(source["installed"]["path"]) == source["installed"], "INSTALLED_OPTIMIZER_SOURCE_BOOKEND")
    need(base.ref(base.POLICY) == policy_ref
         and all(base.sha(base.REPO / k) == v for k, v in plan["source_owners"].items()), "SOURCE_POLICY_BOOKENDS")
    need(all(old.payload_stat(plan["inputs"][k]) == v for k, v in plan["payload_stat"].items())
         and all(base.ref(v["path"]) == v for v in plan["inputs"].values()
                 if Path(v["path"]).suffix in (".json", ".py"))
         and all(base.ref(plan["inputs"][k]["path"]) == plan["inputs"][k] for k in PAYLOAD_KEYS)
         and guard["denied_attempts"] == _DIRECTION_FIREWALL["denied_attempts"] == 0, "INPUT_BOOKENDS")
    need(guard["physical_payload_opens"] == plan["physical_io"]["per_path_open_counts"], "EXACT_16_INPUT_OPENS")


def run(path, sha256, *, preflight=False):
    need(Path(path).name != contract.PRICE_CONSUMED_NAME + "_PLAN.json",
        "PRICE_CONSUMED_DIAGNOSIS_NO_RELAUNCH")
    if Path(path).name == contract.PRICE_NAME + "_PLAN.json":
        return run_price(path, sha256, preflight=preflight)
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get("denied_attempts") == 0,
         "NAMED_FIREWALL_REQUIRED")
    bound = inspect(path, sha256, admitted=not preflight)
    plan, binding, policy_ref, guard = (bound[k] for k in ("plan_value", "plan", "policy", "payload_guard"))
    # The new execution contract invokes the unchanged resource/power guards once.
    execution = contract.require_execution(path, sha256, ROLE, bound_metadata=bound,
        environ=dict(os.environ), argv=sys.argv, executable=sys.executable, cwd=str(Path.cwd()))
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL", "plan": binding, "execution": execution}
    root = Path(plan["output_root"])
    root.mkdir()
    claim = base.publish_json(root, "CLAIM.json", {"plan": binding, "policy": policy_ref,
        "pid": os.getpid(), "observed_utc": datetime.now(timezone.utc).isoformat(), "execution": execution})
    def timeout(_signal, _frame):
        raise TimeoutError("M5_FINAL_TRAIN96_GRADIENT_DEADLINE")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["execution"]["internal_seconds"])
    began = time.monotonic()
    counts = dict.fromkeys(plan["limits"], 0)
    try:
        with no_training(counts):
            report = diagnose(plan, binding, root, counts)
        need(counts == plan["limits"], "EXACT_WORK_COUNTS")
        _final_bookends(plan, policy_ref, guard)
        need({p.name for p in root.iterdir()} == set(OUTPUTS) - {"RESULT.json", "TERMINAL.json"}, "EXACT_OUTPUT_INVENTORY")
        result = base.publish_json(root, "RESULT.json", {"schema_version": plan["schema_version"] + "_result",
            "complete": True, "role": ROLE, "plan": binding, "claim": claim, **report,
            "counts": counts, "elapsed_seconds": time.monotonic() - began, "execution": execution,
            "payload_guard": guard, "direction_io_firewall": _DIRECTION_FIREWALL,
            "source_unchanged": True, "policy_unchanged": True, "all_input_bookends": True,
            "TEST_accessed": False, "SCORE_payload_used": False, "training_performed": False,
            "economic_edge_proven": False})
        terminal = {"status": "COMPLETE", "exit_code": 0, "plan": binding, "claim": claim,
                    "result": result, "test_data_used": False}
        base.publish_json(root, "TERMINAL.json", terminal)
        return terminal
    except BaseException as exc:
        base.publish_json(root, "TERMINAL.json", {"status": "FAILED_CONSUMED", "exit_code": 1,
            "plan": binding, "claim": claim, "counts": counts, "error_type": type(exc).__name__,
            "error": str(exc), "test_data_used": False})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))


# Additive original7250 checkpoint diagnosis. No model/provider/loss owner is
# changed, and no consumed seven-coordinate plan is repurposed.
PRICE_CONTEXT_KEYS = (
    "feature_archive", "feature_snapshot", "native_manifest", "normalization", "input_binding",
    "target_arrays", "task_contract", "target_certificate", "fit_statistics",
    "direction_path_target_arrays", "direction_path_target_certificate",
    "direction_path_task_contract", "direction_path_fit_statistics",
    "price_fact_target_arrays", "price_fact_target_certificate",
    "price_fact_task_contract", "price_fact_fit_statistics")
PRICE_CONTEXT_PAYLOADS = ("feature_archive", "target_arrays", "direction_path_target_arrays", "price_fact_target_arrays")
PRICE_REQUIRED_SOURCES = NEW_SOURCES | {"scripts/gx1_capped_run.sh"}


def price_original_compatibility(parent):
    """Check immutable numerical owners and exact active helper ASTs against SCI."""
    import ast
    numerical = {p:h for p,h in parent["source_owners"].items()
        if p.startswith(("gx1/models/", "gx1/features/")) or p in (
        "gx1/contracts/native_m5_price_fact_targets_v1.py", "gx1/contracts/native_m5_price_fact_objective_v1.py",
        "gx1/contracts/native_m5_low_adverse_targets_v1.py", "gx1/contracts/market_state_native_m5_targets_v1.py",
        "gx1/contracts/market_state_native_m5_feature_inputs_v1.py",
        "gx1/contracts/market_state_ta_integrated_objective_v1.py", "gx1/contracts/market_state_ta_integrated_model_v1.py",
        "gx1/contracts/entry_model_native_input_normalization_v1.py",
        "gx1/audit/build_native_m5_ta_feature_cache_v1.py", "gx1/audit/native_future_state_training_v1.py",
        "gx1/audit/native_m5_price_fact_study_v1.py", "gx1/audit/native_m5_first_hit_opportunity_study_v1.py")}
    need(numerical and all(base.sha(base.REPO/p) == h for p,h in numerical.items()),
        "PRICE_ORIGINAL_NUMERICAL_OWNERS_UNCHANGED")
    selected = {"gx1/audit/native_m5_full_direction_study_v1.py": (
        "decode_npz", "_qualification_gradient_witness")}
    proof = {}
    for path, names in selected.items():
        before = base.git("show", contract.PRICE_SCI_COMMIT+":"+path)
        after = (base.REPO/path).read_text()
        def nodes(source):
            tree = ast.parse(source)
            return {name:[ast.dump(n,include_attributes=False) for n in tree.body
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name == name] for name in names}
        a,b = nodes(before),nodes(after)
        need(a == b and all(len(v) == 1 for v in a.values()), "PRICE_ORIGINAL_ACTIVE_AST")
        proof[path] = {k:hashlib.sha256(v[0].encode()).hexdigest() for k,v in a.items()}
    return {"original_source_commit":contract.PRICE_SCI_COMMIT,
        "immutable_numerical_owners":numerical,"original_active_ASTs":proof,
        "model_provider_loss_or_routing_changed":False}


def price_design_metadata():
    """Small authenticated metadata only; no checkpoint/NPZ/NN is opened."""
    parent = _read(contract.PRICE_SCI_PLAN)
    need(parent["source_commit"] == contract.PRICE_SCI_COMMIT
        and parent["model_function"] == contract.PRICE_MODEL_FUNCTION
        and parent["metadata"]["model_contract"]["global_TRAIN_M"] == contract.PRICE_GLOBAL_M,
        "PRICE_ORIGINAL_SCI_IDENTITY")
    sci_root = EVIDENCE / "M5_PRICE_FACT_FULL_DAY_SCI_20261211_001"
    manifest_ref = {"path":str(EVIDENCE/"M5_PRICE_FACT_FULL_DAY_SCI_20261211_001_FINAL_MANIFEST.json"),
        "sha256":"a68629027b4b1f24705928de7af188076dc5a3d9d829ab5273f2f73c20aa9c7e"}
    receipt_ref = {"path":str(EVIDENCE/"M5_PRICE_FACT_FULL_DAY_SCI_20261211_001_FINAL_RECEIPT.json"),
        "sha256":"7d5c9dfabf0f8dc1b8546cae2ea00003146d9780c9dc8c773b3406c67ef35d87"}
    terminal_ref = {"path":str(sci_root/"TERMINAL.json"),
        "sha256":"5912a3814a482fe11be55cd59e86b5f4cbba2ec4f80a0ff1f932627b889a0066"}
    manifest, final, terminal = (_read(v) for v in (manifest_ref,receipt_ref,terminal_ref))
    backup_binding=manifest["plan"];backup_plan=_read(backup_binding)
    need(final["plan"] == backup_binding and backup_plan.get("execution_plan") == contract.PRICE_SCI_PLAN
        and backup_plan.get("source_commit") == contract.PRICE_SCI_COMMIT
        and terminal["plan"] == contract.PRICE_SCI_PLAN and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
        and terminal["test_data_used"] is False and final["manifest_sha256"] == manifest_ref["sha256"],
        "PRICE_ORIGINAL_COMPLETE_FINAL")
    need(final.get("label") == "FINAL" and all(final.get(k) is True for k in (
        "separate_mac_disk","F_FULLFSYNC","independent_member_readback"))
        and type(final.get("members_verified")) is int and final["members_verified"] == len(manifest["files"]),
        "PRICE_ORIGINAL_DURABLE_FINAL")
    members = {(v["path"],v["sha256"]) for v in manifest["files"]}
    checkpoints = []
    for label,cursor,payload_sha,receipt_sha in contract.PRICE_CHECKPOINTS:
        checkpoint = {"path":str(sci_root/(label+".pt")),"sha256":payload_sha}
        receipt = {"path":str(sci_root/(label+"_RECEIPT.json")),"sha256":receipt_sha}
        record = _read(receipt)
        need((checkpoint["path"],checkpoint["sha256"]) in members
            and (receipt["path"],receipt["sha256"]) in members
            and record["checkpoint"] == checkpoint and record["plan"] == contract.PRICE_SCI_PLAN
            and record["cursor"] == cursor and record["cursor_semantics"] == "complete_consecutive_TRAIN_prefix",
            "PRICE_EXACT_ORIGINAL_CHECKPOINT_MEMBER")
        checkpoints.append({"label":label,"cursor":cursor,"checkpoint":checkpoint,"receipt":receipt})
    return {"schema_version":contract.PRICE_SCHEMA+"_design","name":contract.PRICE_NAME,
        "parent_scientific_plan":contract.PRICE_SCI_PLAN,"parent_scientific_terminal":terminal_ref,
        "parent_backup_plan":backup_binding,"original_initial_acceptance":backup_plan["initial_acceptance"],
        "parent_final_manifest":manifest_ref,"parent_final_receipt":receipt_ref,"checkpoints":checkpoints,
        "panels":contract.price_panels(),"TRAIN_rows":contract.PRICE_TRAIN_ROWS,
        "frozen_TRAIN_M":contract.PRICE_GLOBAL_M,"components":list(contract.PRICE_COMPONENTS),
        "factory_reference_is_new_NN_INITIAL":False,"selection_depends_on_score_or_targets":False,
        "training_authorized":False,"TEST_authorized":False}


def build_price_plan(*, source_owners, design, scope, runtime, panel_axis_qualification):
    """Compile exact original ancestry and read-only role; caller owns admission."""
    with metadata_only():
        expected = price_design_metadata(); need(_read(design) == expected, "PRICE_EXACT_DESIGN")
        authorization = _read(scope)
        need(authorization.get("name") == contract.PRICE_NAME
            and authorization.get("source_preparation_authorized") is True
            and authorization.get("training_authorized") is False
            and authorization.get("TEST_authorized") is False, "PRICE_SCOPE_ONLY")
        need(type(source_owners) is dict and PRICE_REQUIRED_SOURCES <= set(source_owners)
            and all(type(p) is str and not Path(p).is_absolute() and ".." not in Path(p).parts
                and type(h) is str and len(h) == 64 and set(h) <= set("0123456789abcdef")
                for p,h in source_owners.items()), "PRICE_SOURCE_BINDINGS")
        parent = _read(contract.PRICE_SCI_PLAN)
        compatibility = price_original_compatibility(parent)
        from gx1.audit import native_m5_price_fact_study_v1 as price
        price._old().previous._physical_backups(parent["existing_input_physical_backup"],
            [parent["inputs"][k] for k in PRICE_CONTEXT_KEYS])
        factory_ref = parent["inputs"]["warm_result"]; factory = _read(factory_ref)["factory"]
        need(factory["model_contract"] == parent["metadata"]["model_contract"], "PRICE_AUTHENTIC_FACTORY")
        inputs = {k:parent["inputs"][k] for k in PRICE_CONTEXT_KEYS}
        inputs.update({k:expected[k] for k in ("parent_scientific_plan","parent_scientific_terminal",
            "parent_final_manifest","parent_final_receipt","parent_backup_plan","original_initial_acceptance")})
        axisproof=_read(panel_axis_qualification)
        task=parent["metadata"]["model_contract"]["price_fact_task_contract"]
        need(axisproof.get("schema_version")=="gx1_price_fact_learning_panel_axes_v1"
            and axisproof.get("parent_scientific_plan")==contract.PRICE_SCI_PLAN
            and axisproof.get("price_target_arrays")==parent["inputs"]["price_fact_target_arrays"]
            and axisproof.get("axis_headers")=={k:task["array_headers"][k] for k in ("issue_ns","source_rows")}
            and axisproof.get("selected_panels")==contract.price_panels()
            and axisproof.get("member_SHA_headers_match") is True and axisproof.get("member_CRC_verified") is True
            and len(axisproof.get("panels",[]))==5,"PRICE_AXIS_QUALIFICATION")
        for panel,axes in zip(contract.price_panels(),axisproof["panels"]):
            need(axes.get("panel")==panel and all(type(axes.get(k)) is str
                and len(axes[k])==64 and set(axes[k])<=set("0123456789abcdef")
                for k in ("issue_ns_sha256","source_rows_sha256")),"PRICE_PANEL_AXIS_DIGESTS")
        inputs.update(factory_provenance=factory_ref,design=design,scope_authorization=scope,
            panel_axis_qualification=panel_axis_qualification)
        for item in expected["checkpoints"]:
            inputs[item["label"]] = item["checkpoint"]
            inputs[item["label"]+"_receipt"] = item["receipt"]
        payload_keys = list(PRICE_CONTEXT_PAYLOADS)+[c[0] for c in contract.PRICE_CHECKPOINTS]
        core.future_cuda_require_runtime(runtime)
        metadata = {k:expected[k] for k in ("panels","TRAIN_rows","frozen_TRAIN_M","components","factory_reference_is_new_NN_INITIAL")}
        metadata.update(checkpoint_labels=[c[0] for c in contract.PRICE_CHECKPOINTS],runtime=runtime,
            model_contract=parent["metadata"]["model_contract"],batch_support=parent["metadata"]["batch_support"],
            factory=factory,source_compatibility=compatibility,panel_axes=axisproof["panels"])
        plan = {"schema_version":contract.PRICE_SCHEMA,"name":contract.PRICE_NAME,"kind":KIND,
            "model_function":contract.PRICE_MODEL_FUNCTION,"profile":contract.PROFILE,"role":ROLE,
            "stage":contract.PRICE_NAME.lower(),"source_commit":base.git("rev-parse","HEAD"),
            "source_owners":dict(source_owners),"inputs":inputs,"metadata":metadata,
            "architecture":parent["architecture"],"recipe":parent["recipe"],"payload_keys":payload_keys,
            "payload_stat":{k:old.payload_stat(inputs[k]) for k in payload_keys},
            "limits":contract.price_limits(),"execution":contract.execution_profile(),
            "output_root":str(EVIDENCE/contract.PRICE_NAME),"output_names":list(OUTPUTS),"max_invocations":1,
            **{k:False for k in ("training_authorized","scientific_fit_authorized","bounded_optimizer_updates_authorized",
                "M1_used","GC_used","TEST_authorized","TEST_read_allowed","Entry_Exit_broker_orders_spending_promotion_authority")}}
        opens = {inputs[k]["path"]:(4 if k == "feature_archive" or k in metadata["checkpoint_labels"] else 3)
            for k in payload_keys}
        plan["physical_io"] = {"per_path_open_counts":opens,"total_payload_opens":sum(opens.values())}
        return contract.require_price_plan(plan)


def validate_price_gate(policy, plan, binding, *, admitted):
    """Own source/backup/admission; all training gates remain false."""
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), "PRICE_GLOBAL_CLOSED")
    work = policy["current_work"][WORK]; node = work[contract.PRICE_NODE]
    need(node.get("scope_authorization") == plan["inputs"]["scope_authorization"]
        and node.get("design") == plan["inputs"]["design"]
        and node.get("source_preparation_authorized") is True
        and node.get("training_authorized") is False and node.get("TEST_authorized") is False,
        "PRICE_OWN_SCOPE")
    gate = policy.get(plan["stage"],{})
    need(node.get("jobs",{}).get(ROLE) == {"stage":plan["stage"],"plan":binding}
        and gate.get("plan") == binding
        and gate.get("status") == ("ADMITTED_ONE_USE" if admitted else "PREPARED_NOT_ADMITTED")
        and gate.get("execution_authorized") is admitted
        and all(gate.get(k) is False for k in ("training_authorized","scientific_fit_authorized","relaunch_authorized","TEST_authorized"))
        and all(type(gate.get(k)) is int and gate[k] == v for k,v in {
            "max_invocations":1,"claimed_invocations":0,"completed_invocations":0,"remaining_invocations":int(admitted)}.items()),
        "PRICE_EXACT_ONE_USE_GATE")
    q = _read(gate["source_qualification"])
    need(node.get("source_qualification",{}).get(contract.PRICE_SCHEMA) == gate["source_qualification"]
        and q.get("status") == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q.get("source_owner_scopes",{}).get(contract.PRICE_SCHEMA) == plan["source_owners"], "PRICE_SOURCE_Q")
    if admitted:
        need(work.get("active_stage") == plan["stage"] and work.get("active_plan") == binding
            and work.get("prepared_plan") is None and gate.get("SOURCE_backup_verified") is True, "PRICE_ACTIVE_SOURCE")
        receipt,manifest = (_read(gate["SOURCE_backup"][k]) for k in ("receipt","manifest"))
        backup_binding=gate["SOURCE_backup_plan"];backup_plan=_read(backup_binding)
        need(backup_plan.get("execution_plan")==binding, "PRICE_SOURCE_BACKUP_EXECUTION_ROLE")
        need(receipt.get("label") == "SOURCE" and receipt.get("plan") == manifest.get("plan") == backup_binding
            and receipt.get("manifest_sha256") == gate["SOURCE_backup"]["manifest"]["sha256"]
            and all(receipt.get(k) is True for k in ("separate_mac_disk","F_FULLFSYNC","independent_member_readback"))
            and type(receipt.get("members_verified")) is int and receipt["members_verified"] == len(manifest["files"]), "PRICE_MAC_SOURCE")
        pairs = {(v["path"],v["sha256"]) for v in manifest["files"]}
        required = [binding,gate["source_qualification"],backup_binding]
        required += [v for v in plan["inputs"].values() if Path(v["path"]).suffix in (".json",".py")]
        required += [{"path":str(base.REPO/p),"sha256":h} for p,h in plan["source_owners"].items()]
        need(all((v["path"],v["sha256"]) in pairs for v in required), "PRICE_COMPLETE_SOURCE_MEMBERS")


def price_payload_guard(plan):
    """Reuse established exact read-only audit-hook behavior on seven inputs."""
    allowed = {plan["inputs"][k]["path"] for k in plan["payload_keys"]}
    state = {"allowed_payload_paths":sorted(allowed),"denied_attempts":0,"physical_payload_opens":{}}
    def check(event,args):
        if event != "open" or not args or isinstance(args[0],int): return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        candidate=Path(path); suffixes=(".npz",".npy",".pt",".parquet",".safetensors")
        if candidate.suffix.lower() not in suffixes and not any(s+"." in candidate.name.lower() for s in suffixes):return
        mode,flags=args[1] if len(args)>1 else None,args[2] if len(args)>2 else 0
        writing=(isinstance(mode,str) and any(c in mode for c in "wa+")) or (
            isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
        if path not in allowed or path != str(candidate) or writing:
            state["denied_attempts"]+=1
            raise PermissionError("PRICE_LEARNING_UNBOUND_OR_WRITABLE_PAYLOAD:"+path)
        state["physical_payload_opens"][path]=state["physical_payload_opens"].get(path,0)+1
    sys.addaudithook(check)
    return state


def inspect_price(path,sha256,*,admitted):
    import torch
    with metadata_only():
        path=Path(path);binding={"path":str(path),"sha256":sha256};plan=_read(binding)
        contract.require_price_plan(plan);root=Path(plan["output_root"])
        need(path == EVIDENCE/(contract.PRICE_NAME+"_PLAN.json") and path.is_file()
            and not path.is_symlink() and path.resolve()==path
            and root.resolve()==root and not root.exists() and not root.is_symlink()
            and Path.cwd().resolve()==base.REPO and base.git("branch","--show-current")=="work/gx1-current"
            and plan["source_commit"]==base.git("rev-parse","HEAD"), "PRICE_CURRENT_FRESH")
        dirty=set(base.git("diff","--name-only").splitlines())|set(base.git("diff","--cached","--name-only").splitlines())
        need(dirty<={"CURRENT_HANDOVER.md","NEXT_RUN_POLICY.json"}
            and all(base.sha(base.REPO/p)==h for p,h in plan["source_owners"].items()), "PRICE_FROZEN_SOURCE")
        policy_ref=base.ref(base.POLICY);policy=_read(policy_ref)
        validate_price_gate(policy,plan,binding,admitted=admitted)
        rebuilt=build_price_plan(source_owners=plan["source_owners"],design=plan["inputs"]["design"],
            scope=plan["inputs"]["scope_authorization"],runtime=plan["metadata"]["runtime"],
            panel_axis_qualification=plan["inputs"]["panel_axis_qualification"])
        need(plan==rebuilt and not torch.cuda.is_initialized(), "PRICE_METADATA_NO_PAYLOAD_MODEL_CUDA")
    live=core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"],live)
    return {"plan":binding,"plan_value":plan,"policy":policy_ref,"output_root":str(root),
        "preflight":not admitted,"live_runtime":live,"payload_guard":price_payload_guard(plan)}


@contextmanager
def price_no_training(counts):
    """Only counted read-only VJPs and three authenticated checkpoint loads."""
    import torch
    def forbidden(*args,**kwargs):raise RuntimeError("PRICE_LEARNING_TRAINING_OR_SAVE_FORBIDDEN")
    actual_grad,actual_load=torch.autograd.grad,torch.load
    def gradient(*args,**kwargs):
        counts["autograd_grad_calls"]+=1;need(counts["autograd_grad_calls"]<=45,"PRICE_VJP_LIMIT")
        return actual_grad(*args,**kwargs)
    def load(*args,**kwargs):
        counts["checkpoint_loads"]+=1;need(counts["checkpoint_loads"]<=3,"PRICE_CHECKPOINT_LOAD_LIMIT")
        return actual_load(*args,**kwargs)
    with patch.object(torch,"save",forbidden),patch.object(torch.optim.Optimizer,"__init__",forbidden), \
         patch.object(torch.Tensor,"backward",forbidden),patch.object(torch.autograd,"backward",forbidden), \
         patch.object(torch.autograd,"grad",gradient),patch.object(torch,"load",load):
        yield


def restore_price_frozen(model,checkpoint,parent_plan,receipt,current_runtime):
    """Original full10 proof before strict copy; optimizer/RNG remain opaque."""
    import torch
    expected_keys={"schema_version","trajectory","producer","position","model_state","optimizer_state",
        "scheduler_state","rng_state","training","optimizer_parameter_names","steps","scores"}
    cursor=receipt["cursor"];proof=receipt["proof"];trajectory=checkpoint.get("trajectory",{})
    from gx1.audit import native_m5_price_fact_study_v1 as price
    names=[n for n,_ in model.trainable_named_parameters()]
    expected_trajectory=price._price_training_trajectory(parent_plan,names)
    need(type(checkpoint) is dict and set(checkpoint)==expected_keys
        and checkpoint["schema_version"]=="gx1_native_future_state_training_checkpoint_v1"
        and trajectory==expected_trajectory and checkpoint["producer"]["original_plan"]==contract.PRICE_SCI_PLAN
        and type(cursor) is int and cursor in [v[1] for v in contract.PRICE_CHECKPOINTS]
        and checkpoint["position"]==train.position(trajectory["schedule"],cursor)
        and len(checkpoint["steps"])==cursor and checkpoint["scheduler_state"] is None
        and checkpoint["training"] is True and train.checkpoint_proof(checkpoint)==proof,
        "PRICE_FULL10_AUTHENTIC_BEFORE_COPY")
    train.runtime_compatible(trajectory["runtime_compatibility"],current_runtime)
    need(checkpoint["optimizer_parameter_names"]==names,"PRICE_EXACT_OPTIMIZER_NAMES_NO_OPTIMIZER")
    expected=model.state_dict();state=checkpoint["model_state"]
    need(set(state)==set(expected),"PRICE_STRICT_MODEL_KEYS")
    for k,v in state.items():
        need(isinstance(v,torch.Tensor) and v.device.type=="cpu" and v.shape==expected[k].shape
            and v.dtype==expected[k].dtype and bool(torch.isfinite(v).all()),"PRICE_STRICT_HEADER:"+k)
    for k,v in model.named_buffers():
        if k in expected:need(torch.equal(state[k],v.detach().cpu()),"PRICE_IMMUTABLE_BUFFER:"+k)
    rng=core.state_sha(core.training_rng())
    model.load_state_dict(state,strict=True)
    need(core.state_sha(model.state_dict())==proof["model_state"]
        and core.state_sha(core.training_rng())==rng
        and price._old()._outside(model)==receipt["outside"]
        and train.checkpoint_proof(checkpoint)==proof,"PRICE_RESTORE_FULL10_RNG_OUTSIDE_BOOKENDS")
    return {"checkpoint":receipt["checkpoint"],"cursor":cursor,"full10_proof":proof,
        "all10_authenticated_before_copy":True,"all10_preserved_after_copy":True,
        "optimizer_constructed_or_restored":False,"checkpoint_RNG_opaque_preserved":True,
        "process_RNG_preserved_by_restore":True,"new_cold_resume_claimed":False}


def diagnose_price(plan,binding,root,counts):
    import torch
    from gx1.audit import native_m5_price_fact_study_v1 as price
    from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as runtime
    from gx1.audit import native_m5_low_adverse_gradient_metrics_v1 as metrics
    docs={k:_read(v) for k,v in plan["inputs"].items() if Path(v["path"]).suffix==".json"}
    parent=docs["parent_scientific_plan"]
    ctx=price._price_context(plan,docs,counts)
    need(ctx["rows"]==contract.PRICE_TRAIN_ROWS and ctx["price_statistics"]["global_TRAIN_M"]==contract.PRICE_GLOBAL_M,
        "PRICE_AUTHENTIC_WHOLE_TRAIN_CONTEXT")
    actual_axes=[]
    for panel in contract.price_panels():
        take=slice(panel["start"],panel["stop"])
        actual_axes.append({"panel":panel,"issue_ns_sha256":base.digest(ctx["target"]["issue_ns"][take]),
            "source_rows_sha256":base.digest(ctx["target"]["source_rows"][take])})
    need(actual_axes==plan["metadata"]["panel_axes"],"PRICE_EXACT_PREBOUND_PANEL_AXES_BEFORE_MODEL")
    inputproof=base.publish_json(root,"INPUT_QUALIFICATION.json",{"plan":binding,
        "full_TRAIN_rows":ctx["rows"],"original_issue_ns_sha256":ctx["task"]["issue_ns_sha256"],
        "original_source_rows_sha256":ctx["task"]["source_rows_sha256"],"panels":contract.price_panels(),
        "original_targets_features_normalization_reused":True,"INITIAL_prediction_decoded":False})
    runtime_metadata_proof=plan["metadata"]["runtime"]
    core.future_cuda_require_runtime(runtime_metadata_proof)
    effective_runtime=core.future_cuda_seed_and_runtime(plan)
    model=price._build_price_model(plan,docs,ctx,torch.device("cuda:0"));counts["model_constructions"]+=1
    actual_factory={"initial_only":True,"authority":"INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
        "model_contract":model.research_objective,"factory_state":price._old()._state(model),
        "outside":price._old()._outside(model),"optimizer_parameter_names":[n for n,_ in model.trainable_named_parameters()]}
    need(actual_factory==plan["metadata"]["factory"],"PRICE_REPRODUCED_AUTHENTIC_FACTORY_REFERENCE")
    counts["factory_reference_constructions"]+=1
    factory_parameters={n:p.detach().to(device="cpu",copy=True) for n,p in model.trainable_named_parameters()}
    ctx["direction_loss_context"]=price._old()._direction_path_loss_context(model,ctx)
    authentications=[];results={}
    for label in plan["metadata"]["checkpoint_labels"]:
        checkpoint_ref=plan["inputs"][label];receipt=docs[label+"_receipt"]
        need(base.ref(checkpoint_ref["path"])==checkpoint_ref,"PRICE_CHECKPOINT_SHA_BEFORE")
        checkpoint=torch.load(checkpoint_ref["path"],map_location="cpu",weights_only=True)
        authentication=restore_price_frozen(model,checkpoint,parent,receipt,runtime_metadata_proof)
        counts["model_restores"]+=1
        need(base.ref(checkpoint_ref["path"])==checkpoint_ref,"PRICE_CHECKPOINT_SHA_AFTER")
        before,outside=price._old()._state(model),price._old()._outside(model)
        delta=metrics.parameter_delta(model.trainable_named_parameters(),factory_parameters)
        counts["parameter_delta_calls"]+=1
        panels=[runtime.price_audit_panel(model,ctx,plan,panel,counts) for panel in plan["metadata"]["panels"]]
        need(price._old()._state(model)==before and price._old()._outside(model)==outside
            and train.checkpoint_proof(checkpoint)==receipt["proof"],"PRICE_PANEL_STATE_RNG_FULL10_BOOKENDS")
        authentications.append(authentication)
        results[label]={"cursor":receipt["cursor"],"parameter_delta_from_factory":delta,"panels":panels,
            "state_RNG_modes_preserved":True,"checkpoint_full10_preserved":True}
        del checkpoint
    authentication=base.publish_json(root,"CHECKPOINT_AUTHENTICATION.json",{"plan":binding,"checkpoints":authentications})
    report=base.publish_json(root,"GRADIENT_DIAGNOSIS.json",{"plan":binding,"checkpoints":results,
        "factory_reference_is_new_NN_INITIAL":False,"original_model_function_unchanged":True,
        "checkpoint_or_threshold_winner_selected":False,"generalization_or_economic_edge_proven":False,
        "scope":"three_prebound_original_SCI_checkpoints_same_five_B96_TRAIN_panels_zero_updates"})
    return {"diagnosis":report,"input_qualification":inputproof,"checkpoint_authentication":authentication,
        "state_RNG_modes_preserved":True,"checkpoint_full10_preserved":True,
        "runtime_metadata_proof":runtime_metadata_proof,"effective_runtime":effective_runtime,
        "factory_reference_is_new_NN_INITIAL":False,"training_performed":False}


def run_price(path,sha256,*,preflight=False):
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get("denied_attempts")==0,"PRICE_NAMED_FIREWALL")
    bound=inspect_price(path,sha256,admitted=not preflight)
    plan,binding,policy_ref,guard=(bound[k] for k in ("plan_value","plan","policy","payload_guard"))
    execution=contract.require_price_execution(path,sha256,bound_metadata=bound,
        environ=dict(os.environ),argv=sys.argv,executable=sys.executable,cwd=str(Path.cwd()))
    if preflight:return {"status":"PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL","plan":binding,"execution":execution}
    root=Path(plan["output_root"]);root.mkdir()
    claim=base.publish_json(root,"CLAIM.json",{"plan":binding,"policy":policy_ref,"pid":os.getpid(),
        "observed_utc":datetime.now(timezone.utc).isoformat(),"execution":execution})
    def timeout(*args):raise TimeoutError("PRICE_LEARNING_DIAGNOSIS_DEADLINE_CONSUMED")
    handler=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan["execution"]["internal_seconds"])
    counts=dict.fromkeys(plan["limits"],0);began=time.monotonic()
    try:
        with price_no_training(counts):report=diagnose_price(plan,binding,root,counts)
        need(counts==plan["limits"],"PRICE_EXACT_WORK_COUNTS")
        need(base.ref(base.POLICY)==policy_ref and all(base.sha(base.REPO/p)==h for p,h in plan["source_owners"].items()),
            "PRICE_SOURCE_POLICY_BOOKENDS")
        need(all(old.payload_stat(plan["inputs"][k])==v for k,v in plan["payload_stat"].items())
            and all(base.ref(v["path"])==v for v in plan["inputs"].values()
                if Path(v["path"]).suffix in (".json",".py"))
            and all(base.ref(plan["inputs"][k]["path"])==plan["inputs"][k] for k in plan["payload_keys"])
            and guard["denied_attempts"]==_DIRECTION_FIREWALL["denied_attempts"]==0
            and guard["physical_payload_opens"]==plan["physical_io"]["per_path_open_counts"],"PRICE_INPUT_AND_EXACT_IO_BOOKENDS")
        need({p.name for p in root.iterdir()}==set(OUTPUTS)-{"RESULT.json","TERMINAL.json"},"PRICE_OUTPUT_INVENTORY")
        result=base.publish_json(root,"RESULT.json",{"schema_version":plan["schema_version"]+"_result",
            "complete":True,"role":ROLE,"plan":binding,"claim":claim,**report,"counts":counts,
            "elapsed_seconds":time.monotonic()-began,"execution":execution,"payload_guard":guard,
            "direction_io_firewall":_DIRECTION_FIREWALL,"source_unchanged":True,"policy_unchanged":True,
            "all_input_bookends":True,"test_data_used":False,"SCORE_payload_used":False,"economic_edge_proven":False})
        terminal={"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,"result":result,"test_data_used":False}
        base.publish_json(root,"TERMINAL.json",terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,"TERMINAL.json",{"status":"FAILED_CONSUMED","exit_code":1,"plan":binding,
            "claim":claim,"counts":counts,"error_type":type(exc).__name__,"error":str(exc),"test_data_used":False})
        raise
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,handler)


if __name__ == "__main__":
    main()
