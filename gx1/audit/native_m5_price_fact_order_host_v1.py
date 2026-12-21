"""Physical readiness and local receipts for the one matched AUX0 order fit."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

from gx1.contracts.gx1_capped_execution_v1 import (
    require_capped_cpu_audit_execution,
    require_capped_lock_ancestry,
)
from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

REPO = Path("/home/andre2/src/GX1_CURRENT")
EVIDENCE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
NAME = "M5_PRICE_FACT_AUX0_ORDER_20261213_001"
SCOPE_PATH = EVIDENCE / (NAME + "_HOST_SCOPE.json")
REQUALIFIED_SCOPE_PATH = EVIDENCE / (NAME + "_HOST_SCOPE_CODEX_REQUAL.json")
REQUALIFIED_QUAL_PATH = EVIDENCE / (NAME + "_SOURCE_QUALIFICATION_CODEX_REQUAL.json")
ORIGINAL_DISPATCH_SCOPE = {
    "path": str(SCOPE_PATH),
    "sha256": "c7640ce52967689e8b9229d77b1793158cf1538a1cccc3057b0bb45a287634bf",
}
HOST_ROOT = EVIDENCE / (NAME + "_PHYSICAL_REBOOT")
PLAN_PATH = EVIDENCE / (NAME + "_PLAN.json")
OUTPUT_ROOT = EVIDENCE / NAME
POLICY_KEY = "price_fact_order_control"
POLICY = REPO / "NEXT_RUN_POLICY.json"
COLLECTOR = {
    "path": str(EVIDENCE / "gx1_direction_path_host_inventory_20261210_002.py"),
    "sha256": "19986616c3c2ceac4a13ab0ff79eb37b0fbde74360dbf85b54f3f4c0ddf0b930",
}
CONTROL_BOOT = {
    "path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_PHYSICAL_REBOOT_SCI_20261212_005/RECEIPT.json"),
    "sha256": "d6468536be843f9b058afc58d1ce84821c19cc3c768221a30c1824c3fc1f2603",
}
CONTROL_FINAL = {
    "path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_SCI_20261212_005_FINAL_RECEIPT.json"),
    "sha256": "47fcfc79e55d5148abcbd1c95f4d828efdd49c5dc626b088ec30bfcd98db3927",
}
FLAGS = (
    "training_enabled", "native_training_enabled", "native_launch_authorized",
    "full_epoch_training_allowed", "full_val_allowed", "exit_training_and_evaluation_this_wave",
)
COMMAND = ["/mnt/c/Windows/System32/shutdown.exe", "/r", "/t", "0"]
MAX_AGE_SECONDS = 180
HOST_SCHEMA = "gx1_price_fact_aux0_order_host_v1"
ARCHIVE_SCHEMA = "gx1_price_fact_aux0_order_local_archive_v1"
BOOT_FILES = {
    "pre_inspection": HOST_ROOT / "PRE_INSPECTION.json",
    "dispatch": HOST_ROOT / "DISPATCH.json",
    "postboot_proof": HOST_ROOT / "POSTBOOT_PROOF.json",
}


def need(ok, reason):
    if not ok:
        raise ValueError("ORDER_HOST_" + reason)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def utc(value):
    need(type(value) is str, "UTC_STRING")
    matched = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?(?:Z|\+00:00)", value)
    need(matched is not None, "UTC_FORMAT")
    start, fraction = matched.groups()
    return datetime.fromisoformat(start + "." + (fraction or "").ljust(6, "0")[:6] + "+00:00")


def digest_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def typed(binding, expected=None):
    need(type(binding) is dict and set(binding) == {"path", "sha256"}
         and type(binding["path"]) is str and type(binding["sha256"]) is str
         and re.fullmatch(r"[0-9a-f]{64}", binding["sha256"]) is not None, "TYPED_REF")
    path = Path(binding["path"])
    need(path.is_absolute() and str(path) == binding["path"] and path.resolve() == path
         and path.is_file() and not path.is_symlink()
         and (expected is None or path == expected), "REF_CANONICAL_PATH")
    return path


def file_ref(path):
    need(path.is_absolute() and path.resolve() == path and path.is_file()
         and not path.is_symlink(), "CANONICAL_FILE")
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": digest_stream(stream)}


def json_pairs(pairs):
    output = {}
    for key, value in pairs:
        need(key not in output, "DUPLICATE_JSON")
        output[key] = value
    return output


def read(binding, expected=None):
    path = typed(binding, expected)
    need(path.suffix == ".json", "METADATA_ONLY")
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == binding["sha256"], "JSON_SHA")
    value = json.loads(raw, object_pairs_hook=json_pairs)
    need(type(value) is dict, "JSON_OBJECT")
    return value


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def publish(path, value):
    raw = encoded(value)
    _publish_bytes(path, raw)
    need(path.read_bytes() == raw, "PUBLICATION_READBACK")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def head_clear(source_commit):
    need(Path.cwd().resolve() == REPO and git("branch", "--show-current") == "work/gx1-current"
         and git("rev-parse", "HEAD") == source_commit, "CURRENT_BRANCH_HEAD")
    unexpected = set(git("diff", "--name-only", "HEAD").splitlines()) - {
        "NEXT_RUN_POLICY.json", "CURRENT_HANDOVER.md",
    }
    need(not unexpected and not git("ls-files", "--others", "--exclude-standard"), "SOURCE_CHANGES")


def build_scope(source_commit, source_qualification):
    """Compile only the operator-approved named reboot scope, with no host action."""
    need(type(source_commit) is str and re.fullmatch(r"[0-9a-f]{40}", source_commit), "SOURCE_COMMIT")
    typed(source_qualification, EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json"))
    return {
        "schema_version": HOST_SCHEMA + "_scope",
        "name": NAME,
        "source_commit": source_commit,
        "source_qualification": source_qualification,
        "collector": COLLECTOR,
        "previous_fit_boot": CONTROL_BOOT,
        "control_final": CONTROL_FINAL,
        "physical_reboot_authorized": True,
        "training_authority": False,
        "TEST_authorized": False,
    }


def build_requalified_scope(source_commit, source_qualification, requalification):
    from gx1.audit import native_m5_price_fact_order_codex_identity_v1 as codex
    typed(source_qualification, REQUALIFIED_QUAL_PATH)
    prior = read(ORIGINAL_DISPATCH_SCOPE, SCOPE_PATH)
    scope_record(ORIGINAL_DISPATCH_SCOPE, prior["source_commit"])
    record = codex.require_requalification(requalification)
    need(re.fullmatch(r"[0-9a-f]{40}", source_commit) is not None, "REQUALIFIED_SOURCE_COMMIT")
    return {
        **prior, "source_commit": source_commit, "source_qualification": source_qualification,
        "collector": record["qualified_collector"], "codex_requalification": requalification,
        "dispatch_scope": ORIGINAL_DISPATCH_SCOPE, "physical_reboot_authorized": False,
    }


def scope_record(binding, source_commit):
    path = typed(binding)
    need(path in (SCOPE_PATH, REQUALIFIED_SCOPE_PATH), "EXACT_SCOPE_PATH")
    scope = read(binding)
    expected = (build_scope(source_commit, scope["source_qualification"]) if path == SCOPE_PATH
                else build_requalified_scope(source_commit, scope["source_qualification"],
                                             scope["codex_requalification"]))
    need(scope == expected, "EXACT_SCOPE")
    qualify = read(scope["source_qualification"])
    need(qualify.get("source_commit") == source_commit, "QUALIFIED_SOURCE_COMMIT")
    previous = read(CONTROL_BOOT)
    control = read(CONTROL_FINAL)
    need(previous.get("status") == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
         and previous["after"]["physical_windows_boot_id"] == 34
         and control.get("storage_scope") == "local_3090" and control.get("label") == "FINAL"
         and control.get("independent_member_readback") is True and control.get("fsync") is True,
         "COMPLETED_CONTROL_RECEIPTS")
    return scope, previous


def closed_policy(binding):
    policy_ref = file_ref(POLICY)
    policy = read(policy_ref, POLICY)
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    gate = node[POLICY_KEY]
    need(all(policy.get(flag) is False for flag in FLAGS)
         and all(work.get(key) is None and node.get(key) is None for key in ("active_plan", "active_stage"))
         and gate.get("host_scope") == binding and gate.get("training_authorized") is False
         and gate.get("TEST_authorized") is False, "IDLE_SCOPED_POLICY")
    return policy_ref


def capped():
    proof = require_capped_cpu_audit_execution()
    need(proof["memory_max"] == proof["memory_high"] == 4 * 1024**3
         and proof["swap"] == 512 * 1024**2 and proof["pids"] == 64
         and proof["cpu_affinity"] == list(range(8)) and proof["numerical_threads"] == 1,
         "EXACT_CAPPED_AUDIT")
    return {**proof, "lock": require_capped_lock_ancestry()}


def load_collector():
    path = typed(COLLECTOR)
    need(file_ref(path) == COLLECTOR, "COLLECTOR_SHA_BEFORE")
    spec = importlib.util.spec_from_file_location("gx1_order_pinned_host_inventory", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(file_ref(path) == COLLECTOR, "COLLECTOR_SHA_AFTER")
    return module


def boot_from(windows, distro_boot):
    event = windows["boot_event"]
    need(event.get("provider") == "Microsoft-Windows-Kernel-General" and event.get("event_id") == 12
         and type(event.get("record_id")) is int and event["record_id"] > 0
         and type(windows.get("physical_windows_boot_id")) is int and windows["physical_windows_boot_id"] > 0
         and type(distro_boot) is str
         and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", distro_boot),
         "BOOT_IDENTITY")
    return {"physical_windows_boot_id": windows["physical_windows_boot_id"],
            "windows_boot_utc": utc(windows["windows_boot_utc"]).isoformat(),
            "wsl_boot_id": distro_boot, "event_record_id": event["record_id"],
            "event_utc": utc(event["time_created_utc"]).isoformat()}


def advances(before, after):
    return (
        after["physical_windows_boot_id"] > before["physical_windows_boot_id"]
        and utc(after["windows_boot_utc"]) > utc(before["windows_boot_utc"])
        and after["wsl_boot_id"] != before["wsl_boot_id"]
        and after["event_record_id"] > before["event_record_id"]
        and utc(after["event_utc"]) > utc(before["event_utc"])
    )


def fresh(observed):
    need(0 <= (datetime.now(timezone.utc) - utc(observed)).total_seconds() <= MAX_AGE_SECONDS,
         "FRESH_HOST_OBSERVATION")


def clear_inventory(observation, collector_ref=COLLECTOR):
    """Use the existing complete Windows/all-distro classification and idle rules."""
    need(observation.get("schema_version") == "gx1_first_side_host_inventory_v1"
         and observation.get("source") == observation.get("source_bookend") == collector_ref,
         "OBSERVATION_COLLECTOR")
    unsealed = {key: value for key, value in observation.items() if key != "contract_sha256"}
    raw = json.dumps(unsealed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    need(hashlib.sha256(raw).hexdigest() == observation.get("contract_sha256"), "OBSERVATION_SEAL")
    fresh(observation["completed_utc"])
    start = utc(observation["observed_utc"])
    completed = utc(observation["completed_utc"])
    need(0 <= (completed - start).total_seconds() <= MAX_AGE_SECONDS, "OBSERVATION_DURATION")
    linux, windows, classification = (observation[key] for key in ("linux", "windows", "classification"))
    blockers = [*windows["errors"], *linux["errors"], *classification["unknowns"],
                *classification["active_workloads"]]
    if observation["complete"] is not True:
        blockers.append("collector_incomplete")
    distros = linux["distros"]
    need(windows["running_WSL_distros"] and sorted(windows["running_WSL_distros"]) ==
         sorted(distro["name"] for distro in distros), "ALL_RUNNING_DISTROS_OBSERVED")
    for distro in distros:
        if distro["root_visibility"] is not True:
            blockers.append({"root_visibility": distro["name"]})
        blockers.extend([*distro["lock_holders"], *distro["non_system_writers"], *distro["read_errors"],
                         *distro["package_state"]["active_transactions"]])
    allowed = {"known_system", "known_maintenance", "inspection_ancestor", "idle_foreground_prompt"}
    for row in [*windows["processes"], *(p for d in distros for p in d["processes"])]:
        if row.get("classification") not in allowed or row.get("identity_proven") is not True or not row.get("identity_evidence"):
            blockers.append({"unclassified_pid": row.get("pid"), "name": row.get("name")})
    update = windows["updates_installers"]
    if any(update[key] is not False for key in ("CBS_reboot_pending", "WU_reboot_pending", "reboot_in_progress")) or update["active_installers"]:
        blockers.append("update_or_installer_state")
    target = next(distro for distro in distros if distro["name"] == "Ubuntu-22.04")
    return boot_from(windows, target["wsl_boot_id"]), blockers


def collect(collector_ref=COLLECTOR):
    collector = typed(collector_ref)
    need(file_ref(collector) == collector_ref, "COLLECTOR_SHA_BEFORE")
    result = subprocess.run([sys.executable, "-B", str(collector)], cwd=REPO,
                            capture_output=True, text=True, timeout=MAX_AGE_SECONDS, check=True)
    need(file_ref(collector) == collector_ref, "COLLECTOR_SHA_AFTER")
    observation = json.loads(result.stdout, object_pairs_hook=json_pairs)
    boot, blockers = clear_inventory(observation, collector_ref)
    if blockers:
        summary = [{key: item[key] for key in ("name", "unclassified_pid", "where", "root_visibility")
                    if key in item} if isinstance(item, dict) else item for item in blockers]
        HOST_ROOT.mkdir(exist_ok=True)
        path = HOST_ROOT / ("BLOCKED_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        publish(path, {"observed_utc": stamp(), "boot": boot, "blockers": summary,
                       "observation": observation, "training_authority": False})
        raise ValueError("ORDER_HOST_INVENTORY_BLOCKED " + json.dumps(summary))
    return boot, observation


def current_live_boot():
    value = load_collector().boot_identity()
    return boot_from(value, value["wsl_boot_id"])


def identity(binding, source_commit):
    return {"name": NAME, "scope": binding, "source_commit": source_commit,
            "training_authority": False}


def inspect_pre(scope_ref, source_commit, previous):
    dest = BOOT_FILES["pre_inspection"]
    need(not dest.exists() and not (HOST_ROOT / "INTENT.json").exists(), "PRE_INSPECTION_FRESH")
    boot, observation = collect()
    need(boot["physical_windows_boot_id"] >= previous["after"]["physical_windows_boot_id"],
         "PRIOR_BOOT_ROLLBACK")
    head_clear(source_commit)
    closed_policy(scope_ref)
    HOST_ROOT.mkdir(exist_ok=True)
    return publish(dest, {"schema_version": HOST_SCHEMA + "_pre", **identity(scope_ref, source_commit),
                          "observed_utc": observation["completed_utc"], "boot": boot, "observation": observation,
                          "readiness_clearance": True})


def check_identity(record, schema, scope_ref, source_commit):
    need(record.get("schema_version") == HOST_SCHEMA + schema
         and all(record.get(key) == value for key, value in identity(scope_ref, source_commit).items()),
         "RECORD_SCOPE_IDENTITY")


def reserve_daily_reboot(boot, scope):
    """Both CURRENT dispatchers share one immutable reservation per physical boot."""
    number = boot["physical_windows_boot_id"]
    now = stamp()
    # The actual Windows start follows any accepted GX1 dispatch. A manual boot
    # also supplies a fresh host. Neither a new WSL ID nor midnight resets this.
    latest = max(utc(boot[k]) for k in ("windows_boot_utc", "event_utc"))
    need(type(number) is int and number > 0 and (utc(now) - latest).total_seconds() >= 86400,
         "ROLLING_24H_REBOOT_LIMIT")
    return publish(EVIDENCE / f"GX1_REBOOT_FROM_WINDOWS_BOOT_{number}.json",
                   dict(before=boot, observed_utc=now, scope=scope, retry_authorized=False))


def dispatch(scope_ref, source_commit):
    pre_ref = file_ref(BOOT_FILES["pre_inspection"])
    pre = read(pre_ref, BOOT_FILES["pre_inspection"])
    check_identity(pre, "_pre", scope_ref, source_commit)
    need(pre["readiness_clearance"] is True, "PRE_INSPECTION_NOT_READY")
    intent_path = HOST_ROOT / "INTENT.json"
    dest = BOOT_FILES["dispatch"]
    need(not intent_path.exists() and not dest.exists(), "ONE_REBOOT_INTENT_ONLY")
    boot, observation = collect()
    need(boot == pre["boot"] == current_live_boot(), "EXACT_PRE_REBOOT_BOOKEND")
    head_clear(source_commit)
    policy_ref = closed_policy(scope_ref)
    fresh(observation["completed_utc"])
    daily = reserve_daily_reboot(boot, scope_ref)
    intent_ref = publish(intent_path, {"schema_version": HOST_SCHEMA + "_intent", "daily_reservation": daily,
        **identity(scope_ref, source_commit), "observed_utc": stamp(), "before": boot,
        "pre_inspection": pre_ref, "policy": policy_ref, "command": COMMAND,
        "dispatch_observation": observation, "force": False, "retry_authorized": False})
    result = subprocess.run(COMMAND, capture_output=True, timeout=30, check=False)
    dispatch_ref = publish(dest, {"schema_version": HOST_SCHEMA + "_dispatch",
        **identity(scope_ref, source_commit), "observed_utc": stamp(), "before": boot,
        "pre_inspection": pre_ref, "intent": intent_ref, "command": COMMAND, "force": False,
        "retry_authorized": False, "returncode": result.returncode,
        "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "stderr_sha256": hashlib.sha256(result.stderr).hexdigest()})
    need(result.returncode == 0, "NONFORCE_REBOOT_REJECTED")
    return dispatch_ref


def checked_dispatch(scope_ref, source_commit, pre_ref, dispatch_ref):
    pre = read(pre_ref, BOOT_FILES["pre_inspection"])
    ticket = read(dispatch_ref, BOOT_FILES["dispatch"])
    intent = read(ticket["intent"], HOST_ROOT / "INTENT.json")
    for record, schema in ((pre, "_pre"), (ticket, "_dispatch"), (intent, "_intent")):
        check_identity(record, schema, scope_ref, source_commit)
    need(pre["readiness_clearance"] is True and pre["boot"] == ticket["before"] == intent["before"]
         and type(ticket["returncode"]) is int and ticket["returncode"] == 0
         and all(item["command"] == COMMAND and item["pre_inspection"] == pre_ref
                 and item["force"] is item["retry_authorized"] is False for item in (ticket, intent)),
         "ACCEPTED_ONE_USE_NONFORCE_REBOOT")
    return pre, ticket


def dispatch_identity(scope_ref, scope):
    binding = scope.get("dispatch_scope", scope_ref)
    return binding, read(binding)["source_commit"]


def inspect_post(scope_ref, source_commit, cap):
    pre_ref = file_ref(BOOT_FILES["pre_inspection"])
    dispatch_ref = file_ref(BOOT_FILES["dispatch"])
    scope, _ = scope_record(scope_ref, source_commit)
    dispatch_ref_scope, dispatch_commit = dispatch_identity(scope_ref, scope)
    pre, ticket = checked_dispatch(dispatch_ref_scope, dispatch_commit, pre_ref, dispatch_ref)
    dest = BOOT_FILES["postboot_proof"]
    need(not dest.exists(), "POSTBOOT_PROOF_FRESH")
    boot, observation = collect(scope["collector"])
    if "codex_requalification" in scope:
        requal = read(scope["codex_requalification"])
        need(boot == read(requal["blocked_observation"])["boot"], "REQUALIFIED_SAME_UNUSED_BOOT")
    need(advances(pre["boot"], boot)
         and utc(ticket["observed_utc"]) < utc(boot["event_utc"]) <= utc(observation["completed_utc"]),
         "NEW_WINDOWS_WSL_AND_EVENT")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.gx1_capped_execution_v1 import _native_ta_accuracy_bias_evaluation_power_proof

    runtime = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(runtime, runtime)
    power = _native_ta_accuracy_bias_evaluation_power_proof({"plan_value": {"metadata": {"runtime": runtime}},
                                                           "live_runtime": runtime})
    need(not torch.cuda.is_initialized() and runtime["cuda_initialized"] is False
         and runtime["no_model_or_checkpoint_opened"] is True and runtime["source_commit"] == source_commit
         and runtime["physical_windows_boot_id"] == boot["physical_windows_boot_id"]
         and runtime["wsl_boot_id"] == boot["wsl_boot_id"] and current_live_boot() == boot,
         "EXACT_IDLE_POSTBOOT_RUNTIME")
    need(power["exact_power_verified_before_NN"] is True and power["target_power_limit_w"] == 200
         and power["gpu_uuid"] == runtime["gpu"]["uuid"], "EXACT_SIGNED_NVML_200W")
    for record in (runtime, power, observation):
        fresh(record.get("completed_utc", record["observed_utc"]))
    head_clear(source_commit)
    closed_policy(scope_ref)
    return publish(dest, {"schema_version": HOST_SCHEMA + "_postboot", **identity(scope_ref, source_commit),
        "status": "PASS_NEW_PHYSICAL_BOOT_QUALIFIED", "observed_utc": stamp(),
        "before": pre["boot"], "after": boot, "pre_inspection": pre_ref, "dispatch": dispatch_ref,
        "runtime": runtime, "power_proof": power, "observation": observation,
        "readiness_clearance": True, "capped_execution": cap})


def require_current_order_boot(boot_refs, *, source_commit, live_runtime):
    """Reauthenticate the named boot evidence and the trainer's live runtime metadata."""
    need(type(boot_refs) is dict and set(boot_refs) == {"scope", *BOOT_FILES}, "EXACT_BOOT_REFS")
    scope_ref = boot_refs["scope"]
    scope, _ = scope_record(scope_ref, source_commit)
    dispatch_ref_scope, dispatch_commit = dispatch_identity(scope_ref, scope)
    pre, _ = checked_dispatch(dispatch_ref_scope, dispatch_commit, boot_refs["pre_inspection"], boot_refs["dispatch"])
    post = read(boot_refs["postboot_proof"], BOOT_FILES["postboot_proof"])
    check_identity(post, "_postboot", scope_ref, source_commit)
    need(post.get("status") == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED" and post["readiness_clearance"] is True
         and post["pre_inspection"] == boot_refs["pre_inspection"] and post["dispatch"] == boot_refs["dispatch"]
         and post["before"] == pre["boot"] and advances(post["before"], post["after"]),
         "EXACT_POSTBOOT_CHAIN")
    need(post["observation"]["source"] == post["observation"]["source_bookend"] == scope["collector"],
         "EXACT_POSTBOOT_COLLECTOR")
    if "codex_requalification" in scope:
        need(post["after"] == read(read(scope["codex_requalification"])["blocked_observation"])["boot"],
             "REQUALIFIED_CURRENT_UNUSED_BOOT")
    before_launch = {key: value for key, value in live_runtime.items() if key != "observed_utc"}
    observed = {key: value for key, value in post["runtime"].items() if key != "observed_utc"}
    need(before_launch == observed and observed.get("source_commit") == source_commit
         and observed.get("cuda_initialized") is False and observed.get("no_model_or_checkpoint_opened") is True
         and observed["physical_windows_boot_id"] == post["after"]["physical_windows_boot_id"]
         and observed["wsl_boot_id"] == post["after"]["wsl_boot_id"]
         and post["power_proof"]["exact_power_verified_before_NN"] is True
         and post["power_proof"]["target_power_limit_w"] == 200
         and post["power_proof"]["gpu_uuid"] == live_runtime["gpu"]["uuid"],
         "POSTBOOT_LIVE_RUNTIME_CHANGED")
    fresh(live_runtime["observed_utc"])
    return post


def archive_member(binding, label):
    path = typed(binding)
    try:
        path.relative_to(REPO)
        in_repo = True
    except ValueError:
        in_repo = False
    if in_repo:
        need(path == POLICY or path.suffix in {".py", ".sh", ".md", ".json", ".yml", ".yaml", ".toml", ".ps1"},
             "SOURCE_REPO_MEMBER")
    else:
        need(path.is_relative_to(EVIDENCE)
             and (path.suffix in {".json", ".py", ".sh", ".ps1", ".log"}
                  or label == "FINAL" and path.is_relative_to(OUTPUT_ROOT) and path.suffix in {".pt", ".npz"}),
             "EXACT_LOCAL_EVIDENCE_MEMBER")
    return path


def archive_local(label, plan_ref, refs):
    """Create and read back the one fresh local SOURCE or FINAL archive."""
    need(label in {"SOURCE", "FINAL"}, "ARCHIVE_LABEL")
    plan = read(plan_ref, PLAN_PATH)
    need(plan["name"] == NAME and plan["source_commit"] == git("rev-parse", "HEAD"), "ARCHIVE_PLAN")
    need(type(refs) is list and refs, "ARCHIVE_REFS")
    members = {str(archive_member(ref, label)): ref for ref in refs}
    need(len(members) == len(refs) and members.get(str(PLAN_PATH)) == plan_ref, "ARCHIVE_BOUND_MEMBERS")
    if label == "SOURCE":
        expected = {str(REPO / key): {"path": str(REPO / key), "sha256": digest}
                    for key, digest in plan["source_owners"].items()}
        need(all(members.get(path) == ref for path, ref in expected.items()), "ARCHIVE_SOURCE_OWNERS")
        need(all(str(path) in members for path in (SCOPE_PATH, *BOOT_FILES.values(), HOST_ROOT / "INTENT.json")),
             "ARCHIVE_BOOT_CHAIN")
    else:
        terminal = read(members[str(OUTPUT_ROOT / "TERMINAL.json")], OUTPUT_ROOT / "TERMINAL.json")
        need(terminal.get("plan") == plan_ref, "ARCHIVE_EXACT_TERMINAL")
        needed = {"CLAIM.json", "TERMINAL.json"}
        if terminal.get("status") == "COMPLETE":
            needed.add("RESULT.json")
        need(all(str(OUTPUT_ROOT / leaf) in members for leaf in needed), "ARCHIVE_COMPLETE_TERMINAL")
    prefix = EVIDENCE / (NAME + "_" + label)
    manifest_path = prefix.with_suffix(".manifest.json")
    receipt_path = prefix.with_suffix(".receipt.json")
    target = prefix.with_suffix(".tar.gz")
    need(not any(path.exists() or path.is_symlink() for path in (manifest_path, receipt_path, target)),
         "ARCHIVE_FRESH_OUTPUTS")
    inventory = [{"member": f"files/{index:04d}/{Path(path).name}", **ref}
                 for index, (path, ref) in enumerate(sorted(members.items()))]
    manifest = {"schema_version": ARCHIVE_SCHEMA + "_manifest", "name": NAME, "label": label,
                "plan": plan_ref, "members": inventory}
    raw = encoded(manifest)
    with tempfile.TemporaryDirectory(prefix="gx1-order-archive-", dir="/tmp") as directory:
        stage = Path(directory) / target.name
        need(stage.parent.stat().st_dev == EVIDENCE.stat().st_dev, "ARCHIVE_SAME_LOCAL_DISK")
        with tarfile.open(stage, "x:gz", compresslevel=1) as bundle:
            header = tarfile.TarInfo("MANIFEST.json")
            header.size = len(raw)
            bundle.addfile(header, io.BytesIO(raw))
            for member in inventory:
                path = Path(member["path"])
                with path.open("rb") as stream:
                    header = tarfile.TarInfo(member["member"])
                    header.size = os.fstat(stream.fileno()).st_size
                    bundle.addfile(header, stream)
        with stage.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(stage, target, follow_symlinks=False)
    with target.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as bundle:
        header = bundle.next()
        need(header is not None and header.name == "MANIFEST.json"
             and bundle.extractfile(header).read() == raw, "ARCHIVE_MANIFEST_READBACK")
        for member in inventory:
            header = bundle.next()
            need(header is not None and header.name == member["member"] and header.isfile()
                 and digest_stream(bundle.extractfile(header)) == member["sha256"], "ARCHIVE_MEMBER_READBACK")
        need(bundle.next() is None, "ARCHIVE_EXACT_INVENTORY")
        os.fsync(stream.fileno())
    manifest_ref = publish(manifest_path, manifest)
    directory_handle = os.open(EVIDENCE, os.O_DIRECTORY)
    try:
        os.fsync(directory_handle)
    finally:
        os.close(directory_handle)
    return publish(receipt_path, {"schema_version": ARCHIVE_SCHEMA + "_receipt", "name": NAME,
        "label": label, "plan": plan_ref, "manifest": manifest_ref, "archive": file_ref(target),
        "archive_bytes": target.stat().st_size, "members_verified": len(inventory),
        "storage_scope": "local_3090", "separate_disk": False,
        "independent_member_readback": True, "fsync_file_and_parent": True, "observed_utc": stamp()})


def scope_archive_refs(scope_ref):
    scope = read(scope_ref)
    refs = [scope["collector"]]
    if "codex_requalification" in scope:
        requal = scope["codex_requalification"]
        refs += [scope["dispatch_scope"], requal, read(requal)["blocked_observation"], COLLECTOR]
    return refs


def require_order_archive(receipt_ref, plan_ref, label):
    """Authenticate the independent archive receipt and exact handoff members using metadata."""
    need(label in {"SOURCE", "FINAL"}, "ARCHIVE_LABEL")
    prefix = EVIDENCE / (NAME + "_" + label)
    receipt = read(receipt_ref, prefix.with_suffix(".receipt.json"))
    manifest = read(receipt["manifest"], prefix.with_suffix(".manifest.json"))
    plan = read(plan_ref, PLAN_PATH)
    for record, schema in ((receipt, "_receipt"), (manifest, "_manifest")):
        need(record.get("schema_version") == ARCHIVE_SCHEMA + schema and record.get("name") == NAME
             and record.get("label") == label and record.get("plan") == plan_ref, "ARCHIVE_RECEIPT_PLAN_SCOPE")
    archive_path = typed(receipt["archive"], prefix.with_suffix(".tar.gz"))
    members = {entry["path"]: {"path": entry["path"], "sha256": entry["sha256"]} for entry in manifest["members"]}
    need(len(members) == len(manifest["members"]) == receipt["members_verified"]
         and type(receipt["archive_bytes"]) is int and receipt["archive_bytes"] > 0
         and archive_path.stat().st_size == receipt["archive_bytes"]
         and archive_path.stat().st_dev == EVIDENCE.stat().st_dev
         and receipt["storage_scope"] == "local_3090" and receipt["separate_disk"] is False
         and receipt["independent_member_readback"] is receipt["fsync_file_and_parent"] is True
         and members.get(str(PLAN_PATH)) == plan_ref, "ARCHIVE_EXACT_DURABLE_RECEIPT")
    if label == "SOURCE":
        need(file_ref(archive_path) == receipt["archive"], "ARCHIVE_SOURCE_BYTES")
        boot = plan["metadata"]["physical_reboot"]
        scope_refs = [*boot.values(), plan["source_qualification"], plan["inputs"]["scope_authorization"]]
        scope_refs.append(read(boot["dispatch"], BOOT_FILES["dispatch"])["intent"])
        scope_refs.extend(scope_archive_refs(boot["scope"]))
        scope_refs.extend({"path": str(REPO / key), "sha256": digest}
                          for key, digest in plan["source_owners"].items())
        need(all(members.get(ref["path"]) == ref for ref in scope_refs), "ARCHIVE_SOURCE_EXACT_PLAN_MEMBERS")
    else:
        terminal_ref = members[str(OUTPUT_ROOT / "TERMINAL.json")]
        terminal = read(terminal_ref, OUTPUT_ROOT / "TERMINAL.json")
        result = terminal.get("result")
        need(terminal.get("plan") == plan_ref and members.get(str(OUTPUT_ROOT / "CLAIM.json")) == terminal["claim"]
             and (terminal.get("status") != "COMPLETE" or members.get(str(OUTPUT_ROOT / "RESULT.json")) == result),
             "ARCHIVE_FINAL_EXACT_TERMINAL_CHAIN")
    return receipt


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    phases = parser.add_subparsers(dest="phase", required=True)
    for role in ("inspect-pre", "dispatch", "inspect-post"):
        phases.add_parser(role, allow_abbrev=False).add_argument("--scope-sha256", required=True)
    archive = phases.add_parser("archive", allow_abbrev=False)
    archive.add_argument("label", choices=("SOURCE", "FINAL"))
    archive.add_argument("--plan-sha256", required=True)
    archive.add_argument("--refs-sha256", required=True)
    args = parser.parse_args()
    cap = capped()
    source_commit = git("rev-parse", "HEAD")
    head_clear(source_commit)
    if args.phase == "archive":
        refs_path = EVIDENCE / (NAME + "_" + args.label + "_ARCHIVE_REFS.json")
        refs = read({"path": str(refs_path), "sha256": args.refs_sha256}, refs_path)
        plan_ref = {"path": str(PLAN_PATH), "sha256": args.plan_sha256}
        need(refs.get("plan") == plan_ref and refs.get("label") == args.label
             and set(refs) == {"plan", "label", "refs"}, "ARCHIVE_EXACT_CONFIG")
        out = archive_local(args.label, plan_ref, refs["refs"])
    else:
        if args.phase == "inspect-post":
            policy = read(file_ref(POLICY), POLICY)
            binding = policy["current_work"]["direction_low_adverse_work"][POLICY_KEY]["host_scope"]
            need(binding["sha256"] == args.scope_sha256, "EXACT_POSTBOOT_SCOPE_ARG")
        else:
            binding = {"path": str(SCOPE_PATH), "sha256": args.scope_sha256}
        _, previous = scope_record(binding, source_commit)
        closed_policy(binding)
        if args.phase == "inspect-pre":
            out = inspect_pre(binding, source_commit, previous)
        elif args.phase == "dispatch":
            out = dispatch(binding, source_commit)
        else:
            out = inspect_post(binding, source_commit, cap)
    print(json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
