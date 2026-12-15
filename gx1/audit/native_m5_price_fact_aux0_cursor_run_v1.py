"""One-use zero-update AUX0 timing and gate attribution on five fixed TRAIN panels."""

import argparse
import hashlib
import mmap
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from gx1.audit import native_m5_price_fact_session_gate_v1 as gate
from gx1.audit import native_m5_price_fact_aux0_cursor_measure_v1 as measurement
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.audit import native_m5_h1_linear_host_v1 as archive
from gx1.contracts import native_m5_price_fact_batch_order_v1 as batch_order

NAME = "M5_PRICE_FACT_AUX0_CURSOR_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
DEADLINE = 720
AUX0 = "M5_PRICE_FACT_AUX0_SCI_20261212_005"
OLD_GATE = "M5_PRICE_FACT_SESSION_GATE_20261213_003"
CURSORS = (3328, 3584)
PRE2025_NAME = "M5_PRICE_FACT_AUX0_PRE2025_20261215_001"
PRE2025_KEY = PRE2025_NAME.lower()
PRE2025_POLICY_KEY = "price_fact_aux0_pre2025_replay"
PRE2025_ROOT = host.EVIDENCE / PRE2025_NAME
PRE2025_PLAN = PRE2025_ROOT.with_name(PRE2025_NAME + "_PLAN.json")
PRE2025_QUALIFICATION = PRE2025_ROOT.with_name(PRE2025_NAME + "_SOURCE_QUALIFICATION.json")
PRE2025_PREFLIGHT = PRE2025_ROOT.with_name(PRE2025_NAME + "_PREFLIGHT.json")
PRE2025_RUN_LOG = PRE2025_ROOT.with_name(PRE2025_NAME + "_RUN.log")
_STEP_INDEX = re.compile(rb'^      "(canonical_batch|logical_index)": ([0-9]+),?$', re.MULTILINE)
EXTRA_SOURCES = (
    "gx1/audit/native_m5_price_fact_aux0_cursor_run_v1.py",
    "gx1/audit/native_m5_price_fact_aux0_cursor_measure_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "tests/test_native_m5_price_fact_aux0_cursor_measure_v1.py",
)


def need(ok, field):
    if not ok:
        raise ValueError("AUX0_CURSOR_" + field)


def ref(name, digest):
    return {"path": str(host.EVIDENCE / name), "sha256": digest}


PARENTS = {
    "gate_plan": ref(OLD_GATE + "_PLAN.json", "1155835ab97ce4db80eef052aa0382ff08c9c79376a5cfb1b58703d42e5dacf5"),
    "gate_terminal": ref(OLD_GATE + "/TERMINAL.json", "dcd078f09a26300e258a1b42078d75104f7f1ac11fe89278837d6130bf359d12"),
    "gate_final": ref(OLD_GATE + "_FINAL.receipt.json", "7d629bbba01c00206ac4cf8316cf5e2824ceb32012ea33b8cab38bd74410aa49"),
    "train_evidence": ref(OLD_GATE + "/TRAIN_EVIDENCE.json", "ee75451253eace1ece802de6df55791d753b44c8c732921f6465844480ee0f47"),
    "aux0_plan": ref(AUX0 + "_PLAN.json", "dea379be18d3044a637505a8d09793c49eb46b189051d6566bf36c454df6cc1e"),
    "aux0_terminal": ref(AUX0 + "/TERMINAL.json", "748214d8fd0fe84b7d5fb5b51f2d9dd88b7c6732a286129e672c3517fe60ae0b"),
    "aux0_manifest": ref(AUX0 + "_FINAL_MANIFEST.json", "35cfba49021be79e513be1594d7015a80013713e74c3db3908b2d70c0f244183"),
    "aux0_final": ref(AUX0 + "_FINAL_RECEIPT.json", "47fcfc79e55d5148abcbd1c95f4d828efdd49c5dc626b088ec30bfcd98db3927"),
}


PRE2025_ORDER_PLAN = ref("M5_PRICE_FACT_AUX0_ORDER_20261213_001_PLAN.json",
                         "cd16850207d01fdf1f5e54835647507a6491a691b309a6504241d0322ab909fb")
CHRONOLOGICAL_RESULT = ref(AUX0 + "/RESULT.json",
                           "ee1ca61783b78f89709bbc8555c6188a6d1206a9ffa89db3d6c598fa17fc9be3")
PRE2025_CHECKPOINT = {
    "cursor": 2816,
    "checkpoint": ref(AUX0 + "/CURSOR002816.pt",
                      "ea8b19fc27a548d5b66f77a8fd50cd3a590765dac079ec35bc0f5c143ca99852"),
    "receipt": ref(AUX0 + "/CURSOR002816_RECEIPT.json",
                   "e6e9ceecca7fd989d4e352f892eafa3aef43f3dc2af2c8bf26720eaa9e0e929b"),
}


def contains(items, binding):
    return sum(all(item.get(key) == value for key, value in binding.items()) for item in items) == 1


def parent_files(*, pre2025=False):
    g = host.read(PARENTS["gate_plan"])
    end = host.read(PARENTS["gate_terminal"])
    final = host.read(PARENTS["gate_final"])
    members = host.read(final["manifest"])["members"]
    need(end["plan"] == final["plan"] == PARENTS["gate_plan"] and end["status"] == "COMPLETE"
         and end["exit_code"] == 0 and end["test_data_used"] is False
         and final["independent_member_readback"] is final["fsync_file_and_parent"] is True
         and contains(members, PARENTS["train_evidence"]) and contains(members, PARENTS["gate_terminal"])
         and host.read(end["result"])["measured"]["train_evidence"] == PARENTS["train_evidence"], "SEALED_GATE_PARENT")
    aux = host.read(PARENTS["aux0_terminal"])
    receipt = host.read(PARENTS["aux0_final"])
    manifest = host.read(PARENTS["aux0_manifest"])
    metadata = [*PARENTS.values(), end["result"], final["manifest"], manifest["plan"]]
    need(aux["plan"] == host.read(manifest["plan"])["execution_plan"] == PARENTS["aux0_plan"]
         and aux["status"] == "COMPLETE" and aux["exit_code"] == 0 and aux["source_unchanged"] is True
         and aux["test_data_used"] is False and receipt["manifest_sha256"] == PARENTS["aux0_manifest"]["sha256"]
         and receipt["independent_member_readback"] is receipt["fsync_file"] is receipt["fsync_parent"] is True
         and receipt["members_verified"] == len(manifest["files"])
         and manifest["completion"]["terminal"] == PARENTS["aux0_terminal"], "SEALED_AUX0_PARENT")
    files = {item["path"]: {k: item[k] for k in ("path", "sha256")} for item in manifest["files"]}
    need(len(files) == len(manifest["files"]), "UNIQUE_AUX0_MEMBERS")
    cursor_ids = (PRE2025_CHECKPOINT["cursor"],) if pre2025 else CURSORS
    pins = []
    archived_cursors = cursor_ids if pre2025 else (*cursor_ids, 3694)
    for cursor in archived_cursors:
        label = f"CURSOR{cursor:06d}" if cursor in cursor_ids else f"FINAL{cursor:06d}"
        path = host.EVIDENCE / AUX0 / label
        ckpt, witness = files[str(path.with_suffix(".pt"))], files[str(path.with_name(label + "_RECEIPT.json"))]
        w = host.read(witness)
        need(w["plan"] == PARENTS["aux0_plan"] and w["cursor"] == cursor and w["checkpoint"] == ckpt
             and w["cursor_semantics"] == "complete_consecutive_TRAIN_prefix" and len(w["proof"]) == 10,
             "EXACT_FULL10_RECEIPT")
        metadata.append(witness)
        if cursor in cursor_ids:
            pins.append({"cursor": cursor, "checkpoint": ckpt, "receipt": witness})
        else:
            need(ckpt == g["inputs"]["aux0_checkpoint"], "EXACT_ARCHIVED_FINAL_CHECKPOINT")
    if pre2025:
        need(pins == [PRE2025_CHECKPOINT] and aux["result"] == CHRONOLOGICAL_RESULT
             and contains(manifest["files"], CHRONOLOGICAL_RESULT), "EXACT_PRE2025_ANCESTRY")
        metadata.append(PRE2025_ORDER_PLAN)
    return g, pins, metadata


def chronological_step_axis(binding):
    """Read only step indices from the pinned pretty-printed result."""
    with host.typed(binding).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as document:
        need(hashlib.sha256(document).hexdigest() == binding["sha256"], "CHRONOLOGICAL_RESULT_SHA")
        opening = b'\n  "steps": [\n'
        start = document.find(opening)
        need(start >= 0, "CHRONOLOGICAL_STEP_ARRAY")
        start += len(opening)
        end = document.find(b"\n  ],\n", start)
        need(end > start, "CHRONOLOGICAL_STEP_ARRAY")
        records = [(match[1], int(match[2])) for match in _STEP_INDEX.finditer(document, start, end)]
    return records


def pre2025_prefix_evidence():
    order = host.read(PRE2025_ORDER_PLAN)
    original = host.read(PARENTS["aux0_plan"])
    identity = order["order_control"]["identity"]
    batch_order.require_calendar_batch_order(identity)
    need(all(order["inputs"][key] == original["inputs"][key] for key in
             ("feature_archive", "price_fact_task_contract", "price_fact_target_certificate"))
         and order["TEST_authorized"] is order["TEST_read_allowed"] is False, "MATCHED_CHRONOLOGICAL_TRAIN_AXIS")
    year = identity["calendar_years"][-1]
    first_2025 = year["first_canonical_batch"]
    cursor = PRE2025_CHECKPOINT["cursor"]
    need(year["year"] == 2025 and first_2025 == 2955 and cursor == 2816 and cursor < first_2025,
         "EXACT_PRE2025_CUTOFF")
    # The first assigned 2025 batch uses its first issue. Leave the preceding batch
    # outside the retained prefix as its last issues could cross the year boundary.
    expected = [(key, index) for index in range(batch_order.BATCHES)
                for key in (b"canonical_batch", b"logical_index")]
    need(chronological_step_axis(CHRONOLOGICAL_RESULT) == expected, "EXACT_CHRONOLOGICAL_STEP_AXIS")
    return {
        "comparison_order_plan": PRE2025_ORDER_PLAN,
        "chronological_result": CHRONOLOGICAL_RESULT,
        "TRAIN_issue_ns_sha256": identity["issue_ns_sha256"],
        "retained_logical_batches": cursor,
        "last_logical_step": cursor - 1,
        "last_canonical_batch": cursor - 1,
        "first_2025_assigned_canonical_batch": first_2025,
        "2025_trained_batches": 0,
    }


def prepare(qualification, *, pre2025=False):
    with gate.diagnosis.metadata_only():
        q = host.read(qualification, PRE2025_QUALIFICATION if pre2025 else QUALIFICATION)
        host.head_clear(q["source_commit"])
        need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
             and q["real_models_or_data_loaded"] is False, "SCOPED_SOURCE_QUALIFICATION")
        g, pins, metadata = parent_files(pre2025=pre2025)
        inputs = {key + "_ref": PARENTS[key] for key in ("gate_plan", "aux0_plan")}
        inputs["train_evidence_ref"] = PARENTS["train_evidence"]
        if pre2025:
            prefix = pre2025_prefix_evidence()
            measured = measurement.prepare_pre2025(**inputs, checkpoint=pins[0])
            payload_keys = ("feature_archive", "train_truth")
        else:
            measured = measurement.prepare(**inputs, checkpoints=pins)
            payload_keys = ("feature_archive", "train_truth", "initial_checkpoint")
        sources_to_bind = set(g["source_owners"]) | set(EXTRA_SOURCES)
        if pre2025:
            sources_to_bind.add("gx1/contracts/native_m5_price_fact_batch_order_v1.py")
        sources = [host.file_ref(host.REPO / path) for path in sorted(sources_to_bind)]
        need(all(x["sha256"] == g["source_owners"][str(Path(x["path"]).relative_to(host.REPO))]
                 for x in sources if Path(x["path"]).is_relative_to(host.REPO / "gx1" / "models")
                 or Path(x["path"]).is_relative_to(host.REPO / "gx1" / "features")), "FROZEN_MODEL_FEATURE_OWNERS")
        payloads = measured["payloads"]
        expected_payloads = {key: g["inputs"][key] for key in payload_keys}
        expected_payloads.update({f"cursor_{item['cursor']}": item["checkpoint"] for item in pins})
        need(payloads == expected_payloads and len({x["path"] for x in payloads.values()}) == len(expected_payloads),
             "EXACT_TRAIN_ONLY_PAYLOADS")
        contract = {"B96_forwards": 25, "fixed_TRAIN_panels": g["panels"], "optimizer_updates": 0,
                    "DEV_rows": 0, "TEST_rows": 0, "FINAL_reused": True,
                    "contrast": "Natural vs identical rowwise INITIAL session mass; other gate ratios preserved."}
        if pre2025:
            contract.update(B96_forwards=measurement.PRE2025_FORWARDS, chronological_prefix=prefix,
                            contrast="Pre-2025 weight and optimizer prefix against existing same-panel natural FINAL. "
                                     "Retain original full-TRAIN normalization, priors and objective statistics, "
                                     "and exact TRAIN panels including 2025. No whole-pipeline year exclusion.")
        return {"name": PRE2025_NAME if pre2025 else NAME, "source_commit": q["source_commit"],
                "qualification": qualification, "sources": sources, "parents": metadata,
                "checkpoints": pins, "payloads": payloads,
                "execution": {"device": "cpu", "class": "producer", "memory": "12G", "swap": "512M",
                              "deadline_seconds": DEADLINE, "max_invocations": 1},
                "contract": contract}, measured


def policy_binding(binding, *, active, pre2025=False):
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref)
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    key = PRE2025_KEY if pre2025 else KEY
    lane = policy[key]
    need(all(policy.get(key) is False for key in gate.BASE.CLOSED_FLAGS)
         and work["TEST_authorized"] is lane["TEST_authorized"] is lane["training_authorized"] is False
         and lane["plan"] == binding and lane["remaining_invocations"] == 1
         and lane["execution_authorized"] is active, "ONE_USE_NO_TRAINING_OR_TEST")
    if pre2025:
        nested = work[PRE2025_POLICY_KEY]
        consumed = policy[KEY]
        need(consumed["execution_authorized"] is False and consumed["remaining_invocations"] == 0
             and all(nested[field] == lane[field] for field in
                     ("plan", "remaining_invocations", "execution_authorized", "training_authorized",
                      "TEST_authorized")), "EXACT_PRE2025_POLICY_LANE")
    need(all(node["active_plan"] == (binding if active else None) and
             node["active_stage"] == (key if active else None) and
             node["prepared_plan"] == (None if active else binding) for node in (current, work)),
         "EXACT_STAGE_OWNERS")
    return policy_ref, lane


def archive_local(label, binding, refs, *, pre2025=False):
    members = {host.typed(item): item for item in refs}
    need(len(members) == len(refs) and all((p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE))
         and p.suffix in {".py", ".json", ".md", ".sh", ".log", ".yml", ".yaml", ".toml", ".ps1"}
         for p in members), "ARCHIVE_SCOPE_METADATA_ONLY")
    root = PRE2025_ROOT if pre2025 else ROOT
    prefix = root.with_name(root.name + "_" + label)
    paths = tuple(prefix.with_suffix(suffix) for suffix in (".tar.gz", ".manifest.json", ".receipt.json"))
    return archive.write_local_archive(root.name, root.name.lower(), label, binding, members, paths)


def forbidden(*args, **kwargs):
    raise RuntimeError("AUX0_CURSOR_TRAINING_OR_SAVE_FORBIDDEN")


def timeout(_signum, _frame):
    raise TimeoutError("AUX0_CURSOR_DEADLINE")


def execute(binding, plan, prepared, cap, policy_ref, lane, *, pre2025=False):
    root = PRE2025_ROOT if pre2025 else ROOT
    plan_path = PRE2025_PLAN if pre2025 else PLAN
    preflight_path = PRE2025_PREFLIGHT if pre2025 else PREFLIGHT
    source = host.read(lane["SOURCE_backup"])
    need(source["plan"] == binding and source["label"] == "SOURCE"
         and source["archive"] == host.file_ref(Path(source["archive"]["path"]))
         and source["independent_member_readback"] is source["fsync_file_and_parent"] is True, "EXACT_SOURCE_ARCHIVE")
    preflight = host.read(lane["preflight"], preflight_path)
    need(preflight["plan"] == binding and preflight["status"] == "PASS_NO_CLAIM_NO_MODEL_NO_PAYLOAD", "EXACT_PREFLIGHT")
    payloads = plan["payloads"]
    guard = gate.diagnosis.price_payload_guard({"inputs": payloads, "payload_keys": list(payloads)})
    root.mkdir()
    claim = host.publish(root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "capped_execution": cap,
                                              "pid": os.getpid()})
    print(f"AUX0 frozen TRAIN replay claimed ({plan['contract']['B96_forwards']} forwards)", flush=True)
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        need(all(host.file_ref(Path(x["path"])) == x for x in payloads.values()), "PAYLOADS_BEFORE")
        torch = gate.torch
        with patch.object(torch.optim.Optimizer, "__init__", forbidden), patch.object(torch, "save", forbidden), \
             patch.object(torch.autograd, "backward", forbidden), patch.object(torch.autograd, "grad", forbidden), \
             patch.object(torch.Tensor, "backward", forbidden):
            measured = (measurement.measure_pre2025 if pre2025 else measurement.measure)(prepared)
        need(all(host.file_ref(Path(x["path"])) == x for x in payloads.values())
             and set(guard["physical_payload_opens"]) == set(guard["allowed_payload_paths"])
             and not guard["denied_attempts"] and host.file_ref(host.POLICY) == policy_ref
             and host.file_ref(plan_path) == binding and all(host.file_ref(Path(x["path"])) == x for x in plan["sources"]),
             "PAYLOAD_POLICY_SOURCE_BOOKENDS")
        host.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CPU_PEAK")
        result = host.publish(root / "RESULT.json", {"plan": binding, "measured": measured, "payload_guard": guard,
                              "elapsed_seconds": time.monotonic() - started, "peak_memory_bytes": peak,
                              "optimizer_updates": 0, "DEV_rows": 0, "test_data_used": False})
        terminal = gate.finish(binding, claim, result=result)
        if pre2025:
            terminal["source_unchanged"] = True
    except BaseException as exc:
        host.publish(root / "TERMINAL.json", gate.finish(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return host.publish(root / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--pre2025", action="store_true")
    args = parser.parse_args()
    pre2025 = args.pre2025
    root = PRE2025_ROOT if pre2025 else ROOT
    plan_path = PRE2025_PLAN if pre2025 else PLAN
    qualification_path = PRE2025_QUALIFICATION if pre2025 else QUALIFICATION
    preflight_path = PRE2025_PREFLIGHT if pre2025 else PREFLIGHT
    run_log = PRE2025_RUN_LOG if pre2025 else RUN_LOG
    producer = args.phase in ("preflight", "run")
    cap = gate.require_capped_cpu_research_producer_execution() if producer else host.capped()
    torch = gate.torch
    need(sys.dont_write_bytecode and not torch.cuda.is_initialized() and torch.cuda.device_count() == 0,
         "EXACT_CPU_PROCESS")
    binding = {"path": str(plan_path), "sha256": args.sha256}
    if args.phase == "plan":
        need(not root.exists(), "FRESH_ROOT")
        plan, _ = prepare({"path": str(qualification_path), "sha256": args.sha256}, pre2025=pre2025)
        result = host.publish(plan_path, plan)
    else:
        plan = host.read(binding, plan_path)
        host.head_clear(plan["source_commit"])
        if args.phase == "FINAL":
            ref = host.file_ref(root / "TERMINAL.json")
            terminal = host.read(ref)
            claim = host.read(terminal["claim"])
            policy_ref, lane = policy_binding(binding, active=True, pre2025=pre2025)
            need(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                 and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED") and terminal["test_data_used"] is False,
                 "EXACT_TERMINAL_POLICY")
            refs = [binding, ref, terminal["claim"], policy_ref, lane["SOURCE_backup"], lane["preflight"], host.file_ref(run_log)]
            if terminal["status"] == "COMPLETE":
                refs.append(terminal["result"])
            result = archive_local("FINAL", binding, refs, pre2025=pre2025)
        else:
            need(not root.exists(), "FRESH_ROOT")
            policy_ref, lane = policy_binding(binding, active=args.phase == "run", pre2025=pre2025)
            rebuilt, prepared = prepare(plan["qualification"], pre2025=pre2025)
            need(plan == rebuilt, "EXACT_PLAN_REBUILD")
            if args.phase == "SOURCE":
                result = archive_local("SOURCE", binding, [binding, policy_ref, plan["qualification"],
                                      *plan["sources"], *plan["parents"]], pre2025=pre2025)
            elif args.phase == "preflight":
                gate.self_test()
                result = host.publish(preflight_path, {"plan": binding, "capped_execution": cap,
                                      "status": "PASS_NO_CLAIM_NO_MODEL_NO_PAYLOAD"})
            else:
                result = execute(binding, plan, prepared, cap, policy_ref, lane, pre2025=pre2025)
    print(result, flush=True)


if __name__ == "__main__":
    main()
