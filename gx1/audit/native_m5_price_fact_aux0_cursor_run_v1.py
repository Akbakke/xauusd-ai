"""One-use zero-update AUX0 timing and gate attribution on five fixed TRAIN panels."""

import argparse
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from gx1.audit import native_m5_price_fact_session_gate_v1 as gate
from gx1.audit import native_m5_price_fact_aux0_cursor_measure_v1 as measurement
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.audit import native_m5_h1_linear_host_v1 as archive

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


def contains(items, binding):
    return sum(all(item.get(key) == value for key, value in binding.items()) for item in items) == 1


def parent_files():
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
    pins = []
    for cursor in (*CURSORS, 3694):
        label = f"CURSOR{cursor:06d}" if cursor in CURSORS else f"FINAL{cursor:06d}"
        path = host.EVIDENCE / AUX0 / label
        ckpt, witness = files[str(path.with_suffix(".pt"))], files[str(path.with_name(label + "_RECEIPT.json"))]
        w = host.read(witness)
        need(w["plan"] == PARENTS["aux0_plan"] and w["cursor"] == cursor and w["checkpoint"] == ckpt
             and w["cursor_semantics"] == "complete_consecutive_TRAIN_prefix" and len(w["proof"]) == 10,
             "EXACT_FULL10_RECEIPT")
        metadata.append(witness)
        if cursor in CURSORS:
            pins.append({"cursor": cursor, "checkpoint": ckpt, "receipt": witness})
        else:
            need(ckpt == g["inputs"]["aux0_checkpoint"], "EXACT_ARCHIVED_FINAL_CHECKPOINT")
    return g, pins, metadata


def prepare(qualification):
    with gate.diagnosis.metadata_only():
        q = host.read(qualification, QUALIFICATION)
        host.head_clear(q["source_commit"])
        need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
             and q["real_models_or_data_loaded"] is False, "SCOPED_SOURCE_QUALIFICATION")
        g, pins, metadata = parent_files()
        measured = measurement.prepare(gate_plan_ref=PARENTS["gate_plan"], aux0_plan_ref=PARENTS["aux0_plan"],
                                       checkpoints=pins, train_evidence_ref=PARENTS["train_evidence"])
        sources = [host.file_ref(host.REPO / path) for path in sorted(set(g["source_owners"]) | set(EXTRA_SOURCES))]
        need(all(x["sha256"] == g["source_owners"][str(Path(x["path"]).relative_to(host.REPO))]
                 for x in sources if Path(x["path"]).is_relative_to(host.REPO / "gx1" / "models")
                 or Path(x["path"]).is_relative_to(host.REPO / "gx1" / "features")), "FROZEN_MODEL_FEATURE_OWNERS")
        payloads = measured["payloads"]
        need(len(payloads) == 5 and len({x["path"] for x in payloads.values()}) == 5
             and {x["path"] for x in payloads.values()} == {g["inputs"][key]["path"] for key in
                 ("feature_archive", "train_truth", "initial_checkpoint")} | {item["checkpoint"]["path"] for item in pins},
             "EXACT_TRAIN_ONLY_PAYLOADS")
        return {"name": NAME, "source_commit": q["source_commit"], "qualification": qualification,
                "sources": sources, "parents": metadata, "checkpoints": pins, "payloads": payloads,
                "execution": {"device": "cpu", "class": "producer", "memory": "12G", "swap": "512M",
                              "deadline_seconds": DEADLINE, "max_invocations": 1},
                "contract": {"B96_forwards": 25, "fixed_TRAIN_panels": g["panels"], "optimizer_updates": 0,
                             "DEV_rows": 0, "TEST_rows": 0, "FINAL_reused": True,
                             "contrast": "Natural vs identical rowwise INITIAL session mass; other gate ratios preserved."}}, measured


def policy_binding(binding, *, active):
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref)
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = policy[KEY]
    need(all(policy.get(key) is False for key in gate.BASE.CLOSED_FLAGS)
         and work["TEST_authorized"] is lane["TEST_authorized"] is lane["training_authorized"] is False
         and lane["plan"] == binding and lane["remaining_invocations"] == 1
         and lane["execution_authorized"] is active, "ONE_USE_NO_TRAINING_OR_TEST")
    need(all(node["active_plan"] == (binding if active else None) and
             node["active_stage"] == (KEY if active else None) and
             node["prepared_plan"] == (None if active else binding) for node in (current, work)),
         "EXACT_STAGE_OWNERS")
    return policy_ref, lane


def archive_local(label, binding, refs):
    members = {host.typed(item): item for item in refs}
    need(len(members) == len(refs) and all((p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE))
         and p.suffix in {".py", ".json", ".md", ".sh", ".log", ".yml", ".yaml", ".toml", ".ps1"}
         for p in members), "ARCHIVE_SCOPE_METADATA_ONLY")
    prefix = ROOT.with_name(NAME + "_" + label)
    paths = tuple(prefix.with_suffix(suffix) for suffix in (".tar.gz", ".manifest.json", ".receipt.json"))
    return archive.write_local_archive(NAME, KEY, label, binding, members, paths)


def forbidden(*args, **kwargs):
    raise RuntimeError("AUX0_CURSOR_TRAINING_OR_SAVE_FORBIDDEN")


def timeout(_signum, _frame):
    raise TimeoutError("AUX0_CURSOR_DEADLINE")


def execute(binding, plan, prepared, cap, policy_ref, lane):
    source = host.read(lane["SOURCE_backup"])
    need(source["plan"] == binding and source["label"] == "SOURCE"
         and source["archive"] == host.file_ref(Path(source["archive"]["path"]))
         and source["independent_member_readback"] is source["fsync_file_and_parent"] is True, "EXACT_SOURCE_ARCHIVE")
    preflight = host.read(lane["preflight"], PREFLIGHT)
    need(preflight["plan"] == binding and preflight["status"] == "PASS_NO_CLAIM_NO_MODEL_NO_PAYLOAD", "EXACT_PREFLIGHT")
    payloads = plan["payloads"]
    guard = gate.diagnosis.price_payload_guard({"inputs": payloads, "payload_keys": list(payloads)})
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "capped_execution": cap,
                                              "pid": os.getpid()})
    print("AUX0 frozen TRAIN replay claimed (25 forwards)", flush=True)
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        need(all(host.file_ref(Path(x["path"])) == x for x in payloads.values()), "PAYLOADS_BEFORE")
        torch = gate.torch
        with patch.object(torch.optim.Optimizer, "__init__", forbidden), patch.object(torch, "save", forbidden), \
             patch.object(torch.autograd, "backward", forbidden), patch.object(torch.autograd, "grad", forbidden), \
             patch.object(torch.Tensor, "backward", forbidden):
            measured = measurement.measure(prepared)
        need(all(host.file_ref(Path(x["path"])) == x for x in payloads.values())
             and set(guard["physical_payload_opens"]) == set(guard["allowed_payload_paths"])
             and not guard["denied_attempts"] and host.file_ref(host.POLICY) == policy_ref
             and host.file_ref(PLAN) == binding and all(host.file_ref(Path(x["path"])) == x for x in plan["sources"]),
             "PAYLOAD_POLICY_SOURCE_BOOKENDS")
        host.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CPU_PEAK")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "measured": measured, "payload_guard": guard,
                              "elapsed_seconds": time.monotonic() - started, "peak_memory_bytes": peak,
                              "optimizer_updates": 0, "DEV_rows": 0, "test_data_used": False})
        terminal = gate.finish(binding, claim, result=result)
    except BaseException as exc:
        host.publish(ROOT / "TERMINAL.json", gate.finish(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    producer = args.phase in ("preflight", "run")
    cap = gate.require_capped_cpu_research_producer_execution() if producer else host.capped()
    torch = gate.torch
    need(sys.dont_write_bytecode and not torch.cuda.is_initialized() and torch.cuda.device_count() == 0,
         "EXACT_CPU_PROCESS")
    binding = {"path": str(PLAN), "sha256": args.sha256}
    if args.phase == "plan":
        need(not ROOT.exists(), "FRESH_ROOT")
        plan, _ = prepare({"path": str(QUALIFICATION), "sha256": args.sha256})
        result = host.publish(PLAN, plan)
    else:
        plan = host.read(binding, PLAN)
        host.head_clear(plan["source_commit"])
        if args.phase == "FINAL":
            ref = host.file_ref(ROOT / "TERMINAL.json")
            terminal = host.read(ref)
            claim = host.read(terminal["claim"])
            policy_ref, lane = policy_binding(binding, active=True)
            need(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                 and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED") and terminal["test_data_used"] is False,
                 "EXACT_TERMINAL_POLICY")
            refs = [binding, ref, terminal["claim"], policy_ref, lane["SOURCE_backup"], lane["preflight"], host.file_ref(RUN_LOG)]
            if terminal["status"] == "COMPLETE":
                refs.append(terminal["result"])
            result = archive_local("FINAL", binding, refs)
        else:
            need(not ROOT.exists(), "FRESH_ROOT")
            policy_ref, lane = policy_binding(binding, active=args.phase == "run")
            rebuilt, prepared = prepare(plan["qualification"])
            need(plan == rebuilt, "EXACT_PLAN_REBUILD")
            if args.phase == "SOURCE":
                result = archive_local("SOURCE", binding, [binding, policy_ref, plan["qualification"],
                                      *plan["sources"], *plan["parents"]])
            elif args.phase == "preflight":
                gate.self_test()
                result = host.publish(PREFLIGHT, {"plan": binding, "capped_execution": cap,
                                      "status": "PASS_NO_CLAIM_NO_MODEL_NO_PAYLOAD"})
            else:
                result = execute(binding, plan, prepared, cap, policy_ref, lane)
    print(result, flush=True)


if __name__ == "__main__":
    main()
