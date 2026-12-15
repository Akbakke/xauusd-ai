"""Separate one-use TRAIN fit and June score for the frozen AUX0 representation."""

import argparse
import os
from pathlib import Path
import sys
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    if not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("AUX0_READER_EXACT_CPU_PROCESS")
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_h1_linear_host_v1 as boot_owner
from gx1.audit import native_m5_h1_m5_context_v1 as archive
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as binary_owner
from gx1.audit import native_m5_price_fact_frozen_side_readout_work_v1 as worker
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

BOOT = boot_owner.AUX0_SIDE_READOUT_FIT_BOOT
NAMES = {"fit": BOOT.name, "score": "M5_PRICE_FACT_AUX0_SIDE_READOUT_SCORE_20261215_001"}
PARENT_NAME = Path(BOOT.previous_terminal["path"]).parent.name
PARENT_FINAL = {"path": str(archive.archive_paths("FINAL", name=PARENT_NAME)[2]),
                "sha256": "002298505b3675d74ee5d8dd7107db609fe1dc672baf7d4928cb1c4ecd836b5a"}
SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_frozen_side_readout_run_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_work_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_v1.py",
    "gx1/audit/native_m5_price_fact_order_scores_v1.py",
    "gx1/audit/native_m5_five_tf_history_order_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    "gx1/audit/native_m5_low_adverse_data_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_aux0_codex_identity_261212_v1.py",
    "gx1/audit/native_m5_aux0_defender_identity_261110_v1.py",
    "gx1/audit/native_m5_price_fact_order_codex_identity_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/contracts/native_m5_price_fact_targets_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_price_fact_frozen_side_readout_work_v1.py",
)
CLOSED_FLAGS = (*host.FLAGS, "tf32_allowed")


def require(ok, detail):
    if not ok:
        raise ValueError("AUX0_READER_" + detail)


def path(stage, suffix=""):
    return host.EVIDENCE / (NAMES[stage] + suffix)


def source_refs():
    return [host.file_ref(host.REPO / leaf) for leaf in SOURCE_PATHS]


def qualification():
    ref = host.file_ref(BOOT.qual_path)
    value = host.read(ref, BOOT.qual_path)
    host.head_clear(value["source_commit"])
    require(value["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
            and value["real_models_or_data_loaded"] is False and value["cases_passed"] > 0
            and value["sources"] == source_refs(), "EXACT_QUALIFICATION")
    return ref, value


def capture_parent():
    terminal = host.read(BOOT.previous_terminal)
    require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
            and terminal["test_data_used"] is False and terminal["source_unchanged"] is True, "CAPTURE_PARENT")
    archive.archive_verified(PARENT_FINAL, terminal["plan"], "FINAL", name=PARENT_NAME)
    result, plan = host.read(terminal["result"]), host.read(terminal["plan"])
    m = result["measured"]
    require(result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
            and m["exact_archived_june_cuda_logits"] is True and m["updates"] == m["fit_calls"] == m["june_outcome_arrays_decoded"] == 0
            and result["test_data_used"] is False and m["june_archive_logits_checked_rows"] == 6024, "LABEL_FREE_CAPTURE")
    return terminal, result, plan


def fit_parent():
    terminal_ref = host.file_ref(path("fit") / "TERMINAL.json")
    terminal = host.read(terminal_ref)
    final = host.file_ref(archive.archive_paths("FINAL", name=NAMES["fit"])[2])
    archive.archive_verified(final, terminal["plan"], "FINAL", name=NAMES["fit"])
    require(terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
            and terminal["exit_code"] == 0 and terminal["remaining_invocations"] == 0, "COMPLETED_FROZEN_FIT")
    frozen = host.read(terminal["result"], path("fit") / "FROZEN_FIT.json")
    require(frozen["plan"] == terminal["plan"] and frozen["claim"] == terminal["claim"]
            and frozen["fit_calls"] == 1 and frozen["june_outcome_rows"] == 0
            and frozen["test_data_used"] is False, "FIT_FROZEN_BEFORE_JUNE")
    return {"terminal": terminal_ref, "frozen_fit": terminal["result"], "final": final}


def plan_document(stage):
    qualified, q = qualification()
    terminal, result, capture = capture_parent()
    parents = [BOOT.previous_terminal, PARENT_FINAL, terminal["result"], terminal["plan"]]
    aux = host.read(capture["inputs"]["aux0_plan"])
    stats_ref = aux["inputs"]["price_fact_fit_statistics"]
    stats = host.read(stats_ref)
    parents.extend((capture["inputs"]["aux0_plan"], stats_ref))
    doc = {"name": NAMES[stage], "stage": stage, "source_commit": q["source_commit"],
           "qualification": qualified, "sources": q["sources"], "parents": parents,
           "output_root": str(path(stage)), "output_names": [], "maximum_invocations": 1,
           "native_training_authorized": False, "test_data_used": False,
           "research_fit_calls": int(stage == "fit")}
    if stage == "fit":
        task_ref = aux["inputs"]["price_fact_task_contract"]
        task = host.read(task_ref)
        train = result["capture"]["train"]
        require(capture["inputs"]["train_truth"] == aux["inputs"]["price_fact_target_arrays"]
                and task["rows"] == stats["rows"] == 354550
                and all(train["array_headers"][k] == task["array_headers"][k] for k in ("issue_ns", "source_rows")),
                "EXACT_REGISTERED_TRAIN_COHORT")
        boot = host.file_ref(BOOT.post_path)
        boot_owner.require_current_boot(boot, source_commit=q["source_commit"], source_qualification=qualified, context=BOOT)
        parents.extend((task_ref, *boot_owner.boot_archive_refs(boot, context=BOOT)))
        return {**doc, "previous_terminal": BOOT.previous_terminal, "boot": boot,
                "inputs": {"train_hidden": train["arrays"], "train_truth": capture["inputs"]["train_truth"]},
                "metadata": {"train_hidden_headers": train["array_headers"], "train_truth_headers": task["array_headers"],
                             "fit_statistics": stats}}
    fitted = fit_parent()
    parent_plan = host.read(host.read(fitted["terminal"])["plan"])
    require(parent_plan["metadata"]["fit_statistics"] == stats and parent_plan["source_commit"] == q["source_commit"],
            "FROZEN_FIT_SAME_SOURCE_AND_PRIOR")
    gate_ref = capture["inputs"]["gate_plan"]
    references = host.read(gate_ref)["inputs"]
    june_meta = host.read(references["june_result"])
    june_certificate = host.read(references["june_certificate"])
    original = june_meta["matched_ablation"]["prediction"]
    june = result["capture"]["june"]
    require(june_meta["target_arrays"] == june_certificate["target_arrays"] == references["june_truth"]
            and june_meta["target_certificate"] == references["june_certificate"]
            and original["arrays"] == references["june_aux0_prediction"] == capture["inputs"]["june_aux0_prediction"]
            and june_meta["rows"] == june_certificate["rows"] == 6024
            and june_meta["test_data_used"] is False and june_certificate["TEST_rows"] == 0
            and all(june["array_headers"][k] == original["array_headers"][k] == june_certificate["array_headers"][k]
                    for k in ("issue_ns", "source_rows")), "EXACT_MATCHED_JUNE_COHORT")
    parents.extend((*fitted.values(), gate_ref, references["june_result"], references["june_certificate"]))
    return {**doc, "previous_terminal": fitted["terminal"], "fit": fitted,
            "inputs": {"june_hidden": june["arrays"], "june_truth": references["june_truth"],
                       "june_original": original["arrays"]},
            "metadata": {"june_hidden_headers": june["array_headers"], "june_truth_headers": june_certificate["array_headers"],
                         "june_original_headers": original["array_headers"], "fit_statistics": stats}}


def policy_binding(policy, binding, plan, *, active):
    key = NAMES[plan["stage"]].lower()
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = policy[key]
    require(lane == work[key] and lane["plan"] == binding and type(lane["remaining_invocations"]) is int
            and lane["remaining_invocations"] == 1 and lane["execution_authorized"] is active
            and lane["state"] == ("ACTIVE" if active else "PREPARED")
            and lane["research_fit_authorized"] is (active and plan["stage"] == "fit")
            and all(policy.get(flag) is False for flag in CLOSED_FLAGS)
            and lane["training_authorized"] is lane["TEST_authorized"] is work["TEST_authorized"] is False
            and current["latest_terminal"] == plan["previous_terminal"], "EXACT_ONE_USE_POLICY")
    require(all(owner["prepared_plan"] == (None if active else binding)
                and owner["active_plan"] == (binding if active else None)
                and owner["active_stage"] == (key if active else None) for owner in (current, work)), "EXACT_STAGE_OWNERS")
    return lane


def bundle(stage, label, binding, refs):
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs) and binding in refs and all(
        p.suffix in {".json", ".py", ".sh", ".log"}
        and (p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE))
        for p in members), "EXACT_METADATA_ARCHIVE_REFS")
    return boot_owner.write_local_archive(NAMES[stage], NAMES[stage].lower(), label, binding, members,
                                          archive.archive_paths(label, name=NAMES[stage]))


def _execute(stage, binding, plan, policy_ref, cap, guard):
    root = path(stage)
    expected = worker.FIT_INPUTS if stage == "fit" else worker.SCORE_INPUTS
    require(set(plan["inputs"]) == set(expected) and len({ref["path"] for ref in plan["inputs"].values()})
            == len(expected), "EXACT_STAGE_PAYLOAD_SET")
    if stage == "fit":
        boot_owner.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                        source_qualification=plan["qualification"], context=BOOT)
    root.mkdir()
    claim = host.publish(root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                               "remaining_invocations": 0, "observed_utc": host.stamp()})
    start = time.monotonic()
    try:
        guard["enabled"] = True
        if stage == "fit":
            frozen = worker.fit(plan["inputs"], plan["metadata"])
            body = {"frozen": frozen, "fit_calls": 1, "june_outcome_rows": 0}
        else:
            frozen = host.read(plan["fit"]["frozen_fit"])["frozen"]
            body = {"readout": worker.score(plan["inputs"], plan["metadata"], frozen),
                    "fit_calls": 0, "june_outcome_rows": 6024}
        guard["enabled"] = False
        require(not guard["denied_attempts"] and not FIREWALL["denied_attempts"]
                and set(guard["physical_payload_opens"]) == {ref["path"] for ref in plan["inputs"].values()}
                and host.file_ref(host.POLICY) == policy_ref and plan == plan_document(stage),
                "EXACT_STAGE_PAYLOAD_AND_SOURCE_BOOKENDS")
        name = "FROZEN_FIT.json" if stage == "fit" else "RESULT.json"
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        require(0 < peak <= cap["memory_max"], "MEASURED_CGROUP_PEAK")
        result = host.publish(root / name, {**body, "plan": binding, "claim": claim,
                              "source_unchanged": True, "test_data_used": False, "payload": guard,
                              "peak_memory_bytes": peak, "elapsed_seconds": time.monotonic() - start})
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(root / "TERMINAL.json", {"plan": binding, "claim": claim, "status": "FAILED_CONSUMED",
                     "exit_code": 1, "remaining_invocations": 0, "relaunch_allowed": False,
                     "test_data_used": False, "error_type": type(exc).__name__, "error": str(exc), "payload": guard})
        raise
    return host.publish(root / "TERMINAL.json", {"plan": binding, "claim": claim, "result": result,
                         "status": "COMPLETE", "exit_code": 0, "remaining_invocations": 0,
                         "relaunch_allowed": False, "source_unchanged": True, "test_data_used": False})


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("stage", choices=tuple(NAMES))
    p.add_argument("phase", choices=("scope", "inspect-pre", "dispatch", "inspect-post", "plan", "SOURCE", "preflight", "run", "FINAL"))
    args = p.parse_args()
    stage, phase = args.stage, args.phase
    cap = require_capped_cpu_research_producer_execution() if phase == "run" else host.capped()
    if phase in ("scope", "inspect-pre", "dispatch", "inspect-post"):
        require(stage == "fit", "BOOT_ONLY_FOR_FIT")
        binary_owner._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        qref, q = qualification()
        if phase == "scope":
            result = host.publish(BOOT.scope_path, boot_owner.build_scope(q["source_commit"], qref, context=BOOT))
        else:
            result = boot_owner.boot_phase(phase, host.file_ref(BOOT.scope_path), q["source_commit"], cap, context=BOOT)
    elif phase == "plan":
        binary_owner._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        result = host.publish(path(stage, "_PLAN.json"), plan_document(stage))
    else:
        binding = host.file_ref(path(stage, "_PLAN.json"))
        plan = host.read(binding, path(stage, "_PLAN.json"))
        guard = binary_owner._price_fact_dev_payload_guard(plan)
        require(plan == plan_document(stage), "EXACT_PLAN_REBUILD")
        policy_ref = host.file_ref(host.POLICY)
        lane = policy_binding(host.read(policy_ref), binding, plan, active=phase in ("run", "FINAL"))
        if phase == "SOURCE":
            refs = [binding, plan["qualification"], *plan["sources"], *plan["parents"]]
            unique = {ref["path"]: ref for ref in refs}
            require(all(unique[ref["path"]] == ref for ref in refs), "CONSISTENT_SOURCE_REFS")
            result = bundle(stage, phase, binding, list(unique.values()))
        elif phase == "FINAL":
            terminal_ref = host.file_ref(path(stage) / "TERMINAL.json")
            terminal = host.read(terminal_ref)
            claim = host.read(terminal["claim"])
            require(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                    and terminal["remaining_invocations"] == 0 and terminal["test_data_used"] is False
                    and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "EXACT_ARCHIVE_TERMINAL")
            refs = [binding, terminal_ref, terminal["claim"], policy_ref, lane["preflight"],
                    lane["SOURCE_backup"], host.file_ref(path(stage, "_RUN.log"))]
            if terminal["status"] == "COMPLETE":
                refs.append(terminal["result"])
            result = bundle(stage, phase, binding, refs)
        else:
            require(not path(stage).exists() and not path(stage).is_symlink(), "FRESH_STAGE")
            archive.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=NAMES[stage])
            if phase == "preflight":
                require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "ZERO_BINARY_PREFLIGHT")
                result = host.publish(path(stage, "_PREFLIGHT.json"), {"plan": binding, "status": "READY",
                                      "physical_payload_opens": {}, "test_data_used": False})
            else:
                proof = host.read(lane["preflight"], path(stage, "_PREFLIGHT.json"))
                require(proof["plan"] == binding and proof["status"] == "READY"
                        and proof["physical_payload_opens"] == {}, "EXACT_PREFLIGHT")
                result = _execute(stage, binding, plan, policy_ref, cap, guard)
    print(result, flush=True)


if __name__ == "__main__":
    main()
