"""CPU-only attribution of the frozen turn/QUIET readout's later proper scores."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_turn_quiet_loss_attribution_v1 as attribution
from gx1.audit import native_m5_turn_quiet_readout_run_v1 as readout
from gx1.audit import native_m5_turn_quiet_reference_run_v1 as replay

host, authority, shared = readout.host, readout.authority, readout.shared
NAME = "M5_FROZEN_TURN_QUIET_LOSS_ATTRIBUTION_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = readout.late_targets.PASS
PARENT_TERMINAL = replay.ref(readout.NAME + "/TERMINAL.json",
                             "17f3a5b1b43564a1bb53e52a04e45c7b5d559d1634a150310aa1d3aad29df60e")
PARENT_FINAL = replay.ref(readout.NAME + "_FINAL.receipt.json",
                          "aded854316eb6a7e3491aa6c956c1535b85929e922de8bda15a81ca4bdb98710")
PARENT_BOOT = replay.ref(readout.NAME + "_PHYSICAL_REBOOT/POSTBOOT_PROOF.json",
                         "48f78af730558265e1b0668282a07c8553583500b7b55595b30bb5d1ca1b493a")
FROZEN_FIT = replay.ref(readout.NAME + "/FROZEN_FITS.json",
                         "686e86edf47fb36228cd12ea27a7efa6d9fc5421ac39e16c2f25f066ce302b55")
IDLE = authority.BootContext(NAME, PARENT_TERMINAL, PARENT_BOOT, KEY)


def need(ok, tag):
    if not ok:
        raise ValueError("FROZEN_TURN_QUIET_ATTRIBUTION_" + tag)


def inputs():
    end = host.read(PARENT_TERMINAL)
    result = host.read(end["result"])
    old_plan = host.read(end["plan"])
    old_refs = old_plan["inputs"]
    capture = readout.capture.capture_binding()
    later = host.read(old_refs["later_result"])
    proof = host.read(PARENT_FINAL)
    manifest = host.read(proof["manifest"])
    boot = host.read(PARENT_BOOT)
    collector = host.read(boot["scope"])["collector"]
    need(end["status"] == "COMPLETE" and end["exit_code"] == 0 and end["source_unchanged"] is True
         and end["test_data_used"] is result["test_data_used"] is False
         and end["plan"] == result["plan"] == proof["plan"] == manifest["plan"]
         and end["claim"] == result["claim"] and result["frozen_fit"] == FROZEN_FIT
         and result["later_opened"] is result["supported_heads_converged"] is True
         and result["later"]["frozen_vintage"] == readout.LAST and result["later_fit_calls"] == 0
         and set(result["later"]["months"]) == set(readout.later.MONTHS)
         and sum(all(item[k] == v for k, v in result["frozen_fit"].items()) for item in manifest["members"]) == 1
         and old_refs["capture"] == capture and old_refs["later_target"] == later["target_archive"]["arrays"]
         and {dev_ref["path"] for dev_ref in (old_refs["later_target"], capture["representations"]["LATER"]["ordered"]["file"])}
         <= result["payload_opens"].keys(), "EXACT_MATCHED_PREDECESSOR")
    need(boot["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED" and old_plan["boot"] == PARENT_BOOT
         and host.file_ref(host.typed(collector)) == collector, "PINNED_READINESS_COLLECTOR")
    return {"capture": capture, "later_target": old_refs["later_target"], "later_result": old_refs["later_result"],
            "frozen_fit": result["frozen_fit"], "prior_result": end["result"], "prior_plan": end["plan"],
            "collector": collector, "qualifying_boot": PARENT_BOOT}


def scope_document():
    refs = inputs()
    files = (
        "gx1/audit/native_m5_turn_quiet_loss_attribution_run_v1.py",
        "gx1/audit/native_m5_turn_quiet_loss_attribution_v1.py",
        "tests/test_native_m5_turn_quiet_loss_attribution_v1.py",
        "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_run_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
        "gx1/audit/native_m5_turn_quiet_reference_v1.py",
        "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
        "gx1/audit/native_m5_later_full_day_targets_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py",
        "gx1/contracts/gx1_capped_execution_v1.py",
        "gx1/contracts/market_state_native_m5_targets_v1.py",
        "scripts/gx1_capped_run.sh",
    )
    return {"schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
            "source_paths": [host.file_ref(host.REPO / p) for p in files],
            "inputs": refs, "previous_terminal": PARENT_TERMINAL, "previous_final": PARENT_FINAL,
            "questions": ["M15 first-turn April full-horizon proper loss despite native ranking gain.",
                          "QUIET ranking gain alongside proper loss; locate level, dispersion and within-state covariance."],
            "scope": "Registered January–May reused development, exact ordered LATER cache and compact targets, all "
                     "five TF and 288 leads for both heads. Predict from the original immutable 2025 readout only. "
                     "Attribute signed proper-score excess within month/TF/lead/current state with exact support "
                     "and reconstruction. Known event and activity masks remain independent.",
            "gate": "Require archived per-month numerical parity of every lead, arm, support and both proper scores. "
                    "Decomposition is descriptive. No fit, threshold search, new model inputs or economic inference.",
            "deadline_seconds": 300, "class": "audit", "memory": "4G", "swap": "512M",
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


def build_plan():
    scope = host.file_ref(SCOPE)
    qualification = host.file_ref(QUALIFICATION)
    s, q = host.read(scope), host.read(qualification)
    need(s == scope_document() and q["scope"] == scope and q["source_commit"] == s["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**s, "qualification_scope": scope, "source_qualification": qualification}


def validate_policy(policy, binding, preflight):
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    gate = policy[KEY]
    previous = policy[readout.KEY]
    need(all(policy[k] is False for k in host.FLAGS) and inner["TEST_authorized"] is False
         and previous["status"] == "COMPLETE_CONSUMED"
         and previous["terminal"] == work["latest_terminal"] == PARENT_TERMINAL and previous["FINAL_backup"] == PARENT_FINAL
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] == (not preflight) and gate["remaining_invocations"] == int(not preflight)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False, "EXACT_CLOSED_FIT_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def verify_score_parity(value, archived):
    need(value["rows"] == archived["rows"]
         and set(value["timeframes"]) == set(archived["timeframes"]) == set(readout.target.TIMEFRAMES),
         "EXACT_SCORE_POPULATION")
    checks = 0
    for tf, group in value["timeframes"].items():
        old_group = archived["timeframes"][tf]
        for head in ("first_turn", "QUIET"):
            got, old = group[head], old_group[head]
            need(set(got["by_lead_minutes"]) == set(old["by_lead_minutes"]), "EXACT_SCORE_LEADS")
            for name, a in {**got["by_lead_minutes"], "pooled": got["pooled"]}.items():
                b = old["pooled"] if name == "pooled" else old["by_lead_minutes"][name]
                need(all(a["support"][k] == v for k, v in b["support"].items()), "EXACT_ARCHIVED_SUPPORT")
                for arm, scores in b["arms"].items():
                    for metric in ("NLL_sum", "Brier_sum"):
                        x, y = a["arms"][arm][metric], scores[metric]
                        need((x is y is None) or (x is not None and y is not None and np.isclose(x, y, rtol=1e-11, atol=1e-10)),
                             "EXACT_ARCHIVED_SCORE:" + tf + ":" + head + ":" + name + ":" + arm + ":" + metric)
                        checks += 1
    return checks


def attribute_later(refs):
    target_data = host.read(refs["later_result"])
    labels = replay.load_arrays(refs["later_target"], target_data["target_archive"]["array_headers"], readout.scorer.SCORE_KEYS)
    issue = labels["issue_ns"]
    selected = np.arange(len(issue), dtype=np.int64)
    x = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, selected)
    month, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(mature.all() and len(issue) == target_data["capture_axis"]["rows"], "EXACT_MATURE_CAPTURE_AXIS")
    saved = host.read(refs["frozen_fit"])
    old_plan = host.read(refs["prior_plan"])
    need(readout.validate_frozen(saved, refs["prior_plan"], old_plan["inputs"]), "EXACT_ARCHIVED_FIT")
    candidate = saved["fits"][readout.LAST]
    eta = readout.model.predict_residual(x, selected, candidate["fit"])
    archived = host.read(refs["prior_result"])["later"]["months"]
    all_months, checks = {}, 0
    for index, name in enumerate(readout.later.MONTHS, start=1):
        use = month == index
        scoped = {key: a[use] for key, a in labels.items()}
        report = attribution.decompose_scope(scoped, candidate["reference"], {key: a[use] for key, a in eta.items()})
        checks += verify_score_parity(report, archived[name])
        all_months[name] = report
    return all_months, checks


def operation(binding, preflight):
    cap = host.capped()
    guard = readout.capture.payload_guard()
    plan = host.read(binding, PLAN)
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and plan == build_plan() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_CANONICAL_AUDIT")
    host.head_clear(plan["source_commit"])
    policy = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy), binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    refs = plan["inputs"]
    shared.archive_verified(PARENT_FINAL, refs["prior_plan"], "FINAL", name=readout.NAME)
    need(not guard["open_counts"] and guard["denied"] == 0, "PREFLIGHT_PAYLOAD_CLOSED")
    if preflight:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, obs, queued = authority.observe(refs["collector"], binding, context=IDLE, prereboot=True)
        return host.publish(PREFLIGHT, {"status": PASS, "plan": binding, "boot": boot, "observation": obs,
                                        "execution": cap, "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle({**plan, "collector": refs["collector"]}, binding,
                                                    host.read(gate["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                             "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_sig, _frame):
        raise TimeoutError("TURN_QUIET_ATTRIBUTION_DEADLINE")

    old_signal = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    started = time.monotonic()
    try:
        payloads = [refs["later_target"], refs["capture"]["representations"]["LATER"]["ordered"]["file"]]
        guard["allowed"] = {item["path"] for item in payloads}
        months, checks = attribute_later(refs)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in payloads), "EXACT_PAYLOAD_BOOKENDS")
        host.head_clear(plan["source_commit"])
        need(host.file_ref(PLAN) == binding and host.file_ref(host.POLICY) == policy
             and host.current_live_boot() == boot, "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "months": months,
            "exact_archived_proper_score_checks": checks, "historic_model_fit": refs["frozen_fit"],
            "payload_opens": guard["open_counts"], "fit_calls": 0, "native_forwards": 0,
            "test_data_used": False, "job_cgroup_peak_bytes": peak, "seconds": time.monotonic() - started})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_signal)
    return host.publish(ROOT / "TERMINAL.json", end)


def archive(binding, phase):
    host.capped()
    plan = host.read(binding, PLAN)
    need(plan == build_plan(), "EXACT_ARCHIVE_PLAN")
    refs = plan["inputs"]
    if phase == "SOURCE":
        items = [binding, plan["qualification_scope"], plan["source_qualification"], *plan["source_paths"],
                 PARENT_TERMINAL, PARENT_FINAL, PARENT_BOOT, refs["prior_result"],
                 refs["prior_plan"], refs["later_result"], refs["collector"], refs["capture"]["result"]]
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(term)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and host.file_ref(host.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        gate = validate_policy(host.read(policy), binding, preflight=False)
        items = [binding, term, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"], host.file_ref(RUN_LOG)]
        if end["status"] == "COMPLETE":
            items.append(end["result"])
    return authority.write_local_archive(NAME, KEY, phase, binding, {host.typed(item): item for item in items},
                                         shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    binding = {"path": str(PLAN), "sha256": args.sha256}
    result = archive(binding, args.phase) if args.phase.isupper() else operation(binding, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
