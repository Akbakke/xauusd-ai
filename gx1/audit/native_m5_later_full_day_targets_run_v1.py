"""Project canonical full-day targets on the exact frozen January–May issue axis."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_frozen_sequence_readout_run_v1 as capture
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as terminal
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as payload
from gx1.audit import native_m5_turn_quiet_reference_run_v1 as predecessor
from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz
from gx1.contracts import market_state_native_m5_targets_v1 as target

host, authority, archives = predecessor.host, predecessor.authority, predecessor.shared
NAME = "M5_FULL_DAY_LATER_TARGETS_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
OUTPUT = "LATER_FULL_DAY_TARGETS.npz"
PASS = "PREFLIGHT_PASS_NO_PAYLOAD_NO_PROJECTION"
PARENT = predecessor.ref(predecessor.NAME + "/TERMINAL.json",
                         "b902ef4b9e1d3616f83f24f1876ac4b9d1b81c1d800fd182eb78ab5515905b8e")
PARENT_FINAL = predecessor.ref(predecessor.NAME + "_FINAL.receipt.json",
                               "2e243ae9b97b05b974ffa71e83873d975ccf445a5f0764ac376ceff9edcc1559")
CAPTURE_BOOT = predecessor.PARENT_BOOT
IDLE_CONTEXT = authority.BootContext(NAME, PARENT, CAPTURE_BOOT, KEY)
AXES = ("issue_ns", "source_rows")
LEADS = np.asarray(target.DIRECTION_PATH_STATE_HORIZONS, dtype=np.int64)
MINUTE_NS = 60_000_000_000
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_later_full_day_targets_run_v1.py",
    "tests/test_native_m5_later_full_day_targets_v1.py",
    *capture.axes.SOURCES,
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_first_hit_opportunity_study_v1.py",
    "gx1/audit/native_m5_full_direction_study_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_campaign_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "scripts/gx1_capped_run.sh",
)))


def need(ok, detail):
    if not ok:
        raise ValueError("LATER_FULL_DAY_TARGETS_" + detail)


def prepare():
    end = host.read(PARENT)
    out = host.read(end["result"])
    need(end["status"] == "COMPLETE" and end["exit_code"] == 0 and end["source_unchanged"] is True
         and end["test_data_used"] is out["test_data_used"] is False
         and end["plan"] == out["plan"] and end["claim"] == out["claim"]
         and out["reference_fit_calls"] == out["DEV_fit_calls"] == out["native_forward_calls"] == 0,
         "EXACT_COMPLETE_JUNE_PREDECESSOR")
    refs = later.later_inputs()
    bounds = capture.axes.prepare(capture.axes.bindings())
    receipt = capture.capture_binding()
    frozen = receipt["cohorts"]["LATER"]
    clocks = {k + "_sha256": frozen[k + "_sha256"] for k in AXES}
    need(frozen["rows"] == capture.axes.COHORT_ROWS["LATER"], "EXACT_AUTHENTICATED_LATER_AXIS")
    ready = host.read(predecessor.PARENT_SCOPE)["collector"]
    need(host.file_ref(host.typed(ready)) == ready, "PINNED_READINESS_COLLECTOR")
    return {"inputs": refs, "capture_result": receipt["result"], "capture_archives": receipt["archives"],
            "capture_axis": {"rows": frozen["rows"], **clocks},
            "archived_native_coverage": bounds["later_coverage"], "collector": ready,
            "predecessor": PARENT, "predecessor_final": PARENT_FINAL, "known_boot": CAPTURE_BOOT}


def scope_document():
    bindings = prepare()
    return {**bindings, "schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
            "source_paths": [host.file_ref(host.REPO / name) for name in SOURCES],
            "output_root": str(ROOT), "output_names": [OUTPUT], "selected_target_keys": list(later.LATER_FULL_DAY_LABEL_KEYS),
            "target_contract": target.direction_path_target_contract(),
            "clock": "Exact frozen ordered LATER issue/source axes. Apply the existing strict common +1440-minute "
                     "maturity cutoff per month. Keep previous native endpoint support exactly.",
            "source_role": "Existing pre-July tape, truncate at June 1 before state construction. Projections use "
                           "each declared calendar month's exclusive cutoff, with prior native history for the FSM.",
            "purpose": "Materialize reusable labels and measure class/censor support by TF, month and lead. "
                       "No feature or model payload, reference fit, model fit, optimizer, or forecast.",
            "maximum_invocations": 1, "deadline_seconds": 360, "fit_authorized": False, "TEST_authorized": False}


def build_plan():
    scope_ref = host.file_ref(SCOPE)
    qualification = host.file_ref(QUALIFICATION)
    scope = host.read(scope_ref)
    q = host.read(qualification)
    need(scope == scope_document() and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**scope, "scope": scope_ref, "source_qualification": qualification}


def validate_policy(policy, binding, preflight):
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    gate = policy[KEY]
    parent = policy[predecessor.KEY]
    need(all(policy[k] is False for k in host.FLAGS) and inner["TEST_authorized"] is False
         and parent["status"] == "COMPLETE_CONSUMED" and parent["terminal"] == work["latest_terminal"] == PARENT
         and parent["FINAL_backup"] == PARENT_FINAL
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] == (not preflight) and gate["remaining_invocations"] == int(not preflight)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
         "EXACT_CLOSED_FIT_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def validate_capture(targets, coverage, plan):
    expected = plan["capture_axis"]
    actual = {"rows": len(targets["issue_ns"])}
    actual.update({k + "_sha256": later.h1_data._digest(targets[k]) for k in AXES})
    need(actual == expected and coverage["native_queries"] == plan["archived_native_coverage"]
         and set(targets) == set(later.LATER_FULL_DAY_LABEL_KEYS), "EXACT_FROZEN_AXIS_AND_NATIVE_QUERY_PARITY")
    return actual


def support_by_month(targets):
    """One month/TF allocation at a time. Count all mature positive/censored windows."""
    issue = targets["issue_ns"]
    month, mature = later._monthly_maturity(issue, int(LEADS[-1])*MINUTE_NS)
    need(mature.all(), "MATURE_SCORE_ROWS")
    support = {}
    for i, name in enumerate(later.MONTHS, start=1):
        rows = month == i
        endpoints = issue[rows, None] + LEADS * MINUTE_NS
        tf_support = {}
        for t, tf in enumerate(target.TIMEFRAMES):
            mode = targets["issue_direction_known"][rows, t]
            turn = targets["first_event_observed"][rows, t]
            turn_time = targets["first_event_time_ns"][rows, t]
            turn_hit = mode[:, None] & turn[:, None] & (turn_time[:, None] <= endpoints)
            remains = targets["risk_known_through_ns"][rows, t, None] >= endpoints
            turn_known = mode[:, None] & (turn_hit | remains)
            a = targets["state_activity"][rows, t]
            ak = targets["state_activity_known"][rows, t]
            quiet = ak & ~a
            lead = target.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES[t]
            ids = targets["first_event_id"][rows, t]
            start_up = targets["current_up"][rows, t]
            tf_support[tf] = {
                "turn_known_by_lead": turn_known.sum(axis=0).tolist(),
                "turn_positive_by_lead": turn_hit.sum(axis=0).tolist(),
                "turn_censored_known_issue_mode_by_lead": (mode[:, None] & ~turn_known).sum(axis=0).tolist(),
                "unknown_issue_mode": int((~mode).sum()),
                "activity_known_by_lead": ak.sum(axis=0).tolist(), "quiet_by_lead": quiet.sum(axis=0).tolist(),
                "native_query": {"minutes": int(LEADS[lead]),
                    "unique_first_events": len(np.unique(ids[turn_hit[:, lead]])),
                    "turn_known_from_up": int(np.count_nonzero(turn_known[:, lead] & start_up)),
                    "turn_positive_from_up": int(np.count_nonzero(turn_hit[:, lead] & start_up)),
                    "turn_known_from_down": int(np.count_nonzero(turn_known[:, lead] & ~start_up)),
                    "turn_positive_from_down": int(np.count_nonzero(turn_hit[:, lead] & ~start_up))},
            }
        support[name] = {"issues": int(rows.sum()), "targets": tf_support}
    return support


def same_boot_event(left, right):
    """Match the boot counter, kernel event and WSL instance, without the UTC estimate."""
    keys = ("physical_windows_boot_id", "event_record_id", "event_utc", "wsl_boot_id")
    return all(left[key] == right[key] for key in keys)


def verify_idle(plan, binding, proof, *, match_boot_event=False):
    boot, blockers = host.clear_inventory(proof["observation"], plan["collector"])
    live = host.current_live_boot()
    same_boot = same_boot_event(boot, live) if match_boot_event else boot == live
    need(proof["status"] == PASS and proof["plan"] == binding and proof["payload_opens"] == 0
         and boot == proof["boot"] and same_boot, "EXACT_BOOT_PREFLIGHT")
    earlier = proof["nonexecuting_maintenance"]
    maintenance = None
    if blockers:
        queued = authority.prereboot_queue_targets(blockers, proof["observation"])
        need(queued and len(queued) == len(blockers) and earlier is not None, "REGISTERED_NONEXECUTING_QUEUE")
        host.fresh(earlier["observed_utc"])
        authority.verify_queued_maintenance(queued, earlier["tasks"])
        maintenance = authority.observe_queued_maintenance(queued)
    need((maintenance is None) == (earlier is None), "EXACT_IDLE_PROOF")
    host.fresh(proof["observation"]["completed_utc"])
    return boot, maintenance


def operation(binding, preflight):
    cap = host.capped()
    plan = host.read(binding, PLAN)
    guard = payload._price_fact_dev_payload_guard(plan)
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and plan == build_plan() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_AUDIT")
    host.head_clear(plan["source_commit"])
    policy = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy), binding, preflight)
    archives.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    prev = host.read(PARENT)
    archives.archive_verified(PARENT_FINAL, prev["plan"], "FINAL", name=predecessor.NAME)
    metadata = later.validate_later_inputs(plan["inputs"])
    need(not guard["physical_payload_opens"] and guard["denied_attempts"] == 0, "PREFLIGHT_PAYLOAD_LOCKED")
    if preflight:
        IDLE_CONTEXT.host_root.mkdir(exist_ok=True)
        boot, obs, queued = authority.observe(plan["collector"], binding, context=IDLE_CONTEXT, prereboot=True)
        return host.publish(PREFLIGHT, {"status": PASS, "plan": binding, "boot": boot, "observation": obs,
                                        "execution": cap, "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = verify_idle(plan, binding, host.read(gate["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                             "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_sig, _frame):
        raise TimeoutError("LATER_FULL_DAY_TARGETS_DEADLINE")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    began = time.monotonic()
    try:
        guard["enabled"] = True
        labels, coverage = later.load_later_full_day_labels(plan["inputs"], metadata)
        clocks = validate_capture(labels, coverage, plan)
        support = support_by_month(labels)
        saved = _publish_direction_path_npz(ROOT, OUTPUT, labels)
        need(all(saved["array_headers"][key]["sha256"] == clocks[key + "_sha256"] for key in AXES)
             and set(guard["physical_payload_opens"]) == {plan["inputs"]["raw_tape"]["path"], saved["arrays"]["path"]}
             and guard["denied_attempts"] == DIRECTION_IO["denied_attempts"] == 0, "EXACT_PAYLOAD_INVENTORY")
        host.head_clear(plan["source_commit"])
        need(host.file_ref(PLAN) == binding and host.file_ref(host.POLICY) == policy
             and host.current_live_boot() == boot, "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        out = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "target_archive": saved,
            "target_contract": plan["target_contract"], "capture_axis": clocks, "coverage": coverage,
            "support_by_month": support, "payload_opens": guard["physical_payload_opens"], "fit_calls": 0,
            "native_forwards": 0, "test_data_used": False, "seconds": time.monotonic() - began,
            "job_cgroup_peak_bytes": peak})
        end = terminal.terminal_document(binding, claim, result=out)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return host.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, phase):
    host.capped()
    plan = host.read(binding, PLAN)
    need(plan == build_plan(), "EXACT_ARCHIVE_PLAN")
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["source_paths"],
                *[v for k, v in plan["inputs"].items() if k != "raw_tape"], plan["capture_result"],
                *plan["capture_archives"].values(), PARENT, PARENT_FINAL, plan["collector"], CAPTURE_BOOT]
    else:
        t = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(t)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and host.file_ref(host.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        gate = validate_policy(host.read(policy), binding, preflight=False)
        refs = [binding, t, end["claim"], policy, gate["SOURCE_backup"],
                gate["preflight"], host.file_ref(RUN_LOG)]
        if end["status"] == "COMPLETE":
            refs.extend((end["result"], host.read(end["result"])["target_archive"]["arrays"]))
    members = {host.typed(ref): ref for ref in refs}
    return authority.write_local_archive(NAME, KEY, phase, binding, members, archives.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    binding = {"path": str(PLAN), "sha256": args.sha256}
    result = archive_phase(binding, args.phase) if args.phase.isupper() else operation(binding, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
