"""One-use label-only audit of H4 first-turn and endpoint agreement on reused DEV."""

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

from gx1.audit import native_m5_frozen_side_issue_bindings_v1 as side
from gx1.audit import native_m5_h4_turn_endpoint_v1 as cross
from gx1.audit import native_m5_m15_joint_composition_run_v1 as composition
from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as turn
from gx1.contracts import market_state_native_m5_targets_v1 as target


h, readout, authority, shared = composition.h, composition.readout, composition.authority, composition.shared
NAME = "M5_FROZEN_H4_TURN_ENDPOINT_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
DEADLINE = 180
COMPOSITION = side._refs(
    composition.NAME,
    "e51519364f10287d24bca47d7d09c663076c39df56b20de23e5286e9072195a1",
    "071ffc7e18b01039dcd5cb88f9bfb671e9964a751eea1eb861c9e54b3b97a41e",
    "5aa308c33af59990182022ba2b4188ff5d9e7389d05c3843576f2edbbeff24e5",
    "9cf8a80ec36408365bca099a01e86d6fbcc8dafa575f0bd2f825baf42076a89c",
)
TARGET_NAME = readout.late_targets.NAME
TARGET = side._refs(
    TARGET_NAME,
    "b5dfa2475a0665b1e3e6a540ab8e8551d0a99c156b2d29fb0b4da33a1f9dbdb0",
    "7b6042d95133bb7129b72818b42ee1b48326dd9c19b2297095645b2de4046281",
    "6f3ca338f248b5797e839fe9208595e7737059df3f4a3d7ba60c93a7594d15f3",
    "262ff362fc4d2741cbef016fd09cc84cae7e861a359c63f4ba77e253481aaee2",
)
TARGET_ARRAY = side._ref(TARGET_NAME + "/LATER_FULL_DAY_TARGETS.npz",
                         "22b727928b33b6ae948bff172aa341d48ede10d06e7bd2defd7bd9e3f505d58a")
TURN = {
    "plan": side._ref(readout.NAME + "_PLAN.json",
                      "760ebb72c360e45be855562bd22187758c955e2ab1ee869726f83ff75eb95cc7"),
    "result": side._ref(readout.NAME + "/RESULT.json",
                        "89eb986e04f8fddaba36953233101f5b27f86251200730f3793c0ec4e5c02069"),
    "terminal": turn.PARENT_TERMINAL,
    "final": turn.PARENT_FINAL,
}
AXIS = {
    "rows": 28_335,
    "issue_ns_sha256": "802367090a2e5112db4d5fa987b61a641ede130e01f424196b85dc58023ddce4",
    "source_rows_sha256": "c36da5734dd63fd805e1899dfd34c2122268b11923a75a2d56f9ff69bc4296ad",
}
IDLE = authority.BootContext(NAME, COMPOSITION["terminal"], composition.BOOT, KEY)
SOURCES = (
    "gx1/audit/native_m5_h4_turn_endpoint_run_v1.py",
    "gx1/audit/native_m5_h4_turn_endpoint_v1.py",
    "tests/test_native_m5_h4_turn_endpoint_v1.py",
    "gx1/audit/native_m5_frozen_side_issue_bindings_v1.py",
    "gx1/audit/native_m5_m15_joint_composition_run_v1.py",
    "gx1/audit/native_m5_later_full_day_targets_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
)


def need(ok, detail):
    if not ok:
        raise ValueError("H4_TURN_ENDPOINT_AUDIT_" + detail)


def input_metadata():
    """Authenticate original archives and the exact reused-DEV universe with the label payload closed."""
    parent_plan, previous, _ = side._completed(composition.NAME, COMPOSITION)
    target_plan, labels, _ = side._completed(TARGET_NAME, TARGET, TARGET_ARRAY)
    side_plan, side_result, _ = side._completed(side.ORDERED_NAME, side.ORDERED)
    turn_plan, turn_result, _ = side._completed(readout.NAME, TURN)
    turn_input = turn_plan["inputs"]
    coverage = labels["coverage"]
    headers = labels["target_archive"]["array_headers"]
    capture = side_plan["capture"]["cohorts"]["LATER"]
    boot = h.read(composition.BOOT)
    need(previous["exact_original_pooled_five_tf_score_replay"] is True
         and previous["fit_calls"] == previous["native_forwards"] == 0
         and parent_plan["side_final"] == side.ORDERED["final"] and parent_plan["target_final"] == TARGET["final"]
         and TARGET_ARRAY in parent_plan["read_only_payloads"]
         and parent_plan["collector"] == boot["observation"]["source"],
         "EXACT_COMPLETED_PREDECESSOR")
    need(labels["target_archive"]["arrays"] == turn_input["later_target"] == TARGET_ARRAY
         and turn_input["later_result"] == TARGET["result"] and turn_input["later_terminal"] == TARGET["terminal"]
         and turn_input["later_FINAL"] == TARGET["final"]
         and target_plan["capture_axis"] == labels["capture_axis"] == {key: capture[key] for key in AXIS} == AXIS
         and labels["target_contract"] == target_plan["target_contract"] == target.direction_path_target_contract()
         and coverage["test_data_used"] is False and coverage["exact_native_query_parity"] is True
         and coverage["exclusive_month_cutoffs"] is True and coverage["mature_rows"] == AXIS["rows"]
         and set(cross.LABEL_KEYS) <= set(headers)
         and all(headers[key]["sha256"] == AXIS[key + "_sha256"] for key in ("issue_ns", "source_rows"))
         and set(labels["support_by_month"]) == set(readout.later.MONTHS)
         and side_result["later"]["exact_archived_warm_and_reference_scores_replayed"] is True
         and set(side_result["later"]["targets"]["H4"]["monthly"]) == set(turn_result["later"]["months"])
         == set(readout.later.MONTHS),
         "EXACT_COMPACT_TARGET_AND_REFERENCE_UNIVERSE")
    return {"target": labels, "side": side_result, "turn": turn_result,
            "collector": parent_plan["collector"]}


def plan_document(info):
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qref = h.file_ref(QUALIFICATION)
    qualification = h.read(qref, QUALIFICATION)
    need(qualification["source_commit"] == commit and qualification["cases_passed"] > 0
         and qualification["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and qualification["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {
        "name": NAME, "source_commit": commit, "qualification": qref,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "parent": COMPOSITION, "target": TARGET, "side_reference": side.ORDERED, "turn_reference": TURN,
        "collector": info["collector"], "previous_boot": composition.BOOT, "axis": AXIS,
        "read_only_payloads": [TARGET_ARRAY],
        "execution": {"class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": DEADLINE},
        "scope": "Count the relationship of H4 confirmed first-turn at or before +240 minutes with the "
                 "same issue's +240 endpoint state, overall and by month and confirmed start side. "
                 "Preserve distinct censored, unknown start, unknown activity, and active unknown-side "
                 "outcomes. Exact reused January-May 2026 common-mature labels only. Validate the "
                 "original SIDE, first-turn, unique event and QUIET support marginals. "
                 "No fit, forecast, threshold, selection or TEST access.",
    }


def policy_binding(binding, active):
    ref = h.file_ref(h.POLICY)
    policy = h.read(ref)
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    old = policy[composition.KEY]
    gate = policy[KEY]
    need(all(policy[flag] is False for flag in h.FLAGS) and inner["TEST_authorized"] is False
         and old["status"] == "COMPLETE_CONSUMED" and old["remaining_invocations"] == 0
         and old["execution_authorized"] is old["relaunch_authorized"] is False
         and work["latest_terminal"] == old["terminal"] == COMPOSITION["terminal"]
         and old["result"] == COMPOSITION["result"] and old["FINAL_backup"] == COMPOSITION["final"]
         and gate["plan"] == binding and gate["read_only_payloads"] == [TARGET_ARRAY]
         and gate["status"] == ("ADMITTED_ONE_USE" if active else "PREPARED")
         and gate["remaining_invocations"] == int(active) and gate["execution_authorized"] is active
         and gate["fit_authorized"] is gate["selection_authorized"] is gate["TEST_authorized"]
         is gate["relaunch_authorized"] is False, "EXACT_ONE_USE_LABEL_SCOPE")
    for node in (work, inner):
        need(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (KEY if active else None), "CURRENT_STAGE")
    return ref, gate


def verify_marginals(report, side_result, turn_result):
    side_h4 = side_result["later"]["targets"]["H4"]
    turn_later = turn_result["later"]
    scopes = [("pooled", report["pooled"], side_h4["pooled"], turn_later["pooled"])]
    need(set(report["monthly"]) == set(readout.later.MONTHS), "EXACT_REPORT_MONTHS")
    scopes.extend((month, report["monthly"][month], side_h4["monthly"][month], turn_later["months"][month])
                  for month in readout.later.MONTHS)
    checks = 0
    for name, observed, frozen_side, frozen_turn in scopes:
        time_frame = frozen_turn["timeframes"]["H4"]
        native = time_frame["first_turn"]["native_query"]
        expected = {
            "side": frozen_side["support"],
            "first_turn": native["support"],
            "first_turn_by_start": {side_name: native["by_issue_mode"][side_name]["support"]
                                    for side_name in ("DOWN", "UP")},
            "first_turn_event_universe": native["event_universe"],
            "quiet": time_frame["QUIET"]["native_query"]["support"],
        }
        archived = observed["archived_marginals"]
        need(set(archived) == set(expected), "EXACT_MARGINAL_FIELDS:" + name)
        for key, value in expected.items():
            need(archived[key] == value, "ARCHIVED_MARGINAL:" + name + ":" + key)
            checks += 1
    return checks


def measure(info, plan):
    metadata = info["target"]
    labels = readout.frozen_io.load_arrays(TARGET_ARRAY, metadata["target_archive"]["array_headers"], cross.LABEL_KEYS)
    issue, source = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    axis = {"rows": len(issue), "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(source)}
    month, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(axis == plan["axis"] == AXIS and mature.all()
         and np.all(issue[1:] > issue[:-1]) and np.all(source[1:] > source[:-1])
         and all(int(np.count_nonzero(month == i)) == metadata["support_by_month"][name]["issues"]
                 for i, name in enumerate(readout.later.MONTHS, start=1)), "EXACT_MATURE_PHYSICAL_AXIS")
    report = cross.analyze(labels, month)
    return {"axis": axis, "report": report, "archive_marginal_checks": verify_marginals(
        report, info["side"], info["turn"],
    )}


def operation(binding, plan, info, cap, guard, active):
    policy, lane = policy_binding(binding, active)
    shared.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_NO_PAYLOAD")
    if not active:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, report, queued = authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        return h.publish(PREFLIGHT, {"status": readout.late_targets.PASS, "plan": binding, "boot": boot,
                                     "observation": report, "execution": cap,
                                     "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle(plan, binding, h.read(lane["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_signal, _frame):
        raise TimeoutError("H4_TURN_ENDPOINT_AUDIT_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        guard["allowed"] = {TARGET_ARRAY["path"]}
        report = measure(info, plan)
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in (TARGET_ARRAY, *plan["sources"]))
             and h.file_ref(PLAN) == binding and h.file_ref(h.POLICY) == policy and h.current_live_boot() == boot,
             "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, **report,
            "fit_calls": 0, "native_forwards": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, plan, phase):
    if phase == "SOURCE":
        refs = [binding, plan["qualification"], *plan["sources"], composition.BOOT]
        refs.extend(ref for group in (COMPOSITION, TARGET, side.ORDERED, TURN) for ref in group.values())
    else:
        end_ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(end_ref)
        claim = h.read(end["claim"])
        policy, lane = policy_binding(binding, True)
        complete = end["status"] == "COMPLETE" and end["source_unchanged"] is True
        failed = end["status"] == "FAILED_CONSUMED" and end["source_unchanged"] is None
        need(end["plan"] == binding and end["test_data_used"] is False and claim["policy"] == policy
             and (complete or failed), "EXACT_FINAL_POLICY")
        refs = [binding, end_ref, end["claim"], policy, lane["SOURCE_backup"], lane["preflight"], h.file_ref(RUN_LOG)]
        if complete:
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    guard = readout.capture.payload_guard()
    info = input_metadata()
    plan = plan_document(info)
    need(not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "METADATA_ONLY_PLAN")
    if args.phase == "plan":
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        if args.phase in ("SOURCE", "FINAL"):
            result = archive_phase(binding, plan, args.phase)
        else:
            result = operation(binding, plan, info, cap, guard, args.phase == "run")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
