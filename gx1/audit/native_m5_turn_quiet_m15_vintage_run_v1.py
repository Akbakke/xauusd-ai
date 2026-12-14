"""One-use CPU replay crossing already-frozen M15 probability components."""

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

from gx1.audit import native_m5_turn_quiet_m15_vintage_effect_v1 as effect
from gx1.audit import native_m5_turn_quiet_m15_vintage_score_v1 as score
from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as prior


h, readout, archives = prior.host, prior.readout, prior.shared
NAME = "M5_FROZEN_M15_TURN_QUIET_VINTAGE_CROSS_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
VINTAGES = ("2024", "2025")
FIT_ROWS = {"2024": 141565, "2025": 212508}
PARENT = "m5_frozen_m15_turn_block_contrast_20261214_001"
PARENT_TERMINAL = prior.replay.ref(PARENT.upper() + "/TERMINAL.json",
    "0ed8258ae85098e22a8e7aad55dd23b9ab66da6afa11a3690013454c2629dc9b")
PARENT_FINAL = prior.replay.ref(PARENT.upper() + "_FINAL.receipt.json",
    "2c4e01f102fd56c30c6c3c312090ee01842c213f586e46a444752c12d6a2d660")
ATTR_TERMINAL = prior.replay.ref(prior.NAME + "/TERMINAL.json",
    "f9aa9b63e347256c675f649bd0c1874d987f42831ed6c585860642b4f9315456")
ATTR_FINAL = prior.replay.ref(prior.NAME + "_FINAL.receipt.json",
    "0234c03a8587b53fa6c9dc54a66b7b3e49098546f1fffc1bd95ace2fd11b85e4")
IDLE = prior.authority.BootContext(NAME, prior.PARENT_TERMINAL, prior.PARENT_BOOT, KEY)


def need(ok, tag):
    if not ok:
        raise ValueError("FROZEN_M15_TURN_QUIET_VINTAGE_CROSS_" + tag)


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    quality = h.file_ref(QUALIFICATION)
    qualification = h.read(quality, QUALIFICATION)
    end = h.read(PARENT_TERMINAL)
    need(qualification["source_commit"] == commit and qualification["focused_cases_passed"] > 0
         and qualification["row_payload_opens"] == 0 and end["status"] == "COMPLETE"
         and end["test_data_used"] is False and end["exit_code"] == 0
         and h.read(PARENT_FINAL)["plan"] == end["plan"], "EXACT_SOURCE_AND_PREDECESSOR")
    refs = prior.inputs()
    attr_end = h.read(ATTR_TERMINAL)
    need(attr_end["status"] == "COMPLETE" and attr_end["test_data_used"] is False
         and attr_end["exit_code"] == 0 and h.read(ATTR_FINAL)["plan"] == attr_end["plan"]
         and h.read(attr_end["plan"])["inputs"] == refs, "EXACT_MATCHED_ATTRIBUTION_PAYLOADS")
    payload_scope = [refs["later_target"], refs["capture"]["representations"]["LATER"]["ordered"]["file"]]
    sources = ("gx1/audit/native_m5_turn_quiet_m15_vintage_run_v1.py",
               "gx1/audit/native_m5_turn_quiet_m15_vintage_effect_v1.py",
               "gx1/audit/native_m5_turn_quiet_m15_vintage_score_v1.py",
               "gx1/audit/native_m5_turn_quiet_loss_attribution_run_v1.py",
               "gx1/audit/native_m5_turn_m15_block_score_v1.py",
               "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
               "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
               "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
               "gx1/contracts/native_m5_direction_io_firewall_v1.py",
               "scripts/gx1_capped_run.sh",
               "tests/test_native_m5_turn_quiet_m15_vintage_effect_v1.py",
               "tests/test_native_m5_turn_quiet_m15_vintage_score_v1.py")
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": quality,
            "sources": [h.file_ref(h.REPO / path) for path in sources], "inputs": refs, "collector": refs["collector"],
            "predecessor": PARENT_TERMINAL, "predecessor_FINAL": PARENT_FINAL,
            "attribution_terminal": ATTR_TERMINAL, "attribution_FINAL": ATTR_FINAL, "read_only_payloads": payload_scope,
            "scope": "Exactly the 28,335 previously scored January-May 2026 DEV issues on M15 first turn and QUIET. "
                     "Cross the frozen 2024 and 2025 fit-prefix base tables with their exact frozen residual "
                     "predictions, each using its original fit-prefix standardizer and all five TF blocks. "
                     "Keep fixed 2025 prior and own-state references for the archive check. Every 288 leads "
                     "for proper scores, +15 min ranks pooled or by known start direction, and UNKNOWN retained. "
                     "Estimate baseline and residual changes with both paths of the prebound 2x2. No new parameters.",
            "fit_cutoffs_in_utc": ["2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z"],
            "selection_authorized": False, "fit_authorized": False, "TEST_authorized": False,
            "execution": {"class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": 300},
            "maximum_invocations": 1}


def validate_policy(policy, binding, preflight):
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    previous = policy[PARENT]
    gate = policy[KEY]
    need(all(policy[k] is False for k in h.FLAGS) and inner["TEST_authorized"] is False
         and previous["status"] == "COMPLETE_CONSUMED"
         and previous["terminal"] == work["latest_terminal"] == PARENT_TERMINAL and previous["FINAL_backup"] == PARENT_FINAL
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight)
         and gate["read_only_payloads"] == h.read(binding, PLAN)["read_only_payloads"]
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"]
         is gate["selection_authorized"] is False,
         "EXACT_FROZEN_ONLY_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def measure(refs):
    payload_meta = h.read(refs["later_result"])
    labels = prior.replay.load_arrays(refs["later_target"], payload_meta["target_archive"]["array_headers"],
                                      readout.scorer.SCORE_KEYS)
    issue = labels["issue_ns"]
    selected = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, selected)
    month, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(mature.all() and len(issue) == payload_meta["capture_axis"]["rows"] == 28335, "EXACT_LATER_MATURE_AXIS")
    saved = h.read(refs["frozen_fit"])
    old_plan = h.read(refs["prior_plan"])
    need(readout.validate_frozen(saved, refs["prior_plan"], old_plan["inputs"]), "EXACT_CONVERGED_FIT_BOOKENDS")
    cells = {year: saved["fits"][year] for year in VINTAGES}
    column = readout.target.TIMEFRAMES.index("M15")
    eta_by_vintage = {}
    for year, cell in cells.items():
        cutoff = int(np.datetime64(year + "-01-01T00:00:00", "ns").astype(np.int64))
        need(cell["cutoff_ns"] == cutoff and cell["fit_rows"] == FIT_ROWS[year], "EXACT_OLD_AND_NEW_TRAIN_CUTOFF:" + year)
        eta = readout.model.predict_residual(latent, selected, cell["fit"])
        eta_by_vintage[year] = {head: vector[:, column] for head, vector in eta.items()}
    archived = h.read(refs["prior_result"])["later"]["months"]
    reports = {}
    checks = {}
    for idx, name in enumerate(readout.later.MONTHS, start=1):
        take = month == idx
        need(int(take.sum()) == payload_meta["support_by_month"][name]["issues"], "EXACT_ARCHIVED_MONTH:" + name)
        scoped = {key: value[take] for key, value in labels.items()}
        eta = {year: {head: vector[take] for head, vector in value.items()} for year, value in eta_by_vintage.items()}
        report = score.score_month(scoped, cells, eta)
        checks[name] = score.verify_archived(report, archived[name])
        reports[name] = report
    return {"later_issues": len(issue), "fit_vintages": {
                year: {key: cell[key] for key in ("fit_rows", "cutoff_ns")} for year, cell in cells.items()},
            "archive_checks": checks, "effect": effect.aggregate(reports),
            "per_month_per_lead": {month: {head: groups["by_lead_minutes"]
                                          for head, groups in report["timeframes"]["M15"].items()
                                          if head in ("first_turn", "QUIET")} for month, report in reports.items()}}


def operation(binding, plan, preflight, cap):
    guard = readout.capture.payload_guard()
    pref = h.file_ref(h.POLICY)
    gate = validate_policy(h.read(pref), binding, preflight)
    archives.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    refs = plan["inputs"]
    archives.archive_verified(prior.PARENT_FINAL, refs["prior_plan"], "FINAL", name=readout.NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_CLOSED_PAYLOAD")
    if preflight:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, obs, queued = prior.authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        return h.publish(PREFLIGHT, {"status": prior.PASS, "plan": binding, "boot": boot, "observation": obs,
            "execution": cap, "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle(plan, binding, h.read(gate["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": pref, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_M15_TURN_QUIET_VINTAGE_CROSS_DEADLINE")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["execution"]["deadline_seconds"])
    start = time.monotonic()
    try:
        payloads = plan["read_only_payloads"]
        guard["allowed"] = {item["path"] for item in payloads}
        values = measure(refs)
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(item["path"])) == item for item in payloads)
             and h.file_ref(h.POLICY) == pref and h.file_ref(PLAN) == binding and h.current_live_boot() == boot,
             "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, **values,
            "payload_opens": guard["open_counts"], "fit_calls": 0, "native_forwards": 0, "test_data_used": False,
            "job_cgroup_peak_bytes": peak, "seconds": time.monotonic() - start})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    return h.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, plan, phase):
    refs = [binding, plan["source_qualification"], *plan["sources"], PARENT_TERMINAL, PARENT_FINAL,
            ATTR_TERMINAL, ATTR_FINAL, prior.PARENT_TERMINAL, prior.PARENT_FINAL, plan["inputs"]["qualifying_boot"]]
    if phase == "FINAL":
        terminal_ref = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(terminal_ref)
        claim = h.read(terminal["claim"])
        need(terminal["plan"] == binding and terminal["test_data_used"] is False
             and claim["policy"] == h.file_ref(h.POLICY), "EXACT_TERMINAL_AND_POLICY")
        gate = validate_policy(h.read(claim["policy"]), binding, False)
        refs = [binding, terminal_ref, terminal["claim"], claim["policy"], gate["preflight"],
                gate["SOURCE_backup"], h.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return prior.authority.write_local_archive(NAME, KEY, phase, binding, members, archives.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    plan = plan_document()
    if args.phase == "plan":
        need(args.plan_sha256 is None, "UNIQUE_PLAN_CREATION")
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.plan_sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        if args.phase in ("SOURCE", "FINAL"):
            result = archive_phase(binding, plan, args.phase)
        else:
            result = operation(binding, plan, args.phase == "preflight", cap)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
