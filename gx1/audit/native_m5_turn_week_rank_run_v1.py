"""One-use cached rank audit of the original M15 first-turn candidate."""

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

from gx1.audit import native_m5_turn_m15_block_score_v1 as block
from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as prior
from gx1.audit import native_m5_turn_week_rank_v1 as rank

h, readout, shared = prior.host, prior.readout, prior.shared
scorer = readout.scorer
NAME = "M5_FROZEN_M15_TURN_WEEK_RANK_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
IDLE = prior.authority.BootContext(NAME, prior.PARENT_TERMINAL, prior.PARENT_BOOT, KEY)
DEADLINE = 180
RANK_FIELDS = ("AUC", "positive_AP", "negative_AP", "NLL_sum", "Brier_sum")


def need(ok, field):
    if not ok:
        raise ValueError("M15_TURN_WEEK_RANK_" + field)


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    quality = h.file_ref(QUALIFICATION)
    q = h.read(quality, QUALIFICATION)
    need(q["source_commit"] == commit and q["cases_passed"] > 0
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    refs = prior.inputs()
    sources = (
        "gx1/audit/native_m5_turn_week_rank_run_v1.py",
        "gx1/audit/native_m5_turn_week_rank_v1.py",
        "gx1/audit/native_m5_turn_quiet_loss_attribution_run_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
        "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
        "gx1/audit/native_m5_turn_quiet_score_v1.py",
        "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py",
        "scripts/gx1_capped_run.sh",
        "tests/test_native_m5_turn_week_rank_v1.py",
    )
    return {"name": NAME, "source_commit": commit, "qualification": quality, "inputs": refs,
            "sources": [h.file_ref(h.REPO / p) for p in sources],
            "prior_final": prior.PARENT_FINAL, "collector": refs["collector"],
            "read_only_payloads": [refs["later_target"], refs["capture"]["representations"]["LATER"]["ordered"]["file"]],
            "execution": {"class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": DEADLINE},
            "scope": "Original frozen M15 first-turn +15 min, matched mature January-May 2026 DEV. Restrict "
                     "ranking to opposite outcomes in the same UTC ISO week and confirmed start direction. "
                     "Primary issue weights; secondary each distinct positive first-event ID has unit mass "
                     "split among its eligible windows, with negative issue weights unchanged. "
                     "Known support, censored windows and unknown starts matched. Reproduce original pooled "
                     "and monthly AUC, AP both classes and proper sums, including by start. "
                     "No fit, native forward, candidate choice, new threshold or TEST access."}


def policy_binding(binding, *, active):
    policy_ref = h.file_ref(h.POLICY)
    policy = h.read(policy_ref)
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    lane = policy[KEY]
    need(all(policy[k] is False for k in h.FLAGS) and inner["TEST_authorized"] is False
         and lane["plan"] == binding and lane["execution_authorized"] is active
         and lane["remaining_invocations"] == int(active)
         and lane["fit_authorized"] is lane["TEST_authorized"] is lane["relaunch_authorized"] is False,
         "FROZEN_ONE_USE_SCOPE")
    need(all(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (KEY if active else None) for node in (work, inner)), "CURRENT_STAGE")
    return policy_ref, lane


def turn_inputs(refs):
    meta = h.read(refs["later_result"])
    labels = prior.replay.load_arrays(refs["later_target"], meta["target_archive"]["array_headers"], block.SCORE_KEYS)
    issue = labels["issue_ns"]
    rows = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, rows)
    month, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(len(issue) == meta["capture_axis"]["rows"] == 28335 and mature.all(), "EXACT_MATURE_AXIS")
    fit = h.read(refs["frozen_fit"])
    old_plan = h.read(refs["prior_plan"])
    need(readout.validate_frozen(fit, refs["prior_plan"], old_plan["inputs"]), "EXACT_FROZEN_FIT")
    frozen = fit["fits"][readout.LAST]
    eta = readout.model.predict_residual(latent, rows, frozen["fit"])["turn_hazard"][:, block.TF_INDEX]
    states = scorer.prior.own_state(labels, block.TF_INDEX)
    mode, observed, event, ids, through = scorer._event_vector(labels, block.TF_INDEX, issue)
    known, hit = scorer._first_turn_known(issue, scorer.LEADS_NS[block.NATIVE], mode, observed, event, through)
    up = labels["current_up"][:, block.TF_INDEX]
    need(np.array_equal(mode, labels["current_direction_known"][:, block.TF_INDEX])
         and not np.any(up & ~mode), "EXACT_CURRENT_DIRECTION")
    prefix, own = (part[block.TF_INDEX] for part in scorer._reference_tables(frozen["reference"])["turn_hazard"])
    global_z = scorer.loss.turn_curve_logits(np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int8),
                                            np.broadcast_to(prefix, own.shape))[0, block.NATIVE]
    logits = {arm: np.empty(len(issue), dtype=np.float64) for arm in scorer.ARMS}
    logits["prefix_prior"].fill(global_z)
    for start in range(0, len(issue), scorer.prior.CHUNK):
        take = slice(start, min(start + scorer.prior.CHUNK, len(issue)))
        logits["own_state"][take] = scorer.loss.turn_curve_logits(np.zeros(len(states[take])), states[take], own)[:, block.NATIVE]
        logits["candidate"][take] = scorer.loss.turn_curve_logits(eta[take], states[take], own)[:, block.NATIVE]
    for z in logits.values():
        z[~mode] = np.nan
    start_mode = np.where(mode, up.astype(np.int8), np.int8(-1))
    events = ids.copy()
    events[~hit] = b""
    return issue, month, known, hit, events, start_mode, logits


def verify_scope(use, known, hit, start_mode, logits, archived):
    scopes = [(use, archived), *((use & (start_mode == code), archived["by_issue_mode"][side])
                                     for code, side in ((0, "DOWN"), (1, "UP")))]
    comparisons = 0
    for keep, truth in scopes:
        report = scorer._rank_report({arm: z[keep] for arm, z in logits.items()}, known[keep], hit[keep])
        need(all(truth["support"][k] == v for k, v in report["support"].items()), "EXACT_ARCHIVED_SUPPORT")
        for arm in scorer.ARMS:
            actual, expected = report["arms"][arm], truth["arms"][arm]
            need(all(np.isclose(actual[k], expected[k], rtol=1e-11, atol=1e-10) for k in RANK_FIELDS),
                 "EXACT_ARCHIVED_PLUS15_SCORES")
            comparisons += len(RANK_FIELDS)
    return comparisons


def measure(refs):
    issue, month, known, hit, ids, start_mode, logits = turn_inputs(refs)
    archived = h.read(refs["prior_result"])["later"]
    pooled = archived["pooled"]["timeframes"]["M15"]["first_turn"]["native_query"]
    checks = verify_scope(np.ones(len(issue), dtype=np.bool_), known, hit, start_mode, logits, pooled)
    for idx, name in enumerate(readout.later.MONTHS, start=1):
        report = archived["months"][name]["timeframes"]["M15"]["first_turn"]["native_query"]
        checks += verify_scope(month == idx, known, hit, start_mode, logits, report)
    need(len(np.unique(ids[hit])) == pooled["event_universe"]["unique_eligible_event_count"] == 3954,
         "EXACT_ARCHIVED_POSITIVE_EVENTS")
    return {"plus15_archive_checks": checks, "rank": rank.analyze(issue, known, hit, ids, start_mode, logits)}


def operation(binding, plan, cap, *, active):
    guard = readout.capture.payload_guard()
    policy_ref, lane = policy_binding(binding, active=active)
    shared.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=NAME)
    shared.archive_verified(prior.PARENT_FINAL, plan["inputs"]["prior_plan"], "FINAL", name=readout.NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_NO_PAYLOAD")
    if not active:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, obs, queued = prior.authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        return h.publish(PREFLIGHT, {"status": prior.PASS, "plan": binding, "boot": boot, "observation": obs,
                                     "execution": cap, "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle(plan, binding, h.read(lane["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_TURN_WEEK_RANK_DEADLINE")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    start = time.monotonic()
    try:
        payloads = plan["read_only_payloads"]
        guard["allowed"] = {item["path"] for item in payloads}
        value = measure(plan["inputs"])
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(item["path"])) == item for item in (*payloads, *plan["sources"]))
             and h.file_ref(h.POLICY) == policy_ref and h.file_ref(PLAN) == binding and h.current_live_boot() == boot,
             "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, **value, "fit_calls": 0,
            "native_forwards": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "seconds": time.monotonic() - start, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, plan, label):
    if label == "SOURCE":
        refs = [binding, plan["qualification"], *plan["sources"], prior.PARENT_TERMINAL, prior.PARENT_FINAL,
                plan["inputs"]["frozen_fit"]]
    else:
        terminal_ref = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(terminal_ref)
        claim = h.read(terminal["claim"])
        policy_ref, lane = policy_binding(binding, active=True)
        complete = terminal["status"] == "COMPLETE" and terminal["source_unchanged"] is True
        failed = terminal["status"] == "FAILED_CONSUMED" and terminal["source_unchanged"] is None
        need(claim["policy"] == policy_ref and (complete or failed)
             and terminal["test_data_used"] is False and terminal["plan"] == binding, "FINAL_POLICY")
        refs = [binding, terminal_ref, terminal["claim"], policy_ref, lane["SOURCE_backup"], lane["preflight"],
                h.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(item): item for item in refs}
    need(len(refs) == len(members), "ARCHIVE_EXACT_MEMBERS")
    return prior.authority.write_local_archive(NAME, KEY, label, binding, members, shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    plan = plan_document()
    if args.phase == "plan":
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        result = archive_phase(binding, plan, args.phase) if args.phase in ("SOURCE", "FINAL") else operation(
            binding, plan, cap, active=args.phase == "run")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
