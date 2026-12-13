"""No-fit postmortem of the frozen H1 probability control."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as previous
from gx1.audit.native_m5_price_path_research_v1 import ref
from gx1.contracts.market_state_native_m5_targets_v1 import (
    DIRECTION_PATH_ARRAY_DTYPES,
    direction_path_target_contract,
)

from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as data
from gx1.audit import native_m5_h1_linear_host_v1 as archive
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import (
    require_capped_cpu_audit_execution, require_capped_lock_ancestry,
)

NAME = "M5_H1_DIRECTION_POSTMORTEM_20261213_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
MODULE = "gx1/audit/native_m5_h1_direction_postmortem_v1.py"
EVIDENCE_PATHS = (MODULE, *previous.SOURCES,
                  "gx1/contracts/entry_model_native_input_normalization_v1.py",
                  "gx1/features/smc_v1.py")


def need(ok, issue):
    if not ok:
        raise ValueError("H1_DIRECTION_POSTMORTEM_" + issue)


def scope():
    return {
        "schema_version": KEY, "role": "closed_cpu_no_fit_diagnosis",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in EVIDENCE_PATHS],
        "parent_result": {"path": str(previous.ROOT / "RESULT.json"),
                          "sha256": "c51fc16d782d352a09cbcf5dbb0c0af3f66ebfa63f98916388dc0cec1f6daddd"},
        "parent_terminal": {"path": str(previous.ROOT / "TERMINAL.json"),
                            "sha256": "01d4ec9314802d17725e5115cf18ea59df6e474f9438d08c6b84d4052a034121"},
        "target_inputs": data.input_refs(),
        "clock": {"years": list(previous.YEARS), "lead_minutes": 60,
                  "year_cutoff_purge_minutes": 60, "unit": "UTC_week_for_paired_cohorts"},
        "decision": "Diagnose outcome mismatch, setup stratification, and frozen error. No candidate selection.",
        "hypotheses": [
            "H1 dynamic state and fully observed next-hour net direction can disagree on the same issues.",
            "Current M5 state may differentiate the future H1 side within a fixed current H1 side.",
            "The prior H1 result's poor Brier cannot be removed by a weekly constant probability shift.",
        ],
        "bounds": {"memory": "4G", "swap": "512M", "deadline_seconds": 180, "max_invocations": 1},
        "training_authorized": False, "TEST_authorized": False,
    }


def archive_phase(label, plan_ref, refs):
    plan = host.read(plan_ref, PLAN)
    # Archive only metadata and exact checked source files.
    members = {host.typed(ref): ref for ref in refs}
    need(len(members) == len(refs) and members.get(PLAN) == plan_ref, "ARCHIVE_MEMBERS")
    need(all((p.is_relative_to(host.EVIDENCE) or p.is_relative_to(host.REPO))
             and p.suffix in {".json", ".py", ".md", ".sh"} for p in members), "ARCHIVE_SCOPE")
    if label == "SOURCE":
        required = [*plan["sources"], plan["parent_result"], plan["parent_terminal"]]
    else:
        terminal = host.read(members[ROOT / "TERMINAL.json"], ROOT / "TERMINAL.json")
        need(terminal["plan"] == plan_ref and terminal["test_data_used"] is False, "ARCHIVE_TERMINAL")
        required = [terminal["claim"]]
        if terminal["status"] == "COMPLETE":
            required.append(terminal["result"])
    need(all(members.get(Path(ref["path"])) == ref for ref in required), "ARCHIVE_REQUIRED")
    return archive.write_local_archive(NAME, KEY, label, plan_ref, members, archive_paths(label))


def archive_paths(label):
    prefix = ROOT.with_name(NAME + "_" + label)
    return tuple(prefix.with_suffix(ext) for ext in (".tar.gz", ".manifest.json", ".receipt.json"))


def check_archive(ref, plan_ref, label):
    target, manifest, receipt = archive_paths(label)
    proof = host.read(ref, receipt)
    m = host.read(proof["manifest"], manifest)
    need(proof["archive"] == host.file_ref(target) and proof["name"] == m["name"] == NAME
         and proof["plan"] == m["plan"] == plan_ref and proof["label"] == m["label"] == label
         and proof["members_verified"] == len(m["members"])
         and proof["fsync_file_and_parent"] is proof["independent_member_readback"] is True
         and proof["storage_scope"] == "local_3090" and proof["separate_disk"] is False, "ARCHIVE_READBACK")


def check_plan(binding, preflight):
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENV")
    plan = host.read(binding, PLAN)
    host.head_clear(plan["source_commit"])
    need(plan == scope() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_SCOPE")
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref, host.POLICY)
    work = policy["current_work"]
    direction = work["direction_low_adverse_work"]
    gate = policy[KEY]
    need(all(policy.get(key) is False for key in previous.FLAGS)
         and direction["TEST_authorized"] is False and work["latest_terminal"] == plan["parent_terminal"]
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight)
         and gate["TEST_authorized"] is gate["training_authorized"] is False, "EXACT_CLOSED_TRAINING_POLICY")
    if not preflight:
        pr = host.read(gate["preflight"])
        need(pr["status"] == "PREFLIGHT_PASS_NO_PAYLOAD_NO_FIT" and pr["plan"] == binding
             and work["active_plan"] == direction["active_plan"] == binding
             and work["active_stage"] == direction["active_stage"] == KEY, "PREFLIGHT_AND_ACTIVE_BINDING")
    check_archive(gate["SOURCE_backup"], binding, "SOURCE")
    cert, _ = data.validate_input_metadata(plan["target_inputs"])
    terminal = host.read(plan["parent_terminal"])
    parent = host.read(plan["parent_result"])
    need(terminal["result"] == plan["parent_result"] and terminal["status"] == "COMPLETE"
         and terminal["plan"] == parent["plan"] and terminal["claim"] == parent["claim"]
         and terminal["test_data_used"] is parent["test_data_used"] is False, "COMPLETED_FROZEN_PARENT")
    return plan, policy_ref, cert, parent


def _require(condition, key):
    if not condition:
        raise ValueError("H1_FROZEN_TARGET_POSTMORTEM_" + key)


def _load(refs, cert):
    target = refs["direction_path_target_arrays"]
    target_path = Path(target["path"])
    _require(ref(str(target_path)) == target, "TARGET_SHA_BEFORE")
    spec = cert["target_contract"]
    _require(spec == direction_path_target_contract(), "CANONICAL_TARGET_CONTRACT")
    tf = spec["timeframes"]
    h1, m5 = tf.index("H1"), tf.index("M5")
    lead = spec["state_horizon_minutes"].index(data.HORIZON_MINUTES)
    increments = range(spec["increment_horizon_minutes"].index(data.HORIZON_MINUTES) + 1)
    _require(spec["increment_horizon_minutes"][:len(increments)] == list(range(5, 61, 5)), "HOUR_INCREMENTS")
    headers = cert["array_headers"]
    selectors = {
        "issue_ns": (...,),
        "source_rows": (...,),
        "endpoint_source_rows": (slice(None), lead),
        **{key: (slice(None), h1, lead) for key in data.FUTURE},
        **{key: (slice(None), [h1, m5]) for key in data.CURRENT},
        **{key: (slice(None), h1) for key in ("first_event_observed", "first_event_time_ns", "risk_known_through_ns", "issue_direction_known")},
        **{key: (slice(None), slice(None, len(increments))) for key in ("increment_known", "increment_move_price")},
    }
    out = {}
    with np.load(target_path, allow_pickle=False) as archive:
        _require(set(archive.files) == set(headers) == set(DIRECTION_PATH_ARRAY_DTYPES), "MEMBER_SET")
        for key, selection in selectors.items():
            value = archive[key]
            head = headers[key]
            _require(value.dtype.str == head["dtype"] == DIRECTION_PATH_ARRAY_DTYPES[key]
                     and list(value.shape) == head["shape"] and len(value) == cert["rows"]
                     and data._digest(value) == head["sha256"], "MEMBER:" + key)
            out[key] = value[selection].copy()
            del value
    return out, target, cert


def _validate(a, cert):
    issue, source, endpoint = (a[key] for key in ("issue_ns", "source_rows", "endpoint_source_rows"))
    retained = endpoint >= 0
    _require(len(issue) == len(source) == data.ROWS and np.all(np.diff(issue) > 0)
             and np.all(np.diff(source) > 0) and data.FIT_START_NS <= issue[0] < issue[-1] < data.FIT_END_NS
             and data._digest(issue) == cert["issue_ns_sha256"]
             and data._digest(source) == cert["source_rows_sha256"], "ISSUE_AND_SOURCE_AXES")
    _require(np.all(endpoint >= -1) and np.all(endpoint[retained] > source[retained])
             and np.all(issue[retained] + data.HORIZON_NS < data.FIT_END_NS)
             and not np.any((a["state_activity_known"] | a["state_direction_known"]) & ~retained)
             and not np.any(a["state_activity"] & ~a["state_activity_known"])
             and not np.any(a["state_up"] & ~a["state_direction_known"])
             and not np.any(a["current_activity"] & ~a["current_activity_known"])
             and not np.any(a["current_up"] & ~a["current_direction_known"]), "KNOWN_AND_MATURE_STATE")
    known = a["increment_known"]
    move = a["increment_move_price"]
    _require(np.isfinite(move[known]).all() and np.isnan(move[~known]).all()
             and np.array_equal(known[:, -1] & retained, known[:, -1]), "EXACT_ADJACENT_INCREMENT_MASKS")
    event, event_time, risk = (a[key] for key in ("first_event_observed", "first_event_time_ns", "risk_known_through_ns"))
    known_current = a["issue_direction_known"]
    _require(np.array_equal(known_current, a["current_direction_known"][:, 0])
             and np.all(risk[~known_current] == -1)
             and np.all(risk[known_current] >= issue[known_current])
             and np.all(event_time[~event] == -1)
             and np.all(known_current[event])
             and np.all((event_time[event] > issue[event]) & (event_time[event] <= risk[event])), "TURN_AND_RISK")


def _fraction(n, d):
    return n / d if d else None


def _target_counts(a, score):
    future_active = a["state_activity_known"] & a["state_activity"]
    future_side = future_active & a["state_direction_known"]
    complete = a["increment_known"].all(axis=1)
    known_both = score & future_side & complete
    h1_up = a["state_up"]
    summed = a["increment_move_price"][known_both].sum(axis=1)
    _require(np.isfinite(summed).all(), "FINITE_HOUR_MOVE")
    table = {
        k: {sign: int(np.count_nonzero(side & mask)) for sign, mask in
            (("DOWN", summed < 0), ("ZERO", summed == 0), ("UP", summed > 0))}
        for k, side in (("DOWN", ~h1_up[known_both]), ("UP", h1_up[known_both]))
    }
    current_known = a["current_direction_known"][:, 0]
    current_up = a["current_up"][:, 0]
    deadline = a["issue_ns"] + data.HORIZON_NS
    turn = a["first_event_observed"] & (a["first_event_time_ns"] <= deadline)
    no_turn = current_known & ~turn & (a["risk_known_through_ns"] >= deadline)
    same = current_up == h1_up
    ordered = (
        ("first_turn_then_same_endpoint_side", turn & same),
        ("first_turn_then_other_endpoint_side", turn & ~same),
        ("known_no_turn_same_endpoint_side", no_turn & same),
        ("known_no_turn_other_endpoint_side", no_turn & ~same),
        ("censored_before_endpoint_with_known_initial_side", current_known & ~turn & ~no_turn),
        ("unknown_initial_side", ~current_known),
    )
    turns = {k: int(np.count_nonzero(score & future_side & mask)) for k, mask in ordered}
    agreement = table["DOWN"]["DOWN"] + table["UP"]["UP"]
    opposite = table["DOWN"]["UP"] + table["UP"]["DOWN"]
    rows = int(score.sum())
    side_rows = int(np.count_nonzero(score & future_side))
    supported = int(known_both.sum())
    zeros = table["DOWN"]["ZERO"] + table["UP"]["ZERO"]
    continuous = int(np.count_nonzero(score & complete))
    endpoint_retained = score & (a["endpoint_source_rows"] >= 0)
    _require(sum(turns.values()) == side_rows and agreement + opposite + zeros == supported,
             "EXHAUSTIVE_TARGET_TABLES")
    # Confirmed first-turn timestamps and uninterrupted known-through intervals
    # refer to the same FSM segment. Endpoint side must persist if no turn occurred.
    _require(turns["known_no_turn_other_endpoint_side"] == 0, "NO_TURN_CHANGED_DIRECTION")
    return {
        "score_rows": rows,
        "exact_endpoint_present": int(endpoint_retained.sum()),
        "exact_endpoint_absent": rows - int(endpoint_retained.sum()),
        "contiguous_hour_price_moves": continuous,
        "exact_endpoint_but_unobserved_hour_increment": int(np.count_nonzero(endpoint_retained & ~complete)),
        "future_h1_known_active_direction": side_rows,
        "future_h1_active_UP": int(np.count_nonzero(score & future_side & h1_up)),
        "future_h1_active_DOWN": int(np.count_nonzero(score & future_side & ~h1_up)),
        "future_h1_QUIET": int(np.count_nonzero(score & a["state_activity_known"] & ~future_active)),
        "future_h1_active_direction_UNKNOWN": int(np.count_nonzero(score & future_active & ~future_side)),
        "future_h1_activity_UNKNOWN": int(np.count_nonzero(score & ~a["state_activity_known"])),
        "future_known_active_h1_with_contiguous_hour": supported,
        "future_known_active_h1_without_contiguous_hour": side_rows - supported,
        "future_h1_side_by_summed_contiguous_m5_move_sign": table,
        "contiguous_move_zero": zeros,
        "opposite_fraction_excluding_exact_zero_signed_sum": _fraction(opposite, agreement + opposite),
        "first_confirmed_turn_to_hour_by_current_and_final_h1_side": turns,
    }


def _side_counts(mask, up):
    total = int(mask.sum())
    count = int(np.count_nonzero(mask & up))
    return {"known_active_h1": total, "h1_up": count, "h1_down": total - count,
            "h1_up_rate": _fraction(count, total)}


def _context_counts(a, score, week):
    known_active = a["current_activity_known"] & a["current_activity"] & a["current_direction_known"]
    known_active_future = a["state_activity_known"] & a["state_activity"] & a["state_direction_known"]
    h1, m5 = known_active[:, 0], known_active[:, 1]
    current_h1_up, current_m5_up = a["current_up"][:, 0], a["current_up"][:, 1]
    future_up = a["state_up"]
    result = {}
    for h1_side, chosen in (("UP", current_h1_up), ("DOWN", ~current_h1_up)):
        current = score & h1 & chosen
        eligible = current & known_active_future
        up_state = eligible & m5 & current_m5_up
        down_state = eligible & m5 & ~current_m5_up
        contrasts = {"M5_UP_higher_H1_UP_rate": 0, "M5_DOWN_higher_H1_UP_rate": 0, "exact_tie": 0}
        comparable = 0
        for block in np.unique(week[score]):
            ix = week == block
            n_up, n_down = int(np.count_nonzero(ix & up_state)), int(np.count_nonzero(ix & down_state))
            if not (n_up and n_down):
                continue
            hit_up = int(np.count_nonzero(ix & up_state & future_up))
            hit_down = int(np.count_nonzero(ix & down_state & future_up))
            product_up, product_down = hit_up * n_down, hit_down * n_up
            label = ("M5_UP_higher_H1_UP_rate" if product_up > product_down else
                     "M5_DOWN_higher_H1_UP_rate" if product_up < product_down else "exact_tie")
            comparable += 1
            contrasts[label] += 1
        up_counts = _side_counts(up_state, future_up)
        down_counts = _side_counts(down_state, future_up)
        coverage = up_counts["known_active_h1"] + down_counts["known_active_h1"]
        total = int(eligible.sum())
        result[h1_side] = {
            "current_known_active_h1": int(current.sum()),
            "also_future_known_active_h1": total,
            "also_current_M5_known_active_side": coverage,
            "current_M5_known_active_side_coverage": _fraction(coverage, total),
            "current_M5_QUIET": int(np.count_nonzero(eligible & a["current_activity_known"][:, 1]
                                                    & ~a["current_activity"][:, 1])),
            "current_M5_activity_UNKNOWN": int(np.count_nonzero(eligible & ~a["current_activity_known"][:, 1])),
            "current_M5_active_side_UNKNOWN": int(np.count_nonzero(eligible & a["current_activity_known"][:, 1]
                                                                  & a["current_activity"][:, 1]
                                                                  & ~a["current_direction_known"][:, 1])),
            "conditional_current_M5_UP": up_counts,
            "conditional_current_M5_DOWN": down_counts,
            "H1_UP_rate_difference_M5_UP_minus_DOWN": (
                up_counts["h1_up_rate"] - down_counts["h1_up_rate"]
                if up_counts["h1_up_rate"] is not None and down_counts["h1_up_rate"] is not None else None),
            "weeks_with_both_M5_sides": comparable,
            "paired_week_outcomes": contrasts,
        }
        cohort = result[h1_side]
        _require(sum(contrasts.values()) == comparable and coverage + cohort["current_M5_QUIET"]
                 + cohort["current_M5_activity_UNKNOWN"] + cohort["current_M5_active_side_UNKNOWN"] == total,
                 "EXHAUSTIVE_CONTEXT_TABLE")
    return result


def measure(refs, cert):
    """Read only the bound TRAIN target archive. Return aggregate scientific evidence."""
    a, target, cert = _load(refs, cert)
    _validate(a, cert)
    issue = a["issue_ns"]
    week = (issue - 4 * previous.DAY_NS) // (7 * previous.DAY_NS)
    years = {}
    for year in previous.YEARS:
        _, take, split = previous.split_rows(issue, year)
        score = np.zeros(len(issue), dtype=bool)
        score[take] = True
        years[str(year)] = {
            "clock": split,
            "utc_calendar_weeks": len(np.unique(week[score])),
            "target": _target_counts(a, score),
            "causal_M5_within_current_H1": _context_counts(a, score, week),
        }
    return {
        "status": "MEASURED_AUTHENTIC_FROZEN_H1_TRAIN_TARGET_POSTMORTEM",
        "target_archive": target,
        "n_source_rows": len(issue),
        "rows_with_labels_after_close_2025": 0,
        "test_data_used": False,
        "model_fits": 0,
        "model_forwards": 0,
        "feature_payloads_opened": 0,
        "minutes": data.HORIZON_MINUTES,
        "move_definition": "sum of twelve exact adjacent canonical M5 close changes, only if all twelve are known",
        "context_hypothesis": "future known-active H1 UP rate varies between issue-time known-active M5 sides within fixed issue-time known-active H1 side",
        "context_decision_scope": "descriptive grouped target frequencies; no fitted scores or model/threshold selection",
        "years": years,
    }


def target_postmortem(refs, cert, parent):
    """Check the exact completed H1 parent scoring cohorts without rerunning a fit."""
    _require(cert["target_arrays"] == refs["direction_path_target_arrays"]
             and parent["test_data_used"] is False
             and parent["data_evidence"]["issue_ns_sha256"] == cert["issue_ns_sha256"]
             and parent["data_evidence"]["source_rows_sha256"] == cert["source_rows_sha256"]
             and parent["data_evidence"]["timeframe"] == "H1"
             and parent["data_evidence"]["lead_minutes"] == data.HORIZON_MINUTES, "EXACT_PARENT_TARGET")
    result = measure(refs, cert)
    for year, review in result["years"].items():
        original = parent["folds"][year]
        cohort = review["target"]
        actual = {
            "rows": cohort["score_rows"],
            "UP": cohort["future_h1_active_UP"],
            "DOWN": cohort["future_h1_active_DOWN"],
            "QUIET": cohort["future_h1_QUIET"],
            "active_side_UNKNOWN": cohort["future_h1_active_direction_UNKNOWN"],
            "activity_UNKNOWN": cohort["future_h1_activity_UNKNOWN"],
        }
        _require(review["clock"] == original["clock"]
                 and cohort["score_rows"] == original["score_rows"]
                 and all(original["support"][key] == count for key, count in actual.items())
                 and original["support"]["UP"] + original["support"]["DOWN"]
                     == cohort["future_h1_known_active_direction"], "MATCHED_SCORE_POPULATION:" + year)
    return result


def frozen_loss_postmortem(result):
    """Decompose the frozen H1 scores without touching inputs, weights or predictions."""
    from math import fsum, isclose

    def require(condition, reason):
        if not condition:
            raise ValueError("H1_FROZEN_LOSS_POSTMORTEM_" + reason)

    columns = result["data_evidence"]["feature_columns"]
    require(len(columns) == len(set(columns)) == result["data_evidence"]["feature_width"],
            "EXACT_FEATURE_AXIS")
    features = set(columns)
    aliases = [name for name in columns if name.startswith("ctx_cont:")
               and "signal:ctx_cont." + name.split(":", 1)[1] in features]
    folds = {}
    for year, fold in result["folds"].items():
        support = fold["support"]
        side_known = support["UP"] + support["DOWN"]
        joint_known = side_known + support["QUIET"]
        activity_known = joint_known + support["active_side_UNKNOWN"]
        require(side_known > 0 and activity_known + support["activity_UNKNOWN"] == fold["score_rows"],
                "DECLARED_SUPPORT")
        arms = {}
        for name, arm in fold["arms"].items():
            activity, side, joint = (arm[key] for key in ("activity", "side", "joint"))
            require((activity["known"], side["known"], joint["known"]) ==
                    (activity_known, side_known, joint_known) and side["positive"] == support["UP"],
                    "MATCHED_SUPPORT")
            activity_on_resolved = joint["NLL_sum"] - side["NLL_sum"]
            require(0 <= activity_on_resolved
                    and (activity_on_resolved <= activity["NLL_sum"]
                         or isclose(activity_on_resolved, activity["NLL_sum"]))
                    and isclose(joint["NLL_sum"], joint["NLL"] * joint_known)
                    and isclose(side["Brier_sum"], side["Brier"] * side_known), "PROPER_SCORE_CHAIN")
            weeks = [block["arms"][name]["side"] for block in fold["blocks"]]
            require(sum(w["known"] for w in weeks) == side_known
                    and sum(w["positive"] for w in weeks) == side["positive"]
                    and isclose(fsum(w["Brier_sum"] for w in weeks), side["Brier_sum"]), "WEEK_PARTITION")
            week_squared_bias = fsum(w["known"] * (w["mean_probability"] - w["positive_fraction"]) ** 2
                                     for w in weeks if w["known"]) / side_known
            arms[name] = {
                "joint_NLL": joint["NLL"],
                "activity_joint_NLL_component": activity_on_resolved / joint_known,
                "side_joint_NLL_component": side["NLL_sum"] / joint_known,
                "side_Brier": side["Brier"],
                "side_weekly_constant_shift_Brier_floor": side["Brier"] - week_squared_bias,
                "activity_mean_probability": activity["mean_probability"],
                "activity_actual_fraction": activity["positive_fraction"],
                "side_mean_probability": side["mean_probability"],
                "side_actual_fraction": side["positive_fraction"],
            }
        folds[year] = {"joint_known": joint_known, "side_known": side_known, "arms": arms,
                       "fit": {h: {k: fold["fit"][h][k] for k in ("converged", "n_iter")}
                               for h in ("activity", "side")}}
    return {"folds": folds, "same_clock_context_alias_columns": aliases,
            "weekly_floor_scope": "Unconstrained outcome-aware additive probability shift within each UTC week. Diagnostic lower bound only."}


def run(binding, phase):
    cap = require_capped_cpu_audit_execution()
    cap["lock"] = require_capped_lock_ancestry()
    plan, policy, cert, parent = check_plan(binding, phase == "preflight")
    if phase == "preflight":
        return {"status": "PREFLIGHT_PASS_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap,
                                              "observed_utc": host.stamp()})
    begin = time.monotonic()

    def deadline(_sig, _frame):
        raise TimeoutError("H1_DIRECTION_POSTMORTEM_DEADLINE")

    old = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(plan["bounds"]["deadline_seconds"])
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}
    try:
        loss = frozen_loss_postmortem(parent)
        payload_ref = plan["target_inputs"]["direction_path_target_arrays"]
        payload_reads = previous._payload_guard({"target": payload_ref})
        truth = target_postmortem(plan["target_inputs"], cert, parent)
        need(payload_reads.get(payload_ref["path"], 0) > 0 and host.file_ref(Path(payload_ref["path"])) == payload_ref,
             "TARGET_PAYLOAD_BOOKEND")
        host.head_clear(plan["source_commit"])
        need(plan == scope() and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding,
             "SOURCE_POLICY_BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "frozen_loss": loss, "target_and_setup": truth,
            "elapsed_seconds": time.monotonic() - begin, "fit_calls": 0, "model_forwards": 0,
            "TEST_rows": 0, "source_unchanged": True, "payload_reads": payload_reads,
        })
        terminal.update(status="COMPLETE", result=result, exit_code=0, source_unchanged=True)
    except BaseException as error:
        terminal.update(status="FAILED_CONSUMED", exit_code=1, error_type=type(error).__name__,
                        error=str(error), source_unchanged=None)
        host.publish(ROOT / "TERMINAL.json", terminal)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--refs-sha256")
    args = parser.parse_args()
    binding = {"path": str(PLAN), "sha256": args.plan_sha256}
    if args.phase in ("SOURCE", "FINAL"):
        require_capped_cpu_audit_execution()
        require_capped_lock_ancestry()
        path = ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")
        refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
        need(refs["label"] == args.phase and refs["plan"] == binding, "ARCHIVE_EXACT_REQUEST")
        output = archive_phase(args.phase, binding, refs["refs"])
    else:
        output = run(binding, args.phase)
    print(json.dumps(output, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
