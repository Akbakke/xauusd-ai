"""One-use frozen M15 SIDE × QUIET control on the shared mature development rows."""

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
from gx1.audit import native_m5_frozen_side_issue_predict_v1 as predictor
from gx1.audit import native_m5_prospective_side_score_v1 as held_side
from gx1.audit import native_m5_m15_quiet_affine_v1 as calibration
from gx1.audit import native_m5_m15_quiet_full_lead_run_v1 as quiet
from gx1.audit import native_m5_m15_joint_composition_v1 as joint
from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot
from gx1.contracts import market_state_native_m5_targets_v1 as target
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


h, readout, authority, shared = quiet.h, quiet.readout, quiet.authority, quiet.shared
feature = side.feature
NAME = "M5_M15_FROZEN_JOINT_COMPOSITION_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
FREEZE = ROOT / "FROZEN_LOGIT_IDENTITIES.json"
AFFINE_NAME = quiet.NATIVE_AFFINE.boot.name
AFFINE = side._refs(
    AFFINE_NAME,
    "bc0a7ff0906f192071d7979fb61c5073b77b3a4e8d2026e0c6efe127f5acbc43",
    "26afbc9e23a772f723ed7901f34d30382263cf8a0f80bd37a64e12ea13115540",
    "eee867a06ae23d7d73ee2272c170592b1b5eb4fd84b527fcf633156e2dc05650",
    "b8321f92e4f36fd1a38491316c0526fa1c09f7a33a38842cc576b0585f961605",
)
AFFINE_FIT = side._ref(AFFINE_NAME + "/FROZEN_FIT.json",
                      "51bfc38b84f2a0578126ebe615f843b1def38c6ebfc786289e9c430c17f3186d")
BOOT = side._ref(AFFINE_NAME + "_PHYSICAL_REBOOT/POSTBOOT_PROOF.json",
                 "190d7e3ed58521b980603465167b52d07fc6f35a9940ead7be4092be25d2c562")
IDLE = authority.BootContext(NAME, AFFINE["terminal"], BOOT, KEY)
AXIS = ("issue_ns", "source_rows")
OUTCOME = ("state_activity", "state_activity_known", "state_up", "state_direction_known")
M15 = quiet.M15
NATIVE_LEAD = target.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES[M15]
DEADLINE = 420
SOURCES = (
    "gx1/audit/native_m5_m15_joint_composition_run_v1.py",
    "gx1/audit/native_m5_m15_joint_composition_v1.py",
    "gx1/audit/native_m5_frozen_side_issue_bindings_v1.py",
    "gx1/audit/native_m5_frozen_side_issue_predict_v1.py",
    "gx1/audit/native_m5_prospective_side_score_v1.py",
    "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    "gx1/audit/native_m5_five_tf_genuine_features_v1.py",
    "gx1/audit/native_m5_five_tf_history_order_v1.py",
    "gx1/audit/build_native_m5_ta_feature_cache_v1.py",
    "gx1/audit/native_m5_m15_quiet_affine_v1.py",
    "gx1/audit/native_m5_h4_probability_calibration_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_v1.py",
    "gx1/audit/native_m5_five_tf_probability_model_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_m15_joint_composition_v1.py",
)


def need(ok, detail):
    if not ok:
        raise ValueError("M15_FROZEN_JOINT_COMPOSITION_" + detail)


def frozen_metadata():
    fitted = side.load_frozen_components()
    side_plan = h.read(side.ORDERED["plan"])
    side_result = h.read(side.ORDERED["result"])
    affine_plan, affine_result, affine_manifest = side._completed(AFFINE_NAME, AFFINE, AFFINE_FIT)
    affine = h.read(AFFINE_FIT)
    need(affine_result["freeze"] == AFFINE_FIT and affine["plan"] == AFFINE["plan"]
         and affine["changed_lead_minutes"] == 15 and affine["test_data_used"] is False
         and affine_result["fit_calls"] == affine_result["later_fit_calls"] == 0
         and affine_result["calibration_arm_fit_calls"] == 2
         and affine_plan["native_freeze"] == affine["original_freeze"], "EXACT_AFFINE_FROZEN_FIT")
    base_fit = h.read(affine_plan["frozen_native_readout"])
    base_plan = h.read(affine_plan["original_readout_plan"])
    need(readout.validate_frozen(base_fit, affine_plan["original_readout_plan"], base_plan["inputs"]),
         "EXACT_ORIGINAL_QUIET_FROZEN_BASE")
    base_cell = base_fit["fits"][readout.LAST]
    quiet_freeze = h.read(affine_plan["native_freeze"])
    need(quiet_freeze["axis"] == base_cell["reference"]["fit_axis"]
         and quiet_freeze["test_data_used"] is False and quiet_freeze["changed_lead_minutes"] == 15
         and quiet_freeze["original_freeze"] == affine_plan["frozen_native_readout"], "EXACT_SHORT_QUIET_PARENT")
    quiet_cell = quiet.changed_cell(base_cell, quiet_freeze["fit"])
    calibration._frozen(affine["fit"], quiet_cell["reference"])

    capture = side_plan["capture"]
    later_inputs = affine_plan["inputs"]
    target_report = h.read(later_inputs["later_result"])
    target_final = later_inputs["later_FINAL"]
    target_proof = h.read(target_final)
    target_manifest = h.read(target_proof["manifest"])
    report_terminal = h.read(later_inputs["later_terminal"])
    target_ref = later_inputs["later_target"]
    expected = {key: capture["cohorts"]["LATER"][key]
                for key in ("rows", "issue_ns_sha256", "source_rows_sha256")}
    need(capture == later_inputs["capture"] and expected["rows"] == quiet.baseline.LATER_ROWS
         and target_report["capture_axis"] == expected and target_report["target_archive"]["arrays"] == target_ref
         and target_report["target_contract"] == target.direction_path_target_contract()
         and target_report["coverage"]["exact_native_query_parity"] is True
         and target_report["coverage"]["exclusive_month_cutoffs"] is True
         and target_report["test_data_used"] is report_terminal["test_data_used"] is False
         and report_terminal["status"] == "COMPLETE" and report_terminal["result"] == later_inputs["later_result"]
         and report_terminal["plan"] == target_report["plan"] == target_proof["plan"] == target_manifest["plan"]
         and sum(all(member[k] == v for k, v in target_ref.items()) for member in target_manifest["members"]) == 1
         and target.DIRECTION_PATH_STATE_HORIZONS[NATIVE_LEAD] == 15, "EXACT_CAPTURE_AND_NATIVE_TARGETS")

    bound = side_plan["bound"]
    warm_later = h.read(bound["later_result"])
    warm = h.read(bound["warm_result"])
    geometry = warm_later["feature_geometry"]
    _, _, layout = feature.features.validate_feature_metadata(bound["train_inputs"])
    need(geometry["feature_columns"] == layout["names"] == list(fitted["feature_columns"])
         and geometry["feature_snapshot"] == bound["train_inputs"]["feature_snapshot"]
         and geometry["feature_archive"] == bound["train_inputs"]["feature_archive"]
         and all(fitted["binding"]["warm"]["frozen_fold"].get(k) == v
                 for k, v in warm_later["frozen_feature_fit"].items()), "EXACT_WARM_FEATURE_GEOMETRY")
    return {
        "side_components": fitted, "side_result": side_result, "quiet_cell": quiet_cell,
        "affine": affine, "affine_result": affine_result, "affine_manifest": affine_manifest,
        "capture": capture, "target_report": target_report, "target_final": target_final,
        "target_ref": target_ref, "warm": warm, "geometry": geometry, "layout": layout,
        "ordered": capture["representations"]["LATER"]["ordered"]["file"],
    }


def plan_document(info):
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qref = h.file_ref(QUALIFICATION)
    evidence = h.read(qref, QUALIFICATION)
    need(evidence["source_commit"] == commit and evidence["cases_passed"] > 0
         and evidence["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and evidence["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    boot = h.read(BOOT)
    return {
        "name": NAME, "source_commit": commit, "qualification": qref,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "side_binding_sha256": canonical_json_sha256(info["side_components"]["binding"]),
        "side_final": side.ORDERED["final"], "affine": AFFINE, "affine_freeze": AFFINE_FIT,
        "target_final": info["target_final"], "collector": boot["observation"]["source"],
        "read_only_payloads": [info["geometry"]["feature_archive"], info["ordered"], info["target_ref"]],
        "execution": {"class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": DEADLINE},
        "scope": "Exact mature M15 +15 January-May 2026 reused DEV. Cross the frozen ordered and "
                 "persistence conditional heads with the original activity forecast, affine own-state "
                 "QUIET and affine structural QUIET. Preserve the original prior as a fixed reference. "
                 "Certify prediction identities before decoding future outcomes. No fit, threshold "
                 "or selection. Verify raw SIDE and affine QUIET reports and the joint NLL identity.",
    }


def policy_binding(binding, active):
    policy_ref = h.file_ref(h.POLICY)
    policy = h.read(policy_ref)
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    gate = policy[KEY]
    old = policy[quiet.NATIVE_AFFINE.key]
    need(all(policy[k] is False for k in h.FLAGS) and inner["TEST_authorized"] is False
         and old["status"] == "COMPLETE_CONSUMED" and work["latest_terminal"] == old["terminal"] == AFFINE["terminal"]
         and old["result"] == AFFINE["result"] and old["freeze"] == AFFINE_FIT
         and gate["status"] == ("ADMITTED_ONE_USE" if active else "PREPARED")
         and gate["plan"] == binding and gate["execution_authorized"] is active
         and gate["remaining_invocations"] == int(active)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"]
         is gate["selection_authorized"] is False, "EXACT_ONE_USE_NO_FIT_SCOPE")
    for status in (work, inner):
        need(status["prepared_plan"] == (None if active else binding)
             and status["active_plan"] == (binding if active else None)
             and status["active_stage"] == (KEY if active else None), "CURRENT_STAGE")
    return policy_ref, gate


def warm_projection(info, current):
    geometry = info["geometry"]
    layout = info["layout"]
    provider = load_snapshot(geometry["feature_snapshot"])
    start, stop = np.searchsorted(provider.issue_ns, (readout.later.LOWER_NS, readout.later.UPPER_NS))
    issue = provider.issue_ns[start:stop]
    rows = provider.source_row[start:stop]
    digest = feature.links.data._digest
    _, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(len(issue) == geometry["rows"] == readout.later.CANDIDATE_ROWS
         and geometry["issue_ns_sha256"] == digest(issue)
         and geometry["source_rows_sha256"] == digest(rows)
         and np.array_equal(issue[mature], current["issue_ns"])
         and np.array_equal(rows[mature], current["source_rows"]), "EXACT_FULL_WARM_AND_MATURE_AXES")
    matrix = feature.features._project(provider, layout, issue, rows)
    del provider
    residual, vintage = feature.frozen_later_residual(matrix, geometry, info["warm"])
    need(all(info["side_components"]["binding"]["warm"]["frozen_fold"][key] == value
             for key, value in vintage.items()), "EXACT_WARM_VINTAGE")
    return residual[mature]


def forecast(info, current):
    issue, rows = (current[key] for key in AXIS)
    expect = info["target_report"]["capture_axis"]
    digest = feature.links.data._digest
    month, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(len(issue) == expect["rows"] and mature.all()
         and all(digest(current[key]) == expect[key + "_sha256"] for key in AXIS),
         "EXACT_COMMON_MATURE_CAPTURE")
    warm = warm_projection(info, current)
    positions = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(info["capture"], "LATER", current, positions)
    ordered = side.readout.paired._correction(latent, positions, info["side_components"]["ordered_fit"])
    axis = {key: current[key] for key in AXIS}
    issued = predictor.from_frozen_residuals(current, warm, ordered, warm_axis=axis, native_axis=axis,
                                              tables=info["side_components"]["tables"])
    m15 = issued["forecasts"]["M15"]
    side_logits = {"ordered": m15["candidate"]["conditional_up_logit"],
                   **{arm: m15[arm]["conditional_up_logit"] for arm in ("persistence", "prior")}}
    cell = info["quiet_cell"]
    eta = quiet.baseline.residual(latent, positions, cell)
    del latent
    reference = cell["reference"]
    quiet_state = np.asarray(reference["quiet"]["by_state"]["logit"], dtype=np.float64)[M15]
    own_quiet = quiet_state[issued["state_codes"][:, M15], NATIVE_LEAD]
    calibrated = calibration._frozen(info["affine"]["fit"], reference)
    a = calibration.affine
    activity_logits = {
        "persisted": m15["persistence"]["activity_logit"],
        "affine_own": -a._adjust(own_quiet, calibrated[calibration.STATE])[a.AFFINE],
        "affine_native": -a._adjust(own_quiet + eta, calibrated[calibration.ARM])[a.AFFINE],
        "prior": m15["prior"]["activity_logit"],
    }
    return issued, activity_logits, side_logits, month


def target_labels(info, headers, current):
    arrays = readout.frozen_io.load_arrays(info["target_ref"], headers, (*OUTCOME, "endpoint_source_rows"))
    query = np.asarray(target.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES, dtype=np.intp)
    indices = np.arange(len(side.TIMEFRAMES), dtype=np.intp)
    endpoints = arrays.pop("endpoint_source_rows")[:, query]
    labels = {key: np.ascontiguousarray(arrays[key][:, indices, query]) for key in OUTCOME}
    need(not np.any(labels["state_activity_known"] & (endpoints <= current["source_rows"][:, None])),
         "EXACT_NATIVE_FUTURE_ENDPOINT_SUPPORT")
    return {**{key: current[key] for key in AXIS}, **labels}


def measure(plan, binding, claim, guard, info):
    headers = info["target_report"]["target_archive"]["array_headers"]
    current = readout.frozen_io.load_arrays(info["target_ref"], headers, (*AXIS, *readout.reference.CURRENT_KEYS))
    issued, activity, direction, month = forecast(info, current)
    before_outcomes = dict(guard["open_counts"])
    need(set(before_outcomes) == guard["allowed"] and guard["denied"] == 0
         and DIRECTION_IO["denied_attempts"] == 0, "EXACT_PREDICTION_INPUTS")
    digest = feature.links.data._digest

    def identities():
        return {"axis": {key: digest(current[key]) for key in AXIS},
                "activity": {key: digest(value) for key, value in activity.items()},
                "conditional_side": {key: digest(value) for key, value in direction.items()},
                "original_five_tf": {
                    tf: {arm: {key: digest(row[key]) if row[key] is not None else None
                               for key in ("activity_logit", "conditional_up_logit")}
                         for arm, row in arms.items()} for tf, arms in issued["forecasts"].items()
                }}

    doc = {"plan": binding, "claim": claim, "rows": len(month), **identities(),
           "affine_freeze": AFFINE_FIT, "side_binding_sha256": plan["side_binding_sha256"],
           "future_members_decoded_before_freeze": 0, "test_data_used": False}
    freeze = h.publish(FREEZE, doc)
    need(h.read(freeze, FREEZE) == doc, "FROZEN_LOGIT_IDENTITIES_READBACK")
    labels = target_labels(info, headers, current)
    baseline = held_side.score_issued(issued, labels, observation_cutoff_ns=int(readout.later.UPPER_NS))
    archived = info["side_result"]["later"]["targets"]
    for tf, report in baseline["targets"].items():
        expected = archived[tf]["pooled"]
        need(report["support"] == expected["support"] and all(
            report["arms"][arm] == expected["arms"]["ordered" if arm == "candidate" else arm]
            for arm in predictor.ARMS), "EXACT_REAL_FIVE_TF_ARCHIVE_REPLAY:" + tf)
    scores = joint.score(activity, direction, {key: labels[key][:, M15] for key in OUTCOME},
                         expected_side=archived["M15"], expected_affine=info["affine_result"]["later"], months=month)
    need(identities() == {key: doc[key] for key in ("axis", "activity", "conditional_side", "original_five_tf")}
         and h.file_ref(FREEZE) == freeze, "EXACT_FROZEN_BEFORE_OUTCOMES")
    return {"frozen_logit_identities": freeze, "opens_before_outcomes": before_outcomes, "scores": scores,
            "exact_original_pooled_five_tf_score_replay": True}


def operation(binding, plan, info, cap, active):
    guard = readout.capture.payload_guard()
    policy, gate = policy_binding(binding, active)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    shared.archive_verified(AFFINE["final"], AFFINE["plan"], "FINAL", name=AFFINE_NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_NO_PAYLOAD")
    if not active:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, report, queued = authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        return h.publish(PREFLIGHT, {"status": readout.late_targets.PASS, "plan": binding,
                                    "boot": boot, "observation": report, "execution": cap,
                                    "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle(plan, binding, h.read(gate["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_FROZEN_JOINT_COMPOSITION_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        payloads = plan["read_only_payloads"]
        guard["allowed"] = {item["path"] for item in payloads}
        value = measure(plan, binding, claim, guard, info)
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in (*payloads, *plan["sources"]))
             and h.file_ref(h.POLICY) == policy and h.file_ref(PLAN) == binding
             and h.current_live_boot() == boot, "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, **value, "fit_calls": 0,
            "native_forwards": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, plan, label):
    if label == "SOURCE":
        refs = [binding, plan["qualification"], *plan["sources"], AFFINE["terminal"], AFFINE["final"], AFFINE_FIT,
                plan["side_final"], plan["target_final"]]
    else:
        term = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(term)
        claim = h.read(end["claim"])
        policy, lane = policy_binding(binding, True)
        need(end["plan"] == binding and claim["policy"] == policy and end["test_data_used"] is False,
             "EXACT_FINAL_POLICY")
        refs = [binding, term, end["claim"], policy, lane["SOURCE_backup"], lane["preflight"], h.file_ref(RUN_LOG)]
        if FREEZE.is_file():
            refs.append(h.file_ref(FREEZE))
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(refs) == len(members), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, label, binding, members, shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    info = frozen_metadata()
    plan = plan_document(info)
    if args.phase == "plan":
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        if args.phase.isupper():
            result = archive_phase(binding, plan, args.phase)
        else:
            result = operation(binding, plan, info, cap, args.phase == "run")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
