"""One matched causal reference for archived full-day first-turn and QUIET forecasts."""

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

from gx1.audit import native_m5_frozen_sequence_readout_run_v1 as readout
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as baseline
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as axis
from gx1.audit import native_m5_h1_linear_host_v1 as authority
from gx1.audit import native_m5_h1_m5_context_v1 as shared
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference
from gx1.audit import native_m5_turn_quiet_score_v1 as scorer
from gx1.contracts import market_state_native_m5_targets_v1 as target

host = authority.host
BOOT = authority.TURN_QUIET_REFERENCE_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = "PREFLIGHT_PASS_NO_PAYLOAD_NO_REFERENCE_FIT"
TRAIN = "M5_DIRECTION_FULL_DAY_DATA_20261210_001"
JUNE = "M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002"
REVIEW = "M5_PRICE_FACT_AUX0_CONTROL_REVIEW_20261213_001.json"
H4 = authority.H4_STATE_LEVEL_BOOT
LOGITS = ("direction_path_activity_logit", "direction_path_first_turn_hazard_logit")
AXES = ("issue_ns", "source_rows")
FIT_KEYS = reference.FIT_KEYS
JUNE_KEYS = (*FIT_KEYS, "first_event_id")
SOURCE_PATHS = (
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_v1.py",
    "gx1/audit/native_m5_turn_quiet_score_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_data_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_campaign_v1.py",
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/market_state_ta_integrated_objective_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_turn_quiet_reference_v1.py",
    "tests/test_native_m5_turn_quiet_score_v1.py",
)


def need(ok, why):
    if not ok:
        raise ValueError("TURN_QUIET_REFERENCE_" + why)


def ref(leaf, sha):
    return {"path": str(host.EVIDENCE / leaf), "sha256": sha}


PARENT_TERMINAL = ref(H4.name + "/TERMINAL.json",
                      "bc7d729aa484033be4354c9f4f72d96d4c263a497a6acf8437f9a85fe69aab65")
PARENT_FINAL = ref(H4.name + "_FINAL.receipt.json",
                   "409beb694874eedaa83c07e5a1cd63dd965689604983cf94ba55586550c06ee2")
PARENT_BOOT = ref(H4.name + "_PHYSICAL_REBOOT/POSTBOOT_PROOF.json",
                  "40e32e3379ab38ce3aad3bd44fdf484044f54bd1dca21beb9c21a518f59594a9")
PARENT_SCOPE = ref(H4.name + "_HOST_SCOPE.json",
                   "1b642123b5ac6a4e386aac7f203040adacad5144c0e33291294d266617d50c8c")
BLOCKED = ref("M5_FULL_DAY_TURN_QUIET_REFERENCE_20261214_001_PHYSICAL_REBOOT/BLOCKED_20261214T093318018947Z.json",
              "b3e3cfd6dc2cc3564b41c36686c2c6d6a6236ca54e1746bf75cb2b067084bead")


def read_parent(name, term, final):
    end = host.read(term, host.EVIDENCE / name / "TERMINAL.json")
    output = host.read(end["result"], host.EVIDENCE / name / "RESULT.json")
    proof = host.read(final, host.EVIDENCE / (name + "_FINAL_RECEIPT.json"))
    manifest_ref = ref(name + "_FINAL_MANIFEST.json", proof["manifest_sha256"])
    manifest = host.read(manifest_ref)
    backup = host.read(proof["plan"], host.EVIDENCE / (name + "_BACKUP_PLAN.json"))
    members = {f["path"]: {"path": f["path"], "sha256": f["sha256"]} for f in manifest["files"]}
    need(end["status"] == "COMPLETE" and end["exit_code"] == 0
         and end["test_data_used"] is output["test_data_used"] is False
         and end["source_unchanged"] is output["source_unchanged"] is True
         and end["claim"] == output["claim"] and end["plan"] == output["plan"] == backup["execution_plan"]
         and proof["plan"] == manifest["plan"]
         and proof["run_id"] == manifest["run_id"] == name and proof["label"] == manifest["label"] == "FINAL"
         and proof["independent_member_readback"] is True
         and proof["members_verified"] == len(manifest["files"]) == len(members)
         and members[term["path"]] == term and members[end["result"]["path"]] == end["result"],
         "EXACT_COMPLETED_ARCHIVE:" + name)
    return output, members, [term, end["result"], final, manifest_ref, proof["plan"], end["plan"]]


def prepare():
    train, train_members, train_meta = read_parent(
        TRAIN, ref(TRAIN + "/TERMINAL.json", "89e45f75b265d3cb04d94080bf84bc3a44c02b70146bab385e6a2dd50363b54b"),
        ref(TRAIN + "_FINAL_RECEIPT.json", "e3a4754feff68912ecf263b320df1abe55109963e215f4f019cb935f5dbf689d"))
    later, later_members, later_meta = read_parent(
        JUNE, ref(JUNE + "/TERMINAL.json", "1f8cee2ec2479689aa7afdf460d3faddb3235838cdc083d78949201d363fab42"),
        ref(JUNE + "_FINAL_RECEIPT.json", "325cf54a7cf029b756778d562a3cc929e9181ad480196658f0100b1b9a3c71a5"))
    tr = train["outputs"]
    train_cert = host.read(tr["direction_path_target_certificate"])
    june_cert = host.read(later["target_certificate"])
    prior = host.read(tr["direction_path_fit_statistics"])
    pred = later["prediction"]
    train_npz = tr["direction_path_target_arrays"]
    june_npz = later["target_arrays"]
    review = ref(REVIEW, "d57fe62507bf957986689e4f4f6d6b1b21a646b972c7532e7cf453b0acc74a1b")
    producer = host.read(PARENT_TERMINAL)
    collector = host.read(PARENT_SCOPE)["collector"]
    blocked = host.read(BLOCKED)
    need(blocked["boot"]["physical_windows_boot_id"] == host.read(PARENT_BOOT)["after"]["physical_windows_boot_id"]
         and blocked["observation"]["source"] == collector
         and {x["name"] for x in blocked["blockers"]} == {entry[1] for entry in authority.QUEUED_WINDOWS_MAINTENANCE}
         and all(x["where"] == "windows_scheduled_task" for x in blocked["blockers"]),
         "EXACT_UNCLAIMED_IDLE_BLOCKER")
    need(host.file_ref(host.typed(collector)) == collector, "PINNED_READINESS_COLLECTOR")
    need(producer["status"] == "COMPLETE" and producer["exit_code"] == 0
         and producer["source_unchanged"] is True and producer["test_data_used"] is False,
         "EXACT_H4_PARENT")
    for members, items in (
        (train_members, (tr["direction_path_target_certificate"], tr["direction_path_fit_statistics"], train_npz)),
        (later_members, (later["target_certificate"], later["score"], june_npz, pred["arrays"])),
    ):
        need(all(members[item["path"]] == item for item in items), "EXACT_ARCHIVE_MEMBERS")
    need(train["training_performed"] is later["training_performed"] is False
         and later["June_is_reused_development"] is True and later["rows"] == june_cert["rows"] == 6024
         and train_cert["rows"] == prior["rows"] == axis.ROWS
         and train_cert["lower_ns"] == axis.FIT_START_NS
         and train_cert["fit_cutoff_ns"] == prior["fit_cutoff_ns"] == axis.FIT_END_NS
         and axis.FIT_END_NS < june_cert["lower_ns"] < june_cert["observation_cutoff_ns"] == axis.SOURCE_END_NS
         and train_cert["TEST_rows"] == june_cert["TEST_rows"] == prior["TEST_rows"] == 0
         and train_cert["M1_used"] is False and june_cert["FSM_restart_at_June"] is False
         and train_cert["source_manifest"] == june_cert["source_manifest"]
         and train_cert["target_contract"] == june_cert["direction_path_target_contract"] == target.direction_path_target_contract()
         and train_npz == train_cert["target_arrays"] and june_npz == june_cert["target_arrays"],
         "SAME_CAUSAL_TARGET_SOURCE_AND_PRETEST_CUTOFF")
    for key in AXES:
        need(train_cert["array_headers"][key]["sha256"] == prior[key + "_sha256"]
             and june_cert["array_headers"][key] == pred["array_headers"][key], "BOUND_ISSUE_AND_SOURCE_AXES")
    bindings = {"payloads": {"TRAIN": train_npz, "JUNE_targets": june_npz, "JUNE_prediction": pred["arrays"]},
                "metadata": [*train_meta, *later_meta, tr["direction_path_target_certificate"],
                             tr["direction_path_fit_statistics"], later["target_certificate"], later["score"],
                             PARENT_TERMINAL, PARENT_FINAL, PARENT_SCOPE, BLOCKED, collector],
                "archived_score_check": review, "collector": collector}
    return bindings, train_cert, june_cert, prior, pred["array_headers"], review


def scope_document():
    bindings = prepare()[0]
    need(host.git("branch", "--show-current") == "work/gx1-current", "CANONICAL_BRANCH")
    return {"schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
            "source_paths": [host.file_ref(host.REPO / p) for p in SOURCE_PATHS],
            "inputs": bindings, "timeframes": list(target.TIMEFRAMES),
            "horizons_minutes": list(target.DIRECTION_PATH_STATE_HORIZONS),
            "question": "Do original frozen full-day heads improve reversal and QUIET over a causal own-state reference?",
            "reference": "Whole 2021–2025 prefix with common strict +1440-minute maturity. Discrete first-turn "
                         "risk and event bins, separate endpoint QUIET mask, canonical five causal states, "
                         "Laplace +1 and +2 counts and prefix-global fallback for unsupported cells. "
                         "Freeze the table before either June payload is opened.",
            "replay": "Original June 2026 reused development forecasts only. Compare own-state, matched prefix "
                      "global prior, and archived unconditional TRAIN prior. Same mature/censored truth and "
                      "all 288 queries. AUC/AP both outcomes, Brier/log loss, event deduplication and known-negative "
                      "false alert windows at the existing strict 0.50 cutoff. No score-driven selection.",
            "decision": "Report full-domain pooled proper gains and count of both-proper lead wins, "
                        "plus native-lead AUC and AP in both classes. Report one-class rank support and unknown truth separately. "
                        "Reused June comparison is diagnostic only.",
            "requires_fresh_physical_boot": True,
            "deadline_seconds": 300, "class": "audit", "memory": "4G", "swap": "512M",
            "maximum_invocations": 1, "reference_fit_calls": 1,
            "native_training_authorized": False, "TEST_authorized": False}


def build_plan():
    scope_ref = host.file_ref(SCOPE)
    qualification = host.file_ref(QUALIFICATION)
    scope = host.read(scope_ref)
    proof = host.read(qualification)
    need(scope == scope_document() and proof["scope"] == scope_ref and proof["source_commit"] == scope["source_commit"]
         and proof["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and proof["cases_passed"] > 0 and proof["real_payloads_opened"] is False, "QUALIFIED_SCOPE")
    post = host.file_ref(BOOT.post_path)
    authority.require_current_boot(post, source_commit=scope["source_commit"],
                                   source_qualification=qualification, context=BOOT)
    return {**scope, "scope": scope_ref, "source_qualification": qualification, "boot_proof": post}


def validate_policy(policy, binding, preflight):
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    gate = policy[KEY]
    parent = policy[H4.name.lower()]
    need(all(policy[k] is False for k in host.FLAGS) and inner["TEST_authorized"] is False
         and parent["status"] == "COMPLETE_CONSUMED" and parent["terminal"] == work["latest_terminal"] == PARENT_TERMINAL
         and parent["FINAL_backup"] == PARENT_FINAL
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] == gate["reference_fit_authorized"] == (not preflight)
         and gate["remaining_invocations"] == int(not preflight)
         and gate["native_training_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
         "EXACT_CLOSED_MODEL_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def load_arrays(binding, headers, keys):
    path = host.typed(binding)
    need(host.file_ref(path) == binding, "ARCHIVE_BYTE_IDENTITY")
    arrays = {}
    with np.load(path, allow_pickle=False) as source:
        need(len(source.files) == len(headers) and set(source.files) == set(headers), "EXACT_NPZ_INVENTORY")
        for key in keys:
            value = source[key]
            want = headers[key]
            need(list(value.shape) == want["shape"] and value.dtype.str == want["dtype"]
                 and axis._digest(value) == want["sha256"], "EXACT_ARRAY:" + key)
            arrays[key] = value
    return arrays


def validate_june_axis(targets, predictions, certificate):
    issue = targets["issue_ns"]
    rows = targets["source_rows"]
    need(len(issue) == certificate["rows"] and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0)
         and issue[0] >= certificate["lower_ns"] and issue[-1] < certificate["observation_cutoff_ns"]
         and all(np.array_equal(targets[key], predictions[key]) for key in AXES), "EXACT_PHYSICAL_JUNE_JOIN")


def prior_logits(prior):
    result = {}
    for key in LOGITS:
        p = np.asarray(prior["prior_probability_float64"][key], dtype=np.float64)
        need(p.shape == (len(target.TIMEFRAMES), len(target.DIRECTION_PATH_STATE_HORIZONS))
             and np.all((p > 0.0) & (p < 1.0)), "ARCHIVED_PRIOR_DOMAIN")
        result[key] = np.log(p) - np.log1p(-p)
    return result


def verify_archived(result, saved, payloads, rows):
    source = saved["sources"]
    need(saved["test_rows"] == saved["new_forecasts"] == saved["new_optimizer_updates"] == 0
         and saved["JUNE_DEV"]["rows"] == result["rows"] == rows
         and all(source[value["path"]] == value for key, value in payloads.items() if key.startswith("JUNE_")),
         "ARCHIVED_COMPARISON_ORIGIN")
    checks = {"first_turn_native": 0, "quiet_all_leads": 0}

    def tied_report(current, expected, known):
        need(known == expected["known_count"]
             and current["confusion_true_by_prediction_with_unresolved"]
             == expected["confusion_true_by_prediction_with_unresolved"], "ARCHIVED_KNOWN_AND_HARD_PREDICTIONS")
        for k in ("NLL", "Brier"):
            old, new = expected[k], current[k]
            need(old is new if old is None or new is None else np.isclose(new, old, rtol=1e-10, atol=1e-12),
                 "ARCHIVED_PROPER_SCORE:" + k)

    june = saved["JUNE_DEV"]
    for tf, data in result["per_tf"].items():
        native = str(data["native_query_minutes"])
        got = data["per_lead"][native]["first_turn"]
        previous = june["direction"]["control"][tf][native]
        actual = got["arms"]["model"]
        tied_report(actual, previous["first_turn"], got["support"]["known_count"])
        need(np.isclose(actual["AUC"], previous["first_turn_AUC"], rtol=1e-10, atol=1e-12)
             and all(actual["event_capture"][k] == v for k, v in previous["unique_events"].items()),
             "ARCHIVED_TURN_RANK_AND_EVENTS:" + tf)
        checks["first_turn_native"] += 1
        for lead, row in data["per_lead"].items():
            quiet = row["QUIET"]
            for archive, arm in (("control", "model"), ("frozen_TRAIN_F64", "archived_prior")):
                older = june["quiet"][archive]["all_activity_known"][tf]["per_lead"][lead]
                tied_report(quiet["arms"][arm], older, quiet["support"]["known_count"])
                checks["quiet_all_leads"] += 1
    return checks


def decision_summary(outcome):
    summary = {}
    for tf, data in outcome["per_tf"].items():
        native = data["per_lead"][str(data["native_query_minutes"])]
        tf_summary = {}
        for head in ("first_turn", "QUIET"):
            rows = [item[head] for item in data["per_lead"].values()]
            by_ref = {}
            for ref_name in ("archived_prior", "prefix_prior", "own_state"):
                available = [v for v in rows if v["support"]["known_count"]]
                pooled = data["pooled288"][head]["arms"]
                gains = {key: None if pooled["model"][key] is None else pooled[ref_name][key] - pooled["model"][key]
                         for key in ("NLL", "Brier")}
                by_ref[ref_name] = {"pooled_gain": gains, "proper_supported_leads": len(available),
                    "leads_both_proper_better": sum(all(v["arms"]["model"][key] < v["arms"][ref_name][key]
                                                        for key in ("NLL", "Brier")) for v in available)}
            tf_summary[head] = {"by_reference": by_ref, "native_query_support": native[head]["support"]}
        summary[tf] = tf_summary
    return summary


def fresh_plan(binding):
    plan = host.read(binding, PLAN)
    need(plan == build_plan() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    host.head_clear(plan["source_commit"])
    return plan


def operation(binding, preflight):
    guard = readout.payload_guard()
    cap = host.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path.cwd().resolve() == host.REPO, "CANONICAL_CPU_AUDIT")
    plan = fresh_plan(binding)
    policy_ref = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy_ref), binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    parent = host.read(PARENT_TERMINAL)
    shared.archive_verified(PARENT_FINAL, parent["plan"], "FINAL", name=H4.name)
    bindings, tr, june, prior, prediction_headers, review = prepare()
    archived_prior = prior_logits(prior)
    need(bindings == plan["inputs"] and not guard["open_counts"] and guard["denied"] == 0, "PAYLOADS_CLOSED")
    if preflight:
        boot, observation, _ = authority.observe(bindings["collector"], binding, context=BOOT)
        need(boot == host.read(plan["boot_proof"])["after"], "EXACT_RECOVERY_BOOT")
        return host.publish(PREFLIGHT, {"status": PASS, "plan": binding, "boot": boot, "observation": observation,
                                        "execution": cap, "payloads_opened": 0, "reference_fit_calls": 0})
    proof = host.read(gate["preflight"], PREFLIGHT)
    boot, blockers = host.clear_inventory(proof["observation"], bindings["collector"])
    need(proof["status"] == PASS and proof["plan"] == binding
         and not blockers and boot == proof["boot"] == host.current_live_boot() == host.read(plan["boot_proof"])["after"]
         and proof["payloads_opened"] == proof["reference_fit_calls"] == 0, "FRESH_IDLE_AND_EXACT_RECOVERY_BOOT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap, "boot": boot})

    def timeout(_sig, _frame):
        raise TimeoutError("TURN_QUIET_REFERENCE_DEADLINE")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    began = time.monotonic()
    try:
        payloads = bindings["payloads"]
        fit_file = payloads["TRAIN"]
        guard["allowed"] = {fit_file["path"]}
        train = load_arrays(fit_file, tr["array_headers"], FIT_KEYS)
        need(train["issue_ns"][0] >= tr["lower_ns"] and train["issue_ns"][-1] < tr["fit_cutoff_ns"], "TRAIN_SCOPE")
        frozen = reference.fit_reference(train, tr["fit_cutoff_ns"])
        del train
        marker = host.publish(ROOT / "FROZEN_REFERENCE.json", {"plan": binding, "claim": claim, "reference": frozen})
        need(host.read(marker)["reference"] == frozen and set(guard["open_counts"]) == guard["allowed"]
             and guard["denied"] == 0, "EXACT_TRAIN_FREEZE_BEFORE_JUNE")
        history_opens = dict(guard["open_counts"])
        guard["allowed"] = {payloads[k]["path"] for k in ("JUNE_targets", "JUNE_prediction")}
        targets = load_arrays(payloads["JUNE_targets"], june["array_headers"], JUNE_KEYS)
        prediction = load_arrays(payloads["JUNE_prediction"], prediction_headers, (*AXES, *LOGITS))
        validate_june_axis(targets, prediction, june)
        outcome = scorer.score_june(targets, prediction, archived_prior, frozen, june["observation_cutoff_ns"])
        same_archived = verify_archived(outcome, host.read(review), payloads, june["rows"])
        guard["allowed"].add(fit_file["path"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in payloads.values()), "EXACT_READONLY_INPUTS")
        host.head_clear(plan["source_commit"])
        need(host.file_ref(host.POLICY) == policy_ref and host.file_ref(PLAN) == binding
             and host.file_ref(ROOT / "FROZEN_REFERENCE.json") == marker
             and host.current_live_boot() == boot, "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "frozen_reference": marker,
            "evaluation": outcome, "decision_summary": decision_summary(outcome),
            "verified_archived_scores": same_archived,
            "history_opens_before_freeze": history_opens, "payload_opens": guard["open_counts"],
            "reference_fit_calls": 1, "DEV_fit_calls": 0, "native_forward_calls": 0,
            "native_training_calls": 0, "test_data_used": False, "seconds": time.monotonic() - began,
            "job_cgroup_peak_bytes": peak})
        end = baseline.terminal_document(binding, claim, result=result)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", baseline.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    return host.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    need(plan == build_plan(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        references = [binding, plan["scope"], plan["source_qualification"], *plan["source_paths"],
                      *plan["inputs"]["metadata"], plan["inputs"]["archived_score_check"],
                      *authority.boot_archive_refs(plan["boot_proof"], context=BOOT)]
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(term)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False
             and host.file_ref(host.POLICY) == policy, "EXACT_ARCHIVE_TERMINAL")
        gate = validate_policy(host.read(policy), binding, preflight=False)
        references = [binding, term, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"], host.file_ref(RUN_LOG)]
        frozen = ROOT / "FROZEN_REFERENCE.json"
        if frozen.is_file():
            references.append(host.file_ref(frozen))
        if end["status"] == "COMPLETE":
            references.append(end["result"])
    members = {host.typed(item): item for item in references}
    return authority.write_local_archive(NAME, KEY, label, binding, members, shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    boot_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=(*boot_phases, "preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.phase in boot_phases:
        boot_binding = {"path": str(BOOT.scope_path), "sha256": args.sha256}
        result = authority.boot_phase(args.phase, boot_binding, host.git("rev-parse", "HEAD"),
                                      host.capped(), context=BOOT)
    else:
        binding = {"path": str(PLAN), "sha256": args.sha256}
        result = archive_phase(binding, args.phase) if args.phase.isupper() else operation(binding, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
