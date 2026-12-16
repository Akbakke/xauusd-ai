"""Metadata lineage for replaying two frozen UP heads on SCI005 TRAIN hidden."""

import re

from gx1.audit import native_m5_price_fact_centered_up_cross_inputs_v1 as cross
from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as june
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control

CAPTURE = "M5_PRICE_FACT_AUX0_CENTERED_UP_TRAIN_HEAD_CAPTURE_20261216_001"
SCORE = "M5_PRICE_FACT_AUX0_CENTERED_UP_TRAIN_HEAD_SCORE_20261216_001"
ROWS, BATCH, TAIL, PACKETS = 354550, 96, 22, 3694
AXES, UP, LEADS = cross.AXES, cross.UP, june.LEADS
ARMS = ("sci_head_sci_hidden", "centered_head_sci_hidden")
host, pin = june.host, june.pin
PREDECESSOR = {
    "plan": pin(cross.SCORE + "_PLAN.json", "739ff44074d5c1fb74347b5624f4e2ee8605a68287d765ab6f735390e69de182"),
    "terminal": pin(cross.SCORE + "/TERMINAL.json", "25dbffa64fbc1164c2ef8d6aa29ebfea93f244952ac43078038267f7d41f4f4b"),
    "final": pin(cross.SCORE + "_FINAL.receipt.json", "28929fa7996074439aa2c24ef65f93a553237d7f8972e8072141cb5fb0cb5c0d"),
}
JUNE_CROSS_CAPTURE = {
    "plan": pin(cross.CAPTURE + "_PLAN.json", "dcdd22cc007549156bb69431f4f3a07c417352fb355c1271261abdf4871c8478"),
    "terminal": pin(cross.CAPTURE + "/TERMINAL.json", "be032c5b4011fff70abca85725b5d6c07eec655b240bc2813cbcd67749765254"),
    "final": pin(cross.CAPTURE + "_FINAL.receipt.json", "7a82b9e1670ce225a4fde6ad07877bc0dd9c561fafd3b9798d33f9ceec04e4f0"),
}
LEVEL_SOURCE = pin(cross.LEVEL_RANK + "_SOURCE.receipt.json",
                   "62505355962e1423359e7dfe24fd3e7df30ac05c82434d8bf91c0375f2538cf1")


def need(ok, why):
    if not ok:
        raise ValueError("CENTERED_UP_TRAIN_HEAD_" + why)


def _header(header, shape, dtype):
    return (header["shape"] == shape and header["dtype"] == dtype
            and re.fullmatch(r"[0-9a-f]{64}", header["sha256"]) is not None)


def _parents(refs):
    parents = {ref["path"]: ref for ref in refs}
    need(all(parents[ref["path"]] == ref for ref in refs), "CONFLICTING_PARENT_REFERENCES")
    return list(parents.values())


def _june_cross():
    scored, _, score_parents = cross._complete(PREDECESSOR, cross.SCORE)
    captured, members, capture_parents = cross._complete(JUNE_CROSS_CAPTURE, cross.CAPTURE)
    score_plan = host.read(PREDECESSOR["plan"])
    capture_plan = host.read(JUNE_CROSS_CAPTURE["plan"])
    capture_result = host.read(JUNE_CROSS_CAPTURE["terminal"])["result"]
    measured = captured["measured"]
    jun = scored["score"]
    need(jun["historical_diagonal_scores_exact"] is jun["reused_development_only"] is True
         and jun["rows"] == measured["rows"] == june.ROWS and tuple(jun["lead_minutes"]) == LEADS
         and scored["NN_forwards"] == scored["fit_calls"] == scored["optimizer_updates"] == 0
         and score_plan["previous_terminal"] == JUNE_CROSS_CAPTURE["terminal"]
         and score_plan["metadata"]["candidate_capture"] == scored["capture"] == capture_result
         and score_plan["inputs"]["cross"] == captured["capture"]["arrays"]
         and capture_plan["predecessor"] == cross.PREDECESSOR
         and measured["diagonal_order_and_ties_preserved"] is measured["frozen_state_preserved"] is True
         and measured["june_outcome_arrays_decoded"] == 0, "EXACT_COMPLETED_CROSSED_JUNE_PREDECESSOR")
    june.members_include(members, captured["capture"]["arrays"])
    return capture_plan, captured, score_plan, [*score_parents, *capture_parents]


def _checkpoints(prior_plan, prior_capture, original_members, candidate_members):
    bound = prior_plan["inputs"]
    measured = prior_capture["measured"]
    proof = measured["restore_proof"]
    need(proof["checkpoint"] == bound["checkpoint"] and proof["original_plan"] == june.SCIENCE["plan"]
         and proof["cursor"] == PACKETS and proof["all10_authenticated_before_copy"]
         is proof["all10_preserved_after_copy"] is True, "EXACT_PREVIOUS_CENTERED_RESTORE")
    inputs = {}
    for prefix, run, plan_ref, checkpoint_key, receipt_key, members, authentic_proof in (
        ("sci005", control.REFERENCE, control.CONTROL["plan"], "sci005_checkpoint", "sci005_checkpoint_receipt",
         original_members, measured["sci005_checkpoint_full10_proof"]),
        ("centered", june.SCI, june.SCIENCE["plan"], "checkpoint", "checkpoint_receipt",
         candidate_members, proof["full10_proof"]),
    ):
        checkpoint, receipt_ref = bound[checkpoint_key], bound[receipt_key]
        run_root = host.EVIDENCE / run
        receipt = host.read(receipt_ref, run_root / "FINAL003694_RECEIPT.json")
        need(checkpoint["path"] == str(run_root / "FINAL003694.pt") and receipt["checkpoint"] == checkpoint
             and receipt["plan"] == plan_ref and receipt["cursor"] == PACKETS
             and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
             and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == cross.FULL10
             and receipt["proof"] == authentic_proof, "EXACT_ARCHIVED_FULL10_" + prefix)
        june.members_include(members, checkpoint, receipt_ref)
        inputs[prefix + "_checkpoint"] = checkpoint
        inputs[prefix + "_checkpoint_receipt"] = receipt_ref
    return inputs


def _level_train(previous_score_plan, original_members, original_plan):
    level, _, level_parents = cross._complete(cross.PREDECESSOR, cross.LEVEL_RANK)
    terminal = host.read(cross.PREDECESSOR["terminal"])
    level_plan = host.read(cross.PREDECESSOR["plan"])
    qref = level_plan["source_qualification"]
    q = host.read(qref, host.EVIDENCE / (cross.LEVEL_RANK + "_SOURCE_QUALIFICATION.json"))
    source = host.read(LEVEL_SOURCE)
    manifest_ref = source["manifest"]
    manifest = host.read(manifest_ref, host.EVIDENCE / (cross.LEVEL_RANK + "_SOURCE.manifest.json"))
    members = june.manifest_members(manifest, "members")
    need(source["name"] == manifest["name"] == cross.LEVEL_RANK
         and source["label"] == manifest["label"] == "SOURCE"
         and source["plan"] == manifest["plan"] == cross.PREDECESSOR["plan"]
         and source["fsync_file_and_parent"] is source["independent_member_readback"] is True
         and source["storage_scope"] == "local_3090" and source["members_verified"] == len(members)
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False and q["source_commit"] == level_plan["source_commit"],
         "ARCHIVED_LEVEL_RANK_TRAIN_SOURCE_QUALIFICATION")
    june.members_include(members, qref, cross.PREDECESSOR["plan"])
    forecast = q["training_headers"]["train_sci005"]
    headers = level_plan["metadata"]["headers"]
    truth_ref, cert_ref, price_ref = (original_plan["inputs"][key] for key in
                                      ("price_fact_target_arrays", "price_fact_target_certificate", "price_fact_fit_statistics"))
    truth, stats = host.read(cert_ref), host.read(price_ref)
    need(previous_score_plan["metadata"]["level_rank_comparison"] == terminal["result"]
         and level["diagnostic"]["rows_TRAIN"] == truth["rows"] == stats["rows"] == ROWS
         and level["fit_calls"] == level["optimizer_updates"] == level["NN_forwards"] == 0
         and forecast["result"] == control.CONTROL["result"]
         and forecast["arrays"] == level_plan["inputs"]["train_sci005"]
         and forecast["arrays"]["path"] == str(host.EVIDENCE / control.REFERENCE / "TRAIN_FINAL.npz")
         and forecast["array_headers"] == headers["train_sci005"] and len(headers["train_sci005"]) == 16
         and _header(headers["train_sci005"][UP], [ROWS, 288], "<f4")
         and truth["target_arrays"] == level_plan["inputs"]["train_truth"] == truth_ref
         and truth["array_headers"] == headers["train_truth"]
         and level_plan["metadata"]["fit_statistics"] == price_ref
         and stats["fit_cutoff_ns"] == truth["fit_cutoff_ns"] == execution.TRAIN_END_NS
         and truth["TEST_rows"] == 0 and truth["known_price_mask_independent_of_FSM_ATR_segments"] is True
         and _header(headers["train_truth"]["net_change_bps"], [ROWS, 288], "<f8")
         and _header(headers["train_truth"]["net_price_known"], [ROWS, 288], "|b1")
         and all(headers["train_truth"][key] == headers["train_sci005"][key]
                 and _header(headers["train_truth"][key], [ROWS], "<i8")
                 and headers["train_truth"][key]["sha256"] == stats[key + "_sha256"] for key in AXES),
         "MATCHED_TRAIN_DIAGONAL_SUPPORT_AND_PRIOR")
    june.members_include(original_members, forecast["arrays"], forecast["result"])
    score_metadata = {"train_truth_headers": headers["train_truth"], "price_statistics": price_ref,
                      "level_rank_comparison": terminal["result"]}
    return forecast, truth_ref, score_metadata, [*level_parents, LEVEL_SOURCE, manifest_ref, qref, cert_ref, price_ref]


def _lineage():
    prior_plan, prior_capture, prior_score, parents = _june_cross()
    original_plan, _ = control.control_metadata()
    original_members = june.manifest_members(host.read(control.CONTROL["manifest"]), "files")
    candidate, candidate_members, candidate_manifest = june.complete_archive(june.SCIENCE["terminal"], june.SCIENCE["final"], june.SCI)
    candidate_plan = host.read(june.SCIENCE["plan"])
    need(candidate["plan"] == prior_plan["inputs"]["scientific_plan"] == june.SCIENCE["plan"]
         and candidate["result"] == prior_plan["inputs"]["scientific_result"]
         and original_plan["recipe"] == candidate_plan["recipe"] == execution.RECIPE
         and original_plan["metadata"]["model_contract"] == candidate_plan["metadata"]["model_contract"]
         and all(original_plan["inputs"][key] == candidate_plan["inputs"][key] for key in (
             "feature_archive", "normalization", "initial_prediction", "price_fact_target_arrays",
             "price_fact_target_certificate", "price_fact_fit_statistics",
         )), "EXACT_SCIENCE_RECIPE_MODEL_AND_DATA")
    inputs = _checkpoints(prior_plan, prior_capture, original_members, candidate_members)
    forecast, truth, score_metadata, train_parents = _level_train(prior_score, original_members, original_plan)
    hidden, hidden_members, hidden_parents = cross._complete(cross.ORIGINAL_CAPTURE_REFS, cross.ORIGINAL_CAPTURE)
    hidden_plan = host.read(cross.ORIGINAL_CAPTURE_REFS["plan"])
    train = hidden["capture"]["train"]
    measured, hidden_headers = hidden["measured"], train["array_headers"]
    cohort = measured["cohorts"]["train"]
    runtime = hidden["runtime"]
    need(measured["exact_backbone_and_up_input_bytes"] is True and cohort["rows"] == ROWS
         and cohort["forwards"] == PACKETS and cohort["tail_rows"] == TAIL and measured["cursor"] == PACKETS
         and measured["updates"] == measured["fit_calls"] == 0
         and hidden_plan["inputs"]["aux0_plan"] == control.CONTROL["plan"]
         and hidden_plan["inputs"]["aux0_checkpoint"] == measured["restore_proof"]["checkpoint"] == inputs["sci005_checkpoint"]
         and hidden_plan["inputs"]["aux0_checkpoint_receipt"] == inputs["sci005_checkpoint_receipt"]
         and measured["restore_proof"]["full10_proof"] == prior_capture["measured"]["sci005_checkpoint_full10_proof"]
         and hidden_plan["inputs"]["train_truth"] == truth
         and train["arrays"]["path"] == str(host.EVIDENCE / cross.ORIGINAL_CAPTURE / "TRAIN_HIDDEN.npz")
         and set(hidden_headers) == {*AXES, "hidden"} and _header(hidden_headers["hidden"], [ROWS, 128], "<f4")
         and all(hidden_headers[key] == forecast["array_headers"][key]
                 and hidden_headers[key]["sha256"] == cohort[key + "_sha256"] for key in AXES)
         and all(runtime[key] == prior_capture["runtime"][key] == candidate_plan["metadata"]["runtime"][key]
                 for key in ("gpu", "library_versions")), "EXACT_ARCHIVED_SCI005_TRAIN_H_AND_RUNTIME")
    june.members_include(hidden_members, train["arrays"])
    inputs.update(sci005_hidden=train["arrays"], sci005_train_forecast=forecast["arrays"])
    metadata = {"sci005_hidden_headers": hidden_headers, "sci005_train_forecast_headers": forecast["array_headers"]}
    refs = [*parents, *control.CONTROL.values(), *june.SCIENCE.values(), candidate_manifest, candidate["result"],
            inputs["sci005_checkpoint_receipt"], inputs["centered_checkpoint_receipt"], *train_parents, *hidden_parents]
    return inputs, metadata, _parents(refs), runtime, truth, score_metadata


def capture_inputs():
    """Authenticate only production metadata for the archived head replay."""
    inputs, metadata, parents, runtime, _, _ = _lineage()
    return inputs, metadata, parents, runtime


def score_bindings(capture_terminal, capture_final):
    """Score only the sealed pair of affine forecasts and the original TRAIN truth."""
    inputs, capture_metadata, parents, runtime, truth, score_metadata = _lineage()
    terminal, members, manifest = june.complete_archive(capture_terminal, capture_final, CAPTURE)
    result = host.read(terminal["result"], host.EVIDENCE / CAPTURE / "RESULT.json")
    plan = host.read(terminal["plan"], host.EVIDENCE / (CAPTURE + "_PLAN.json"))
    packet, measured = result["capture"], result["measured"]
    prediction, headers = packet["arrays"], packet["array_headers"]
    counts = measured["counts"]
    need(terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
         and result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
         and result["test_data_used"] is measured["test_data_used"] is False
         and plan["name"] == CAPTURE and plan["predecessor"] == PREDECESSOR
         and plan["inputs"] == inputs and plan["capture_metadata"] == capture_metadata
         and plan["reference_runtime"] == runtime
         and plan["scope"] == {"rows": ROWS, "batch_rows": BATCH, "tail_rows": TAIL, "head_packets": PACKETS,
                               "native_forwards": 0, "full_width_affine_calls": 2 * PACKETS, "outcomes_allowed": False}
         and plan["fit_authorized"] is plan["TEST_authorized"] is False
         and measured["rows"] == counts["head_replay_rows"] == ROWS and measured["batch_rows"] == BATCH
         and measured["packets"] == PACKETS and measured["tail_rows"] == TAIL
         and counts["full_width_affine_calls"] == 2 * PACKETS
         and counts["NN_forwards"] == counts["forward_rows"] == 0
         and measured["runtime_state_preserved"] is measured["diagonal_order_and_ties_preserved"]
         is measured["sci005_arm_uses_archived_logits"] is True
         and all(measured["diagonal_proof"][key] is True for key in ("stable_order_exact", "ties_exact"))
         and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls", "score_calls",
                                                "target_arrays_decoded", "june_outcome_arrays_decoded"))
         and prediction["path"] == str(host.EVIDENCE / CAPTURE / "FORECAST.npz")
         and set(headers) == {*AXES, *ARMS}
         and all(headers[key] == score_metadata["train_truth_headers"][key] for key in AXES)
         and all(_header(headers[key], [ROWS, len(LEADS)], "<f4") for key in ARMS), "SEALED_PAIRED_TRAIN_HEAD_FORECAST")
    june.members_include(members, prediction)
    metadata = {**score_metadata, "head_forecast_headers": headers, "candidate_capture": terminal["result"]}
    return {"head_forecast": prediction, "train_truth": truth}, metadata, _parents([
        capture_terminal, capture_final, manifest, terminal["plan"], terminal["result"], *parents,
    ])
