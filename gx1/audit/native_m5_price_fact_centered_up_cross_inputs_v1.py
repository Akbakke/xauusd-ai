"""Metadata-only lineage for the frozen crossed UP heads on reused June DEV."""

import re

from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as june
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control

CAPTURE = "M5_PRICE_FACT_AUX0_CENTERED_UP_CROSS_JUNE_CAPTURE_20261216_001"
SCORE = "M5_PRICE_FACT_AUX0_CENTERED_UP_CROSS_JUNE_SCORE_20261216_001"
ROWS = june.ROWS
BATCH = june.BATCH
LEADS = june.LEADS
FORWARDS, TAIL, CURSOR = 63, 72, 3694
AXES = ("issue_ns", "source_rows")
DIAGONALS = ("sci_head_sci_hidden", "centered_head_centered_hidden")
CROSSED = ("sci_head_centered_hidden", "centered_head_sci_hidden")
UP = "net_price_up_logit"
FULL10 = {
    "trajectory", "position", "model_state", "optimizer_state", "scheduler_state", "rng_state",
    "training", "optimizer_parameter_names", "steps", "scores",
}
host, pin = june.host, june.pin
LEVEL_RANK = "M5_PRICE_FACT_AUX0_CENTERED_UP_LEVEL_RANK_20261216_001"
PREDECESSOR = {
    "plan": pin(LEVEL_RANK + "_PLAN.json", "44069094b6832683664951df81d46472f9ddd1aaea46b370f6080571dbe73424"),
    "terminal": pin(LEVEL_RANK + "/TERMINAL.json", "3610cfdb64d6d0c3231d9de979022f4c8e3a320348a5f0a3c4975b954c613bd7"),
    "final": pin(LEVEL_RANK + "_FINAL.receipt.json", "ca447c4956eff88029a1950f982a6b908cde75fdef1d84fef75f8bf07e4a2fe6"),
}
ORIGINAL_CAPTURE = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_FULL_20261215_001"
ORIGINAL_CAPTURE_REFS = {
    "plan": pin(ORIGINAL_CAPTURE + "_PLAN.json", "5520953ae0d1397d28fad06678cfd2d5e50881648624ecef21045d660a676e10"),
    "terminal": pin(ORIGINAL_CAPTURE + "/TERMINAL.json", "b0f65b4f991a138013f764bbf20d50a3dfebe404bd708a72c904591d43513906"),
    "final": pin(ORIGINAL_CAPTURE + "_FINAL.receipt.json", "002298505b3675d74ee5d8dd7107db609fe1dc672baf7d4928cb1c4ecd836b5a"),
}
CENTERED_CAPTURE_REFS = {
    "plan": pin(june.CAPTURE + "_PLAN.json", "d227b8000567c965bb97ce393c71bfeaab09d3b1a2f83934d598cd3539eefd44"),
    "terminal": pin(june.CAPTURE + "/TERMINAL.json", "7028b4e51f3aef13d7848df7c249b8eb44f4851bc131e7273ce9397ad60c8e64"),
    "final": pin(june.CAPTURE + "_FINAL.receipt.json", "0e1ec19af209ebb6c0e9360537787bed109ec0c10f06e361303ce2857adc4b92"),
}
JUNE_SCORE_REFS = {
    "plan": pin(june.SCORE + "_PLAN.json", "3bc40f8ce9f34b8ab00aa5331fce6d0b145d1f098b1b3edc840b090b0440fd6d"),
    "terminal": pin(june.SCORE + "/TERMINAL.json", "f812b760252cac7f92433eccf3f12431d81a26f18a7c5af22c66da6a0b4d2065"),
    "final": pin(june.SCORE + "_FINAL.receipt.json", "ec7bfcd123fe9ec4f29d454f97b65d61043b6c94e4525f28a15fa43dff32d07c"),
}


def need(ok, why):
    if not ok:
        raise ValueError("CENTERED_UP_CROSS_" + why)


def _complete(refs, name):
    terminal, members, manifest = june.complete_archive(refs["terminal"], refs["final"], name)
    need(terminal["plan"] == refs["plan"] and terminal["remaining_invocations"] == 0
         and terminal["relaunch_allowed"] is False, "EXACT_CONSUMED_PARENT")
    result = host.read(terminal["result"], host.EVIDENCE / name / "RESULT.json")
    need(result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
         and result["test_data_used"] is False, "EXACT_PARENT_RESULT")
    return result, members, [*refs.values(), terminal["result"], manifest]


def _headers_match(source, axes, fields):
    return (all(source[key] == axes[key] and axes[key]["shape"] == [ROWS]
                and axes[key]["dtype"] == "<i8" for key in AXES)
            and all(source[key]["dtype"] == dtype and source[key]["shape"] == [ROWS, width]
                    and re.fullmatch(r"[0-9a-f]{64}", source[key]["sha256"]) is not None
                    for key, dtype, width in fields))


def _closed_june_diagnostics():
    comparison, _, score_parents = _complete(JUNE_SCORE_REFS, june.SCORE)
    level, _, level_parents = _complete(PREDECESSOR, LEVEL_RANK)
    scored, diagnostic = comparison["score"], level["diagnostic"]
    need(comparison["reused_development_only"] is level["reused_development_only"] is True
         and comparison["fit_calls"] == comparison["optimizer_updates"] == comparison["NN_forwards"] == 0
         and level["fit_calls"] == level["optimizer_updates"] == level["NN_forwards"] == 0
         and scored["historical_reference_replay_exact"] is diagnostic["june_original_scores_replayed"] is True
         and scored["rows"] == diagnostic["rows_June"] == ROWS
         and tuple(scored["lead_minutes"]) == LEADS
         and host.read(PREDECESSOR["plan"])["previous_terminal"] == JUNE_SCORE_REFS["terminal"],
         "EXACT_JUNE_SCORE_AND_LEVEL_RANK_PREDECESSOR")
    return score_parents, level_parents


def _original_hidden_and_head(base, prediction):
    original, original_members, original_parents = _complete(ORIGINAL_CAPTURE_REFS, ORIGINAL_CAPTURE)
    capture_plan = host.read(ORIGINAL_CAPTURE_REFS["plan"])
    matched_inputs = host.read(prediction["plan"])["inputs"]
    original_inputs = capture_plan["inputs"]
    checkpoint, receipt_ref = (original_inputs[k] for k in ("aux0_checkpoint", "aux0_checkpoint_receipt"))
    archive_manifest = host.read(control.CONTROL["manifest"])
    archive_receipt = host.read(control.CONTROL["archive_receipt"])
    archive_members = june.manifest_members(archive_manifest, "files")
    control_plan, _ = control.control_metadata()
    authority_ref = archive_manifest["plan"]
    authority = host.read(authority_ref, host.EVIDENCE / (control.REFERENCE + "_BACKUP_PLAN.json"))
    need(archive_receipt["run_id"] == archive_manifest["run_id"] == control.REFERENCE
         and archive_receipt["label"] == archive_manifest["label"] == "FINAL"
         and archive_receipt["plan"] == authority_ref and authority["execution_plan"] == control.CONTROL["plan"]
         and authority["name"] == authority["run_id"] == control.REFERENCE
         and authority["storage_scope"] == "local_3090" and archive_receipt["fsync"] is True,
         "COMPLETE_SCI005_CHECKPOINT_ARCHIVE")
    june.members_include(archive_members, *[control.CONTROL[k] for k in ("plan", "result", "terminal")],
                         checkpoint, receipt_ref)

    head_receipt = host.read(receipt_ref, host.EVIDENCE / control.REFERENCE / "FINAL003694_RECEIPT.json")
    matched_auth_ref = prediction["matched_ablation"]["checkpoint_authentication"]
    matched_auth = host.read(matched_auth_ref)
    june.members_include(june.manifest_members(host.read(june.MATCHED["manifest"]), "files"), matched_auth_ref)
    measured = original["measured"]
    restore = measured["restore_proof"]
    cohort = measured["cohorts"]["june"]
    hidden = original["capture"]["june"]
    headers = hidden["array_headers"]
    prediction_headers = prediction["matched_ablation"]["prediction"]["array_headers"]
    need(checkpoint == head_receipt["checkpoint"] == restore["checkpoint"] == matched_auth["checkpoint"]
         and checkpoint["path"] == str(host.EVIDENCE / control.REFERENCE / "FINAL003694.pt")
         and head_receipt["plan"] == restore["original_plan"] == matched_auth["original_plan"]
         == original_inputs["aux0_plan"] == matched_inputs["ablation_scientific_plan"] == control.CONTROL["plan"]
         and measured["cursor"] == head_receipt["cursor"] == restore["cursor"] == matched_auth["cursor"] == CURSOR
         and receipt_ref == matched_inputs["ablation_checkpoint_receipt"]
         and checkpoint == matched_inputs["ablation_checkpoint"]
         and head_receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
         and head_receipt["selected_canonical_batches"] == []
         and head_receipt["proof"] == restore["full10_proof"] == matched_auth["full10_proof"]
         and set(head_receipt["proof"]) == FULL10
         and all(evidence[k] is True for evidence in (restore, matched_auth)
                 for k in ("all10_authenticated_before_copy", "all10_preserved_after_copy", "model_state_strict_restored")),
         "MATCHED_ORIGINAL_FULL10_AND_FORECAST")
    need(original_inputs["june_aux0_prediction"] == base["june_axis"]
         and original_inputs["feature_archive"] == control_plan["inputs"]["feature_archive"] == base["feature_archive"]
         and control_plan["inputs"]["normalization"] == matched_inputs["normalization"]
         and measured["exact_archived_june_cuda_logits"] is measured["exact_backbone_and_up_input_bytes"] is True
         and measured["june_archive_logits_checked_rows"] == cohort["rows"] == ROWS
         and cohort["forwards"] == FORWARDS and cohort["tail_rows"] == TAIL
         and measured["updates"] == measured["fit_calls"] == measured["june_outcome_arrays_decoded"] == 0
         and hidden["arrays"]["path"] == str(host.EVIDENCE / ORIGINAL_CAPTURE / "JUNE_HIDDEN.npz")
         and set(headers) == {*AXES, "hidden"} and _headers_match(headers, prediction_headers, (("hidden", "<f4", 128),))
         and all(cohort[key + "_sha256"] == headers[key]["sha256"] for key in AXES), "EXACT_ARCHIVED_SCI005_JUNE_H")
    june.members_include(original_members, hidden["arrays"])
    return {"sci005_hidden": hidden["arrays"], "sci005_checkpoint": checkpoint, "sci005_checkpoint_receipt": receipt_ref}, headers, [
        *original_parents, *control.CONTROL.values(), authority_ref, receipt_ref, matched_auth_ref,
    ]


def capture_inputs():
    """Authenticate both archived diagonals without opening checkpoints, arrays or truth."""
    base, parents, runtime = june.capture_inputs()
    prediction, original_forecast = june.original()
    original_inputs, original_headers, original_parents = _original_hidden_and_head(base, prediction)
    centered, members, centered_parents = _complete(CENTERED_CAPTURE_REFS, june.CAPTURE)
    capture_plan = host.read(CENTERED_CAPTURE_REFS["plan"])
    candidate = centered["capture"]
    headers = candidate["array_headers"]
    archived_headers = original_forecast["array_headers"]
    measured = centered["measured"]
    head_receipt = host.read(base["checkpoint_receipt"])
    restore = measured["restore_proof"]
    need(capture_plan["inputs"] == base and restore["original_plan"] == base["scientific_plan"]
         and restore["checkpoint"] == base["checkpoint"] and restore["cursor"] == CURSOR
         and restore["full10_proof"] == head_receipt["proof"] and set(head_receipt["proof"]) == FULL10
         and restore["all10_authenticated_before_copy"] is restore["all10_preserved_after_copy"] is True
         and measured["rows"] == ROWS and measured["batch_rows"] == BATCH
         and measured["forwards"] == FORWARDS and measured["tail_rows"] == TAIL
         and measured["frozen_state_preserved"] is measured["QUIET_logits_captured"] is True
         and measured["updates"] == measured["fit_calls"] == measured["june_outcome_arrays_decoded"] == 0
         and measured["test_data_used"] is False
         and candidate["arrays"]["path"] == str(host.EVIDENCE / june.CAPTURE / "FORECAST.npz")
         and set(headers) == set(archived_headers) and len(headers) == 16
         and _headers_match(headers, archived_headers, ((UP, "<f4", 288),))
         and all(headers[key] == archived_headers[key] for key in
                 ("direction_path_activity_logit", "direction_path_quiet_up_logit")),
         "EXACT_ARCHIVED_CENTERED_JUNE_DIAGONAL")
    june.members_include(members, candidate["arrays"])
    score_parents, level_parents = _closed_june_diagnostics()
    inputs = {**base, **original_inputs, "centered_june_forecast": candidate["arrays"]}
    metadata = {"centered_forecast_headers": headers, "sci005_hidden_headers": original_headers}
    refs = [*parents, *original_parents, *centered_parents, *score_parents, *level_parents]
    return inputs, metadata, list({ref["path"]: ref for ref in refs}.values()), runtime


def score_bindings(capture_terminal, capture_final):
    """Bind one sealed crossed forecast and the previously scored June truth and baseline metadata."""
    terminal, members, manifest = june.complete_archive(capture_terminal, capture_final, CAPTURE)
    result = host.read(terminal["result"], host.EVIDENCE / CAPTURE / "RESULT.json")
    plan = host.read(terminal["plan"], host.EVIDENCE / (CAPTURE + "_PLAN.json"))
    packet = result["capture"]
    prediction = packet["arrays"]
    headers = packet["array_headers"]
    measured = result["measured"]
    previous, reference, previous_parents = june.score_bindings(CENTERED_CAPTURE_REFS["terminal"], CENTERED_CAPTURE_REFS["final"])
    old_plan = host.read(JUNE_SCORE_REFS["plan"])
    score_parents, level_parents = _closed_june_diagnostics()
    need(previous == old_plan["inputs"] and reference == old_plan["metadata"]
         and terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
         and result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
         and result["test_data_used"] is measured["test_data_used"] is False
         and plan["name"] == CAPTURE and plan["predecessor"] == PREDECESSOR
         and plan["inputs"]["june_axis"] == previous["sci005"]
         and plan["inputs"]["centered_june_forecast"] == previous["candidate"]
         and plan["fit_authorized"] is plan["TEST_authorized"] is plan["scope"]["outcomes_allowed"] is False
         and plan["scope"]["reused_development_only"] is True
         and measured["rows"] == ROWS and measured["batch_rows"] == BATCH
         and measured["forwards"] == FORWARDS and measured["tail_rows"] == TAIL
         and measured["frozen_state_preserved"] is measured["diagonal_order_and_ties_preserved"]
         is measured["quiet_preserved"] is True
         and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls", "score_calls",
                                                "target_arrays_decoded", "june_outcome_arrays_decoded"))
         and prediction["path"] == str(host.EVIDENCE / CAPTURE / "FORECAST.npz")
         and set(headers) == {*AXES, *DIAGONALS, *CROSSED}
         and _headers_match(headers, reference["truth_headers"], tuple((key, "<f4", len(LEADS))
                                                                      for key in (*DIAGONALS, *CROSSED))),
         "SEALED_CROSSED_JUNE_CAPTURE_AND_MATCHED_TRUTH")
    june.members_include(members, prediction)
    metadata = {
        "cross_headers": headers, "truth_headers": reference["truth_headers"],
        "persistence_forecast": reference["persistence_forecast"],
        "june_comparison": host.read(JUNE_SCORE_REFS["terminal"])["result"],
        "level_rank_comparison": host.read(PREDECESSOR["terminal"])["result"],
        "candidate_capture": terminal["result"],
    }
    refs = [capture_terminal, capture_final, manifest, terminal["plan"], terminal["result"],
            *previous_parents, *score_parents, *level_parents]
    return {"cross": prediction, "truth": previous["truth"]}, metadata, list({ref["path"]: ref for ref in refs}.values())
