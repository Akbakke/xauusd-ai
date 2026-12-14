"""Read the exact completed rolling SIDE components from authenticated JSON only."""

from copy import deepcopy
import hashlib

import numpy as np

from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature
from gx1.audit import native_m5_frozen_sequence_readout_v1 as readout
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


host = feature.host
FROZEN_FOLD = readout.FROZEN_FOLD
TIMEFRAMES = readout.model.TIMEFRAMES
LEADS = feature.links.LEADS
WARM_WIDTH = 2947
WARM_ROWS = 283_363
ORDERED_ROWS = 212_508
CUTOFF_NS = 1_735_603_200_000_000_000
SCHEMA = "gx1_native_m5_frozen_side_issue_bindings_v1"


def _ref(relative, sha256):
    return {"path": str(host.EVIDENCE / relative), "sha256": sha256}


def _refs(name, plan, result, terminal, final):
    return {
        "plan": _ref(name + "_PLAN.json", plan),
        "result": _ref(name + "/RESULT.json", result),
        "terminal": _ref(name + "/TERMINAL.json", terminal),
        "final": _ref(name + "_FINAL.receipt.json", final),
    }


ORDERED_NAME = "M5_FROZEN_NATIVE_SEQUENCE_READOUT_20261214_001"
ORDERED = _refs(
    ORDERED_NAME,
    "5758bcdfe144206aeb7d404972f9fdd0b19082b04b92299eaf990eb3e74a2ad8",
    "4c91b099d46c1b48704c7686705195afa43e1c45331f96f039fe41a04770f8fc",
    "b4924e91f6e6ba3ff9cc317d3de41c63d03c5a60a8c80ac8acf2e73fbccd7b37",
    "59c236401cfad30750fecfb15588457afa535870437712661efc7289d0afc65d",
)
ORDERED_FIT = _ref(ORDERED_NAME + "/FROZEN_FITS.json",
                   "2ea64900d05ae575e94b700ef15c9fa040f4e7c8bc0de6b79c75b54eb67ca6e3")
WARM_NAME = feature.NAME
WARM = {
    "plan": _ref(WARM_NAME + "_PLAN.json", "31d307a5b328f5a617e161c4573cbee3d3a77cd45f1441e8f4153285d84358f6"),
    "result": later.WARM_RESULT, "terminal": later.WARM_TERMINAL, "final": later.WARM_ARCHIVES["FINAL"],
}
NEWTON_NAME = feature.state_fit.NEWTON.name
NEWTON = {
    "plan": _ref(NEWTON_NAME + "_PLAN.json", "5f3964b6965276e3d83ccd5966f8100b7590b163b64395884129d18fde4946bb"),
    "result": feature.MATCHED_STATE_RESULT, "terminal": feature.MATCHED_STATE_TERMINAL,
    "final": _ref(NEWTON_NAME + "_FINAL.receipt.json",
                  "7d5b6883b26f945f9320149bc9422562c2aa87288b813b044f13a9d3d5f2bec8"),
}
FORM_NAME = "M5_FROZEN_TURN_ISSUE_PARITY_20261214_001"
FORM = _refs(
    FORM_NAME,
    "9ba7d2f7931acf2b53d5f7c594491c792f2ddea69c266d6ddce9a377963e45f6",
    "403973ebdfca7d1618f4c19d1c737fa2b0579438355a867801fef39702693de7",
    "88e233e1bbbd35f7d858b2f6597031c22a7a97e81d47c7576e2f44fa7afab11e",
    "601f30cd2df35c496d014b74c4295d35d448624777bbbc9ee12da2f4a7fa541f",
)


def _need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_SIDE_ISSUE_BINDINGS_" + detail)


def _completed(name, refs, *extra_members):
    plan = host.read(refs["plan"])
    result = host.read(refs["result"])
    terminal = host.read(refs["terminal"])
    proof = host.read(refs["final"])
    manifest_ref = proof["manifest"]
    manifest = host.read(manifest_ref, host.EVIDENCE / (name + "_FINAL.manifest.json"))
    _need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["source_unchanged"] is True and terminal["test_data_used"] is result["test_data_used"] is False
          and terminal["plan"] == result["plan"] == refs["plan"] and terminal["result"] == refs["result"]
          and terminal["claim"] == result["claim"], "EXACT_TERMINAL:" + name)
    members = manifest["members"]
    required = (refs["plan"], refs["result"], refs["terminal"], terminal["claim"], *extra_members)
    _need(proof["name"] == manifest["name"] == name and proof["plan"] == manifest["plan"] == refs["plan"]
          and proof["label"] == manifest["label"] == "FINAL" and proof["members_verified"] == len(members)
          and proof["independent_member_readback"] is proof["fsync_file_and_parent"] is True
          and proof["storage_scope"] == "local_3090" and proof["separate_disk"] is False
          and all(sum(all(member.get(key) == val for key, val in ref.items()) for member in members) == 1
                  for ref in required), "EXACT_FINAL_MEMBERS:" + name)
    return plan, result, manifest_ref


def _scaler_and_coefficients(stats, coefficients, width):
    mean, scale, coef = (np.asarray(value, dtype=np.float64)
                         for value in (stats["mean"], stats["scale"], coefficients))
    _need(mean.shape == scale.shape == (width,) and coef.shape == (width, len(TIMEFRAMES))
          and np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0.0).all()
          and np.isfinite(coef).all(), "FINITE_FROZEN_SCALER_AND_COEFFICIENTS")
    return coef


def _warm_vintage(warm, plan):
    geometry = warm["geometry"]
    columns = geometry["feature_columns"]
    _need(warm["source_unchanged"] is True and warm["native_training"] is False and warm["native_model_forwards"] == 0
          and geometry["schema_version"] == feature.features.SCHEMA
          and geometry["later_dev"] is geometry["pre_fit_normalization"] is geometry["target_fields_as_features"] is False
          and geometry["TEST_rows"] == 0 and geometry["feature_width"] == WARM_WIDTH
          and warm["matrix_shape"] == [geometry["rows"], WARM_WIDTH] == [feature.links.data.ROWS, WARM_WIDTH]
          and geometry["snapshot_width"] == 1378 and geometry["history_width"] == 1569
          and geometry["context_snapshot_aliases_removed"] == 75
          and geometry["same_clock_M5_snapshot_aliases_removed"] == 187
          and geometry["M5_alias_histories_retained_at_each_distinct_window"] is True
          and len(columns) == len(set(columns)) == WARM_WIDTH
          and geometry["feature_archive"] == plan["target_inputs"]["feature_archive"]
          and geometry["feature_snapshot"] == plan["target_inputs"]["feature_snapshot"],
          "EXACT_WARM_FEATURE_ALIAS_GEOMETRY")
    fold = warm["scores"]["folds"][FROZEN_FOLD]
    stats, witness, score = (fold[key] for key in ("fit_normalization", "fit", "scores"))
    coef = _scaler_and_coefficients(stats, fold["coefficients"], WARM_WIDTH)
    start, end = feature.links._axis(int(FROZEN_FOLD))
    _need(score["year"] == FROZEN_FOLD and score["test_data_used"] is False
          and score["fit_end_exclusive_ns"] == start - feature.links.PURGE_NS == CUTOFF_NS
          and score["score_start_ns"] == start and score["score_end_exclusive_ns"] == end - feature.links.PURGE_NS
          and stats["fit_rows"] == score["fit_rows"] == witness["fit_rows"] == WARM_ROWS
          and fold["matched_cold"]["identical_fasits_and_controls"] is True,
          "EXACT_WARM_2025_FOLD")
    gradients = _certified(witness, WARM_WIDTH)
    vintage = {"fit_fold": FROZEN_FOLD, "fit_rows": WARM_ROWS, "fit_end_exclusive_ns": CUTOFF_NS,
               "coefficients_sha256": feature.optimizer.coefficient_sha256(coef),
               "fit_normalization_sha256": hashlib.sha256(host.encoded(stats)).hexdigest(),
               "certified_gradient_inf_norm_by_timeframe": gradients}
    return fold, tuple(columns), vintage


def _certified(witness, width):
    heads = witness["heads"]
    _need(witness["feature_width"] == width and witness["solver"] == feature.optimizer.solver_contract()
          and witness["converged"] is True and np.isfinite(witness["certified_objective"])
          and set(heads) == set(TIMEFRAMES)
          and all(readout.paired._converged(witness, tf)
                  and 0 <= heads[tf]["normalized_gradient_inf_norm"] <= feature.optimizer.GRADIENT_TOLERANCE
                  for tf in TIMEFRAMES), "CERTIFIED_FIVE_HEADS")
    return {tf: heads[tf]["normalized_gradient_inf_norm"] for tf in TIMEFRAMES}


def _encoder_form(plan, result, capture, feature_archive):
    experiment = plan["experiment"]
    payload = plan["bound"]["payloads"]
    later_capture = capture["representations"]["LATER"]["ordered"]
    _need(result["original_b256_exact"] is result["separate_causal_issue_gathers_exact"]
          is result["all_causal_padded_rows_exact"] is True
          and result["fit_calls"] == result["native_fit_calls"] == result["outcome_fields_decoded"] == 0
          and result["payload_refs"] == payload
          and experiment["batch_rows"] == 256 and experiment["causal_output_slot"] == 0
          and experiment["timeframes"] == list(TIMEFRAMES) and experiment["frozen_vintage"] == FROZEN_FOLD
          and later_capture["shape"] == [readout.axes.COHORT_ROWS["LATER"], len(TIMEFRAMES), readout.WIDTH]
          and later_capture["dtype"] == "<f4" and payload["ordered_later"] == later_capture["file"]
          and payload["feature_archive"] == feature_archive, "EXACT_ARCHIVED_ENCODER_FORM")
    donor_ref = plan["bound"]["cache"]["donor"]["original"]["plan"]
    donor = host.read(donor_ref)
    _need(donor["inputs"]["feature_archive"] == feature_archive
          and plan["bound"]["cache"]["payloads"]["checkpoint"] == payload["checkpoint"],
          "EXACT_DONOR_ENCODER_REFS")
    return {"batch_rows": 256, "output_row": 0, "checkpoint": payload["checkpoint"],
            "normalization": donor["inputs"]["normalization"], "input_binding": donor["inputs"]["input_binding"],
            "donor_plan": donor_ref, "ordered_later": later_capture["file"]}


def load_frozen_components():
    """Load coefficient/table JSON and historical proof metadata without using any data or weight payload."""
    ordered_plan, ordered_result, ordered_manifest = _completed(ORDERED_NAME, ORDERED, ORDERED_FIT)
    warm_plan, warm, warm_manifest = _completed(WARM_NAME, WARM)
    _, newton, newton_manifest = _completed(NEWTON_NAME, NEWTON)
    form_plan, form, form_manifest = _completed(FORM_NAME, FORM)
    bound, capture = ordered_plan["bound"], ordered_plan["capture"]
    _need(ordered_result["frozen_fit"] == ORDERED_FIT
          and ordered_result["later"]["exact_archived_warm_and_reference_scores_replayed"] is True
          and ordered_result["later"]["later_fit_calls"] == 0 and ordered_result["fit_calls"] == 6
          and ordered_plan["TEST_authorized"] is ordered_plan["native_training_authorized"] is False
          and bound["warm_result"] == WARM["result"] and bound["warm_terminal"] == WARM["terminal"]
          and bound["warm_plan"] == WARM["plan"] and bound["warm_archives"]["FINAL"] == WARM["final"]
          and bound["state_result"] == warm_plan["frozen_state_result"] == NEWTON["result"]
          and warm_plan["frozen_state_terminal"] == NEWTON["terminal"]
          and ordered_plan["target_inputs"] == bound["train_inputs"] == warm_plan["target_inputs"]
          and warm_plan["target_queries_minutes"] == LEADS, "EXACT_ANCESTOR_AND_TARGET_BINDINGS")
    warm_fold, columns, vintage = _warm_vintage(warm, warm_plan)
    fitted = host.read(ORDERED_FIT)
    prepared = {"bindings": bound, "archived": {"frozen_feature_fit": vintage}}
    digest = readout.validate_frozen(prepared, fitted, capture["result"])
    _need(digest == ordered_result["later"]["fit_sha256"], "EXACT_ARCHIVED_SCORED_FIT")
    ordered_fit = fitted["fits"][FROZEN_FOLD]["ordered"]
    width = len(TIMEFRAMES) * readout.WIDTH
    _scaler_and_coefficients(ordered_fit["prefix"], ordered_fit["coefficients"], width)
    _certified(ordered_fit["fit"], width)
    _need(ordered_fit["prefix"]["rows"] == ordered_fit["fit"]["fit_rows"] == ORDERED_ROWS,
          "EXACT_ORDERED_2025_PREFIX")
    tables = readout.model.frozen_later_tables(newton)
    form_binding = _encoder_form(form_plan, form, capture, warm["geometry"]["feature_archive"])
    binding = {
        "schema_version": SCHEMA, "frozen_vintage": FROZEN_FOLD, "timeframes": list(TIMEFRAMES),
        "query_minutes": [LEADS[tf] for tf in TIMEFRAMES],
        "ordered": {**ORDERED, "fit": ORDERED_FIT, "manifest": ordered_manifest, "fit_document_sha256": digest},
        "warm": {**WARM, "manifest": warm_manifest, "frozen_fold": vintage,
                 "feature_columns_sha256": canonical_json_sha256(list(columns))},
        "newton": {**NEWTON, "manifest": newton_manifest},
        "encoder_form": {**FORM, **form_binding, "manifest": form_manifest},
    }
    return {"warm_fold": warm_fold, "ordered_fit": ordered_fit, "tables": tables,
            "feature_columns": columns, "binding": deepcopy(binding)}
