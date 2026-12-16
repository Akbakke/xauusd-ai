"""Measure the certified, next-unstarted H1 side support on the native TRAIN cohort."""

import numpy as np

from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
from gx1.contracts import native_future_state_provider_hlc_v1 as provider
from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control


ROWS, BATCH, PACKETS, TAIL = 354550, 96, 3694, 22
TF, H1 = "H1", objective.TIMEFRAMES.index("H1")
LOWER_NS, UPPER_NS = provider.ALL_TF_TRAIN_LOWER_NS, provider.TRAIN_UPPER_NS
AXES = ("issue_ns", "source_rows")
ROLE = "joint_train_truth"
MEMBERS = (*AXES, *(f"state__{key}" for key in joint.JOINT_STATE_KEYS))
CLASSES = ("DOWN", "UP", "QUIET", "ACTIVE_side_UNKNOWN", "activity_UNKNOWN")
DATA = "M5_JOINT_STATE_PATH_DATA_20261208_001"
TERMINAL = control.pin(DATA + "/TERMINAL.json", "f27de1bbb78eaf569a1356f79aa7ab51b4609feb2a62aec4bf7127e8b9000198")


def _need(ok, reason):
    if not ok:
        raise ValueError("WHOLE_H1_SUPPORT_" + reason)


def bindings():
    """Bind the already qualified TRAIN joint50 archive before any array opens."""
    sci, _ = control.control_metadata()
    refs = sci["inputs"]
    term = host.read(TERMINAL)
    result = host.read(term["result"])
    outputs = result["outputs"]
    roles = ("task_contract", "target_certificate", "fit_statistics")
    _need(term["status"] == "COMPLETE" and term["exit_code"] == 0 and term["source_unchanged"] is True
          and term["test_data_used"] is result["test_data_used"] is result["training_performed"] is False
          and term["plan"] == result["plan"] and term["claim"] == result["claim"]
          and result["complete"] is result["data_qualified"] is result["model_ready"] is True
          and result["SCORE_rows"] == 0 and result["all_input_bookends"] is True
          and outputs["joint_targets"] == refs["target_arrays"]
          and all(outputs[key] == refs[key] for key in roles), "COMPLETE_SCI005_JOINT_TRAIN_DATA")
    task, certificate, stats = joint.require_joint_model_data(*(host.read(refs[key]) for key in roles))
    state_ref = task["source_refs"]["state_dataset"]
    state = host.read(state_ref)
    observation = provider.require_all_tf_provider_hlc_certificate_ref(task["state_observation_certificate_ref"])
    observation_ref = {key: observation[key] for key in ("path", "sha256")}
    bases = host.read(observation_ref)
    fit = stats["state_prior"]["per_task"]
    h1_prior = {key: fit[key][TF] for key in ("activity", "side")}
    archived = stats["prefit_batch_support"]
    batch_counts = {key: [row[H1] for row in archived["state_known_counts_by_batch"][key]] for key in ("A", "C", "S")}
    _need(state["arrays"] == task["source_refs"]["state_arrays"]
          and state["cutoff_ns"] == UPPER_NS and state["model_input"] is False
          and state["contract"] == task["observation_contracts"]["TRAIN"]
          and state["native_manifest"] == refs["native_manifest"]
          and state["target_observation_certificate_ref"] == observation
          and state["TRAIN_issue_ns_sha256"] == task["issue_ns_sha256"]
          and bases["target_contract_sha256"] == observation["target_contract_sha256"]
          and bases["source_bindings"] == provider.ALL_TF_SOURCE_BINDINGS
          and bases["scope"] == "original_whole_TRAIN_all_five_TF_observations_only"
          and bases["issue_ns_sha256"] == task["issue_ns_sha256"] and bases["fold_upper_ns"] == UPPER_NS
          and task["lower_ns"] == LOWER_NS and task["fit_cutoff_ns"] == UPPER_NS
          and task["rows"] == certificate["rows"] == stats["rows"] == archived["rows"] == ROWS
          and archived["batch_rows"] == BATCH and archived["batches"] == PACKETS and archived["tail_rows"] == TAIL
          and certificate["TEST_rows"] == stats["TEST_rows"] == 0 and stats["SCORE_statistics"] is False
          and all(task[key + "_sha256"] == sci["metadata"]["model_contract"]["price_fact_task_contract"][key + "_sha256"]
                  for key in AXES), "EXACT_WHOLE_H1_MODALITY_AND_COHORT")
    inputs = {ROLE: outputs["joint_targets"]}
    metadata = {"array_headers": certificate["array_headers"], "observation_contracts": task["observation_contracts"],
                "observation_certificate": observation, "axis_proof": {key: task[key + "_sha256"] for key in AXES},
                "h1_prior": h1_prior, "h1_class_counts": {key: certificate["state_counts"][key][H1] for key in ("A", "C", "S")},
                "h1_known_per_batch": batch_counts}
    parents = [control.CONTROL[key] for key in ("plan", "terminal", "manifest", "archive_receipt")]
    parents.extend([TERMINAL, term["result"], term["plan"], *(refs[key] for key in roles),
                    state_ref, observation_ref, refs["native_manifest"]])
    prepare(inputs, metadata)
    return inputs, metadata, parents


def prepare(inputs, metadata):
    """Reject widened or stale archive bindings before opening a payload."""
    _need(set(inputs) == {ROLE} and host.typed(inputs[ROLE]) == host.EVIDENCE / DATA / "JOINT_TARGETS.npz",
          "EXACT_TRAIN_PAYLOAD_ROLE")
    _need(set(metadata) == {"array_headers", "observation_contracts", "observation_certificate", "axis_proof",
                            "h1_prior", "h1_class_counts", "h1_known_per_batch"}, "METADATA_ROLES")
    headers = metadata["array_headers"]
    _need(set(headers) == {*MEMBERS, "target_atr", "target_mask", "target_available_ns"}
          and headers["state__issue_ns"] == headers["issue_ns"]
          and all(headers[key]["dtype"] == "<i8" and headers[key]["shape"] == [ROWS]
                  and headers[key]["sha256"] == metadata["axis_proof"][key] for key in AXES)
          and len(metadata["h1_known_per_batch"]["S"]) == PACKETS
          and ROWS == (PACKETS - 1) * BATCH + TAIL, "TRAIN_HEADERS_AND_SCHEDULE")
    provider.require_all_tf_provider_hlc_certificate_ref(metadata["observation_certificate"])


def _support(starts, masks):
    def cell(mask):
        with_start = mask & (starts >= 0)
        repetitions = np.unique(starts[with_start], return_counts=True)[1]
        rows = int(mask.sum())
        return {"rows": rows, "rows_without_target_start": rows - int(repetitions.sum()),
                "unique_target_bars": len(repetitions),
                "repeated_rows_beyond_first_per_bar": int(repetitions.sum()) - len(repetitions),
                "max_rows_per_bar": int(repetitions.max()) if len(repetitions) else 0}

    return {name: cell(mask) for name, mask in masks.items()}


def _analyze(arrays, metadata):
    issue, source = (arrays[key] for key in AXES)
    _need(LOWER_NS <= issue[0] <= issue[-1] < UPPER_NS
          and np.all(issue[1:] > issue[:-1]) and source[0] >= 0 and np.all(source[1:] > source[:-1])
          and all(digest(arrays[key]) == metadata["axis_proof"][key] for key in AXES)
          and np.array_equal(issue, arrays["state__issue_ns"]), "EXACT_NATURAL_TRAIN_AXIS")
    truth = {key: arrays["state__" + key] for key in joint.JOINT_STATE_KEYS}
    truth["target_observation_certificate_ref"] = metadata["observation_certificate"]
    canonical = objective._joint_state_path_masks(
        truth, rows=ROWS, fold_upper_ns=UPPER_NS,
        observation_contracts=metadata["observation_contracts"], observation_role="TRAIN",
    )
    starts, ends, mature, active, up, nominal, complete, observed = (
        truth[key][:, H1] for key in ("target_start_ns", "validity_ns", "mature", "activity", "side_up",
                                     "nominal_complete", "state_window_complete", "provider_hlc_observed")
    )
    a, c, side = (canonical[key][:, H1] for key in ("A", "C", "S"))
    _need(np.array_equal(observed, mature) and not np.any(side & ~observed)
          and np.all(starts[1:][mature[1:] & mature[:-1]] >= starts[:-1][mature[1:] & mature[:-1]]),
          "MATURE_H1_PROVIDER_OBSERVATION")
    classes = dict(zip(CLASSES, (side & ~up, side & up, a & ~active, a & active & ~side, ~a), strict=True))
    counts = {"A": [int((a & ~active).sum()), int((a & active).sum())],
              "C": [int((c & ~side).sum()), int((c & side).sum())],
              "S": [int(classes[name].sum()) for name in ("DOWN", "UP")]}
    _need(counts == metadata["h1_class_counts"]
          and sum(int(mask.sum()) for mask in classes.values()) == ROWS, "EXACT_NATIVE_H1_CLASS_SUPPORT")
    aggregate = _support(starts, {**classes, "mature": mature, "activity_known": a, "side_known": side,
                                  "nominal_complete_side": side & nominal, "state_window_complete_side": side & complete,
                                  "provider_side_without_state_window_complete": side & ~complete})
    for key, mask in (("activity", a), ("side", side)):
        archived = metadata["h1_prior"][key]
        cell = aggregate[key + "_known"]
        _need(archived["count"] == cell["rows"] and archived["unique_target_starts"] == cell["unique_target_bars"]
              and archived["mask_sha256"] == digest(np.ascontiguousarray(mask)), "ARCHIVED_PRIOR_SUPPORT:" + key)

    offsets = np.arange(0, ROWS, BATCH)
    for key, mask in (("A", a), ("C", c), ("S", side)):
        _need(np.add.reduceat(mask, offsets, dtype=np.int64).tolist() == metadata["h1_known_per_batch"][key],
              "ARCHIVED_BATCH_SUPPORT:" + key)
    down, ups = (np.add.reduceat(classes[name], offsets, dtype=np.int64) for name in ("DOWN", "UP"))
    mixed = (down > 0) & (ups > 0)
    eligible = np.flatnonzero(mixed[:-1])
    _need(len(eligible) >= 2, "TWO_FULL_B96_MIXED_WITNESSES")
    empty = np.flatnonzero((down[:-1] + ups[:-1]) == 0)

    def witness(batch):
        left = batch * BATCH
        stop = min(left + BATCH, ROWS)
        take = slice(left, stop)
        return {"canonical_batch": batch, "train_offset_start": left, "train_offset_stop_exclusive": stop,
                "first_issue_ns": int(issue[left]), "last_issue_ns": int(issue[stop - 1]),
                "first_source_row": int(source[left]), "last_source_row": int(source[stop - 1]),
                "issue_ns_sha256": digest(np.ascontiguousarray(issue[take])),
                "source_rows_sha256": digest(np.ascontiguousarray(source[take])),
                "support": _support(starts[take], {name: mask[take] for name, mask in classes.items()}),
                "known_both_sides": bool(mixed[batch])}

    starts_both = np.intersect1d(starts[classes["DOWN"]], starts[classes["UP"]])
    return {"rows": ROWS, "timeframe": TF, "tf_index": H1, "target_output": "side_logits",
            "target_mask": "state__side_known", "target_label": "state__side_up",
            "target_observation_contract_sha256": metadata["observation_certificate"]["target_contract_sha256"],
            "support": aggregate, "unique_target_bars_both_side_labels": len(starts_both),
            "axis_proof": metadata["axis_proof"],
            "clock": {"fold_upper_ns": UPPER_NS, "known_side_first_target_start_ns": int(starts[side].min()),
                      "known_side_last_target_close_ns": int(ends[side].max()),
                      "known_side_shortest_wait_to_bar_start_ns": int((starts[side] - issue[side]).min()),
                      "known_side_longest_wait_to_bar_start_ns": int((starts[side] - issue[side]).max()),
                      "all_present_H1_starts_at_or_after_issue": True, "all_known_H1_closes_strictly_before_fold": True},
            "batch_rows": BATCH, "batches": PACKETS, "tail_rows": TAIL, "mixed_full_batches": len(eligible),
            "batches_without_certified_side": int(((down + ups) == 0).sum()),
            "earliest_mixed_full_batch": witness(int(eligible[0])),
            "second_earliest_mixed_full_batch": witness(int(eligible[1])),
            "earliest_empty_full_batch": witness(int(empty[0])) if len(empty) else None,
            "final_tail": witness(PACKETS - 1),
            "reference_P_UP_given_certified_side": metadata["h1_prior"]["side"]["probabilities"][1],
            "fit_calls": 0, "model_forwards": 0, "optimizer_updates": 0, "score_calls": 0, "test_data_used": False}


def measure(inputs, metadata, guard):
    """Read only authenticated label members under the runner's exact role guard."""
    _need(guard["enabled"] is True and not guard["physical_payload_opens"] and not guard["denied_attempts"],
          "GUARDED_PREPAYLOAD_ENTRY")
    prepare(inputs, metadata)
    binding = inputs[ROLE]
    guard["active_inputs"] = [binding["path"]]
    try:
        arrays = decode_selected(binding, metadata["array_headers"], MEMBERS)
    finally:
        guard["active_inputs"] = []
    _need(set(guard["physical_payload_opens"]) == {binding["path"]} and not guard["denied_attempts"],
          "ONLY_JOINT_TRAIN_TRUTH_PAYLOAD")
    return _analyze(arrays, metadata)
