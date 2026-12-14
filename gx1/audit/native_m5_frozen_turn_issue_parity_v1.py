"""Exact pre-TEST CUDA witness for single-issue frozen M15 first-turn inference."""

import time
from pathlib import Path

import numpy as np

from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as axes_owner
from gx1.audit import native_m5_frozen_sequence_cache_v1 as cache
from gx1.audit import native_m5_frozen_sequence_readout_run_v1 as capture
from gx1.audit import native_m5_turn_quiet_readout_run_v1 as readout
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
from gx1.features import htf_features as htf


host = readout.host
BATCH = 256
WITNESS_SLOTS = (0, 127, 255)
CAUSAL_OUTPUT_SLOT = 0
MAX_FORWARDS = 1 + 3 * len(WITNESS_SLOTS)
FIRST_LATER_ISSUE_NS = 1767308700000000000
LATER = "LATER"
ORDERED = "ordered"
STATE_KEYS = ("issue_ns", "source_rows", *reference.CURRENT_KEYS)
M15 = reference.TIMEFRAMES.index("M15")
CURVE_FIELDS = (
    "logit", "probability", "own_state_logit", "own_state_probability",
    "prefix_prior_logit", "prefix_prior_probability",
)
READOUT_PLAN = readout.frozen_io.ref(
    readout.NAME + "_PLAN.json", "760ebb72c360e45be855562bd22187758c955e2ab1ee869726f83ff75eb95cc7",
)
READOUT_TERMINAL = readout.frozen_io.ref(
    readout.NAME + "/TERMINAL.json", "17f3a5b1b43564a1bb53e52a04e45c7b5d559d1634a150310aa1d3aad29df60e",
)
READOUT_FINAL = readout.frozen_io.ref(
    readout.NAME + "_FINAL.receipt.json", "aded854316eb6a7e3491aa6c956c1535b85929e922de8bda15a81ca4bdb98710",
)
FROZEN_FIT = readout.frozen_io.ref(
    readout.NAME + "/FROZEN_FITS.json", "686e86edf47fb36228cd12ea27a7efa6d9fc5421ac39e16c2f25f066ce302b55",
)
SOURCES = (
    *cache.SOURCES,
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_frozen_turn_issue_predict_v1.py",
    "gx1/audit/native_m5_frozen_turn_issue_parity_v1.py",
    "tests/test_native_m5_frozen_turn_issue_parity_v1.py",
)


def _need(condition, code):
    if not condition:
        raise ValueError("FROZEN_M15_ISSUE_PARITY_" + code)


def bindings():
    """Pin only the five admitted physical payloads and their metadata sources."""
    plan = host.read(READOUT_PLAN)
    inputs = plan["inputs"]
    bound_cache = cache.bindings()
    return {
        "cache": bound_cache,
        "readout_plan": READOUT_PLAN,
        "readout_terminal": READOUT_TERMINAL,
        "readout_FINAL": READOUT_FINAL,
        "later_state_result": inputs["later_result"],
        "later_state_terminal": inputs["later_terminal"],
        "later_state_FINAL": inputs["later_FINAL"],
        "payloads": {
            "feature_archive": bound_cache["payloads"]["features"],
            "checkpoint": bound_cache["payloads"]["checkpoint"],
            "ordered_later": inputs["capture"]["representations"][LATER][ORDERED]["file"],
            "later_current_state": inputs["later_target"],
            "frozen_fit": FROZEN_FIT,
        },
    }


def _archive_member(receipt, plan, *refs):
    proof = host.read(receipt)
    manifest = host.read(proof["manifest"])
    _need(proof["label"] == manifest["label"] == "FINAL"
          and proof["name"] == manifest["name"]
          and proof["plan"] == manifest["plan"] == plan
          and proof["members_verified"] == len(manifest["members"])
          and proof["independent_member_readback"] is proof["fsync_file_and_parent"] is True
          and all(sum(all(member.get(key) == value for key, value in ref.items())
                      for member in manifest["members"]) == 1 for ref in refs),
          "EXACT_FINAL_MANIFEST_MEMBERS")


def prepare(bound):
    """Authenticate the cache and state contracts without opening numerical payloads."""
    _need(bound == bindings(), "EXACT_INPUT_ALLOWLIST")
    prepared_cache = cache.prepare(bound["cache"])
    scope = cache.contract(prepared_cache)
    plan = host.read(bound["readout_plan"])
    end = host.read(bound["readout_terminal"])
    inputs = plan["inputs"]
    _need(end["plan"] == READOUT_PLAN and end["status"] == "COMPLETE" and end["exit_code"] == 0
          and end["source_unchanged"] is True and end["test_data_used"] is False,
          "COMPLETED_FROZEN_FIT")
    _archive_member(bound["readout_FINAL"], READOUT_PLAN, FROZEN_FIT, READOUT_TERMINAL, end["result"])
    bound_capture = capture.capture_binding()
    captured = host.read(bound_capture["result"])
    capture_plan = host.read(captured["plan"])
    matrix = bound_capture["representations"][LATER][ORDERED]
    cohort = bound_capture["cohorts"][LATER]
    _need(bound_capture == inputs["capture"] and capture_plan["bound"] == bound["cache"]
          and capture_plan["capture"] == scope and scope["batch_rows"] == BATCH
          and scope["timeframes"] == list(reference.TIMEFRAMES)
          and matrix["shape"] == [cohort["rows"], len(reference.TIMEFRAMES), 128]
          and matrix["dtype"] == "<f4" and matrix["file"] == bound["payloads"]["ordered_later"],
          "EXACT_FROZEN_ORDERED_CAPTURE")
    _archive_member(bound_capture["archives"]["FINAL"], captured["plan"], bound_capture["result"], matrix["file"])

    state = host.read(bound["later_state_result"])
    state_end = host.read(bound["later_state_terminal"])
    state_meta = state["target_archive"]
    _archive_member(bound["later_state_FINAL"], state["plan"], bound["later_state_result"], state_meta["arrays"])
    expected_axes = {key: cohort[key] for key in ("rows", "issue_ns_sha256", "source_rows_sha256")}
    _need(state_end["result"] == bound["later_state_result"] and state["plan"] == state_end["plan"]
          and state["claim"] == state_end["claim"] and state_end["status"] == "COMPLETE"
          and state_end["exit_code"] == 0 and state_end["source_unchanged"] is True
          and state["test_data_used"] is state_end["test_data_used"] is False
          and state["fit_calls"] == state["native_forwards"] == 0
          and state_meta["arrays"] == bound["payloads"]["later_current_state"] and state["capture_axis"] == expected_axes
          and state["coverage"]["exact_native_query_parity"] is True
          and state["coverage"]["exclusive_month_cutoffs"] is True, "EXACT_CAUSAL_STATE_ARCHIVE")
    headers = state_meta["array_headers"]
    for key in STATE_KEYS:
        want_shape, want_dtype = (([cohort["rows"]], "<i8") if key in STATE_KEYS[:2]
                                 else ([cohort["rows"], len(reference.TIMEFRAMES)], "|b1"))
        _need(headers[key]["shape"] == want_shape and headers[key]["dtype"] == want_dtype,
              "CAUSAL_STATE_HEADER:" + key)
    _need(all(headers[key]["sha256"] == cohort[key + "_sha256"] for key in STATE_KEYS[:2]),
          "EXACT_ARCHIVED_CURRENT_STATE_CLOCK")
    return {"bound": bound, "cache": prepared_cache, "capture_scope": scope, "ordered_later": matrix,
            "axis": expected_axes, "state": state_meta, "readout_inputs": inputs,
            "readout_claim": end["claim"], "runtime": captured["runtime"]}


def contract(prepared):
    return {
        "batch_rows": BATCH, "cohort": LATER, "original_packet": [0, BATCH],
        "first_issue_ns": FIRST_LATER_ISSUE_NS, "witness_slots": list(WITNESS_SLOTS),
        "causal_output_slot": CAUSAL_OUTPUT_SLOT, "timeframes": list(reference.TIMEFRAMES),
        "hypothesis": "B256 with only one issue repeated gives exact archived ordered latent and F64 M15 curve.",
        "original_replay": "Require bitwise reproduction of the entire original B256 tensor before comparison.",
        "causal_shape": "One issue copied to all 256 rows; take the first output; repeat once per witness.",
        "descriptive_shape": "B1, same issue, zero acceptance authority.",
        "comparison": "Exact bytes, with no tolerance. Unknown M15 starting direction has no curve.",
        "causal_state_keys": list(STATE_KEYS),
        "feature_source_cutoff_ns": prepared["cache"]["axes"]["snapshot_axes"]["issue_end_ns"],
        "current_state_source_cutoff_ns": readout.later.UPPER_NS,
        "m15_horizons_minutes": list(reference.HORIZONS), "max_native_forwards": MAX_FORWARDS,
        "device": prepared["capture_scope"]["device"],
        "max_reserved_bytes": prepared["capture_scope"]["max_reserved_bytes"],
        "frozen_vintage": readout.LAST, "fit_authorized": False, "test_data_used": False,
    }


def _bitwise(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def _only_issue(raw, slot):
    _need(slot in WITNESS_SLOTS and raw and all(a.shape[0] == BATCH for a in raw.values()), "EXACT_SOURCE_PACKET")
    one = {key: value[slot:slot + 1] for key, value in raw.items()}
    padded = {key: np.repeat(value, BATCH, axis=0) for key, value in one.items()}
    return one, padded


def _delta(expected, actual):
    _need(expected.dtype == actual.dtype and expected.shape == actual.shape
          and np.isfinite(expected).all() and np.isfinite(actual).all(), "FINITE_MATCHED_COMPARISON")
    delta = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    return {"bitwise_equal": _bitwise(expected, actual), "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean())}


def _curve_compare(expected, actual, known):
    if not known:
        _need(expected["status"] == actual["status"] == "UNKNOWN_START_DIRECTION"
              and all(expected[key] is actual[key] is None for key in (*CURVE_FIELDS, "eta")),
              "NO_CURVE_ON_UNKNOWN_DIRECTION")
        return None
    _need(expected["status"] == actual["status"] == "OK"
          and all(expected[key].shape == actual[key].shape == (len(reference.HORIZONS),)
                  and expected[key].dtype == actual[key].dtype == np.float64 for key in CURVE_FIELDS),
          "EXACT_288_POINT_M15_CURVE")
    parts = {key: _delta(expected[key], actual[key]) for key in CURVE_FIELDS}
    parts["eta"] = _delta(np.asarray([expected["eta"]], dtype=np.float64),
                          np.asarray([actual["eta"]], dtype=np.float64))
    return {"bitwise_equal": all(value["bitwise_equal"] for value in parts.values()), "fields": parts}


def _compare_slot(slot, archived, padded, repeated, b1, state, fit_cell, forecast):
    known = state["direction_known"]
    args = (state["state_code"], known, state["current_up"], fit_cell)
    archived_curve = forecast(archived, *args)
    padded_one = padded[CAUSAL_OUTPUT_SLOT:CAUSAL_OUTPUT_SLOT + 1]
    padded_curve = forecast(padded_one, *args)
    b1_curve = forecast(b1, *args)
    padded_delta = _delta(archived, padded_one)
    repeat_delta = _delta(padded, repeated)
    padded_curve_delta = _curve_compare(archived_curve, padded_curve, known)
    padded_exact = (padded_delta["bitwise_equal"] and repeat_delta["bitwise_equal"]
                    and (padded_curve_delta is None or padded_curve_delta["bitwise_equal"]))
    return {
        "slot": slot, **state, "causal_padded_row_exact": padded_exact,
        "forecast_status": archived_curve["status"],
        "padded_latent_vs_archive": padded_delta,
        "padded_repeat_latents": repeat_delta,
        "padded_curve_vs_archive": padded_curve_delta,
        "B1_latent_vs_archive_descriptive": _delta(archived, b1),
        "B1_curve_vs_archive_descriptive": _curve_compare(archived_curve, b1_curve, known),
    }


def _clock_witness(provider, issue, rows):
    _need(np.array_equal(provider.bar_start_ns[rows] + features.BAR_NS, issue)
          and np.array_equal(provider.issue_ns[rows], issue)
          and provider.input_ready[rows].all(), "RAW_PACKET_M5_CLOSE_AND_READINESS")
    digest = cache.donor.links.data._digest
    result = {}
    for tf in reference.TIMEFRAMES:
        tails = provider.tf_tails[tf][rows]
        closed = provider.tf_times[tf][tails] + int(htf.MULTI_TF_SHIFT[tf].value)
        _need((tails >= features.WINDOWS[tf] - 1).all() and (closed <= issue).all(), "CAUSAL_TF_TAIL:" + tf)
        result[tf] = {"tail_close_ns_sha256": digest(closed), "max_age_ns": int((issue - closed).max())}
    return result


def _read_witness(prepared, provider):
    axis = axes_owner.axes(provider, prepared["cache"]["axes"])[LATER]
    full_issue, full_rows = axis["issue_ns"], axis["source_rows"]
    payloads = prepared["bound"]["payloads"]
    _need(len(full_issue) == prepared["axis"]["rows"] and full_issue[0] == FIRST_LATER_ISSUE_NS
          and full_issue[BATCH - 1] < readout.later.MONTH_EDGES[1], "EXACT_FIRST_FULL_JANUARY_PACKET")
    saved = readout.frozen_io.load_arrays(payloads["later_current_state"], prepared["state"]["array_headers"], STATE_KEYS)
    _need(np.array_equal(saved["issue_ns"], full_issue) and np.array_equal(saved["source_rows"], full_rows),
          "EXACT_PROVIDER_STATE_FULL_COHORT_AXES")
    pick = list(WITNESS_SLOTS)
    states = {key: saved[key][pick] for key in reference.CURRENT_KEYS}
    code = reference.own_state(states, M15)
    state_rows = [{"issue_ns": int(full_issue[slot]), "source_row": int(full_rows[slot]),
                   "state_code": int(code[i]), "direction_known": bool(states["current_direction_known"][i, M15]),
                   "current_up": bool(states["current_up"][i, M15])} for i, slot in enumerate(WITNESS_SLOTS)]
    descriptor = prepared["ordered_later"]
    path = Path(descriptor["file"]["path"])
    _need(host.file_ref(path) == descriptor["file"], "EXACT_ARCHIVED_ORDERED_BYTES")
    archived = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        _need(list(archived.shape) == descriptor["shape"] and archived.dtype.str == descriptor["dtype"]
              and archived.flags.c_contiguous and not archived.flags.writeable, "EXACT_ORDERED_CACHE_HEADER")
        original = np.array(archived[:BATCH], copy=True, order="C")
        _need(np.isfinite(original).all(), "FINITE_ARCHIVED_LATENT")
    finally:
        archived._mmap.close()
    return full_issue[:BATCH], full_rows[:BATCH], state_rows, original


def measure(prepared, live):
    """Execute the fixed no-fit probe within an exactly admitted capped CUDA worker."""
    import torch

    from gx1.audit.native_m5_frozen_turn_issue_predict_v1 import forecast

    began = time.monotonic()
    scope = contract(prepared)
    _need(not torch.cuda.is_initialized(), "NO_CUDA_CONTEXT_BEFORE_GUARD")
    _need(all(live[key] == prepared["runtime"][key] for key in ("gpu", "library_versions")),
          "EXACT_QUALIFIED_CUDA_NUMERIC_RUNTIME")
    donor = prepared["cache"]["donor"]
    donor_owner, measured = cache.donor, cache.measured
    provider = donor_owner.cache.load_snapshot(donor["bound"]["rolling"]["feature_snapshot"])
    _need(provider.input_binding(donor["docs"]["normalization"]) == donor["docs"]["input_binding"],
          "EXACT_ORIGINAL_DONOR_NORMALIZATION")
    issue, rows, current, archived = _read_witness(prepared, provider)
    causal_clock = _clock_witness(provider, issue, rows)
    raw = provider.gather(rows, max_rows=BATCH)
    raw_digest = measured._digests(raw)
    payloads = prepared["bound"]["payloads"]
    frozen = host.read(payloads["frozen_fit"])
    _need(frozen["claim"] == prepared["readout_claim"]
          and readout.validate_frozen(frozen, READOUT_PLAN, prepared["readout_inputs"]),
          "EXACT_CONVERGED_READOUT_FIT")
    fit_cell = frozen["fits"][readout.LAST]
    counts = 0

    def count_forward(_module, _args):
        nonlocal counts
        counts += 1
        _need(counts <= MAX_FORWARDS, "EXACT_FORWARD_BUDGET")

    with measured.frozen_eval.no_training():
        model = donor_owner._restore(donor)
        measured.cuda_owner.future_cuda_seed_and_runtime(
            {"recipe": {"seed": donor["plan"]["seed"]}, "metadata": {"runtime": live}})
        device = torch.device(scope["device"])
        model.to(device)
        torch.cuda.synchronize(device)
        before = donor_owner.legacy.cuda_state(model)
        _need(before["state"] == donor["checkpoint_receipt"]["proof"]["model_state"]
              and before["grad_none"] and not any(before["modes"].values())
              and all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
              "EXACT_FROZEN_CUDA_CHECKPOINT")
        with torch.inference_mode(), model.backbone.register_forward_pre_hook(count_forward):
            def run(packet):
                return measured._forward(model, packet, device, old_head=False)[0]

            reproduced = run(raw)
            _need(_bitwise(archived, reproduced), "FRESH_ORIGINAL_B256_DIFFERS_FROM_ARCHIVE")
            slots = []
            for slot, state in zip(WITNESS_SLOTS, current):
                one, padded = _only_issue(raw, slot)
                direct = provider.gather(rows[slot:slot + 1], max_rows=1)
                _need(measured._digests(direct) == measured._digests(one), "EXACT_SEPARATE_CAUSAL_ISSUE_GATHER")
                padded_before = measured._digests(padded)
                candidate, repeat, descriptive = run(padded), run(padded), run(direct)
                _need(measured._digests(padded) == padded_before, "UNMUTATED_PADDED_PACKET")
                slots.append(_compare_slot(slot, archived[slot:slot + 1], candidate, repeat, descriptive,
                                           state, fit_cell, forecast))
        _need(donor_owner.legacy.cuda_state(model) == before, "UNMUTATED_MODEL_RNG_AND_MODES")
    _need(counts == MAX_FORWARDS and measured._digests(raw) == raw_digest, "EXACT_FORWARDS_AND_RAW_PACKET")
    all_exact = all(slot["causal_padded_row_exact"] for slot in slots)
    known = sum(slot["direction_known"] for slot in slots)
    digest = donor_owner.links.data._digest
    return {
        "original_b256_exact": True, "all_causal_padded_rows_exact": all_exact,
        "known_m15_direction_rows": known, "m15_curve_parity_qualified": bool(all_exact and known),
        "witness_slots": list(WITNESS_SLOTS), "slots": slots,
        "raw_packet_hashes": raw_digest, "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(rows),
        "archive_packet_latent_sha256": digest(archived), "causal_feature_clocks": causal_clock,
        "separate_causal_issue_gathers_exact": True,
        "native_forwards": counts, "fit_calls": 0, "native_fit_calls": 0,
        "outcome_fields_decoded": 0, "causal_state_keys": list(STATE_KEYS),
        "payload_refs": payloads, "test_data_used": False,
        "exact_unchanged_model_RNG_modes_and_raw_inputs": True, "seconds": time.monotonic() - began,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
