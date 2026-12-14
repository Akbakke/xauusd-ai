"""No-update CUDA throughput and parity measurements for the exact frozen native donor."""

import time

import numpy as np

from gx1.audit import native_m5_frozen_sequence_probe_v1 as probe
from gx1.audit import native_m5_low_adverse_frozen_eval_v1 as frozen_eval
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as cuda_owner
from gx1.contracts.native_m5_first_hit_opportunity_execution_v1 import EVAL_BATCH_ROWS


h = probe.host
CPU_ROOT = h.EVIDENCE / "M5_FROZEN_NATIVE_SEQUENCE_PROBE_20261214_002"
CPU_RESULT = probe.pinned(CPU_ROOT / "RESULT.json", "fc0c68b0c2434b3a373f465f10a429922e2b5dd60e9fbade644b2705f4283244")
CPU_TERMINAL = probe.pinned(CPU_ROOT / "TERMINAL.json", "3a29caa8fa483fce797af733449ee62bc708e5189f044e223d40e2a6f0da14b8")
PAIR_REPEATS = 2
MAX_FORWARDS = 1 + 2 * PAIR_REPEATS * 2
SOURCES = tuple(dict.fromkeys((
    *probe.SOURCES,
    "gx1/audit/native_m5_frozen_sequence_cuda_measure_v1.py",
    "gx1/audit/native_m5_low_adverse_frozen_eval_v1.py",
    "gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py",
)))


def _need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_NATIVE_SEQUENCE_CUDA_" + detail)


def _cpu_witness(prepared):
    terminal, result = h.read(CPU_TERMINAL), h.read(CPU_RESULT)
    _need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["result"] == CPU_RESULT and terminal["claim"] == result["claim"]
          and terminal["plan"] == result["plan"]
          and terminal["test_data_used"] is result["test_data_used"] is False
          and result["original_fit_cutoff_ns"] == prepared["spec"]["fit_cutoff_ns"]
          and result["reference_2022_rows"] == result["rolling_2023_rows"]
          == prepared["plan"]["schedule"]["readout_batch_rows"]
          and result["timeframes"] == list(probe.links.TIMEFRAMES)
          and result["same_cpu_original_head_replay_bit_exact"] is True
          and result["same_cpu_rolling_repeat_bit_exact"] is True
          and result["exact_unchanged_model_and_input"] is True
          and result["fit_calls"] == result["normalization_fits"] == result["optimizer_constructions"] == 0,
          "EXACT_ACCEPTED_CPU_WITNESS")
    original = h.read(terminal["plan"])
    _need(original["bound"] == prepared["bound"] and original["fit_authorized"] is False,
          "SAME_CHECKPOINT_AND_PAYLOADS")
    return result


def contract(prepared):
    """Pure metadata; binds both batch shapes, the CPU evidence and the forward count."""
    witness = _cpu_witness(prepared)
    batch = witness["reference_2022_rows"]
    _need(type(batch) is int and 0 < batch < EVAL_BATCH_ROWS, "DISTINCT_NATIVE_BATCH_SHAPES")
    return {
        "schema_version": "gx1_frozen_native_sequence_cuda_measure_v1",
        "cpu_result": CPU_RESULT, "cpu_terminal": CPU_TERMINAL,
        "reference_2022_head_rows": batch, "rolling_batch_rows": [batch, EVAL_BATCH_ROWS],
        "ordered_and_anchored_reversed_repeats_per_shape": PAIR_REPEATS,
        "max_native_forwards": MAX_FORWARDS,
        "known_2023_scope": "first mature issues of the bound rolling axis; the smaller shape matches the CPU witness",
        "archives": "2022 original readout comparison is descriptive, same-shape repeated CUDA is bit-exact",
        "device": "cuda:0", "float_dtype": "float32", "cuda_peak_reserved_bytes_max": cuda_owner.LARGER_VRAM_MAX,
        "fit_authorized": False, "test_data_used": False,
    }


def _digests(raw):
    return {key: probe.links.data._digest(value) for key, value in raw.items()}


def _summary_delta(reference, candidate):
    _need(reference.shape == candidate.shape and reference.dtype == candidate.dtype == np.float32,
          "MATCHED_FLOAT32_OUTPUT_AXES")
    diff = candidate.astype(np.float64) - reference.astype(np.float64)
    _need(bool(np.isfinite(diff).all()), "FINITE_COMPARISON")
    return {"mean_absolute": float(np.abs(diff).mean()), "max_absolute": float(np.abs(diff).max()),
            "bitwise_equal": probe.links.data._digest(reference) == probe.links.data._digest(candidate)}


def _forward(model, raw, device, *, old_head):
    import torch
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import model_finite_check_scope

    torch.cuda.synchronize(device)
    began = time.monotonic()
    features = {key: torch.from_numpy(value).to(device) for key, value in raw.items()}
    torch.cuda.synchronize(device)
    transferred = time.monotonic()
    with torch.autocast(device_type="cuda", enabled=False), model_finite_check_scope("grouped"):
        if old_head:
            result = model(**features)
            value = result["relative_path_mean_atr"]
            valid = result["relative_path_prediction_valid"]
        else:
            result = model.backbone(**features, research_representation_only=True,
                                    research_timeframe_representations=True)
            value = result["entry_q_timeframe_hidden"]
    torch.cuda.synchronize(device)
    finished = time.monotonic()
    rows = len(raw["snap_x"])
    expected_shape = (rows, 2) if old_head else (
        rows, len(probe.links.TIMEFRAMES), model.research_objective["d_model"])
    _need(value.device == device and value.dtype == torch.float32 and tuple(value.shape) == expected_shape
          and bool(torch.isfinite(value).all()), "FINITE_ACTUAL_CUDA_OUTPUT")
    if old_head:
        _need(valid.dtype == torch.bool and tuple(valid.shape) == expected_shape
              and valid.device == device and bool(valid.all()), "EXACT_ORIGINAL_HEAD_VALIDITY")
    _need(torch.cuda.max_memory_reserved(device) <= cuda_owner.LARGER_VRAM_MAX, "CUDA_RESERVATION_BOUND")
    return value.detach().cpu().numpy(), {
        "host_to_cuda_seconds": transferred - began,
        "synchronized_forward_seconds": finished - transferred,
    }


def measure(prepared, runtime):
    """Execute only under the runner's exact, signed CUDA no-update admission."""
    import torch

    started = time.monotonic()
    _need(not torch.cuda.is_initialized(), "NO_CUDA_CONTEXT_BEFORE_GUARD")
    witness = _cpu_witness(prepared)
    scope = contract(prepared)
    bound = prepared["bound"]
    provider = probe.cache.load_snapshot(bound["rolling"]["feature_snapshot"])
    targets = probe.links.load_five_tf_data(bound["rolling"], prepared["cert"])
    rows = targets["source_rows"]
    issue = targets["issue_ns"]
    score = prepared["score"]
    original = probe.legacy.decode_npz(score["arrays"], score["array_headers"])
    _need(provider.input_binding(prepared["docs"]["normalization"]) == prepared["docs"]["input_binding"],
          "EXACT_AUTHENTIC_PROVIDER_NORMALIZER")
    hydrated = time.monotonic()

    small_batch, large_batch = scope["rolling_batch_rows"]
    lower, upper = probe.links._axis(probe.YEAR)
    selected = np.flatnonzero((issue >= lower) & (issue < upper - probe.links.PURGE_NS))[:large_batch]
    smallest = selected[:small_batch]
    _need(len(selected) == large_batch and len(original["issue_ns"]) == score["rows"]
          and original["issue_ns"][0] >= probe.ORIGINAL_CUTOFF
          and np.array_equal(provider.issue_ns[rows[selected]], issue[selected])
          and np.array_equal(provider.issue_ns[original["source_rows"][:small_batch]],
                             original["issue_ns"][:small_batch])
          and probe.links.data._digest(issue[smallest]) == witness["rolling_issue_ns_sha256"]
          and probe.links.data._digest(rows[smallest]) == witness["rolling_source_rows_sha256"],
          "MATCHED_PRETEST_AXES_AND_CPU_PREFIX")
    gather_started = time.monotonic()
    old_raw = provider.gather(original["source_rows"][:small_batch], max_rows=small_batch)
    large_raw = provider.gather(rows[selected], max_rows=large_batch)
    gathers_seconds = time.monotonic() - gather_started
    small_raw = {key: value[:small_batch] for key, value in large_raw.items()}
    _need(_digests(small_raw) == witness["raw_packet_hashes"], "SAME_CPU_WITNESS_RAW_PACKET_BYTES")
    before_raw, before_old = _digests(large_raw), _digests(old_raw)

    counts = 0

    def count_forward(_module, _args):
        nonlocal counts
        counts += 1
        _need(counts <= MAX_FORWARDS, "EXACT_FORWARD_BUDGET")

    restore_started = time.monotonic()
    with frozen_eval.no_training():
        model = probe._restore(prepared)
        restored = time.monotonic()
        cuda = cuda_owner.future_cuda_seed_and_runtime(
            {"recipe": {"seed": prepared["plan"]["seed"]}, "metadata": {"runtime": runtime}})
        device = torch.device("cuda:0")
        model.to(device)
        torch.cuda.synchronize(device)
        ready = time.monotonic()
        before = probe.legacy.cuda_state(model)
        _need(before["state"] == prepared["checkpoint_receipt"]["proof"]["model_state"] and before["grad_none"]
              and model.training is False
              and all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
              "EXACT_FROZEN_CHECKPOINT_CUDA_BYTES")
        with torch.inference_mode(), model.backbone.register_forward_pre_hook(count_forward):
            old, old_time = _forward(model, old_raw, device, old_head=True)
            _need(bool(original["relative_path_prediction_valid"][:small_batch].all()), "ARCHIVED_HEAD_ROWS_VALID")
            archived_delta = _summary_delta(original["relative_path_mean_atr"][:small_batch], old)

            timings, output, order_effect = {}, {}, {}
            for batch, packet in ((small_batch, small_raw), (large_batch, large_raw)):
                records = {}
                reverse_started = time.monotonic()
                reversed_packet = probe.order.reverse_history(packet, probe.order.SEQUENCE_KEYS)
                reverse_seconds = time.monotonic() - reverse_started
                for arm, raw in (("ordered", packet), ("anchored_reversed", reversed_packet)):
                    first_value, first = _forward(model, raw, device, old_head=False)
                    repeat_value, repeat = _forward(model, raw, device, old_head=False)
                    repeat_delta = _summary_delta(first_value, repeat_value)
                    _need(repeat_delta["bitwise_equal"], "SAME_SHAPE_CUDA_BITEXACT_REPEAT:" + arm)
                    output[batch, arm] = repeat_value
                    records[arm] = {"first": first, "warmed": repeat, "exact_repeat": repeat_delta["bitwise_equal"]}
                records["anchored_reversed"]["host_reverse_seconds"] = reverse_seconds
                timings[str(batch)] = records
                order_effect[str(batch)] = probe._difference(
                    torch.from_numpy(output[batch, "ordered"]), torch.from_numpy(output[batch, "anchored_reversed"]))
        after = probe.legacy.cuda_state(model)
    _need(counts == MAX_FORWARDS and after == before and _digests(large_raw) == before_raw
          and _digests(old_raw) == before_old, "EXACT_COUNTS_AND_NONMUTATION")

    cross_shape = {arm: _summary_delta(output[small_batch, arm], output[large_batch, arm][:small_batch])
                   for arm in ("ordered", "anchored_reversed")}
    legacy_runtime = prepared["trajectory"]["runtime_compatibility"]
    return {
        "engine": "canonical technical-only CUDA float32 native frozen encoder",
        "runtime": cuda, "archived_runtime_matches_current": {
            key: legacy_runtime[key] == runtime[key] for key in ("gpu", "library_versions")},
        "checkpoint_state_sha256": before["state"],
        "reference_2022_rows": small_batch, "reference_2022_readout_timing": old_time,
        "reference_2022_archived_cuda_delta": archived_delta,
        "rolling_2023_batch_rows": scope["rolling_batch_rows"],
        "rolling_issue_ns_sha256": probe.links.data._digest(issue[selected]),
        "rolling_source_rows_sha256": probe.links.data._digest(rows[selected]),
        "cpu_witness_raw_packet_bytes_exact": True,
        "timings_by_batch_and_arm": timings,
        "shared_prefix_cross_shape_delta": cross_shape, "order_effect_by_batch": order_effect,
        "exact_unchanged_model_RNG_modes_and_raw_inputs": True,
        "payload_preparation_seconds": hydrated - started, "two_native_gathers_seconds": gathers_seconds,
        "strict_cpu_restore_seconds": restored - restore_started, "cuda_setup_and_copy_seconds": ready - restored,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "native_forwards": counts, "fit_calls": 0, "normalization_fits": 0, "optimizer_constructions": 0,
        "rolling_probabilities_scored": False, "test_data_used": False,
        "seconds": time.monotonic() - started,
    }
