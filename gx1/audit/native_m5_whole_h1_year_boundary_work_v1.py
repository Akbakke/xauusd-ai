"""Bounded native optimizer and checkpoint proof across the earlier TRAIN boundary."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as science
from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as data


price, mechanics, frozen, train = science.price, science.mechanics, science.frozen, science.train
cuda_owner = science.cuda_owner
METHOD = science.METHOD
SCOPE = "whole_H1_year_boundary_qualification"
ORDER = (0, 1476, 1477)
PACKETS = ("early_first_B96", "early_tail_B29", "original_first_B96")
CHECKPOINTS = {"warm": ("CURSOR002", "REFERENCE_CURSOR003"), "cold": ("REPLAYED_CURSOR003",)}
SELECTED_MASK_DIGESTS = ("price_known_sha256", "h1_known_sha256", "h1_up_sha256")
COUNT_KEYS = science.COUNT_KEYS


def _need(condition, reason):
    frozen.need(condition, "WHOLE_H1_YEAR_BOUNDARY_" + reason)


def _trajectory(prepared, source_owners, names, runtime, visit_schedule, support_ref):
    original = price._price_training_trajectory(prepared["aux0"], names)
    stats = prepared["docs"]["price_fact_fit_statistics"]
    _need(stats["rows"] == 354550 and stats["global_TRAIN_M"] == 743949693,
          "ORIGINAL_FROZEN_PRICE_DENOMINATORS")
    return {**original, "source_owners": source_owners,
            "runtime_compatibility": {k: runtime[k] for k in ("library_versions", "gpu")},
            "schedule": {"batch_rows": 96, "batches_per_pass": 5171, "tail_rows": 22,
                         "logical_batches": 3, "passes": 1, "qualification_batch_order": list(ORDER),
                         "scope": SCOPE, "update_flags": [True] * 3},
            "whole_h1_side_supervision": {"method": METHOD, "tf_index": science.support.H1,
                                          "output": "side_logits", "update_flags": [True] * 3},
            "whole_h1_support_result": support_ref, "year_contrast_visit_schedule": visit_schedule}


def _restore(model, optimizer, *, trajectory, warm, runtime, counts):
    import torch

    receipt = warm["boundary"]
    ref = receipt["checkpoint"]
    _need(warm["measured"]["trajectory"] == trajectory and receipt["cursor"] == 2
          and receipt["plan"] == warm["plan"] and receipt["selected_canonical_batches"] == list(ORDER)
          and set(receipt["proof"]) == frozen.FULL10, "EXACT_WARM_BOUNDARY")
    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    _need(frozen.ref(ref["path"]) == ref, "CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(ref["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    restored = train.strict_restore(
        model, optimizer, checkpoint, trajectory=trajectory, original_plan_ref=warm["plan"], expected_cursor=2,
        current_runtime=runtime, expected_state_proof=receipt["proof"],
        optimizer_parameter_names=trajectory["optimizer_parameter_names"],
    )
    _need(restored == train.position(trajectory["schedule"], 2) and frozen.ref(ref["path"]) == ref
          and checkpoint["steps"] == warm["measured"]["steps"][:2]
          and price._old()._outside(model) == receipt["outside"], "CHECKPOINT_RESTORED_BOUNDARY")
    counts["model_restores"] += 1
    return deepcopy(checkpoint["steps"]), deepcopy(checkpoint["scores"]), receipt["proof"]


def run(inputs, *, runtime, binding, root, source_owners, visit_schedule, support_ref, warm=None):
    """Train only the named witnesses, or replay the first original B96 from cursor two."""
    import torch

    _need(not torch.cuda.is_initialized(), "NO_EARLY_CUDA")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = data.prepare(inputs)
    selected = PACKETS if warm is None else PACKETS[-1:]
    packets, packet_proof = data.load(inputs, prepared, selected=selected)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    decoded = sum(role in {"earlier_feature_archive", "feature_archive"} for role in packet_proof["archive_roles"])
    counts.update(context_loads=decoded, feature_archive_decodes=decoded, feature_arrays_decoded=27 * decoded)
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = price._old()
    live = cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    model = price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    _need(factory == prepared["initial"]["initial_result"]["factory"], "FRESH_ORIGINAL_NATIVE_FACTORY")
    parameters = science._readout_parameters(model)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    model.train(True)
    outside = old._outside(model)
    stats = docs["price_fact_fit_statistics"]
    rms = torch.as_tensor(stats["RMS_bps_float64"], dtype=torch.float64, device=device)
    trajectory = _trajectory(prepared, source_owners, names, runtime, visit_schedule, support_ref)
    scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    role = "warm" if warm is None else "cold"
    origin, start, steps, restored_proof = binding, 0, [], None
    if warm is not None:
        origin, start = warm["plan"], 2
        steps, saved_scores, restored_proof = _restore(
            model, optimizer, trajectory=trajectory, warm=warm, runtime=runtime, counts=counts,
        )
        _need(saved_scores == scores, "EXACT_RESTORED_INITIAL_REFERENCE")
    checkpoints = {}
    for logical, name in enumerate(selected, start=start):
        packet = packets[name]
        visit = packet["visit"]
        _need(visit["global_visit"] == ORDER[logical] and visit["h1_update"] is visit["price_update"] is True,
              "EXACT_SELECTED_WHOLE_H1_WITNESS")
        context = {"input_binding": docs["input_binding"], "price_statistics": stats, "price_rms": rms,
                   "price_truth": packet["price_truth"], "h1_known": packet["h1_known"], "h1_up": packet["h1_up"]}
        step = science._step(
            model, optimizer, context, parameters, np.arange(visit["rows"], dtype=np.int64), counts,
            index=logical, h1_before=logical, expected_known=visit["h1_known"],
            raw_packet=packet["features"], measure_preclip=True,
        )
        _need(all(step[key] == visit[key] for key in ("rows", "issue_ns_sha256", "source_rows_sha256",
                                                       "observed_denominator", "h1_known", "h1_DOWN", "h1_UP")),
              "EXACT_VISIT_IN_NATIVE_STEP")
        h1 = step["preclip"]
        if logical == 0:
            _need(h1["h1_weight_gradient_l2"] > 0.0 and not h1["head_weight_nonzero_before"]
                  and h1["h1_hidden_gradient_l2"] == h1["h1_projection_gradient_l2"] == 0.0,
                  "INITIAL_H1_READOUT_GRADIENT")
        else:
            _need(h1["head_weight_nonzero_before"] and h1["h1_hidden_gradient_l2"] > 0.0
                  and h1["h1_projection_gradient_l2"] > 0.0 and h1["shared_projection_weight_delta_l2"] > 0.0,
                  "H1_GRADIENT_REACHES_SHARED_PROJECTION")
        step.update(canonical_batch=visit["global_visit"], segment_batch=visit["segment_batch"],
                    **{k: visit[k] for k in SELECTED_MASK_DIGESTS})
        steps.append(step)
        _need(old._outside(model) == outside, "IMMUTABLE_OUTSIDE")
        cursor = logical + 1
        if cursor >= 2:
            name = "CURSOR002" if cursor == 2 else CHECKPOINTS[role][-1]
            checkpoints[name] = old.previous._checkpoint(
                model, optimizer, trajectory, origin, cursor, steps, scores, live, Path(root), name, counts,
            )
    _need(tuple(checkpoints) == CHECKPOINTS[role], "EXACT_BOUNDARY_CHECKPOINTS")
    parity = None
    if warm is not None:
        actual = checkpoints[CHECKPOINTS[role][-1]]["receipt_document"]
        reference = warm["reference"]
        _need(actual["plan"] == reference["plan"] == origin and actual["cursor"] == reference["cursor"] == 3
              and actual["selected_canonical_batches"] == reference["selected_canonical_batches"] == list(ORDER)
              and actual["parent_process"] != reference["parent_process"]
              and actual["proof"] == reference["proof"] and set(actual["proof"]) == frozen.FULL10
              and actual["outside"] == reference["outside"] and steps == warm["measured"]["steps"],
              "INDEPENDENT_COLD_FULL10_REPLAY")
        parity = {"fresh_process": True, "full10_bitexact": True, "outside_bitexact": True,
                  "step_history_exact": True, "restore_cursor": 2, "replay_cursor": 3}
    peak = torch.cuda.max_memory_reserved(device)
    _need(0 < peak <= cuda_owner.LARGER_VRAM_MAX, "CANONICAL_CUDA_MEMORY_LIMIT")
    return {"role": role, "method": METHOD, "counts": counts, "factory": factory, "trajectory": trajectory,
            "steps": steps, "checkpoints": checkpoints, "restored_full10_proof": restored_proof,
            "cold_parity": parity, "packet_proof": packet_proof, "runtime": live,
            "cuda_peak_reserved_bytes": peak, "fit_calls": 0, "test_data_used": False}
