"""One native, matched-budget year contrast arm from the exact original INITIAL."""

from pathlib import Path

from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as science
from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as data


ARMS = {"earlier": ("earlier_2019_2020", 5154), "repeat": ("matched_budget_original_prefix", 5150)}
PACKETS = 5171
FIT_ROWS = 496_275
PREFIX_PACKETS = 1477
ORIGINAL_ROWS = science.ROWS
ORIGINAL_PACKETS = science.PACKETS
METHOD = science.METHOD
SCOPE = "one_complete_whole_H1_year_contrast_TRAIN_pass"
FORECAST_NAME = science.FORECAST_NAME
CAPSULES = tuple(f"CURSOR{cursor:06d}" for cursor in range(science.PREFIX_CURSOR, PACKETS, science.PREFIX_CURSOR)) + (
    f"FINAL{PACKETS:06d}",
)
STEP_KEYS = ("rows", "issue_ns_sha256", "source_rows_sha256", "observed_denominator", "h1_known", "h1_DOWN", "h1_UP")
STEP_MASK_KEYS = ("price_known_sha256", "h1_known_sha256", "h1_up_sha256")


def _need(condition, detail):
    science.frozen.need(condition, "WHOLE_H1_YEAR_SCIENTIFIC_" + detail)


def _trajectory(aux0, source_owners, names, runtime, census_arm, schedule, support_ref):
    original = science.price._price_training_trajectory(aux0, names)
    _need(original["frozen_TRAIN_M"] == data.FROZEN_M
          and original["schedule"]["logical_batches"] == ORIGINAL_PACKETS
          and support_ref == science.mechanics.SUPPORT_REFS["support_result"], "EXACT_ORIGINAL_AUX0_OBJECTIVE")
    return {
        **original, "source_owners": source_owners,
        "runtime_compatibility": {key: runtime[key] for key in ("library_versions", "gpu")},
        "year_contrast_arm": census_arm, "year_contrast_visit_schedule": data.VISITS,
        "schedule": {"batch_rows": 96, "batches_per_pass": PACKETS, "logical_batches": PACKETS,
                     "passes": 1, "tail_rows": 22, "qualification_batch_order": [], "scope": SCOPE,
                     "update_flags": [True] * PACKETS},
        "whole_h1_side_supervision": {"method": METHOD, "tf_index": science.support.H1, "output": "side_logits",
                                      "update_flags": [visit["h1_update"] for visit in schedule]},
        "whole_h1_support_result": support_ref,
    }


def run(inputs, *, arm, runtime, binding, root, source_owners, support_ref):
    """Fit one arm and freeze/score exactly the common original TRAIN rows."""
    import torch

    _need(arm in ARMS and not torch.cuda.is_initialized(), "EXACT_ARM_AND_NO_EARLY_CUDA")
    census_arm, expected_h1_steps = ARMS[arm]
    science.cuda_owner.future_cuda_require_runtime(runtime)
    counts = dict.fromkeys(science.COUNT_KEYS, 0)
    now = science.price._price_phase_time
    started = now()
    prepared = data.prepare(inputs)
    phases = {"initial_authentication_seconds": now() - started}
    started = now()
    prefix, original, schedule, visit_proof = data.load_scientific(inputs, prepared, arm=census_arm)
    visit_bytes = visit_proof.pop("visit_bytes")
    contexts = 2 if arm == "earlier" else 1
    roles = data.ARCHIVE_ROLES if arm == "earlier" else data.ORIGINAL_ROLES
    _need(visit_proof["archive_roles"] == list(roles) and (prefix is original) is (arm == "repeat")
          and original["rows"] == ORIGINAL_ROWS and visit_proof["prefix_visits"] == PREFIX_PACKETS
          and visit_proof["suffix_visits"] == ORIGINAL_PACKETS and len(schedule) == PACKETS
          and sum(visit["rows"] for visit in schedule) == FIT_ROWS
          and sum(visit["h1_update"] for visit in schedule) == expected_h1_steps
          and not torch.cuda.is_initialized(), "EXACT_CPU_CONTEXTS_AND_SIGNED_SCHEDULE")
    counts.update(context_loads=contexts, feature_archive_decodes=contexts, feature_arrays_decoded=27 * contexts)
    phases["context_seconds"] = now() - started

    started = now()
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = science.price._old()
    live = science.cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    model = science.price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    _need(factory == prepared["initial"]["initial_result"]["factory"], "FRESH_NATIVE_FACTORY_EQUALS_OWN_INITIAL")
    parameters = science._readout_parameters(model)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    counts["model_fits"] += 1
    model.train(True)
    outside = old._outside(model)
    rms = torch.as_tensor(docs["price_fact_fit_statistics"]["RMS_bps_float64"], dtype=torch.float64, device=device)
    prefix["price_rms"] = original["price_rms"] = rms
    trajectory = _trajectory(aux0, source_owners, names, runtime, census_arm, schedule, support_ref)
    checkpoint_scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    phases["runtime_factory_optimizer_seconds"] = now() - started

    started = now()
    steps, checkpoints, restored = [], {}, None
    h1_steps = 0
    for index, visit in enumerate(schedule):
        context = prefix if index < PREFIX_PACKETS else original
        take = data.validate_visit(context, visit)
        step = science._step(model, optimizer, context, parameters, take, counts, index=index,
                             h1_before=h1_steps, expected_known=visit["h1_known"])
        _need(step["canonical_batch"] == visit["global_visit"] == index
              and all(step[key] == visit[key] for key in STEP_KEYS), "EXACT_NATIVE_VISIT_STEP")
        step.update(segment_batch=visit["segment_batch"], **{key: visit[key] for key in STEP_MASK_KEYS})
        steps.append(step)
        h1_steps = step["h1_optimizer_step"]
        _need(old._outside(model) == outside, "IMMUTABLE_OUTSIDE")
        cursor = index + 1
        if cursor == PACKETS:
            train.require_whole_h1_year_science_prefix(trajectory, steps, cursor, year_contrast_visit_bytes=visit_bytes)
        if cursor % science.PREFIX_CURSOR == 0 or cursor == PACKETS:
            name = ("FINAL" if cursor == PACKETS else "CURSOR") + str(cursor).zfill(6)
            saved = old.previous._checkpoint(model, optimizer, trajectory, binding, cursor, steps,
                                             checkpoint_scores, live, Path(root), name, counts)
            checkpoints[name] = saved
            if cursor == science.PREFIX_CURSOR:
                restored = science._strict_prefix_roundtrip(
                    model, optimizer, trajectory, binding, saved, runtime, live, steps, checkpoint_scores, counts,
                    year_contrast_visit_bytes=visit_bytes,
                )
    phases["training_and_checkpoints_seconds"] = now() - started
    _need(tuple(checkpoints) == CAPSULES and restored is not None
          and counts["logical_batches_consumed"] == counts["optimizer_updates"] == counts["backward_calls"] == PACKETS
          and counts["NN_forwards"] == counts["provider_packet_gathers"] == PACKETS
          and counts["forward_rows"] == FIT_ROWS and h1_steps == expected_h1_steps
          and counts["checkpoint_writes"] == counts["checkpoint_readbacks"]
          == counts["checkpoint_prepublication_roundtrips"] == len(CAPSULES)
          and counts["checkpoint_loads"] == counts["model_restores"] == 1
          and counts["model_constructions"] == counts["optimizer_constructions"] == counts["model_fits"] == 1
          and counts["initial_prediction_archive_decodes"] == counts["initial_prediction_arrays_decoded"]
          == counts["autograd_grad_calls"] == 0, "COMPLETE_SEGMENTED_NATIVE_TRAIN_PASS")

    del prefix
    train.release_phase_allocator_cache(model, optimizer, label="TRAIN_to_final_readout")
    started = now()
    forecast, packet = science._frozen_forecast(model, original, counts, root)
    phases["frozen_forecast_seconds"] = now() - started
    started = now()
    comparison = science._comparison(original, packet, counts)
    phases["TRAIN_comparison_seconds"] = now() - started
    axis_proof = visit_proof["primary_score_support"]
    _need(axis_proof["rows"] == ORIGINAL_ROWS
          and all(forecast["array_headers"][key]["sha256"] == axis_proof[key + "_sha256"] for key in science.AXES),
          "EXACT_ORIGINAL_ONLY_FROZEN_FORECAST_AXES")
    peak = torch.cuda.max_memory_reserved(device)
    _need(counts["NN_forwards"] == counts["provider_packet_gathers"] == PACKETS + ORIGINAL_PACKETS
          and counts["forward_rows"] == FIT_ROWS + ORIGINAL_ROWS and counts["score_calls"] == 1
          and 0 < peak <= science.cuda_owner.LARGER_VRAM_MAX, "EXACT_ORIGINAL_ONLY_SCORE_BUDGET")
    return {"year_arm": arm, "method": METHOD, "factory": factory,
            "initial_reference_authentication": prepared["initial_identity"], "visit_proof": visit_proof,
            "trajectory": trajectory, "steps": steps, "checkpoints": checkpoints, "counts": counts,
            "price_optimizer_steps": steps[-1]["price_optimizer_step"], "h1_optimizer_steps": h1_steps,
            "strict_prefix_restore_verified": True, "strict_prefix_restore": restored,
            "fit_rows": FIT_ROWS, "score_rows": ORIGINAL_ROWS, "TRAIN_FINAL": forecast, "comparison": comparison,
            "runtime": live, "cuda_peak_reserved_bytes": peak, "axis_proof": axis_proof,
            "phase_timing": {"clock": "time.monotonic", "CUDA_completion": "synchronized_GPU_phase_boundaries", **phases},
            "TRAIN_only": True, "test_data_used": False}
