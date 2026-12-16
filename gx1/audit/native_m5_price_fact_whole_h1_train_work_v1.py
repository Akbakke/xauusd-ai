"""One complete native AUX0 TRAIN pass with the qualified whole-H1 side term."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit import native_m5_price_fact_whole_h1_mechanics_work_v1 as mechanics
from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as support
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import AXES, BATCH, cuda_owner, frozen
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


METHOD = mechanics.METHOD
ROWS, PACKETS, TAIL = support.ROWS, support.PACKETS, support.TAIL
PREFIX_CURSOR = 256
FORECAST_NAME = "TRAIN_FINAL.npz"
CHECKPOINT_NAMES = tuple(execution.old.training_checkpoint_names("scientific", execution.RECIPE))
COUNT_KEYS = (*mechanics.COUNT_KEYS, "model_fits", "logical_batches_consumed", "score_calls",
              "prediction_archive_writes", "prediction_archive_readbacks", "prediction_prepublication_validations")


def _need(ok, reason):
    frozen.need(ok, "WHOLE_H1_SCIENTIFIC_" + reason)


def _score_owner():
    from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as scores

    return scores


def prepare(inputs):
    """Bind immutable TRAIN data, original INITIAL and baseline references before payload access."""
    common = set(mechanics.INPUT_KEYS["warm"])
    reference, _ = _score_owner().input_bindings()
    _need(not reference and set(inputs) == common, "EXACT_SCIENTIFIC_INPUTS")
    prepared = mechanics.prepare(inputs, role="warm")
    archived = prepared["labels"]["h1_known_per_batch"]["S"]
    _need(len(archived) == PACKETS and all(type(count) is int and 0 <= count <= BATCH for count in archived)
          and archived[-1] <= TAIL and sum(count > 0 for count in archived) == 3680
          and sum(archived) == 193317, "CERTIFIED_H1_FULL_TRAIN_SCHEDULE")
    return prepared


def _load_train(inputs, prepared):
    docs, labels = prepared["docs"], prepared["labels"]
    price_truth = decode_selected(inputs["train_truth"], docs["price_fact_task_contract"]["array_headers"],
                                  tuple(targets.PRICE_FACT_ARRAY_DTYPES))
    arrays = decode_selected(inputs["joint_train_truth"], labels["array_headers"],
                             (*support.MEMBERS, "target_atr", "target_mask"))
    _need(all(np.array_equal(price_truth[key], arrays[key])
              and frozen.digest(arrays[key]) == labels["axis_proof"][key] for key in AXES)
          and np.array_equal(arrays["issue_ns"], arrays["state__issue_ns"])
          and arrays["issue_ns"].shape == (ROWS,) and np.all(np.diff(arrays["issue_ns"]) > 0)
          and np.all(np.diff(arrays["source_rows"]) > 0), "MATCHED_COMPLETE_TRAIN_JOIN")
    state = {key: arrays["state__" + key] for key in support.joint.JOINT_STATE_KEYS}
    state["target_observation_certificate_ref"] = labels["observation_certificate"]
    masks = support.objective._joint_state_path_masks(
        state, rows=ROWS, fold_upper_ns=support.UPPER_NS,
        observation_contracts=labels["observation_contracts"], observation_role="TRAIN",
    )
    offsets = np.arange(0, ROWS, BATCH)
    for key in ("A", "C", "S"):
        counts = np.add.reduceat(masks[key][:, support.H1], offsets, dtype=np.int64)
        _need(counts.tolist() == labels["h1_known_per_batch"][key], "EXACT_H1_BINARY_BATCH_SUPPORT:" + key)
    known = np.ascontiguousarray(masks["S"][:, support.H1])
    up = np.ascontiguousarray(state["side_up"][:, support.H1])
    _need(frozen.digest(known) == labels["h1_prior"]["side"]["mask_sha256"]
          and [int((known & ~up).sum()), int(up.sum())] == labels["h1_class_counts"]["S"]
          and not np.any(up & ~known), "EXACT_BINARY_H1_CERTIFIED_SIDE")
    price_updates = np.logical_or.reduceat(price_truth["net_price_known"].any(axis=1), offsets)
    _need(bool(price_updates.all())
          and price_updates.tolist() == prepared["aux0"]["metadata"]["batch_support"]["any_known_by_batch"],
          "EXACT_PRICE_SUPPORT_ACROSS_ALL_BATCHES")
    target = {key: arrays[key] for key in (*AXES, "target_atr", "target_mask")}
    return {**target, "state_truth": state}, price_truth, known, up


def _trajectory(aux0, source_owners, names, runtime, support_ref, known_counts):
    original = price._price_training_trajectory(aux0, names)
    schedule = original["schedule"]
    _need(schedule["logical_batches"] == schedule["batches_per_pass"] == PACKETS
          and schedule["batch_rows"] == BATCH and schedule["tail_rows"] == TAIL and schedule["passes"] == 1
          and schedule["qualification_batch_order"] == [] and "canonical_batch_order" not in schedule
          and schedule["update_flags"] == [True] * PACKETS, "ORIGINAL_CHRONOLOGICAL_PRICE_TRAJECTORY")
    return {**original, "source_owners": source_owners,
            "runtime_compatibility": {key: runtime[key] for key in ("library_versions", "gpu")},
            "schedule": {**schedule, "scope": "one_complete_chronological_whole_h1_TRAIN_pass"},
            "whole_h1_side_supervision": {"method": METHOD, "tf_index": support.H1, "output": "side_logits",
                                          "update_flags": [count > 0 for count in known_counts]},
            "whole_h1_support_result": support_ref}


def _readout_parameters(model, *, extra_heads=()):
    names = dict(model.trainable_named_parameters())
    h1 = [names[key] for key in mechanics.H1_PARAMETER_NAMES]
    price_parameters = [names[f"readout.price_fact_heads.{key}.{part}"]
                        for key in objective.PRICE_FACT_OUTPUT_KEYS for part in ("weight", "bias")]
    other = [value for key, value in names.items()
             if key.startswith("readout.") and not key.startswith("readout.price_fact_heads.")
             and key not in mechanics.H1_PARAMETER_NAMES
             and not any(key.startswith(f"readout.state.side_heads.{tf}.") for tf in extra_heads)]
    return h1, price_parameters, other


def _extra_side_witness(model, losses, before_counts, counts):
    """Inspect genuine contact on the first two certified visits of each added head."""
    import torch

    witnesses = {}
    for tf, component in losses.items():
        seen = before_counts[tf]
        if seen > 1:
            continue
        head = model.readout.state.side_heads[tf]
        weight, projection = torch.autograd.grad(
            component, (head.weight, model.backbone.entry_q_joint_in.weight), retain_graph=True)
        head_norm = float(torch.linalg.vector_norm(weight.to(torch.float64)))
        projected_norm = float(torch.linalg.vector_norm(projection.to(torch.float64)))
        _need(head_norm > 0 and (projected_norm > 0 if seen else projected_norm == 0),
              "EXTRA_CERTIFIED_SIDE_SHARED_CONTACT:" + tf)
        witnesses[tf] = {"prior_updates": seen, "direct_weight_gradient_L2": head_norm,
                         "shared_projection_gradient_L2": projected_norm}
        counts["autograd_grad_calls"] += 1
    return witnesses


def _step(model, optimizer, ctx, parameters, take, counts, *, index, h1_before, expected_known,
          raw_packet=None, measure_preclip=False, h1_priority=False, extra_side=None, canonical_batch=None):
    import torch

    head, price_heads, other_aux = parameters
    if canonical_batch is None:
        canonical_batch = index
    else:
        _need(extra_side is not None and 512 <= index < 768 and canonical_batch == index - 256,
              "EXACT_FIVE_SIDE_REPLAY_VISIT")
    stats = ctx["price_statistics"]
    supported = expected_known > 0
    _need(mechanics._slot_steps(optimizer, head) == h1_before
          and mechanics._slot_steps(optimizer, price_heads) == index, "PREUPDATE_SLOT_POSITION")
    optimizer.zero_grad(set_to_none=True)
    saved_h1 = None if supported else mechanics._h1_state(optimizer, head)
    _need(extra_side is None or not (measure_preclip or h1_priority), "ONE_SIDE_MECHANISM")
    extra_hook = mechanics.h1.observe_other_tf_side_heads(model) if extra_side is not None else nullcontext({})
    with mechanics.h1.observe_h1_side(model) as trace, extra_hook as extra_logits:
        if raw_packet is None:
            output = price._price_forward(model, ctx, take, counts)
        else:
            output = price._price_packet_forward(model, ctx["input_binding"], raw_packet, len(take), counts)
    truth = {key: value[take] for key, value in ctx["price_truth"].items()}
    sums = objective.price_fact_loss_sums(
        model_output={key: output[key] for key in objective.PRICE_FACT_OUTPUT_KEYS}, price_truth=truth,
        fit_rms_bps=ctx["price_rms"], fold_upper_ns=stats["fit_cutoff_ns"],
    )
    price_loss = (ROWS / BATCH) * sums["numerator"] / stats["global_TRAIN_M"]
    term = mechanics.h1.h1_side_term(output, trace, ctx["h1_known"][take], ctx["h1_up"][take],
                                     fit_rows=ROWS, train_m=stats["global_TRAIN_M"])
    _need(sums["observed_denominator"] > 0 and term["known"] == expected_known
          and (term["loss"] is not None) is supported, "PRICE_AND_H1_BATCH_SUPPORT")
    preclip = {}
    if measure_preclip:
        proof = mechanics.h1.compare(
            model, output, trace, price_loss, term, ctx["h1_known"][take], ctx["h1_up"][take],
            fit_rows=ROWS, train_m=stats["global_TRAIN_M"], price_truth=truth, fit_rms_bps=ctx["price_rms"],
        )
        _need(proof["native_price_vjps_bitexact"] is proof["other_auxiliary_vjps_absent"] is True
              and proof["same_forward_h1_bits"] is True, "EXACT_PRECLIP_PRICE_AND_H1_GRADIENT")
        preclip["preclip"] = proof
        counts["autograd_grad_calls"] += proof["autograd_grad_calls"]
    loss = price_loss + term["loss"] if supported else price_loss
    extra_parameters = {}
    if extra_side is not None:
        extra_parameters = {tf: tuple(model.readout.state.side_heads[tf].parameters()) for tf in extra_logits}
        extra = mechanics.h1.extra_side_term(output, extra_logits, extra_side["known"], extra_side["up"],
                                            fit_rows=ROWS, train_m=stats["global_TRAIN_M"])
        support, before = extra["support"], extra_side["before"]
        _need(support == extra_side["expected"]
              and all(mechanics._slot_steps(optimizer, params) == before[tf]
                      for tf, params in extra_parameters.items()), "EXACT_FOUR_EXTRA_SIDE_SUPPORT_AND_CURSOR")
        bypass = {tf: mechanics._h1_state(optimizer, params) for tf, params in extra_parameters.items()
                  if support[tf]["known"] == 0}
        preclip.update(extra_side_support=support,
                       extra_side_gradient_witness=_extra_side_witness(model, extra["loss_by_tf"], before, counts),
                       extra_side_numerator=float(extra["numerator"].detach()) if extra["loss"] is not None else None)
        if extra["loss"] is not None:
            loss = loss + extra["loss"]
    if h1_priority:
        route = mechanics.h1.backward_with_h1_priority(model, price_loss, term["loss"])
        preclip["shared_gradient_projection"] = route
        counts["autograd_grad_calls"] += route["autograd_grad_calls"]
    else:
        loss.backward()
    counts["backward_calls"] += 1
    _need(all((item.grad is not None) is supported for item in head)
          and all(item.grad is not None for item in price_heads)
          and all(item.grad is None and item not in optimizer.state for item in other_aux),
          "ONLY_PRICE_AND_CERTIFIED_H1_READOUT_BRANCHES")
    if extra_side is not None:
        _need(all((param.grad is not None) == (support[tf]["known"] > 0)
                  for tf, params in extra_parameters.items() for param in params), "NO_GRAD_ON_UNSUPPORTED_SIDE_HEAD")
    if index == 0:
        _need(supported and torch.count_nonzero(head[0]) == 0 and torch.count_nonzero(head[0].grad) > 0,
              "FRESH_INITIAL_FIRST_H1_WEIGHT_GRADIENT")
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), execution.RECIPE["gradient_clip_norm"],
                                         error_if_nonfinite=True)
    optimizer.step()
    counts["optimizer_updates"] += 1
    counts["logical_batches_consumed"] += 1
    optimizer.zero_grad(set_to_none=True)
    if extra_side is not None:
        _need(all(mechanics._slot_steps(optimizer, params) == before[tf] + int(support[tf]["known"] > 0)
                  and (tf not in bypass or mechanics._h1_state(optimizer, params) == bypass[tf])
                  for tf, params in extra_parameters.items()), "EXACT_EXTRA_SIDE_SLOT_AND_EMPTY_BYPASS")
    head_step = mechanics._slot_steps(optimizer, head)
    price_step = mechanics._slot_steps(optimizer, price_heads)
    preserved = None if supported else saved_h1 == mechanics._h1_state(optimizer, head)
    _need(head_step == h1_before + int(supported) and price_step == index + 1
          and (supported or preserved is True) and all(p.grad is None for p in model.parameters()),
          "POSTUPDATE_SLOT_POSITION_AND_EMPTY_H1_BYPASS")
    return {"logical_index": index, "canonical_batch": canonical_batch, "rows": len(take), "optimizer_update_applied": True,
            "h1_optimizer_step": head_step, "price_optimizer_step": price_step, "h1_known": term["known"],
            "h1_DOWN": term["DOWN"], "h1_UP": term["UP"], "h1_state_preserved_without_support": preserved,
            "price_numerator": float(sums["numerator"].detach()), "price_loss": float(price_loss.detach()),
            "h1_numerator": None if not supported else float(term["numerator"].detach()), "loss": float(loss.detach()),
            "preclip_total_norm": float(norm), "observed_denominator": sums["observed_denominator"],
            **preclip, **{key + "_sha256": frozen.digest(truth[key]) for key in AXES}}


def _strict_prefix_roundtrip(model, optimizer, trajectory, binding, saved, runtime, live, steps, scores, counts,
                             *, year_contrast_visit_bytes=None):
    import torch

    receipt = saved["receipt_document"]
    checkpoint = receipt["checkpoint"]
    _need(receipt["cursor"] == len(steps) == PREFIX_CURSOR and receipt["plan"] == binding
          and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
          and frozen.ref(checkpoint["path"]) == checkpoint, "PREFIX_AUTHENTIC_DISK_CHECKPOINT")

    def current():
        return train.checkpoint_proof(train.make_checkpoint(
            model, optimizer, trajectory=trajectory, original_plan_ref=binding, lane="scientific",
            cursor=PREFIX_CURSOR, steps=steps, scores=scores, producer_runtime=live,
            optimizer_parameter_names=trajectory["optimizer_parameter_names"],
        ))

    before = current()
    _need(before == receipt["proof"], "PREFIX_LIVE_FULL10_BEFORE_RESTORE")
    outside = price._old()._outside(model)
    payload = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    position = train.strict_restore(
        model, optimizer, payload, trajectory=trajectory, original_plan_ref=binding, expected_cursor=PREFIX_CURSOR,
        current_runtime=runtime, expected_state_proof=before, optimizer_parameter_names=trajectory["optimizer_parameter_names"],
        year_contrast_visit_bytes=year_contrast_visit_bytes,
    )
    counts["model_restores"] += 1
    _need(position == train.position(trajectory["schedule"], PREFIX_CURSOR) and current() == before
          and price._old()._outside(model) == outside == receipt["outside"]
          and frozen.ref(checkpoint["path"]) == checkpoint, "PREFIX_DISK_TO_LIVE_BITEXACT")
    return {"cursor": PREFIX_CURSOR, "checkpoint": checkpoint, "full10": before, "next_canonical_batch": PREFIX_CURSOR}


def _frozen_forecast(model, ctx, counts, root):
    import torch

    old = price._old()
    keys = (*old.JOINT_OUTPUT_KEYS, *objective.PRICE_FACT_OUTPUT_KEYS)
    shapes = price._factory_outputs(model.research_objective)
    packet = {**{key: ctx["target"][key] for key in AXES},
              **{key: np.empty((ROWS, *shapes[key].shape), dtype=shapes[key].dtype) for key in keys}}
    before, outside = old._state(model), old._outside(model)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, ROWS, BATCH):
                stop = min(left + BATCH, ROWS)
                output = price._price_forward(model, ctx, np.arange(left, stop, dtype=np.int64), counts)
                for key in keys:
                    packet[key][left:stop] = output[key].cpu().numpy()
    finally:
        for name, module in model.named_modules():
            module.training = before["modes"][name]
    _need(old._state(model) == before and old._outside(model) == outside, "FROZEN_TRAIN_FORWARD_NONMUTATION")
    saved = old._publish_direction_path_npz(root, FORECAST_NAME, packet)
    for key in ("prediction_archive_writes", "prediction_archive_readbacks", "prediction_prepublication_validations"):
        counts[key] += 1
    _need(set(saved["array_headers"]) == {*AXES, *keys}
          and old._state(model) == before and old._outside(model) == outside, "TRAIN_FORECAST_DURABLE_BEFORE_SCORE")
    for value in packet.values():
        value.flags.writeable = False
    return saved, packet


def _comparison(ctx, packet, counts):
    owner = _score_owner()
    score = owner.TrainComparison(ctx, owner.read_archived())
    for left in range(0, ROWS, BATCH):
        take = slice(left, min(left + BATCH, ROWS))
        score.add(left, {key: value[take] for key, value in packet.items()})
    result = score.finish()
    counts["score_calls"] += 1
    return result


def run(inputs, *, runtime, binding, root, source_owners):
    """Fit the signed one-pass TRAIN experiment and freeze its full TRAIN forecasts."""
    import torch

    _need(not torch.cuda.is_initialized(), "NO_EARLY_CUDA")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = price._old()
    counts = dict.fromkeys(COUNT_KEYS, 0)
    started = price._price_phase_time()
    _, initial = price._price_initial_constants(aux0, prepared["initial"], {"rows": ROWS}, counts)
    phases = {"initial_authentication_seconds": price._price_phase_time() - started}
    started = price._price_phase_time()
    target, truth, known, up = _load_train(inputs, prepared)
    provider = frozen._load_provider(aux0, counts)
    binding_doc = docs["input_binding"]
    qualification = frozen._qualify_provider(provider, target["issue_ns"], target["source_rows"],
                                              docs["normalization"], binding_doc)
    phases["context_seconds"] = price._price_phase_time() - started
    started = price._price_phase_time()
    live = cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    model = price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    _need(factory == prepared["initial"]["initial_result"]["factory"], "FRESH_NATIVE_FACTORY_EQUALS_OWN_INITIAL")
    parameters = _readout_parameters(model)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    counts["model_fits"] += 1
    model.train(True)
    outside = old._outside(model)
    fitting = docs["price_fact_fit_statistics"]
    ctx = {"rows": ROWS, "provider": provider, "input_binding": binding_doc,
           "target": target, "task": docs["task_contract"], "statistics": docs["fit_statistics"],
           "price_task": docs["price_fact_task_contract"], "price_truth": truth, "price_statistics": fitting,
           "price_rms": torch.as_tensor(fitting["RMS_bps_float64"], dtype=torch.float64, device=device),
           "h1_known": known, "h1_up": up}
    known_counts = prepared["labels"]["h1_known_per_batch"]["S"]
    trajectory = _trajectory(aux0, source_owners, names, runtime, inputs["support_result"], known_counts)
    phases["runtime_factory_optimizer_seconds"] = price._price_phase_time() - started
    steps, checkpoints, restored = [], {}, None
    checkpoint_scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    started = price._price_phase_time()
    h1_steps = 0
    for index, expected in enumerate(known_counts):
        take = np.arange(index * BATCH, min((index + 1) * BATCH, ROWS), dtype=np.int64)
        step = _step(model, optimizer, ctx, parameters, take, counts, index=index,
                     h1_before=h1_steps, expected_known=expected)
        steps.append(step)
        h1_steps = step["h1_optimizer_step"]
        _need(old._outside(model) == outside, "IMMUTABLE_OUTSIDE")
        cursor = index + 1
        if cursor % PREFIX_CURSOR == 0 or cursor == PACKETS:
            name = ("FINAL" if cursor == PACKETS else "CURSOR") + str(cursor).zfill(6)
            saved = old.previous._checkpoint(model, optimizer, trajectory, binding, cursor, steps,
                                             checkpoint_scores, live, Path(root), name, counts)
            checkpoints[name] = saved
            if cursor == PREFIX_CURSOR:
                restored = _strict_prefix_roundtrip(model, optimizer, trajectory, binding, saved, runtime,
                                                    live, steps, checkpoint_scores, counts)
    phases["training_and_checkpoints_seconds"] = price._price_phase_time() - started
    _need(tuple(checkpoints) == CHECKPOINT_NAMES and restored is not None
          and counts["logical_batches_consumed"] == counts["optimizer_updates"] == counts["backward_calls"] == PACKETS
          and counts["NN_forwards"] == PACKETS and counts["forward_rows"] == ROWS and h1_steps == 3680
          and counts["checkpoint_writes"] == counts["checkpoint_readbacks"]
          == counts["checkpoint_prepublication_roundtrips"] == len(CHECKPOINT_NAMES)
          and counts["checkpoint_loads"] == counts["model_restores"] == 1, "COMPLETE_NATIVE_TRAIN_EPOCH")
    train.release_phase_allocator_cache(model, optimizer, label="TRAIN_to_final_readout")
    started = price._price_phase_time()
    forecast, packet = _frozen_forecast(model, ctx, counts, root)
    phases["frozen_forecast_seconds"] = price._price_phase_time() - started
    started = price._price_phase_time()
    comparison = _comparison(ctx, packet, counts)
    phases["TRAIN_comparison_seconds"] = price._price_phase_time() - started
    peak = torch.cuda.max_memory_reserved(device)
    _need(counts["NN_forwards"] == counts["provider_packet_gathers"] == 2 * PACKETS
          and counts["forward_rows"] == 2 * ROWS and counts["score_calls"] == 1
          and 0 < peak <= cuda_owner.LARGER_VRAM_MAX, "EXACT_FROZEN_TRAIN_BUDGET")
    return {"method": METHOD, "factory": factory, "initial_reference_authentication": initial,
            "trajectory": trajectory, "steps": steps, "checkpoints": checkpoints, "counts": counts,
            "price_optimizer_steps": steps[-1]["price_optimizer_step"], "h1_optimizer_steps": h1_steps,
            "strict_prefix_restore_verified": True, "strict_prefix_restore": restored,
            "TRAIN_FINAL": forecast, "comparison": comparison, "runtime": live, "cuda_peak_reserved_bytes": peak,
            "axis_proof": {key: qualification[key] for key in ("input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256")},
            "phase_timing": {"clock": "time.monotonic", "CUDA_completion": "synchronized_GPU_phase_boundaries", **phases},
            "TRAIN_only": True, "test_data_used": False}
