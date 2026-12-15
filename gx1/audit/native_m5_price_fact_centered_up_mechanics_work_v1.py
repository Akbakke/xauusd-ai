"""Bounded WARM/COLD optimizer mechanics for the centered AUX0 UP gradient."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import native_m5_price_fact_centered_up_gradient_probe_work_v1 as probe
from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as route
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import AXES, BATCH, cuda_owner, frozen, legacy
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


COMMON_INPUTS = ("aux0_plan", "aux0_result", "batch_support_result", "batch_support_terminal",
                 "feature_archive", "train_truth")
INPUT_KEYS = {"warm": (*COMMON_INPUTS, "initial_prediction"),
              "cold": (*COMMON_INPUTS, "warm_plan", "warm_result", "warm_terminal", "warm_checkpoint")}
PAYLOAD_KEYS = {"warm": ("feature_archive", "train_truth", "initial_prediction"),
                "cold": ("feature_archive", "train_truth", "warm_checkpoint")}
CHECKPOINT_NAMES = {"warm": ("CURSOR001", "REFERENCE_CURSOR003"), "cold": ("REPLAYED_CURSOR003",)}
WARM_BATCHES = (0, *probe.BATCHES)
COUNT_KEYS = ("context_loads", "feature_archive_decodes", "feature_arrays_decoded", "provider_packet_gathers",
              "NN_forwards", "forward_rows", "initial_prediction_archive_decodes", "initial_prediction_arrays_decoded",
              "model_constructions", "optimizer_constructions", "backward_calls", "optimizer_updates",
              "checkpoint_loads", "model_restores", "checkpoint_writes", "checkpoint_readbacks",
              "checkpoint_prepublication_roundtrips")
MEAN, NONZERO, UP = PRICE_KEYS = objective.PRICE_FACT_OUTPUT_KEYS


def prepare(inputs, *, role):
    """Authenticate the shared source, original factory and any WARM restore metadata."""
    frozen.need(role in INPUT_KEYS and set(inputs) == set(INPUT_KEYS[role]), "CENTERED_UP_MECHANICS_INPUTS")
    old_result = frozen._read(inputs["aux0_result"])
    original = old_result["checkpoints"]["FINAL003694"]
    prepared = probe.prepare({**{key: inputs[key] for key in COMMON_INPUTS},
                              "aux0_checkpoint": original["checkpoint"], "aux0_checkpoint_receipt": original["receipt"]})
    aux0 = prepared["aux0"]
    aux_inputs = aux0["inputs"]
    initial = {key: frozen._read(aux_inputs[key]) for key in ("initial_plan", "initial_result", "initial_terminal")}
    ep, result, terminal = (initial[key] for key in ("initial_plan", "initial_result", "initial_terminal"))
    frozen.need(aux0["recipe"] == execution.RECIPE and ep["role"] == result["role"] == "initial"
                and ep["metadata"]["model_contract"] == aux0["metadata"]["model_contract"] == result["factory"]["model_contract"]
                and result["complete"] is True and result["training_performed"] is result["old_weights_loaded"] is False
                and result["test_data_used"] is terminal["test_data_used"] is False
                and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
                and result["plan"] == terminal["plan"] == aux_inputs["initial_plan"]
                and terminal["result"] == aux_inputs["initial_result"]
                and result["readout"]["prediction"]["arrays"] == aux_inputs["initial_prediction"]
                and result["readout"]["actual_device_7250_outputs_match_factory_exactly"] is True,
                "CENTERED_UP_MECHANICS_AUTHENTIC_ORIGINAL_INITIAL")
    census = frozen._read(inputs["batch_support_result"])
    axis = frozen._read(census["plan"])["metadata"]["batch_proof"][0]
    step = old_result["steps"][0]
    frozen.need(step["logical_index"] == step["canonical_batch"] == 0 and axis["rows"] == step["rows"] == BATCH
                and all(axis[key + "_sha256"] == step[key + "_sha256"] for key in AXES)
                and axis["known"] == [step["price_known_counts"][column] for column in route.LEAD_COLUMNS],
                "CENTERED_UP_MECHANICS_AUTHENTIC_BATCH_ZERO")
    prepared["panels"] = {0: axis, **prepared["panels"]}
    prepared["initial"] = initial
    if role == "warm":
        frozen.need(inputs["initial_prediction"] == aux_inputs["initial_prediction"], "CENTERED_UP_MECHANICS_INITIAL_REF")
        return prepared

    warm_plan, warm_result, warm_terminal = (frozen._read(inputs[key]) for key in ("warm_plan", "warm_result", "warm_terminal"))
    warm = warm_result["measured"]
    frozen.need(warm_plan["inputs"] == {**{key: inputs[key] for key in COMMON_INPUTS},
                                       "initial_prediction": aux_inputs["initial_prediction"]}
                and warm_result["plan"] == warm_terminal["plan"] == inputs["warm_plan"]
                and warm_terminal["result"] == inputs["warm_result"]
                and warm_result["claim"] == warm_terminal["claim"]
                and warm_terminal["status"] == "COMPLETE" and warm_terminal["exit_code"] == 0
                and warm_terminal["source_unchanged"] is True
                and warm_terminal["test_data_used"] is warm_result["test_data_used"] is warm["test_data_used"] is False
                and warm["counts"]["optimizer_updates"] == len(WARM_BATCHES) and warm["initial_forward"]["exact_logits"] is True
                and [step["canonical_batch"] for step in warm["steps"]] == list(WARM_BATCHES),
                "CENTERED_UP_MECHANICS_COMPLETED_OWN_WARM")
    slots = [warm["checkpoints"][name] for name in CHECKPOINT_NAMES["warm"]]
    first, reference = (frozen._read(slot["receipt"]) for slot in slots)
    frozen.need(all(row == slot["receipt_document"] and row["checkpoint"] == slot["checkpoint"]
                    for row, slot in zip((first, reference), slots, strict=True)), "CENTERED_UP_MECHANICS_DISK_WARM_RECEIPTS")
    frozen.need(first["plan"] == reference["plan"] == inputs["warm_plan"]
                and first["checkpoint"] == inputs["warm_checkpoint"]
                and first["parent_process"] == reference["parent_process"]
                and (first["cursor"], reference["cursor"]) == (1, len(WARM_BATCHES))
                and all(row["cursor_semantics"] == "selected_qualification_batch_count_not_scientific_TRAIN_prefix"
                        and row["selected_canonical_batches"] == list(WARM_BATCHES)
                        and set(row["proof"]) == frozen.FULL10 for row in (first, reference)),
                "CENTERED_UP_MECHANICS_AUTHENTIC_WARM_FULL10")
    prepared["warm"] = {"plan": inputs["warm_plan"], "result": warm, "checkpoint": first, "reference": reference}
    return prepared


def _trajectory(aux0, source_owners, parameter_names, panels, runtime):
    original = price._price_training_trajectory(aux0, parameter_names)
    schedule = original["schedule"]
    frozen.need(tuple(panels) == WARM_BATCHES and all(schedule["update_flags"][index] for index in WARM_BATCHES),
                "CENTERED_UP_MECHANICS_PROTECTED_BATCH_ORDER")
    return {**original, "source_owners": source_owners,
            "runtime_compatibility": {key: runtime[key] for key in ("library_versions", "gpu")},
            "schedule": {**schedule, "logical_batches": len(WARM_BATCHES), "update_flags": [True] * len(WARM_BATCHES),
                         "qualification_batch_order": list(WARM_BATCHES),
                         "scope": "factory_B96_mixed_B96_and_tail_B22_qualification_only"},
            "up_gradient_routing": {"method": route.ROUTING_ID, "lead_minutes": list(route.LEAD_MINUTES),
                                    "batch_proof": {str(index): panels[index] for index in WARM_BATCHES}}}


def _forward(model, ctx, truth, counts):
    context = {**ctx, "target": {"source_rows": truth["source_rows"]}}
    return price._price_forward(model, context, np.arange(len(truth["issue_ns"]), dtype=np.int64), counts)


def _initial_forward(model, ctx, truth, reference, counts):
    import torch

    before = legacy.cuda_state(model)
    with torch.no_grad():
        output = _forward(model, ctx, truth, counts)
    start = probe.BATCHES[0] * BATCH
    stop = start + len(truth["issue_ns"])
    hashes = {key: frozen.digest(value.detach().cpu().numpy()) for key, value in output.items()}
    frozen.need(set(output) == set(reference) and all(
        hashes[key] == frozen.digest(np.ascontiguousarray(reference[key][start:stop])) for key in output)
        and legacy.cuda_state(model) == before, "CENTERED_UP_MECHANICS_EXACT_NATIVE_INITIAL_LOGITS")
    return {"rows": len(truth["issue_ns"]), "exact_logits": True, "output_sha256": hashes,
            **{key + "_sha256": frozen.digest(truth[key]) for key in AXES}}


def _packets(inputs, prepared, visits):
    task = prepared["docs"]["price_fact_task_contract"]
    truth = decode_selected(inputs["train_truth"], task["array_headers"], probe.TRUTH_KEYS)
    packets = {}
    for index in visits:
        panel = prepared["panels"][index]
        start = index * BATCH
        packet = {key: value[start:start + panel["rows"]].copy() for key, value in truth.items()}
        targets.require_price_fact_truth(packet, fold_upper_ns=task["fit_cutoff_ns"])
        known = packet["net_price_known"][:, route.LEAD_COLUMNS].sum(axis=0).tolist()
        frozen.need(all(frozen.digest(packet[key]) == panel[key + "_sha256"] for key in AXES)
                    and known == panel["known"] and ("support" not in panel or probe._support(packet) == panel["support"]),
                    "CENTERED_UP_MECHANICS_BINARY_BATCH_IDENTITY")
        packets[index] = packet
    return packets


def _preclip(model, output, hidden, truth, rms, scale):
    import torch

    heads = model.readout.price_fact_heads
    original, masks = price._price_direct_oracle(output, truth, fit_rms_bps=rms, scale=scale)
    original = {key: value.to(hidden.dtype).to(torch.float64) for key, value in zip(PRICE_KEYS, original, strict=True)}
    routed = dict(original)
    delta = torch.zeros_like(original[UP])
    support = probe._support(truth)
    mixed = []
    for lead, column in zip(route.LEAD_MINUTES, route.LEAD_COLUMNS, strict=True):
        cell = support[str(lead)]
        if cell["DOWN"] and cell["UP"]:
            mixed.append(lead)
            valid = masks[2][:, column]
            delta[valid, column] = -original[UP][valid, column].mean()
    routed[UP] = original[UP] + delta
    h = hidden.detach().to(torch.float64)
    weights = {key: heads[key].weight.detach().to(torch.float64) for key in PRICE_KEYS}
    # Each native head takes its own M5 view. This retained gradient belongs to the UP input view.
    expected_hidden = routed[UP] @ weights[UP]
    hidden_magnitude = (original[UP].abs() + delta.abs()) @ weights[UP].abs()
    eps = torch.finfo(hidden.dtype).eps

    def match(actual, expected, magnitude, terms, reason="CENTERED_UP_MECHANICS_PRECLIP_ORACLE"):
        frozen.need(actual is not None and bool(torch.isfinite(actual).all())
                    and bool(((actual.to(torch.float64) - expected).abs() <= (32 + 4 * terms) * eps * magnitude).all()),
                    reason)

    for key in PRICE_KEYS:
        magnitude = original[key].abs()
        if key == UP:
            magnitude = magnitude + delta.abs()
        match(heads[key].weight.grad, routed[key].T @ h, magnitude.T @ h.abs(), len(hidden))
        match(heads[key].bias.grad, original[key].sum(dim=0), original[key].abs().sum(dim=0), len(hidden))
    match(hidden.grad, expected_hidden, hidden_magnitude, len(targets.PRICE_FACT_HORIZONS),
          "CENTERED_UP_MECHANICS_PRECLIP_UP_VIEW_ORACLE")
    frozen.need(all(parameter.grad is None for name, parameter in model.named_parameters()
                    if name.startswith("readout.") and not name.startswith("readout.price_fact_heads.")),
                "CENTERED_UP_MECHANICS_AUX0_AUXILIARY_GRADIENTS_ABSENT")

    long_hidden_delta = {str(lead): float(torch.linalg.vector_norm(delta[:, column, None] * weights[UP][column]))
                         for lead, column in zip(route.LEAD_MINUTES[-2:], route.LEAD_COLUMNS[-2:], strict=True)}
    return {"mixed_leads": mixed, "known": support, "price_weight_and_original_bias_oracle": True,
            "live_hidden_vjp_oracle": True, "long_hidden_correction_l2": long_hidden_delta,
            "hidden_vjp_l2": float(torch.linalg.vector_norm(hidden.grad)),
            "route_delta_l2": float(torch.linalg.vector_norm(delta @ weights[UP])),
            "up_weight_gradient_sha256": cuda_owner.state_sha(heads[UP].weight.grad),
            "up_bias_gradient_sha256": cuda_owner.state_sha(heads[UP].bias.grad)}


def _training_step(model, optimizer, ctx, truth, counts, *, logical, canonical, recipe):
    import torch

    optimizer.zero_grad(set_to_none=True)
    heads = model.readout.price_fact_heads
    trace = []

    def observe(_module, args):
        frozen.need(len(args) == 1 and not trace, "CENTERED_UP_MECHANICS_ONE_UP_INPUT")
        trace.append(args[0])

    handle = heads[UP].register_forward_pre_hook(observe)
    try:
        output = _forward(model, ctx, truth, counts)
    finally:
        handle.remove()
    frozen.need(len(trace) == 1, "CENTERED_UP_MECHANICS_LIVE_UP_INPUT")
    hidden = trace[0]
    hidden.retain_grad()
    stats = ctx["price_statistics"]
    rms = torch.as_tensor(stats["RMS_bps_float64"], dtype=torch.float64, device=hidden.device)
    net = torch.as_tensor(truth["net_change_bps"], device=hidden.device)
    known = torch.as_tensor(truth["net_price_known"], device=hidden.device)
    price_output = {key: output[key] for key in PRICE_KEYS}
    routed_up = route.route_centered_up_gradient(output[UP], hidden, heads[UP].weight, net, known)
    frozen.need(probe._same_bits(routed_up, output[UP]), "CENTERED_UP_MECHANICS_EXACT_NATIVE_FORWARD")
    packet = objective.price_fact_loss_sums(
        model_output={**price_output, UP: routed_up}, price_truth=truth, fit_rms_bps=rms,
        fold_upper_ns=stats["fit_cutoff_ns"],
    )
    factor, train_m = stats["rows"] / BATCH, stats["global_TRAIN_M"]
    loss = factor * packet["numerator"] / train_m
    frozen.need(packet["observed_denominator"] > 0, "CENTERED_UP_MECHANICS_SUPPORTED_TRAIN_STEP")
    loss.backward()
    counts["backward_calls"] += 1
    proof = _preclip(model, price_output, hidden, truth, rms, factor / train_m)
    if logical == 0:
        frozen.need(all(torch.count_nonzero(heads[key].weight).item() == 0 for key in PRICE_KEYS)
                    and any(torch.count_nonzero(heads[key].weight.grad).item() > 0 for key in PRICE_KEYS)
                    and proof["hidden_vjp_l2"] == proof["route_delta_l2"] == 0.0,
                    "CENTERED_UP_MECHANICS_FACTORY_ZERO_WEIGHT_AND_HIDDEN_GRADIENT")
    if canonical == probe.BATCHES[0]:
        frozen.need(proof["mixed_leads"] == list(route.LEAD_MINUTES)
                    and all(value > 0 for value in proof["long_hidden_correction_l2"].values()),
                    "CENTERED_UP_MECHANICS_MIXED_LONG_LIVE_HIDDEN_CORRECTION")
    if canonical == probe.BATCHES[1]:
        frozen.need(proof["mixed_leads"] == list(route.LEAD_MINUTES[:3])
                    and all(value == 0 for value in proof["long_hidden_correction_l2"].values()),
                    "CENTERED_UP_MECHANICS_TAIL_LONG_NO_CORRECTION")

    bias = heads[UP].bias.grad.detach().clone()
    max_norm = recipe["gradient_clip_norm"]
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                         max_norm, error_if_nonfinite=True)
    clip = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    frozen.need(probe._same_bits(heads[UP].bias.grad, bias * clip), "CENTERED_UP_MECHANICS_EXACT_CLIP_COEFFICIENT")
    optimizer.step()
    counts["optimizer_updates"] += 1
    optimizer.zero_grad(set_to_none=True)
    frozen.need(all(p.grad is None for p in model.parameters()), "CENTERED_UP_MECHANICS_PARAMETER_GRADS_CLEARED")
    return {
        "logical_index": logical, "canonical_batch": canonical, "rows": len(hidden), "optimizer_update_applied": True,
        "native_forward_bitexact": True, "observed_denominator": packet["observed_denominator"], "frozen_TRAIN_M": train_m,
        "price_MSE_sum": float(packet["price_MSE_sum"].detach()),
        "price_ternary_NLL_sum": float(packet["price_ternary_NLL_sum"].detach()), "loss": float(loss.detach()),
        "preclip_total_norm": float(norm), "applied_clip_scale": float(clip), "preclip": proof,
        **{key + "_sha256": frozen.digest(truth[key]) for key in AXES},
    }


def _restore_warm(model, optimizer, trajectory, prepared, runtime, counts):
    import torch

    warm = prepared["warm"]
    receipt = warm["checkpoint"]
    binding = receipt["checkpoint"]
    frozen.need(warm["result"]["trajectory"] == trajectory, "CENTERED_UP_MECHANICS_WARM_TRAJECTORY")
    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    frozen.need(frozen.ref(binding["path"]) == binding, "CENTERED_UP_MECHANICS_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(binding["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    train.strict_restore(model, optimizer, checkpoint, trajectory=trajectory, original_plan_ref=warm["plan"],
                         expected_cursor=1, current_runtime=runtime, expected_state_proof=receipt["proof"],
                         optimizer_parameter_names=trajectory["optimizer_parameter_names"])
    frozen.need(frozen.ref(binding["path"]) == binding and checkpoint["steps"] == warm["result"]["steps"][:1]
                and price._old()._outside(model) == receipt["outside"], "CENTERED_UP_MECHANICS_CHECKPOINT_AFTER_SHA")
    counts["model_restores"] += 1
    return deepcopy(checkpoint["steps"]), deepcopy(checkpoint["scores"]), receipt["proof"]


def _cold_parity(actual, reference, steps, warm_steps):
    frozen.need(actual["proof"] == reference["proof"] and set(actual["proof"]) == frozen.FULL10
                and actual["outside"] == reference["outside"] and actual["plan"] == reference["plan"]
                and actual["cursor"] == reference["cursor"] == len(WARM_BATCHES)
                and actual["selected_canonical_batches"] == reference["selected_canonical_batches"] == list(WARM_BATCHES)
                and actual["parent_process"] != reference["parent_process"] and steps == warm_steps,
                "CENTERED_UP_MECHANICS_COLD_FULL10_BITEXACT")
    return {"fresh_process": True, "full10_bitexact": True, "outside_bitexact": True, "step_history_exact": True}


def run(inputs, *, role, runtime, binding, root, source_owners):
    """Execute the exactly admitted native optimizer mechanics phase."""
    import torch

    frozen.need(not torch.cuda.is_initialized(), "CENTERED_UP_MECHANICS_NO_EARLY_CUDA")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs, role=role)
    warm = role == "warm"
    visits = WARM_BATCHES if warm else probe.BATCHES
    packets = _packets(inputs, prepared, visits)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = price._old()
    if warm:
        initial_reference, initial_proof = price._price_initial_constants(
            aux0, prepared["initial"], {"rows": docs["price_fact_fit_statistics"]["rows"]}, counts,
        )
    else:
        initial_proof = prepared["warm"]["result"]["initial_reference_authentication"]
    provider = frozen._load_provider(aux0, counts)
    input_binding = docs["input_binding"]
    axes = [np.concatenate([packet[key] for packet in packets.values()]) for key in AXES]
    qualified = frozen._qualify_provider(provider, *axes, docs["normalization"], input_binding)
    live = cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    model = price._build_price_model(aux0, docs, {}, torch.device(live["device"]))
    counts["model_constructions"] += 1
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    frozen.need(factory == prepared["initial"]["initial_result"]["factory"], "CENTERED_UP_MECHANICS_FRESH_NATIVE_FACTORY")
    context = {"provider": provider, "input_binding": input_binding, "price_statistics": docs["price_fact_fit_statistics"]}
    if warm:
        model.eval()
        initial_forward = _initial_forward(model, context, packets[probe.BATCHES[0]], initial_reference, counts)
        del initial_reference
    else:
        initial_forward = prepared["warm"]["result"]["initial_forward"]

    model.train(True)
    outside = old._outside(model)
    recipe = aux0["recipe"]
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **recipe["optimizer"])
    counts["optimizer_constructions"] += 1
    trajectory = _trajectory(aux0, source_owners, names, prepared["panels"], runtime)
    scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    steps, checkpoints, restored, parity = [], {}, None, None
    origin, start = binding, 0
    if not warm:
        steps, warm_scores, restored = _restore_warm(model, optimizer, trajectory, prepared, runtime, counts)
        frozen.need(warm_scores == scores, "CENTERED_UP_MECHANICS_EXACT_WARM_INITIAL_REFERENCE")
        origin, start = prepared["warm"]["plan"], 1
    for logical, canonical in enumerate(visits, start=start):
        steps.append(_training_step(model, optimizer, context, packets[canonical], counts,
                                    logical=logical, canonical=canonical, recipe=recipe))
        frozen.need(old._outside(model) == outside, "CENTERED_UP_MECHANICS_IMMUTABLE_OUTSIDE")
        cursor = logical + 1
        if cursor in (1, len(WARM_BATCHES)):
            name = "CURSOR001" if cursor == 1 else CHECKPOINT_NAMES[role][-1]
            checkpoints[name] = old.previous._checkpoint(model, optimizer, trajectory, origin, cursor, steps, scores,
                                                         live, Path(root), name, counts)
    frozen.need(tuple(checkpoints) == CHECKPOINT_NAMES[role], "CENTERED_UP_MECHANICS_EXACT_CHECKPOINT_OUTPUTS")
    if not warm:
        previous = prepared["warm"]
        parity = _cold_parity(checkpoints[CHECKPOINT_NAMES[role][-1]]["receipt_document"],
                              previous["reference"], steps, previous["result"]["steps"])

    expected_forwards = len(visits) + int(warm)
    expected_rows = sum(len(packet["issue_ns"]) for packet in packets.values()) + (BATCH if warm else 0)
    frozen.need(counts["NN_forwards"] == counts["provider_packet_gathers"] == expected_forwards
                and counts["forward_rows"] == expected_rows
                and counts["optimizer_updates"] == counts["backward_calls"] == len(visits)
                and counts["checkpoint_loads"] == counts["model_restores"] == int(not warm)
                and counts["initial_prediction_archive_decodes"] == int(warm)
                and counts["initial_prediction_arrays_decoded"] == 16 * int(warm)
                and counts["checkpoint_writes"] == counts["checkpoint_readbacks"]
                == counts["checkpoint_prepublication_roundtrips"] == len(checkpoints),
                "CENTERED_UP_MECHANICS_EXACT_PHASE_BUDGET")
    peak = torch.cuda.max_memory_reserved(torch.device(live["device"]))
    frozen.need(0 < peak <= cuda_owner.LARGER_VRAM_MAX, "CENTERED_UP_MECHANICS_CUDA_MEMORY_CAP")
    return {"role": role, "method": route.ROUTING_ID, "counts": counts, "factory": factory,
            "trajectory": trajectory, "steps": steps, "checkpoints": checkpoints,
            "restored_full10_proof": restored, "cold_parity": parity,
            "initial_reference_authentication": initial_proof, "initial_forward": initial_forward,
            "initial_prediction_accessed": warm, "runtime": live, "cuda_peak_reserved_bytes": peak,
            "axis_proof": {key: qualified[key] for key in (
                "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256")},
            "test_data_used": False, "fit_calls": 0}
