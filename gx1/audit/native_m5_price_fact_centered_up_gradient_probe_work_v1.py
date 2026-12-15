"""Frozen native AUX0 VJP comparison on the prebound mixed B96 and B22 tail."""

from contextlib import ExitStack
from math import pi, sqrt

import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as route
from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as capture
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import (
    AXES, BATCH, CURSOR, MODEL_DOCUMENTS, PRICE_TRAIN_ROWS, cuda_owner, frozen, legacy,
)
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


PAYLOAD_KEYS = ("feature_archive", "train_truth", "aux0_checkpoint")
INPUT_KEYS = ("aux0_plan", "aux0_result", "aux0_checkpoint_receipt",
              "batch_support_result", "batch_support_terminal", *PAYLOAD_KEYS)
BATCHES = (2, 3693)
EXPECTED_ROWS = (96, 22)
TRUTH_KEYS = tuple(targets.PRICE_FACT_ARRAY_DTYPES)
MEAN, NONZERO, UP = PRICE_KEYS = objective.PRICE_FACT_OUTPUT_KEYS
SUPPORT_KEYS = ("DOWN", "EXACT_ZERO", "UP", "UNKNOWN")
COUNT_KEYS = ("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
              "provider_packet_gathers", "NN_forwards", "forward_rows", "autograd_grad_calls")


def prepare(inputs):
    """Bind AUX0 FINAL and the completed label-only census before binary I/O."""
    frozen.need(set(inputs) == set(INPUT_KEYS), "CENTERED_UP_PROBE_INPUTS")
    aux0, result, receipt, census, terminal = (frozen._read(inputs[key]) for key in INPUT_KEYS[:5])
    aux_inputs = aux0["inputs"]
    final = result["checkpoints"]["FINAL003694"]
    snapshot = frozen._read(aux_inputs["feature_snapshot"])
    frozen.need(aux0["role"] == "scientific" and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
                and all(aux0[key] is False for key in ("TEST_authorized", "TEST_read_allowed", "M1_used", "GC_used"))
                and result["plan"] == receipt["plan"] == inputs["aux0_plan"] and result["complete"] is True
                and result["test_data_used"] is False and result["SCORE_rows"] == 0
                and final["receipt"] == inputs["aux0_checkpoint_receipt"] and final["receipt_document"] == receipt
                and final["checkpoint"] == receipt["checkpoint"] == inputs["aux0_checkpoint"]
                and receipt["cursor"] == CURSOR and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
                and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
                and aux_inputs["feature_archive"] == snapshot["archive"] == inputs["feature_archive"]
                and snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"]
                == frozen.contract.UPPER_NS and aux_inputs["price_fact_target_arrays"] == inputs["train_truth"],
                "CENTERED_UP_PROBE_EXACT_AUX0_FINAL")
    frozen.need(terminal["status"] == "COMPLETE" and type(terminal["exit_code"]) is int and terminal["exit_code"] == 0
                and terminal["result"] == inputs["batch_support_result"] and terminal["plan"] == census["plan"]
                and terminal["claim"] == census["claim"] and terminal["source_unchanged"] is True
                and terminal["test_data_used"] is census["test_data_used"] is False
                and census["TRAIN_only"] is True and all(census[key] == 0 for key in (
                    "fit_calls", "optimizer_updates", "NN_forwards", "model_or_checkpoint_opens")),
                "CENTERED_UP_PROBE_COMPLETED_LABEL_CENSUS")
    census_plan = frozen._read(census["plan"])
    meta, report = census_plan["metadata"], census["batch_support"]
    docs = {key: frozen._read(aux_inputs[key]) for key in MODEL_DOCUMENTS}
    task = targets.require_price_fact_task(docs["price_fact_task_contract"])
    stats = targets.require_price_fact_statistics(docs["price_fact_fit_statistics"], price_fact_task_contract=task,
                                                 base_full_day_fit_statistics=docs["direction_path_fit_statistics"])
    schedule, steps = result["trajectory"]["schedule"], result["steps"]
    frozen.need(census_plan["inputs"] == {"train_truth": inputs["train_truth"]}
                and task["rows"] == stats["rows"] == report["rows"] == PRICE_TRAIN_ROWS
                and task["fit_cutoff_ns"] == stats["fit_cutoff_ns"] == frozen.contract.TRAIN_UPPER_NS
                and meta["truth_headers"] == task["array_headers"] and meta["fit_statistics"] == stats
                and meta["lead_minutes"] == report["lead_minutes"] == list(route.LEAD_MINUTES)
                and schedule["batch_rows"] == report["batch_rows"] == BATCH and schedule["tail_rows"] == report["tail_rows"] == 22
                and len(steps) == schedule["batches_per_pass"] == report["batches"] == len(meta["batch_proof"]) == CURSOR
                and schedule["qualification_batch_order"] == [] and "canonical_batch_order" not in schedule,
                "CENTERED_UP_PROBE_EXACT_TRAIN_ARCHIVE_AND_SCHEDULE")
    panels = {}
    for index, rows, selected in zip(BATCHES, EXPECTED_ROWS, ("earliest_full_mixed_all_leads", "tail"), strict=True):
        axis, step, label = meta["batch_proof"][index], steps[index], report[selected]
        frozen.need(step["canonical_batch"] == step["logical_index"] == label["batch_index"] == index
                    and axis["rows"] == step["rows"] == label["rows"] == rows
                    and all(axis[key + "_sha256"] == step[key + "_sha256"] for key in AXES)
                    and all(axis[key + "_sha256"] == label[key + "_sha256"] for key in AXES if key + "_sha256" in label)
                    and axis["known"] == [step["price_known_counts"][j] for j in route.LEAD_COLUMNS]
                    == [label["leads"][str(lead)]["known"] for lead in route.LEAD_MINUTES],
                    "CENTERED_UP_PROBE_PINNED_BATCH")
        panels[index] = {**axis, "support": {
            str(lead): {key: label["leads"][str(lead)][key] for key in SUPPORT_KEYS} for lead in route.LEAD_MINUTES
        }}
    frozen.need(all(cell["DOWN"] and cell["UP"] for cell in panels[BATCHES[0]]["support"].values())
                and panels[BATCHES[0]]["support"]["1440"]["DOWN"] == 1
                and panels[BATCHES[0]]["support"]["1440"]["UP"] == 95
                and panels[BATCHES[1]]["known"][-2:] == [0, 0], "CENTERED_UP_PROBE_MIXED_AND_TAIL_ROLES")
    return {"aux0": aux0, "receipt": receipt, "docs": docs, "panels": panels,
            "restore_plan": {"recipe": aux0["recipe"], "metadata": {}, "inputs": {
                "parent_scientific_plan": inputs["aux0_plan"], "parent_scientific_result": inputs["aux0_result"],
                "checkpoint": inputs["aux0_checkpoint"], "initial_result": aux_inputs["initial_result"],
            }}}


def _support(truth):
    net, known = truth["net_change_bps"], truth["net_price_known"]
    report = {}
    for lead, column in zip(route.LEAD_MINUTES, route.LEAD_COLUMNS, strict=True):
        present = known[:, column]
        observed = net[present, column]
        report[str(lead)] = {
            "DOWN": int(np.count_nonzero(observed < 0)), "EXACT_ZERO": int(np.count_nonzero(observed == 0)),
            "UP": int(np.count_nonzero(observed > 0)), "UNKNOWN": int(np.count_nonzero(~present)),
        }
    return report


def _packets(inputs, prepared):
    task = prepared["docs"]["price_fact_task_contract"]
    truth = decode_selected(inputs["train_truth"], task["array_headers"], TRUTH_KEYS)
    packets = {}
    for index, panel in prepared["panels"].items():
        start = index * BATCH
        packet = {key: value[start:start + panel["rows"]].copy() for key, value in truth.items()}
        targets.require_price_fact_truth(packet, fold_upper_ns=task["fit_cutoff_ns"])
        frozen.need(all(frozen.digest(packet[key]) == panel[key + "_sha256"] for key in AXES)
                    and _support(packet) == panel["support"], "CENTERED_UP_PROBE_BINARY_BATCH_IDENTITY")
        packets[index] = packet
    return packets


def _same_bits(left, right):
    import torch

    return (left is None and right is None) or (
        left is not None and right is not None and left.dtype == right.dtype and left.shape == right.shape
        and torch.equal(left.detach().reshape(-1).contiguous().view(torch.uint8),
                        right.detach().reshape(-1).contiguous().view(torch.uint8))
    )


def _delta_report(original, routed, expected, magnitude, *, terms):
    import torch

    actual = routed.to(torch.float64) - original.to(torch.float64)
    error = (actual - expected).abs()
    eps = torch.finfo(original.dtype).eps
    # Bound F32 accumulation using absolute products and the size of the native VJP.
    bound = eps * ((16 + 4 * terms) * magnitude + 16 * (original.abs().to(torch.float64) + expected.abs()))
    frozen.need(bool(torch.isfinite(actual).all()) and bool((error <= bound).all()),
                "CENTERED_UP_PROBE_EXPECTED_VJP_CORRECTION")
    return {"expected_l2": float(torch.linalg.vector_norm(expected)), "actual_l2": float(torch.linalg.vector_norm(actual)),
            "max_abs_error": float(error.max()), "max_abs_bound": float(bound.max())}


def compare(model, output, hidden, projection_input, projection_output, truth, *,
            fit_rms_bps, fold_upper_ns, fit_rows, train_M):
    """Use identical native tensors and exactly two VJPs to verify the model-side correction."""
    import torch

    rows = len(hidden)
    dense = model.backbone.entry_q_joint_in
    heads = model.readout.price_fact_heads
    frozen.need(projection_input.shape == (rows, 5, dense.in_features)
                and projection_output.shape == (rows, 5, dense.out_features)
                and hidden.shape == (rows, dense.out_features)
                and _same_bits(hidden, torch.nn.functional.gelu(projection_output.detach().contiguous())[:, 0]),
                "CENTERED_UP_PROBE_LIVE_M5_PROJECTION")
    before = {key: output[key] for key in PRICE_KEYS}
    net = torch.as_tensor(truth["net_change_bps"], device=hidden.device)
    known = torch.as_tensor(truth["net_price_known"], device=hidden.device)
    routed_up = route.route_centered_up_gradient(before[UP], hidden, heads[UP].weight, net, known)
    after = {**before, UP: routed_up}
    base_packet, routed_packet = (objective.price_fact_loss_sums(
        model_output=arm, price_truth=truth, fit_rms_bps=fit_rms_bps, fold_upper_ns=fold_upper_ns,
    ) for arm in (before, after))
    fit_factor = fit_rows / BATCH
    base_loss, routed_loss = (fit_factor * packet["numerator"] / train_M for packet in (base_packet, routed_packet))
    frozen.need(_same_bits(before[UP], routed_up) and _same_bits(base_loss, routed_loss)
                and all(_same_bits(base_packet[key], routed_packet[key]) for key in (
                    "numerator", "price_MSE_sum", "price_ternary_NLL_sum", "known_counts"))
                and base_packet["observed_denominator"] == routed_packet["observed_denominator"] > 0,
                "CENTERED_UP_PROBE_EXACT_NATIVE_AUX0_LOSS")

    aux = tuple(value for key, value in output.items() if key not in PRICE_KEYS and value.requires_grad)
    parameters = {"hidden": hidden, "projection_weight": dense.weight}
    for key in PRICE_KEYS:
        parameters[key + "_weight"] = heads[key].weight
        parameters[key + "_bias"] = heads[key].bias
    selected = tuple(parameters.values())
    aux_keys = tuple(f"aux_output_{index}" for index in range(len(aux)))
    names = (*PRICE_KEYS, *parameters, *aux_keys)
    original = dict(zip(names, torch.autograd.grad(
        base_loss, (*(before[key] for key in PRICE_KEYS), *selected, *aux), retain_graph=True, allow_unused=bool(aux),
    ), strict=True))
    modified = dict(zip(names, torch.autograd.grad(
        routed_loss, (*(after[key] for key in PRICE_KEYS), *selected, *aux), allow_unused=bool(aux),
    ), strict=True))
    stable = (*PRICE_KEYS, *(key + "_bias" for key in PRICE_KEYS), MEAN + "_weight", NONZERO + "_weight")
    frozen.need(all(original[key] is not None and _same_bits(original[key], modified[key]) for key in stable)
                and all(original[key] is modified[key] is None for key in aux_keys), "CENTERED_UP_PROBE_EXACT_OTHER_VJPS")

    expected, masks = price._price_direct_oracle(before, truth, fit_rms_bps=fit_rms_bps, scale=fit_factor / train_M)
    eps = torch.finfo(hidden.dtype).eps
    for key, oracle, mask in zip(PRICE_KEYS, expected, masks, strict=True):
        gradient = original[key].to(torch.float64)
        bound = 8 * eps * oracle.abs().clamp_min(fit_factor / train_M)
        frozen.need(bool((gradient[~mask] == 0).all()) and bool(((gradient - oracle).abs() <= bound).all()),
                    "CENTERED_UP_PROBE_NATIVE_F64_LOGIT_ORACLE")

    active, delta = [], torch.zeros_like(original[UP], dtype=torch.float64)
    support = _support(truth)
    for lead, column in zip(route.LEAD_MINUTES, route.LEAD_COLUMNS, strict=True):
        cell = support[str(lead)]
        if cell["DOWN"] and cell["UP"]:
            active.append(lead)
            valid = masks[2][:, column]
            delta[valid, column] = -original[UP][valid, column].to(torch.float64).mean()
    untouched = [column for column in range(delta.shape[1]) if targets.PRICE_FACT_HORIZONS[column] not in active]
    frozen.need(_same_bits(original[UP + "_weight"][untouched], modified[UP + "_weight"][untouched]),
                "CENTERED_UP_PROBE_EXACT_UNTOUCHED_UP_WEIGHT_ROWS")

    values, weights = hidden.detach().to(torch.float64), heads[UP].weight.detach().to(torch.float64)
    d_weight, d_hidden = delta.T @ values, delta @ weights
    raw_hidden_envelope = sum(original[key].abs().to(torch.float64) @ heads[key].weight.detach().abs().to(torch.float64)
                              for key in PRICE_KEYS)
    hidden_envelope = raw_hidden_envelope + delta.abs() @ weights.abs()
    preactivation = projection_output.detach()[:, 0].to(torch.float64)
    gelu_prime = (0.5 * torch.erfc(-preactivation / sqrt(2.0))
                  + preactivation * torch.exp(-0.5 * preactivation.square()) / sqrt(2.0 * pi))
    source = projection_input.detach()[:, 0].to(torch.float64)
    d_backbone = (d_hidden * gelu_prime).T @ source
    backbone_envelope = (hidden_envelope * gelu_prime.abs()).T @ source.abs()
    return {
        "forward_rows": rows, "autograd_grad_calls": 2, "support": support, "mixed_leads": active,
        "exact_forward_and_loss": True, "exact_direct_output_and_bias_vjps": True, "exact_untouched_up_rows": True,
        "native_price_numerator": float(base_packet["numerator"].detach()), "native_aux0_scalar": float(base_loss.detach()),
        "native_frozen_TRAIN_M": train_M,
        "up_weight_delta": _delta_report(original[UP + "_weight"], modified[UP + "_weight"], d_weight,
                                        delta.abs().T @ values.abs(), terms=rows),
        "hidden_delta": _delta_report(original["hidden"], modified["hidden"], d_hidden, hidden_envelope, terms=len(active)),
        "backbone_weight_delta": _delta_report(original["projection_weight"], modified["projection_weight"], d_backbone,
                                              backbone_envelope, terms=rows),
    }


def _forward_panel(model, provider, binding, counts, packet, **loss):
    trace = {}

    def observe_hidden(_module, args):
        frozen.need(len(args) == 1 and "hidden" not in trace, "CENTERED_UP_PROBE_ONE_NATIVE_UP_INPUT")
        trace["hidden"] = args[0]

    def observe_projection(_module, args, output):
        if output.ndim == 3:
            frozen.need(len(args) == 1 and "projection" not in trace, "CENTERED_UP_PROBE_ONE_TF_PROJECTION")
            trace["projection"] = (args[0], output)

    with ExitStack() as hooks:
        hooks.callback(model.readout.price_fact_heads[UP].register_forward_pre_hook(observe_hidden).remove)
        hooks.callback(model.backbone.entry_q_joint_in.register_forward_hook(observe_projection).remove)
        ctx = {"provider": provider, "input_binding": binding, "target": {"source_rows": packet["source_rows"]}}
        output = price._price_forward(model, ctx, np.arange(len(packet["issue_ns"]), dtype=np.int64), counts)
    frozen.need(set(trace) == {"hidden", "projection"}, "CENTERED_UP_PROBE_EXACT_NATIVE_FORWARD_TRACE")
    return compare(model, output, trace["hidden"], *trace["projection"], packet, **loss)


def probe(inputs, *, runtime):
    """Run the frozen genuine batch pair inside the caller's exactly admitted CUDA process."""
    import torch

    frozen.need(not torch.cuda.is_initialized(), "CENTERED_UP_PROBE_NO_EARLY_CUDA")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    packets = _packets(inputs, prepared)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    provider = frozen._load_provider(prepared["aux0"], counts)
    docs = prepared["docs"]
    binding = docs["input_binding"]
    axes = [np.concatenate([packet[key] for packet in packets.values()]) for key in AXES]
    qualification = frozen._qualify_provider(provider, *axes, docs["normalization"], binding)
    model, device_runtime, restore_proof = capture._restored_model(inputs, prepared, runtime)
    device = torch.device(device_runtime["device"])
    torch.cuda.synchronize(device)
    state = legacy.cuda_state(model)
    frozen.need(state["state"] == prepared["receipt"]["proof"]["model_state"] and state["grad_none"]
                and not any(state["modes"].values())
                and all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
                "CENTERED_UP_PROBE_FROZEN_EVAL_MODEL")
    stats = docs["price_fact_fit_statistics"]
    loss = {"fit_rms_bps": torch.as_tensor(stats["RMS_bps_float64"], dtype=torch.float64, device=device),
            "fold_upper_ns": stats["fit_cutoff_ns"], "fit_rows": stats["rows"], "train_M": stats["global_TRAIN_M"]}
    panels = {}
    for index, packet in packets.items():
        report = _forward_panel(model, provider, binding, counts, packet, **loss)
        counts["autograd_grad_calls"] += report["autograd_grad_calls"]
        panels[str(index)] = {**report, **{key + "_sha256": frozen.digest(packet[key]) for key in AXES}}
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_reserved(device)
    mixed = panels[str(BATCHES[0])]
    tail = panels[str(BATCHES[1])]
    frozen.need(mixed["mixed_leads"] == list(route.LEAD_MINUTES) and tail["mixed_leads"] == list(route.LEAD_MINUTES[:3])
                and all(mixed[key]["actual_l2"] > 0 for key in ("up_weight_delta", "hidden_delta", "backbone_weight_delta"))
                and counts["context_loads"] == counts["feature_archive_decodes"] == 1
                and counts["feature_arrays_decoded"] == 27
                and counts["NN_forwards"] == counts["provider_packet_gathers"] == len(BATCHES)
                and counts["forward_rows"] == sum(EXPECTED_ROWS) and counts["autograd_grad_calls"] == 2 * len(BATCHES)
                and 0 < peak <= cuda_owner.LARGER_VRAM_MAX and legacy.cuda_state(model) == state,
                "CENTERED_UP_PROBE_EXACT_BUDGET_AND_FROZEN_STATE")
    return {
        "cursor": CURSOR, "method": route.ROUTING_ID, "counts": counts, "panels": panels,
        "axis_proof": {key: qualification[key] for key in (
            "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256")},
        "restore_proof": restore_proof, "frozen_state": state, "frozen_state_preserved": True,
        "cuda_runtime": device_runtime, "cuda_peak_reserved_bytes": peak,
        "updates": 0, "optimizer_constructions": 0, "fit_calls": 0,
        "test_data_used": False, "june_outcome_arrays_decoded": 0,
    }
