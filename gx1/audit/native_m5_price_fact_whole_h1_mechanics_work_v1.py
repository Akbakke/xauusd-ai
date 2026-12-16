"""Bounded native AUX0 mechanics with one certified whole-H1 side term."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit import native_m5_price_fact_whole_h1_mechanics_v1 as h1
from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as support
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import (
    AXES, BATCH, MODEL_DOCUMENTS, cuda_owner, frozen, legacy,
)
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


METHOD = "whole_provider_H1_certified_S_only_v1"
WARM_BATCHES = (1, 2, 228, 3693)
H1_UPDATES = (True, True, False, True)
WITNESSES = ("earliest_mixed_full_batch", "second_earliest_mixed_full_batch", "earliest_empty_full_batch", "final_tail")
H1_COUNTS = ((24, 48, 0, 24, 0), (36, 12, 24, 24, 0), (0, 0, 60, 36, 0), (0, 10, 0, 0, 12))
H1_PARAMETER_NAMES = ("readout.state.side_heads.H1.weight", "readout.state.side_heads.H1.bias")
SUPPORT_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_002"
SUPPORT_REFS = {
    "support_plan": control.pin(SUPPORT_NAME + "_PLAN.json", "f919b290c6eaa7c6f4b9dfda71b8f5e43730552d33f08d1bf784283134e337ea"),
    "support_result": control.pin(SUPPORT_NAME + "/RESULT.json", "97a391e726330c8114abaeb614717e4f41cf6db4f46df8d9ca951809a23505ea"),
    "support_terminal": control.pin(SUPPORT_NAME + "/TERMINAL.json", "04a0083f30d8a481484c98c538a21fe01c5dd2e6e844e6fb4a21f43b78bdab73"),
}
COMMON_INPUTS = ("aux0_plan", *SUPPORT_REFS, "feature_archive", "train_truth", "joint_train_truth")
INPUT_KEYS = {"warm": (*COMMON_INPUTS, "initial_prediction"),
              "cold": (*COMMON_INPUTS, "warm_plan", "warm_result", "warm_terminal", "warm_checkpoint")}
PAYLOAD_KEYS = {"warm": ("feature_archive", "train_truth", "joint_train_truth", "initial_prediction"),
                "cold": ("feature_archive", "train_truth", "joint_train_truth", "warm_checkpoint")}
CHECKPOINT_NAMES = {"warm": ("CURSOR001", "REFERENCE_CURSOR004"), "cold": ("REPLAYED_CURSOR004",)}
COUNT_KEYS = ("context_loads", "feature_archive_decodes", "feature_arrays_decoded", "provider_packet_gathers",
              "NN_forwards", "forward_rows", "initial_prediction_archive_decodes", "initial_prediction_arrays_decoded",
              "model_constructions", "optimizer_constructions", "autograd_grad_calls", "backward_calls", "optimizer_updates",
              "checkpoint_loads", "model_restores", "checkpoint_writes", "checkpoint_readbacks",
              "checkpoint_prepublication_roundtrips")
PRICE_KEYS = objective.PRICE_FACT_OUTPUT_KEYS
INITIAL_DOCS = ("initial_plan", "initial_result", "initial_terminal")


def _need(ok, reason):
    frozen.need(ok, "WHOLE_H1_MECHANICS_" + reason)


def _prepare_initial(aux0, inputs, role):
    refs = aux0["inputs"]
    docs = {key: frozen._read(refs[key]) for key in INITIAL_DOCS}
    plan, result, terminal = (docs[key] for key in INITIAL_DOCS)
    _need(plan["role"] == result["role"] == "initial" and plan["recipe"] == execution.RECIPE
          and plan["metadata"]["model_contract"] == result["factory"]["model_contract"] == aux0["metadata"]["model_contract"]
          and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["plan"] == result["plan"] == refs["initial_plan"] and terminal["result"] == refs["initial_result"]
          and terminal["claim"] == result["claim"] and terminal["source_unchanged"] is True
          and result["complete"] is True and result["training_performed"] is result["old_weights_loaded"] is False
          and result["test_data_used"] is terminal["test_data_used"] is False
          and result["counts"]["optimizer_updates"] == 0 and result["counts"]["forward_rows"] == support.ROWS
          and result["readout"]["prediction"]["arrays"] == refs["initial_prediction"]
          and result["readout"]["actual_device_7250_outputs_match_factory_exactly"] is True
          and result["readout"]["state_RNG_modes_preserved"] is True
          and (role == "cold" or inputs["initial_prediction"] == refs["initial_prediction"]),
          "EXACT_COMPLETE_OWN_INITIAL")
    return docs


def _prepare_support(aux0, inputs):
    plan, result, terminal = (frozen._read(inputs[key]) for key in SUPPORT_REFS)
    metadata, report = plan["metadata"], result["whole_h1_support"]
    support.prepare({support.ROLE: inputs["joint_train_truth"]}, metadata)
    spec = aux0["metadata"]["model_contract"]
    _need(plan["name"] == SUPPORT_NAME and plan["inputs"] == {support.ROLE: inputs["joint_train_truth"]}
          and plan["TEST_authorized"] is plan["fit_authorized"] is False
          and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
          and terminal["plan"] == result["plan"] == inputs["support_plan"] and terminal["result"] == inputs["support_result"]
          and terminal["claim"] == result["claim"] and terminal["remaining_invocations"] == 0
          and terminal["relaunch_allowed"] is False and terminal["test_data_used"] is result["test_data_used"] is False
          and result["TRAIN_only"] is True and result["NN_forwards"] == result["optimizer_updates"] == result["fit_calls"] == 0
          and result["model_or_checkpoint_opens"] == 0 and report["score_calls"] == 0
          and report["rows"] == spec["FIT_rows"] == support.ROWS and report["batch_rows"] == BATCH
          and report["batches"] == support.PACKETS and report["tail_rows"] == support.TAIL
          and report["axis_proof"] == metadata["axis_proof"] == {key: spec["FIT_" + key + "_sha256"] for key in AXES}
          and report["timeframe"] == support.TF and report["tf_index"] == support.H1
          and report["target_output"] == "side_logits" and report["target_mask"] == "state__side_known"
          and report["target_label"] == "state__side_up"
          and report["target_observation_contract_sha256"] == metadata["observation_certificate"]["target_contract_sha256"],
          "EXACT_COMPLETED_WHOLE_H1_LABEL_SUPPORT")
    panels = {}
    for index, field, expected in zip(WARM_BATCHES, WITNESSES, H1_COUNTS, strict=True):
        panel = report[field]
        rows = support.TAIL if index == WARM_BATCHES[-1] else BATCH
        _need(panel["canonical_batch"] == index and panel["train_offset_start"] == index * BATCH
              and panel["train_offset_stop_exclusive"] == index * BATCH + rows
              and tuple(panel["support"][key]["rows"] for key in support.CLASSES) == expected
              and panel["known_both_sides"] is bool(expected[0] and expected[1]), "EXACT_WHOLE_H1_WITNESS")
        panels[index] = panel
    return metadata, panels


def _prepare_warm(inputs, initial_ref):
    plan, result, terminal = (frozen._read(inputs[key]) for key in ("warm_plan", "warm_result", "warm_terminal"))
    warm = result["measured"]
    _need(plan["inputs"] == {**{key: inputs[key] for key in COMMON_INPUTS}, "initial_prediction": initial_ref}
          and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
          and terminal["plan"] == result["plan"] == inputs["warm_plan"] and terminal["result"] == inputs["warm_result"]
          and terminal["claim"] == result["claim"] and terminal["remaining_invocations"] == 0
          and terminal["relaunch_allowed"] is False
          and terminal["test_data_used"] is result["test_data_used"] is warm["test_data_used"] is False
          and warm["role"] == "warm" and warm["method"] == METHOD and warm["initial_forward"]["exact_logits"] is True
          and warm["counts"]["optimizer_updates"] == len(WARM_BATCHES)
          and [step["canonical_batch"] for step in warm["steps"]] == list(WARM_BATCHES)
          and [step["h1_optimizer_step"] for step in warm["steps"]] == [1, 2, 2, 3],
          "COMPLETED_OWN_WARM")
    slots = [warm["checkpoints"][name] for name in CHECKPOINT_NAMES["warm"]]
    first, reference = (frozen._read(slot["receipt"]) for slot in slots)
    _need(all(receipt == slot["receipt_document"] and receipt["checkpoint"] == slot["checkpoint"]
              and receipt["plan"] == inputs["warm_plan"]
              and receipt["selected_canonical_batches"] == list(WARM_BATCHES)
              and receipt["cursor_semantics"] == "selected_qualification_batch_count_not_scientific_TRAIN_prefix"
              and set(receipt["proof"]) == frozen.FULL10 for receipt, slot in zip((first, reference), slots, strict=True))
          and (first["cursor"], reference["cursor"]) == (1, len(WARM_BATCHES))
          and first["checkpoint"] == inputs["warm_checkpoint"]
          and Path(first["checkpoint"]["path"]).name == "CURSOR001.pt"
          and first["parent_process"] == reference["parent_process"], "EXACT_WARM_FULL10_RECEIPTS")
    return {"plan": inputs["warm_plan"], "result": warm, "checkpoint": first, "reference": reference}


def prepare(inputs, *, role):
    """Authenticate original model, label support, INITIAL and resume metadata with no payload reads."""
    _need(role in INPUT_KEYS and set(inputs) == set(INPUT_KEYS[role]), "INPUT_ROLES")
    for ref in inputs.values():
        frozen._typed(ref)
    _need(inputs["aux0_plan"] == control.CONTROL["plan"]
          and all(inputs[key] == ref for key, ref in SUPPORT_REFS.items()), "PINNED_NATIVE_AND_SUPPORT_REFS")
    aux0 = frozen._read(inputs["aux0_plan"])
    refs = aux0["inputs"]
    _need(aux0["role"] == "scientific" and aux0["recipe"] == execution.RECIPE
          and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
          and all(aux0[key] is False for key in ("TEST_authorized", "TEST_read_allowed", "M1_used", "GC_used"))
          and aux0["metadata"]["batch_support"]["batches"] == support.PACKETS
          and aux0["metadata"]["batch_support"]["tail_rows"] == support.TAIL
          and all(aux0["metadata"]["batch_support"]["any_known_by_batch"][i] for i in WARM_BATCHES)
          and refs["feature_archive"] == inputs["feature_archive"]
          and refs["price_fact_target_arrays"] == inputs["train_truth"]
          and refs["target_arrays"] == inputs["joint_train_truth"], "EXACT_AUX0_MODEL_AND_PAYLOADS")
    snapshot = frozen._read(refs["feature_snapshot"])
    _need(snapshot["archive"] == refs["feature_archive"]
          and snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"] == frozen.contract.UPPER_NS,
          "EXACT_NATIVE_PRETEST_FEATURE_SNAPSHOT")
    docs = {key: frozen._read(refs[key]) for key in MODEL_DOCUMENTS}
    initial = _prepare_initial(aux0, inputs, role)
    labels, panels = _prepare_support(aux0, inputs)
    stats = targets.require_price_fact_statistics(
        docs["price_fact_fit_statistics"], price_fact_task_contract=docs["price_fact_task_contract"],
        base_full_day_fit_statistics=docs["direction_path_fit_statistics"],
    )
    _need(docs["target_certificate"]["array_headers"] == labels["array_headers"]
          and docs["task_contract"]["observation_contracts"] == labels["observation_contracts"]
          and docs["task_contract"]["state_observation_certificate_ref"] == labels["observation_certificate"]
          and stats["rows"] == support.ROWS and stats["fit_cutoff_ns"] == support.UPPER_NS
          and all(stats[key + "_sha256"] == labels["axis_proof"][key] for key in AXES),
          "EXACT_JOINT_AND_PRICE_TRAIN_DOCUMENTS")
    result = {"aux0": aux0, "docs": docs, "initial": initial, "labels": labels, "panels": panels}
    if role == "cold":
        result["warm"] = _prepare_warm(inputs, refs["initial_prediction"])
    return result


def _packets(inputs, prepared, visits):
    stats = prepared["docs"]["price_fact_fit_statistics"]
    task = prepared["docs"]["price_fact_task_contract"]
    labels = prepared["labels"]
    prices = decode_selected(inputs["train_truth"], task["array_headers"], tuple(targets.PRICE_FACT_ARRAY_DTYPES))
    whole = decode_selected(inputs["joint_train_truth"], labels["array_headers"], support.MEMBERS)
    _need(all(np.array_equal(prices[key], whole[key]) for key in AXES)
          and np.array_equal(whole["state__issue_ns"], whole["issue_ns"]), "MATCHED_FULL_TRAIN_INPUT_AXES")
    packets = {}
    for index in visits:
        panel = prepared["panels"][index]
        take = slice(panel["train_offset_start"], panel["train_offset_stop_exclusive"])
        packet = {key: val[take].copy() for key, val in prices.items()}
        targets.require_price_fact_truth(packet, fold_upper_ns=stats["fit_cutoff_ns"])
        _need(all(frozen.digest(packet[key]) == panel[key + "_sha256"] for key in AXES), "BINARY_WITNESS_AXES")
        truth = {key: whole["state__" + key][take].copy() for key in support.joint.JOINT_STATE_KEYS}
        truth["target_observation_certificate_ref"] = labels["observation_certificate"]
        known, up = h1.certified_h1_side(truth, fold_upper_ns=stats["fit_cutoff_ns"],
                                           observation_contracts=labels["observation_contracts"])
        active = truth["activity"][:, support.H1]
        activity_known = truth["activity_known"][:, support.H1]
        counts = dict(zip(support.CLASSES, (int((known & ~up).sum()), int((known & up).sum()),
                                          int((activity_known & ~active).sum()), int((active & ~known).sum()),
                                          int((~activity_known).sum())), strict=True))
        _need(counts == {key: panel["support"][key]["rows"] for key in support.CLASSES}, "BINARY_WHOLE_H1_SUPPORT")
        packets[index] = (packet, known, up, counts)
    return packets


def _forward(model, ctx, packet, counts):
    return price._price_forward(model, {**ctx, "target": {"source_rows": packet["source_rows"]}},
                                np.arange(len(packet["issue_ns"]), dtype=np.int64), counts)


def _initial_forward(model, ctx, packet, reference, counts):
    import torch

    before = legacy.cuda_state(model)
    with torch.no_grad():
        output = _forward(model, ctx, packet, counts)
    start = WARM_BATCHES[0] * BATCH
    hashes = {key: frozen.digest(value.detach().cpu().numpy()) for key, value in output.items()}
    _need(set(output) == set(reference) and all(
        hashes[key] == frozen.digest(np.ascontiguousarray(reference[key][start:start + BATCH])) for key in output)
        and legacy.cuda_state(model) == before, "EXACT_OWN_INITIAL_FORWARD")
    return {"rows": BATCH, "exact_logits": True, "output_sha256": hashes,
            **{key + "_sha256": frozen.digest(packet[key]) for key in AXES}}


def _trajectory(aux0, source_owners, names, runtime, support_ref):
    original = price._price_training_trajectory(aux0, names)
    schedule = original["schedule"]
    _need(all(schedule["update_flags"][index] for index in WARM_BATCHES), "EXACT_PRICE_SUPPORTED_VISITS")
    return {**original, "source_owners": source_owners,
            "runtime_compatibility": {key: runtime[key] for key in ("library_versions", "gpu")},
            "schedule": {**schedule, "logical_batches": len(WARM_BATCHES), "update_flags": [True] * len(WARM_BATCHES),
                         "qualification_batch_order": list(WARM_BATCHES), "scope": "whole_H1_certified_S_only_qualification"},
            "whole_h1_side_supervision": {"method": METHOD, "tf_index": support.H1, "output": "side_logits",
                                          "update_flags": list(H1_UPDATES)},
            "whole_h1_support_result": support_ref}


def _slot_steps(optimizer, parameters):
    states = [optimizer.state.get(value) for value in parameters]
    if all(item is None for item in states):
        return 0
    _need(all(item is not None and set(item) == {"step", "exp_avg", "exp_avg_sq"} for item in states),
          "ADAMW_SLOT_LAYOUT")
    values = [float(item["step"]) for item in states]
    _need(values[0].is_integer() and all(value == values[0] for value in values), "ADAMW_EXACT_SLOT_STEP")
    return int(values[0])


def _h1_state(optimizer, parameters):
    return cuda_owner.state_sha([(value.detach(), optimizer.state.get(value)) for value in parameters])


def _training_step(model, optimizer, ctx, inputs, counts, *, logical, canonical, recipe):
    import torch

    packet, known, up, observed = inputs
    optimizer.zero_grad(set_to_none=True)
    named = dict(model.trainable_named_parameters())
    h1_parameters = [named[key] for key in H1_PARAMETER_NAMES]
    price_parameters = [named[f"readout.price_fact_heads.{key}.{param}"] for key in PRICE_KEYS for param in ("weight", "bias")]
    other_aux = [value for key, value in named.items()
                 if key.startswith("readout.") and not key.startswith("readout.price_fact_heads.") and key not in H1_PARAMETER_NAMES]
    h1_supported = H1_UPDATES[logical]
    _need(_slot_steps(optimizer, h1_parameters) == sum(H1_UPDATES[:logical])
          and _slot_steps(optimizer, price_parameters) == logical, "ADAMW_POSITION_BEFORE_UPDATE")
    h1_before = None if h1_supported else _h1_state(optimizer, h1_parameters)

    with h1.observe_h1_side(model) as trace:
        output = _forward(model, ctx, packet, counts)
    stats = ctx["price_statistics"]
    rms = torch.as_tensor(stats["RMS_bps_float64"], dtype=torch.float64, device=trace["logit"].device)
    sums = objective.price_fact_loss_sums(model_output={key: output[key] for key in PRICE_KEYS},
                                         price_truth=packet, fit_rms_bps=rms, fold_upper_ns=stats["fit_cutoff_ns"])
    rows, train_m = stats["rows"], stats["global_TRAIN_M"]
    price_loss = (rows / BATCH) * sums["numerator"] / train_m
    term = h1.h1_side_term(output, trace, known, up, fit_rows=rows, train_m=train_m)
    _need((term["loss"] is not None) is h1_supported and term["DOWN"] == observed["DOWN"]
          and term["UP"] == observed["UP"] and sums["observed_denominator"] > 0, "EXACT_PRICE_H1_CONTRAST")
    proof = h1.compare(model, output, trace, price_loss, term, known, up, fit_rows=rows, train_m=train_m,
                       price_truth=packet, fit_rms_bps=rms)
    _need(proof["native_price_vjps_bitexact"] is proof["other_auxiliary_vjps_absent"] is True
          and proof["same_forward_h1_bits"] is True and proof["autograd_grad_calls"] == (2 if h1_supported else 1),
          "PRECLIP_SINGLE_GRAPH_ORACLES")
    if logical == 0:
        _need(not proof["head_weight_nonzero_before"] and proof["h1_weight_gradient_l2"] > 0.0
              and proof["h1_hidden_gradient_l2"] == proof["h1_projection_gradient_l2"] == 0.0
              and proof["shared_projection_weight_delta_l2"] == 0.0, "FACTORY_HEAD_ONLY_FIRST_GRADIENT")
    if canonical == WARM_BATCHES[1]:
        _need(bool(proof["head_weight_nonzero_before"]) and proof["h1_hidden_gradient_l2"] > 0.0
              and proof["h1_projection_gradient_l2"] > 0.0 and proof["shared_projection_weight_delta_l2"] > 0.0,
              "AFTER_FIRST_UPDATE_GENUINE_SHARED_GRADIENT")
    counts["autograd_grad_calls"] += proof["autograd_grad_calls"]
    loss = price_loss if term["loss"] is None else price_loss + term["loss"]
    loss.backward()
    counts["backward_calls"] += 1
    _need(all((value.grad is not None) is h1_supported for value in h1_parameters)
          and all(value.grad is not None for value in price_parameters)
          and all(value.grad is None and value not in optimizer.state for value in other_aux),
          "EXACT_TRAIN_BACKWARD_READOUT_BRANCHES")
    watched = price_parameters + (h1_parameters if h1_supported else [])
    before_clip = [value.grad.detach().clone() for value in watched]
    max_norm = recipe["gradient_clip_norm"]
    norm = torch.nn.utils.clip_grad_norm_(list(named.values()), max_norm, error_if_nonfinite=True)
    clip = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    _need(bool(torch.isfinite(clip)) and 0.0 < float(clip) <= 1.0
          and all(h1._same_bits(value.grad, before * clip) for value, before in zip(watched, before_clip, strict=True)),
          "EXACT_NATIVE_FINITE_CLIP")
    optimizer.step()
    counts["optimizer_updates"] += 1
    optimizer.zero_grad(set_to_none=True)
    h1_step, price_step = (_slot_steps(optimizer, group) for group in (h1_parameters, price_parameters))
    preserved = None if h1_supported else h1_before == _h1_state(optimizer, h1_parameters)
    _need((h1_supported or preserved is True) and h1_step == sum(H1_UPDATES[:logical + 1])
          and price_step == logical + 1 and all(value.grad is None for value in named.values())
          and all(value not in optimizer.state for value in other_aux), "ADAMW_SLOT_STEP_AND_EMPTY_BYPASS")
    return {"logical_index": logical, "canonical_batch": canonical, "rows": len(packet["issue_ns"]),
            "optimizer_update_applied": True, "h1_optimizer_step": h1_step, "price_optimizer_step": price_step,
            "h1_state_preserved_without_support": preserved, "h1_support": observed, "preclip": proof,
            "price_MSE_sum": float(sums["price_MSE_sum"].detach()), "price_ternary_NLL_sum": float(sums["price_ternary_NLL_sum"].detach()),
            "price_loss": float(price_loss.detach()), "h1_loss": None if term["loss"] is None else float(term["loss"].detach()),
            "loss": float(loss.detach()), "observed_denominator": sums["observed_denominator"], "frozen_TRAIN_M": train_m,
            "preclip_total_norm": float(norm), "applied_clip_scale": float(clip), "exact_clip_coefficient": True,
            **{key + "_sha256": frozen.digest(packet[key]) for key in AXES}}


def _restore_warm(model, optimizer, trajectory, warm, runtime, counts):
    import torch

    receipt = warm["checkpoint"]
    binding = receipt["checkpoint"]
    _need(warm["result"]["trajectory"] == trajectory, "EXACT_WARM_TRAJECTORY")
    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    _need(frozen.ref(binding["path"]) == binding, "WARM_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(binding["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    train.strict_restore(model, optimizer, checkpoint, trajectory=trajectory, original_plan_ref=warm["plan"],
                         expected_cursor=1, current_runtime=runtime, expected_state_proof=receipt["proof"],
                         optimizer_parameter_names=trajectory["optimizer_parameter_names"])
    _need(frozen.ref(binding["path"]) == binding and checkpoint["steps"] == warm["result"]["steps"][:1]
          and price._old()._outside(model) == receipt["outside"], "WARM_CHECKPOINT_AFTER_SHA")
    counts["model_restores"] += 1
    return deepcopy(checkpoint["steps"]), deepcopy(checkpoint["scores"]), receipt["proof"]


def _cold_parity(actual, reference, steps, warm_steps):
    _need(actual["proof"] == reference["proof"] and set(actual["proof"]) == frozen.FULL10
          and actual["outside"] == reference["outside"] and actual["plan"] == reference["plan"]
          and actual["cursor"] == reference["cursor"] == len(WARM_BATCHES)
          and actual["selected_canonical_batches"] == reference["selected_canonical_batches"] == list(WARM_BATCHES)
          and actual["parent_process"] != reference["parent_process"] and steps == warm_steps, "COLD_FULL10_BITEXACT")
    return {"fresh_process": True, "full10_bitexact": True, "outside_bitexact": True, "step_history_exact": True}


def run(inputs, *, role, runtime, binding, root, source_owners):
    """Run the single admitted bounded WARM or fresh-process COLD replay."""
    import torch

    _need(not torch.cuda.is_initialized(), "NO_EARLY_CUDA")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs, role=role)
    warm = role == "warm"
    visits = WARM_BATCHES if warm else WARM_BATCHES[1:]
    packets = _packets(inputs, prepared, visits)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = price._old()
    if warm:
        reference, initial_proof = price._price_initial_constants(aux0, prepared["initial"], {"rows": support.ROWS}, counts)
    else:
        initial_proof = prepared["warm"]["result"]["initial_reference_authentication"]
    provider = frozen._load_provider(aux0, counts)
    input_binding = docs["input_binding"]
    axes = [np.concatenate([packet[0][key] for packet in packets.values()]) for key in AXES]
    qualified = frozen._qualify_provider(provider, *axes, docs["normalization"], input_binding)
    live = cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    model = price._build_price_model(aux0, docs, {}, torch.device(live["device"]))
    counts["model_constructions"] += 1
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    _need(factory == prepared["initial"]["initial_result"]["factory"], "FRESH_NATIVE_FACTORY")
    ctx = {"provider": provider, "input_binding": input_binding, "price_statistics": docs["price_fact_fit_statistics"]}
    if warm:
        model.eval()
        initial_forward = _initial_forward(model, ctx, packets[WARM_BATCHES[0]][0], reference, counts)
        del reference
    else:
        initial_forward = prepared["warm"]["result"]["initial_forward"]
    model.train(True)
    outside = old._outside(model)
    recipe = aux0["recipe"]
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **recipe["optimizer"])
    counts["optimizer_constructions"] += 1
    trajectory = _trajectory(aux0, source_owners, names, runtime, inputs["support_result"])
    scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    steps, checkpoints, restored, parity = [], {}, None, None
    origin, start = binding, 0
    if not warm:
        restored_warm = prepared["warm"]
        steps, warm_scores, restored = _restore_warm(model, optimizer, trajectory, restored_warm, runtime, counts)
        _need(warm_scores == scores, "EXACT_RESTORED_INITIAL_REF")
        origin, start = restored_warm["plan"], 1
    for logical, canonical in enumerate(visits, start=start):
        steps.append(_training_step(model, optimizer, ctx, packets[canonical], counts,
                                    logical=logical, canonical=canonical, recipe=recipe))
        _need(old._outside(model) == outside, "IMMUTABLE_OUTSIDE")
        cursor = logical + 1
        if cursor in (1, len(WARM_BATCHES)):
            name = "CURSOR001" if cursor == 1 else CHECKPOINT_NAMES[role][-1]
            checkpoints[name] = old.previous._checkpoint(model, optimizer, trajectory, origin, cursor, steps, scores,
                                                         live, Path(root), name, counts)
    _need(tuple(checkpoints) == CHECKPOINT_NAMES[role], "EXACT_CHECKPOINT_OUTPUTS")
    if not warm:
        previous = prepared["warm"]
        parity = _cold_parity(checkpoints[CHECKPOINT_NAMES[role][-1]]["receipt_document"],
                              previous["reference"], steps, previous["result"]["steps"])
    _need(counts["NN_forwards"] == counts["provider_packet_gathers"] == (5 if warm else 3)
          and counts["forward_rows"] == (406 if warm else 214)
          and counts["autograd_grad_calls"] == (7 if warm else 5)
          and counts["optimizer_updates"] == counts["backward_calls"] == len(visits)
          and counts["checkpoint_loads"] == counts["model_restores"] == int(not warm)
          and counts["initial_prediction_archive_decodes"] == int(warm)
          and counts["initial_prediction_arrays_decoded"] == 16 * int(warm)
          and counts["checkpoint_writes"] == counts["checkpoint_readbacks"]
          == counts["checkpoint_prepublication_roundtrips"] == len(checkpoints), "EXACT_PHASE_BUDGET")
    peak = torch.cuda.max_memory_reserved(torch.device(live["device"]))
    _need(0 < peak <= cuda_owner.LARGER_VRAM_MAX, "CUDA_MEMORY_CAP")
    return {"role": role, "method": METHOD, "counts": counts, "factory": factory,
            "trajectory": trajectory, "steps": steps, "checkpoints": checkpoints,
            "restored_full10_proof": restored, "cold_parity": parity,
            "initial_reference_authentication": initial_proof, "initial_forward": initial_forward,
            "initial_prediction_accessed": warm, "runtime": live, "cuda_peak_reserved_bytes": peak,
            "axis_proof": {key: qualified[key] for key in ("input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256")},
            "test_data_used": False, "fit_calls": 0}
