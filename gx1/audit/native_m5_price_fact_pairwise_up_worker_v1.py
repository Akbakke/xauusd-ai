"""Fit two compact native UP heads over the exact frozen SCI005 TRAIN rows."""

from pathlib import Path
from time import perf_counter

import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_cross_inputs_v1 as lineage
from gx1.audit import native_m5_price_fact_centered_up_train_head_inputs_v1 as replay
from gx1.audit import native_m5_price_fact_pairwise_up_math_v1 as math
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_persistence_v1 import LEAD_COLUMNS, LEAD_MINUTES
from gx1.audit.native_m5_price_fact_train_up_gradient_v1 import TRAIN_LOWER_NS
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


host, june = replay.host, replay.june
ROWS, BATCH, TAIL, PACKETS = replay.ROWS, replay.BATCH, replay.TAIL, replay.PACKETS
AXES, UP = replay.AXES, replay.UP
HIDDEN_WIDTH, WIDTH = math.HIDDEN_WIDTH, len(targets.PRICE_FACT_HORIZONS)
TRAIN_UPPER_NS = execution.TRAIN_END_NS
ARMS = ("ordinary", "pairwise")
TRUTH = ("net_change_bps", "net_price_known")
INPUT_KEYS = ("initial_checkpoint", "train_hidden", "train_truth", "sci005_forecast")
INITIAL_REFS = ("initial_plan", "initial_terminal", "initial_result")
METADATA_KEYS = (*INITIAL_REFS, "train_hidden_headers", "train_truth_headers",
                 "sci005_forecast_headers", "fit_statistics", "archived_train")
AUTHORITY = "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER"
SCI005_ARM = replay.ARMS[0]
REPLAY_REFS = {
    "plan": replay.pin(replay.CAPTURE + "_PLAN.json", "bc4f69ca7acf3b8dcfc44c536b9dd0f3405a204709cab8cf3dca6e03cf4a1f05"),
    "terminal": replay.pin(replay.CAPTURE + "/TERMINAL.json", "7e08f175a03b6ebd75cbe32742bc5e4186afdd9a191f6d8b4b47685ae717a645"),
    "final": replay.pin(replay.CAPTURE + "_FINAL.receipt.json", "93f294bf15de4257ff4e0c1a70050861f4fe7f6489eab9ec11e257ec9c4fd89b"),
}


def _need(ok, reason):
    if not ok:
        raise ValueError("PAIRWISE_UP_WORKER_" + reason)


def bindings():
    """Recover the exact metadata lineage without opening binary archives."""
    sci, _ = control.control_metadata()
    bound = sci["inputs"]
    initial_refs = {key: bound[key] for key in INITIAL_REFS}
    initial = host.read(initial_refs["initial_result"])
    stats_ref = bound["price_fact_fit_statistics"]
    certificate_ref = bound["price_fact_target_certificate"]
    certificate, stats = host.read(certificate_ref), host.read(stats_ref)

    captured, members, capture_parents = lineage._complete(lineage.ORIGINAL_CAPTURE_REFS, lineage.ORIGINAL_CAPTURE)
    capture_plan = host.read(lineage.ORIGINAL_CAPTURE_REFS["plan"])
    hidden = captured["capture"]["train"]
    measured = captured["measured"]
    cohort = measured["cohorts"]["train"]
    sci_members = june.manifest_members(host.read(control.CONTROL["manifest"]), "files")
    checkpoint = measured["restore_proof"]["checkpoint"]
    june.members_include(sci_members, checkpoint)
    june.members_include(members, hidden["arrays"])
    _need(capture_plan["inputs"]["aux0_plan"] == control.CONTROL["plan"]
          and capture_plan["inputs"]["aux0_checkpoint"] == checkpoint
          and checkpoint["path"] == str(host.EVIDENCE / control.REFERENCE / "FINAL003694.pt")
          and measured["restore_proof"]["original_plan"] == control.CONTROL["plan"]
          and measured["updates"] == measured["fit_calls"] == 0
          and measured["cursor"] == cohort["forwards"] == PACKETS
          and measured["exact_backbone_and_up_input_bytes"] is True
          and cohort["rows"] == ROWS and cohort["tail_rows"] == TAIL
          and all(cohort[key + "_sha256"] == stats[key + "_sha256"] for key in AXES),
          "ARCHIVED_SCI005_FINAL_TRAIN_HIDDEN")

    level, _, level_parents = lineage._complete(lineage.PREDECESSOR, lineage.LEVEL_RANK)
    level_plan = host.read(lineage.PREDECESSOR["plan"])
    level_ref = host.read(lineage.PREDECESSOR["terminal"])["result"]
    original = level_plan["inputs"]["train_sci005"]
    june.members_include(sci_members, original)
    compact_result, compact_members, compact_parents = lineage._complete(REPLAY_REFS, replay.CAPTURE)
    compact_plan = host.read(REPLAY_REFS["plan"])
    compact, proof = compact_result["capture"], compact_result["measured"]
    june.members_include(compact_members, compact["arrays"])
    _need(compact_plan["inputs"]["sci005_train_forecast"] == original
          and compact_plan["inputs"]["sci005_hidden"] == hidden["arrays"]
          and compact["arrays"]["path"] == str(host.EVIDENCE / replay.CAPTURE / "FORECAST.npz")
          and proof["sci005_arm_uses_archived_logits"] is proof["diagonal_proof"]["bit_exact"] is True
          and proof["frozen_state_preserved"] is proof["diagonal_order_and_ties_preserved"] is True
          and proof["rows"] == ROWS and proof["packets"] == PACKETS
          and proof["fit_calls"] == proof["updates"] == proof["target_arrays_decoded"] == 0,
          "BIT_EXACT_COMPACT_SCI005_BASELINE")
    truth = bound["price_fact_target_arrays"]
    _need(level["diagnostic"]["rows_TRAIN"] == certificate["rows"] == stats["rows"] == ROWS
          and level["fit_calls"] == level["optimizer_updates"] == level["NN_forwards"] == 0
          and original["path"] == str(host.EVIDENCE / control.REFERENCE / "TRAIN_FINAL.npz")
          and level_plan["metadata"]["fit_statistics"] == stats_ref
          and level_plan["inputs"]["train_truth"] == certificate["target_arrays"] == truth
          and capture_plan["inputs"]["train_truth"] == truth
          and certificate["array_headers"] == level_plan["metadata"]["headers"]["train_truth"]
          and certificate["TEST_rows"] == 0
          and certificate["known_price_mask_independent_of_FSM_ATR_segments"] is True
          and initial["readout"]["prediction"]["arrays"] == bound["initial_prediction"]
          and sci["recipe"] == execution.RECIPE, "ARCHIVED_TRAIN_TRUTH_AND_SCI005_LOGITS")

    inputs = {"initial_checkpoint": initial["initial_checkpoint"], "train_hidden": hidden["arrays"],
              "train_truth": truth, "sci005_forecast": compact["arrays"]}
    metadata = {**initial_refs, "train_hidden_headers": hidden["array_headers"],
                "train_truth_headers": certificate["array_headers"],
                "sci005_forecast_headers": compact["array_headers"],
                "fit_statistics": stats, "archived_train": level_ref}
    parents = replay._parents([*initial_refs.values(), stats_ref, certificate_ref, *capture_parents, *level_parents,
                               *compact_parents, *(ref for key, ref in control.CONTROL.items() if key != "result")])
    prepare(inputs, metadata)
    return inputs, metadata, parents


def _prepare_initial(inputs, metadata):
    plan, terminal, result = (host.read(metadata[key]) for key in INITIAL_REFS)
    forward = result["readout"]["forward_capture"]
    seal = forward["authentication"]
    targets._sealed(seal, "PAIRWISE_UP_INITIAL_FORWARD_SEAL")
    factory = result["factory"]
    _need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["source_unchanged"] is True and terminal["test_data_used"] is False
          and terminal["result"] == metadata["initial_result"]
          and terminal["plan"] == result["plan"] == seal["plan"] == metadata["initial_plan"]
          and plan["role"] == result["role"] == "initial"
          and plan["model_function"] == execution.MODEL_FUNCTION and plan["recipe"] == execution.RECIPE
          and result["complete"] is True
          and result["training_performed"] is result["old_weights_loaded"] is result["test_data_used"] is False
          and result["counts"] == plan["limits"] and result["counts"]["optimizer_updates"] == 0
          and result["counts"]["forward_rows"] == ROWS and result["counts"]["NN_forwards"] == PACKETS
          and (Path(result["initial_checkpoint"]["path"]).parent / "RESULT.json")
          == Path(metadata["initial_result"]["path"])
          and Path(result["initial_checkpoint"]["path"]).name == "INITIAL.pt"
          and result["initial_checkpoint"] == forward["checkpoint"] == inputs["initial_checkpoint"]
          and forward["producer_checkpoint_readback_verified"] is True
          and seal["factory"] == factory and factory["initial_only"] is True and factory["authority"] == AUTHORITY
          and seal["training_authority"] is False and seal["recipe"] == plan["recipe"]
          and factory["model_contract"] == plan["metadata"]["model_contract"]
          and seal["inputs"] == plan["inputs"]
          and seal["prediction"] == result["readout"]["prediction"]
          and result["readout"]["actual_device_7250_outputs_match_factory_exactly"] is True
          and result["readout"]["state_RNG_modes_preserved"] is True, "EXACT_ORIGINAL_INITIAL_EVIDENCE")
    return seal


def prepare(inputs, metadata):
    """Check role inventory, archived headers and the original INITIAL proof."""
    _need(set(inputs) == set(INPUT_KEYS) and set(metadata) == set(METADATA_KEYS), "INPUT_ROLES")
    for key in (*INITIAL_REFS, "archived_train"):
        _need(host.typed(metadata[key]).suffix == ".json", "METADATA_ONLY")
    for key in INPUT_KEYS:
        _need(host.typed(inputs[key]).suffix == (".pt" if key == "initial_checkpoint" else ".npz"),
              "BINARY_INPUT_ROLE")
    _need(len({ref["path"] for ref in inputs.values()}) == len(INPUT_KEYS), "DISTINCT_BINARY_INPUTS")
    hidden, truth, sci = (metadata[key] for key in
                          ("train_hidden_headers", "train_truth_headers", "sci005_forecast_headers"))
    stats = metadata["fit_statistics"]
    targets._sealed(stats, "PAIRWISE_UP_TRAIN_STATISTICS_SEAL")
    _need(set(hidden) == {*AXES, "hidden"} and set(truth) == {*AXES, *TRUTH, "issue_close_price"}
          and set(sci) == {*AXES, *replay.ARMS}
          and all(hidden[key] == truth[key] == sci[key] and replay._header(hidden[key], [ROWS], "<i8")
                  and hidden[key]["sha256"] == stats[key + "_sha256"] for key in AXES)
          and replay._header(hidden["hidden"], [ROWS, HIDDEN_WIDTH], "<f4")
          and replay._header(truth[TRUTH[0]], [ROWS, WIDTH], "<f8")
          and replay._header(truth[TRUTH[1]], [ROWS, WIDTH], "|b1")
          and replay._header(sci[SCI005_ARM], [ROWS, len(LEAD_MINUTES)], "<f4")
          and stats["rows"] == ROWS and stats["nominal_batch_rows"] == BATCH
          and stats["fit_cutoff_ns"] == TRAIN_UPPER_NS and stats["TEST_rows"] == 0
          and stats["SCORE_statistics"] is stats["training_admitted"] is False
          and type(stats["global_TRAIN_M"]) is int and stats["global_TRAIN_M"] > 0
          and ROWS == (PACKETS - 1) * BATCH + TAIL and 0 < TAIL < BATCH,
          "EXACT_TRAIN_AXES_HEADERS_AND_SCHEDULE")
    return _prepare_initial(inputs, metadata)


def _initial_tensors(binding, seal, stats):
    import torch

    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core

    core.require_checkpoint_parent_stopped(seal["process"])
    path = host.typed(binding)
    _need(host.file_ref(path) == binding, "INITIAL_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _need(host.file_ref(path) == binding, "INITIAL_CHECKPOINT_AFTER_SHA")
    factory = seal["factory"]
    state = checkpoint["model_state"]
    keys = {"schema_version", "plan", "model_function", "model_contract", "model_state", "rng_state", "named_modes",
            "optimizer_parameter_names", "optimizer_state", "scheduler_state", "optimizer_updates", "authority",
            "forward_capture"}
    _need(type(checkpoint) is dict and set(checkpoint) == keys
          and checkpoint["schema_version"] == execution.SCHEMA + "_factory_checkpoint"
          and checkpoint["plan"] == seal["plan"] and checkpoint["model_function"] == execution.MODEL_FUNCTION
          and checkpoint["model_contract"] == factory["model_contract"] and checkpoint["forward_capture"] == seal
          and checkpoint["authority"] == AUTHORITY and checkpoint["optimizer_state"] is checkpoint["scheduler_state"] is None
          and type(checkpoint["optimizer_updates"]) is int and checkpoint["optimizer_updates"] == 0
          and checkpoint["named_modes"] == factory["factory_state"]["modes"]
          and checkpoint["optimizer_parameter_names"] == factory["optimizer_parameter_names"]
          and core.state_sha(state) == factory["factory_state"]["state"]
          and core.state_sha(checkpoint["rng_state"]) == factory["factory_state"]["full_RNG"],
          "AUTHENTICATED_NATIVE_INITIAL_STATE")
    prefix = "readout.price_fact_heads." + UP + "."
    weight, bias = (state[prefix + name] for name in ("weight", "bias"))
    expected_bias = torch.tensor(stats["factory_logits_float32"][UP], dtype=torch.float32)
    _need(all(value.device.type == "cpu" and value.dtype == torch.float32 and value.is_contiguous()
              for value in (weight, bias))
          and tuple(weight.shape) == (WIDTH, HIDDEN_WIDTH) and tuple(bias.shape) == (WIDTH,)
          and torch.count_nonzero(weight) == 0 and torch.equal(bias, expected_bias), "EXACT_NATIVE_FACTORY_UP_TENSORS")
    columns = list(LEAD_COLUMNS)
    return weight[columns].clone(), bias[columns].clone()


def _read_train(inputs, metadata, guard, seal):
    def allow(key):
        guard["active_inputs"] = [inputs[key]["path"]]

    stats = metadata["fit_statistics"]
    try:
        allow("initial_checkpoint")
        initial = _initial_tensors(inputs["initial_checkpoint"], seal, stats)
        allow("train_hidden")
        captured = decode_selected(inputs["train_hidden"], metadata["train_hidden_headers"], (*AXES, "hidden"))
        allow("train_truth")
        truth = decode_selected(inputs["train_truth"], metadata["train_truth_headers"], (*AXES, *TRUTH))
        _need(all(np.array_equal(captured[key], truth[key]) for key in AXES), "MATCHED_TRUTH_AXES")
        columns = list(LEAD_COLUMNS)
        truth = {**{key: truth[key] for key in AXES}, **{key: np.ascontiguousarray(truth[key][:, columns]) for key in TRUTH}}
        allow("sci005_forecast")
        archived = decode_selected(inputs["sci005_forecast"], metadata["sci005_forecast_headers"], (*AXES, SCI005_ARM))
        _need(all(np.array_equal(captured[key], archived[key]) for key in AXES), "MATCHED_SCI005_AXES")
        sci = archived[SCI005_ARM]
        del archived
    finally:
        guard["active_inputs"] = []
    _need(set(guard["physical_payload_opens"]) == {ref["path"] for ref in inputs.values()}
          and guard["denied_attempts"] == 0, "EXACT_INPUT_PAYLOAD_BOUNDARY")
    return initial, captured["hidden"], truth, sci


def _validate_train(hidden, truth, sci, stats):
    issue, source = (truth[key] for key in AXES)
    _need(all(value.dtype == np.int64 and value.shape == (ROWS,)
              and digest(value) == stats[key + "_sha256"] for key, value in zip(AXES, (issue, source), strict=True))
          and TRAIN_LOWER_NS <= issue[0] <= issue[-1] < TRAIN_UPPER_NS
          and np.all(issue % targets.TICK_NS == 0) and np.all(issue[1:] > issue[:-1])
          and source[0] >= 0 and np.all(source[1:] > source[:-1]), "CANONICAL_CHRONOLOGICAL_TRAIN_AXES")
    shape = (ROWS, len(LEAD_MINUTES))
    net, known = (truth[key] for key in TRUTH)
    _need(hidden.shape == (ROWS, HIDDEN_WIDTH) and hidden.dtype == np.float32 and np.isfinite(hidden).all()
          and sci.shape == shape and sci.dtype == np.float32 and np.isfinite(sci).all()
          and net.shape == known.shape == shape and net.dtype == np.float64 and known.dtype == np.bool_,
          "FINITE_HIDDEN_AND_COMPACT_NATIVE_TARGETS")
    endpoint = issue[:, None] + np.asarray(LEAD_MINUTES, dtype=np.int64) * 60_000_000_000
    _need(np.isfinite(net[known]).all() and np.isnan(net[~known]).all()
          and not np.any(known & (endpoint >= TRAIN_UPPER_NS)), "STRICT_MATURITY_AND_UNKNOWN")
    classes = np.asarray(stats["class_counts_down_zero_up"])
    counts = np.asarray(stats["known_counts"])
    columns = list(LEAD_COLUMNS)
    observed = np.column_stack([(known & mask).sum(axis=0) for mask in (net < 0.0, net == 0.0, net > 0.0)])
    _need(classes.shape == (WIDTH, 3) and counts.shape == (WIDTH,)
          and classes.dtype.kind in "iu" and counts.dtype.kind in "iu"
          and np.array_equal(classes[columns], observed)
          and np.array_equal(counts[columns], known.sum(axis=0)), "FROZEN_TRAIN_CLASS_SUPPORT")


def _fresh_head(initial):
    from torch import nn

    weight, bias = initial
    head = nn.Linear(HIDDEN_WIDTH, len(LEAD_MINUTES), device="meta", dtype=weight.dtype)
    head.weight = nn.Parameter(weight.clone())
    head.bias = nn.Parameter(bias.clone())
    return head


def _state(head, optimizer):
    import torch

    out = {}
    for name, parameter in head.named_parameters():
        slots = optimizer.state[parameter]
        value = parameter.detach().numpy()
        _need(parameter.grad is None and set(slots) == {"step", "exp_avg", "exp_avg_sq"}
              and float(slots["step"]) == PACKETS
              and all(torch.isfinite(tensor).all() for tensor in (parameter, *slots.values())),
              "EXACT_ADAMW_SLOTS_AND_CLEAR_GRADIENTS")
        out[name] = {"float32": value.tolist(), "sha256": digest(value), "step": int(slots["step"]),
                     "exp_avg_float32": slots["exp_avg"].numpy().tolist(),
                     "exp_avg_sq_float32": slots["exp_avg_sq"].numpy().tolist()}
    return out


def _fit_heads(initial, hidden, truth, stats):
    import torch

    heads = {arm: _fresh_head(initial) for arm in ARMS}
    optimizers = {arm: math.build_optimizer(head) for arm, head in heads.items()}
    start = {"weight_sha256": digest(initial[0].numpy()), "bias_sha256": digest(initial[1].numpy())}
    updates = dict.fromkeys(ARMS, 0)
    pair_counts = np.zeros(len(LEAD_MINUTES), dtype=np.int64)
    mixed_batches = np.zeros_like(pair_counts)
    known_nonzero = np.zeros_like(pair_counts)
    for left in range(0, ROWS, BATCH):
        take = slice(left, min(left + BATCH, ROWS))
        features = torch.from_numpy(hidden[take].copy())
        net, known = (torch.from_numpy(truth[key][take].copy()) for key in TRUTH)
        ordinary, pairwise = (
            math.step(heads[arm], optimizers[arm], features, net, known, fit_rows=ROWS,
                      train_m=stats["global_TRAIN_M"], candidate=(arm == "pairwise"), expected_update=True)
            for arm in ARMS
        )
        _need(all(ordinary[key] == pairwise[key] for key in ("known_nonzero", "pair_counts", "mixed_leads")),
              "IDENTICAL_BATCH_SUPPORT")
        for arm, step in zip(ARMS, (ordinary, pairwise), strict=True):
            updates[arm] += int(step["optimizer_update_applied"])
        pairs = np.asarray(ordinary["pair_counts"], dtype=np.int64)
        pair_counts += pairs
        mixed_batches += pairs > 0
        known_nonzero += ordinary["known_nonzero"]
    _need(all(count == PACKETS for count in updates.values()), "EXACT_OPTIMIZER_UPDATE_COUNTS")
    states = {arm: _state(heads[arm], optimizers[arm]) for arm in ARMS}
    logits = {arm: np.empty((ROWS, len(LEAD_MINUTES)), dtype=np.float32) for arm in ARMS}
    with torch.inference_mode():
        for left in range(0, ROWS, BATCH):
            take = slice(left, min(left + BATCH, ROWS))
            features = torch.from_numpy(hidden[take].copy())
            for arm in ARMS:
                logits[arm][take] = heads[arm](features).numpy()
    _need(all(np.isfinite(value).all() for value in logits.values())
          and states == {arm: _state(heads[arm], optimizers[arm]) for arm in ARMS}, "FROZEN_FINITE_TRAIN_FORECAST")
    frozen_state = {"schema_version": "gx1_native_m5_price_fact_pairwise_up_frozen_heads_v1",
                    "lead_minutes": list(LEAD_MINUTES), "initial_sha256": start, "arms": states}
    measured = {"rows": ROWS, "batch_rows": BATCH, "tail_rows": TAIL, "batches_per_arm": PACKETS,
                "initial_sha256": start, "optimizer_updates": updates, "optimizer_constructions": len(ARMS),
                "global_TRAIN_M": stats["global_TRAIN_M"], "fit_calls": len(ARMS), "NN_forwards": 0,
                "head_fit_affine_calls": len(ARMS) * PACKETS, "head_forecast_affine_calls": len(ARMS) * PACKETS,
                "known_nonzero_by_lead": known_nonzero.tolist(), "mixed_batches_by_lead": mixed_batches.tolist(),
                "within_batch_pairs_by_lead": pair_counts.tolist(), "frozen_state_preserved_in_forecast": True,
                "ordinary_bias_derivative_rule_shared": True,
                "fit_scope": "fixed_sci005_FINAL_hidden_compact_five_UP_rows_CPU_F32",
                "june_outcome_rows_read": 0, "test_data_used": False}
    return logits, frozen_state, measured


def fit(inputs, metadata, guard):
    """Fit the parallel heads and return an issue-aligned frozen TRAIN packet for publication."""
    import torch

    start = perf_counter()
    _need(not torch.cuda.is_initialized() and guard["enabled"] is True
          and not guard["physical_payload_opens"] and guard["denied_attempts"] == 0, "GUARDED_CPU_ENTRY")
    rng = torch.get_rng_state().clone()
    seal = prepare(inputs, metadata)
    initial, hidden, truth, sci = _read_train(inputs, metadata, guard, seal)
    stats = metadata["fit_statistics"]
    _validate_train(hidden, truth, sci, stats)
    read_end = perf_counter()
    logits, frozen_state, measured = _fit_heads(initial, hidden, truth, stats)
    _need(not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), "CPU_RNG_PRESERVED")
    measured.update(input_seconds=read_end - start, fit_and_forecast_seconds=perf_counter() - read_end,
                    cpu_threads=torch.get_num_threads(), score_calls=0, cpu_rng_preserved=True,
                    axis_proof={key + "_sha256": stats[key + "_sha256"] for key in AXES})
    packet = {**{key: truth[key] for key in AXES}, **logits, "sci005": sci}
    for value in (*packet.values(), *truth.values()):
        value.flags.writeable = False
    return packet, truth, frozen_state, measured
