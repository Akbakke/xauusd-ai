"""Forecast the frozen compact TRAIN heads on the exact archived SCI005 June hidden."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_june_capture_v1 as june
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_order_scores_v1 import UP
from gx1.audit.native_m5_price_fact_persistence_v1 import LEAD_COLUMNS, LEAD_MINUTES
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import PRICE_TRAIN_ROWS
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


AXES, AXIS_SHA = june.AXES, june.AXIS_SHA
ROWS, BATCH, PACKETS, TAIL = june.ROWS, june.BATCH, june.FORWARDS, june.TAIL
INPUT_KEYS = ("june_hidden", "sci005_forecast")
METADATA_KEYS = ("june_hidden_headers", "sci005_forecast_headers", "train_heads", "persistence_forecast")
ARMS = ("ordinary", "pairwise")
HIDDEN_WIDTH = 128
TRAIN_NAME = "M5_PRICE_FACT_AUX0_PAIRWISE_UP_TRAIN_20261216_001"
PERSISTENCE_NAME = "M5_PRICE_FACT_AUX0_PERSISTENCE_JUNE_DEV_20261215_001"


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("PAIRWISE_UP_JUNE_FORECAST_" + reason)


def _f32(value, shape, digest):
    array = np.asarray(value, dtype=np.float32, order="C")
    _need(array.shape == shape and np.isfinite(array).all() and june.frozen.digest(array) == digest,
          "EXACT_FINITE_FROZEN_F32")
    array.flags.writeable = False
    return array


def prepare(inputs, metadata):
    """Check exact paths and headers without opening any numerical input."""
    _need(set(inputs) == set(INPUT_KEYS) and set(METADATA_KEYS) <= set(metadata), "PREOUTCOME_ROLES")
    _need(all(host.typed(inputs[key]).suffix == ".npz" for key in INPUT_KEYS), "ARCHIVED_INPUT_TYPES")
    hidden, original = (metadata[key] for key in METADATA_KEYS[:2])
    _need(set(hidden) == {*AXES, "hidden"} and len(original) == 16 and {*AXES, UP} <= set(original)
          and all(hidden[key] == original[key] == {"shape": [ROWS], "dtype": "<i8", "sha256": AXIS_SHA[key]}
                  for key in AXES)
          and hidden["hidden"]["shape"] == [ROWS, HIDDEN_WIDTH] and hidden["hidden"]["dtype"] == "<f4"
          and original[UP]["shape"] == [ROWS, len(PRICE_FACT_HORIZONS)] and original[UP]["dtype"] == "<f4",
          "AUTHENTIC_ARCHIVED_JUNE_HEADERS")
    host.typed(metadata["train_heads"], host.EVIDENCE / TRAIN_NAME / "FROZEN_HEADS.json")
    host.typed(metadata["persistence_forecast"], host.EVIDENCE / PERSISTENCE_NAME / "FORECAST.json")


def _frozen_inputs(inputs, metadata):
    sealed = host.read(metadata["train_heads"], host.EVIDENCE / TRAIN_NAME / "FROZEN_HEADS.json")
    heads, measured = sealed["heads"], sealed["measured"]
    train_packets = june.CURSOR
    _need(Path(sealed["plan"]["path"]).name == TRAIN_NAME + "_PLAN.json"
          and sealed["TRAIN_only"] is True and sealed["scoring_started"] is False
          and heads["schema_version"] == "gx1_native_m5_price_fact_pairwise_up_frozen_heads_v1"
          and tuple(heads["lead_minutes"]) == LEAD_MINUTES and set(heads["arms"]) == set(ARMS)
          and measured["rows"] == PRICE_TRAIN_ROWS and measured["batches_per_arm"] == train_packets
          and measured["optimizer_updates"] == dict.fromkeys(ARMS, train_packets)
          and measured["frozen_state_preserved_in_forecast"] is True
          and measured["NN_forwards"] == measured["june_outcome_rows_read"] == 0
          and measured["test_data_used"] is False, "EXACT_SEALED_TRAIN_HEADS")
    parameters = {}
    for name in ARMS:
        arm = heads["arms"][name]
        _need(set(arm) == {"weight", "bias"} and all(arm[key]["step"] == train_packets for key in arm),
              "EXACT_COMPACT_HEAD_INVENTORY")
        parameters[name] = tuple(
            _f32(arm[key]["float32"], shape, arm[key]["sha256"])
            for key, shape in (("weight", (len(LEAD_MINUTES), HIDDEN_WIDTH)), ("bias", (len(LEAD_MINUTES),)))
        )
    reference = host.read(metadata["persistence_forecast"], host.EVIDENCE / PERSISTENCE_NAME / "FORECAST.json")
    _need(Path(reference["plan"]["path"]).name == PERSISTENCE_NAME + "_PLAN.json"
          and reference["june_outcome_rows_read"] == 0 and tuple(reference["lead_minutes"]) == LEAD_MINUTES
          and reference["axis_proof"]["source_upper_ns"] == june.frozen.contract.UPPER_NS
          and inputs["sci005_forecast"]["path"] in reference["payload_paths_before_truth"],
          "ARCHIVED_MATCHED_PERSISTENCE_FORECAST")
    persistence = _f32(reference["up_logit_float32"], (ROWS, len(LEAD_MINUTES)), reference["up_logit_sha256"])
    return parameters, persistence


def _project(hidden, parameters):
    import torch
    from torch.nn.functional import linear

    result = {arm: np.empty((ROWS, len(LEAD_MINUTES)), dtype=np.float32) for arm in ARMS}
    calls = 0
    before = june.cuda_owner.state_sha(parameters)
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        weights = {arm: tuple(torch.from_numpy(value.copy()) for value in pair) for arm, pair in parameters.items()}
        for left in range(0, ROWS, BATCH):
            stop = min(left + BATCH, ROWS)
            features = torch.from_numpy(hidden[left:stop].copy())
            for arm, (weight, bias) in weights.items():
                logits = linear(features, weight, bias)
                _need(logits.device.type == "cpu" and logits.dtype == torch.float32
                      and tuple(logits.shape) == (stop - left, len(LEAD_MINUTES))
                      and bool(torch.isfinite(logits).all()), "EXACT_CPU_F32_HEAD_OUTPUT")
                result[arm][left:stop] = logits.numpy()
                calls += 1
    _need(june.cuda_owner.state_sha({arm: tuple(tensor.numpy() for tensor in pair) for arm, pair in weights.items()}) == before
          and june.cuda_owner.state_sha(parameters) == before, "FROZEN_COMPACT_HEAD_STATE")
    return result, calls


def forecast(inputs, metadata, guard):
    """Return durable-publication-ready forecasts before the caller admits outcomes."""
    import torch

    _need(not torch.cuda.is_initialized() and guard["enabled"] is True
          and not guard["physical_payload_opens"] and guard["denied_attempts"] == 0, "FRESH_PREOUTCOME_CPU_GUARD")
    rng = june.cuda_owner.state_sha(price._price_report_cpu_rng())
    prepare(inputs, metadata)
    parameters, persistence = _frozen_inputs(inputs, metadata)
    try:
        guard["active_inputs"] = [inputs["june_hidden"]["path"]]
        hidden = decode_selected(inputs["june_hidden"], metadata["june_hidden_headers"], (*AXES, "hidden"))
        guard["active_inputs"] = [inputs["sci005_forecast"]["path"]]
        original = decode_selected(inputs["sci005_forecast"], metadata["sci005_forecast_headers"], (*AXES, UP))
    finally:
        guard["active_inputs"] = []
    issue, source = (hidden[key] for key in AXES)
    _need(set(guard["physical_payload_opens"]) == {inputs[key]["path"] for key in INPUT_KEYS}
          and guard["denied_attempts"] == 0, "EXACT_PREOUTCOME_BINARY_OPENS")
    _need(all(np.array_equal(hidden[key], original[key]) and june.frozen.digest(hidden[key]) == AXIS_SHA[key]
              for key in AXES)
          and june.frozen.contract.LOWER_NS <= issue[0] < issue[-1] < june.frozen.contract.UPPER_NS
          and np.all(np.diff(issue) > 0) and source[0] >= 0 and np.all(np.diff(source) > 0)
          and np.isfinite(hidden["hidden"]).all(), "MATCHED_FINITE_JUNE_AXES_AND_HIDDEN")
    arms, calls = _project(hidden["hidden"], parameters)
    sci005 = np.ascontiguousarray(original[UP][:, LEAD_COLUMNS])
    _need(sci005.dtype == np.float32 and np.isfinite(sci005).all()
          and np.array_equal(sci005.view(np.uint32), original[UP][:, LEAD_COLUMNS].view(np.uint32)), "SCI005_ARCHIVED_F32_BITS")
    _need(ROWS == (PACKETS - 1) * BATCH + TAIL and calls == PACKETS * len(ARMS)
          and not torch.cuda.is_initialized() and june.cuda_owner.state_sha(price._price_report_cpu_rng()) == rng,
          "EXACT_HEAD_BUDGET_AND_CPU_RNG")
    packet = {**{key: hidden[key] for key in AXES}, **arms, "sci005": sci005, "persistence": persistence}
    for value in packet.values():
        value.flags.writeable = False
    return packet, {
        "rows": ROWS, "packets": PACKETS, "batch_rows": BATCH, "tail_rows": TAIL, "head_affine_calls": calls,
        "NN_forwards": 0, "fit_calls": 0, "optimizer_updates": 0, "optimizer_constructions": 0,
        "target_arrays_decoded": 0, "june_outcome_arrays_decoded": 0, "test_data_used": False,
        "cpu_rng_preserved": True, "frozen_state_preserved": True, "cuda_initialized": False,
        "sci005_logit_bits_preserved": True, "persistence_logit_bits_preserved": True,
        "axis_proof": {key + "_sha256": AXIS_SHA[key] for key in AXES},
    }
