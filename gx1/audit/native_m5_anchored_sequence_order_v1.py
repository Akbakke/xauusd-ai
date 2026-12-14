"""Anchored sequence-order counterfactual for genuine native TA packets."""

from collections.abc import Mapping

import numpy as np

from gx1.contracts.market_state_native_m5_feature_inputs_v1 import MODEL_NATIVE_SEQ_LEN, TIMEFRAMES, WINDOWS
from gx1.features.entry_specialist_feature_groups_v1 import (
    FULL_TA_ENTRY_FEATURE_KEYS,
    compile_technical_only_entry_execution_profile,
)


SEQUENCE_KEYS = ("seq_x", *(f"seq_{tf.lower()}" for tf in TIMEFRAMES))


def reverse_history(raw, lanes):
    """Reverse earlier bars in six lanes or one named lane, keeping latest bars fixed."""
    selected = (lanes,) if isinstance(lanes, str) else lanes
    if (not isinstance(selected, (tuple, list))
            or not all(isinstance(key, str) and key in SEQUENCE_KEYS for key in selected)
            or (len(selected) != 1
                and (len(selected) != len(SEQUENCE_KEYS) or set(selected) != set(SEQUENCE_KEYS)))):
        raise ValueError("NATIVE_ANCHORED_ORDER_LANES")
    if not isinstance(raw, Mapping) or set(raw) != FULL_TA_ENTRY_FEATURE_KEYS:
        raise ValueError("NATIVE_ANCHORED_ORDER_FEATURE_KEYS")

    profile = compile_technical_only_entry_execution_profile()
    widths = profile["physical_widths"]
    shapes = {
        "seq_x": (MODEL_NATIVE_SEQ_LEN, widths["signal"]),
        "snap_x": (widths["signal"],),
        "ctx_cont": (widths["ctx_cont"],),
        "ctx_cat": (widths["ctx_cat"],),
        **{f"seq_{tf.lower()}": (WINDOWS[tf], widths["mtf"]) for tf in TIMEFRAMES},
    }
    n = None
    for key, tail in shapes.items():
        values = raw[key]
        dtype = np.dtype(np.int64 if key == "ctx_cat" else np.float32)
        if (not isinstance(values, np.ndarray) or values.ndim != len(tail) + 1
                or values.shape[0] == 0 or values.shape[1:] != tail
                or (n is not None and values.shape[0] != n)
                or values.dtype != dtype or not values.flags.c_contiguous
                or not np.isfinite(values).all()):
            raise ValueError("NATIVE_ANCHORED_ORDER_FEATURE_AXIS:" + key)
        n = values.shape[0]

    snap = raw["snap_x"]
    signal_alias = profile["temporal_alias_signal_indices"]
    context_alias = profile["temporal_alias_ctx_cont_indices"]
    if (not np.array_equal(raw["seq_x"][:, -1].view(np.uint32), snap.view(np.uint32))
            or not np.array_equal(snap[:, signal_alias].view(np.uint32),
                                  raw["ctx_cont"][:, context_alias].view(np.uint32))):
        raise ValueError("NATIVE_ANCHORED_ORDER_LOCAL_ANCHORS")

    result = dict(raw)
    for key in selected:
        values = raw[key]
        reversed_values = np.empty_like(values)
        reversed_values[:, :-1] = values[:, -2::-1]
        reversed_values[:, -1] = values[:, -1]
        result[key] = reversed_values
    return result
