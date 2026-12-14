import numpy as np
import pytest

from gx1.audit import native_m5_anchored_sequence_order_v1 as order


def packet():
    profile = order.compile_technical_only_entry_execution_profile()
    widths = profile["physical_widths"]
    shapes = {
        "seq_x": (2, order.MODEL_NATIVE_SEQ_LEN, widths["signal"]),
        **{f"seq_{tf.lower()}": (2, order.WINDOWS[tf], widths["mtf"]) for tf in order.TIMEFRAMES},
    }
    features = {key: np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                for key, shape in shapes.items()}
    features["snap_x"] = features["seq_x"][:, -1].copy()
    features["ctx_cat"] = np.zeros((2, widths["ctx_cat"]), dtype=np.int64)
    features["ctx_cont"] = np.zeros((2, widths["ctx_cont"]), dtype=np.float32)
    features["ctx_cont"][:, profile["temporal_alias_ctx_cont_indices"]] = (
        features["snap_x"][:, profile["temporal_alias_signal_indices"]]
    )
    return features


@pytest.mark.parametrize("lanes", [order.SEQUENCE_KEYS, "seq_h4"])
def test_anchored_reversal_preserves_packet_and_only_copies_selected_lanes(lanes):
    features = packet()
    original = {key: values.copy() for key, values in features.items()}
    changed = order.reverse_history(features, lanes)
    selected = (lanes,) if isinstance(lanes, str) else lanes

    for key, values in features.items():
        np.testing.assert_array_equal(values, original[key])
        if key in selected:
            assert changed[key].dtype == values.dtype
            assert changed[key].shape == values.shape
            assert changed[key].flags.c_contiguous
            assert not np.shares_memory(changed[key], values)
            np.testing.assert_array_equal(changed[key][:, :-1], values[:, -2::-1])
            np.testing.assert_array_equal(changed[key][:, -1], values[:, -1])
        else:
            assert changed[key] is values


@pytest.mark.parametrize("fault", ["unknown_key", "dtype", "window", "anchor", "context_alias", "nonfinite"])
def test_rejects_invalid_native_packet_even_for_single_lane_control(fault):
    features = packet()
    if fault == "unknown_key":
        features["target_value"] = np.zeros(2)
    elif fault == "dtype":
        features["ctx_cat"] = features["ctx_cat"].astype(np.float32)
    elif fault == "window":
        features["seq_d1"] = features["seq_d1"][:, :-1].copy()
    elif fault == "anchor":
        features["snap_x"][0, 0] += 1.0
    elif fault == "context_alias":
        profile = order.compile_technical_only_entry_execution_profile()
        features["ctx_cont"][0, profile["temporal_alias_ctx_cont_indices"][0]] += 1.0
    else:
        features["seq_d1"][0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="NATIVE_ANCHORED_ORDER_"):
        order.reverse_history(features, "seq_h4")


@pytest.mark.parametrize("lanes", [(), ("seq_x", "seq_m5"), "snap_x"])
def test_rejects_undeclared_lane_selection(lanes):
    with pytest.raises(ValueError, match="NATIVE_ANCHORED_ORDER_LANES"):
        order.reverse_history(packet(), lanes)
