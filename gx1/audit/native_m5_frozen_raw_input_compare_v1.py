"""Compare a real raw prefix with the archived first January input packet."""

import numpy as np

from gx1.audit import native_m5_five_tf_genuine_features_v1 as warm
from gx1.audit import native_m5_frozen_turn_issue_parity_v1 as signed
from gx1.audit.native_m5_h1_dynamic_linear_data_v1 import _digest
from gx1.contracts import market_state_native_m5_issue_state_v1 as state_owner
from gx1.contracts import market_state_native_m5_targets_v1 as targets
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features


SCHEMA = "gx1_native_m5_frozen_raw_input_compare_v1"
BATCH = signed.BATCH
FIRST_CLOSE = signed.FIRST_LATER_ISSUE_NS
LAST_CLOSE = 1767385200000000000
FIRST_ROW = 1180579
LAST_ROW = 1180834
STATE_KEYS = signed.STATE_KEYS
OHLC = ("open", "high", "low", "close")


def _need(ok, reason):
    if not ok:
        raise ValueError("FROZEN_RAW_INPUT_COMPARE_" + reason)


def _packet_hash(packet):
    return {key: _digest(value) for key, value in packet.items()}


def _difference(old, new, fields):
    report = {
        "archived_shape": list(old.shape), "rebuilt_shape": list(new.shape),
        "archived_dtype": old.dtype.str, "rebuilt_dtype": new.dtype.str,
        "archived_sha256": _digest(old), "rebuilt_sha256": _digest(new),
    }
    matched_layout = old.shape == new.shape and old.dtype == new.dtype
    report.update(bitwise_equal=False, differing_values=None, differing_issue_rows=None, differing_fields=None)
    if not matched_layout:
        return report
    if report["archived_sha256"] == report["rebuilt_sha256"]:
        return {**report, "bitwise_equal": True, "differing_values": 0,
                "differing_issue_rows": 0, "differing_fields": []}
    width = old.dtype.itemsize
    expected = np.ascontiguousarray(old).view(np.uint8).reshape(old.shape + (width,))
    actual = np.ascontiguousarray(new).view(np.uint8).reshape(new.shape + (width,))
    mismatch = np.any(expected != actual, axis=-1)
    columns = np.flatnonzero(mismatch.reshape(-1, mismatch.shape[-1]).any(axis=0))
    _need(len(fields) == mismatch.shape[-1] and len(columns) > 0, "EXACT_FIELD_DIFFERENCE_GEOMETRY")
    first = [int(i) for i in np.unravel_index(int(mismatch.argmax()), mismatch.shape)]
    return {**report, "differing_values": int(mismatch.sum()),
            "differing_issue_rows": int(mismatch.reshape(len(mismatch), -1).any(axis=1).sum()),
            "differing_fields": [fields[i] for i in columns], "first_mismatch_index": first}


def _archive_axes(provider, result):
    rows = np.arange(FIRST_ROW, LAST_ROW + 1, dtype=np.int64)
    _need(len(rows) == BATCH and LAST_ROW < len(provider.issue_ns), "ORIGINAL_PACKET_GEOMETRY")
    issue = provider.issue_ns[rows]
    _need(result["test_data_used"] is False and result["original_b256_exact"] is True
          and result["witness_slots"] == list(signed.WITNESS_SLOTS)
          and result["causal_state_keys"] == list(STATE_KEYS)
          and issue[0] == FIRST_CLOSE and issue[-1] == LAST_CLOSE
          and np.array_equal(provider.source_row[rows], rows)
          and _digest(issue) == result["issue_ns_sha256"] and _digest(rows) == result["source_rows_sha256"],
          "ORIGINAL_SIGNED_ISSUE_AND_SOURCE_AXES")
    return issue, rows


def _prefix(rebuilt, archived, frame, issue, rows):
    starts = frame.index.as_unit("ns").asi8
    cutoff = int(issue[-1]) + features.BAR_NS
    rebuilt_source = rebuilt.surfaces["source_binding"]
    archived_source = archived.surfaces["source_binding"]
    _need(str(frame.index.tz) == "UTC" and len(starts) == int(rows[-1]) + 1
          and np.array_equal(starts, archived.bar_start_ns[:len(starts)])
          and np.array_equal(starts, rebuilt.bar_start_ns)
          and np.array_equal(rebuilt.issue_ns[rows], issue)
          and np.array_equal(rebuilt.source_row[rows], rows)
          and int(starts[-1]) + features.BAR_NS == int(issue[-1])
          and rebuilt_source["source_spec"]["cutoff_ns"] == cutoff
          and rebuilt_source["native_m5_manifest"] == archived_source["native_m5_manifest"], "EXACT_RAW_PREFIX_CLOCK")
    return starts, cutoff


def _window_axes(provider, rows):
    axes = {}
    for tf in features.TIMEFRAMES:
        tail = provider.tf_tails[tf][rows]
        count = features.WINDOWS[tf]
        take = tail[:, None] + np.arange(-count + 1, 1, dtype=np.int64)
        _need((take >= 0).all(), "EXACT_READY_WINDOW_AXIS:" + tf)
        axes[tf] = {
            "closed_window_sha256": _digest(provider.tf_times[tf][take] + int(features.htf.MULTI_TF_SHIFT[tf].value)),
            "owner_row_window_sha256": _digest(provider.tf_source_rows[tf][take]),
        }
    return axes


def _features(rebuilt, archived, issue, rows, result):
    old_clocks = signed._clock_witness(archived, issue, rows)
    _need(old_clocks == result["causal_feature_clocks"], "ORIGINAL_SIGNED_FEATURE_CLOCKS")
    old_packet = archived.gather(rows, max_rows=BATCH)
    old_hashes = _packet_hash(old_packet)
    _need(old_hashes == result["raw_packet_hashes"], "ORIGINAL_SIGNED_PACKET_BYTES")
    original_windows = _window_axes(archived, rows)
    same_contract = rebuilt.surfaces["provider_contract"] == archived.surfaces["provider_contract"]
    bar_ready = rebuilt.input_ready[rows]
    readiness = {"ready_rows": int(bar_ready.sum()), "unready_source_rows": rows[~bar_ready].tolist()}
    output = {"original_packet_reproduced": True, "original_clock_witness_reproduced": True,
              "provider_contract_equal": same_contract, "readiness": readiness,
              "packet": None, "warm": None, "clock": None, "exact": False}
    if not bar_ready.all() or not same_contract:
        return output
    new_packet = rebuilt.gather(rows, max_rows=BATCH)
    _need(old_packet.keys() == new_packet.keys(), "MATCHED_PACKET_SURFACES")
    fields = archived.surfaces["provider_contract"]["field_names"]
    packet_fields = {"seq_x": fields["signal"], "snap_x": fields["signal"],
                     "ctx_cont": fields["ctx_cont"], "ctx_cat": fields["ctx_cat"],
                     **{f"seq_{tf.lower()}": fields["mtf"] for tf in features.TIMEFRAMES}}
    output["packet"] = {key: _difference(old, new_packet[key], packet_fields[key])
                        for key, old in old_packet.items()}
    del old_packet, new_packet

    new_clocks = signed._clock_witness(rebuilt, issue, rows)
    rebuilt_windows = _window_axes(rebuilt, rows)
    output["clock"] = {
        tf: {"archived": old_clocks[tf], "rebuilt": new_clocks[tf],
             "signed_tail_close_and_age_equal": new_clocks[tf] == old_clocks[tf],
             "archived_windows": original_windows[tf], "rebuilt_windows": rebuilt_windows[tf],
             "exact_window_clocks_and_ids": original_windows[tf] == rebuilt_windows[tf]}
        for tf in features.TIMEFRAMES
    }
    old_layout, new_layout = (warm._layout(provider.surfaces) for provider in (archived, rebuilt))
    _need(len(old_layout["names"]) == 2947 and old_layout["snapshot_width"] == 1378,
          "EXACT_ARCHIVED_WARM_LAYOUT")
    if new_layout != old_layout:
        output["warm"] = {"layout_equal": False, "bitwise_equal": False}
    else:
        # Both contiguous B256 axes begin at the original January left anchor.
        # The warm prefix sums must start at the same physical owner rows.
        before = warm._project(archived, old_layout, issue, rows)
        after = warm._project(rebuilt, new_layout, issue, rows)
        _need(before.shape == (BATCH, 2947) and before.dtype == np.float32, "EXACT_ARCHIVED_WARM_MATRIX")
        output["warm"] = {"layout_equal": True, "snapshot_fields": 1378, "history_fields": 1569,
                          **_difference(before, after, old_layout["names"])}
    output["exact"] = (all(lane["bitwise_equal"] for lane in output["packet"].values())
                       and all(tf["signed_tail_close_and_age_equal"] and tf["exact_window_clocks_and_ids"]
                               for tf in output["clock"].values())
                       and output["warm"]["bitwise_equal"])
    return output


def _m15_slots(result, states):
    tf = signed.M15
    codes = signed.reference.own_state(states, tf)
    output = []
    for n in signed.WITNESS_SLOTS:
        output.append({"slot": n, "issue_ns": int(states["issue_ns"][n]), "source_row": int(states["source_rows"][n]),
                       "state_code": int(codes[n]), "direction_known": bool(states["current_direction_known"][n, tf]),
                       "current_up": bool(states["current_up"][n, tf])})
    actual = [{key: row[key] for key in output[0]} for row in result["slots"]]
    return output, actual


def _current_state(frame, starts, cutoff, rebuilt_provider, expected, issue, rows, signed_result):
    _need(set(expected) == set(STATE_KEYS), "CURRENT_ONLY_ARCHIVE_MEMBERS")
    archived = {}
    for key in STATE_KEYS:
        dtype = np.int64 if key in ("issue_ns", "source_rows") else np.bool_
        suffix = () if key in ("issue_ns", "source_rows") else (len(features.TIMEFRAMES),)
        value = expected[key]
        _need(isinstance(value, np.ndarray) and value.dtype == dtype and expected["issue_ns"].ndim == 1
              and value.shape == (len(expected["issue_ns"]), *suffix) and len(value) >= BATCH,
              "CURRENT_ONLY_ARCHIVE_MEMBER:" + key)
        archived[key] = value[:BATCH]
    _need(np.array_equal(archived["issue_ns"], issue) and np.array_equal(archived["source_rows"], rows),
          "CURRENT_ONLY_ARCHIVE_JOIN")
    archive_slots, signed_slots = _m15_slots(signed_result, archived)
    _need(archive_slots == signed_slots, "ORIGINAL_SIGNED_M15_STATE")
    ohlc = np.ascontiguousarray(frame.loc[:, list(OHLC)].to_numpy(dtype=np.float64, copy=False))
    manifest = dict(rebuilt_provider.surfaces["source_binding"]["native_m5_manifest"])
    native = targets.build_native_m5_targets(starts, ohlc, source_ref=manifest, cutoff_ns=cutoff)
    dynamic = targets.build_dynamic_transition_tape(
        native, source_closure_contract=targets.dynamic_transition_contract()["closure_contract"], max_rows=len(starts),
    )
    direct = state_owner.gather_issue_current_state(native, dynamic, issue)
    _need(np.array_equal(direct["issue_ns"], issue) and np.array_equal(direct["source_rows"], rows),
          "CURRENT_ONLY_RAW_JOIN")
    comparisons = {key: _difference(archived[key], direct[key], features.TIMEFRAMES)
                   for key in signed.reference.CURRENT_KEYS}
    slots, _ = _m15_slots(signed_result, direct)
    return {
        "exact": all(value["bitwise_equal"] for value in comparisons.values()) and slots == signed_slots,
        "original_signed_m15_slots_reproduced": True,
        "rebuilt_m15_slots_match": slots == signed_slots, "rebuilt_m15_slots": slots,
        "timeframe_masks": comparisons,
    }


def compare(rebuilt_provider, archived_provider, native_m5, signed_result, current_state, normalization,
            expected_input_binding):
    """Compare supplied authorized inputs without opening any file or executing a model."""
    _need(archived_provider.input_binding(normalization) == expected_input_binding, "ORIGINAL_NORMALIZATION_BINDING")
    issue, rows = _archive_axes(archived_provider, signed_result)
    starts, cutoff = _prefix(rebuilt_provider, archived_provider, native_m5, issue, rows)
    inputs = _features(rebuilt_provider, archived_provider, issue, rows, signed_result)
    state = _current_state(native_m5, starts, cutoff, rebuilt_provider, current_state, issue, rows, signed_result)
    return {
        "schema_version": SCHEMA,
        "rows": BATCH, "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
        "issue_ns_sha256": _digest(issue), "source_rows_sha256": _digest(rows),
        "raw_prefix_rows": len(starts), "raw_prefix_cutoff_exclusive_ns": cutoff,
        "original_normalization_binding_reproduced": True,
        "inputs": inputs, "current_state": state, "exact": inputs["exact"] and state["exact"],
    }
