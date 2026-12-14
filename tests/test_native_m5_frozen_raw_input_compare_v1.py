from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gx1.audit import native_m5_frozen_raw_input_compare_v1 as check


def _case(monkeypatch):
    first, last, size = 300, 303, 4
    tick = check.features.BAR_NS
    base = int(pd.Timestamp("2026-01-05T00:00:00Z").value)
    raw_clock = base + tick * np.arange(last + 1, dtype=np.int64)
    full_clock = base + tick * np.arange(last + 3, dtype=np.int64)
    rows = np.arange(first, last + 1, dtype=np.int64)
    issue = full_clock[rows] + tick
    cutoff = int(issue[-1]) + tick
    for name, value in (("FIRST_ROW", first), ("LAST_ROW", last), ("BATCH", size),
                        ("FIRST_CLOSE", int(issue[0])), ("LAST_CLOSE", int(issue[-1]))):
        monkeypatch.setattr(check, name, value)
    monkeypatch.setattr(check.signed, "WITNESS_SLOTS", (0, 2, 3))
    level = 2000.0 + np.sin(np.arange(len(raw_clock)) / 3.0) + np.arange(len(raw_clock)) / 100.0
    frame = pd.DataFrame({"open": level, "high": level + 0.15, "low": level - 0.1, "close": level + 0.05},
                         index=pd.to_datetime(raw_clock, utc=True))
    manifest = {"path": "/declared/MANIFEST.json", "sha256": "a" * 64}
    normalization, binding = {"archived_normalization": True}, {"archived_binding": True}

    def provider(clock, source_cutoff):
        fields = {"signal": ["signal"], "ctx_cont": ["context"], "ctx_cat": ["session"], "mtf": ["indicator"]}
        surface = {"provider_contract": {"field_names": fields},
                   "source_binding": {"source_spec": {"cutoff_ns": source_cutoff}, "native_m5_manifest": manifest}}
        times, tails, groups = {}, {}, {}
        for tf, window in check.features.WINDOWS.items():
            delay = int(check.features.htf.MULTI_TF_SHIFT[tf].value)
            times[tf] = clock if tf == "M5" else int(issue[0]) - delay * np.arange(window + 1, 0, -1)
            groups[tf] = np.arange(len(times[tf]), dtype=np.int64)
            tails[tf] = groups[tf] if tf == "M5" else np.full(len(clock), len(times[tf]) - 1, dtype=np.int64)
        packet = {
            "seq_x": np.zeros((size, 2, 1), dtype=np.float32), "snap_x": np.zeros((size, 1), dtype=np.float32),
            "ctx_cont": np.zeros((size, 1), dtype=np.float32), "ctx_cat": np.zeros((size, 1), dtype=np.int64),
            **{f"seq_{tf.lower()}": np.zeros((size, window, 1), dtype=np.float32)
               for tf, window in check.features.WINDOWS.items()},
        }

        def gather(take, *, max_rows):
            assert np.array_equal(rows, take) and max_rows == size
            return packet

        def input_binding(value):
            assert value == normalization
            return binding

        return SimpleNamespace(
            surfaces=surface, source_row=np.arange(len(clock), dtype=np.int64),
            bar_start_ns=clock, issue_ns=clock + tick, input_ready=np.ones(len(clock), dtype=bool),
            tf_times=times, tf_source_rows=groups, tf_tails=tails, gather=gather, input_binding=input_binding,
            packet=packet, warm=np.zeros((size, 2947), dtype=np.float32),
        )

    archive = provider(full_clock, cutoff + 2 * tick)
    rebuilt = provider(raw_clock, cutoff)
    names = [f"snapshot:signal:{i}" for i in range(1378)] + [f"history:H4:{i}" for i in range(1569)]
    monkeypatch.setattr(check.warm, "_layout", lambda _: {"names": names, "snapshot_width": 1378})

    def warm_project(provider, layout, axis, take):
        assert axis[0] == issue[0] and np.array_equal(take, rows)
        assert layout["names"] == names
        return provider.warm

    monkeypatch.setattr(check.warm, "_project", warm_project)
    tape = check.targets.build_native_m5_targets(raw_clock, frame.to_numpy().copy(), source_ref=manifest, cutoff_ns=cutoff)
    states = check.targets.build_dynamic_transition_tape(
        tape, source_closure_contract=check.targets.dynamic_transition_contract()["closure_contract"],
        max_rows=len(raw_clock),
    )
    current = check.state_owner.gather_issue_current_state(tape, states, issue)
    signed = {
        "issue_ns_sha256": check._digest(issue), "source_rows_sha256": check._digest(rows),
        "witness_slots": [0, 2, 3], "causal_state_keys": list(check.STATE_KEYS),
        "original_b256_exact": True, "test_data_used": False,
        "raw_packet_hashes": check._packet_hash(archive.packet),
        "causal_feature_clocks": check.signed._clock_witness(archive, issue, rows),
    }
    # The signed witness carries only a subset of the first-packet state.
    codes = check.signed.reference.own_state(current, check.signed.M15)
    signed["slots"] = [
        {"slot": n, "issue_ns": int(issue[n]), "source_row": int(rows[n]), "state_code": int(codes[n]),
         "direction_known": bool(current["current_direction_known"][n, check.signed.M15]),
         "current_up": bool(current["current_up"][n, check.signed.M15])}
        for n in (0, 2, 3)
    ]
    return rebuilt, archive, frame, signed, current, normalization, binding


def test_exact_signed_packet_and_all_five_raw_states(monkeypatch):
    args = _case(monkeypatch)
    result = check.compare(*args)
    json.dumps(result, allow_nan=False)
    assert result["exact"] is True
    assert result["original_normalization_binding_reproduced"] is True
    assert all(r["exact_window_clocks_and_ids"] for r in result["inputs"]["clock"].values())
    assert result["inputs"]["warm"]["bitwise_equal"] is True
    assert result["current_state"]["rebuilt_m15_slots_match"] is True


def test_rebuilt_bitwise_and_state_changes_report_exact_scope(monkeypatch):
    rebuilt, archive, frame, signed, current, normalization, binding = _case(monkeypatch)
    rebuilt.packet["seq_h4"][0, -1, 0] = np.float32(-0.0)
    rebuilt.warm[1, 1500] = np.float32(1.0)
    modified = {key: v.copy() for key, v in current.items()}
    modified["current_activity_known"][0, -1] ^= True
    result = check.compare(rebuilt, archive, frame, signed, modified, normalization, binding)
    assert result["exact"] is False
    assert result["inputs"]["original_packet_reproduced"] is True
    packet = result["inputs"]["packet"]["seq_h4"]
    assert packet["differing_fields"] == ["indicator"] and packet["differing_values"] == 1
    assert result["inputs"]["warm"]["differing_fields"] == ["history:H4:122"]
    assert result["current_state"]["timeframe_masks"]["current_activity_known"]["differing_fields"] == ["D1"]
    assert result["current_state"]["rebuilt_m15_slots_match"] is True


@pytest.mark.parametrize(("case", "failure"), [
    ("archived_bytes", "ORIGINAL_SIGNED_PACKET_BYTES"),
    ("archived_binding", "ORIGINAL_NORMALIZATION_BINDING"),
    ("missing_final_close", "EXACT_RAW_PREFIX_CLOCK"),
    ("archived_clock", "ORIGINAL_SIGNED_FEATURE_CLOCKS"),
    ("archived_m15_state", "ORIGINAL_SIGNED_M15_STATE"),
])
def test_invalid_archive_or_raw_cutoff_fails_closed(monkeypatch, case, failure):
    args = list(_case(monkeypatch))
    if case == "archived_bytes":
        args[1].packet["snap_x"][0, 0] = 1.0
    elif case == "archived_binding":
        args[-1] = {"archived_binding": False}
    elif case == "missing_final_close":
        args[2] = args[2].iloc[:-1]
    elif case == "archived_clock":
        args[3] = deepcopy(args[3])
        args[3]["causal_feature_clocks"]["H4"]["max_age_ns"] += 1
    else:
        args[3] = deepcopy(args[3])
        args[3]["slots"][0]["state_code"] += 1
    with pytest.raises(ValueError, match=failure):
        check.compare(*args)


def test_dtype_mismatch_is_reported_before_value_counting():
    old = np.array([[0]], dtype=np.float32)
    new = np.array([[0]], dtype=np.float64)
    difference = check._difference(old, new, ["value"])
    assert not difference["bitwise_equal"]
    assert difference["archived_dtype"] == "<f4" and difference["rebuilt_dtype"] == "<f8"
    assert difference["differing_values"] is None
