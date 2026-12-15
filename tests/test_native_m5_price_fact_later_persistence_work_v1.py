"""Synthetic causal V3 prefix and capture-axis binding for Jan–May persistence."""

from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gx1.audit import native_m5_price_fact_later_persistence_work_v1 as work
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import native_m5_price_fact_targets_v1 as facts
from gx1.contracts.xau_tape_provenance_v1 import canonical_json_sha256
from tests.test_native_m5_price_fact_frozen_side_readout_work_v1 import _headers
from tests.test_native_m5_price_fact_persistence_work_v1 import MANIFEST, _metadata, _synthetic_truth


TICK = facts.TICK_NS
FIRST_SOURCE_ROW = 10


@pytest.fixture
def case(monkeypatch, tmp_path):
    starts = np.array([
        "2026-01-02T00:00", "2026-01-02T00:10", "2026-01-02T00:15", "2026-01-02T00:20",
        "2026-01-02T00:25", "2026-02-02T00:00", "2026-03-02T00:00", "2026-04-02T00:00",
        "2026-05-02T00:00", "2026-05-31T23:55:00.000000001", "2026-06-30T23:55",
    ], dtype="datetime64[ns]").astype(np.int64)
    # The later price rows are outside the exact causal close prefix. A
    # consumer that parses their prices or clocks would trip its checks.
    closes = np.array([101., 100., 100., 103., 99., 97., 110., 98., 102., np.nan, np.nan])
    selected = np.array([2, 4, 5, 6, 7, 8], dtype=np.int64)
    axes = {"issue_ns": starts[selected] + TICK, "source_rows": selected + FIRST_SOURCE_ROW}
    capture = {**axes, "hidden": np.ones((len(selected), 128), dtype=np.float32),
               **{key: np.zeros((len(selected), len(facts.PRICE_FACT_HORIZONS)), np.float32)
                  for key in (scores.UP, scores.NONZERO)}}
    headers = _headers(capture)
    path = tmp_path / "part-000.parquet"
    table = pa.table({"time": pa.array(starts, type=pa.timestamp("ns", tz="UTC")), "close": pa.array(closes)})
    pq.write_table(table, path, row_group_size=5)
    raw_sha = sha256(path.read_bytes()).hexdigest()
    raw = {"path": str(path), "sha256": raw_sha}
    cap = {"path": "/synthetic/FROZEN_CAPTURE.npz", "sha256": "2" * 64}
    inputs = {"native_close": raw, "later_capture": cap}

    manifest = _metadata(_synthetic_truth())["native_manifest"]
    manifest["row_count"] = FIRST_SOURCE_ROW + len(starts)
    manifest["year_rows"]["year=2026"] = len(starts)
    manifest["year_sha256"]["year=2026"] = raw_sha
    manifest.pop("manifest_payload_sha256")
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    metadata = {"native_manifest_ref": MANIFEST, "native_manifest": manifest,
                "capture": {"arrays": cap, "array_headers": headers}}
    opened = []

    def decode(ref, registered_headers, keys):
        assert ref == cap and registered_headers == headers
        assert tuple(keys) == scores.AXES
        opened.append(ref)
        return axes

    monkeypatch.setattr(work, "ROWS", len(selected))
    monkeypatch.setattr(work, "AXIS_DIGESTS", {key: headers[key]["sha256"] for key in scores.AXES})
    for key, value in {"MANIFEST_PATH": MANIFEST["path"], "MANIFEST_SHA": MANIFEST["sha256"],
                       "NATIVE_PATH": str(path), "NATIVE_ROWS": len(starts),
                       "NATIVE_SOURCE_ROW_START": FIRST_SOURCE_ROW}.items():
        monkeypatch.setattr(work.june_work, key, value)
    monkeypatch.setattr(work, "decode_selected", decode)
    return SimpleNamespace(inputs=inputs, metadata=metadata, opened=opened, axes=axes,
                           clock=starts + TICK, closes=closes, selected=selected)


def test_packet_materializes_only_capture_axes_and_observed_causal_closes(case, monkeypatch):
    work.prepare(case.inputs, case.metadata)
    assert case.opened == []
    real_project = persistence.project_backward_states

    def forbid_forward_outcomes(*_args, **_kwargs):
        pytest.fail("Causal packet attempted to select forward outcomes")

    def assert_prefix(clock, rows, price, issue, *, source_upper_ns):
        stop = int(case.selected[-1]) + 1
        np.testing.assert_array_equal(clock, case.clock[:stop])
        np.testing.assert_array_equal(rows, np.arange(FIRST_SOURCE_ROW, FIRST_SOURCE_ROW + stop))
        np.testing.assert_array_equal(price, case.closes[:stop])
        assert clock[-1] == issue[-1] < source_upper_ns
        return real_project(clock, rows, price, issue, source_upper_ns=source_upper_ns)

    monkeypatch.setattr(facts, "project_price_fact_targets", forbid_forward_outcomes)
    monkeypatch.setattr(persistence, "project_backward_states", assert_prefix)
    packet, proof = work.materialize(case.inputs, case.metadata)
    assert case.opened == [case.inputs["later_capture"]]
    assert proof["capture_members_decoded"] == list(scores.AXES)
    assert proof["native_close_rows_decoded"] == int(case.selected[-1]) + 1
    assert proof["last_close_ns"] == proof["requested_through_ns"] == case.axes["issue_ns"][-1]
    assert proof["forward_endpoint_lookups"] == proof["outcome_rows_read"] == proof["fit_calls"] == 0
    assert proof["test_data_used"] is False
    assert set(packet) == set(persistence.PROJECTED_KEYS)
    for key in scores.AXES:
        np.testing.assert_array_equal(packet[key], case.axes[key])
    np.testing.assert_array_equal(packet["issue_close_price"], case.closes[case.selected])
    np.testing.assert_array_equal(packet["backward_side"][:2], [
        [persistence.EXACT_ZERO, persistence.DOWN, persistence.UNKNOWN, persistence.UNKNOWN, persistence.UNKNOWN],
        [persistence.DOWN, persistence.DOWN, persistence.UNKNOWN, persistence.UNKNOWN, persistence.UNKNOWN],
    ])


@pytest.mark.parametrize("fault", ["june_role", "test_role", "wrong_v3", "wrong_capture_axis"])
def test_forecast_data_bindings_fail_before_any_binary_open(case, monkeypatch, fault):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Invalid causal scope reached a binary reader")

    monkeypatch.setattr(work, "decode_selected", forbidden)
    monkeypatch.setattr(work, "load_v3_close", forbidden)
    inputs, metadata = deepcopy(case.inputs), deepcopy(case.metadata)
    if fault in ("june_role", "test_role"):
        inputs[fault] = {"path": "/synthetic/SEALED.npz", "sha256": "f" * 64}
    elif fault == "wrong_v3":
        metadata["native_manifest_ref"]["sha256"] = "f" * 64
    else:
        metadata["capture"]["array_headers"]["source_rows"]["sha256"] = "f" * 64
    message = {"june_role": "PERSISTENCE_LATER_ROLES", "test_role": "PERSISTENCE_LATER_ROLES",
               "wrong_v3": "PERSISTENCE_DEV_V3_MANIFEST",
               "wrong_capture_axis": "PERSISTENCE_LATER_EXACT_AXIS_HEADERS"}
    with pytest.raises(ValueError, match=message[fault]):
        work.materialize(inputs, metadata)
