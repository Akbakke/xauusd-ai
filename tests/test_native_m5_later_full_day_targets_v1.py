import numpy as np
import pytest

from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.contracts import market_state_native_m5_targets_v1 as target
from tests.test_native_m5_dynamic_transition_targets_v1 import _build


def _fixture(monkeypatch):
    clock = np.asarray([
        "2025-12-31T23:50",
        "2026-01-30T20:30", "2026-01-30T20:35", "2026-01-30T20:40", "2026-01-30T20:50",
        "2026-01-30T20:55", "2026-01-31T00:00", "2026-01-31T00:05",
        "2026-02-02T11:55", "2026-02-02T12:00", "2026-02-02T12:05",
        "2026-02-02T12:10", "2026-02-02T12:15",
    ], dtype="datetime64[ns]").astype(np.int64)
    close = [100, 100, 102, 100, 100, 102, 102, 104, 100, 102, 102, 100, 100]
    tape, states = _build(monkeypatch, close, clock=clock, cutoff=later.UPPER_NS)
    refs = {"raw_tape": {"path": "/synthetic/target.npz", "sha256": "c" * 64},
            "prior_dev_report": {"path": "/synthetic/dev.json", "sha256": "d" * 64}}
    meta = {"source_rows": len(clock), "scope": "synthetic"}
    monkeypatch.setattr(later, "_load_later_state_tape", lambda *args: (tape, states, 1, meta))
    monkeypatch.setattr(later.raw_owner, "ref", lambda path: refs["raw_tape"])
    return refs, tape, states


def test_month_bound_full_day_projection_and_native_query_parity(monkeypatch):
    refs, tape, _ = _fixture(monkeypatch)
    cap = 2
    calls = []
    project = target.project_direction_path_targets
    monkeypatch.setattr(target, "DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS", cap)

    def inspect(tape, states, issue, *, fold_upper_ns, max_rows):
        calls.append((issue.copy(), fold_upper_ns, max_rows))
        return project(tape, states, issue, fold_upper_ns=fold_upper_ns, max_rows=max_rows)

    monkeypatch.setattr(target, "project_direction_path_targets", inspect)
    labels, proof = later.load_later_full_day_labels(refs)
    native, old_proof = later.load_later_labels(refs, all_timeframes=True)
    selected = native["score_mature"]
    assert proof["native_queries"] == old_proof
    assert proof["mature_rows"] == len(labels["issue_ns"]) == 10
    assert proof["projection_calls"] == len(calls) == 6
    assert proof["exact_native_query_parity"] is proof["exclusive_month_cutoffs"] is True
    assert proof["test_data_used"] is False
    assert [bound for _, bound, _ in calls] == [later.MONTH_EDGES[1]] * 3 + [later.MONTH_EDGES[2]] * 3
    assert all(max_rows == cap and len(issue) <= cap and
               (issue + 288 * target.TICK_NS < bound).all() for issue, bound, max_rows in calls)
    assert tuple(labels) == later.LATER_FULL_DAY_LABEL_KEYS
    assert all(arr.shape == target._direction_path_shape(key, 10)
               and arr.dtype.str == target.DIRECTION_PATH_ARRAY_DTYPES[key] for key, arr in labels.items())
    assert np.array_equal(labels["issue_ns"], native["issue_ns"][selected])
    assert np.array_equal(labels["source_rows"], native["source_rows"][selected])
    assert tape.issue_ns[6] + 288 * target.TICK_NS == later.MONTH_EDGES[1]
    assert tape.issue_ns[6] not in labels["issue_ns"]
    for key in ("state_activity", "state_activity_known", "state_up", "state_direction_known"):
        actual = labels[key][:, np.arange(5), target.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES]
        assert np.array_equal(actual, native[key][selected])


def test_observed_first_event_survives_later_gap_and_censor_stays_unknown(monkeypatch):
    refs, tape, _ = _fixture(monkeypatch)
    labels, _ = later.load_later_full_day_labels(refs)
    first_issue = np.flatnonzero(labels["issue_ns"] == tape.issue_ns[2])[0]
    before_gap = np.flatnonzero(labels["issue_ns"] == tape.issue_ns[3])[0]
    assert labels["first_event_observed"][first_issue].all()
    assert (labels["first_event_time_ns"][first_issue] == tape.issue_ns[3]).all()
    assert (labels["first_event_source_rows"][first_issue] == tape.source_row[3]).all()
    assert (labels["first_event_id"][first_issue] != b"").all()
    assert labels["endpoint_source_rows"][first_issue, 1] == -1
    assert not labels["first_event_observed"][before_gap].any()
    assert (labels["risk_known_through_ns"][before_gap] == tape.issue_ns[3]).all()
    assert (labels["first_event_time_ns"][before_gap] == -1).all()
    assert (labels["first_event_id"][before_gap] == b"").all()
    feb = np.flatnonzero(labels["issue_ns"] == tape.issue_ns[9])[0]
    assert labels["state_activity_known"][feb, 0, 0] and not labels["state_activity"][feb, 0, 0]
    assert labels["state_direction_known"][feb, 0, 0]
    assert labels["first_event_observed"][feb, 0]


def test_rejects_native_query_mask_disagreement(monkeypatch):
    _, tape, states = _fixture(monkeypatch)
    native, observed = later._project(tape, states, tape.issue_ns[1:], tape.source_row[1:], all_timeframes=True)
    native["state_activity_known"][1, 0] ^= True
    with pytest.raises(ValueError, match="EXACT_FULL_DAY_NATIVE_QUERY_PARITY"):
        later._full_day_projection(tape, states, native, observed)


def test_rejects_incorrect_physical_native_endpoint_id(monkeypatch):
    refs, _, _ = _fixture(monkeypatch)
    project = target.project_direction_path_targets

    def change_source_row(*args, **kwargs):
        chunk = project(*args, **kwargs)
        ends = chunk["endpoint_source_rows"].copy()
        first = np.flatnonzero(ends[:, 0] >= 0)[0]
        ends[first, 0] += 1
        return {**chunk, "endpoint_source_rows": ends}

    monkeypatch.setattr(target, "project_direction_path_targets", change_source_row)
    with pytest.raises(ValueError, match="EXACT_FULL_DAY_NATIVE_QUERY_PARITY"):
        later.load_later_full_day_labels(refs)
