"""Timing, support and future-blindness of the frozen +10 comparison."""

import copy
import numpy as np
import pytest

from gx1.audit import native_m5_passage_after_ten_v1 as job


def test_observed_inclusive_touches_missing_and_equal():
    anchor = np.array([10, 10, 10, 10, 10, 10, np.nan])
    close = np.array([10.5, 10.5, 9.5, 9.5, 10, np.nan, 11])
    high = np.array([10.75, 11, 10.5, 11, 10.5, np.nan, 11])
    low = np.array([9.5, 9.5, 9, 9, 9.5, np.nan, 10])
    width = np.ones(7)
    sign, state = job.observed(anchor, close, high, low, width)
    assert sign.tolist() == [1, 1, 2, 2, 3, 5, 0]
    assert state.tolist() == [0, 1, 2, 3, 0, 4, 4]
    for j in (1, 5):
        h = high.copy()
        h[j] = 10
        with pytest.raises(ValueError, match="TEN_INPUT"):
            job.observed(anchor, close, h, low, width)


def test_only_future_from_delayed_anchor_and_all_missing_paths():
    px = np.full((8, 10), 11.0)
    px[0, -1] = 12
    px[1, -1] = 10
    px[3, 0] = np.nan
    px[4, 1] = np.nan
    px[5, -1] = np.nan
    px[6, 4] = np.nan
    px[6, -1] = 13
    px[7, 7] = np.nan
    ok = np.isfinite(px)
    calendar = np.ones_like(ok)
    calendar[7, 7] = False
    assert job.remaining(px, ok, calendar).tolist() == [1, 2, 3, 0, 4, 5, 4, 3]
    with pytest.raises(ValueError, match="TEN_REMAINING"):
        job.remaining(px, np.ones_like(ok), calendar)
    with pytest.raises(ValueError, match="TEN_REMAINING"):
        job.remaining(px[:, 1:], ok[:, 1:], calendar[:, 1:])


def ledger():
    rows = np.array([[s, k, k, 1, 1] for s in (1, 2) for k in range(4)] * 3)
    rows[8:, 4] = 2
    rows[8:16, 3] = 2
    items = job.pack(*rows.T)
    return {
        m: dict(
            cells=copy.deepcopy(items),
            first_update_ns=i * 100,
            last_maturity_ns=i * 100 + 50,
        )
        for i, m in enumerate(job.MONTHS)
    }


def test_expanding_reference_excludes_intervening_and_current_month():
    history = ledger()
    earlier = job.monthly(history)
    mar = earlier["2024-03"]
    assert mar["remaining"]["sign"] == [1 / 3, 1 / 3]
    assert mar["accounting"]["state"] == [[2 / 3] * 4] * 2
    assert list(earlier) == list(job.MONTHS[2:])
    for m in job.MONTHS[1:]:
        history[m]["cells"][0][-1] += 17
    changed = job.monthly(history)
    assert changed["2024-03"] == mar and changed["2024-04"] != earlier["2024-04"]
    history["2024-01"]["last_maturity_ns"] = history["2024-03"]["first_update_ns"]
    with pytest.raises(ValueError, match="TEN_MATURITY"):
        job.monthly(history)


def test_censoring_cannot_leak_into_either_predictor():
    history = ledger()
    before = job.monthly(history)
    cells = history["2024-01"]["cells"]
    cells.extend(
        [
            [0, 4, 4, 0, 1, 7],
            [5, 4, 4, 4, 1, 9],
            [3, 3, 3, 1, 2, 8],
            [2, 1, 1, 4, 4, 99],
        ]
    )
    assert job.monthly(history) == before
    # Change future outcomes alone. The known sign and first hit counts stay identical.
    original = job.table(cells)
    for row in cells:
        if row[4] == 1:
            row[4] = 3
    newer = job.table(cells)
    assert np.array_equal(original.sum((2, 3, 4)), newer.sum((2, 3, 4)))
    assert job.monthly(history)["2024-03"]["remaining"] is None
    assert (
        job.monthly(history)["2024-03"]["accounting"] == before["2024-03"]["accounting"]
    )
    cells.append(cells[0])
    with pytest.raises(ValueError, match="TEN_TABLE"):
        job.table(cells)


def test_impossible_observations_rejected():
    for row in ([1, 4, 0, 0, 2, 1], [5, 2, 0, 5, 0, 1], [4, 0, 0, 5, 0, 1]):
        with pytest.raises(ValueError, match="TEN_PREFIX"):
            job.table([row])
    with pytest.raises(ValueError, match="TEN_TABLE"):
        job.table([[1, 3, 0, 3, 2, -1]])
    with pytest.raises(ValueError, match="TEN_TRANSITION"):
        job.table([[1, 1, 6, 1, 2, 1]])


def test_update_and_anchor_timing(monkeypatch):
    from types import SimpleNamespace

    issue = np.asarray([m + "-10" for m in job.MONTHS], dtype="datetime64[ns]").view(
        np.int64
    )
    n = len(issue)
    # Second row moves into February at update, with no change of year.
    issue[1] = np.datetime64("2024-01-31T23:55", "ns").astype(np.int64)
    price = np.tile([10.0, 11.0, 13.0] + [12.0] * 9, n)
    times = (issue[:, None] + np.arange(1, 13) * job.BAR).ravel()
    m5 = SimpleNamespace(available_ns=times.copy())
    tape = SimpleNamespace(
        issue_ns=times, bars_by_timeframe={"M5": m5}, ohlc=np.column_stack([price] * 4)
    )
    opened = np.ones(len(times), bool)
    up = np.ones(n, np.int64)
    grid = (
        tape,
        np.arange(n * 12),
        np.arange(n) * 12,
        opened,
        opened,
        price,
        up.astype(float),
        2 * up,
        up,
    )
    meta = dict(
        outputs={},
        reference_replay=True,
        model_weights_unchanged=True,
        native_forwards=0,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
    )
    for key in (
        "checkpoint_sha256",
        "source_rows_sha256",
        "control_sha256",
        "state_sha256",
        "minimum_separation_ns",
        "comparable_sha256",
        "quiet_sha256",
        "slot_sha256",
    ):
        meta[key] = "same"
    for key in (
        "training_authorized",
        "selection",
        "test_data_used",
        "checkpoint_loaded",
        "dev_scored",
        "economic_edge_proven",
    ):
        meta[key] = False
    history = np.zeros((5, 9), np.int64)
    history[1, 1] = n
    windows = dict(
        year=dict(
            eligible_states=history[1].tolist(), available=[history[1, :6].tolist()]
        )
    )
    coverage = dict(years={"2024": dict(counts=[[None, history.tolist()]])})
    monkeypatch.setattr(job, "read", lambda x: x)
    monkeypatch.setattr(
        job.parent,
        "replay",
        lambda *args: (meta, {"issue": issue}, np.arange(n), up, up, grid),
    )
    plan = dict(
        parent_plan={}, parent_result=meta, window_result=windows, coverage=coverage
    )
    result = job.measure(plan, {})["ledger"]["2024-02"]
    assert result["changed_month"] == result["issued"] == 1
    assert result["cells"] == [[1, 1, 1, 1, 2, 1]]
    price[14] = 11.0
    assert job.measure(plan, {})["ledger"]["2024-02"]["cells"] == [[1, 1, 1, 1, 1, 1]]
    m5.available_ns[13] += 1
    with pytest.raises(ValueError, match="TEN_AVAILABLE"):
        job.measure(plan, {})
