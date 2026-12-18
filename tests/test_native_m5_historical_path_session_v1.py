"""Synthetic clocks and bound compressed-envelope checks only."""

import gzip
import json
import pandas as pd
import pytest

from gx1.audit import native_m5_historical_path_session_v1 as f


def grid(date, days=1):
    return pd.date_range(date, periods=days * 288, freq="5min", tz="UTC").asi8


@pytest.mark.parametrize(("date", "hour"), [("2025-01-06", 22), ("2025-07-07", 21)])
def test_break_dst_and_edge(date, hour):
    t = grid(date)
    weekend, core, holiday, edge = f.calendar(t)
    assert (
        not weekend.any() and not holiday.any() and core.sum() == 12 and edge.sum() == 1
    )
    assert core[hour * 12] and edge[hour * 12 + 12]
    d = f.distribution(t, ~core)
    assert d["bracketed_12"] == 1 and d["residual"] == 0 and d["edge"]["present"] == 1
    json.dumps(d, allow_nan=False)


def test_holiday_and_other_missing_are_separate():
    t = grid("2025-07-04")
    weekend, core, holiday, edge = f.calendar(t)
    assert holiday.sum() == 48 and not (core | edge).any()
    observed = ~(weekend | holiday)
    observed[66] = False
    d = f.distribution(t, observed)
    assert d["holiday"]["missing"] == 48 and d["residual"] == 1


def test_absence_remains_unknown_outside_schedule():
    t = grid("2025-01-06", 2)
    found = ~f.calendar(t)[1]
    m = f.sensitivity(t, found, t[[1]])
    assert m["weekly"]["both"] == 0 and m["daily"]["both"] == 1
    found[100] = False
    assert f.sensitivity(t, found, t[[1]])["daily_plus_dates"]["wall"] == 0


def test_source_header_without_price_access():
    dt = "2025-01-06T00:00:00+00:00"
    end = "2025-01-06T00:05:00+00:00"
    item = dict(
        request_from_utc=dt,
        request_to_utc_exclusive=end,
        response_candles=1,
        complete_candles=1,
        first_complete_utc=dt,
        last_complete_utc=dt,
    )
    body = dict(
        request={
            "from": f.stamp(dt),
            "to": f.stamp(end),
            "granularity": "M5",
            "price": "MBA",
            "instrument": "XAU_USD",
        },
        response=dict(
            instrument="XAU_USD",
            granularity="M5",
            candles=[dict(time=f.stamp(dt), complete=True)],
        ),
    )

    def encoded():
        return gzip.compress(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        )

    assert f.response_times(encoded(), item).tolist() == [pd.Timestamp(dt).value]
    body["response"]["candles"][0]["complete"] = False
    with pytest.raises(ValueError, match="ALL_COMPLETE"):
        f.response_times(encoded(), item)


def test_only_active_compressed_path(monkeypatch):
    path = "source_chunks/test.json.gz"
    g = dict(
        guard=dict(enabled=True, active_inputs=[path]), bound={path}, count=0, denied=0
    )
    monkeypatch.setattr(f, "GZ", g)
    f.source_guard("open", ("FINAL.tar.gz", "r", 0))
    f.source_guard("open", (path, "r", 0))
    for name, mode in ((path, "w"), ("unknown.json.gz", "r")):
        with pytest.raises(PermissionError):
            f.source_guard("open", (name, mode, 0))
    g["guard"]["enabled"] = False
    with pytest.raises(PermissionError):
        f.source_guard("open", (path, "r", 0))
    assert g["count"] == 1 and g["denied"] == 3
