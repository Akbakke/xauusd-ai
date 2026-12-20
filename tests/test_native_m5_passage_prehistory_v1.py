from io import BytesIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gx1.audit import native_m5_passage_prehistory_v1 as ph


def tape(times, year=2008):
    stream = BytesIO()
    pq.write_table(pa.table({"time": times, "dummy": np.arange(len(times))}), stream)
    stream.seek(0)
    key = f"year={year}"
    bounds = dict(time_min_utc=str(times[0]), time_max_utc=str(times[-1]))
    return stream, year, dict(year_rows={key: len(times)}, year_time_bounds={key: bounds})


def test_only_time_decoded(monkeypatch):
    times = pd.date_range("2008-03-09", periods=4, freq="5min", tz="UTC")
    original = pq.ParquetFile.read
    calls = []

    def spy(self, *, columns, use_threads):
        calls.append((columns, use_threads))
        return original(self, columns=columns, use_threads=use_threads)

    monkeypatch.setattr(pq.ParquetFile, "read", spy)
    np.testing.assert_array_equal(ph.year_clock(*tape(times)), times.as_unit("ns").asi8)
    assert calls == [(["time"], False)]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "phase", "count", "boundary", "future"])
def test_closed_on_bad_time_or_scope(fault):
    times = list(pd.date_range("2008-01-01", periods=4, freq="5min", tz="UTC"))
    if fault == "missing":
        times[1] = None
    if fault == "duplicate":
        times[1] = times[0]
    if fault == "phase":
        times[1] += pd.Timedelta(seconds=1)
    if fault == "future":
        times = [t + pd.DateOffset(years=1) for t in times]
    stream, year, m = tape(times, times[0].year)
    if fault == "count":
        m["year_rows"]["year=2008"] -= 1
    if fault == "boundary":
        m["year_time_bounds"]["year=2008"]["time_max_utc"] = str(times[2])
    with pytest.raises(ValueError, match="TIME_COLUMN|YEAR_CLOCK"):
        ph.year_clock(stream, year, m)


def test_weekend_effect_and_strict_purge_against_separate_clock():
    grid = pd.date_range("2008-01-01", "2008-05-01", inclusive="left", freq="5min", tz="UTC").as_unit("ns")
    local = grid.tz_convert("America/New_York")
    keep = ((local.weekday < 4) | ((local.weekday == 4) & (local.hour < 17))
            | ((local.weekday == 6) & (local.hour >= 18)))
    # Exclude a partial first D1. Its next full bar starts on Jan 1 at 22 UTC.
    result = ph.clock_support(grid.asi8, 1, 1)
    assert result["weekly_conflicts"] == (~keep).sum()
    assert result["hypothetical_retained"] == keep.sum()
    first = pd.Timestamp("2008-01-02T22:00Z")
    assert result["first_possible_issue_ns"] == first.value
    issues = grid[keep] + pd.Timedelta(minutes=5)
    before = (issues >= first) & (issues < pd.Timestamp("2008-01-31T00:00Z"))
    assert result["monthly_upper_bounds"]["2008-02"]["prior_capacity"] == before.sum()
    assert result["monthly_upper_bounds"]["2008-02"]["fits_in_clock"]
    empty = ph.clock_support(grid.asi8, 471, 20480)
    assert empty["first_possible_issue_ns"] is None
    assert not any(row["fits_in_clock"] for row in empty["monthly_upper_bounds"].values())


def test_count_complete_request_ranges_and_reject_mismatch(monkeypatch):
    from contextlib import nullcontext

    inputs, parts = {}, {}
    meta = {"year_rows": {}, "year_time_bounds": {}, "source_chunks": []}
    for year in ph.YEARS:
        ticks = pd.date_range(f"{year}-02-01", periods=24 * 12 * 14, freq="5min", tz="UTC")
        stream, _, m = tape(ticks, year)
        key = f"year={year}"
        inputs[key] = {"path": key}
        parts[key] = stream.getvalue()
        for k in m:
            meta[k].update(m[k])
        meta["source_chunks"].append(dict(request_from_utc=str(ticks[0]), first_complete_utc=str(ticks[0]),
                                          request_to_utc_exclusive=str(ticks[-1] + pd.Timedelta(minutes=5)),
                                          last_complete_utc=str(ticks[-1]), complete_candles=len(ticks)))
    # A partially overlapping request cannot be checked against a truncated clock.
    meta["source_chunks"].append(dict(request_to_utc_exclusive="2009-01-10T00:00Z"))
    plan = dict(inputs=inputs, manifest={}, minimum_d1=471, budget_rows=20480)
    guard = {"physical_payload_opens": {name: 1 for name in inputs}}
    monkeypatch.setattr(ph, "read", lambda _: meta)
    monkeypatch.setattr(ph.session.frozen, "payload", lambda b, _: nullcontext(BytesIO(parts[b["path"]])))
    result = ph.measure(plan, guard)
    assert result["complete_request_ranges_checked"] == 3
    assert not result["operational_calendar_changed"] and not result["qualified_source"]
    meta["source_chunks"][1]["complete_candles"] -= 1
    with pytest.raises(ValueError, match="CHUNK_CLOCK"):
        ph.measure(plan, guard)
