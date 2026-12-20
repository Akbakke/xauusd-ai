"""Timestamp-only feasibility of an earlier first-passage split on the existing M5 tape."""

from zoneinfo import ZoneInfo

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gx1.audit import native_m5_historical_path_session_v1 as session
from gx1.features.htf_features import build_multi_tf_v4_closed_timestamp_indices

host, read, need, source = session.host, session.read, session.need, session.source
NAME = "M5_FIRST_PASSAGE_PREHISTORY_20261220_001"
PREVIOUS = "M5_FIRST_PASSAGE_SWING_20261220_002"
PARENT = dict(path=str(host.EVIDENCE / PREVIOUS / "TERMINAL.json"),
              sha256="c82b6a8dac602c67fb65637f30946e4d6471cdd0484b1c0d1167ad147f85f885")
SESSION = dict(path=str(session.ROOT / "TERMINAL.json"),
               sha256="9b90a28945ce68b9eef39e08ae07f7de5e2099de7b09f4df764f36f6cb5c3b89")
YEARS = (2006, 2007, 2008)
STOP = pd.Timestamp("2009-01-01", tz="UTC").value
DAY = 288 * session.BAR


def plan():
    # The earlier session plan authenticates this exact pre-TEST manifest.
    p = session.admission(NAME, SESSION, session.NAME)
    evidence = [p["parent_" + k] for k in ("terminal", "plan", "result", "final")]
    manifest = read(p["parent_plan"])["manifests"]["sep"]
    folder = host.typed(manifest).parent
    m = read(manifest)
    need((folder.name, manifest["sha256"]) == session.ALTERNATES["sep"]
         and m["out_root"] == str(folder) and m["instrument"] == "XAU_USD"
         and m["timeframe"] == m["source_granularity"] == "M5" and m["prices"] == "MBA"
         and m["source_environment"] == "practice" and m["timestamp_semantics"] == "bar_start_utc"
         and m["market_closure_contract"] == source.CANONICAL_NATIVE_CLOSURE_CONTRACT
         and m["explicit_vedtak_id"] == "OANDA_M5_PRETEST_2005_20260926"
         and pd.Timestamp(m["requested_end_utc_exclusive"]).value == session.END, "PRETEST_V1")
    inputs = {}
    for year in YEARS:
        key = f"year={year}"
        inputs[key] = dict(path=str(folder / key / "part-000.parquet"), sha256=m["year_sha256"][key])
        host.typed(inputs[key])

    policy = read(session.ref(host.POLICY))
    lane = policy[PREVIOUS.lower()]
    past = read(PARENT)
    need(lane["terminal"] == PARENT and lane["state"] == "COMPLETE_CONSUMED"
         and lane["remaining_invocations"] == past["remaining_invocations"] == 0
         and past["status"] == "COMPLETE" and past["exit_code"] == 0 and not past["test_data_used"]
         and lane["plan"] == past["plan"] and lane["result"] == past["result"], "PREVIOUS_TERMINAL")
    session.diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PREVIOUS)
    ev = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]["evidence"]
    mf = ev["passage_mfit"]
    rows = read(mf["result"])["rows_added"]
    warmup = ev["fresh_d1_history"]["minimum_closed_D1_from_scratch"]
    need((warmup, mf["start_cursor"], mf["cursor"], rows) == (471, 32, 80, 12288), "REFERENCE_BUDGET")
    p.update(parent_terminal=PARENT, parent_plan=past["plan"], parent_result=past["result"],
             parent_final=lane["final_archive"], evidence=evidence + [manifest, mf["result"]],
             manifest=manifest, inputs=inputs, years=list(YEARS), columns=["time"], stop_exclusive_ns=STOP,
             minimum_d1=warmup, budget_rows=rows // (mf["cursor"] - mf["start_cursor"]) * mf["cursor"],
             question="Could a fresh 80-step fit precede a whole UTC month before 2009 on the M5 clock?",
             design="Compare v1 timestamps with the weekly-only hypothesis. Strict 24h expiry before each cutoff. "
                    "Check every 2008 month. No outcome, forecast, training, rebinding or calendar activation.",
             resources="CPU producer 12G/512M, one numerical thread. Three time columns, under 7 MiB hashed.")
    return p


def year_clock(stream, year, m):
    key = f"year={year}"
    col = pq.ParquetFile(stream).read(columns=["time"], use_threads=False).column("time")
    need(pd.api.types.is_datetime64_any_dtype(col.type.to_pandas_dtype()) and not col.null_count,
         "TIME_COLUMN")
    axis = col.to_numpy(zero_copy_only=False).astype("datetime64[ns]").view(np.int64)
    bounds = m["year_time_bounds"][key]
    need(len(axis) == m["year_rows"][key] > 0 and np.all(np.diff(axis) > 0)
         and np.all(axis % session.BAR == 0)
         and pd.Timestamp(f"{year}-01-01", tz="UTC").value <= axis[0] == pd.Timestamp(bounds["time_min_utc"]).value
         and pd.Timestamp(bounds["time_max_utc"]).value == axis[-1]
         < pd.Timestamp(f"{year + 1}-01-01", tz="UTC").value <= STOP, "YEAR_CLOCK")
    return axis.copy()


def clock_support(axis, minimum_d1, budget_rows):
    need(axis.dtype == np.int64 and axis.ndim == 1 and len(axis) and axis[-1] < STOP
         and np.all(np.diff(axis) > 0) and np.all(axis % session.BAR == 0), "M5_AXIS")
    grid = pd.to_datetime(axis, utc=True)
    closed = source.scheduled_weekly_closure_mask(grid)
    starts = grid[~closed]
    labels = build_multi_tf_v4_closed_timestamp_indices(starts)["D1"]
    issue = starts.asi8 + session.BAR
    available = np.searchsorted(labels.asi8 + DAY, issue, side="right")
    usable = issue[(available >= minimum_d1) & (issue < STOP)]
    # Independent local weekday arithmetic and UTC 22:00 bins. No generated candles.
    local = grid.tz_convert(ZoneInfo("America/New_York"))
    hour = 24 * local.weekday + local.hour
    check = axis[(hour < 4 * 24 + 17) | (hour >= 6 * 24 + 18)]
    origin = 22 * DAY // 24
    bins = np.unique((check - origin) // DAY) * DAY + origin
    full = bins[(bins >= check[0]) & (bins + DAY <= check[-1] + session.BAR)]
    need(np.array_equal(starts.asi8, check) and np.array_equal(labels.asi8, full), "INDEPENDENT_D1_CLOCK")
    possible = check + session.BAR
    if len(full) >= minimum_d1:
        possible = possible[(possible >= full[minimum_d1 - 1] + DAY) & (possible < STOP)]
    else:
        possible = possible[:0]
    need(np.array_equal(possible, usable), "WARMUP_ISSUES")
    months = {}
    for lo in pd.date_range("2008-01-01", periods=12, freq="MS", tz="UTC"):
        hi = lo + pd.offsets.MonthBegin()
        before = int((usable + DAY < lo.value).sum())
        later = int(((usable >= lo.value) & (usable + DAY < hi.value)).sum())
        need(before == np.searchsorted(possible, lo.value - DAY)
             and later == np.searchsorted(possible, hi.value - DAY) - np.searchsorted(possible, lo.value),
             "STRICT_24H_CUTOFF")
        months[lo.strftime("%Y-%m")] = dict(prior_capacity=before, month_capacity=later,
                                            fits_in_clock=before >= budget_rows and later > 0)
    return dict(unfiltered_starts=len(grid), weekly_conflicts=int(closed.sum()),
                weekly_conflicts_by_year={str(y): int(closed[grid.year == y].sum()) for y in YEARS},
                hypothetical_retained=len(starts), closed_d1=len(labels),
                first_possible_issue_ns=int(usable[0]) if len(usable) else None,
                monthly_upper_bounds=months)


def measure(p, guard):
    m = read(p["manifest"])
    parts = []
    for year in YEARS:
        with session.frozen.payload(p["inputs"][f"year={year}"], guard) as stream:
            parts.append(year_clock(stream, year, m))
    axis = np.concatenate(parts)
    need(guard["physical_payload_opens"] == {v["path"]: 1 for v in p["inputs"].values()}, "PART_OPENS")
    checked = 0
    for chunk in m["source_chunks"]:
        end = pd.Timestamp(chunk["request_to_utc_exclusive"]).value
        if end > STOP:
            break
        start = pd.Timestamp(chunk["request_from_utc"]).value
        i, j = np.searchsorted(axis, [start, end])
        need(j - i == chunk["complete_candles"] and (j == i or (
            axis[i] == pd.Timestamp(chunk["first_complete_utc"]).value
            and axis[j - 1] == pd.Timestamp(chunk["last_complete_utc"]).value)), "CHUNK_CLOCK")
        checked += 1
    need(checked > 0, "CHUNK_SUPPORT")
    return dict(clock=clock_support(axis, p["minimum_d1"], p["budget_rows"]),
                complete_request_ranges_checked=checked, columns_decoded=["time"],
                operational_calendar_changed=False, qualified_source=False, forecasts_scored=0,
                optimizer_updates=0, model_forwards=0, test_data_used=False, economic_edge_proven=False)


if __name__ == "__main__":
    session.diag.execute(NAME, PARENT, plan, measure, FIREWALL)
