"""Reconcile archived native M5 clocks and offline path support. Diagnostics cannot change target masks."""

import gzip
import hashlib
import json
import os
import re
import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from gx1.contracts import xau_tape_provenance_v1 as source
from gx1.audit import native_m5_historical_path_late_extreme_v1 as late

frozen, diag, learning, host, ref, read, need = (
    late.frozen,
    late.diag,
    late.learning,
    late.host,
    late.ref,
    late.read,
    late.need,
)
NAME = "M5_HISTORICAL_PATH_SESSION_20261218_002"
ROOT = host.EVIDENCE / NAME
PARENT = {
    "path": str(late.ROOT / "TERMINAL.json"),
    "sha256": "1b101c96708cb8292a224a4708afd2fdc6e72459302283f328924f87c8533c38",
}
BAR, END = learning.BAR, learning.TEST_START
START = learning.year_bounds(2021)[0]
NY = source.XAU_WEEKLY_CLOSURE_TIMEZONE
DAILY_START, DAILY_END = 17 * 60, 18 * 60
DAILY_SCOPE = dict(
    schema="xau_daily_break_evidence_v1",
    provider="OANDA",
    source_environment="practice",
    instrument=source.XAU_INSTRUMENT,
    timeframe="M5",
    prices="MBA",
    timestamp_semantics="bar_start_utc",
    timezone=NY,
    weekly_contract=source.CANONICAL_NATIVE_WEEKLY_CLOSURE_EXCLUDED_CONTRACT,
    pause_local_minutes_half_open=[DAILY_START, DAILY_END],
    weekdays="Monday_through_Thursday",
    partial_and_reopening_bars="retain",
    holiday_exceptions="none_applied",
)
ALTERNATES = {
    "aug": (
        "XAU_M5_NATIVE_2019_20260701_PRETEST_20260829",
        "6706b1629f5074e99b33bab05f5c76c513c2b3bf52daeec087ae3389994071ce",
    ),
    "sep": (
        "XAU_M5_NATIVE_2005_20260701_PRETEST_20260926",
        "70d7b4f354a80ac89c440852683d9a5b0622b54fc38f2be3cfc18c6e239d3859",
    ),
}
# Retrospective comparisons only. First fully closed five-minute start through
# the first possibly open start, in New York. Partial bars are never discarded.
EARLY = {
    "2025-01-20": "14:30",
    "2025-02-17": "14:30",
    "2025-05-26": "14:30",
    "2025-06-19": "14:30",
    "2025-07-04": "13:00",
    "2025-09-01": "14:30",
    "2025-11-27": "14:30",
    "2025-11-28": "14:45",
    "2026-01-19": "14:30",
    "2026-02-16": "14:30",
    "2026-05-25": "14:30",
    "2026-06-19": "13:00",
}
SPECIAL = [
    ["2024-12-31 17:00", "2025-01-01 18:00"],
    ["2025-04-17 17:00", "2025-04-18 17:00"],
    ["2025-12-24 13:45", "2025-12-25 18:00"],
    ["2025-12-31 17:00", "2026-01-01 18:00"],
    ["2026-04-02 17:00", "2026-04-03 17:00"],
]
ADVISORY = {
    "regular": "https://www.oanda.com/ca-en/trading/hours-of-operation/",
    "holiday": "https://www.oanda.com/ca-en/trading/holiday-trading-hours/",
    "checked_utc": "2026-12-18",
    "effective_asof_proven": False,
    "NY_full_pause": "Mon-Thu [17:00,18:00)",
    "edge": "Sun-Thu [18:00,18:05) separate",
    "early_to_17": EARLY,
    "special": SPECIAL,
}
GZ = {"guard": None, "count": 0, "denied": 0}


def source_guard(event, args):
    if event != "open" or not args or isinstance(args[0], int):
        return
    path = os.fsdecode(args[0])
    if not (path.lower().endswith(".json.gz") or "/source_chunks/" in path):
        return
    state = GZ["guard"]
    if not (
        state
        and state["enabled"]
        and state["active_inputs"] == [path]
        and path in GZ["bound"]
        and args[1] in ("r", "rb")
        and not args[2]
        & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    ):
        GZ["denied"] += 1
        raise PermissionError("UNBOUND_SOURCE_RESPONSE")
    GZ["count"] += 1


def admission(name, parent, parent_name):
    qr = ref(host.EVIDENCE / (name + "_SOURCE_QUALIFICATION.json"))
    q = read(qr)
    host.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(host.typed(b)) == b for b in q["sources"]),
        "QUALIFIED_SOURCE",
    )
    terminal = read(parent)
    policy = read(ref(host.POLICY))
    lane = policy[parent_name.lower()]
    need(
        terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == 0
        and not terminal["test_data_used"]
        and terminal["remaining_invocations"] == lane["remaining_invocations"] == 0
        and not lane["execution_authorized"]
        and lane["terminal"] == parent
        and lane["result"] == terminal["result"]
        and lane["plan"] == terminal["plan"]
        and read(terminal["result"])["optimizer_updates"] == 0,
        "CONSUMED_LINEAGE",
    )
    diag.context.archive_verified(
        lane["final_archive"], terminal["plan"], "FINAL", name=parent_name
    )
    p = read(terminal["plan"])
    return dict(
        **{
            k: p[k]
            for k in (
                "data_terminal",
                "data_result",
                "data_final",
                "statistics",
                "initial_record",
                "epoch1_record",
                "origin",
                "snapshot",
                "timeframes",
                "horizons",
            )
        },
        name=name,
        qualification=qr,
        source_commit=q["source_commit"],
        parent_terminal=parent,
        parent_plan=terminal["plan"],
        parent_result=terminal["result"],
        parent_final=lane["final_archive"],
        output_root=str(host.EVIDENCE / name),
        output_names=[],
        maximum_invocations=1,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
    )


def chunks(m):
    return [
        v
        for v in m["source_chunks"]
        if pd.Timestamp(v["request_to_utc_exclusive"]).value > START
    ]


def plan():
    p = admission(NAME, PARENT, late.NAME)
    prev = read(p["parent_plan"])
    cp = read(prev["parent_plan"])
    manifest = cp["native_manifest"]
    sources = {
        "main": manifest,
        **{
            k: dict(
                path=str(host.typed(manifest).parent.parent / d / "MANIFEST.json"),
                sha256=s,
            )
            for k, (d, s) in ALTERNATES.items()
        },
    }
    inputs = {k: cp["inputs"][k] for k in ("raw_tape", "2025", "2026")}
    for name, b in sources.items():
        m = read(b)
        folder = host.typed(b).parent
        need(
            m["instrument"] == "XAU_USD"
            and m["timeframe"] == m["source_granularity"] == "M5"
            and m["prices"] == "MBA"
            and m["source_environment"] == "practice"
            and m["out_root"] == str(folder)
            and m["timestamp_semantics"] == "bar_start_utc"
            and pd.Timestamp(m["requested_end_utc_exclusive"]).value == END
            and m["source_chunk_schema"] == source.CANONICAL_NATIVE_SOURCE_CHUNK_SCHEMA
            and source.canonical_json_sha256(m["source_chunks"])
            == m["source_chunks_sha256"]
            and source.canonical_json_sha256(
                {k: v for k, v in m.items() if k != "manifest_payload_sha256"}
            )
            == m["manifest_payload_sha256"],
            "PART_IDENTITY",
        )
        if name == "main":
            need(
                m["market_closure_contract"]
                == source.CANONICAL_NATIVE_WEEKLY_CLOSURE_EXCLUDED_CONTRACT,
                "WEEKLY",
            )
            owner = next(
                v
                for v in m["producer_source_files"]
                if v["repo_relative_path"].endswith("/backfill_xauusd_m5_from_oanda.py")
            )
            proof = ref(folder / owner["snapshot_relative_path"])
            need(proof["sha256"] == owner["sha256"], "PRODUCER_SNAPSHOT")
        else:
            need(
                m["market_closure_contract"]
                == source.CANONICAL_NATIVE_CLOSURE_CONTRACT,
                "ALTERNATE_UNFILTERED",
            )
        stop = None
        for item in chunks(m):
            n = item["sequence"]
            start = pd.Timestamp(item["request_from_utc"]).value
            need(
                start == stop if stop is not None else start <= START,
                "CONTIGUOUS_REQUESTS",
            )
            stop = pd.Timestamp(item["request_to_utc_exclusive"]).value
            need(
                start < stop <= END
                and item["relative_path"] == f"source_chunks/chunk-{n:06d}.json.gz"
                and item["incomplete_candles"] == 0,
                "SOURCE_CHUNK",
            )
            inputs[f"{name}_chunk_{n}"] = dict(
                path=str(folder / item["relative_path"]), sha256=item["sha256"]
            )
        need(stop == END, "PRETEST_CLOCK")
        for year in learning.YEARS:
            key = f"year={year}"
            inputs[f"{name}_{year}"] = dict(
                path=str(folder / key / "part-000.parquet"),
                sha256=m["year_sha256"][key],
            )
    for b in inputs.values():
        host.typed(b)
    return dict(
        **p,
        inputs=inputs,
        manifests=sources,
        advisory=ADVISORY,
        producer_snapshot=proof,
        evidence=[prev["parent_plan"], prev["parent_result"], *sources.values()],
        years=list(learning.YEARS),
        question="Did archived XAU_USD M5 starts disappear in local processing, or do absent slots follow the exchange-local daily pause?",
        design="Reconcile three archived OANDA practice responses to three annual clocks, then the main clock to model tape. Time and completion only. NY 17-18 core, boundary, holiday and residual disjoint. Both DST regimes. DEV hypothetical mask sensitivity only.",
        stop="No temporal synthesis. No calendar activation. Fail on any identity, chronology or incomplete source mismatch. No retraining or TEST.",
        resources="CPU 12G/512M, single numerical thread. Last two supervised YEAR archives and forward passes 28.49s. Here 404 compressed headers plus clocks only, estimate 10-75s.",
    )


def stamp(x):
    return pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")


def response_times(raw, item):
    # SHA-verified producer canonical JSON. Do not decode prices, including
    # the final candle whose availability coincides with the sealed boundary.
    buf = gzip.decompress(raw)
    prefix = buf.split(b',"response":', 1)[0]
    request = json.loads(prefix + b"}")["request"]
    lo, hi = (
        pd.Timestamp(item[k]) for k in ("request_from_utc", "request_to_utc_exclusive")
    )
    need(
        request
        == dict(
            instrument="XAU_USD",
            granularity="M5",
            price="MBA",
            **{"from": stamp(lo), "to": stamp(hi)},
        )
        and b'"granularity":"M5"' in buf[len(prefix) :]
        and b'"instrument":"XAU_USD"' in buf[len(prefix) :],
        "RESPONSE_REQUEST",
    )
    times = re.findall(rb'"time":"([^"]+)"', buf)
    n = len(times)
    need(
        n
        == item["complete_candles"]
        == item["response_candles"]
        == buf.count(b'"complete":true')
        and not buf.count(b'"complete":false'),
        "ALL_COMPLETE",
    )
    if not n:
        return np.array([], dtype=np.int64)
    t = pd.to_datetime([x.decode("ascii") for x in times], utc=True).asi8
    need(
        np.all(np.diff(t) > 0)
        and (t % BAR == 0).all()
        and lo.value <= t[0] <= t[-1] < hi.value <= END
        and t[0] == pd.Timestamp(item["first_complete_utc"]).value
        and t[-1] == pd.Timestamp(item["last_complete_utc"]).value,
        "BOUND_RESPONSE_CLOCK",
    )
    return t


def gaps(grid, missing):
    ids = np.flatnonzero(missing)
    if not len(ids):
        return []
    groups = np.split(ids, 1 + np.flatnonzero(np.diff(ids) > 1))
    return [
        [
            pd.Timestamp(int(grid[i[0]]), unit="ns", tz="UTC")
            .tz_convert(NY)
            .isoformat(),
            len(i),
        ]
        for i in groups
    ]


def calendar(grid):
    utc = pd.to_datetime(grid, utc=True)
    ny = utc.tz_convert(NY)
    minute = np.asarray(ny.hour * 60 + ny.minute)
    day = np.asarray(ny.weekday)
    weekend = source.scheduled_weekly_closure_mask(utc)
    core = (day < 4) & (minute >= DAILY_START) & (minute < DAILY_END)
    edge = (~weekend) & (minute == DAILY_END)
    holiday = np.zeros(len(grid), bool)
    for left, r in SPECIAL + [[d + " " + s, d + " 17:00"] for d, s in EARLY.items()]:
        holiday |= (grid >= pd.Timestamp(left, tz=NY).value) & (
            grid < pd.Timestamp(r, tz=NY).value
        )
    holiday &= ~(core | weekend | edge)
    return weekend, core, holiday, edge


def distribution(grid, found):
    weekend, core, holiday, edge = calendar(grid)
    need(not (found & weekend).any(), "MANIFEST_WEEKEND")
    base = ~(weekend | found)
    rest = base & ~(core | holiday | edge)
    need(
        int(base.sum())
        == sum(int((base & m).sum()) for m in (core, holiday, edge, rest)),
        "DISJOINT_CATEGORIES",
    )
    utc = pd.to_datetime(grid, utc=True)
    out = dict(
        expected=int((~weekend).sum()),
        present=int(found.sum()),
        missing=int(base.sum()),
        residual=int(rest.sum()),
        residual_groups=gaps(grid, rest),
        daily_start_hours_utc=frozen.histogram(utc[core].hour),
        core_present_groups=gaps(grid, found & core),
        holiday_conflicts=gaps(grid, found & holiday),
        edge_missing_groups=gaps(grid, edge & base),
    )
    for name, mask in (("daily", core), ("holiday", holiday), ("edge", edge)):
        out[name] = dict(
            slots=int(mask.sum()),
            missing=int((base & mask).sum()),
            present=int((found & mask).sum()),
        )
    starts = np.flatnonzero(core & ~np.r_[False, core[:-1]])
    use = starts[(starts > 0) & (starts + 12 < len(found))]
    out["bracketed_12"] = int(
        (
            found[use - 1]
            & found[use + 12]
            & ~np.lib.stride_tricks.sliding_window_view(found, 12)[use].any(1)
        ).sum()
    )
    out["full_core_windows"] = int(
        (~np.lib.stride_tricks.sliding_window_view(found, 12)[use].any(1)).sum()
    )
    out["eligible_windows"] = len(use)
    return out


def sensitivity(grid, found, issue):
    # Counterfactual support only. Observed starts are retained even on schedule conflicts.
    weekend, core, holiday, _ = calendar(grid)
    loc = (issue - grid[0]) // BAR
    need(
        np.array_equal(grid[loc], issue) and np.all(loc + 288 < len(grid)),
        "WALL_MATURITY",
    )
    d1 = np.flatnonzero((grid // BAR) % 288 == 22 * 12)
    d1 = d1[d1 + 288 < len(grid)]

    def count(mask, idx):
        c = np.r_[0, mask.cumsum()]
        return c[idx + 288] - c[idx]

    n = count(found, loc)
    terminal = found[loc + 287]
    out = {}
    for key, excluded in (
        ("weekly", weekend),
        ("daily", weekend | core),
        ("daily_plus_dates", weekend | core | holiday),
    ):
        missing = ~(excluded | found)
        wall = (n > 0) & (count(missing, loc) == 0)
        eligible = (count(found, d1) > 0) & (count(missing, d1) == 0)
        out[key] = dict(
            wall=int(wall.sum()),
            end=int(terminal.sum()),
            both=int((terminal & wall).sum()),
            complete_D1=int(eligible.sum()),
        )
    return out


def require_daily_evidence(
    *, manifest, trusted_sha256, publication, issue_ns, endpoint_ns
):
    """Check an externally pinned daily-only vintage. Does not authorize a new clock."""
    dates = ("published_ns", "received_ns", "effective_from_ns", "effective_until_ns")
    need(
        type(manifest) is dict
        and set(manifest) == set(DAILY_SCOPE) | set(dates) | {"publication_sha256"}
        and all(manifest[k] == v for k, v in DAILY_SCOPE.items())
        and type(publication) is bytes
        and bool(publication.strip())
        and hashlib.sha256(publication).hexdigest() == manifest["publication_sha256"]
        and source.canonical_json_sha256(manifest) == trusted_sha256,
        "DAILY_BOUND_INSTRUMENT_VERSION",
    )
    need(
        all(
            type(v) is int
            for v in (issue_ns, endpoint_ns, *(manifest[k] for k in dates))
        )
        and issue_ns % BAR == endpoint_ns % BAR == 0
        and 0 < manifest["published_ns"] <= manifest["received_ns"] <= issue_ns
        and 0
        < manifest["effective_from_ns"]
        <= issue_ns
        < endpoint_ns
        <= manifest["effective_until_ns"]
        and endpoint_ns < END,
        "DAILY_ASOF_COVERAGE",
    )
    return trusted_sha256


def horizon_sensitivity(tape, pack, year, *, daily_evidence=None):
    """Rebuild all seven coordinates from exact closes. Emit aggregates, never new labels."""
    issue, target = pack["issue_ns"], pack["target_bps"]
    owner = learning.path_targets
    h = len(learning.HORIZONS)
    lo, _, cutoff = learning.year_bounds(year)
    need(
        year in (2025, 2026)
        and cutoff <= tape.cutoff_ns <= END
        and issue.ndim == 1
        and issue.dtype == np.int64
        and len(issue)
        and np.all(np.diff(issue) > 0)
        and np.all(issue % BAR == 0)
        and lo <= issue[0]
        and int(issue[-1]) + h * BAR < cutoff
        and target.shape == (len(issue), h, 7)
        and target.dtype == np.float32,
        "MATURE_PRETEST_COHORT",
    )
    last = int(issue[-1]) + h * BAR
    proof = None
    if daily_evidence is not None:
        proof = require_daily_evidence(
            **daily_evidence, issue_ns=int(issue[0]), endpoint_ns=last
        )
    clock = tape.issue_ns[: np.searchsorted(tape.issue_ns, last, side="right")]
    at = np.searchsorted(clock, issue)
    need(
        np.all(at < len(clock))
        and np.array_equal(clock[at], issue)
        and np.array_equal(tape.source_row[at], pack["source_rows"])
        and np.all(np.diff(clock) > 0)
        and np.all(clock % BAR == 0),
        "SESSION_SOURCE_AXES",
    )
    grid = np.arange(issue[0], last, BAR, dtype=np.int64)
    found = np.isin(grid + BAR, clock)
    weekend, core, _, _ = calendar(grid)
    need(not (found & weekend).any(), "WEEKLY_CONFLICT")
    conflicts = int((found & core).sum())
    need(proof is None or not conflicts, "DAILY_EVIDENCE_CONFLICT")
    windows = np.lib.stride_tricks.sliding_window_view
    observed = windows(found, h)
    absent = ~(found | weekend)
    weekly_gaps = windows(absent, h)
    daily_gaps = windows(absent & ~core, h)
    counts = {key: np.zeros((3, h), np.int64) for key in ("weekly", "daily")}
    sums = np.zeros((h, 7), np.float64)
    for start in range(0, len(issue), 2048):
        sl = slice(start, start + 2048)
        loc = (issue[sl] - grid[0]) // BAR
        terminal = observed[loc]
        n = terminal.cumsum(1)
        weekly = (n > 0) & ~np.logical_or.accumulate(weekly_gaps[loc], axis=1)
        daily = (n > 0) & ~np.logical_or.accumulate(daily_gaps[loc], axis=1)
        for key, mask in (("weekly", weekly), ("daily", daily)):
            counts[key] += np.stack((mask, terminal, mask & terminal)).sum(1)
        price = np.full(target[sl].shape, np.nan)
        pos = at[sl]
        refpx = tape.ohlc[pos, 3]
        moves = tape.ohlc[pos[:, None] + n, 3] - refpx[:, None]
        price[..., 0] = np.where(terminal, moves, np.nan)
        for i, row in enumerate(pos):
            taken = n[i, daily[i]]
            if not len(taken):
                continue
            path = tape.ohlc[row + 1 : row + 1 + taken[-1]]
            for side, direction in enumerate((1, -1)):
                facts = owner.native.issue_path_excursion_prefix_bounds(
                    path, float(refpx[i]), direction=direction
                )
                for j, field in enumerate(
                    ("mfe_price", "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price")
                ):
                    price[i, daily[i], 1 + 3 * side + j] = facts[field][taken - 1]
        bps = price * (10000.0 / refpx[:, None, None])
        need(
            np.array_equal(np.isfinite(bps[..., 0]), terminal)
            and np.all(np.isfinite(bps[..., 1:]) == daily[..., None]),
            "DAILY_TARGET_SUPPORT",
        )
        added = daily & ~weekly
        sums += np.where(added[..., None] & np.isfinite(bps), bps, 0.0).sum(0)
        bps[..., 1:][added] = np.nan
        need(
            np.array_equal(bps.astype(np.float32), target[sl], equal_nan=True),
            "WEEKLY_TARGET_PARITY",
        )
    more, _, both = counts["daily"] - counts["weekly"]
    means = {}
    for j, name in enumerate(owner.COORDINATE_NAMES):
        denominator = both if j == 0 else more
        means[name] = [
            float(x / n) if n else None
            for x, n in zip(sums[:, j], denominator, strict=True)
        ]
    return dict(
        horizon_minutes=list(learning.HORIZONS),
        **{
            key: dict(zip(("wall", "end", "both"), value.tolist(), strict=True))
            for key, value in counts.items()
        },
        added_path_mean_bps=means,
        weekly_target_parity=True,
        daily_evidence_sha256=proof,
        daily_conflicting_starts=conflicts,
        sensitivity_only=True,
        operational_calendar_changed=False,
    )


def measure(p, guard):
    GZ["bound"] = {b["path"] for b in p["inputs"].values() if b["path"].endswith(".gz")}
    GZ["guard"] = guard
    clocks = {}
    inventories = {}
    for label, b in p["manifests"].items():
        m = read(b)
        pieces = []
        for item in chunks(m):
            bound = p["inputs"][label + "_chunk_" + str(item["sequence"])]
            with frozen.payload(bound, guard) as stream:
                raw = stream.read()
                need(len(raw) == item["size_bytes"], "CHUNK_LENGTH")
                pieces.append(response_times(raw, item))
        times = np.concatenate(pieces)
        need(np.all(np.diff(times) > 0) and times[-1] < END, "INCREASING_CLOCK")
        times = times[times >= START]
        filtered = times
        if label == "main":
            filtered = times[
                ~source.scheduled_weekly_closure_mask(pd.to_datetime(times, utc=True))
            ]
        annual = []
        for y in p["years"]:
            with frozen.payload(p["inputs"][f"{label}_{y}"], guard) as stream:
                col = (
                    pq.ParquetFile(stream)
                    .read(columns=["time"], use_threads=False)
                    .column("time")
                )
                axis = (
                    col.to_numpy(zero_copy_only=False)
                    .astype("datetime64[ns]")
                    .view(np.int64)
                )
                lo, hi, _ = learning.year_bounds(y)
                need(
                    col.null_count == 0
                    and len(axis) == m["year_rows"][f"year={y}"]
                    and lo <= axis[0] <= axis[-1] < hi <= END,
                    "YEAR_PART",
                )
                annual.append(axis.copy())
        combined = np.concatenate(annual)
        need(
            np.array_equal(combined, filtered),
            "NO_LOCAL_MISSING_OR_INSERTED_BARS_" + label,
        )
        inventories[label] = dict(
            chunks=len(pieces),
            responses_in_scope=len(times),
            week_filtered=len(times) - len(filtered),
            exact_parquet=True,
            created_utc=m["created_utc"],
        )
        clocks[label] = combined
        print("ARCHIVED_TIME_PARITY", label, inventories[label], flush=True)
    need(GZ["count"] == len(GZ["bound"]) and not GZ["denied"], "SOURCE_OPENS")
    GZ["guard"] = None
    with (
        frozen.payload(p["inputs"]["raw_tape"], guard) as stream,
        np.load(stream, allow_pickle=False) as z,
    ):
        raw_time = z["issue_ns"]
        raw_rows = z["source_row"]
    main = clocks["main"]
    ok = main + BAR < END
    active = raw_time >= START + BAR
    m = read(p["manifests"]["main"])
    offset = sum(v for k, v in m["year_rows"].items() if k < "year=2021")
    need(
        np.array_equal(raw_time[active], main[ok] + BAR)
        and np.array_equal(raw_rows[active], np.arange(len(main))[ok] + offset),
        "M5_CLOCK_TO_MODEL_TAPE",
    )
    previous = read(read(p["parent_plan"])["parent_result"])["years"]
    years = {}
    for y in p["years"]:
        lo, hi, _ = learning.year_bounds(y)
        grid = np.arange(lo, hi, BAR, dtype=np.int64)
        found = {
            label: np.isin(grid, times[(times >= lo) & (times < hi)])
            for label, times in clocks.items()
        }
        key = str(y)
        item = years[key] = distribution(grid, found["main"])
        for label in ALTERNATES:
            item[label] = dict(
                only_alternative=gaps(grid, found[label] & ~found["main"]),
                only_main=gaps(grid, found["main"] & ~found[label]),
            )
        if y >= 2025:
            axes = frozen.npz(p, guard, key, ())
            at = np.searchsorted(raw_time, axes["issue_ns"])
            need(
                np.array_equal(raw_time[at], axes["issue_ns"])
                and np.array_equal(raw_rows[at], axes["source_rows"]),
                "DEV_AXES",
            )
            item["sensitivity"] = sensitivity(grid, found["main"], axes["issue_ns"])
            base = item["sensitivity"]["weekly"]
            recorded = previous[key]["clocks"]["wall"]
            need(
                [base["wall"], base["wall"], base["end"]] == recorded["count"]
                and base["both"] == recorded["simultaneous"],
                "REPRODUCE_BASE_MASK",
            )
    return dict(
        years=years,
        sources=inventories,
        compressed_opens=GZ["count"],
        strict_tape_rows=int(ok.sum()),
        tape_axis_exact=True,
        observation_only=True,
        operational_calendar_changed=False,
        optimizer_updates=0,
        model_weights_unchanged=True,
        model_forwards=0,
        test_data_used=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    sys.addaudithook(source_guard)
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
