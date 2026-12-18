"""Synthetic clocks and bound compressed-envelope checks only."""

import gzip
import hashlib
import json
import numpy as np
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


def vintage(**overrides):
    issue = pd.Timestamp("2025-01-06T00:00Z").value
    publication = b"synthetic daily schedule"
    manifest = {
        **f.DAILY_SCOPE,
        "published_ns": issue - f.BAR,
        "received_ns": issue,
        "effective_from_ns": issue,
        "effective_until_ns": issue + 2 * 288 * f.BAR,
        "publication_sha256": hashlib.sha256(publication).hexdigest(),
        **overrides,
    }
    return dict(
        manifest=manifest,
        trusted_sha256=f.source.canonical_json_sha256(manifest),
        publication=publication,
    )


def test_exact_pinned_version_only_before_issue_and_test():
    t = pd.Timestamp("2025-01-06T00:00Z").value
    query = dict(issue_ns=t, endpoint_ns=t + f.BAR)
    evidence = vintage()
    assert f.require_daily_evidence(**evidence, **query) == evidence["trusted_sha256"]
    for invalid in (
        vintage(instrument="XAG_USD"),
        vintage(source_environment="live"),
        vintage(timezone="UTC"),
        vintage(pause_local_minutes_half_open=[1020, 1085]),
        vintage(holiday_exceptions="observed_gaps"),
        vintage(received_ns=t + 1),
        vintage(published_ns=t + 1),
        vintage(effective_from_ns=t + 1),
        vintage(effective_until_ns=t),
        {**evidence, "publication": b"newer page"},
        {**evidence, "trusted_sha256": "f" * 64},
        {**evidence, "manifest": f.ADVISORY},
    ):
        with pytest.raises(ValueError, match="DAILY_"):
            f.require_daily_evidence(**invalid, **query)
    with pytest.raises(ValueError, match="DAILY_ASOF"):
        f.require_daily_evidence(
            **vintage(effective_until_ns=f.END), issue_ns=t, endpoint_ns=f.END
        )


def daily_fixture(*, missing=None, conflict=False):
    owner = f.learning.path_targets
    g = grid("2025-01-06", 2)
    found = ~f.calendar(g)[1]
    if missing is not None:
        found[missing] = False
    if conflict:
        found[22 * 12] = True
    starts = g[found]
    price = np.full((len(starts), 4), 100.0)
    # A gap down after the daily break. The first peak remains before it.
    price[starts >= g[23 * 12]] = [98.0, 99.0, 95.0, 97.0]
    tape = owner.native.build_native_m5_targets(
        starts,
        price,
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=f.END,
    )
    idx = np.searchsorted(tape.issue_ns, g[[22 * 12 - 1, 22 * 12]])
    issue, rows = tape.issue_ns[idx], tape.source_row[idx]
    facts = owner.gather_horizon_path(
        tape,
        issue,
        source_rows=rows,
        horizon_minutes=f.learning.HORIZONS,
        fold_upper_ns=f.learning.year_bounds(2025)[2],
    )
    return tape, dict(
        issue_ns=issue,
        source_rows=rows,
        target_bps=facts["target_bps"].astype(np.float32),
    )


def test_all_horizons_rebuild_current_and_daily_with_distinct_masks():
    tape, pack = daily_fixture()
    original = pack["target_bps"].copy()
    result = f.horizon_sensitivity(tape, pack, 2025)
    assert result["weekly_target_parity"] and result["sensitivity_only"]
    assert (
        result["daily_evidence_sha256"] is None
        and not result["operational_calendar_changed"]
    )
    assert len(result["horizon_minutes"]) == 288
    assert result["weekly"]["wall"] == [1] + [0] * 287
    assert result["daily"]["wall"][:14] == [1] * 12 + [2, 2]
    assert result["weekly"]["end"] == result["daily"]["end"]
    assert result["daily"]["both"][:14] == [1] + [0] * 11 + [1, 2]
    means = result["added_path_mean_bps"]
    assert means["terminal"][11] is None and means["terminal"][12] == -300
    assert means["mfe.UP"][12] == -50 and means["mfe.DOWN"][12] == 250
    assert means["pre_mfe_mae_lower.UP"][12] == 100
    assert means["pre_mfe_mae_upper.UP"][12] == 250
    np.testing.assert_equal(original, pack["target_bps"])
    json.dumps(result, allow_nan=False)
    binding = vintage()
    bound = f.horizon_sensitivity(tape, pack, 2025, daily_evidence=binding)
    assert bound["daily_evidence_sha256"] == binding["trusted_sha256"]
    assert bound["sensitivity_only"] and not bound["operational_calendar_changed"]


def test_open_gap_stays_unknown_and_conflicting_bar_is_not_dropped():
    tape, pack = daily_fixture(missing=23 * 12)
    result = f.horizon_sensitivity(tape, pack, 2025)["daily"]
    assert result["wall"][-1] == 0 and result["end"][-1] == 2
    tape, pack = daily_fixture(conflict=True)
    result = f.horizon_sensitivity(tape, pack, 2025)
    assert result["daily_conflicting_starts"] == 1 and result["daily"]["both"][0] == 2
    with pytest.raises(ValueError, match="DAILY_EVIDENCE_CONFLICT"):
        f.horizon_sensitivity(tape, pack, 2025, daily_evidence=vintage())


def test_year_targets_identity_and_fold_maturity_fail_closed():
    tape, pack = daily_fixture()
    pack["target_bps"][0, 0, 1] = 1.0
    with pytest.raises(ValueError, match="WEEKLY_TARGET_PARITY"):
        f.horizon_sensitivity(tape, pack, 2025)
    pack["issue_ns"][-1] = f.learning.year_bounds(2025)[2] - 288 * f.BAR
    with pytest.raises(ValueError, match="MATURE_PRETEST"):
        f.horizon_sensitivity(tape, pack, 2025)
