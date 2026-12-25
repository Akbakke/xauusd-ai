"""Synthetic development clocks only. No stored arrays or host commands."""

import json

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_dev_first_v1 as j
from tests.test_native_m5_rolling_hour_v1 import path, B


def test_no_group_on_or_after_seal():
    stop = j.source.SEALED_TEST_START_NS
    spec = dict(cutoff_ns=stop, parts=[dict(path=str(k), row_groups=[0]) for k in range(18)])
    meta = {
        str(k): dict(
            total_row_groups=1,
            total_rows=2,
            selected_groups=[dict(first_bar_ns=stop - 2 * B, last_bar_ns=stop - B, rows=2, index=0)],
        )
        for k in range(18)
    }
    j.boundary(spec, meta)
    meta["17"]["selected_groups"][0]["last_bar_ns"] += B
    with pytest.raises(ValueError, match="DEV_FIRST_SEAL"):
        j.boundary(spec, meta)


def test_clock_freezes_before_gaps_or_price_changes():
    t, x = path(36)
    rows = np.arange(35)
    atr = np.full(len(t), 2.0)
    x[14, 1] = x[14, 3] = 101.5
    before = j.clocks(t, x, rows, atr)
    assert before["carry"][14] == 1 and before["counts"][14, 0] == 12 and before["net"][14] > 0
    t[15:] += B
    x[15:, 2] = 97
    after = j.clocks(t, x, rows, atr)
    assert np.isnan(after["net"][15]) and after["carry"][15] == 0
    for k in before:
        np.testing.assert_equal(before[k][:15], after[k][:15])


def test_no_missing_sign_selection_or_zero_credit():
    d = dict(
        first=np.array([1, 1, -1, 1, 0, -1]),
        carry=np.array([1, 1, 1, 0, 1, -1]),
        net=np.array([0, np.nan, -1, 1, -1, -1]),
    )
    out = j.counts(d, np.ones(6, bool))
    assert (out["resolved"], out["carry_n"], out["hour_n"], out["n"]) == (5, 4, 4, 3)
    assert (out["carry"], out["hour"], out["hour_ties"]) == (2, 2, 1)
    assert out["hour_change_hits"] == out["hour_stay_hits"] == 1
    assert out["up"] == dict(n=1, carry=1, hour=0)


def test_matched_interval_and_continuation_orientation():
    week = np.repeat(np.arange(10), 80)
    issue = week * j.blocks.WEEK + np.arange(800) * B
    out = j.panel(
        dict(
            issue=issue,
            first=np.tile([1, 1, -1, -1], 200),
            carry=np.tile([1, -1, 1, -1], 200),
            net=np.tile([1.0, 1.0, -1.0, -1.0], 200),
        ),
        True,
    )
    assert out["common"]["carry_minus_hour"]["delta"]["point"] == -0.5
    assert out["after_up"]["auc_interval"]["lo"] == 1
    assert out["after_down"]["auc_interval"]["hi"] == 1
    assert out["changes"] == out["hour_change_hits"] == 400


def test_synthetic_windows_and_reconciliation(monkeypatch):
    starts = ["2025-01-06T10:00", "2026-01-05T10:00"]
    t = np.concatenate(
        [path(42, start)[0] + i * j.blocks.WEEK for start, n in zip(starts, (52, 26)) for i in range(n)]
    )
    px = np.full((len(t), 4), 100.0)
    px[:, 1] = np.tile([100.0, 100.0, 102.0, 100.0, 100.0, 100.0], len(t) // 6)
    px[:, 2] = np.tile([100.0, 100.0, 100.0, 100.0, 100.0, 98.0], len(t) // 6)
    px[:, 3] = np.tile([100.0, 100.0, 100.1, 100.0, 100.0, 99.9], len(t) // 6)
    # A different return after an hour, with otherwise matched ranges.
    px[14::42, 3] += 0.1
    m5 = np.ones(len(t))
    h1 = (m5 * 2, t // (12 * B) * (12 * B), np.full(len(t), 100.0))
    monkeypatch.setattr(j, "tape", lambda *_: (t, px, m5, h1))
    p = dict(
        axes={},
        inputs={},
        score_result=dict(outputs={}, years={}),
        cutoffs=dict(cuts={}),
        regimes=dict(limits={}),
        expected_boot=1,
    )
    data = {}
    for year, file, rr in zip(j.dev.a.DEV, j.scored.FILES, (np.arange(52 * 42), np.arange(52 * 42, len(t)))):
        k = str(year)
        issue = t[rr]
        context = np.zeros((len(rr), 5, 3), np.float32)
        context[:, 0, 2] = 1e4 / px[rr, 3]
        context[:, 2, 2] = 200
        p["axes"][k] = dict(
            rows=len(rr),
            issue_ns_sha256=j.scored.check.decade.digest(issue),
            source_rows_sha256=j.scored.check.decade.digest(rr),
            last_target_maturity_ns=int(issue[-1] + j.scored.check.decade.DAY),
        )
        data[file] = dict(rows=rr, issue=issue, context=context)
        p["inputs"][file] = dict(path=file)
        p["score_result"]["years"][k] = {}
        p["score_result"]["outputs"][file] = dict(array_headers={})
    monkeypatch.setattr(j.h, "current_live_boot", lambda: 1)
    monkeypatch.setattr(j, "read", lambda x: x)
    monkeypatch.setattr(j.dev.a, "load_named", lambda v, *_: data[v["path"]])
    monkeypatch.setattr(j.scored, "tables", lambda *_: {})
    monkeypatch.setattr(
        j.blocks, "masks", lambda d, *_: dict.fromkeys(["all", *map(str, range(49))], np.ones(len(d["rows"]), bool))
    )
    out = j.measure(p, dict(denied_attempts=0, physical_payload_opens=data))
    json.dumps(out, allow_nan=False)
    pages = out["pages"]
    assert len(out["months"]) == 18 and pages["H1_2026"]["issued"] == 26 * 42
    assert pages["Q2_2026"]["issued"] == 13 * 42 and pages["June_2026"]["issued"] == 5 * 42
    assert pages["June_2026"]["common"]["carry_minus_hour"]["delta"] is None
    assert pages["2025"]["carry_n"] > pages["2025"]["n"] > 0
