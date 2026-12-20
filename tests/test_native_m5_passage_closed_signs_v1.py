"""Synthetic observed-price clocks and frozen sign accounting. No fitting."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_passage_closed_signs_v1 as c
from gx1.contracts.market_state_native_m5_targets_v1 import build_native_m5_targets


@pytest.fixture
def tape():
    step = c.a.base.BAR
    days = np.arange(4 * 288, dtype=np.int64)
    days = np.delete(days, [44, 45, 287, 288, 935])
    time = c.a.base.FIT_END - (4 * 288 + 2) * step + days * step
    prices = 100 + days % 13
    return build_native_m5_targets(
        time,
        np.column_stack((prices, prices + 2, prices - 2, prices + (days % 2))).astype(
            np.float64
        ),
        source_ref=dict(path="/toy", sha256="0" * 64),
        cutoff_ns=c.a.base.FIT_END,
    )


def test_verify_partial_bins_year_end_and_gap(tape):
    assert c.raw_clocks(tape)
    b = tape.bars_by_timeframe["M5"]
    assert b.source_gap[44] and b.observed_previous[44]
    last = c.last_adjacent(tape.issue_ns, tape, tape.source_row)
    assert last[44] == 2 and b.close_sign[44] != 2
    assert np.array_equal(
        last[1:][~b.source_gap[1:]], b.close_sign[1:][~b.source_gap[1:]]
    )
    h = tape.bars_by_timeframe["H4"]
    assert np.any(h.m5_count < 48)
    with pytest.raises(ValueError, match="SIGN_RAW_JOIN"):
        c.last_adjacent(tape.issue_ns, tape, tape.source_row[::-1])


@pytest.mark.parametrize(
    "field",
    [
        "open_sign",
        "close_sign",
        "observed_previous",
        "source_gap",
        "available_ns",
        "m5_count",
        "previous_close",
    ],
)
def test_check_detects_changed_owner(tape, field):
    bars = dict(tape.bars_by_timeframe)
    b = bars["M15"]
    v = getattr(b, field).copy()
    v[1] = not v[1] if v.dtype == bool else v[1] + 1
    bars["M15"] = replace(b, **{field: v})
    with pytest.raises(ValueError, match="SIGN_"):
        c.raw_clocks(replace(tape, bars_by_timeframe=bars))


def test_just_before_and_at_close_distinguish_unknown_and_equal():
    b = SimpleNamespace(
        available_ns=np.array([3, 6, 9]),
        bar_start_ns=np.array([0, 3, 6]),
        observed_previous=np.array([False, True, True]),
        open_sign=np.array([0, 0, -1]),
        close_sign=np.array([0, 1, 1]),
    )
    issue = np.array([5, 6, 8, 9])
    idx, signs = c.asof(b, issue, b.bar_start_ns, np.array([0, 1, 1, 2]))
    assert idx.tolist() == [0, 1, 1, 2] and signs.tolist() == [
        [2, 2],
        [0, 1],
        [0, 1],
        [-1, 1],
    ]
    for tails in ([1, 1, 1, 2], [0, 0, 1, 2], [-1, 1, 1, 2]):
        with pytest.raises(ValueError, match="SIGN_LAST_CLOSED"):
            c.asof(b, issue, b.bar_start_ns, np.array(tails))


def test_source_to_compact(tape):
    rows = np.arange(680, 980)
    issue = tape.issue_ns[rows]
    fields = ["ret_1", "mtf_candle_raw_close_change_local_geometry"]
    profile = {"physical_field_names": {"mtf": fields}}
    provider = SimpleNamespace(
        profile=profile,
        issue_ns=tape.issue_ns,
        input_ready=np.ones(len(tape.issue_ns), bool),
        tf_values={},
        tf_times={},
        tf_tails={},
    )
    values = []
    names = []
    for tf in c.TF:
        b = tape.bars_by_timeframe[tf]
        provider.tf_values[tf] = np.column_stack((b.close_sign, b.close_sign)).astype(
            np.float32
        )
        provider.tf_tails[tf] = (
            np.searchsorted(b.available_ns, tape.issue_ns, side="right") - 1
        )
        provider.tf_times[tf] = b.bar_start_ns
        values.append(provider.tf_values[tf][provider.tf_tails[tf][rows]])
        names.extend(
            [
                "snapshot:signal:ret_1",
                "snapshot:signal:candle.raw_close_change_local_geometry",
            ]
            if tf == "M5"
            else ["snapshot:" + tf + ":" + k for k in fields]
        )
    pack = dict(
        values=np.column_stack(values),
        issue_ns=issue,
        source_rows=rows,
        current_sign=c.last_adjacent(issue, tape, rows) + 1,
    )
    signs, info = c.closed_signs(tape, provider, pack, names)
    assert signs.shape == (len(rows), 10) and all(
        not v["ret"]["disagree"] for v in info.values()
    )
    pack["values"][1, 2] += 1
    with pytest.raises(ValueError, match="SIGN_COMPACT_M15"):
        c.closed_signs(tape, provider, pack, names)


def test_gaps_kept_on_observed_support_both_sides_and_missing_outcomes_excluded():
    s = np.ones((8, 10), np.int8)
    s[1, 1] = -1
    s[2, 8] = 0
    s[3, 1] = 0
    s[4, 9] = 2
    a = dict(
        control=np.array([1, 2, 2, 1, 1, 0, 3, 4]),
        last=np.array([1, 2, 1, 0, 1, 1, 1, 1]),
        signs=s,
        score=np.arange(8) + 0.5,
        source_rows=np.arange(8),
    )
    fact = c.coverage(a)
    assert [
        fact[k]["rows"]
        for k in ("unique", "adjacent", "observed", "gap_additions", "matched")
    ] == [5, 3, 4, 1, 2]
    assert fact["excluded_equal_known"] == 2 and fact["excluded_unknown"] == 1
    assert fact["signs"]["M5_close"] == [1, 1, 3, 0]
    a["last"][0] = -1
    with pytest.raises(ValueError, match="SIGN_COVERAGE"):
        c.coverage(a)


def test_condition_on_month_not_pooled_margins():
    # Each month's positive and negative sign have the same conditional frequency.
    rec = []
    for above in (True, False):
        up = np.tile(np.array([above, above, above, not above]), 4)
        s = np.repeat(
            np.where(np.arange(16) < (12 if above else 4), 1, -1)[:, None], 10, axis=1
        )
        rec.append(c.cell(s, up, np.full(16, 1.0 if above else -1.0)))
    _, w, y, p, right = c.measures(rec)
    assert (w == 3).all() and (y == 0).all() and np.allclose(p, 0)
    assert (right == 10).all()
    rec[0]["both"][0] = 16
    with pytest.raises(ValueError, match="SIGN_MARGINS"):
        c.measures(rec)


def test_opposite_direction_and_quarter_draws():
    up = np.array([True, True, False, False])
    s = np.tile(np.where(up, 1, -1)[:, None], (1, 10))
    s[:, 0] *= -1
    prob = np.where(up, 0.8, 0.2)
    z = np.log(prob / (1 - prob))
    item = c.cell(s, up, z)
    table = {k: {g: item for g in c.GROUPS} for k in c.m.b.MONTHS[1:]}
    result = c.summary(table)["all"]
    assert result["actual"] == [-1] + [1] * 9 and result["forecast"] == pytest.approx(
        [-0.6] + [0.6] * 9
    )
    assert result["lower"] == result["upper"] == result["actual"]
    assert result["consistent"] == [False] + [True] * 9
    assert (
        result["years"]["2021"]["rows"] == 44 and result["years"]["2023"]["rows"] == 48
    )
    assert result["compact_monthly_auc"] == 1
    del table["2023-02"]
    with pytest.raises(ValueError, match="SIGN_PERIOD"):
        c.summary(table)
