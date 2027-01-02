"""Breaks out of a wild hour: triggers and answers counted by hand, nothing known too early, and a planted sign that must be found while a coin must not be. Invented prices only."""

from functools import partial
from itertools import product

import numpy as np
import pandas as pd
import pytest

from gx1.models import clean_expansion as trees
from gx1.studies import hour_break_state_v1 as state, hour_break_v1 as study

START = pd.Timestamp("2024-06-03 13:00", tz="UTC")


def tape(closes, start=START, wide=0.01):
    """Bars that begin where the last one ended, `wide` beyond both ends."""
    close = np.asarray(closes, float)
    begin = np.r_[100.0, close[:-1]]
    return pd.DataFrame(dict(time=pd.date_range(start, periods=len(close), freq="5min"), open=begin, high=np.maximum(begin, close) + wide, low=np.minimum(begin, close) - wide, close=close, volume=10.0))


def hours(bars, at=(12,)):
    at = np.array(at)
    return pd.DataFrame({"at": at, "bars": 12, "time": pd.DatetimeIndex(bars.time)[at]})


def found(closes, releases=(), ruler=1.0):
    bars = tape(closes)
    hour, bar, k, side = state.found(bars, np.full(len(bars), ruler), hours(bars), pd.DatetimeIndex(releases, tz="UTC") if len(releases) else pd.DatetimeIndex([], tz="UTC"))
    return list(zip(hour, bar, k, side))


CALM = [100.0] * 12


def test_the_first_close_that_is_far_enough_is_the_trigger():
    assert found(CALM + [100.3, 99.7, 100.39, 100.4, 102.0] + [102.0] * 20) == [(0, 3, 15, 1.0)]
    assert found(CALM + [99.0] * 20) == [(0, 0, 12, -1.0)]
    assert found(CALM + [100.3] * 24) == []
    assert found(CALM + [100.7] * 24, ruler=2.0) == []  # 0.35 of the ruler


def test_the_bar_of_a_release_and_the_last_bar_are_passed_over():
    rise = CALM + [100.0, 101.0, 101.0] + [101.0] * 20
    assert found(rise)[0][1] == 1
    assert found(rise, ["2024-06-03 14:05"])[0][1] == 2
    assert found(CALM + [100.0] * 11 + [103.0] * 15) == []
    assert found(CALM + [100.0] * 10 + [103.0] * 15)[0][1] == 10


def path(steps):
    """Bars after T, each from one place to the next with nothing beyond, as (furthest on, furthest back, close)."""
    now = np.r_[0.0, steps]
    return np.stack([np.maximum(now[:-1], now[1:]), -np.minimum(now[:-1], now[1:]), now[1:]], 1)


@pytest.mark.parametrize("steps, hit, back, still, mirror", [
    ([0.5, 1.2] + [0.0] * 10, 1, 0, 0, 0),
    ([-0.5, 1.3] + [0.0] * 10, 0, 1, 0, 0),
    ([-0.49, 1.1] + [1.0] * 10, 0, 0, 1, 0),
    ([-1.2] + [2.0] * 11, 0, 1, 0, 1),
    ([0.5, -1.3] + [0.0] * 10, 0, 1, 0, 0)])
def test_which_way_first(steps, hit, back, still, mirror):
    out, _ = state.race(path(steps)[None], np.ones((1, 12), bool), np.array([12]))
    assert out[0, :4].tolist() == [hit, back, still, mirror]


def test_a_bar_that_reaches_both_is_back_first_and_the_rest_of_the_hour_is_shorter():
    p = path([0.0] * 12)
    p[3] = 1.5, 0.6, 1.0
    out, _ = state.race(p[None], np.ones((1, 12), bool), np.array([12]))
    assert out[0, [0, 1, 3, 4]].tolist() == [0, 1, 0, 1]
    late = path([0.1] * 6 + [1.3] * 6)
    out, _ = state.race(np.stack([late, late]), np.ones((2, 12), bool), np.array([12, 6]))
    assert out[:, 0].tolist() == [1, 0] and out[:, 5].tolist() == [1.3, 0.1]


def test_luck_is_every_way_the_coin_can_fall():
    rng = np.random.default_rng(1)
    p = np.zeros((3, 12, 3))
    for i in range(3):
        close = np.cumsum(rng.normal(0, 0.45, 12))
        begin = np.r_[0.0, close[:-1]]
        p[i] = np.stack([np.maximum(begin, close) + 0.1, -np.minimum(begin, close) + 0.1, close], 1)
    there = np.ones((3, 12), bool)
    there[1, 4] = False
    p[1, 4] = 0

    def sure(path, there):
        hits = 0
        for ways in product((1, -1), repeat=12):
            was = now = 0.0
            for (top, floor, close), ok, way in zip(path, there, ways):
                if ok:
                    ends = now + (top - was) * way, now + (-floor - was) * way
                    if min(ends) <= -0.5:
                        break
                    if max(ends) >= 1.2:
                        hits += 1
                        break
                    was, now = close, now + (close - was) * way
        return hits / 2**12

    _, luck = state.race(p, there, np.full(3, 12), draws=40000)
    many = np.repeat(np.arange(3), 4000)
    thrown = state.one_coin(p[many], there[many], np.full(len(many), 12), 9).reshape(3, -1).mean(1)
    assert np.allclose(thrown, luck, atol=0.03)
    assert np.allclose(luck, [sure(a, b) for a, b in zip(p, there)], atol=0.01)


def market(seed=3, days=40):
    """Gold, notes, silver and futures minutes for some weeks, a random walk each."""
    rng = np.random.default_rng(seed)
    time = pd.date_range("2024-05-06", periods=days * 288, freq="5min", tz="UTC")
    close = 2000 + np.cumsum(rng.normal(0, 1, len(time)))
    begin = np.r_[2000.0, close[:-1]]
    bars = pd.DataFrame(dict(time=time, open=begin, high=np.maximum(begin, close) + rng.random(len(time)), low=np.minimum(begin, close) - rng.random(len(time)), close=close, volume=rng.integers(50, 500, len(time)).astype(float)))
    markets = {k: pd.Series(np.cumsum(rng.normal(0, 1e-4, len(time))), time + pd.Timedelta("5min")) for k in ("note", "silver")}
    n = len(time) * 5
    mid = 20000 + np.cumsum(rng.normal(0, 2, n))
    m = pd.DataFrame(dict(bar_start_ns=pd.date_range("2024-05-06", periods=n, freq="1min", tz="UTC").as_unit("ns").asi8, contract_index=1, unknown=0, volume_valid=True, ofi_valid=True, bbo_valid=True, covered_ns=60e9,
                          opening_mid_tick=np.r_[20000.0, mid[:-1]], closing_mid_tick=mid, ofi_contracts=rng.normal(0, 50, n), tw_imbalance=rng.uniform(-1, 1, n),
                          **{k: rng.integers(1, 100, n) for k in ("buy", "sell", "bid_refill_contracts", "ask_refill_contracts", "bid_depletion_contracts", "ask_depletion_contracts")}))
    return bars, markets, m.assign(volume=m.buy + m.sell)


def fields(bars, markets, m):
    at = np.arange(288 * 15, len(bars) - 30, 12)
    rows = hours(bars, at).assign(week=pd.Timestamp("2024-05-06"), year=2024, epoch=1)
    s = state.made(bars, np.full(len(bars), 3.0), rows, np.zeros(len(rows)), np.full(len(rows), 0.3), np.ones(len(rows), bool), pd.DatetimeIndex([], tz="UTC"), markets)
    now, side = pd.DatetimeIndex(s.rows.time).as_unit("ns").asi8, s.rows.side.to_numpy()
    b = state.Book(m)
    return s.rows, pd.concat([s.x, b.fields(now, side)], axis=1), b.lines(now, side)[0]


def test_nothing_is_known_before_its_time():
    bars, markets, m = market()
    rows, x, lines = fields(bars, markets, m)
    cut = rows.time.iloc[len(rows) // 2]
    spoiled = bars.copy()
    spoiled.loc[spoiled.time >= cut, ["open", "high", "low", "close", "volume"]] *= 3
    other = {k: v.where(v.index <= cut, v + 1) for k, v in markets.items()}
    late = m.bar_start_ns >= cut.value
    bad = m.copy()
    for k in m.columns.difference(["bar_start_ns", "contract_index", "volume_valid", "ofi_valid", "bbo_valid"]):
        bad[k] = m[k].astype(float).where(~late, m[k] * 7 + 3)
    rows2, x2, lines2 = fields(spoiled, other, bad)
    one, two = (rows.time <= cut).to_numpy(), (rows2.time <= cut).to_numpy()
    assert one.sum() > 100 and one.sum() == two.sum()
    pd.testing.assert_frame_equal(x[one].reset_index(drop=True), x2[two].reset_index(drop=True))
    assert np.array_equal(lines[one], lines2[two])
    assert not np.allclose(x[~one].note_5.to_numpy()[:50], x2[~two].note_5.to_numpy()[:50])


def test_fields_by_hand():
    bars, markets, m = market()
    rows, x, _ = fields(bars, markets, m)
    i = int(np.flatnonzero(rows.bar > 2)[5])
    r, f = rows.iloc[i], x.iloc[i]
    hour = bars[(bars.time >= r.begin) & (bars.time < r.time)]
    last = hour.iloc[-1]
    p0, s = hour.open.iloc[0], r.side
    assert f.move == pytest.approx(s * (last.close - p0) / 3) and f.body == pytest.approx(s * (last.close - last.open) / (last.high - last.low))
    assert f.wick == pytest.approx(((last.high - last.close) if s > 0 else (last.close - last.low)) / (last.high - last.low))
    assert f.straight == pytest.approx(abs(last.close - p0) / (hour.high.max() - hour.low.min())) and f.dip == pytest.approx(((p0 - hour.low.min()) if s > 0 else (hour.high.max() - p0)) / 3)
    same = bars[(bars.time < last.time) & (bars.time.dt.hour == last.time.hour) & (bars.time.dt.minute == last.time.minute)].volume.tail(20)
    assert f.volume_bar == pytest.approx(np.log(last.volume / same.mean()))
    note = markets["note"]
    step = note.diff()[note.index <= r.time].tail(5520)
    assert f.note_5 == pytest.approx(s * (note[r.time] - note[r.time - pd.Timedelta("5min")]) / np.sqrt((step**2).mean()), rel=1e-6)
    five = m[(m.bar_start_ns >= r.time.value - 300 * 10**9) & (m.bar_start_ns < r.time.value)]
    assert len(five) == 5 and f.delta_5m == pytest.approx(s * (five.buy.sum() - five.sell.sum()) / five.volume.sum())
    quotes = five[["bid_refill_contracts", "ask_refill_contracts", "bid_depletion_contracts", "ask_depletion_contracts"]].sum().sum()
    assert f.ofi_5m == pytest.approx(s * five.ofi_contracts.sum() / quotes) and f.imbalance_1m == pytest.approx(s * five.tw_imbalance.iloc[-1])


def test_a_minute_that_is_missing_or_mostly_unknown_empties_the_window():
    _, _, m = market(days=12)
    now = np.array([m.bar_start_ns.iloc[-200]])
    assert np.isfinite(state.Book(m).fields(now, np.ones(1)).delta_5m[0])
    assert np.isnan(state.Book(m.drop(index=len(m) - 202)).fields(now, np.ones(1)).delta_5m[0])
    bad = m.copy()
    bad.loc[len(m) - 203 : len(m) - 202, "unknown"] = bad.volume
    assert np.isnan(state.Book(bad).fields(now, np.ones(1)).delta_5m[0])
    turned = state.Book(m).fields(now, -np.ones(1))
    assert turned.ofi_5m[0] == -state.Book(m).fields(now, np.ones(1)).ofi_5m[0]


def invented(seed, strength=0.0, n=9000):
    """Triggers from 2011 to June 2026 with a sign in `note_5`. LUCK says what the answer would have been without it."""
    rng = np.random.default_rng(seed)
    time = pd.DatetimeIndex(np.sort(rng.integers(pd.Timestamp("2011-01-03").value, pd.Timestamp("2026-06-25").value, n)), tz="UTC")
    names = [k for g in study.SETS["ALL"] for k in state.GROUPS[g]]
    x = pd.DataFrame(rng.normal(0, 1, (n, len(names))), columns=names)
    luck = np.full(n, 0.22)
    y = (rng.random(n) < luck + strength * np.sign(x.note_5)).astype(float)
    week = time.tz_localize(None).normalize() - pd.to_timedelta(time.dayofweek, unit="D")
    rows = pd.DataFrame(dict(time=time, end=time + pd.Timedelta("60min"), wild=True, whole_hour=True, week=week, year=time.year, epoch=np.select([time.year <= 2021, time.year <= 2024], [0, 1], 2), hit=y, hit_rest=y, luck=luck, luck_rest=luck,
                             **{f"{k}{t}": 0.0 for k in ("back", "still", "mirror", "ended") for t in ("", "_rest")}))
    return rows, x


def test_a_planted_sign_is_found_and_no_sign_is_not(monkeypatch):
    monkeypatch.setattr(trees, "SEEDS", (1,))
    monkeypatch.setattr(trees, "MOST", 120)
    monkeypatch.setattr(study.score, "weeks", partial(study.score.weeks, draws=200))
    monkeypatch.setattr(study, "FIRST", pd.Timestamp("2021-01-01", tz="UTC"))
    monkeypatch.setattr(study, "QUARTER", pd.DateOffset(months=6))
    for strength, want in ((0.08, True), (0.0, False)):
        rows, x = invented(4, strength, 6000)
        odds = {}
        trees._SHARED.update(rows=rows[["time", "end", "wild", "hit", "hit_rest"]], x=x.to_numpy(np.float32), columns=list(x.columns))
        for begin in study.periods(study.FIRST, rows.time.max(), study.QUARTER):
            test, told, _, _ = study.one_quarter(begin)
            for k, v in told.items():
                odds.setdefault(k, np.full(len(rows), np.nan))[test] = v
        _, out = study.judge(state.State(rows, x, None, None), odds, None, np.ones(len(rows), bool))
        assert [out["ANSWER"][k] for k in "1234"] == [want] * 4 and out["PASSED"] == want and out["FILTERS"]["NOTE_AGREES"] == want
        assert not out["ANSWER"]["5"] and not out["FILTERS"]["FULL_BODY"] and not out["ANSWER"]["6"]


def test_every_quarter_learns_only_from_what_had_ended(monkeypatch):
    rows, x = invented(6, n=3000)
    seen = {}

    def grown(see, y, fold, hows):
        seen["last"] = rows.end.iloc[np.r_[fold.fit, fold.stop, fold.learn]].max()
        return np.zeros((len(hows), len(fold.test))), [1], None

    monkeypatch.setattr(trees, "grown", grown)
    trees._SHARED.update(rows=rows[["time", "end", "wild", "hit", "hit_rest"]], x=x.to_numpy(np.float32), columns=list(x.columns))
    begin = pd.Timestamp("2022-04-01", tz="UTC")
    test, *_ = study.one_quarter(begin)
    assert seen["last"] <= begin - pd.Timedelta("5D") and rows.time.iloc[test].min() >= begin and rows.time.iloc[test].max() < pd.Timestamp("2022-07-01", tz="UTC")


def test_the_limit_is_from_the_twelve_months_before():
    rows, _ = invented(7, n=3000)
    odds = np.random.default_rng(1).normal(0, 1, len(rows))
    asked = np.ones(len(rows), bool)
    pick = study.picked(odds, rows, asked)
    later = (rows.time >= "2020-05-01").to_numpy()
    spoiled = study.picked(np.where(later, odds + 9, odds), rows, asked)
    assert np.array_equal(pick[~later], spoiled[~later], equal_nan=True) and abs(np.nanmean(pick) - 1 / 3) < 0.03 and np.isnan(pick[:150]).all()
    here = ((rows.time >= "2020-05-01") & (rows.time < "2020-06-01")).to_numpy()
    was = ((rows.time >= "2019-05-01") & (rows.time < "2020-05-01")).to_numpy()
    assert np.array_equal(pick[here], (odds[here] > np.quantile(odds[was], 2 / 3)).astype(float))


def test_the_book_is_learned_month_by_month_and_found(monkeypatch):
    monkeypatch.setattr(study.Rocket, "EACH", 6)
    rng, n = np.random.default_rng(8), 1500
    time = pd.DatetimeIndex(np.sort(rng.integers(pd.Timestamp("2024-05-02").value, pd.Timestamp("2026-06-25").value, n)), tz="UTC")
    x = pd.DataFrame(rng.normal(0, 1, (n, len(state.BOOK))), columns=state.BOOK)
    lines = rng.normal(0, 1, (n, len(state.LINES), state.LONG))
    odds = np.full(n, -1.2)
    y = (rng.random(n) < 0.35 + 0.2 * np.sign(x.ofi_5m) + 0.15 * np.sign(lines[:, 2, -5:].mean(1))).astype(float)
    rows = pd.DataFrame(dict(time=time, end=time + pd.Timedelta("60min"), hit=y))
    out = study.with_book(rows, x, odds, lines, np.ones(n, bool))
    told = np.isfinite(out["BOOK"])
    assert np.array_equal(told, (time >= study.BOOK_FIRST)) and np.array_equal(told, np.isfinite(out["ROCKET"]))
    assert study.score.auc(out["BOOK"][told], y[told]) > 0.6 and study.score.auc(out["ROCKET"][told], y[told]) > 0.55
    late = (time >= "2025-06-01")
    spoiled = study.with_book(rows.assign(hit=np.where(late, 1 - y, y)), x, odds, lines, np.ones(n, bool))
    early = told & (time < "2025-06-01")
    assert all(np.allclose(out[k][early], spoiled[k][early]) for k in out)
    silent = study.with_book(rows, x * np.nan, odds, lines, np.zeros(n, bool))
    assert np.array_equal(silent["BOOK"][told], odds[told])


def test_rocket_kernels():
    lines = np.random.default_rng(2).normal(0, 1, (50, len(state.LINES), state.LONG))
    r = study.Rocket(lines)
    out = r(lines)
    assert out.shape == (50, 84 * r.EACH) and (r.weight.sum(1) == 0).all() and 0 <= out.min() and out.max() <= 1 and abs(out.mean() - 0.5) < 0.02
    i, place = 11, 7
    by_hand = sum(r.use[i, c] * (r.weight[i] * lines[3, c, place - 4 : place + 5]).sum() for c in range(len(state.LINES)))
    assert r._given(lines)[3, i, place] == pytest.approx(by_hand)
