"""The rule of the largest day moves: its answer, its limit, its luck and its demand. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.data import SEALED_FROM
from gx1.judge import net_move, right_way
from gx1.labels import hundred_pips as label
from gx1.models import hundred_pips as locked
from gx1.studies import large_days_v1 as study


def tape(n=6000, seed=1, freq="1h", start="2009-10-01", step=0.002, day=23, most=115, least=0.0, pull=0.0, price=100.0):
    """A walk by the hour. `pull` is how much of the last day's move goes on in every bar."""
    rng, c = np.random.default_rng(seed), np.zeros(n)
    noise = rng.normal(0, step, n)
    for i in range(1, n):
        c[i] = c[i - 1] + noise[i] + (pull * (c[i - 1] - c[i - 1 - day]) if i > day else 0)
    o = np.r_[0, c[:-1]] + rng.normal(0, step / 20, n)
    wide = np.abs(rng.normal(0, step / 2, (2, n)))
    h, l = np.maximum(o, c) + wide[0], np.minimum(o, c) - wide[1]  # noqa: E741
    time = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    bars = pd.DataFrame(dict(time=time, open=np.exp(o), high=np.exp(h), low=np.exp(l), close=np.exp(c)))
    bars[["open", "high", "low", "close"]] *= price
    return study.Tape(bars, study.hour_atr(bars), day, most, least)


def flat(rows):
    """Bars from (open, high, low, close)."""
    return tuple(np.array(v, float) for v in zip(*rows))


def run(rows, reach=2.0, most=3):
    o, h, l, _ = flat(rows)
    known = np.zeros(len(o), bool)
    known[0] = True
    return [np.asarray(v)[..., 0] for v in study.race(o, h, l, np.full(len(o), reach), known, most)]


def test_the_race_starts_at_the_next_open_and_stops_at_the_first_limit():
    side, took, low, high, tight = run([(50, 90, 10, 50), (100, 101, 99.5, 101), (101, 102, 100, 101), (101, 101, 90, 90)])
    assert (side, took, low, high) == (1, 2, 0.5, 2.0)
    assert tight.tolist() == [True, False]


def test_down_first_and_half_the_distance_against():
    side, took, low, high, tight = run([(50, 50, 50, 50), (100, 101, 99, 100), (100, 100, 98, 98), (98, 110, 98, 110)])
    assert (side, took, low, high) == (-1, 2, 2.0, 1.0)
    assert tight.tolist() == [False, False]  # it went exactly half the distance against


def test_both_in_one_bar_is_neither_unless_it_opened_beyond():
    assert run([(1, 1, 1, 1), (100, 103, 97, 100), (100, 103, 100, 103), (1, 1, 1, 1)])[:2] == [0, 1]
    assert run([(1, 1, 1, 1), (100, 101, 99, 100), (103, 103, 97, 100), (1, 1, 1, 1)])[0] == 1
    assert run([(1, 1, 1, 1), (100, 101, 99, 100), (97, 103, 97, 100), (1, 1, 1, 1)])[0] == -1


def test_neither_when_the_time_is_up():
    side, took, *_ = run([(1, 1, 1, 1), (100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100), (100, 109, 99, 100)])
    assert (side, took) == (0, 3)


def test_the_race_is_the_locked_one():
    t = tape(9000, seed=4, freq="5min", step=0.0006, day=276, most=label.MOST, price=1000.0)
    ans = label.answer(t.bars, t.atr * 3)
    o, h, l = (t.bars[k].to_numpy() for k in ("open", "high", "low"))  # noqa: E741
    side, took, low, high, tight = study.race(o, h, l, ans.reach, ans.known, label.MOST)
    assert np.array_equal(side, ans.side) and np.array_equal(took[ans.known], ans.took[ans.known])
    assert min((side == 1).sum(), (side == -1).sum()) > 1000
    assert np.allclose(low[side == 1], ans.against_up[side == 1]) and np.allclose(high[side == -1], ans.against_down[side == -1])
    assert np.array_equal(tight[0], ans.tight_up) and np.array_equal(tight[1], ans.tight_down)


def test_the_day_move_is_not_taken_over_a_hole():
    t = tape(200)
    move = study.moved(t)
    assert np.isnan(move[:23]).all() and np.isclose(move[23], np.log(t.bars.close[23] / t.bars.close[0]))
    late = t.bars.assign(time=t.bars.time.where(np.arange(200) < 100, t.bars.time + pd.Timedelta("7D")))
    holed = study.moved(t._replace(bars=late))
    assert np.isnan(holed[100:123]).all() and np.isfinite(holed[23:100]).all() and np.isfinite(holed[123:]).all()


def test_the_hour_atr_is_known_when_the_bar_closes_and_never_later():
    t = tape(500)
    cut = study.hour_atr(t.bars.iloc[:300])
    assert np.allclose(cut, t.atr[:300])
    high, low, close = (t.bars[k].to_numpy() for k in ("high", "low", "close"))
    want = high[0] - low[0]
    for i in range(1, 300):
        want = want * 13 / 14 + max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])) / 14
    assert np.isclose(cut[-1], want)


def test_the_limit_is_the_locked_one_and_only_looks_back():
    rng = np.random.default_rng(3)
    stamp = pd.date_range("2014-01-01", "2016-12-31 23:00", freq="1h")
    move, year, m = rng.normal(0, 1, len(stamp)) * (1 + stamp.month.to_numpy() / 6), stamp.year.to_numpy(), stamp.month.to_numpy()
    month = (year - 1970) * 12 + m - 1
    call = study.largest(move, month, 0.10)
    for y in (2015, 2016):
        now, before = year == y, year == y - 1
        assert np.array_equal(call[now], locked.surest(move[now], move[before], m[now], m[before], 0.10))
    first = (stamp < "2014-04-01")
    assert not call[first].any() and call[~first].any()
    later = np.where(stamp >= "2016-06-01", 50 * move, move)
    assert np.array_equal(study.largest(later, month, 0.10)[stamp < "2016-06-01"], call[stamp < "2016-06-01"])


def test_no_calls_when_one_of_the_three_months_is_missing_or_the_move_is_empty():
    month = np.repeat([1, 2, 4, 5, 6, 7], 100)
    move = np.random.default_rng(0).normal(0, 1, 600)
    call = study.largest(move, month, 0.10)
    assert not call[month < 7].any() and call[month == 7].any()
    move[550] = np.nan
    assert study.largest(move, month, 0.10)[550] == 0
    assert study.largest(move, month, 1.0)[550] == 0 and (study.largest(move, month, 1.0)[:100] == np.sign(move[:100])).all()


def test_nothing_later_changes_a_call():
    t = tape(6000)
    whole = study.measured(t, "A", shares=(0.10,))
    cut = study.measured(t._replace(bars=t.bars.iloc[:5000], atr=t.atr[:5000]), "A", shares=(0.10,))
    both = whole[whole.row < 4800].merge(cut[cut.row < 4800], on=["size", "row"], how="outer", suffixes=("", "_cut"), indicator=True)
    assert (both._merge == "both").all() and len(both) > 200
    assert (both.call == both.call_cut).all() and (both.side == both.side_cut).all() and np.allclose(both.reach, both.reach_cut)


def test_points_are_those_of_the_locked_judge():
    t = tape(16000, seed=8, start="2021-06-01")
    table = study.measured(t, "A", shares=(0.10,))
    table = table[(table["size"] == "log") & (table.year >= 2022)]
    n = len(t.bars)
    known = np.arange(n) < n - 116
    reach = 2 * t.atr
    o, h, l = (t.bars[k].to_numpy() for k in ("open", "high", "low"))  # noqa: E741
    side, took, low, high, tight = study.race(o, h, l, reach, known, 115)
    up, down = np.where(side == 1, low, np.nan), np.where(side == -1, high, np.nan)
    ans = label.Answer(side, took, reach, reach, up, down, tight[0], tight[1], known)
    call = np.zeros(n, int)
    call[table.row] = table.call
    judged = right_way.judge(np.arange(n), call, ans, right_way.calendar(t.bars.time))[right_way.NOW]
    page = study.page(table)
    assert page["calls"] == judged["calls"] > 500
    for name in ("points", "points_buys", "points_sells", "right", "wrong", "luck", "always_buying_the_same_bars"):
        assert page[name] == pytest.approx(judged[name], abs=0.0011), name
    assert page["points_ci"] == pytest.approx(judged["points_ci"], abs=2e-4)
    assert page["half_against"]["right"] == pytest.approx(judged["half_against"]["right"], abs=0.0011)
    assert page["half_against"]["luck"] == pytest.approx(judged["half_against"]["luck"], abs=0.0011)
    assert page["against_right"][0] == pytest.approx(judged["went_against"]["median_share_of_reach"], abs=0.0011)


def test_a_market_that_goes_on_gives_points_and_one_that_turns_takes_them():
    on, back, luck = (study.page(study.within(study.measured(tape(16000, seed=5, pull=p), "A"), ("2010-01", "2011-07"))) for p in (0.02, -0.02, 0.0))
    assert on["points"] > 5 and on["points_ci"][0] > 0 and min(on["points_buys"], on["points_sells"]) > 0
    assert back["points"] < -5 and back["points_ci"][1] < 0
    assert luck["points_ci"][0] < 0 < luck["points_ci"][1]


def test_gold_never_has_a_limit_under_ten_dollars():
    t = tape(3000, least=label.LEAST, price=1000.0, step=0.0005)
    got = study.measured(t, "A", shares=(0.10,))
    assert got.reach.min() == label.LEAST == 10
    free = study.measured(t._replace(least=0.0), "A", shares=(0.10,))
    assert np.allclose(free.reach, 2 * t.atr[free.row])


def calls(points, weeks=60, years=range(2010, 2027), markets=("A",), buy=None):
    """A table of calls, each with these points."""
    rng, told = np.random.default_rng(2), []
    for market in markets:
        for y in years:
            week = (y - 1970) * 52 + np.arange(weeks) % 52
            side = rng.choice((-1, 1), weeks) if buy is None else np.full(weeks, buy)
            told.append(pd.DataFrame(dict(market=market, size="log", share=0.10, year=y, week=week, month=(y - 1970) * 12, call=side, side=side, points=points, luck=50.0, reach=1.0, took=5, against=0.1, tight=True, tight_luck=0.3)))
    return pd.concat(told, ignore_index=True)


def test_yes_asks_for_the_interval_both_ways_every_year_and_enough_weeks():
    span = study.OTHERS_SPAN
    good = study.page(calls(1.0))
    assert study.yes(good, span)
    assert not study.yes(None, span)
    assert not study.yes({**good, "points_ci": (0.0, 2.0)}, span) and not study.yes({**good, "points": 0.0}, span)
    assert not study.yes({**good, "points_buys": -0.1}, span) and not study.yes({**good, "points_sells": 0.0}, span)
    assert not study.yes({**good, "buys": 0.95}, span) and not study.yes({**good, "buys": 0.05}, span)
    assert not study.yes({**good, "weeks_by_weight": 29.9}, span)
    assert not study.yes(study.page(calls(1.0, years=[y for y in range(2010, 2027) if y != 2014])), span)
    assert not study.yes(study.page(calls(1.0, buy=1)), span)


def told(others, not_metals, early, old):
    v = study.verdict(others, not_metals, early, old)
    assert v["HOLDS"] == (v["OTHERS"] and v["OLD_GOLD"])
    return v["OTHERS"], v["OLD_GOLD"], v["OLD_GOLD_ABOVE_ZERO"]


def test_the_ten_markets_are_asked_for_six_markets_other_than_metals_and_the_early_years():
    good, old = {**study.page(calls(1.0)), "markets_above_zero": 6}, study.page(calls(1.0, years=range(2006, 2016)))
    assert told(good, good, good, old) == (True, True, True)
    assert told({**good, "markets_above_zero": 5}, good, good, old) == (False, True, True)
    assert told(good, {**good, "points": 0.51}, good, old)[0] and not told(good, {**good, "points": 0.5}, good, old)[0]
    assert not told(good, None, good, old)[0]
    assert told(good, good, {**good, "points": 0.01, "points_ci": (-1.0, 1.0)}, old)[0]
    assert not told(good, good, {**good, "points": 0.0}, old)[0] and not told(good, good, None, old)[0]
    assert told(None, good, good, old) == (False, True, True) and told(good, good, good, None) == (True, False, False)


def test_both_questions_ask_for_all_of_it():
    good, old = {**study.page(calls(1.0)), "markets_above_zero": 6}, study.page(calls(1.0, years=range(2006, 2016)))
    for bad in (dict(points_ci=(-0.1, 3.0)), dict(points_buys=-0.1), dict(points_sells=-0.1), dict(buys=0.95), dict(weeks_by_weight=10.0), dict(years={})):
        assert told({**good, **bad}, good, good, old) == (False, True, True)
        assert told(good, good, good, {**old, **bad}) == (True, False, True)
    assert told(good, good, good, {**old, "points": -0.1}) == (True, False, False)


def test_the_markets_above_zero_are_counted():
    page = study.page(pd.concat([calls(v, markets=(m,)) for m, v in (("A", 1.0), ("B", 5.0), ("C", -0.5))]))
    assert page["markets_above_zero"] == 2


def test_blocks_are_shared_by_all_markets():
    one = calls(1.0)
    one["points"] = np.random.default_rng(1).normal(0.5, 10, len(one)) + (one.week % 7 - 3) * 5
    ten = pd.concat([one.assign(market=str(i)) for i in range(10)], ignore_index=True)
    assert study.page(ten)["points_ci"] == study.page(one)["points_ci"]  # ten copies of one market are not ten times the evidence


def every_month():
    names, months = ("GOLD_M5", study.GOLD, *study.OTHERS), np.arange(study.number("2006-01"), study.number("2026-06") + 1)
    return pd.concat([pd.DataFrame(dict(market=m, size=s, share=q, month=months)) for m in names for s in ("log", "atr") for q in (0.05, 0.10, 0.20, 1.0)], ignore_index=True)


def test_what_is_told_beside_comes_from_the_prices_it_names(monkeypatch):
    monkeypatch.setattr(study, "page", lambda t: (set(t.market), set(t["size"]), set(t.share), t.month.min(), t.month.max()))
    monkeypatch.setattr(study, "verdict", lambda **kw: kw)
    beside, first, last = study.judged(every_month())["beside"], study.number("2016-01"), study.number("2021-12")
    assert beside["gold M5, 2016-2021"] == ({"GOLD_M5"}, {"log"}, {0.10}, first, last) and beside["gold on hours, 2016-2021"] == ({"XAU_USD"}, {"log"}, {0.10}, first, last)
    assert beside["old gold, largest 5 percent"] == ({"GOLD_M5"}, {"log"}, {0.05}, study.number("2006-07"), study.number("2015-12"))
    assert beside["ten markets, size in H1 ATR"] == (set(study.OTHERS), {"atr"}, {0.10}, study.number("2010-01"), study.number("2026-06"))


def test_the_questions_are_asked_of_the_right_prices(monkeypatch):
    for name in ("page", "verdict"):
        monkeypatch.setattr(study, name, (lambda t: t) if name == "page" else (lambda **kw: kw))
    asked = study.judged(every_month())["deciding"]
    span = lambda t: (str(pd.Period(ordinal=t.month.min(), freq="M")), str(pd.Period(ordinal=t.month.max(), freq="M")))  # noqa: E731
    assert set(asked["others"].market) == set(study.OTHERS) and len(study.OTHERS) == 10 and span(asked["others"]) == ("2010-01", "2026-06")
    assert set(asked["not_metals"].market) == {"WTICO_USD", "BCO_USD", "SPX500_USD", "USB10Y_USD", "EUR_USD", "USD_JPY"} and span(asked["not_metals"]) == ("2010-01", "2026-06")
    assert set(asked["others_early"].market) == set(study.OTHERS) and span(asked["others_early"]) == ("2010-01", "2015-12")
    assert set(asked["old_gold"].market) == {"GOLD_M5"} and span(asked["old_gold"]) == ("2006-07", "2015-12")
    assert all(set(t.share) == {0.10} and set(t["size"]) == {"log"} for t in asked.values())


def test_the_panel_is_read_without_dead_weekends_and_never_from_the_seal(monkeypatch):
    time = pd.date_range("2026-06-01", periods=24 * 20, freq="1h", tz="UTC")
    bars = pd.DataFrame(dict(time=time, open=1.0, high=1.1, low=0.9, close=1.0))
    monkeypatch.setattr(study.panel, "load", lambda name: (bars, "sha"))
    got = study.hourly("EUR_USD")
    local = got.bars.time.dt.tz_convert("America/New_York")
    assert not (local.dt.dayofweek == 5).any() and len(got.bars) < len(bars) and (got.day, got.most, got.least) == (23, 115, 0.0)
    assert study.hourly("XAU_USD").least == 10
    monkeypatch.setattr(study.panel, "load", lambda name: (bars.assign(time=bars.time + (SEALED_FROM - bars.time.iloc[-1])), "sha"))
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        study.hourly("EUR_USD")


def test_the_last_bar_of_the_race_counts():
    still = (100, 101, 99, 100)
    assert run([(1, 1, 1, 1), still, still, (100, 103, 99, 103)])[:2] == [1, 3]


def test_a_long_weekend_is_not_a_hole():
    t = tape(200)
    late = t.bars.assign(time=t.bars.time.where(np.arange(200) < 100, t.bars.time + pd.Timedelta("73h")))
    assert np.isfinite(study.moved(t._replace(bars=late))[23:]).all()


def test_empty_moves_do_not_lower_the_limit():
    month, move = np.repeat([1, 2, 3, 4], 100), np.random.default_rng(0).normal(0, 1, 400)
    holed = np.where(np.arange(400) < 50, np.nan, move)
    assert np.array_equal(study.largest(holed, month, 0.10)[300:], study.largest(move[50:], month[50:], 0.10)[250:])


def test_the_table_holds_the_calls_of_the_rule_with_their_months():
    t = tape(9000, start="2009-03-01")
    table, stamp = study.measured(t, "B", shares=(0.10,)), pd.DatetimeIndex(t.bars.time)
    month, move = np.array([study.number(m) for m in stamp.strftime("%Y-%m")]), study.moved(t)
    for size, m in (("log", move), ("atr", move * t.bars.close.to_numpy() / t.atr)):
        got, want = table[table["size"] == size], study.largest(m, month, 0.10)
        on = np.flatnonzero(want[:9000 - 116])
        assert np.array_equal(got.row, on) and np.array_equal(got.call, want[on]) and np.array_equal(got.month, month[on]) and set(got.market) == {"B"}
        page = study.page(got)
        assert {y: v["calls"] for y, v in page["years"].items()} == dict(zip(*(v.tolist() for v in np.unique(stamp.year[on], return_counts=True))))
        assert page["weeks_by_weight"] == round(net_move.weight(right_way.calendar(stamp).week[on]), 1)


def test_neither_is_a_half_in_the_answer_and_in_the_luck():
    t = tape(6000, least=2.5)
    table = study.measured(t, "A", shares=(0.10,))
    at, known = right_way.calendar(t.bars.time), np.arange(6000) < 6000 - 116
    side = study.race(*(t.bars[k].to_numpy() for k in ("open", "high", "low")), np.maximum(2.5, 2 * t.atr), known, 115)[0]
    usual = right_way.coming(side[known].astype(float), at.day[known])[table.row]
    assert (side[known] == 0).mean() > 0.05 and np.allclose(table.points, 50 * table.call * (side[table.row] - usual)) and np.allclose(table.luck, 50 + 50 * table.call * usual)


def test_gold_is_the_five_minute_tape_with_the_atr_of_the_hour(monkeypatch):
    bars = tape(3000, freq="5min", price=1000.0).bars
    monkeypatch.setattr(study.data, "load", lambda end, first: bars if end == SEALED_FROM else None)
    got = study.gold()
    assert (got.day, got.most, got.least) == (276, 1380, 10) and np.array_equal(got.atr, study.data.atr(bars), equal_nan=True)


def test_the_run_measures_every_tape_under_its_own_name(monkeypatch, tmp_path):
    asked = {}
    monkeypatch.setattr(study, "gold", lambda: "m5")
    monkeypatch.setattr(study, "hourly", lambda name: name)
    monkeypatch.setattr(study, "measured", lambda tape, name: pd.DataFrame(dict(market=[name], tape=[tape])))
    monkeypatch.setattr(study, "judged", lambda table: asked.update(zip(table.market, table.tape)) or dict(verdict={}, deciding={}, beside={}))
    monkeypatch.setattr(study.checked, "code", lambda: {})
    monkeypatch.setattr("sys.argv", ["study", "--out", str(tmp_path / "new")])
    study.main()
    assert asked == {"GOLD_M5": "m5", **{name: name for name in ("XAU_USD", *study.OTHERS)}} and (tmp_path / "new/RESULT.json").exists()
