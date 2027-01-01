"""The fixes in Tokyo and London: local clocks, which days count, what was known, and that a planted pattern is found and luck is not."""

import numpy as np
import pandas as pd
import pytest

from gx1.data import SEALED_FROM
from gx1.studies import fx_fixes_v1 as fx

NO_NEWS = pd.DatetimeIndex([], tz="UTC")
days_of = lambda *d: pd.DatetimeIndex(d)  # noqa: E731


def tape(first, last, pip, seed=0, step=1.0):
    """A walk without direction, in pips, on a whole M5 grid without weekends."""
    t = pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left")
    t = t[t.dayofweek < 5]
    rng = np.random.default_rng(seed)
    o = 15000 + np.cumsum(rng.normal(0, step, len(t)))
    c = np.r_[o[1:], o[-1]]
    d = pd.DataFrame(dict(time=t, open=o, high=np.maximum(o, c) + 1, low=np.minimum(o, c) - 1, close=c, volume=1))
    for k in ("open", "high", "low", "close"):
        d[k] *= pip
    return d.assign(bid_open=d.open - 0.5 * pip, ask_open=d.open + 0.5 * pip)


def push(bars, days, zone, pip, points):
    """Bend the path of some days: `points` are (local clock, pips added from there on), and the last one must be 0."""
    add, clock = np.zeros(len(bars)), bars.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    for (a, x), (b, _) in zip(points, points[1:]):
        for day, end in zip(fx.utc(days, a, zone).asi8, fx.utc(days, b, zone).asi8):
            add[(clock >= day) & (clock < end)] += x * pip
    out = bars.copy()
    for k in ("open", "bid_open", "ask_open"):
        out[k] += add
    out["close"] = np.r_[out.open.to_numpy()[1:], out.close.iloc[-1]]
    out["high"], out["low"] = np.maximum(out.open, out.close) + pip, np.minimum(out.open, out.close) - pip
    return out


@pytest.mark.parametrize("month, want", [("2025-10", "03 10 15 20 24 31"), ("2024-02", "05 09 15 20 23 29"), ("2026-02", "05 10 13 20 25 27"), ("2022-12", "05 09 15 20 23 30")])
def test_gotobi_days_by_hand(month, want):
    days = fx.weekdays(f"{month}-01", pd.Period(month).end_time.date())
    assert " ".join(days[fx.gotobi(days)].strftime("%d")) == want


def test_gotobi_days_move_past_bank_holidays():
    days = fx.weekdays("2024-12-01", "2025-05-30")
    found = set(days[fx.gotobi(days, fx.JAPAN)].strftime("%Y-%m-%d"))
    assert {"2024-12-30", "2025-05-02"} <= found and not found & set(fx.JAPAN)
    assert "2025-05-05" in set(days[fx.gotobi(days)].strftime("%Y-%m-%d"))  # as ordered only weekends move


@pytest.mark.parametrize("month, want", [("2024-03", "2024-03-28"), ("2021-05", "2021-05-28"), ("2020-08", "2020-08-28"), ("2026-06", "2026-06-30"), ("2025-11", "2025-11-28")])
def test_last_bank_day_in_london(month, want):
    days = fx.weekdays(f"{month}-01", pd.Period(month).end_time.date())
    assert list(days[fx.month_end(days, fx.ENGLAND)].strftime("%Y-%m-%d")) == [want]


def test_a_month_that_is_cut_off_has_no_last_day():
    days = fx.weekdays("2024-03-01", "2024-03-20")
    assert not fx.month_end(days, fx.ENGLAND).any()


def test_holidays_are_weekdays_in_order():
    for shut in (fx.JAPAN, fx.ENGLAND):
        d = pd.DatetimeIndex(shut)
        assert d.is_unique and d.is_monotonic_increasing and (d.dayofweek < 5).all()


@pytest.mark.parametrize("day, clock, zone, want", [
    ("2025-01-15", "09:55", fx.TOKYO, "00:55"), ("2025-07-15", "09:55", fx.TOKYO, "00:55"), ("2025-01-15", "16:00", fx.LONDON, "16:00"), ("2025-07-15", "16:00", fx.LONDON, "15:00"),
    ("2025-03-12", "16:00", fx.LONDON, "16:00"), ("2025-10-29", "16:00", fx.LONDON, "16:00"), ("2025-10-24", "16:00", fx.LONDON, "15:00")])
def test_local_clocks(day, clock, zone, want):
    assert fx.utc(days_of(day), clock, zone)[0].strftime("%H:%M") == want


def test_new_york_hours_of_the_fixes():
    ny = lambda day, clock, zone: fx.utc(days_of(day), clock, zone)[0].tz_convert("America/New_York").strftime("%H:%M")  # noqa: E731
    assert [ny("2025-01-15", "09:55", fx.TOKYO), ny("2025-07-15", "09:55", fx.TOKYO)] == ["19:55", "20:55"]
    assert [ny(d, "16:00", fx.LONDON) for d in ("2025-01-15", "2025-07-15", "2025-03-12", "2025-10-29")] == ["11:00", "11:00", "12:00", "12:00"]


def test_price_is_the_opening_of_that_bar_or_nothing():
    bars = tape("2025-01-06", "2025-01-11", 0.01)
    at = pd.Timestamp("2025-01-08 00:55", tz="UTC")
    days = days_of("2025-01-07", "2025-01-08")
    price, spread = fx.Tape(bars, fx.TOKYO, 0.01).at(days, "09:55")
    assert price[1] == pytest.approx(bars.open[bars.time == at].iloc[0] / 0.01) and spread[1] == pytest.approx(1)
    price, _ = fx.Tape(bars[bars.time != at].reset_index(drop=True), fx.TOKYO, 0.01).at(days, "09:55")
    assert np.isfinite(price[0]) and np.isnan(price[1])


def test_atr_is_known_at_that_minute():
    bars, day = tape("2025-01-06", "2025-01-18", 0.0001), days_of("2025-01-15")
    usual = lambda b: fx.Tape(b, fx.LONDON, 0.0001).usual(day, "15:30")[0]  # noqa: E731
    now = usual(bars)
    later, before = bars.copy(), bars.copy()
    later.loc[later.time >= "2025-01-15 15:00+00:00", "high"] += 0.01  # the hour that is still open
    before.loc[before.time == "2025-01-15 14:55+00:00", "high"] += 0.01
    assert now > 0 and usual(later) == now and usual(before) > now


def test_atr_is_the_project_atr():
    bars = tape("2025-01-06", "2025-01-18", 0.0001)
    want = fx.model.h1_atr(bars)[(bars.time == "2025-01-15 15:25+00:00").to_numpy()][0] / 0.0001
    assert fx.Tape(bars, fx.LONDON, 0.0001).usual(days_of("2025-01-15"), "15:30")[0] == pytest.approx(want)


@pytest.mark.parametrize("clock, hit", [("14:59", False), ("15:00", True), ("15:45", True), ("16:30", True), ("16:31", False)])
def test_news_in_the_window(clock, hit):
    day = days_of("2025-07-15", "2025-07-16")
    assert list(fx.news(day, "15:00", "16:30", fx.LONDON, fx.utc(days_of("2025-07-16"), clock, fx.LONDON))) == [False, hit]


def test_days_with_news_are_left_out():
    bars, days = tape("2025-01-01", "2025-04-01", 0.01), fx.weekdays("2025-01-06", "2025-03-28")
    told, facts = fx.tokyo(bars, fx.utc(days_of("2025-02-05", "2025-02-06"), "11:00", fx.TOKYO), days)
    assert facts["news_days"] == 2 and not told.day.isin(days_of("2025-02-05", "2025-02-06")).any() and told.day.isin(days_of("2025-02-07")).any()
    bars = tape("2025-01-01", "2025-04-01", 0.0001)
    told, facts = fx.london(bars, fx.utc(days_of("2025-02-05"), "16:10", fx.LONDON), "EUR_USD", days)
    assert facts["news_days"] == 1 and not told[told.hour == 16].day.isin(days_of("2025-02-05")).any() and told[told.hour == 12].day.isin(days_of("2025-02-05")).any()


@pytest.fixture(scope="module")
def walks():
    return tape("2021-12-01", "2026-07-01", 0.01, 1), tape("2021-12-01", "2026-07-01", 0.0001, 2)


def test_planted_rise_on_gotobi_days_is_found_and_only_there(walks):
    days = fx.weekdays("2022-01-03")
    bars = push(walks[0], days[fx.gotobi(days)], fx.TOKYO, 0.01, [("09:00", 4), ("09:55", 10), ("10:00", 0)])
    told, _ = fx.tokyo(bars, NO_NEWS, days)
    got = fx.judged(pd.concat([told, *(fx.london(walks[1], NO_NEWS, m, days)[0] for m in ("EUR_USD", "GBP_USD"))], ignore_index=True))
    for what in ("RISE_0830_0955", "FALL_0955_1030", "FALL_0955_1030_AFTER_RISE"):
        v = got["main"][f"USD_JPY|ORDERED|GOTOBI|{what}"]
        assert v["answer"] == "SURE" and v["better_than_other"] and v["surely_over_pips"] == [1, 2], what
    one = got["pages"]["USD_JPY|ORDERED|GOTOBI|RISE_0830_0955"][fx.BOTH]
    assert one["pips"] == pytest.approx(10, abs=1.5) and one["pips_ci"][0] < 10 < one["pips_ci"][1]
    assert got["pages"]["USD_JPY|ORDERED|ORDINARY|RISE_0830_0955"][fx.BOTH]["share_ci"][0] < 50
    assert all(v["answer"] != "SURE" for k, v in got["main"].items() if "USD_JPY" not in k)
    after = told[(told.calendar == "ORDERED") & (told.what == "FALL_0955_1030_AFTER_RISE")]
    rose = told[(told.calendar == "ORDERED") & (told.what == "RISE_0830_0955") & (told.move > 0)]
    assert set(after.day) == set(rose.day)


def test_planted_turn_after_the_fix_is_found_in_london_only(walks):
    days = fx.weekdays("2022-01-03")
    open_ = days[~days.isin(days_of(*fx.ENGLAND))]
    up = np.random.default_rng(3).random(len(open_)) < 0.5
    bars = push(push(walks[1], open_[up], fx.LONDON, 0.0001, [("16:00", 12), ("16:05", 4), ("16:20", 0)]), open_[~up], fx.LONDON, 0.0001, [("16:00", -12), ("16:05", -4), ("16:20", 0)])
    told, _ = fx.london(bars, NO_NEWS, "EUR_USD", days)
    get = lambda g, w: told[(told.group == g) & (told.what == w)]  # noqa: E731
    for g in ("ORDINARY", "MONTH_END"):
        assert fx.page(get(g, "TURN_1600_1630_BIG"))["share"] > 85
    assert set(told[told.group == "OTHER_HOURS"].hour) == set(fx.HOURS) and abs(fx.page(get("OTHER_HOURS", "TURN_1600_1630_BIG"))["share"] - 50) < 3
    assert fx.apart(get("ORDINARY", "TURN_1600_1630_BIG"), get("OTHER_HOURS", "TURN_1600_1630_BIG"))["share"]["ci"][0] > 25
    ends = set(get("MONTH_END", "TURN_1600_1630_ANY").day)
    assert len(ends) == 54 and not ends & set(get("ORDINARY", "TURN_1600_1630_ANY").day) and not ends & set(told[told.group == "OTHER_HOURS"].day)
    day, tp = get("ORDINARY", "TURN_1600_1630_BIG").iloc[7], fx.Tape(bars, fx.LONDON, 0.0001)
    a, b, c = (tp.at(days_of(day.day), k)[0][0] for k in ("15:30", "16:00", "16:30"))
    assert abs(b - a) >= 0.3 * day.atr and day.move == pytest.approx(np.sign(b - a) * (b - c))
    small = set(get("ORDINARY", "TURN_1600_1630_ANY").day) - set(get("ORDINARY", "TURN_1600_1630_BIG").day)
    assert all(abs(np.subtract(*(tp.at(days_of(d), k)[0][0] for k in ("16:00", "15:30")))) < 0.3 * tp.usual(days_of(d), "15:30")[0] for d in sorted(small)[:20])


def test_last_half_hour_with_the_day(walks):
    days = fx.weekdays("2022-01-03")
    told, _ = fx.london(walks[1], NO_NEWS, "EUR_USD", days)
    tp = fx.Tape(walks[1], fx.LONDON, 0.0001)
    row = told[told.what == "WITH_DAY_FROM_0800"].iloc[11]
    a, b, c = (tp.at(days_of(row.day), k)[0][0] for k in ("08:00", "15:30", "16:00"))
    assert row.move == pytest.approx(np.sign(b - a) * (c - b)) and row.x == pytest.approx((b - a) / row.atr) and row.y == pytest.approx((c - b) / row.atr)
    row = told[(told.what == "WITH_MOVE_SINCE_LAST_FIX") & (told.day == "2025-04-22")].iloc[0]  # Easter: the fix before was on Thursday
    a, b, c = (tp.at(days_of(d), k)[0][0] for d, k in (("2025-04-17", "16:00"), ("2025-04-22", "15:30"), ("2025-04-22", "16:00")))
    assert row.move == pytest.approx(np.sign(b - a) * (c - b))
    p = fx.page(told[(told.what == "WITH_DAY_FROM_0800") & (told.group == "ORDINARY")])
    assert p["rank_ci"][0] < p["rank"] < p["rank_ci"][1] and abs(p["rank"]) < 0.1


def test_page_by_hand():
    t = pd.DataFrame(dict(day=pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-13", "2025-01-20"]), move=[4.0, -2.0, 1.0, 0.0], atr=[20.0, 20.0, 10.0, 10.0]))
    p = fx.page(t)
    assert (p["days"], p["same_price"], p["right"], p["share"]) == (4, 1, 2, 66.7)
    assert (p["pips"], p["pips_median"], p["atr"], p["atr_median"]) == (0.75, 0.5, 5.0, 5.0)
    assert fx.page(t[:0]) is None and fx.apart(t, t[:0]) is None
    assert fx.apart(t, t)["pips"] == dict(value=0.0, ci=[0.0, 0.0])


def test_wilson_and_weeks():
    assert fx.wilson(50, 100) == [40.4, 59.6] and fx.wilson(0, 10)[0] == 0
    assert list(np.diff(fx.week(pd.to_datetime(["2025-01-05", "2025-01-06", "2025-01-12", "2025-01-13"])))) == [1, 0, 1]


def pages(**change):
    p = dict(days=200, share=60.0, share_ci=[53, 67], p=0.0001, pips=2.0, pips_ci=[1.1, 3])
    return {k: p | change.get(k.replace("-", "_"), {}) for k in fx.PERIODS}


def test_verdict():
    against = {fx.BOTH: dict(share=dict(value=5, ci=[1, 9]))}
    assert fx.verdict(pages(), against) == dict(answer="SURE", thin=[], better_than_other=True, same_way_before=True, surely_over_pips=[1])
    say = lambda key, **c: fx.verdict({k: v | (c if k == key else {}) for k, v in pages().items()}, against)["answer"]  # noqa: E731
    assert say(fx.BOTH, p=0.03) == "TRACE" and say(fx.BOTH, pips_ci=[-0.1, 3]) == "TRACE" and say("2025-2026H1", days=20) == "TRACE"
    assert say(fx.BOTH, share_ci=[49.9, 60], p=0.06) == "NO" and say("2022-2024", share=49.9) == "NO" and say(fx.BOTH, pips=-0.1, pips_ci=[-1, 1]) == "NO"
    assert say(fx.BOTH, days=29) == "TOO_FEW" and say("2015-2021", share=40) == "SURE"


def test_rehearsal_does_not_tell_how_often_it_rose(monkeypatch, capsys, walks):
    days = fx.weekdays("2022-01-03", "2022-06-30")
    monkeypatch.setattr(fx, "everything", lambda: (fx.tokyo(walks[0], NO_NEWS, days)[0], {}))
    monkeypatch.setattr("sys.argv", ["x", "--rehearse"])
    fx.main()
    out = capsys.readouterr().out
    assert "RISE_0830_0955" in out and "AFTER_RISE" not in out


def test_nothing_after_the_seal_can_be_read():
    assert pd.Timestamp(fx.LAST, tz="UTC") < SEALED_FROM and max(b for _, b in fx.PERIODS.values()) == fx.LAST == "2026-06-30"
    assert fx.utc(days_of(fx.LAST), "19:30", fx.LONDON)[0] < SEALED_FROM
