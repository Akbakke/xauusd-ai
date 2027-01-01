"""The gotobi test on older years: the same rule as before, the same numbers from it, and demands that a planted fall meets and luck does not."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gx1.scripts import fetch_outside_m5_v1 as fetcher
from gx1.studies import fx_fixes_v1 as fx
from gx1.studies import gotobi_old_v1 as old
from tests.test_fx_fixes_v1 import NO_NEWS, push, tape

MANIFEST = Path(__file__).parents[1] / "configs/research/USDJPY_M5_20270101_001.json"


@pytest.fixture(scope="module")
def walk():
    return tape("2008-12-28", "2011-01-01", 0.01, seed=3)


@pytest.fixture(scope="module")
def days():
    return fx.weekdays("2009-01-05", "2010-12-30")


def test_manifest_is_the_one_in_the_code_and_asks_for_old_prices_only():
    raw = MANIFEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == old.MANIFEST_SHA
    m = json.loads(raw)
    start, stop = fetcher.scope(m)
    assert m["markets"] == ["USD_JPY"] and str(stop.date()) == "2015-10-01" and str(start.date()) == old.FIRST and m["data_directory"] == str(old.FOLDER)


def test_old_years_end_where_the_first_study_began():
    assert pd.Timestamp(old.LAST) + pd.Timedelta("1D") == pd.Timestamp(fx.FIRST)
    assert pd.Timestamp(old.PERIODS["2005-2009"][1]) + pd.Timedelta("1D") == pd.Timestamp(old.PERIODS["2010-2015"][0])


def test_same_rows_as_the_first_study(walk, days):
    """Same days, same moves and same ATR as the code that found it. The new five minutes are all that is added."""
    mine, _ = old.cases(walk, days)
    first, _ = fx.tokyo(walk, NO_NEWS, days)
    shared = [w for w in (*old.MOVES, "FALL_0955_1030_AFTER_RISE") if w in set(first.what)]
    assert len(shared) == 5
    for what in shared:
        a, b = (t[(t.what == what) & (t.calendar == "ORDERED")][["day", "move", "atr", "group"]].reset_index(drop=True) for t in (mine, first))
        pd.testing.assert_frame_equal(a, b)


def test_five_minutes_and_the_rest_add_up(walk, days):
    t, _ = old.cases(walk, days)
    p = t[t.calendar == "ORDERED"].pivot(index="day", columns="what", values="move")
    assert np.allclose(p.FALL_0955_1000 + p.FALL_1000_1030, p.FALL_0955_1030)


def test_bank_days_leave_out_holidays(walk, days):
    t, _ = old.cases(walk, days)
    bank = t[t.calendar == "BANK"]
    assert not bank.day.isin(pd.DatetimeIndex(old.JAPAN)).any() and pd.Timestamp("2009-11-23") in set(t[t.calendar == "ORDERED"].day)
    assert set(bank[bank.day == "2009-05-01"].group) == {"GOTOBI"}  # the 5th fell in the golden week, so the bank day before it


def test_holidays_are_weekdays_in_order_and_stop_before_the_first_study():
    d = pd.DatetimeIndex(old.JAPAN)
    assert d.is_unique and d.is_monotonic_increasing and (d.dayofweek < 5).all() and d[0] == pd.Timestamp("2005-01-03") and d[-1] < pd.Timestamp(fx.JAPAN[0])


def test_week_is_open_from_sunday_to_friday_at_17_in_new_york():
    t = pd.DatetimeIndex(["2010-01-08 21:55", "2010-01-08 22:00", "2010-01-09 12:00", "2010-01-10 21:55", "2010-01-10 22:00", "2010-07-09 20:55", "2010-07-09 21:00", "2010-07-11 20:55", "2010-07-11 21:00"], tz="UTC")
    assert list(old.open_week(pd.DataFrame(dict(time=t, n=range(9)))).n) == [0, 4, 5, 8]


def told(walk, days, pips):
    """The price falls that many pips at 09:55 on gotobi days and is back at 11:30."""
    return push(walk, days[fx.gotobi(days)], fx.TOKYO, 0.01, [("09:56", -pips), ("11:30", 0)])


def verdicts(bars, days, monkeypatch):
    monkeypatch.setattr(old, "PERIODS", {"2005-2009": ("2009-01-01", "2009-12-31"), "2010-2015": ("2010-01-01", "2010-12-31"), old.OLD: ("2009-01-01", "2010-12-31")})
    t, _ = old.cases(bars, days)
    return old.judged(t, days)


def test_planted_fall_is_found_and_luck_is_not(walk, days, monkeypatch):
    found = verdicts(told(walk, days, 4), days, monkeypatch)
    assert {v["answer"] for v in found["main"].values()} == {"HOLDS"}
    assert {v["answer"] for v in verdicts(walk, days, monkeypatch)["main"].values()} == {"NO"}
    assert found["pages"]["ORDERED|ORDINARY|FALL_0955_1030"][old.OLD]["share"] < 55


def test_rise_after_the_fix_is_not_a_fall(walk, days, monkeypatch):
    assert {v["answer"] for v in verdicts(told(walk, days, -4), days, monkeypatch)["main"].values()} == {"NO"}


def test_fall_on_every_day_is_not_about_gotobi(walk, days, monkeypatch):
    bars = push(walk, days, fx.TOKYO, 0.01, [("09:56", -4), ("11:30", 0)])
    main = verdicts(bars, days, monkeypatch)["main"]["FALL_0955_1030"]
    assert main == dict(answer="TRACE", sure=True, better_than_ordinary=False)


def page(share, days=300, p=1e-6, low=1.0, pips=2.0, share_low=55.0):
    return dict(share=share, days=days, p=p, pips=pips, pips_ci=[low, 4.0], share_ci=[share_low, 70.0])


@pytest.mark.parametrize("parts, both, more, want", [
    ((60, 60), page(60), 2, "HOLDS"), ((60, 49), page(58), 2, "NO"), ((60, 60), page(60, p=0.03), 2, "TRACE"), ((60, 60), page(60), -1, "TRACE"), ((60, 60), page(60, low=-0.1), 2, "TRACE"),
    ((60, 60), page(54, p=0.1, share_low=49.5), 2, "NO"), ((60, 60), page(60, pips=-1, low=-2), 2, "NO")])
def test_demands(parts, both, more, want):
    pages = dict(zip(old.PARTS, map(page, parts))) | {old.OLD: both}
    assert old.verdict(pages, {old.OLD: dict(share=dict(ci=[more, 20]))})["answer"] == want


def test_beside_and_dates(walk, days):
    t, _ = old.cases(told(walk, days, 4), days)
    d = old.described(t, days)["FALL_0955_1030"]
    assert d["beside"]["+1"]["share"] < 62 and d["without_five_largest"]["days"] == int(fx.gotobi(days).sum()) - 5
    assert sum(x["days"] for x in d["date"].values()) == int(fx.gotobi(days).sum()) == sum(x["days"] for x in d["year"]["GOTOBI"].values())
