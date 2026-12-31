"""The answer follows the price bar by bar, the judge gives nothing for a rising year, and nothing about a year decides a forecast for it."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from gx1.features import connected
from gx1.gbdt import data, evaluate
from gx1.judge import net_move, right_way
from gx1.labels import hundred_pips as label
from gx1.models import hundred_pips as hp


def bars_of(prices, start="2022-01-03"):
    """One flat M5 bar per price, or (open, high, low, close)."""
    rows = np.array([p if isinstance(p, tuple) else (p,) * 4 for p in prices], float)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"]).assign(time=pd.date_range(start, periods=len(rows), freq="5min", tz="UTC"))


def path(first, tail=label.MOST + 5):
    """The bars in `first`, then a price that stands still long enough for every answer in front to be known."""
    last = first[-1][3] if isinstance(first[-1], tuple) else first[-1]
    return bars_of([*first, *[last] * tail])


def slow_answer(bars, atr, t):
    """The same rule written plainly, for one bar."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))  # noqa: E741
    a, r = o[t + 1], max(10.0, 2 * atr[t])
    side, took = 0, label.MOST
    for k in range(t + 1, t + 1 + label.MOST):
        up, down = h[k] >= a + r, l[k] <= a - r
        if up or down:
            took = k - t
            side = (1 if o[k] >= a + r else -1 if o[k] <= a - r else 0) if up and down else (1 if up else -1)
            break
    pulls = []
    for length in (48, 144):
        got = None
        for k in range(t + 1, t + 1 + length):
            up, down = h[k] >= a + 2 * atr[t], l[k] <= a - 2 * atr[t]
            if up or down:
                got = (2 if o[k] >= a + 2 * atr[t] else -2 if o[k] <= a - 2 * atr[t] else 0) if up and down else (2 if up else -2)
                break
        pulls.append((c[t + length] - a) / atr[t] if got is None else got)
    span = slice(t + 1, t + took + 1)
    against = (max(0, a - l[span].min()) if side == 1 else np.nan, max(0, h[span].max() - a) if side == -1 else np.nan)
    tight = []
    for way in (1, -1):
        won = False
        for k in range(t + 1, t + 1 + label.MOST):
            good, bad = (h[k] >= a + r, l[k] <= a - r / 2) if way == 1 else (l[k] <= a - r, h[k] >= a + r / 2)
            if good or bad:
                won = good and not bad
                break
        tight.append(won)
    return side, took, np.mean(pulls), against, tight


def test_the_start_is_the_next_open_and_the_distance_at_least_100_pips():
    bars = path([100, 200, 209.9, 210, 215])
    got = label.answer(bars, np.full(len(bars), 1.0))
    assert got.reach[0] == 10 and got.side[0] == 1 and got.took[0] == 3  # from 200, not from 100
    wild = label.answer(bars, np.full(len(bars), 7.0))
    assert wild.reach[0] == 14 and wild.side[0] == 1 and wild.took[0] == 4
    plain = label.answer(bars, np.full(len(bars), 7.0), atrs=0.0)
    assert plain.reach[0] == 10 and plain.took[0] == 3


def test_one_bar_with_both_limits_and_a_price_that_goes_nowhere():
    still = path([100, 100, 101])
    assert label.answer(still, np.full(len(still), 1.0)).side[0] == 0 and label.answer(still, np.full(len(still), 1.0)).took[0] == label.MOST
    both = path([100, 100, (100, 111, 89, 100)])
    got = label.answer(both, np.full(len(both), 1.0))
    assert got.side[0] == 0 and got.took[0] == 2 and np.isnan(got.against_up[0]) and np.isnan(got.against_down[0]) and not got.tight_up[0] and not got.tight_down[0]
    gap = path([100, 100, (112, 113, 89, 100)])
    assert label.answer(gap, np.full(len(gap), 1.0)).side[0] == 1


def test_how_far_it_went_against_the_call():
    bars = path([100, 100, 96, 94, 103, 111])
    got = label.answer(bars, np.full(len(bars), 1.0))
    assert got.side[0] == 1 and got.against_up[0] == 6 and np.isnan(got.against_down[0]) and not got.tight_up[0]  # six dollars down is more than half of ten
    bars = path([100, 100, 104, 88])
    got = label.answer(bars, np.full(len(bars), 1.0))
    assert got.side[0] == -1 and got.against_down[0] == 4 and got.tight_down[0] and not got.tight_up[0]


def test_the_pull_stops_where_the_move_was_made():
    bars = path([100, 100, 103, *[95.0] * 160])  # three ATR up, then down for good
    got = label.answer(bars, np.full(len(bars), 1.0))
    assert got.pull[0] == 2.0
    bars = path([100, 100, *[101.0] * 60, *[99.5] * 100])
    assert label.answer(bars, np.full(len(bars), 1.0)).pull[0] == pytest.approx((1.0 - 0.5) / 2)


def test_every_answer_is_the_plain_rule():
    rng = np.random.default_rng(3)
    c = 2000 + np.cumsum(rng.normal(0, 0.9, 6000))
    o = np.r_[c[0], c[:-1]] + rng.normal(0, 0.3, 6000) * (rng.random(6000) < 0.05) * 20
    wide = np.abs(rng.normal(0, 1.2, (2, 6000))) * np.where(rng.random(6000) < 0.01, 12, 1)
    bars = bars_of(list(zip(o, np.maximum(o, c) + wide[0], np.minimum(o, c) - wide[1], c)))
    atr = 4 + 2 * np.sin(np.arange(6000) / 300)
    got = label.answer(bars, atr)
    assert got.known.sum() == 6000 - label.MOST - 1 and got.known[: -label.MOST - 1].all()
    for t in np.r_[np.arange(0, 4600, 23), 4618]:
        side, took, pull, against, tight = slow_answer(bars, atr, t)
        assert (got.side[t], got.took[t], bool(got.tight_up[t]), bool(got.tight_down[t])) == (side, took, *tight)
        assert got.pull[t] == pytest.approx(pull) and (got.against_up[t], got.against_down[t]) == pytest.approx(against, nan_ok=True)


def test_upside_down_gives_the_opposite_answer():
    rng = np.random.default_rng(4)
    c = 2000 + np.cumsum(rng.normal(0, 0.9, 4000))
    o, h, l = np.r_[c[0], c[:-1]], c + 1.5, c - 1.5  # noqa: E741
    h, l = np.maximum(h, o), np.minimum(l, o)  # noqa: E741
    one = label.answer(bars_of(list(zip(o, h, l, c))), np.full(4000, 4.0))
    two = label.answer(bars_of(list(zip(4000 - o, 4000 - l, 4000 - h, 4000 - c))), np.full(4000, 4.0))
    assert np.array_equal(one.side, -two.side) and np.allclose(one.pull, -two.pull, equal_nan=True) and np.allclose(one.against_up, two.against_down, equal_nan=True) and np.array_equal(one.tight_up, two.tight_down)


# The judge


def made_up(side, start="2016-01-01", every="6h"):
    """An answer for every sixth hour from 2016 to June 2026."""
    time = pd.date_range(start, "2026-06-30 23:55", freq=every, tz="UTC")
    n = len(time)
    side = np.asarray(side(n), np.int8) if callable(side) else side
    f = np.full(n, 10.0)
    return label.Answer(side, np.full(n, 50, np.int32), f, side.astype(float), np.where(side > 0, 3.0, np.nan), np.where(side < 0, 4.0, np.nan), side > 0, side < 0, np.ones(n, bool)), net_move.when(time)


def months_ahead(value, day):
    """What luck gives, written plainly: the mean over the bars from each bar on, for 365 days or to the end."""
    return np.array([value[i:][day[i:] <= day[i] + 365].mean() for i in range(len(day))])


def test_calling_against_the_past_gets_nothing_when_the_past_tells_nothing():
    """Each week goes one way by lot. A rule that calls against the last nine weeks looks good when luck is the mean of the calendar year."""
    time = pd.date_range("2016-01-04", "2026-06-30", freq="W-MON", tz="UTC")
    at, free, old = net_move.when(time), [], []
    for seed in range(3000):
        side = np.random.default_rng(seed).choice((-1.0, 1.0), len(time))
        past = np.convolve(side, np.ones(10))[: len(side)] - side
        call = np.where(np.abs(past) > 2, -np.sign(past), 0)
        free.append(right_way.points(call, side, right_way.coming(side, at.day))[call != 0].mean())
        old.append(right_way.points(call, side, net_move.drift(side, at.year))[call != 0].mean())
    assert np.mean(old) > 2 and abs(np.mean(free)) < 0.3


def test_always_buying_in_a_rising_market_gets_nothing():
    ans, at = made_up(lambda n: np.where(np.random.default_rng(1).random(n) < 0.6, 1, -1))
    page = right_way.judge(np.arange(len(at.day)), np.ones(len(at.day), int), ans, at)["2022-2026H1"]
    assert abs(page["points"]) < 0.7 and page["right"] == pytest.approx(page["luck"], abs=0.7) and page["right"] > 57
    assert not right_way.verdict(right_way.judge(np.arange(len(at.day)), np.ones(len(at.day), int), ans, at))["POINTS_THE_WAY"]


def test_a_model_that_knows_a_little_passes_and_one_that_knows_nothing_does_not():
    ans, at = made_up(lambda n: np.where(np.random.default_rng(1).random(n) < 0.55, 1, -1))
    n, rng = len(at.day), np.random.default_rng(2)
    knows = np.where(rng.random(n) < 0.58, ans.side, -ans.side)
    pages = right_way.judge(np.arange(n), knows, ans, at)
    assert right_way.verdict(pages) == dict(POINTS_THE_WAY=True, HELD_BEFORE_2022=True) and 6 < pages["2022-2026H1"]["points"] < 10
    assert not right_way.verdict(right_way.judge(np.arange(n), rng.choice((-1, 1), n), ans, at))["POINTS_THE_WAY"]


def test_one_way_only_is_not_direction():
    """Good at when to buy, but its sells are no better than luck."""
    ans, at = made_up(lambda n: np.random.default_rng(1).choice((-1, 1), n))
    n, rng = len(at.day), np.random.default_rng(3)
    call = np.where(rng.random(n) < 0.62, (ans.side > 0).astype(int), 0)
    call[rng.random(n) < 0.02] = -1
    pages = right_way.judge(np.arange(n), call, ans, at)
    assert pages["2022-2026H1"]["points_ci"][0] > 0 and pages["2022-2026H1"]["buys"] > 0.9 and not right_way.verdict(pages)["POINTS_THE_WAY"]


def test_neither_counts_half_and_the_numbers_are_the_plain_ones():
    side = np.array([1, 1, -1, 0] * 2000, np.int8)
    ans, at = made_up(side, start="2021-01-10")
    n = len(at.day)
    side = side[:n]
    ans = label.Answer(*(getattr(ans, k)[:n] for k in label.Answer.__dataclass_fields__))
    call = np.where(np.arange(n) % 3 == 0, 1, np.where(np.arange(n) % 3 == 1, -1, 0))
    page = right_way.judge(np.arange(n), call, ans, at)["2022-2026H1"]
    on = (at.year >= 2022) & (call != 0)
    assert page["points"] == pytest.approx((50 * call[on] * (side[on] - months_ahead(side, at.day)[on])).mean(), abs=1e-3)
    assert page["right"] + page["wrong"] + page["neither"] == pytest.approx(100, abs=0.01)
    assert page["points"] == pytest.approx(page["right"] + page["neither"] / 2 - page["luck"], abs=0.01)
    assert page["went_against"]["median_pips"] in (30.0, 40.0)


def test_a_hole_or_a_bar_told_twice():
    ans, at = made_up(lambda n: np.random.default_rng(1).choice((-1, 1), n))
    n = len(at.day)
    knows = ans.side.astype(int)
    assert right_way.verdict(right_way.judge(np.arange(n), knows, ans, at))["POINTS_THE_WAY"]
    some = np.flatnonzero((at.year != 2024) | (np.arange(n) % 1460 > 60))
    assert not right_way.verdict(right_way.judge(some, knows[some], ans, at))["POINTS_THE_WAY"]
    with pytest.raises(ValueError, match="BAR_TOLD_TWICE"):
        right_way.judge(np.r_[0, 0], np.r_[1, 1], ans, at)


def test_the_last_days_without_an_answer_are_not_a_hole():
    ans, at = made_up(lambda n: np.random.default_rng(1).choice((-1, 1), n), every="5min", start="2021-12-25")
    known = ans.known.copy()
    known[-3 * label.MOST :] = False
    ans = label.Answer(*(known if k == "known" else getattr(ans, k) for k in label.Answer.__dataclass_fields__))
    assert right_way.verdict(right_way.judge(np.arange(len(known)), ans.side.astype(int), ans, at))["POINTS_THE_WAY"]


def test_knowing_when_must_beat_the_clock():
    ans, at = made_up(lambda n: np.ones(n, np.int8))
    n, rng = len(at.day), np.random.default_rng(5)
    true = rng.random(n)
    came = rng.random(n) < true
    ans = label.Answer(ans.side, np.where(came, 50, 500).astype(np.int32), *(getattr(ans, k) for k in list(label.Answer.__dataclass_fields__)[2:]))
    flat = np.full(n, came.mean())
    assert right_way.when(true, flat, np.arange(n), ans, at)["KNOWS_WHEN"]
    assert not right_way.when(flat, flat, np.arange(n), ans, at)["KNOWS_WHEN"] and not right_way.when(rng.random(n), flat, np.arange(n), ans, at)["KNOWS_WHEN"]


# The models


def test_the_settings_are_drawn_once_and_every_length_of_history_is_tried_as_often():
    for kind in hp.KINDS:
        draws = hp.drawn(kind)
        assert draws == hp.drawn(kind) and pd.Series([d["years"] for d in draws]).value_counts().nunique() == 1 and {d["years"] for d in draws} == set(hp.HISTORY)
        for i in range(0, len(draws), 4):  # the same trees with all four lengths, or the lengths cannot be compared
            assert [d["years"] for d in draws[i : i + 4]] == list(hp.HISTORY) and all({**d, "years": 0} == draws[i] for d in draws[i : i + 4])
    assert [len(hp.drawn(k)) * len(hp.stages(k)) for k in hp.KINDS] == [48, 192, 192]
    assert len({tuple(d.values()) for d in hp.drawn("LIGHTGBM")}) == len({tuple(d.values()) for d in hp.drawn("CATBOOST")}) == 48
    assert hp.SUBJECTS == ("structure_smc", "price_action", "trend_anchor", "regime_macro") and (hp.ASKED_PERCENT, len(hp.ASKED)) == (99.0, 5)


def test_nothing_is_learned_from_the_last_days_before_the_year_or_from_too_old_years():
    year_of = np.repeat(np.arange(2009, 2027), 70000)
    known = np.ones(len(year_of), bool)
    for years, first in ((0, 2010), (8, 2012), (5, 2015), (3, 2017)):
        rows = hp.learned_rows(year_of, 2020, years, known)
        assert year_of[rows[0]] == first and rows[-1] < np.searchsorted(year_of, 2020) - label.MOST - 48 and set(np.diff(rows)) == {hp.STEP}
    assert year_of[hp.learned_rows(year_of, 2013, 8, known)[0]] == 2010


def test_only_the_five_years_before_decide():
    assert hp.looked_at(2016) == [2013, 2014, 2015] and hp.looked_at(2022) == [2017, 2018, 2019, 2020, 2021]
    rng = np.random.default_rng(1)
    rows = [dict(subject="trend_anchor", kind="CATBOOST", draw=d, stage=s, year=y, follows=rng.normal(0.01, 0.01)) for d in range(12) for s in range(4) for y in range(2013, 2027)]
    table = pd.DataFrame(rows)
    before = hp.picked(table, "trend_anchor", "CATBOOST", 2022)
    changed = table.assign(follows=np.where(table.year >= 2022, rng.normal(size=len(table)), table.follows))
    assert hp.picked(changed, "trend_anchor", "CATBOOST", 2022) == before and hp.picked(changed.assign(follows=np.where(table.year < 2017, 9, changed.follows)), "trend_anchor", "CATBOOST", 2022) == before
    mean = table[table.year.between(2017, 2021)].groupby(["draw", "stage"]).follows.mean()
    assert len({d for d, _ in before[0]}) == hp.BEST and before[0][0] == mean.idxmax() and before[1] == pytest.approx(max(0, mean.median()))


def test_weights_are_what_they_have_shown_and_equal_when_nobody_has_shown_anything():
    pairs = [(np.r_[1.0, 2.0], np.r_[3.0]), (np.r_[5.0, 6.0], np.r_[7.0])]
    past, now = hp.weighed(pairs, [3, 1])
    assert np.allclose(past, [2, 3]) and np.allclose(now, [4])
    assert np.allclose(hp.weighed(pairs, [0, 0])[1], [5])


def test_the_news_is_never_empty_after_the_calendar_has_begun():
    x = pd.DataFrame(dict(news_next_minutes=[np.nan, 9000.0, 30.0, np.nan], news_last_minutes=[np.nan, 10.0, 5000.0, 60.0]))
    got = hp.calm_news(x)
    assert np.isnan(got.news_next_minutes[0]) and got.news_next_minutes[1:].tolist() == [2880, 30, 2880] and got.news_last_minutes[1:].tolist() == [10, 2880, 60]


def test_the_locked_numbers():
    assert (label.LEAST, label.ATRS, label.MOST, label.SHORT, label.LONG, label.NEAR) == (10.0, 2.0, 1380, 48, 144, 96)
    assert (right_way.PERCENT, right_way.LEAST_SIDE, right_way.BLOCK, right_way.AHEAD, right_way.LEAST_NEAR, right_way.SPANS) == (95.0, 0.10, 4, 365, 0.01, {"2022-2026H1": (2022, 2026), "2016-2021": (2016, 2021)})
    assert (hp.DRAWS, hp.BEST, hp.LOOK_BACK, hp.STEP, hp.GAP, hp.MONTHS, hp.SUREST) == (48, 5, 5, 17, 1428, 3, {"top10": 0.10, "top5": 0.05})
    assert (hp.FIRST_LEARNED, hp.FIRST_YEAR, hp.FIRST_JUDGED, hp.LAST_YEAR, hp.HISTORY) == (2010, 2013, 2016, 2026, (0, 8, 5, 3))
    assert (hp.TREES, hp.STRENGTH, hp.BY_HISTORY) == ((50, 100, 200, 400), (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2), {"THREE_YEARS": 3, "SINCE_2010": 0})


@pytest.mark.parametrize("late", (0, 1))
def test_the_last_bar_counts_and_the_one_after_does_not(late):
    bars = path([100] * (label.MOST + late) + [110])
    got = label.answer(bars, np.full(len(bars), 1.0))
    assert (got.side[0], got.took[0]) == ((0, label.MOST) if late else (1, label.MOST)) and got.side[1] == 1 and got.took[1] == label.MOST + late - 1
    for length, pull in ((label.SHORT, 2.0), (label.LONG, 1.0)):
        bars = path([100] * (length + late) + [(100, 102, 100, 100), 100])
        assert label.answer(bars, np.full(len(bars), 1.0)).pull[0] == (pull - late if length == label.SHORT or not late else 0)


def test_no_answer_without_an_atr():
    bars = path([100, 100, 111])
    atr = np.full(len(bars), 1.0)
    atr[0], atr[1] = np.nan, 0
    got = label.answer(bars, atr)
    assert not got.known[:2].any() and got.known[2] and got.side[0] == 0 and np.isnan(got.pull[0]) and np.isnan(got.reach[0])


def test_each_demand_alone_can_fail_it():
    ans, at = made_up(lambda n: np.random.default_rng(1).choice((-1, 1), n))
    n = len(at.day)
    i, knows, date = np.arange(n), ans.side.astype(int), pd.to_datetime(at.day, unit="D")

    def passes(row, call, ans=ans):
        return right_way.verdict(right_way.judge(row, call[row], ans, at))["POINTS_THE_WAY"]

    assert passes(i, knows)
    assert not passes(i[i % 50 > 0], knows)  # two of a hundred bars left out
    gone = (date >= "2024-03-01") & (date < "2024-03-10")
    assert not passes(i[~gone], knows, replace(ans, known=~gone))  # nine days without bars, so none of them is missing
    assert not passes(i, np.where(at.year == 2023, 0, knows))
    assert not passes(i, np.where(date.dayofyear <= 21, knows, 0))  # three weeks each year
    assert not passes(i, np.where((knows < 0) & (i % 20 > 0), 0, knows))  # all right, but one sell for twenty buys
    wrong = np.where((ans.side > 0) & (i % 4 == 0), -1, np.where(i % 4 > 1, knows, 0))
    page = right_way.judge(i, np.where((wrong < 0) & (ans.side < 0), 0, wrong), ans, at)["2022-2026H1"]
    assert page["points_ci"][0] > 0 and 0.1 < page["buys"] < 0.9 and page["points_sells"] < 0 and not right_way.holds(page, (2022, 2026))
    page = right_way.judge(i, -np.where((wrong < 0) & (ans.side < 0), 0, wrong), replace(ans, side=-ans.side), at)["2022-2026H1"]
    assert page["points_ci"][0] > 0 and 0.1 < page["buys"] < 0.9 and page["points_buys"] < 0 and not right_way.holds(page, (2022, 2026))
    late = np.where((at.year >= 2022) | (i % 2 == 0), knows, -knows)
    assert right_way.verdict(right_way.judge(i, late, ans, at)) == dict(POINTS_THE_WAY=True, HELD_BEFORE_2022=False)
    late = np.where((at.year < 2022) | (i % 2 == 0), knows, -knows)
    assert right_way.verdict(right_way.judge(i, late, ans, at)) == dict(POINTS_THE_WAY=False, HELD_BEFORE_2022=True)


def test_every_number_on_the_page_is_the_plain_one():
    """Buying gets better year by year, the calls lean to buys that turn out right, and some bars have no answer."""
    rng = np.random.default_rng(6)
    ans, at = made_up(lambda n: np.zeros(n))
    n = len(at.day)
    side = np.where(rng.random(n) < 0.1, 0, np.where(rng.random(n) < (at.year - 2014) / 14, 1, -1)).astype(np.int8)
    known = rng.random(n) > 0.2
    side[~known] = 0
    ans = replace(ans, side=side, known=known, against_up=np.where(side > 0, 3.0, np.nan), against_down=np.where(side < 0, 4.0, np.nan), tight_up=(side > 0) & (rng.random(n) < 0.7), tight_down=(side < 0) & (rng.random(n) < 0.4))
    call = np.where(rng.random(n) < 0.4, np.where(rng.random(n) < 0.7, np.where(side == 0, 1, side), -1), 0)
    page = right_way.judge(np.arange(n), call, ans, at)["2022-2026H1"]
    inside = known & (at.year >= 2022)
    on = inside & (call != 0)
    c, s = call[on], side[on].astype(float)
    share = lambda v: months_ahead(v[known], at.day[known])[on[known]]  # noqa: E731
    got = 50 * c * (s - share(side.astype(float)))
    turned = rng.permutation(n)
    assert right_way.judge(turned, call[turned], ans, at)["2022-2026H1"] == page  # the order they are handed in does not matter
    assert page["years"][2024]["called"] == pytest.approx(on[at.year == 2024].sum() / inside[at.year == 2024].sum(), abs=1e-3)
    assert page["calls"] == on.sum() and page["points"] == pytest.approx(got.mean(), abs=1e-3)
    assert page["points_buys"] == pytest.approx(got[c > 0].mean(), abs=1e-3) and page["points_sells"] == pytest.approx(got[c < 0].mean(), abs=1e-3)
    assert page["points_ci"] == evaluate.interval(got, at.week[on] // 4, draws=4000, percent=95.0)
    assert page["half_against"]["right"] == pytest.approx(100 * np.where(c > 0, ans.tight_up[on], ans.tight_down[on]).mean(), abs=1e-3)
    assert page["half_against"]["luck"] == pytest.approx(100 * np.where(c > 0, share(ans.tight_up), share(ans.tight_down)).mean(), abs=1e-3)
    assert page["more_than_always_buying"] == pytest.approx(page["right"] + page["neither"] / 2 - page["always_buying_the_same_bars"], abs=0.01)
    assert page["hours_to_the_move"] == [4.2, 4.2, 4.2]  # 50 bars
    with pytest.raises(ValueError, match="CALL_IS_NOT_A_SIDE"):
        right_way.judge([0], [2], ans, at)


def test_each_demand_on_knowing_when_can_fail_it():
    ans, at = made_up(lambda n: np.ones(n, np.int8))
    n, rng = len(at.day), np.random.default_rng(5)
    base = rng.choice((0.1, 0.7), n)
    ans = replace(ans, took=np.where(rng.random(n) < base, 50, 500).astype(np.int32))
    i, flat = np.arange(n), np.full(n, 0.4)
    knows = lambda chance, plain=flat: right_way.when(chance, plain, i, ans, at)["KNOWS_WHEN"]  # noqa: E731
    assert knows(base)
    some = replace(ans, known=i % 3 > 0, took=np.where(i % 3 > 0, ans.took, label.MOST).astype(np.int32))
    on = some.known & (at.year >= 2022)
    assert right_way.when(base, flat, i, some, at)["pages"][right_way.NOW]["came"] == pytest.approx((some.took[on] <= 96).mean(), abs=1e-4)
    one = np.where((i % 200 == 0) & (ans.took < 96), 0.7, np.minimum(base, 0.49))
    pages = right_way.when(one, flat, i, ans, at)["pages"].values()  # all is well, but it promised far fewer than one bar in a hundred
    assert all(p["near_came"] == 1 and p["better_ci"][0] > 0 and 0 < p["near_share"] < 0.005 for p in pages) and not knows(one)
    late = (at.year != 2024) | (i % 1460 > 60)
    assert not right_way.when(base[late], flat[late], i[late], ans, at)["KNOWS_WHEN"]  # two weeks of 2024 were never handed in
    assert not knows(np.where(at.year < 2022, base, flat)) and not knows(np.where(at.year >= 2022, base, flat))
    few = replace(ans, took=np.where(rng.random(n) < base * 0.6, 50, 500).astype(np.int32))  # 6 and 42 of a hundred
    page = right_way.when(np.where(base > 0.5, 0.52, 0.06), np.full(n, 0.24), i, few, at)
    assert all(p["better_ci"][0] > 0 and p["near_came"] < 0.5 for p in page["pages"].values()) and not page["KNOWS_WHEN"]
    came, noise = rng.random(n) < 0.6, rng.normal(0, 0.003, n)
    for a, b in right_way.SPANS.values():  # noise that happens to help a little in each period
        on = (at.year >= a) & (at.year <= b)
        noise[on] *= np.sign((noise[on] * (came[on] - 0.6)).mean())
    page = right_way.when(0.6 + noise, np.full(n, 0.6), i, replace(ans, took=np.where(came, 96, 97).astype(np.int32)), at)
    assert all(p["better"] > 0 and p["near_came"] >= 0.5 for p in page["pages"].values()) and not page["KNOWS_WHEN"]


def test_the_verdict_is_that_of_the_twelve_joined_at_ten_percent():
    ans, at = made_up(lambda n: np.random.default_rng(1).choice((-1, 1), n))
    row, knows, noise = np.arange(len(at.day)), ans.side, np.random.default_rng(2).choice((-1, 1), len(at.day))
    for good in (hp.JOINED, hp.EQUAL, *hp.ASKED):
        table = pd.concat([pd.DataFrame(dict(version=v, row=row, lean=noise.astype(np.float32), top10=knows if v == good else noise, top5=noise)) for v in (hp.JOINED, hp.EQUAL, *hp.ASKED, *hp.BY_HISTORY)])
        result = hp.judge_all(table, ans, replace(ans, side=-ans.side), at)
        assert result["verdict"]["POINTS_THE_WAY"] == (good == hp.JOINED) and {k: v["POINTS_THE_WAY"] for k, v in result["asked"].items()} == {k: k == good for k in hp.ASKED}
        assert result["plain_100_pips"][good][right_way.NOW]["points"] == -result["results"][good]["top10"][right_way.NOW]["points"] < -40
        for v in hp.ASKED:
            (a, b), (c, d) = result["asked"][v]["points_ci_99"][right_way.NOW], result["results"][v]["top10"][right_way.NOW]["points_ci"]
            assert v == good or a < c < d < b
        for other in (hp.EQUAL, hp.ONE_MODEL):
            points = [result["results"][v]["top10"][right_way.NOW]["points"] for v in (hp.JOINED, other)]
            assert result["gaps"][f"JOINED against {other}"][right_way.NOW]["points"] == pytest.approx(points[0] - points[1], abs=0.02)


def test_the_gap_has_no_rise_of_gold_in_it():
    ans, at = made_up(lambda n: np.where(np.random.default_rng(1).random(n) < 0.7, 1, -1))
    n = len(at.day)
    gap = right_way.gap(np.ones(n, int), np.where(np.arange(n) % 2, 1, -1), np.arange(n), ans, at)
    assert abs(gap[right_way.NOW]["points"]) < 2


def small(n=3000):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 6)).astype(np.float32)
    y = np.clip(0.4 * x[:, 0] + 0.2 * x[:, 1] * (x[:, 2] > 0) + rng.normal(0, 0.8, n), -2, 2)
    return np.concatenate([x, -x]), np.r_[y, -y], rng.normal(size=(200, 6)).astype(np.float32)


HOW = dict(LOGISTIC=dict(clip=2.0), LIGHTGBM=dict(learning_rate=0.03, num_leaves=8, min_child_samples=250, reg_lambda=1.0, colsample_bytree=0.6, subsample=0.7), CATBOOST=dict(learning_rate=0.05, depth=3, l2_leaf_reg=3.0, rsm=0.6, subsample=0.7))
OTHER = dict(clip=0.5, learning_rate=0.1, num_leaves=4, min_child_samples=1000, reg_lambda=250.0, colsample_bytree=1.0, subsample=0.5, depth=2, l2_leaf_reg=300.0, rsm=1.0)


@pytest.mark.parametrize("kind", hp.KINDS)
def test_a_fit_uses_all_its_settings_and_a_stage_is_the_model_stopped_there(kind, monkeypatch):
    x, y, asked = small()
    name, few = ("STRENGTH", (1e-5, 1e-2)) if kind == "LOGISTIC" else ("TREES", (20, 40))
    monkeypatch.setattr(hp, name, few)
    both, part = (hp.scores(kind, dict(HOW[kind], years=0), x, y, (a,)) for a in (asked, asked[:50]))
    assert len(both) == 2 and all(np.allclose(b[0][:50], p[0], atol=1e-6) for b, p in zip(both, part))  # a bar's score does not depend on the other bars asked about
    for key in HOW[kind]:
        assert not np.allclose(hp.scores(kind, {**HOW[kind], key: OTHER[key]}, x, y, (asked,))[1][0], both[1][0]), key
    for i, one in enumerate(few):
        monkeypatch.setattr(hp, name, (one,))
        assert np.allclose(hp.scores(kind, HOW[kind], x, y, (asked,))[0][0], both[i][0], atol=1e-6)


def test_large_moves_count_more_in_the_logistic_model():
    x, y = np.r_[1, 1, 1, 1][:, None].astype(np.float32), np.r_[-0.1, -0.1, -0.1, 2.0]
    assert all(s[0][0] > 0 for s in hp.scores("LOGISTIC", dict(clip=2.0), np.concatenate([x, -x]), np.r_[y, -y], (x,)))


def test_a_model_that_was_wrong_weighs_nothing():
    table = pd.DataFrame([dict(subject="s", kind="k", draw=d, stage=s, year=y, follows=-0.01 * (d + 1)) for d in range(6) for s in range(2) for y in range(2017, 2022)])
    assert hp.picked(table, "s", "k", 2022)[1] == 0


def test_a_length_of_history_is_picked_from_its_own_settings():
    table = pd.DataFrame([dict(subject="s", kind="k", draw=d, stage=s, year=y, years_learned=hp.HISTORY[d % 4], follows=0.01 * d) for d in range(12) for s in range(2) for y in range(2017, 2022)])
    picks, mark = hp.picked(table, "s", "k", 2022, 3)
    assert [d for d, _ in picks] == [11, 7, 3] and mark == pytest.approx(0.07) and [d for d, _ in hp.picked(table, "s", "k", 2022, 0)[0]] == [8, 4, 0]


def test_the_scale_is_that_of_the_year_before():
    made = {("s", "k", 2020): np.array([[[1.0, 2, 3, 4]]], np.float16), ("s", "k", 2021): np.array([[[10.0, 0, -10]]], np.float16)}
    past, now = hp.lean_of(made, "s", "k", 2021, [(0, 0)])
    assert now.tolist() == [0.5, 0, -0.5] and np.allclose(past, [1 / 16, 3 / 16, 5 / 16, 7 / 16])


def test_the_limit_is_that_of_the_three_months_before_each_month():
    rng = np.random.default_rng(1)
    month = np.repeat(np.arange(1, 13), 200)
    past, now = rng.normal(size=2400), 0.2 * rng.normal(size=2400)  # the new model is far more careful than the old one
    got = hp.surest(now, past, month, month, 0.10)
    for m in (1, 2, 12):
        before = np.r_[past, now][(m + 8) * 200 : (m + 11) * 200]  # 200 bars a month, and `now` begins with month 13
        limit = np.sort(np.abs(before))[int(0.9 * 599) + 1]
        on = month == m
        assert np.array_equal(got[on], np.where(np.abs(now[on]) >= limit, np.sign(now[on]), 0))
    assert (hp.called(now, past, 0.10) != 0).mean() < 0.001 and 0.07 < (got[month > 4] != 0).mean() < 0.13


def tape():
    time = pd.date_range("2006-01-02", "2026-07-01", freq="2h", tz="UTC", inclusive="left")
    time = time[time.dayofweek < 5]
    c = 1500 + np.cumsum(np.random.default_rng(1).normal(0, 1.0, len(time)))
    return pd.DataFrame(dict(time=time, open=c, high=c + 1, low=c - 1, close=c, volume=100.0))


@pytest.fixture(scope="module")
def world():
    """Sparse made-up bars, so that twenty years fit in a test. `ret12` tells the way, `channel_h1` tells it only until 2019, the rest is noise."""
    patch, bars, rng = pytest.MonkeyPatch(), tape(), np.random.default_rng(2)
    n = len(bars)
    x = {m: pd.DataFrame(rng.normal(size=(n, len(names))), columns=list(names), dtype="float32") for m, names in connected.CONNECTED.items()}
    x["regime_macro"][["news_next_minutes", "news_last_minutes"]] = np.abs(rng.normal(300, 100, (n, 2)))
    x["regime_macro"].loc[::50, ["news_next_minutes", "news_last_minutes"]] = 9000.0
    base = pd.DataFrame(rng.normal(size=(n, 2)), columns=list(hp.SLOW), dtype="float32")
    year = bars.time.dt.year.to_numpy()
    lean = 0.35 * x["trend_anchor"].ret12.to_numpy() + np.where(year < 2019, 0.35, 0) * x["price_action"].channel_h1.to_numpy()
    pull = np.clip(lean + rng.normal(0, 0.8, n), -2, 2)
    side = np.where(rng.random(n) < 0.5 + np.clip(lean, -1.8, 1.8) / 4, 1, -1).astype(np.int8)
    given = dict(pull=pull, side=side)

    def answer(bars, atr, least=10.0, atrs=2.0):
        known, f = np.arange(n) < n - label.MOST - 1, np.full(n, 10.0)
        return label.Answer(given["side"] if atrs else -given["side"], np.where(np.arange(n) % 2, 50, 120).astype(np.int32), f, given["pull"], np.where(side > 0, 1.0, np.nan), np.where(side < 0, 1.0, np.nan), side > 0, side < 0, known)

    patch.setattr(data, "load", lambda end: bars)
    patch.setattr(data, "atr", lambda b: np.full(len(b), 5.0))
    patch.setattr(data, "fields", lambda b: base)
    patch.setattr(connected, "fields", lambda b, base: x)
    patch.setattr(hp.label, "answer", answer)
    patch.setattr(hp, "TREES", (20, 40))
    patch.setattr(hp, "GAP", 20)
    patch.setattr(hp, "STEP", 8)
    yield bars, given, year
    patch.undo()
    hp._SHARED.clear()


def go(subjects=(*hp.SUBJECTS, hp.ONE_MODEL), last=2026):
    bars, atr, ans, names = hp.prepare(draws=4)
    made, tuning = hp.every_fit(subjects, range(2013, last + 1), 8, 0)
    table, notes = hp.table_of(made, tuning, range(2016, last + 1), hp._SHARED["year"])
    return bars, atr, ans, names, made, tuning, table, notes


@pytest.fixture(scope="module")
def ran(world):
    return go()


def test_every_subject_has_its_own_fields_and_they_turn(world, ran):
    names, held = ran[3], hp._SHARED["fields"]
    for s in hp.SUBJECTS:
        assert tuple(names[s]) == connected.CONNECTED[s] + (hp.SLOW if s == "trend_anchor" else ())
    assert len(names[hp.ONE_MODEL]) == len(set(names[hp.ONE_MODEL])) == 61
    x, z = held["trend_anchor"]
    assert np.array_equal(x, -z)
    x, z = held["regime_macro"]
    odd = [names["regime_macro"].index(k) for k in ("note_1h", "note_4h")]
    assert np.array_equal(x[:, odd], -z[:, odd]) and np.array_equal(np.delete(x, odd, 1), np.delete(z, odd, 1))


def test_it_finds_what_is_there_and_lets_go_of_what_is_gone(world, ran):
    bars, atr, ans, _, _, _, table, notes = ran
    result = hp.judge_all(table, ans, ans, right_way.calendar(bars.time))
    results = {v: r["top10"][right_way.NOW]["points"] for v, r in result["results"].items()}
    assert result["verdict"]["POINTS_THE_WAY"] and results["JOINED"] > 8 and results["trend_anchor"] > 8 and abs(results["structure_smc"]) < 6
    assert results["JOINED"] > results["EQUAL"] and result["asked"]["trend_anchor"]["POINTS_THE_WAY"] and not result["asked"]["structure_smc"]["POINTS_THE_WAY"]
    shown = {(n["year"], n["subject"], n["kind"]): n["shown"] for n in notes}
    assert all(shown[2019, "price_action", k] > 0.1 and shown[2026, "price_action", k] < 0.05 and shown[2026, "trend_anchor", k] > 0.1 for k in hp.KINDS)
    called = table[table.version == "JOINED"].top10
    assert 0.05 < (called != 0).mean() < 0.17 and set(np.unique(called)) == {-1, 0, 1}


def test_later_answers_change_no_earlier_forecast(world, ran):
    """New answers from 2020 on: every forecast up to and with 2020 stays as it was, and those after do not."""
    bars, given, year = world
    was, rng = dict(given), np.random.default_rng(9)
    try:
        given["pull"] = np.where(year >= 2020, rng.normal(size=len(year)), was["pull"])
        given["side"] = np.where(year >= 2020, rng.choice((-1, 1), len(year)), was["side"]).astype(np.int8)
        now = go()[6]
    finally:
        given.update(was)
        hp.prepare(draws=4)
    then = ran[6]
    y = year[then.row.to_numpy()]
    assert np.array_equal(then.version, now.version) and np.array_equal(then.row, now.row)
    same = (then.lean == now.lean).to_numpy()
    assert same[y <= 2020].all() and same[y > 2021].mean() < 0.05


def test_when_learns_from_earlier_years_only(world, ran):
    one = hp.one_when(2020)
    kept = hp._SHARED["came"].copy()
    try:
        hp._SHARED["came"] = np.where(hp._SHARED["year"] >= 2020, 1 - kept, kept)
        assert one.equals(hp.one_when(2020)) and not hp.one_when(2022).chance.equals(one.chance)
    finally:
        hp._SHARED["came"] = kept


def test_no_bar_is_judged_by_the_others_of_its_year_and_the_control_is_kept_out(world, ran):
    made, tuning, then, year = *ran[4:7], hp._SHARED["year"]
    then = then[year[then.row] == 2024].reset_index(drop=True)
    month, odd = hp._SHARED["month"][then.row], (then.groupby("version").cumcount() % 2 == 1).to_numpy()
    late = (np.arange((year == 2024).sum()) % 2 == 0) & (hp._SHARED["month"][year == 2024] >= 7)
    half = {k: np.where(late, 4 * v, v) if k[2] == 2024 else v for k, v in made.items()}  # every second bar from July on
    now = hp.table_of(half, tuning, [2024], year)[0]
    same = (month < 7) | (odd & (month == 7))  # July is measured against the months before July, and not against itself
    assert now[same].equals(then[same]) and not now[~same].equals(then[~same]) and now.lean[odd].equals(then.lean[odd])
    now = hp.table_of({k: -v if k[0] == hp.ONE_MODEL else v for k, v in made.items()}, tuning, [2024], year)[0]
    others = then.version != hp.ONE_MODEL
    assert now[others].equals(then[others]) and not now.equals(then)
    draws = {k: np.array([hp._SHARED["draws"][k[1]][d]["years"] for d in range(v.shape[0])]) for k, v in made.items()}
    for version, years in hp.BY_HISTORY.items():  # each looks at its own length of history and at nothing else
        now = hp.table_of({k: np.where((draws[k] == years)[:, None, None], v, -v) for k, v in made.items()}, tuning, [2024], year)[0]
        own = then.version == version
        assert now[own].equals(then[own]) and not now[~own].equals(then[~own])


def test_a_subject_that_has_shown_nothing_is_not_heard(world, ran):
    made, tuning, year = *ran[4:6], hp._SHARED["year"]
    tuning = tuning.assign(follows=np.where(tuning.subject == "structure_smc", -1.0, tuning.follows))
    one = hp.table_of(made, tuning, [2024], year)[0]
    two = hp.table_of({k: -v if k[0] == "structure_smc" else v for k, v in made.items()}, tuning, [2024], year)[0]
    same = one.lean.eq(two.lean).groupby(one.version).all()
    assert same[same].index.tolist() == sorted({hp.JOINED, hp.ONE_MODEL, *hp.BY_HISTORY, *hp.SUBJECTS} - {"structure_smc"}) and not same[hp.EQUAL]


def test_every_mark_is_that_of_the_forecast_it_stands_beside(world, ran):
    made, tuning, year, known, pull = *ran[4:6], hp._SHARED["year"], hp._SHARED["known"], hp._SHARED["pull"]
    for r in tuning[tuning.year < 2026].sample(60, random_state=1).itertuples():
        score = made[r.subject, r.kind, r.year][r.draw, r.stage].astype(float)
        assert r.follows == pytest.approx(hp.follows(score[: -hp.GAP], pull[year == r.year][: -hp.GAP]), abs=2e-3)
    learned = tuning[tuning.year == 2024].groupby("years_learned").learned.agg(["min", "max"]).loc[[3, 5, 8, 0]]
    assert (learned["min"] == learned["max"]).all() and learned["min"].is_monotonic_increasing and learned["min"].is_unique


def test_a_market_upside_down_gets_the_opposite_forecast(world, ran):
    fields = hp._SHARED["fields"]
    x, z = fields["regime_macro"]
    on = (hp._SHARED["year"] == 2024)[:, None]
    for kind in hp.KINDS:
        one = hp.one_fit(("regime_macro", kind, 0, 2024))[0]
        try:
            fields["regime_macro"] = np.where(on, z, x), np.where(on, x, z)
            assert np.array_equal(hp.one_fit(("regime_macro", kind, 0, 2024))[0], -one)
        finally:
            fields["regime_macro"] = x, z


def test_a_field_that_was_empty_until_the_year_stops_the_run(world, ran):
    x, _ = hp._SHARED["fields"]["structure_smc"]
    kept = x[:, 0].copy()
    try:
        x[hp._SHARED["year"] < 2024, 0] = np.nan
        with pytest.raises(ValueError, match="EMPTY_FOR_THE_FIRST_TIME"):
            hp.one_fit(("structure_smc", "LOGISTIC", 0, 2024))
    finally:
        x[:, 0] = kept


def test_what_the_question_of_when_is_given(world, ran, monkeypatch):
    bars, _, ans, names = ran[:4]
    held, year = hp._SHARED, hp._SHARED["year"]
    assert np.array_equal(held["came"], ans.took <= 96) and 0.3 < held["came"].mean() < 0.7
    assert np.array_equal(held["cell"], pd.DatetimeIndex(bars.time).tz_convert("America/New_York").hour)  # the distance is 2 ATR on every bar here
    for side in (0, 1):
        news = held["fields"]["regime_macro"][side][:, [names["regime_macro"].index(k) for k in ("news_next_minutes", "news_last_minutes")]]
        assert news.max() == 2880
    monkeypatch.setattr(data, "atr", lambda b: np.where(np.arange(len(b)) % 2, 2.0, 5.0))  # now it is 5 or 2 ATR
    try:
        hp.prepare(draws=4)
        assert np.array_equal(held["cell"] // 24, np.where(np.arange(len(bars)) % 2, 4, 0)) and np.allclose(held["when"][:, -1], np.where(np.arange(len(bars)) % 2, 5, 2))
    finally:
        monkeypatch.undo()
        hp.prepare(draws=4)
    one, kept, begins = hp.one_when(2020), held["came"].copy(), np.searchsorted(year, 2020)
    try:
        held["came"] = kept.copy()
        held["came"][begins - hp.GAP : begins] = 1 - kept[begins - hp.GAP : begins]
        assert one.equals(hp.one_when(2020))
    finally:
        held["came"] = kept


def test_the_whole_run_writes_its_result(world, ran, tmp_path, monkeypatch):
    """`main` with few settings. Nothing else runs it before the one real run, and an error at its end would come after the training."""
    bars, given, year = world
    row = np.flatnonzero(year >= 2016)
    old = pd.DataFrame(dict(row=row, top10=given["side"][row]))
    prepare = hp.prepare
    monkeypatch.setattr(hp, "baseline", lambda: old)
    monkeypatch.setattr(hp, "prepare", lambda: prepare(draws=4))
    monkeypatch.setattr(hp.checked, "code", lambda: {})
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path / "new"), "--workers", "8"])
    hp.main()
    result = json.loads((tmp_path / "new/RESULT.json").read_text())
    stored = pd.read_parquet(tmp_path / "new/FORECASTS.parquet")
    assert stored.equals(ran[6]) and result["verdict"]["POINTS_THE_WAY"] and result["results"]["close_model 4h"]["top10"]["2022-2026H1"]["right"] == 100
    assert result["gaps"]["JOINED against close_model 4h"]["2022-2026H1"]["points"] < 0
    points = [result[k]["JOINED"][right_way.NOW]["points"] for k in ("plain_100_pips",)] + [result["results"]["JOINED"]["top10"][right_way.NOW]["points"]]
    assert points[0] == -points[1]
    near = pd.read_parquet(tmp_path / "new/WHEN.parquet")
    assert result["when"] == json.loads(json.dumps(right_way.when(near.chance, near.plain, near.row, ran[2], right_way.calendar(bars.time))))
    t = ran[5]
    for name, years in ((right_way.NOW, range(2022, 2027)), (right_way.BEFORE, range(2016, 2022))):
        assert result["history"][f"CATBOOST {name}"]["3 years"] == pytest.approx(t[(t.kind == "CATBOOST") & t.year.isin(years) & (t.years_learned == 3)].follows.mean(), abs=1e-4)


def test_answers_that_run_into_the_year_decide_nothing_for_it(world, ran):
    """The last bars of 2019 have an answer that needs prices of 2020, so they may neither teach nor choose."""
    bars, given, year = world
    was, begins = dict(given), np.searchsorted(year, 2020)
    try:
        given["pull"] = was["pull"].copy()
        given["pull"][begins - hp.GAP : begins] *= -1
        now = go(last=2020)[6]
    finally:
        given.update(was)
        hp.prepare(draws=4)
    assert now.equals(ran[6][year[ran[6].row] <= 2020])
