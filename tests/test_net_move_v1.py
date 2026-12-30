"""The one judge: gold's own rise is taken out, the spread is paid, both periods must hold, and the share of right calls decides nothing."""

import numpy as np
import pandas as pd
import pytest

from gx1.judge import net_move as rule
from gx1.labels.net_move import Outcome, outcome, target

TIME = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-01-01", "2026-07-01" if y == 2026 else f"{y + 1}-01-01", periods=2001, tz="UTC")[:-1] for y in range(2016, 2027)]))
WHEN = rule.when(TIME)
YEARS = WHEN.year
ATR = np.full(len(YEARS), 2.0)


def told(size, call, spread=0.1, rows=None, known=None):
    """`rows` are the tested bars, when not all are."""
    n, rows = len(size), np.arange(len(YEARS)) if rows is None else rows
    whole = lambda v: np.bincount(rows, v, len(YEARS))  # noqa: E731
    out = Outcome(whole(size * 2.0), whole(size), np.full(len(YEARS), spread * 2.0), whole(np.ones(n) if known is None else known).astype(bool))
    return rule.judge(rows, call, out, ATR, WHEN)


def test_the_arithmetic():
    size = np.tile([1.0, 0.5, -0.5, 0.0], len(YEARS) // 4)  # mean 0.25 in every year
    page = told(size, np.tile([1, 0, -1, 0], len(YEARS) // 4))["2016-2026H1"]
    assert page["calls"] == len(YEARS) // 2 and page["called"] == 0.5 and page["ups"] == 0.5 and page["years_with_calls"] == 11 and page["longest_hole_days"] < 1 and page["weeks_with_calls"] == len(np.unique(WHEN.week)) and page["tested_share"] == 1 and 0.9 * page["weeks_with_calls"] < page["weeks_by_weight"] <= page["weeks_with_calls"]
    assert page["move_without_drift_atr"] == pytest.approx((0.75 + 0.75) / 2) and page["spread_atr"] == 0.1
    assert page["with_drift_atr"] == 0.65 and page["for_information"].pop("left_one_drift_atr") == 0.65
    assert page["left_atr"] == pytest.approx(0.65) and page["left_ci"][0] > 0.6 and page["years_above_zero"] == "11 of 11"
    assert page["for_information"] == dict(right=1.0, right_by_luck=pytest.approx((0.5 + 0.25) / 2), unchanged=0.0, usd=1.5, spread_usd=0.2)


def test_gold_that_only_rises_gives_a_buyer_nothing():
    rng = np.random.default_rng(1)
    size = rng.normal(0.4, 1, len(YEARS))
    pages = told(size, np.ones(len(size), int))
    for page in pages.values():
        assert page["for_information"]["right"] > 0.6 and page["with_drift_atr"] > 0.2
        assert page["move_without_drift_atr"] == pytest.approx(0, abs=1e-9) and page["left_atr"] == -0.1 and page["left_ci"][1] < 0
    assert rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)


def test_often_wrong_and_still_earning_passes_and_often_right_and_losing_fails():
    rng = np.random.default_rng(2)
    call = rng.choice([-1, 1], len(YEARS))
    rare = np.where(rng.random(len(YEARS)) < 0.4, 2.0, -0.5)  # right 40 percent, mean +0.5
    pages = told(call * rare, call)
    assert pages["2016-2026H1"]["for_information"]["right"] < 0.42 and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=True)
    often = np.where(rng.random(len(YEARS)) < 0.7, 0.2, -1.0)  # right 70 percent, mean -0.16
    pages = told(call * often, call)
    assert pages["2016-2026H1"]["for_information"]["right"] > 0.68 and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)


def test_a_model_that_stopped_working_in_2022_fails():
    rng = np.random.default_rng(3)
    call = rng.choice([-1, 1], len(YEARS))
    size = call * np.where(YEARS < 2022, 0.8, 0.0) + rng.normal(0, 1, len(YEARS))
    pages = told(size, call)
    assert pages["2016-2026H1"]["left_ci"][0] > 0 > pages["2022-2026H1"]["left_atr"] and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)
    assert rule.verdict(told(call * 0.8 + rng.normal(0, 1, len(YEARS)), call)) == dict(EARNS_AFTER_SPREAD=True)


def test_the_spread_alone_can_decide():
    rng = np.random.default_rng(4)
    call = rng.choice([-1, 1], len(YEARS))
    size = 0.2 * call + rng.normal(0, 0.5, len(YEARS))
    assert rule.verdict(told(size, call, spread=0.05)) == dict(EARNS_AFTER_SPREAD=True) and rule.verdict(told(size, call, spread=0.25)) == dict(EARNS_AFTER_SPREAD=False)


@pytest.mark.parametrize("years", [(2017, 2026), (2016, 2025), (2022, 2026), (2016, 2021)])
def test_some_of_the_years_can_never_pass(years):
    on = (YEARS >= years[0]) & (YEARS <= years[1])
    call = np.random.default_rng(5).choice([-1, 1], on.sum())
    pages = told(call * 1.0, call, rows=np.flatnonzero(on))
    assert all(p["left_ci"][0] > 0.8 for p in pages.values()) and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)


@pytest.mark.parametrize("gone", [("2016-01-01", "2016-01-09"), ("2019-05-01", "2019-05-09"), ("2024-01-01", "2025-01-01"), ("2026-06-22", "2026-07-01")])
def test_a_hole_of_more_than_a_week_can_never_pass(gone):
    """Not only the first and the last year must be there, but every week between them and the ends themselves."""
    rng = np.random.default_rng(5)
    start, stop = (pd.Timestamp(t, tz="UTC") for t in gone)
    for rows, passes in ((np.flatnonzero((TIME < start) | (TIME >= stop)), False), (np.arange(len(TIME)), True)):
        call = rng.choice([-1, 1], len(rows))
        pages = told(call * 1.0, call, rows=rows)
        assert pages["2016-2026H1"]["left_ci"][0] > 0.8 and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=passes)


def test_a_few_lucky_weeks_can_never_pass():
    """One week of calls has an interval of no width at all, which is no proof."""
    size = np.random.default_rng(8).normal(0, 1, len(YEARS))
    one = np.zeros(len(YEARS), int)
    one[int(np.argmax(size * (YEARS == 2026)))] = 1
    pages = told(size, one)
    assert pages["2022-2026H1"]["left_ci"][0] > 1 and pages["2022-2026H1"]["weeks_with_calls"] == 1 and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)
    for years, passes in ((range(2022, 2027), False), (range(2016, 2027), True)):
        for weeks in (5, 8):  # 25 and 40 weeks after 2022
            call = np.zeros(len(YEARS), int)
            for y in years:
                call[np.isin(WHEN.week, np.unique(WHEN.week[YEARS == y])[3 : 3 + weeks]) & (YEARS == y)] = 1
            assert rule.verdict(told(np.where(call == 1, 2.0, 0.0), call)) == dict(EARNS_AFTER_SPREAD=passes and weeks == 8)


def test_lucky_weeks_do_not_pass_with_single_calls_in_other_weeks_beside_them():
    """Five full weeks picked in hindsight, and one losing call in each of about 75 others, all years among them."""
    assert rule.weight(np.repeat([1, 2, 3], 7)) == pytest.approx(3) and rule.weight(np.r_[np.repeat([1, 2], 1000), 3, 4, 5]) == pytest.approx(2, abs=0.01)
    call, weeks = np.zeros(len(YEARS), int), np.unique(WHEN.week)
    lucky = [np.unique(WHEN.week[YEARS == y])[20] for y in range(2022, 2027)]
    call[np.isin(WHEN.week, lucky)] = 1
    size = np.where(call == 1, 1.0, 0.0)
    for w in np.setdiff1d(weeks[3::7], lucky):
        call[np.flatnonzero(WHEN.week == w)[0]] = -1
    pages = told(size, call)
    for p in rule.DEMANDS:
        assert pages[p]["left_atr"] > 0 and pages[p]["left_ci"][0] > 0 and pages[p]["weeks_with_calls"] >= 30 and pages[p]["weeks_by_weight"] < 12
    assert rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)


def test_the_early_years_must_be_tested_as_fully_as_the_late_ones():
    """One right call a year before 2022 is not a test of those years."""
    call = np.where(YEARS >= 2022, np.random.default_rng(10).choice([-1, 1], len(YEARS)), 0)
    call[[np.flatnonzero(YEARS == y)[900] for y in range(2016, 2022)]] = 1
    pages = told(call * 1.0, call)
    assert all(pages[p]["left_ci"][0] > 0.5 and rule.enough(pages[p], rule.DEMANDS[p]) for p in rule.DEMANDS) and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=False)


def test_a_thin_run_and_a_hole_just_over_a_week_are_refused():
    call = np.random.default_rng(11).choice([-1, 1], len(YEARS))
    out = Outcome(call * 2.0, call * 1.0, np.full(len(YEARS), 0.2), np.ones(len(YEARS), bool))
    for step, passes in ((1, True), (12, False)):
        rows = np.arange(0, len(YEARS), step)
        pages = rule.judge(rows, call[rows], out, ATR, WHEN)
        assert pages["2022-2026H1"]["longest_hole_days"] < 3 and pages["2022-2026H1"]["tested_share"] == pytest.approx(1 / step, abs=1e-3) and rule.verdict(pages) == dict(EARNS_AFTER_SPREAD=passes)
    page = pages["2022-2026H1"] | dict(tested_share=1.0)
    assert rule.enough(page, (2022, 2026)) and not rule.enough(page | dict(longest_hole_days=7.0035), (2022, 2026))
    rows = np.flatnonzero((TIME < pd.Timestamp("2023-05-01", tz="UTC")) | (TIME >= pd.Timestamp("2023-05-08", tz="UTC")))
    assert rule.judge(rows, call[rows], out, ATR, WHEN)["2022-2026H1"]["longest_hole_days"] == pytest.approx(np.diff(WHEN.day[rows]).max(), abs=1e-4)


def test_a_bar_told_twice_and_a_call_that_is_not_a_side_are_refused():
    """Two copies of half a test would look like a whole one, and a call of five would pay one spread for five moves."""
    call = np.random.default_rng(12).choice([-1, 1], len(YEARS))
    half = np.arange(0, len(YEARS), 2)
    out = Outcome(call * 2.0, call * 1.0, np.full(len(YEARS), 0.2), np.ones(len(YEARS), bool))
    with pytest.raises(ValueError, match="BAR_TOLD_TWICE"):
        rule.judge(np.r_[half, half], np.r_[call[half], call[half]], out, ATR, WHEN)
    for wrong in (5, 0.5, np.nan):
        with pytest.raises(ValueError, match="CALL_IS_NOT_A_SIDE"):
            rule.judge(np.arange(len(YEARS)), np.where(np.arange(len(YEARS)) == 7, wrong, call), out, ATR, WHEN)


def test_one_bar_in_two_hundred_may_not_be_left_out():
    """The worst bars could be the ones that are missing."""
    call = np.random.default_rng(13).choice([-1, 1], len(YEARS))
    out = Outcome(call * 2.0, call * 1.0, np.full(len(YEARS), 0.2), np.ones(len(YEARS), bool))
    for step, passes in ((200, False), (2000, True)):
        rows = np.flatnonzero(np.arange(len(YEARS)) % step != 5)
        assert rule.verdict(rule.judge(rows, call[rows], out, ATR, WHEN)) == dict(EARNS_AFTER_SPREAD=passes)


def test_a_seller_in_a_rising_market_is_shown_with_the_rise_left_in():
    rng = np.random.default_rng(9)
    call = np.where(rng.random(len(YEARS)) < 0.5, -1, 0)
    size = rng.normal(0.5, 0.3, len(YEARS)) + 0.2 * call
    page = told(size, call)["2022-2026H1"]
    assert page["left_atr"] > -0.01 and page["with_drift_atr"] < -0.3 and "gold's rise left in -0." in rule.line(page)


def test_a_trading_week_is_one_piece():
    t = pd.DatetimeIndex(["2026-01-02 21:55", "2026-01-04 23:00", "2026-01-05 00:00", "2026-01-09 21:55", "2026-01-11 23:00"], tz="UTC")
    w = rule.when(t).week
    assert w.tolist() == [w[0], w[0] + 1, w[0] + 1, w[0] + 1, w[0] + 2]


def test_drift_is_that_of_every_tested_bar_and_not_of_the_calls():
    size = np.where(np.arange(len(YEARS)) % 4 == 0, 3.0, -1.0)  # mean zero
    call = (size > 0).astype(int)
    assert told(size, call)["2016-2026H1"]["move_without_drift_atr"] == 3
    assert rule.drift(np.array([1.0, 3, 10]), np.array([2016, 2016, 2017])).tolist() == [2, 2, 10]


def test_bars_without_an_answer_and_no_calls():
    known = np.arange(len(YEARS)) % 2 == 0
    size = np.where(known, 1.0, np.nan)
    page = told(size, np.ones(len(size), int), known=known)["2016-2026H1"]
    assert page["calls"] == known.sum() and page["called"] == 1
    assert told(np.ones(len(YEARS)), np.zeros(len(YEARS), int)) == {} and rule.verdict({}) == dict(EARNS_AFTER_SPREAD=False)


def test_whole_weeks_are_drawn():
    """Forty bars that all say the same are one piece of news, so the interval is wide."""
    rng = np.random.default_rng(6)
    week = np.unique(WHEN.week, return_inverse=True)[1]
    call = rng.choice([-1, 1], week.max() + 1)[week]
    shared = rng.normal(0, 1, week.max() + 1)[week] + 0.08 * call
    alone = rng.normal(0, 1, len(YEARS)) + 0.08 * call
    wide, narrow = (told(s, call, spread=0)["2016-2026H1"]["left_ci"] for s in (shared, alone))
    assert wide[1] - wide[0] > 4 * (narrow[1] - narrow[0])


def bars(close, open_, spread=0.4):
    out = pd.DataFrame(dict(time=pd.date_range("2024-01-02", periods=len(close), freq="5min", tz="UTC"), open=np.asarray(open_, float), close=np.asarray(close, float)))
    for k in ("open", "close"):
        out[f"bid_{k}"], out[f"ask_{k}"] = out[k] - spread / 2, out[k] + spread / 2
    return out


def test_the_move_starts_at_the_next_open_and_the_spread_is_paid_there_and_at_the_close():
    b = bars([10, 11, 12, 20, 13], [10, 12, 11, 12, 20])
    b.loc[1, "ask_open"] += 0.6  # one dollar wide where the trade begins
    out = outcome(b, np.full(5, 4.0), 3)
    assert out.move[0] == 8 and out.size[0] == 2 and out.cost[0] == pytest.approx((1.0 + 0.4) / 2) and out.move[1] == 13 - 11 and not out.known[2:].any()


def test_what_is_learned_is_cut_and_keeps_its_sign():
    assert target(np.array([-9.0, -0.2, 0.0, 0.2, 9.0])).tolist() == [-3, -0.2, 0, 0.2, 3]
