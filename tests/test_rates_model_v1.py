"""Ten-year notes in the direction model: closed prices only, mirror images, version 3 otherwise untouched, and the locked demands."""

import numpy as np
import pandas as pd
import pytest

from gx1.setups import rate_model as rates


@pytest.fixture(scope="module")
def tape():
    rng, n = np.random.default_rng(3), 9000
    bars = pd.DataFrame(dict(time=pd.date_range("2024-01-02", periods=n, freq="5min", tz="UTC")))
    push = rng.standard_t(4, n) * 1e-4
    gold = np.log(2000) + np.cumsum(-0.5 * push + rng.normal(0, 1e-4, n))
    bars["close"] = np.exp(gold)
    note = pd.Series(np.log(110) - np.cumsum(push), pd.DatetimeIndex(bars.time) + rates.leads.FIVE)  # note prices fall when rates rise
    return bars, bars.close.to_numpy() * 0.001, note


def test_no_look_ahead(tape):
    bars, atr, note = tape
    full = rates.fields(bars, atr, note)
    for cut in (7001, 8200):
        end = bars.time.iloc[cut - 1] + rates.leads.FIVE
        pd.testing.assert_frame_equal(rates.fields(bars[:cut], atr[:cut], note[note.index <= end]), full[:cut])
        spoiled = note.copy()
        spoiled[spoiled.index > end] += 1.0
        pd.testing.assert_frame_equal(rates.fields(bars, atr, spoiled)[:cut], full[:cut])


def test_upside_down(tape):
    bars, atr, note = tape
    flat = bars.assign(close=1.0 / bars.close)
    share = atr / bars.close.to_numpy()
    got, want = rates.fields(flat, share * flat.close.to_numpy(), -note), rates.turned(rates.fields(bars, atr, note))
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-6)


def test_rates_that_rise_first_say_that_gold_has_a_fall_left(tape):
    bars, atr, note = tape
    jump = note.copy()
    jump.iloc[-1] -= 0.01
    x = rates.fields(bars, atr, jump).iloc[-1]
    assert x.rate_push_15m > 3 and x.rate_left_15m < -1 and x.rate_link < -0.3 and x.rate_age == 0


def test_no_rates_give_empty_fields_and_late_rates_are_28_days_old(tape):
    bars, atr, note = tape
    assert rates.fields(bars, atr, note[-100:])[:-100].isna().all().all()
    late = rates.fields(bars, atr, note, pd.Timedelta("28D"))
    assert late[: 28 * 288 - 1].isna().all().all() and late.rate_push_15m[28 * 288 + 700 :].notna().all()


def test_a_few_missing_prices_do_not_empty_the_fields():
    x = np.cumsum(np.random.default_rng(1).normal(size=400))
    np.testing.assert_allclose(rates.usual(x, 6)[100:], rates.leads.usual_move(x, 6)[100:])
    holes = x.copy()
    holes[[330, 350]] = np.nan
    assert np.isnan(rates.leads.usual_move(holes, 6)[390]) and np.isfinite(rates.usual(holes, 6)[390])
    holes[320:380] = np.nan
    assert np.isnan(rates.usual(holes, 6)[390])


def test_settings_are_those_of_version_3():
    cfg = rates.settings()
    assert (cfg.answer, cfg.train_months, cfg.keep, cfg.twins, cfg.longest, cfg.first_test, cfg.end) == ("MOVE", 0, 61, 1.01, 48, "2018-01-01", "2026-07-01")


def page(gap, low, over):
    return dict(new=dict(over_95=(over, 1)), gap=dict(points=gap, low=low))


@pytest.mark.parametrize("a, b, c, says", [((2, 0.5, 0.01), (1, -1, 0.01), (0, -1, 0.01), "RATES_HELP_IF_LATE_IS_WORSE"), ((2, -0.1, 0.01), (1, 0, 0.01), (1, 0, 0.01), "RATES_DO_NOT_HELP"),
                                           ((2, 0.5, 0.01), (3, 0, 0.01), (-1, -2, 0.01), "RATES_DO_NOT_HELP"), ((2, 0.5, 0.01), (3, 0, 0.01), (1, 0, -0.01), "RATES_DO_NOT_HELP")])
def test_the_locked_demands(a, b, c, says):
    assert rates.verdict({"all": page(*a), "2018-2021": page(*b), "2022-2026H1": page(*c)})["says"] == says


def test_the_comparison_counts_calls_over_luck():
    n = 4000
    side = np.where(np.arange(n) % 2, 1, -1)
    answer = rates.labels.Direction(side, side, np.arange(n), np.ones(n, bool), side.astype(float))
    year = np.repeat([2019, 2024], n // 2)
    def table(good):
        return pd.DataFrame(dict(row=np.arange(n), top10=np.where(np.arange(n) % 10 < good, side, -side)))
    c = rates.compare(rates.hits(table(7), answer, year), rates.hits(table(5), answer, year), np.arange(n) // 40)
    assert c["all"]["new"]["right"] == 0.7 and c["all"]["gap"]["points"] == pytest.approx(20) and c["2018-2021"]["new"]["over"] == pytest.approx(0.2)
