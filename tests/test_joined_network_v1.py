"""The joined network sees five charts at the same moment, never the future, and is judged by the locked rules."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from gx1.audit import joined_network_report_v1 as report
from gx1.audit import joined_network_v1 as net
from gx1.features import joined_bars_v1 as joined
from gx1.gbdt import data as prices
from gx1.setups import close_model
from tests.test_native_m5_selective_direction_v1 import bars as made_up

CPU = torch.device("cpu")
SMALL = net.How(width=16, layers=1, heads=2, dropout=0.0, rate=3e-3)
FILTER = replace(SMALL, body="FILTER")


@pytest.fixture(scope="module")
def bars():
    torch.set_num_threads(1)
    b = made_up(150000, start="2012-01-02")
    quotes = {f"{side}_{k}": b[k] + way for side, way in (("bid", -0.2), ("ask", 0.2)) for k in ("open", "high", "low", "close")}
    return joined.without_weekends(b.assign(volume=b.volume + 300 * (b.time.dt.hour == 14), **quotes))


@pytest.fixture(scope="module")
def seen(bars):
    return joined.pictures(bars)


@pytest.fixture(scope="module")
def market(bars):
    return net.Market(bars, CPU)


def column(seen, name):
    return seen[0][:, joined.NAMES.index(name)]


def test_weekends_are_gone_and_nothing_else(bars):
    b = made_up(4032, start="2024-01-01")
    kept = joined.without_weekends(b).time.dt.tz_convert("America/New_York")
    lost = b.time[~b.time.isin(joined.without_weekends(b).time)].dt.tz_convert("America/New_York")
    assert lost.min().strftime("%a %H:%M") == "Fri 17:00" and lost.iloc[575].strftime("%a %H:%M") == "Sun 16:55" and len(lost) == 2 * 576
    assert not (kept.dt.dayofweek == 5).any()


def test_the_picture_is_the_same_when_the_future_is_cut_away(bars, seen):
    x, s, _ = seen
    for cut in (len(bars) - 1, len(bars) - 7, len(bars) - 1000, len(bars) - 20011):
        early, shapes, _ = joined.pictures(bars.iloc[:cut])
        np.testing.assert_array_equal(early[-3:], x[cut - 3 : cut])
        np.testing.assert_array_equal(shapes[:, -3:], s[:, cut - 3 : cut])


def test_upside_down_is_the_picture_of_one_over_the_price(bars, seen):
    x, s, charts = seen
    f = bars.assign(open=1 / bars.open, close=1 / bars.close, high=1 / bars.low, low=1 / bars.high)
    y, r, _ = joined.pictures(f)
    first = joined.first_ready(x, charts, net.LENGTH)
    np.testing.assert_allclose(joined.turned(x, joined.NAMES_TURNED)[first:], y[first:], atol=2e-4)
    np.testing.assert_allclose(joined.turned(s, joined.SHAPE_TURNED)[:, first:], r[:, first:], atol=2e-4)


def test_h1_and_h4_numbers_match_a_slow_calculation_at_the_same_moment(bars, seen):
    """RSI on H1 and the EMA on H4 in one picture are what a trader would read off both charts at that minute."""
    x = seen[0]
    for i in (90001, 90007, 101000):
        past = bars.iloc[: i + 1]
        h1 = past.groupby(past.time.dt.floor("1h")).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
        c, up, down = np.log(h1.c.to_numpy()), 0.0, 0.0
        for n in range(1, len(c)):
            move = c[n] - c[n - 1]
            up, down = (13 * up + max(move, 0)) / 14, (13 * down + max(-move, 0)) / 14
        assert x[i, joined.NAMES.index("rsi_h1")] == pytest.approx((up - down) / (up + down), abs=1e-5)
        local = past.time.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta("7h")
        h4 = past.groupby(local.dt.floor("4h")).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
        c, h, low = (np.log(h4[k].to_numpy()) for k in ("c", "h", "l"))
        ema, atr = c[0], h[0] - low[0]
        atr = max(h[0], c[0]) - min(low[0], c[0])
        for n in range(1, len(c)):
            if n < len(c) - 1:  # the range of the bar being formed is not used
                atr = (13 * atr + max(h[n], c[n - 1]) - min(low[n], c[n - 1])) / 14
            ema += (c[n] - ema) * 2 / 51
        assert x[i, joined.NAMES.index("ema50_h4")] == pytest.approx(np.arcsinh((c[-1] - ema) / atr), abs=1e-4)


def test_levels_are_those_of_finished_days_and_weeks(bars, seen):
    i = 100003
    local = bars.time.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta("7h")
    day, week, atr = local.dt.floor("D"), local.dt.to_period("W-SUN"), seen[2][2].atr[i]
    before = bars[day == day[day < day[i]].max()]
    last_week = bars[week == week[i] - 1]
    today = bars[(day == day[i]) & (np.arange(len(bars)) <= i)]
    c = np.log(bars.close[i])
    for name, price in (("yesterday_high", before.high.max()), ("yesterday_low", before.low.min()), ("last_week_high", last_week.high.max()), ("last_week_low", last_week.low.min()),
                        ("today_high", today.high.max()), ("today_low", today.low.min())):
        assert column(seen, "above_" + name)[i] == pytest.approx(np.arcsinh((c - np.log(price)) / atr), abs=1e-4), name


def test_a_holiday_stub_is_never_yesterday():
    number = np.repeat([0, 1, 2], [276, 20, 276])
    high, low = joined._earlier(number, np.r_[np.full(276, 5.0), np.full(20, 9.0), np.full(276, 1.0)], np.zeros(572), 100)
    assert np.isnan(high[0]) and high[300] == 5.0


def test_a_swing_is_known_two_bars_after_its_top():
    np.testing.assert_array_equal(joined.swings(np.array([1, 2, 5, 3, 2, 4, 6.0]))[2:], [np.nan, np.nan, 5, 5, 5])


def test_unusual_volume_forgets_the_hour_that_is_always_busy(bars):
    v = joined.unusual_volume(bars, bars.time.dt.tz_convert("America/New_York"))
    busy = (bars.time.dt.hour == 14).to_numpy()
    summer = bars.time.dt.month.isin([5, 6, 7]).to_numpy() & (np.arange(len(bars)) > 30000)
    assert abs(v[busy & summer].mean() - v[~busy & summer].mean()) < 0.1


def test_steps_end_now_on_every_chart_and_rise(market):
    t = torch.tensor([market.first, market.first + 5, len(market.close) - 1])
    at = market.steps(t)
    assert (at[:, :, -1] == t[:, None]).all() and (at.diff(dim=2) > 0).all()
    for j in range(5):  # all but the last are closed bars of their chart
        assert torch.isin(at[:, j, :-1], market.last[j]).all()
        assert (market.number[j][at[:, j]].diff(dim=1) == 1).all()


def test_the_network_is_given_the_picture_itself(market, seen):
    t = torch.tensor([market.first + 33])
    v, at = market.view(t, torch.tensor([0])), market.steps(t)[0]
    i = joined.NAMES.index("rsi_h1")
    for j in range(5):
        given, truth = v[0, j, :, i].numpy(), column(seen, "rsi_h1")[at[j].numpy()]
        assert np.corrcoef(given, truth)[0, 1] > 0.99999
    assert v.shape == (1, 5, net.LENGTH, net.INPUTS) and torch.isfinite(v).all()


@pytest.mark.parametrize("how", [SMALL, FILTER], ids=["attention", "filter"])
def test_the_market_upside_down_gives_the_opposite_forecast(market, how):
    torch.manual_seed(3)
    n = net.fresh(how)
    torch.nn.init.normal_(n.out[1].weight)
    rows = np.arange(market.first, market.first + 5)
    one = net.forecast(n, market, rows)
    market.x, market.s, market.close = market.x.flip(0), market.s.flip(0), -market.close
    two = net.forecast(n, market, rows)
    market.x, market.s, market.close = market.x.flip(0), market.s.flip(0), -market.close
    np.testing.assert_allclose(one, -two, atol=1e-6)
    assert np.abs(one).max() > 1e-3


def test_no_answer_before_a_line_uses_a_price_after_it(bars, market):
    longest = max(net.HORIZONS.values())
    for f in net.folds(bars, market.first, "2013-04-01", "2013-06-01", months=1, before=1):
        assert f.fit[-1] + longest < f.before[0] and f.before[-1] + longest < f.test[0]
        assert bars.time[f.test[0]].day == 1 and bars.time[f.test[0] - 1].month != bars.time[f.test[0]].month


def test_answers_are_the_move_from_the_next_open_in_atr(bars):
    y, atr = net.answers(bars, prices.atr(bars)), prices.atr(bars)
    i = int(np.flatnonzero(np.isfinite(y[:, 3]))[5000])
    for h, n in enumerate(net.HORIZONS.values()):
        assert y[i, h] == pytest.approx(np.clip((bars.close[i + n] - bars.open[i + 1]) / atr[i] / (n / 12) ** 0.5, -3, 3), rel=1e-5)


def test_steps_drawn_while_learning_are_true_steps_in_order(market):
    t = torch.tensor([market.first + 700])
    backs = [torch.tensor([40, 7, 1])] * 5
    some, every = market.steps(t, backs), market.steps(t)
    assert torch.equal(some[0, :, :-1], every[0][:, [63 - 40, 63 - 7, 63 - 1]]) and (some[0, :, -1] == t).all()


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(net, "BATCH", 64)


@pytest.mark.parametrize("how", [SMALL, replace(SMALL, steps=15, noise=0.2, columns=0.1), FILTER], ids=["whole", "blurred", "filter"])
def test_it_learns_a_visible_answer_and_only_from_the_rows_it_is_given(market, quick, how):
    fit, score = np.arange(market.first, market.first + 1500), np.arange(market.first + 2000, market.first + 2200)
    y = np.repeat(market.x[0, :, joined.NAMES.index("rsi_h1")].numpy()[:, None], 4, 1).copy()
    y[::7, 3] = np.nan
    out = net.teach(market, y, fit, 1, how, (1, 9), score)[0]
    assert net.correlation(out[9][:, 2], y[score, 2]) > 0.8
    if how is SMALL:
        other = y.copy()
        other[fit[-1] + 1 :] *= -5
        np.testing.assert_array_equal(out[9], net.teach(market, other, fit, 1, how, (1, 9), score)[0][9])


def test_several_networks_are_the_mean_of_each(market, quick):
    fit, score = np.arange(market.first, market.first + 600), np.arange(market.first + 1000, market.first + 1040)
    y, how = np.repeat(market.x[0, :, 0].numpy()[:, None], 4, 1), replace(FILTER, members=3, sides=True)
    out, net_, unit, _ = net.teach(market, y, fit, 2, how, (1, 2), score)
    each = [net.teach_one(market, y, fit, 200 + m, how, (1, 2), score)[0][2] for m in range(3)]
    np.testing.assert_allclose(out[2], np.mean(each, 0), rtol=1e-6)
    np.testing.assert_allclose(net.forecast(net_, market, score) * unit, out[2], atol=1e-6)
    assert not np.allclose(each[0], each[1])


def test_the_filter_reads_the_place_in_time_and_every_chart(market):
    torch.manual_seed(4)
    n = net.fresh(FILTER)
    torch.nn.init.normal_(n.out[1].weight)
    v = market.view(torch.tensor([market.first + 50]), torch.tensor([0]))
    at = v.clone().requires_grad_()
    n.eval()(at).sum().backward()
    assert (at.grad.abs().sum(-1) > 0).all() and at.grad.shape == (1, 5, net.LENGTH, net.INPUTS)  # every step of every chart reaches the answer
    assert not torch.allclose(n(v), n(net.spoiled("BACKWARDS")(v)))
    with pytest.raises(Exception, match="FILTER_NEEDS_ALL_STEPS"):
        net.fresh(replace(FILTER, steps=31))


def test_noise_and_lost_numbers_never_touch_the_age_and_the_chart(market):
    v = market.view(torch.arange(market.first, market.first + 8), torch.zeros(8, dtype=torch.long))
    w = net.blurred(v, replace(SMALL, noise=0.5, columns=0.3), torch.Generator().manual_seed(1))
    assert torch.equal(w[..., net.CONTENT :], v[..., net.CONTENT :]) and 0.2 < (w[..., : net.CONTENT] == 0).float().mean() < 0.4


def test_spoiled_input_loses_only_what_it_should(market):
    v = market.view(torch.tensor([market.first]), torch.tensor([0]))
    for kind, words in joined.GROUPS.items():
        w = net.spoiled(kind)(v)
        gone = [i for i, n in enumerate(joined.NAMES) if n.startswith(words)]
        assert (w[..., gone] == 0).all() and len(gone) in (16, 5, 4, 25)
        rest = [i for i in range(net.INPUTS) if i not in gone]
        assert torch.equal(w[..., rest], v[..., rest])
    n = net.CONTENT
    for kind in ("BACKWARDS", "ONLY_NOW"):  # the present and the ages stay
        w = net.spoiled(kind)(v)
        assert torch.equal(w[:, :, -1], v[:, :, -1]) and torch.equal(w[..., n:], v[..., n:]) and not torch.equal(w, v)
    assert torch.equal(net.spoiled("BACKWARDS")(v)[:, :, 0, :n], v[:, :, -2, :n]) and (net.spoiled("ONLY_NOW")(v)[:, :, :-1, :n] == 0).all()


def test_planted_answers_turn_with_the_market(bars, market):
    y, rows = np.nan_to_num(net.answers(bars, prices.atr(bars))), np.arange(market.first + 1000, len(bars) - 100)
    signal, made = net.planted(bars, y, rows, 0.5)
    assert signal.shape == (len(bars), len(net.PLANTED) + 1) and made.shape == (len(bars), 2) and (signal[rows].std(0) > 0.99).all()
    assert net.correlation(made[rows, 0], signal[rows, -1]) == pytest.approx(0.5, abs=0.05)
    f = bars.assign(open=1 / bars.open, close=1 / bars.close, high=1 / bars.low, low=1 / bars.high)
    assert (np.abs(net.planted(f, y, rows, 0.5)[0] + signal)[rows] < 1e-3).mean() > 0.998


def test_the_planted_order_is_what_the_steps_say(bars, seen, market):
    signal = net.planted(bars, np.random.default_rng(1).normal(size=(len(bars), 4)), np.arange(market.first, len(bars)), 0.5)[0][:, 1]
    rsi = column(seen, "rsi_h1")[market.steps(torch.arange(market.first, market.first + 900))[:, 2].numpy()]  # the last is the present, the one before it is one bar ago
    truth = np.sign(rsi[:, 63 - 32 : 63 - 16].mean(1) - rsi[:, 63 - 56 : 63 - 32].mean(1))
    assert (np.sign(signal[market.first : market.first + 900]) == truth).mean() > 0.995


# the judge


def table(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    year = np.sort(rng.integers(2016, 2027, n))
    size = rng.normal(0, 1, n)
    return pd.DataFrame(dict(size=size, net=size, cost=0.1, week=np.arange(n) // 20, year=year, night=np.arange(n) % 4 == 0))


def test_calls_are_the_surest_tenth_by_the_months_before():
    before = np.linspace(-1, 1, 1001).astype(np.float32)
    np.testing.assert_array_equal(report.called(before, np.array([0.95, -0.95, 0.85, 0.0], np.float32)), [1, -1, 0, 0])


def test_the_rise_is_that_of_the_same_quarter():
    size, quarter = np.array([1.0, 3.0, np.nan, -1.0, -1.0]), np.array([1, 1, 1, 2, 2])
    np.testing.assert_allclose(report.without_rise(size, quarter), [-1, 1, np.nan, 0, 0])


def test_a_steady_rise_in_dollars_leaves_nothing_on_calm_days():
    atr, quarter = np.where(np.arange(1000) % 2, 1.0, 4.0), np.zeros(1000)
    np.testing.assert_allclose(report.without_rise(np.full(1000, 0.7), quarter) / atr, 0, atol=1e-12)


def test_a_week_begins_on_sunday_at_five_in_new_york():
    t = pd.Series(pd.to_datetime(["2024-07-05 20:55", "2024-07-07 21:00", "2024-07-12 20:55", "2024-01-07 22:00", "2024-01-05 21:55"], utc=True))
    w = report.trading_week(t)
    assert w[1] == w[0] + 1 == w[2] and w[3] == w[4] + 1


def test_ranking_shares_places():
    up = np.array([True, False, True, False])
    assert report.ranking(np.zeros(4), up) == 0.5 and report.ranking(np.array([2, 1, 4, 3.0]), up) == 0.75


def test_a_forecaster_that_knows_passes_and_a_guess_fails():
    t, rng = table(), np.random.default_rng(3)
    size, order = t["size"].to_numpy(), dict(low=0.01)
    guess = np.where(rng.random(len(t)) < 0.1, rng.choice([-1, 1], len(t)), 0)
    knows = np.where(np.abs(size) > 1.6, np.sign(size), 0).astype(int)
    good, bad = report.page(knows, size, t), report.page(guess, rng.normal(size=len(t)), t)
    assert good["all"]["right"] == 1.0 and good["all"]["left"] == pytest.approx(good["all"]["move"] - 0.1, abs=1e-3)
    assert good["all"]["move"] == pytest.approx(np.abs(size[knows != 0]).mean(), abs=1e-4) and good["all"]["buys"] > 1.6 < good["all"]["sells"]
    names = ("TREES", "TREES_PLAIN", "JOINED+TREES minus TREES")
    better, worse = (dict.fromkeys(names, report.against(*pair, t)) for pair in ((knows, guess), (guess, knows)))
    assert report.verdict(good, better, order) == dict(DIRECTION=True, BETTER=True, PAYS=True, READS_ORDER=True, ADDS=True, verdict="PASSED")
    assert report.verdict(bad, worse, order)["verdict"] == "FAILED"
    assert report.verdict(good, dict(better, TREES_PLAIN=worse["TREES"]), dict(low=-0.01)) == dict(DIRECTION=True, BETTER=False, PAYS=True, READS_ORDER=False, ADDS=True, verdict="FAILED")
    assert not report.verdict(good, {**better, names[2]: worse["TREES"]}, order)["ADDS"]
    assert report.verdict({k: dict(v, left=-0.01) for k, v in good.items()}, better, order)["verdict"] == "LEAD"
    assert report.verdict({**good, "2022-2024": dict(calls=0)}, better, order)["verdict"] == "FAILED"


def test_against_is_the_difference_in_mean_move():
    t = table()
    a, b = np.where(t.index % 10 == 0, 1, 0), np.where(t.index % 10 == 1, -1, 0)
    for name, (one, two) in report.SPANS.items():
        inside = ((t.year >= one) & (t.year <= two)).to_numpy()
        g = report.against(a, b, t)[name]
        assert g["points"] == pytest.approx(t.net[inside & (a != 0)].mean() + t.net[inside & (b != 0)].mean(), abs=2e-4) and g["low"] < g["points"] < g["high"]


def test_the_fall_of_spoiled_input_is_seen_and_nothing_is_seen_in_none():
    rng, n = np.random.default_rng(5), 6000
    p, week = rng.normal(size=n), np.arange(n) // 20
    size = 0.3 * p + rng.normal(size=n)
    q = 0.5 * p + rng.normal(size=n)
    f = report.fall(p, q, size, week)
    assert f["falls_by"] == pytest.approx(net.correlation(p, size) - net.correlation(q, size), abs=1e-4) and f["low"] > 0
    assert report.fall(p, p, size, week)["low"] == 0 and report.fall(q, p, size, week)["high"] < 0


def test_trees_learn_both_ways_up_or_plain(monkeypatch):
    x, y = np.random.default_rng(1).normal(size=(7000, 3)).astype(np.float32), np.zeros((7000, 4), np.float32)
    y[:, 2] = x[:, 0]
    f = net.Fold("a", np.arange(6000), np.arange(6000, 6500), np.arange(6500, 7000))
    monkeypatch.setitem(report.PLAIN, "first", 0)
    report._SHARED.update(F61=x, F61_TURNED=-x, y=y, size=y)
    p = report.one_tree(("TREES", f, 2, 1))
    assert len(p) == 1000 and np.corrcoef(p, x[6000:, 0])[0, 1] > 0.9 and np.corrcoef(report.one_tree(("TREES_PLAIN", f, 2, 1)), x[6000:, 0])[0, 1] > 0.8
    report._SHARED.update(F61=-x, F61_TURNED=x, y=-y)
    np.testing.assert_allclose(report.one_tree(("TREES", f, 2, 1)), -p, atol=0.05)


def test_the_trees_are_those_of_today():
    assert {k: report.TREES[k] for k in ("learning_rate", "max_depth", "num_leaves", "min_child_samples", "reg_lambda", "subsample", "max_bin")} == dict(learning_rate=0.02, max_depth=6, num_leaves=15, min_child_samples=400, reg_lambda=50.0, subsample=0.7, max_bin=63)
    assert report.TODAY.most_rows == 150000 and report.TODAY.every == 3 and report.PLAIN == dict(first=20000, most_rows=60000, colsample_bytree=0.66, cut=3.0)


def test_forecasts_of_other_code_or_another_choice_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(net, "CHOSEN", ("NOW", 2))
    monkeypatch.setattr(net, "SEEDS", (1,))
    f, d = net.Fold("2016-01-01", np.arange(5), np.arange(10, 15), np.arange(20, 30)), tmp_path / "W_1"
    d.mkdir()
    np.savez(d / "FOLD_2016-01-01_1.npz", before=f.before, test=f.test, some=f.test[::4], p=np.zeros((15, 4)))
    (d / "RUN.json").write_text(json.dumps(dict(source=net.source(), chosen=["NOW", 2])))
    assert list(report.forecasts(tmp_path / "W", [f])[1]) == [("2016-01-01", 1)]
    for change in (dict(source={}), dict(chosen=["NOW", 3])):
        (d / "RUN.json").write_text(json.dumps({**dict(source=net.source(), chosen=["NOW", 2]), **change}))
        with pytest.raises(Exception, match="TAUGHT_WITH_OTHER_CODE"):
            report.forecasts(tmp_path / "W", [f])


def test_july_2026_stays_sealed():
    with pytest.raises(SystemExit, match="SEALED_PRICES"):
        net.ready("2026-07-02", CPU)


def test_horizons_judged_are_one_and_four_hours():
    names = list(net.HORIZONS)
    assert {names[i]: n for n, i in report.JUDGED.items()} == {"1h": "1h", "4h": "4h"} and close_model.HORIZONS["4h"] == 48
