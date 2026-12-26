import numpy as np
import pandas as pd
import pytest

from gx1.audit import market_panel_direction_study_v1 as study
from gx1.audit import trend_portfolio_study_v1 as trend
from gx1.features import market_panel_v1 as mp


def walk(n=9000, seed=1):
    rng = np.random.default_rng(seed)
    c = np.exp(np.cumsum(rng.normal(0, 0.002, n)) + 5)
    o = np.r_[c[0], c[:-1]]
    h, low = np.maximum(o, c) * np.exp(rng.exponential(0.001, n)), np.minimum(o, c) * np.exp(-rng.exponential(0.001, n))
    d = pd.DataFrame(dict(time=pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC"), open=o, high=h, low=low, close=c, volume=rng.integers(1, 90, n)))
    for k in ("open", "high", "low", "close"):
        d[f"bid_{k}"], d[f"ask_{k}"] = d[k] * 0.9999, d[k] * 1.0001
    return d


def test_upside_down_market_gives_the_turned_indicators():
    b = walk()
    f = b.assign(open=1 / b.open, close=1 / b.close, high=1 / b.low, low=1 / b.high)
    assert np.nanmax(np.abs(mp.features(f).to_numpy() - mp.turned(mp.features(b)).to_numpy())) < 1e-4
    assert (mp.first_reach(f, 4, 1.5)[0] == -mp.first_reach(b, 4, 1.5)[0]).all()


def test_indicators_and_atr_do_not_change_when_later_bars_are_added():
    b = walk()
    np.testing.assert_array_equal(mp.features(b).to_numpy()[:7000], mp.features(b.iloc[:7000]).to_numpy())
    np.testing.assert_array_equal(mp.atr(b)[:7000], mp.atr(b.iloc[:7000]))


def test_first_reach_by_hand():
    b = walk(300)
    side, resolved = mp.first_reach(b, 4, 1.5)
    c, h, low, a = np.log(b.close), np.log(b.high), np.log(b.low), mp.atr(b)
    for i in range(100, 290):
        want = 0
        for k in range(i + 1, i + 5):
            up, down = h[k] >= c[i] + 1.5 * a[i], low[k] <= c[i] - 1.5 * a[i]
            if up or down:
                want = 0 if up and down else 1 if up else -1
                break
        assert side[i] == want
    assert not resolved[-4:].any() and resolved[-5]


def test_no_training_outcome_reaches_the_forecast_year():
    b = walk()
    d = dict(years=b.time.dt.year.to_numpy(), now=mp.clock(b) + mp.HOUR_NS, side={"ONE_DAY": np.ones(len(b), int)})
    start = pd.Timestamp("2020-12-01", tz="UTC").value
    r = study.fit_rows(d, "ONE_DAY", start, 2020)
    assert len(r) and r.min() > mp.WARMUP and d["now"][r.max() + 23] < start


def test_runs_take_the_first_call_only():
    rows, side = study.runs(np.array([5, 6, 7, 20, 21]), np.array([1, 1, -1, -1, -1]), 4)
    assert rows.tolist() == [5, 7, 20] and side.tolist() == [1, -1, -1]


def test_financing_signs():
    assert mp.financing("XAU_USD", 1, 2023)[0] == pytest.approx(0.075) and mp.financing("XAU_USD", -1, 2023)[0] == pytest.approx(-0.025)
    assert mp.financing("USD_JPY", 1, 2023)[0] < 0 < mp.financing("USD_JPY", -1, 2023)[0]
    assert mp.financing("WTICO_USD", 1, 2023)[0] == mp.financing("WTICO_USD", -1, 2023)[0] == pytest.approx(0.025)


def closes(n=900):
    rng = np.random.default_rng(3)
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), 0)), pd.bdate_range("2018-01-01", periods=n), ["XAU_USD", "EUR_USD", "WTICO_USD"])


def test_trend_positions_use_the_past_only_and_respect_the_ceiling():
    c = closes()
    on = c.notna()
    full, part = trend.positions(c, trend.signal(c), on), trend.positions(c.iloc[:700], trend.signal(c.iloc[:700]), on.iloc[:700])
    pd.testing.assert_frame_equal(full.iloc[:700], part, check_freq=False)
    assert full.abs().sum(axis=1).max() <= trend.MOST * (1 + trend.SLACK) + 1e-9 and (full.iloc[: trend.DAYS] == 0).all().all()
    assert (trend.positions(c, trend.signal(c), on & False) == 0).all().all()


def test_account_by_hand():
    days = pd.DatetimeIndex(["2023-03-02", "2023-03-03", "2023-03-06"])
    fill = pd.DataFrame({"XAU_USD": [100.0, 110.0, 99.0]}, days)
    held, half = pd.DataFrame({"XAU_USD": [0.0, 1.0, 1.0]}, days), pd.DataFrame({"XAU_USD": [0.001] * 3}, days)
    r, _ = trend.account(held, fill, half)
    assert r.iloc[0] == 0 and r.iloc[1] == pytest.approx(-0.1 - 0.001 - 0.075 * 3 / 365)
