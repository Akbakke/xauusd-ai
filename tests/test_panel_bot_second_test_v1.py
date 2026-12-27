import numpy as np
import pandas as pd
import pytest

from gx1.audit import panel_bot_second_test_v1 as second
from gx1.features import market_panel_v1 as mp
from gx1.scripts import fetch_panel_prices_v1 as prices


def manifest(**k):
    return dict(dict(schema=prices.SCHEMA, markets=list(mp.MARKETS), granularity="H1", from_utc="2026-10-10T00:00:00Z", to_utc_exclusive="2026-10-12T00:00:00Z",
                     orders_allowed=False, account_read_allowed=False, spending_allowed=False, fit_allowed=False), **k)


def bars(start="2026-10-10", n=10):
    d = pd.DataFrame({k: np.full(n, 10.0) for k in ("open", "high", "low", "close", "volume", *mp.QUOTES)}, index=pd.date_range(start, periods=n, freq="h", tz="UTC", name="time"))
    d[[f"ask_{k}" for k in ("open", "high", "low", "close")]] += 1
    return d


class Client:
    def __init__(self):
        self.asked = []

    def get_candles(self, market, granularity, from_ts, to_ts):
        self.asked.append(market)
        return bars()


def test_only_the_panel_is_asked_for_and_never_twice(tmp_path):
    client = Client()
    got = prices.fetch(manifest(), client, tmp_path / "p")
    assert client.asked == list(mp.MARKETS) == list(got) and got["XAU_USD"]["rows"] == 10
    with pytest.raises(FileExistsError):
        prices.fetch(manifest(), client, tmp_path / "p")
    for bad in (dict(markets=["XAU_USD"]), dict(orders_allowed=True), dict(account_read_allowed=True), dict(granularity="M5")):
        with pytest.raises(ValueError, match="MANIFEST"):
            prices.scope(manifest(**bad))


def test_bad_prices_stop_the_fetch():
    start, stop = prices.scope(manifest())
    hole, crossed = bars(), bars()
    hole.iloc[2, 1], crossed.iloc[3, crossed.columns.get_loc("ask_close")] = np.nan, 1
    for bad in (hole, crossed, bars("2026-10-09"), bars("2026-10-11 20:00")):
        with pytest.raises(ValueError):
            prices.checked(bad, start, stop)


def test_run_is_open_only_for_the_agreed_code_and_manifest():
    def policy(**k):
        return {"panel_bot_v1": {"second_run": dict(dict(status="AUTHORIZED_NOT_RUN", code="c", manifest="m"), **k)}}

    second.permission(policy(), "c", "m", {"manifest": "m"})
    for p, receipt in ((policy(status="CONSUMED"), "m"), (policy(code="x"), "m"), (policy(manifest="x"), "m"), (policy(), "x")):
        with pytest.raises(ValueError, match="SECOND_RUN_NOT_OPEN"):
            second.permission(p, "c", "m", {"manifest": receipt})


def test_verdict_and_direction():
    assert second.verdict(12, 0.05, 95, 1) == "SUPPORTED"
    assert second.verdict(5, 0.05, 95, -6) == second.verdict(5, -0.01, 95, 5) == second.verdict(5, 0.05, 80, 5) == "UNCLEAR"
    assert second.verdict(0, 0.05, 95, 5) == second.verdict(5, 0.05, 40, 5) == "FAILED"
    pairs = np.array([[k, 1.0 if k > 0 else 1.0] for k in (-3, -2, -1, 1, 2, 3, 4, 5, 6, 30)], float)
    assert second.right_way(pairs) == {"all": 70.0, "surest_tenth": 100.0}


def test_four_spreads_open_less_than_three():
    n = 50
    d = dict(atr=np.full(n, 0.01), spread=np.full(n, 0.01), fee={1: np.zeros(n), -1: np.zeros(n)}, open_=np.ones(n, int))
    expected = np.full(n, 0.035 / (0.01 * np.sqrt(12)))
    assert (second.side_for(d, expected, 3) == 1).all() and (second.side_for(d, expected, 4) == 0).all()
