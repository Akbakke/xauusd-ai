import numpy as np
import pandas as pd
import pytest

from gx1.features import market_panel_v1 as mp
from gx1.scripts import fetch_panel_prices_v1 as prices


def manifest(**k):
    return dict(dict(schema=prices.SCHEMA, markets=list(mp.MARKETS), granularity="H1", from_utc="2026-04-10T00:00:00Z", to_utc_exclusive="2026-04-12T00:00:00Z",
                     orders_allowed=False, account_read_allowed=False, spending_allowed=False, fit_allowed=False), **k)


def bars(start="2026-04-10", n=10):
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
    for bad in (dict(markets=["XAU_USD"]), dict(orders_allowed=True), dict(account_read_allowed=True), dict(granularity="M5"), dict(from_utc="2026-06-30T00:00:00Z", to_utc_exclusive="2026-07-01T01:00:00Z")):
        with pytest.raises(ValueError, match="MANIFEST"):
            prices.scope(manifest(**bad))


def test_bad_prices_stop_the_fetch():
    start, stop = prices.scope(manifest())
    hole, crossed = bars(), bars()
    hole.iloc[2, 1], crossed.iloc[3, crossed.columns.get_loc("ask_close")] = np.nan, 1
    for bad in (hole, crossed, bars("2026-04-09"), bars("2026-04-11 20:00")):
        with pytest.raises(ValueError):
            prices.checked(bad, start, stop)
