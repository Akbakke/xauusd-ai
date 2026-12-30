"""The one sealed run: only agreed code and prices, no hole at the joins, the same settings as version 3, a rule that cannot be bent."""

import numpy as np
import pandas as pd
import pytest

from gx1.scripts import fetch_gold_m5_v1 as prices


def manifest(**k):
    return dict(dict(schema=prices.SCHEMA, market="XAU_USD", granularity="M5", from_utc="2026-03-01T00:00:00Z", to_utc_exclusive="2026-03-03T00:00:00Z",
                     orders_allowed=False, account_read_allowed=False, spending_allowed=False), **k)


def bars(start, n):
    d = pd.DataFrame({k: np.full(n, 10.0) for k in prices.COLUMNS[1:]}, index=pd.date_range(start, periods=n, freq="5min", tz="UTC", name="time"))
    d[[f"ask_{k}" for k in ("open", "high", "low", "close")]] += 1
    return d


class Client:
    def __init__(self, frame):
        self.frame, self.asked = frame, []

    def get_candles_chunked(self, *what):
        self.asked.append(what)
        return self.frame


def test_only_gold_is_asked_for_and_never_twice(tmp_path):
    client = Client(bars("2026-03-01", 20))
    got = prices.fetch(manifest(), client, tmp_path / "p")
    assert [w[:2] for w in client.asked] == [("XAU_USD", "M5")] and got["rows"] == 20
    with pytest.raises(FileExistsError):
        prices.fetch(manifest(), client, tmp_path / "p")
    for bad in (dict(market="XAG_USD"), dict(orders_allowed=True), dict(account_read_allowed=True), dict(granularity="H1"), dict(to_utc_exclusive="2027-03-03T00:00:00Z"), dict(from_utc="2026-06-30T00:00:00Z", to_utc_exclusive="2026-07-01T00:05:00Z")):
        with pytest.raises(ValueError, match="MANIFEST"):
            prices.scope(manifest(**bad))


def test_bad_prices_stop_the_fetch():
    start, stop = prices.scope(manifest())
    hole, crossed = bars("2026-03-01", 9), bars("2026-03-01", 9)
    hole.iloc[2, hole.columns.get_loc("bid_low")], crossed.iloc[3, crossed.columns.get_loc("ask_close")] = np.nan, 1
    for bad in (hole, crossed, bars("2026-02-28", 9), bars("2026-03-02 23:30", 9)):
        with pytest.raises(ValueError):
            prices.checked(bad, start, stop)
