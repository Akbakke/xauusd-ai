"""Leads from other markets: known prices only, the right way round, and a fetcher that cannot ask for sealed prices."""

import numpy as np
import pandas as pd
import pytest

from gx1.scripts import fetch_outside_m5_v1 as fetcher
from gx1.setups import leads


@pytest.fixture(scope="module")
def pair():
    """Gold answers half of each dollar move at once and the rest three bars later."""
    rng, n = np.random.default_rng(4), 9000
    push = rng.standard_t(3, n) * 1e-4
    dollar = np.cumsum(push)
    gold = np.cumsum(-0.8 * (0.5 * push + 0.5 * np.r_[np.zeros(3), push[:-3]]) + rng.normal(0, 3e-5, n))
    return gold, dollar


def test_a_price_is_used_only_after_its_bar_has_closed():
    bars = pd.DataFrame(dict(time=pd.date_range("2025-01-06 10:00", periods=8, freq="5min", tz="UTC")))
    known = pd.Series([1.0, 2.0], pd.DatetimeIndex(["2025-01-06 10:10", "2025-01-06 10:15"], tz="UTC"))
    np.testing.assert_array_equal(leads.seen(known, bars, "10min"), [np.nan, 1, 2, 2, 2, np.nan, np.nan, np.nan])


def test_no_look_ahead(pair):
    gold, dollar = pair
    unit = np.full(len(gold), 2e-4)
    full = {n: leads.lead(gold, dollar, unit, n) for n in (3, 6)}
    apart = leads.divergence(gold, dollar, dollar)
    for cut in (7000, 8111):
        for n, side in full.items():
            np.testing.assert_array_equal(leads.lead(gold[:cut], dollar[:cut], unit[:cut], n), side[:cut])
        np.testing.assert_array_equal(leads.divergence(gold[:cut], dollar[:cut], dollar[:cut]), apart[:cut])


def test_the_weight_does_not_see_the_move_itself(pair):
    gold, dollar = (x.copy() for x in pair)
    before = leads.link(gold, dollar, 3)[0][-1]
    gold[-3:] += 0.05  # inside the newest move
    assert leads.link(gold, dollar, 3)[0][-1] == before
    assert before == pytest.approx(-0.5, abs=0.15)


def test_a_lagging_market_is_found_and_called_the_right_way(pair):
    gold, dollar = pair
    side = leads.lead(gold, dollar, np.full(len(gold), 2e-4), 3)
    at = np.flatnonzero(side[:-3])
    assert len(at) > 100
    assert (side[at] * (gold[at + 3] - gold[at]) > 0).mean() > 0.8  # gold falls when the dollar has risen


def test_divergence_wants_all_three_the_same_way():
    n = 48 * 20
    up = np.cumsum(np.full(n, 1e-4)) + 1e-5 * np.sin(np.arange(n))
    assert leads.divergence(up, up, up)[-1] == 1 and leads.divergence(-up, -up, -up)[-1] == -1
    assert leads.divergence(up, up, -up)[-1] == 0 and leads.divergence(-up, up, up)[-1] == 0


def judged(n=400, over=0.1, r=0.05, same=0.1):
    year = np.repeat([2018, 2023, 2025], n)
    rng = np.random.default_rng(1)
    e = pd.DataFrame(dict(year=year, week=np.arange(3 * n) // 4))
    for k, v in {"1.0_2h|right|over": over, "1.0_2h|right|same": same, "1.0_2h|r": r}.items():
        e[k] = v + rng.normal(0, 0.1, 3 * n)
    return e


@pytest.mark.parametrize("change, direction, money", [({}, "HOLDS", "PAYS"), (dict(over=-0.1), "FAILS", "PAYS"), (dict(same=0.0), "FAILS", "PAYS"), (dict(r=-0.05), "HOLDS", "COSTS_MORE"), (dict(n=140), "TOO_FEW", "TOO_FEW")])
def test_the_locked_demands(change, direction, money):
    got = leads.verdict(judged(**change), 7)
    assert (got["direction"], got["money"]) == (direction, money)


def test_one_bad_epoch_is_enough_to_fail():
    e = judged()
    e.loc[e.year == 2023, ["1.0_2h|right|over", "1.0_2h|r"]] -= 0.2
    got = leads.verdict(e, 7)
    assert (got["direction"], got["money"]) == ("FAILS", "COSTS_MORE")


def test_the_basket_rises_when_the_dollar_does(monkeypatch):
    bars = pd.DataFrame(dict(time=pd.date_range("2025-01-06 10:00", periods=2, freq="5min", tz="UTC")))
    price = {"EUR_USD": [1.1, 1.0], "GBP_USD": [1.3, 1.2], "USD_JPY": [150, 151], "USD_CAD": [1.4, 1.41], "USB10Y_USD": [110, 109], "XAG_USD": [30, 31]}
    def told(m):
        return pd.Series(np.log(price[m]), pd.DatetimeIndex(bars.time) + leads.FIVE)
    monkeypatch.setattr(leads, "outside", told)
    monkeypatch.setattr(leads, "euro", lambda: told("EUR_USD"))
    by, plain = leads.drivers(bars)
    assert all(np.diff(x)[0] > 0 for x in (*by.values(), plain))
    for m in leads.BASKET:
        price[m] = price[m][:1] * 2
    assert np.diff(leads.drivers(bars)[0]["DOLLAR"])[0] == 0


class Fake:
    def __init__(self):
        self.asked = []

    def get_candles_chunked(self, market, size, start, stop):
        self.asked.append((market, size, start, stop))
        t = pd.date_range(start, periods=4, freq="5min", name="time")
        mid = pd.DataFrame({k: 110.0 for k in ("open", "high", "low", "close")}, t)
        return mid.assign(**{f"{s}_{k}": 110.0 + d for s, d in (("bid", -0.01), ("ask", 0.01)) for k in ("open", "high", "low", "close")}, volume=5)


def manifest(tmp_path, **change):
    return dict(schema=fetcher.SCHEMA, granularity="M5", markets=["USB10Y_USD"], from_utc="2015-10-01T00:00:00Z", to_utc_exclusive="2026-07-01T00:00:00Z", orders_allowed=False, account_read_allowed=False, spending_allowed=False,
                data_directory=str(tmp_path / "x")) | change


def test_the_fetcher_asks_for_what_the_manifest_says_and_writes_once(tmp_path):
    client, out = Fake(), tmp_path / "x"
    got = fetcher.fetch(manifest(tmp_path), lambda: client, out)
    first = ("USB10Y_USD", "M5", pd.Timestamp("2015-10-01", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC"))
    assert client.asked == [first] and got["USB10Y_USD"]["rows"] == 4
    more = fetcher.fetch(manifest(tmp_path, markets=["USB10Y_USD", "USD_JPY"]), lambda: client, out)  # goes on where it stopped
    assert client.asked == [first, ("USD_JPY", *first[1:])] and more["USB10Y_USD"] == got["USB10Y_USD"] and set(more) == {"USB10Y_USD", "USD_JPY"}
    (out / "RECEIPT.json").write_text("{}")
    with pytest.raises(ValueError):
        fetcher.fetch(manifest(tmp_path), lambda: client, out)


@pytest.mark.parametrize("change", [dict(to_utc_exclusive="2026-07-02T00:00:00Z"), dict(markets=["XAU_USD"]), dict(markets=[]), dict(granularity="M1"), dict(orders_allowed=True), dict(account_read_allowed=True)])
def test_the_fetcher_refuses_anything_else(tmp_path, change):
    client = Fake()
    with pytest.raises(ValueError):
        fetcher.fetch(manifest(tmp_path, **change), lambda: client, tmp_path / "x")
    assert not client.asked and not (tmp_path / "x").exists()
