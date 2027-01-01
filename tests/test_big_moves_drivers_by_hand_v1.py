"""The driver study counted once more in another way: every market's side, every sign, context and table, what is tried and how, and the files of the run. Invented prices with holes only."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gx1.data import checked, outside
from gx1.features import outside_markets_v1 as panel
from gx1.studies import big_moves_drivers_state_v1 as drivers
from gx1.studies import big_moves_drivers_v1 as study
from gx1.studies import big_moves_v1 as moves
from tests.test_big_moves_drivers_v1 import others
from tests.test_big_moves_v1 import BEGIN, FIVE, split
from tests.test_us10y_lead_v1 import market

MIN, DAY = pd.Timedelta("1min"), pd.Timedelta("1D")
CLOCKS = {"LBMA_AM": ("Europe/London", 630), "COMEX_OPEN": ("America/New_York", 500), "LBMA_PM": ("Europe/London", 900), "SETTLEMENT": ("America/New_York", 810)}
M5_GROUPS = {"PAIR": (("NOTE", "EURO"), 2), "TRIO": (("NOTE", "YEN", "SILVER"), 3), "FOUR": (("NOTE", "EURO", "YEN", "SILVER"), 4), "SIX": (("NOTE", "EURO", "YEN", "SILVER", "POUND", "CANADA"), 6)}
LATER, HOW = ("YEN", "SILVER", "POUND", "CANADA"), ("WITH", "ALONE", "AGAINST")
TEN = ("NOTE", "EURO", "YEN", "SILVER", "PLATINUM", "PALLADIUM", "COPPER", "STOCKS", "OIL", "BRENT")
KINDS = {"NEWS": set(outside.EVENTS), "NUMBERS": {"cpi", "gdp", "nfp", "ppi", "retail"}} | {k.upper(): {k} for k in ("cpi", "fomc", "gdp", "nfp", "ppi", "retail")}


def dense():
    """Releases on three of four days: most at 08:30, the Fed 14:00, some where the euro has no price five minutes later, and some with no gold two hours later."""
    rows = []
    for i, d in enumerate(pd.date_range("2011-12-05", "2012-05-25", freq="B")):
        kind = outside.EVENTS[i % 6]
        hour = "16:10" if i % 9 == 4 else "14:00" if kind == "fomc" else "08:35" if i % 5 == 2 else "08:30"
        rows += [(pd.Timestamp(f"{d.date()} {hour}", tz="America/New_York").tz_convert("UTC"), k) for k in ((kind, "gdp") if kind == "nfp" else (kind,))] if i % 4 else []
    return pd.DataFrame(rows, columns=["release_utc", "event"])


@pytest.fixture(scope="module")
def rough():
    """Gold with single bars and whole hours missing, silver without the New York afternoon, stocks open by day only, and a VIX that is away for two weeks."""
    bars, note = market(seed=4)
    o, rng = others(bars, note), np.random.default_rng(8)
    gone = np.r_[rng.choice(np.arange(3000, len(bars)), 60, replace=False), (rng.choice(np.arange(3000, len(bars) - 20), 8, replace=False)[:, None] + np.arange(12)).ravel()]
    def cut(x, k, keep):
        return x | {k: x[k][keep(x[k].index)]}
    o = drivers.Outside(cut(o.five, "SILVER", lambda i: (i.hour < 18) | (i.hour > 19)), cut(cut(o.hourly, "STOCKS", lambda i: i.hour >= 8), "OIL", lambda i: (i < "2012-03-01") | (i > "2012-03-08")), cut(o.daily, "VIX", lambda i: (i < "2012-02-01") | (i > "2012-02-15")), dense())
    bars = bars.drop(index=np.unique(gone)).reset_index(drop=True)
    t = split(moves.tape(bars, BEGIN))._replace(least_weeks=3)
    return SimpleNamespace(bars=bars, o=o, t=t, m={w: moves.moves(t, w) for w in moves.WINDOWS}, s=drivers.read(t, o), ends=pd.DatetimeIndex(bars.time) + FIVE, close=bars.close.to_numpy(), prices={k: v.reindex(pd.DatetimeIndex(bars.time) + FIVE, method="ffill", tolerance=20 * MIN).to_numpy() for k, v in o.five.items()})


def signs(v, limit=1e-300):
    return np.where(np.abs(v) >= limit, np.sign(v), 0)


def clocks(ends):
    return {k: (ends.tz_convert(zone).hour * 60 + ends.tz_convert(zone).minute).to_numpy() - at for k, (zone, at) in CLOCKS.items()}


def days_of(ends, releases):
    """A number 08:30, a Thursday without one, or neither."""
    due, ny = {d.date() for d in releases.release_utc.dt.tz_convert("America/New_York") if (d.hour, d.minute) == (8, 30)}, ends.tz_convert("America/New_York")
    early, thursday = np.array([d in due for d in ny.date]), ny.day_name() == "Thursday"
    return dict(NEWS_DAY=early, CLAIMS_DAY=thursday & ~early, QUIET_DAY=~(thursday | early))


def value(x, ends, when):
    """What was known exactly then."""
    return pd.Series(np.asarray(x, float), ends).reindex(when).to_numpy()


def usual_and_even(ends, v, n):
    s, clock = pd.Series(v), pd.Series(ends)
    move = (s - s.shift(n)).where(clock - clock.shift(n) == n * FIVE)
    usual = move.abs().shift(n).rolling(5520, min_periods=2760).mean()
    return usual.to_numpy(), (move / usual).to_numpy()


def same(got, want):
    assert set(got) == set(want), set(got) ^ set(want)
    for k, v in want.items():
        np.testing.assert_array_equal(np.nan_to_num(np.asarray(got[k], float)), np.nan_to_num(np.asarray(v, float)), err_msg=k)


def rows_alike(got, want, key):
    """Two tables with the same rows and the same numbers."""
    got, want = (pd.DataFrame(x).set_index(key).sort_index() for x in (got, want))
    assert len(want) and got.index.equals(want.index) and set(want) == set(got), (len(got), len(want), set(got) ^ set(want))
    for k in want:
        np.testing.assert_allclose(got[k].to_numpy(float), want[k].to_numpy(float), rtol=1e-6, atol=1e-9, err_msg=k)


def group(x, gold, members, enough, name, span):
    """The signs of a group from the moves in their usual size."""
    v = np.array([x[k] for k in members])
    known, up, down, way = np.isfinite(v).all(0), (v > 0).sum(0), (v < 0).sum(0), signs(gold, 1.5)
    one = np.where(known & (up >= enough), 1, np.where(known & (down >= enough), -1, 0))
    along, other = np.where(way == 1, up, down), np.where(way == 1, down, up)
    return {f"{name}_{span}": one, f"{name}_{span}_CLEAR": np.where(np.mean(np.abs(v), 0) >= 1.5, one, 0), f"{name}_{span}_GOLD_NOT": np.where(signs(gold, 0.5) == 0, one, 0) * np.isfinite(gold), f"{name}_{span}_OTHER_WAY": np.where(signs(gold, 0.5) == -one, one, 0),
            f"GOLD_{span}_WITH_{name}": np.where(known & (along >= enough), way, 0), f"GOLD_{span}_ALONE_{name}": np.where(known & (along < len(members) / 2), way, 0), f"GOLD_{span}_AGAINST_{name}": np.where(known & (other > len(members) / 2), way, 0)}


def alone(x, gold, k, span):
    clear = signs(x[k], 1.5)
    return {f"{k}_{span}": signs(x[k]), f"{k}_{span}_CLEAR": clear, f"{k}_{span}_FIRST": np.where(signs(gold, 0.5) == 0, clear, 0) * np.isfinite(gold), f"{k}_{span}_OTHER_WAY": np.where(signs(gold, 0.5) == -clear, clear, 0)}


# Which way is up for gold


def test_every_market_is_read_from_its_own_file_and_turned_to_be_up_for_gold(monkeypatch):
    time, asked = pd.date_range("2012-01-01", "2012-12-31", freq="D", tz="UTC"), []
    def file(name, size):
        return pd.Series(size + np.arange(len(time)) * 1e-3, time)
    names = ["USB10Y_USD", "EUR_USD", "USD_JPY", "XAG_USD", "GBP_USD", "USD_CAD", "XPT_USD", "XPD_USD", "XCU_USD", "SPX500_USD", "WTICO_USD", "BCO_USD", "VIXCLS", "DFII10"]
    size = {k: 1 + i for i, k in enumerate(names)}
    monkeypatch.setattr(outside, "notes", lambda: file("USB10Y_USD", size["USB10Y_USD"]))
    monkeypatch.setattr(outside, "euro", lambda first=2015: asked.append(first) or file("EUR_USD", size["EUR_USD"]))
    monkeypatch.setattr(outside, "five_minute", lambda k: file(k, size[k]))
    monkeypatch.setattr(outside, "daily", lambda k: file(k, size[k]))
    monkeypatch.setattr(outside, "events", dense)
    monkeypatch.setattr(panel, "load", lambda k: (file(k, size[k]), "sum"))
    o = drivers.load()
    falls = {"USD_JPY", "USD_CAD", "SPX500_USD", "DFII10"}  # a dearer dollar, dearer stocks and a higher real yield are read as down for gold
    want = dict(five=dict(NOTE="USB10Y_USD", EURO="EUR_USD", YEN="USD_JPY", SILVER="XAG_USD", POUND="GBP_USD", CANADA="USD_CAD"), daily=dict(VIX="VIXCLS", REAL_YIELD="DFII10"),
                hourly=dict(NOTE="USB10Y_USD", EURO="EUR_USD", YEN="USD_JPY", SILVER="XAG_USD", PLATINUM="XPT_USD", PALLADIUM="XPD_USD", COPPER="XCU_USD", STOCKS="SPX500_USD", OIL="WTICO_USD", BRENT="BCO_USD"))
    for part, markets in want.items():
        got = getattr(o, part)
        assert set(got) == set(markets)
        for k, name in markets.items():
            begins = pd.Timestamp("2012-05-02", tz="UTC") if k in ("PLATINUM", "PALLADIUM") else time[0]
            pd.testing.assert_series_equal(got[k], (-1 if name in falls else 1) * file(name, size[name])[begins:], check_freq=False)
    assert asked == [2010] and len(o.releases) == len(dense()) and study.START == pd.Timestamp("2011-12-01", tz="UTC")


# Every sign, by hand


def test_every_fixed_time_sign_on_every_bar(rough):
    ends, atr, want = rough.ends, rough.t.atr, {}
    def at(when):
        return value(rough.close, ends, when)
    for k, v in clocks(ends).items():
        fixed = ends - v * MIN
        into = {n: (at(fixed) - at(fixed - n * MIN)) / atr for n in (30, 60)}
        first = {n: np.where(np.isin(v, (n, n + 5, n + 10)), signs((at(fixed + n * MIN) - at(fixed)) / atr, least), 0) for n, least in ((5, 0.1), (15, 0.25))}
        want |= {f"UP_HOUR_BEFORE_{k}": v == -60, f"UP_AFTER_{k}": np.isin(v, (0, 5, 10, 15)), f"FIRST_5M_AFTER_{k}": first[5], f"FIRST_15M_AFTER_{k}": first[15]}
        want |= {f"INTO_{k}_{n}M{end}": np.where(np.isin(v, (0, 5, 10, 15)), signs(into[n], least), 0) for n, end, least in ((30, "", 0.25), (30, "_CLEAR", 0.75), (60, "", 0.25), (60, "_CLEAR", 1.0))}
        pushed = signs(into[30], 0.25)
        want |= {f"GOES_ON_AFTER_{k}": np.where((pushed != 0) & (pushed == first[15]), first[15], 0), f"TURNS_AFTER_{k}": np.where((pushed != 0) & (pushed == -first[15]), first[15], 0)}
        if k == "COMEX_OPEN":
            want["FROM_0820_TO_0830"] = np.where(v == 10, signs((at(fixed + 10 * MIN) - at(fixed)) / atr, 0.1), 0)
    for k in ("INTO_COMEX_OPEN_30M", "FIRST_5M_AFTER_COMEX_OPEN", "FROM_0820_TO_0830"):
        want |= {f"{k}_{kind}": np.where(on, want[k], 0) for kind, on in days_of(ends, rough.o.releases).items()}
    strikes = {k for k in rough.s.sides["FIXED_TIMES"] if k.startswith(("CROSSED", "TOWARDS", "TURNED"))}
    assert strikes == {f"{a}_{n}{b}" for a in ("CROSSED", "TOWARDS", "TURNED") for n in (50, 100) for b in ("", "_AT_FIXED_TIME")}
    same({k: v for k, v in rough.s.sides["FIXED_TIMES"].items() if k not in strikes}, want)
    assert min(np.abs(v).sum() for v in want.values()) > 3


def test_every_market_sign_on_every_bar(rough):
    ends, gold = rough.ends, np.log(rough.close)
    far = signs((gold - value(gold, ends, ends - 60 * MIN)) * rough.close / rough.t.atr, 2)
    got, want = rough.s.sides["MARKETS"] | {k: v for k, v in rough.s.sides["MARKETS_FROM_2016"].items() if "AFTER_" not in k}, {}
    for span, n in (("5M", 1), ("15M", 3), ("60M", 12)):
        x = {k: usual_and_even(ends, v, n)[1] for k, v in rough.prices.items()}
        own = usual_and_even(ends, gold, n)[1]
        for k in x:
            want |= alone(x, own, k, span)
        for k, (members, enough) in M5_GROUPS.items():
            want |= group(x, own, members, enough, k, span)
    for k in M5_GROUPS:
        want |= {f"GOLD_2ATR_{how}_{k}": np.where(far == want[f"GOLD_60M_{how}_{k}"], far, 0) for how in HOW}
    same(got, want)
    assert set(rough.s.sides["MARKETS"]) == {k for k in want if "PAIR" in k or k.startswith(("NOTE", "EURO"))} and (far != 0).sum() > 60
    assert min(np.abs(want[f"GOLD_2ATR_WITH_{k}"]).sum() for k in M5_GROUPS) > 5 and np.isnan(rough.prices["SILVER"][ends.hour == 19]).any()


def test_every_hourly_and_daily_sign_on_every_bar(rough):
    full, want = rough.ends[rough.ends.minute == 0], {}
    def newest(v, when, oldest):
        return v.reindex(when, method="ffill", tolerance=pd.Timedelta(oldest)).to_numpy()
    for n, oldest in ((1, "3h"), (4, "3h"), (24, "3D")):
        move = {k: pd.Series(newest(v, full, "3h") - newest(v, full - pd.Timedelta(hours=n), oldest)) for k, v in (rough.o.hourly | {"GOLD": pd.Series(np.log(rough.close), rough.ends)}).items()}
        x = {k: (v / v.abs().shift(n).rolling(480, min_periods=240).mean()).to_numpy() for k, v in move.items()}
        for k in TEN:
            want |= alone(x, x["GOLD"], k, f"{n}H")
        for k, (members, enough) in {"TRIO": M5_GROUPS["TRIO"], "FOUR": M5_GROUPS["FOUR"], "MOST": (TEN, 8)}.items():
            want |= group(x, x["GOLD"], members, enough, k, f"{n}H")
    for k in ("VIX", "REAL_YIELD"):
        for name, n in (("DAY", 1), ("WEEK", 5)):
            move = rough.o.daily[k] - rough.o.daily[k].shift(n)
            v = newest(move / move.abs().shift(n).rolling(20).mean(), full, "5D")
            want |= {f"{k}_{name}": signs(v), f"{k}_{name}_CLEAR": signs(v, 1.5)}
    got = rough.s.sides["HOURS"]
    assert all(not v[rough.ends.minute != 0].any() for v in got.values())
    same({k: v[rough.ends.minute == 0] for k, v in got.items()}, want)
    assert min(np.abs(want[k]).sum() for k in ("MOST_1H", "MOST_24H", "GOLD_4H_WITH_MOST", "GOLD_24H_ALONE_MOST", "STOCKS_24H_FIRST", "OIL_4H_CLEAR", "VIX_WEEK_CLEAR")) > 3


def since_and_until(ends, due):
    due = pd.DatetimeIndex(sorted(set(due)))
    return [np.asarray(sign * (ends - pd.DatetimeIndex(pd.Series(due, due).reindex(ends, method=how))) / MIN) for sign, how in ((1, "ffill"), (-1, "bfill"))]


def test_minutes_from_and_to_a_release(rough):
    r = rough.o.releases
    for kinds in (outside.EVENTS, ("nfp",), ("gdp", "fomc")):
        for got, want in zip(drivers.release_clock(rough.t, r, kinds), since_and_until(rough.ends, r.release_utc[r.event.isin(kinds)])):
            np.testing.assert_array_equal(got, np.nan_to_num(want, nan=1e6))
            assert (got == 0).sum() == r.release_utc[r.event.isin(kinds)].isin(rough.ends).groupby(r.release_utc).first().sum() > 10
    assert all((v == 10**6).all() for v in drivers.release_clock(rough.t, r.iloc[:0], outside.EVENTS))


def test_every_answer_to_a_release_on_every_bar(rough):
    ends, r, want, prices = rough.ends, rough.o.releases, {}, {"GOLD": rough.close} | rough.prices
    usual = {(k, m): usual_and_even(ends, v, k // 5)[0] for k in (5, 15) for m, v in prices.items()}
    def all_of(went, names):
        return np.where([len(set(v)) == 1 for v in zip(*(went[m] for m in names))], went[names[0]], 0)
    for name, kinds in KINDS.items():
        s, wait = since_and_until(ends, r.release_utc[r.event.isin(kinds)])
        came = ends - np.nan_to_num(s, nan=5e5) * MIN
        pre = signs((value(rough.close, ends, came) - value(rough.close, ends, came - 60 * MIN)) / rough.t.atr, 0.25)
        want |= {f"UP_HOUR_BEFORE_{name}": wait == 60, f"UP_AFTER_{name}": s == 0, f"PRE_{name}": np.where(s == 0, pre, 0)}
        for k in (5, 15):
            move = {m: np.where(s == k, v - value(v, ends, came), np.nan) for m, v in prices.items()}
            went, first = {m: signs(v) for m, v in move.items()}, f"{k}M_AFTER_{name}"
            want |= {f"{m}_{first}": went[m] for m in prices if name in ("NEWS", "NUMBERS") or m in ("GOLD", "NOTE", "EURO")} | {f"GOLD_NOTE_EURO_{first}": all_of(went, ("GOLD", "NOTE", "EURO"))}
            if name in ("NEWS", "NUMBERS"):
                pair, four, gold = all_of(went, ("NOTE", "EURO")), all_of(went, ("NOTE", "EURO", "YEN", "SILVER")), went["GOLD"]
                want |= {f"{m}_{first}_CLEAR": signs(move[m] / usual[k, m], 3) for m in ("NOTE", "EURO")} | {f"GOLD_{first}_CLEAR": signs(move["GOLD"] / rough.t.atr, 0.5), f"PAIR_{first}": pair, f"PAIR_{first}_GOLD_NOT": np.where(pair != gold, pair, 0)}
                want |= {f"GOLD_{first}_AS_BEFORE": np.where(gold == pre, gold, 0), f"GOLD_{first}_NOT_AS_BEFORE": np.where(gold == -pre, gold, 0), f"FOUR_{first}": four, f"GOLD_AND_FOUR_{first}": np.where(four == gold, four, 0), f"FOUR_{first}_GOLD_NOT": np.where(four != gold, four, 0)}
    later = {k: v for k, v in rough.s.sides["MARKETS_FROM_2016"].items() if "AFTER_" in k}
    assert set(later) == {f"{m}_{k}M_AFTER_{kind}{b}" for kind in ("NEWS", "NUMBERS") for k in (5, 15) for m, b in (("YEN", ""), ("SILVER", ""), ("POUND", ""), ("CANADA", ""), ("FOUR", ""), ("GOLD_AND_FOUR", ""), ("FOUR", "_GOLD_NOT"))}
    same(rough.s.sides["NEWS"] | later, want)
    assert min(np.abs(want[k]).sum() for k in want if k.endswith("_NEWS") or "AFTER_NEWS_" in k and "CLEAR" not in k) > 1 and np.abs(want["NOTE_15M_AFTER_NEWS_CLEAR"]).sum() > 1


def test_every_context_and_time_on_every_bar(rough):
    ends, t, s, want, clock = rough.ends, rough.t, rough.s, {}, clocks(rough.ends)
    for k, v in clock.items():
        want |= {f"{k} {a:+d} TO {a + 10:+d}": np.isin(v, (a, a + 5, a + 10)) for a in (-60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90, 105, 120)}
    want["SETTLEMENT 13:00 TO 13:35"] = np.isin(ends.tz_convert("America/New_York").strftime("%H:%M"), [f"13:{k:02}" for k in range(0, 40, 5)])
    ten, fix = np.isin(ends.tz_convert("America/New_York").strftime("%H:%M"), ("10:00", "10:05", "10:10")), np.isin(ends.tz_convert("Europe/London").strftime("%H:%M"), ("15:00", "15:05", "15:10"))
    want |= {"NEW_YORK_10:00 WITHOUT THE FIX": ten & ~fix, "LBMA_PM NOT AT NEW_YORK_10:00": fix & ~ten}
    assert s.clock == tuple(want) and len(want) == 55 and 20 < (ten & ~fix).sum() < 60 and 20 < (fix & ~ten).sum() < 60
    r = rough.o.releases
    for name, kinds in KINDS.items():
        since, wait = since_and_until(ends, r.release_utc[r.event.isin(kinds)])
        want |= {f"HOUR_BEFORE_{name}": (wait > 0) & (wait <= 60), f"HOUR_AFTER_{name}": (since >= 0) & (since < 60), f"SECOND_HOUR_AFTER_{name}": (since >= 60) & (since <= 120)}
        if name == "NEWS":
            time = {f"BEFORE_{k}": (v < 0) & (v >= -60) for k, v in clock.items()} | {f"AFTER_{k}": (v >= 0) & (v <= 60) for k, v in clock.items()} | dict(BEFORE_NEWS=(wait > 0) & (wait <= 60), AFTER_NEWS=(since > 0) & (since <= 120))
            np.testing.assert_array_equal(s.fields.since_news, np.where(since <= 240, since, 240))
    same(s.time, time)
    want |= {f"COMEX_OPEN_{k}": v & (clock["COMEX_OPEN"] >= 0) & (clock["COMEX_OPEN"] <= 60) for k, v in days_of(ends, r).items()} | {f"{a}_{n}{b}": s.sides["FIXED_TIMES"][f"{a}_{n}{b}"] != 0 for a in ("CROSSED", "TOWARDS", "TURNED") for n in (50, 100) for b in ("", "_AT_FIXED_TIME")}
    for k, v in clock.items():
        fixed = ends - v * MIN
        size = np.nan_to_num(np.abs(value(rough.close, ends, fixed) - value(rough.close, ends, fixed - 30 * MIN)) / t.atr)
        want |= {f"PUSHED_INTO_{k}": np.isin(v, (0, 5, 10, 15)) & (size >= 0.75), f"CALM_INTO_{k}": np.isin(v, (0, 5, 10, 15)) & (size < 0.25)}
        np.testing.assert_array_equal(s.fields[f"since_{k.lower()}"], v)
    for span, n in (("5M", 1), ("15M", 3), ("60M", 12)):
        x = {k: usual_and_even(ends, v, n)[1] for k, v in ({"GOLD": np.log(rough.close)} | rough.prices).items()}
        for k, v in x.items():
            np.testing.assert_allclose(s.fields[f"{k.lower()}_{span.lower()}"], v, rtol=1e-6, atol=1e-9)
        for k, (members, enough) in M5_GROUPS.items():
            g = group(x, x["GOLD"], members, enough, k, span)
            least, most = np.min([x[q] for q in members], 0), np.max([x[q] for q in members], 0)  # empty when one is
            want |= {f"{k}_{span}_AGREES": (least > 0) | (most < 0), f"{k}_{span}_OPPOSITE": (least < 0) & (most > 0), f"{k}_{span}_STILL": (least == 0) & (most >= 0) | (most == 0) & (least <= 0), f"{k}_{span}_AGREES_CLEAR": g[f"{k}_{span}_CLEAR"] != 0} | {q: g[q] != 0 for q in g if q.startswith("GOLD")}
    for k, way in (("VIX", 1), ("REAL_YIELD", -1)):
        quoted = way * rough.o.daily[k]
        place = pd.Series([np.nan if i < 199 else np.mean(quoted.iloc[max(i - 249, 0) : i + 1] <= quoted.iloc[i]) for i in range(len(quoted))], quoted.index).reindex(ends, method="ffill", tolerance=5 * DAY)
        want |= {f"{k}_HIGH_THIS_YEAR": place >= 0.8, f"{k}_LOW_THIS_YEAR": place <= 0.2}
    assert 500 < want["VIX_HIGH_THIS_YEAR"].sum() + want["REAL_YIELD_HIGH_THIS_YEAR"].sum() != want["VIX_LOW_THIS_YEAR"].sum() + want["REAL_YIELD_LOW_THIS_YEAR"].sum() > 500
    same(s.context, want)
    back = drivers.turned(s.fields)
    assert list(back) == list(s.fields) and len(back.columns) == 3 * 7 + 5
    for k in back:
        np.testing.assert_array_equal(back[k], s.fields[k] if k.startswith("since") else -s.fields[k])


# What is tried, and how it is told


SIZES = {"FIXED_TIMES": (0, 2, 3), "WITH_MARKETS": (0, 2), "NEWS": (0, 2, 3), "MARKETS": (2, 3), "HOURS": (2, 3), "MARKETS_FROM_2016": (2, 3)}


@pytest.fixture(scope="module")
def tiny(rough):
    """A few signs of each kind: right, wrong, by chance, too rare, and silent in the first epoch. Moves are made twice as large so that there are enough."""
    t, rng, n = rough.t, np.random.default_rng(0), len(rough.t.clock)
    m = {w: v._replace(size=v.size * 2, slow=v.slow * 2) for w, v in rough.m.items()}
    epoch, way = t.epoch[np.maximum(t.week, 0)], np.sign(np.nan_to_num(m[60].size))
    def chance(share):
        return rng.choice((-1, 0, 1), n, p=(share / 2, 1 - share, share / 2)).astype(np.int8)
    def knows(share):
        return np.where(rng.random(n) < share, way, chance(0.5)).astype(np.int8)
    sides = dict(FIXED_TIMES={"UP_HOUR_BEFORE_LBMA_AM": ((way < 0) & (rng.random(n) < 0.3) | (rng.random(n) < 0.1)).astype(np.int8), "UP_AFTER_LBMA_PM": (rng.random(n) < 0.2).astype(np.int8), "INTO_LBMA_PM_30M": chance(0.5), "CROSSED_50": -knows(0.3), "TURNED_50": chance(0.002)},
                 NEWS={"GOLD_5M_AFTER_NEWS": knows(0.1), "UP_AFTER_NEWS": (rng.random(n) < 0.1).astype(np.int8)}, MARKETS={"NOTE_15M": knows(0.2), "EURO_15M": chance(0.8), "PAIR_15M": chance(0.6), "NOTE_5M": chance(0.7)},
                 MARKETS_FROM_2016={"YEN_15M": knows(0.3) * np.int8(1) * (epoch > 0), "YEN_5M_AFTER_NEWS": chance(0.5) * (epoch > 0), "SILVER_15M": chance(0.5) * (epoch != 3)}, HOURS={"NOTE_1H": chance(0.5)})
    sides = {k: {q: v.astype(np.int8) for q, v in g.items()} for k, g in sides.items()}
    s = rough.s._replace(sides=sides, time={"BEFORE_NEWS": rng.random(n) < 0.5, "AFTER_NEWS": rng.random(n) < 0.5}, context={k: rough.s.context[k] for k in ("LBMA_PM +0 TO +10", "PAIR_5M_AGREES", "SIX_5M_OPPOSITE")})
    calls, real = [], moves.luck
    def spy(groups, on, draws, seed):
        calls.append((groups, on, draws, seed, *real(groups, on, draws, seed)))
        return calls[-1][4:]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(moves, "luck", spy)
        found, tables, cases = study.study(t, s, m, draws=300)
    return SimpleNamespace(t=t, m=m, s=s, o=rough.o, found=found, tables=tables, cases=cases, calls=calls, close=rough.close, ends=rough.ends)


def listed(s):
    timed = {k: {n: v for q, w in s.sides[k].items() for n, v in ({q: w} | ({} if "_AFTER_" in q else {f"{q} & {a}": np.where(on, w, 0) for a, on in s.time.items()})).items()} for k in ("MARKETS", "MARKETS_FROM_2016")}
    beside = {f"{k} {how} {p}": np.where(v * s.sides["MARKETS"][p] * sign > 0, v, 0) for k, v in s.sides["FIXED_TIMES"].items() if k[:3] != "UP_" for p in ("NOTE_15M", "EURO_15M", "PAIR_15M") for how, sign in (("WITH", 1), ("AGAINST", -1))}
    return {k: timed.get(k, beside if k == "WITH_MARKETS" else s.sides.get(k)) for k in SIZES}


def slow_score(c, v, e):
    """Points over luck, and points over uncertainty with a week as one observation."""
    here = c.epoch == e
    on, mean = here & (v != 0), c.side[here].mean()
    gain = (v[on] * (c.side[on] - mean)).astype(float)
    weeks = pd.Series(gain - gain.mean()).groupby(c.week[on]).sum()
    return 50 * gain.mean(), gain.mean() / (np.sqrt((weeks**2).sum() * len(weeks) / (len(weeks) - 1)) / len(gain))


def test_what_is_tried_and_every_line_by_a_slow_count(tiny):
    t, names = tiny.t, list(tiny.t.names)
    assert list(tiny.found) == list(tiny.tables) and set(tiny.found) == set(SIZES) and len(tiny.calls) == 6 == len({x[3] for x in tiny.calls}) and {x[2] for x in tiny.calls} == {300}
    assert set(tiny.cases) == {(w, size) for w in (60, 120) for size in (0, 2, 3)} and all((np.abs(tiny.m[w].size[c.row]) > size).all() and len(c.row) == (tiny.m[w].known & (np.abs(tiny.m[w].size) > size)).sum() for (w, size), c in tiny.cases.items())
    told, ways, kept = 0, set(), dict(zip(tiny.found, tiny.calls))
    for family, tries in listed(tiny.s).items():
        these, lines, few = (1, 2, 3) if family == "MARKETS_FROM_2016" else (0, 1, 2, 3), [], {}
        groups, on, _, _, best, lucky = kept[family]
        ceiling, out = max(np.percentile(best, 99.2), 0), tiny.found[family]
        for w in (60, 120):
            for size in SIZES[family]:
                c = tiny.cases[w, size]
                for name, sign in tries.items():
                    v = sign[c.row].astype(int)
                    if min(min(len(set(c.move[(v != 0) & (c.epoch == e)])) - 25, len(set(c.week[(v != 0) & (c.epoch == e)])) - 3) for e in these) < 0:
                        few.setdefault(f"{w} {size}", []).append(name)
                        continue
                    z = [slow_score(c, v, e) for e in these]
                    low, high = min(q for _, q in z), min(-q for _, q in z)
                    way = 1 if low >= high else -1
                    line = dict(window=w, limit=size, name=name if way > 0 else f"DOWN_{name[3:]}" if name[:3] == "UP_" else f"OPPOSITE OF ({name})", of=name, way=way, score=max(low, high), STABLE=max(low, high) > ceiling, lowest_points=min(way * p for p, _ in z), family=family)
                    for e, label in enumerate(names):
                        here = (c.epoch == e) & (v != 0)
                        up, down = here & (v * way > 0), here & (v * way < 0)
                        line |= {f"{k} {label}": 100 * np.mean(x) if len(x) else np.nan for k, x in (("right", v[here] * way == c.side[here]), ("up_right", c.side[up] > 0), ("down_right", c.side[down] < 0), ("says_up", v[here] * way > 0))}
                        line |= {f"points {label}": way * slow_score(c, v, e)[0] if here.any() else np.nan, f"moves {label}": len(set(c.move[here]))}
                    lines.append(line)
        table, want = tiny.tables[family].set_index(["window", "limit", "of"]).sort_index(), pd.DataFrame(lines).set_index(["window", "limit", "of"]).sort_index()
        assert table.index.equals(want.index) and set(table) == set(want) and (table.name == want.name).all() and (table.STABLE == want.STABLE).all() and (table.way == want.way).all() and tiny.tables[family].score.is_monotonic_decreasing, family
        for k in set(want) - {"name", "STABLE", "family"}:
            np.testing.assert_allclose(table[k].to_numpy(float), want[k].to_numpy(float), rtol=1e-4, atol=1e-4, err_msg=k)
        assert out["epochs"] == [names[e] for e in these] and out["tries"] == 2 * len(lines) == 2 * sum(len(g[0].n) for g in groups) and len(groups) == 2 * len(SIZES[family]) and [int(np.flatnonzero(k)[0]) for k in on] == [int(np.flatnonzero(t.epoch == e)[0]) for e in these]
        assert out["in_each"] == {f"{w} {size}": len(want.loc[(w, size)]) if (w, size) in want.index.droplevel(2) else 0 for w in (60, 120) for size in SIZES[family]} and out["ceiling"] == round(float(ceiling), 4)
        assert {k: v for k, v in out["TOO_FEW"].items() if v} == few and out["too_few"] == {k: len(few.get(k, ())) for k in out["in_each"]} and out["over_luck_in_all_epochs_by_luck"] == dict(mean=round(lucky.mean(), 1), top_5_percent=round(np.percentile(lucky, 95), 1))
        assert out["stable"] == want.STABLE.sum() and out["best_score"] == pytest.approx(want.score.max(), abs=1e-3) and out["over_luck_in_all_epochs"] == (want.score > 0).sum()
        told, ways = told + len(lines), ways | {(n.split("_")[0].split(" ")[0], bool(x)) for n, x in zip(want.name, want.STABLE)}
    assert told > 60 and {("DOWN", True), ("OPPOSITE", True), ("NOTE", True), ("YEN", True), ("OPPOSITE", False)} <= ways and "SILVER_15M" in tiny.found["MARKETS_FROM_2016"]["TOO_FEW"]["60 2"] and "TURNED_50" in tiny.found["FIXED_TIMES"]["TOO_FEW"]["60 2"]


def test_the_limits_of_the_study():
    assert study.PERCENT == 99.2 and study.DRAWS == 4000 and study.LUCK == 20 and study.OFFSETS == (-60, -30, -15, -10, -5, 5, 10, 15, 30, 60) and list(study.LAGS) == [-3, -2, -1, 0, 1, 2, 3]
    assert study.SIZES == SIZES and study.THREE == ("MARKETS_FROM_2016",) and study.TIMED == ("MARKETS", "MARKETS_FROM_2016") and study.PARTNERS == ("NOTE_15M", "EURO_15M", "PAIR_15M")
    assert drivers.ANCHORS == {"LBMA_AM": ("london", 10 * 60 + 30), "COMEX_OPEN": ("ny", 8 * 60 + 20), "LBMA_PM": ("london", 15 * 60), "SETTLEMENT": ("ny", 13 * 60 + 30)} and drivers.GROUPS == M5_GROUPS


def test_a_context_must_hold_by_every_count_and_in_every_epoch_it_is_asked(tiny):
    t, m, epoch, rng = tiny.t, tiny.m[60], tiny.t.epoch[np.maximum(tiny.t.week, 0)], np.random.default_rng(2)
    hour = ((t.ny % 1440) // 60 >= 9) & ((t.ny % 1440) // 60 < 13)
    m = m._replace(size=np.where(hour, 2, 0.8) * m.size, slow=np.where(hour, 2, 0.8) * m.slow)  # a third of the day is wild
    wild, calm = np.abs(np.nan_to_num(m.size)) > 3, np.maximum(np.abs(np.nan_to_num(m.size)), np.abs(np.nan_to_num(m.slow))) < 1.5
    context = {"SIX_A": wild & (epoch > 0), "TRIO_A": wild & (epoch < 3), "FOUR_A": calm & (rng.random(len(wild)) < 0.9) & (epoch > 0), "SIX_HOURS": hour, "PAIR_HOURS": hour, "LBMA_PM +0 TO +10": hour, "PAIR_A": calm}
    table = study.when(t, m, tiny.s._replace(context=context, clock=("LBMA_PM +0 TO +10",)), 3.0, 60)
    got = table.groupby("context")[["holds", "epochs"]].agg(["min", "max"])
    want = {"SIX_A": (1, 3), "TRIO_A": (0, 3), "FOUR_A": (-1, 3), "SIX_HOURS": (0, 3), "PAIR_HOURS": (0, 4), "LBMA_PM +0 TO +10": (1, 4), "PAIR_A": (-1, 4)}
    assert {k: tuple(got.loc[k]) for k in want} == {k: (a, a, b, b) for k, (a, b) in want.items()}


# The tables


def test_every_five_minutes_of_the_day_by_hand(tiny):
    t, c, lines = tiny.t, tiny.cases[60, 2], []
    clock, epoch = tiny.ends.tz_convert("America/New_York").strftime("%H:%M"), t.epoch[np.maximum(t.week, 0)]
    size = np.array([np.nan] + [abs(tiny.close[i] - tiny.close[i - 1]) / t.atr[i - 1] if tiny.ends[i] - tiny.ends[i - 1] == FIVE else np.nan for i in range(1, len(clock))])
    top = []
    for k in np.unique(c.move):
        i = c.row[np.flatnonzero(c.move == k)[0]]
        window = [j for j in range(i + 1, i + 13) if j <= tiny.m[60].end[i]]
        top.append(max(window, key=lambda j: abs(tiny.close[j] - tiny.close[j - 1])))
    for e, name in enumerate(t.names):
        ok = np.isfinite(size) & (t.week >= 0) & (epoch == e)
        largest = [j for j in top if epoch[j] == e]
        rows = pd.Series(np.flatnonzero(ok)).groupby(clock[ok]).apply(np.array)
        for k, at in rows.items():
            if len(at) >= 20:
                lines.append(dict(epoch=name, closes=k, bars=len(at), against_mean=size[at].mean() / size[ok].mean(), over_1_atr=100 * (size[at] > 1).mean(), share_of_largest_bars=100 * sum(clock[j] == k for j in largest) / len(largest)))
    rows_alike(study.minutes_of_day(t, tiny.m, tiny.cases, least=20), lines, ["epoch", "closes"])


def moments(t, ends, close, groups):
    """The table of moments, and the intervals of its shares. `groups` gives the rows of the moments, and of those beside them."""
    lines, intervals, epoch = [], [], t.epoch[np.maximum(t.week, 0)]
    spans = dict(pre=(-60, 0), pre_30=(-30, 0), first_5=(0, 5), first_15=(0, 15), hour=(0, 60), two_hours=(0, 120), hour_after_5=(5, 65), two_hours_after_5=(5, 125), hour_after_15=(15, 75))
    def went(rows):
        return {k: (value(close, ends, ends[rows] + b * MIN) - value(close, ends, ends[rows] + a * MIN)) / t.atr[rows] for k, (a, b) in spans.items()}
    def right(x):
        x = x[np.isfinite(x) & (x != 0)]
        return 100 * np.mean(x > 0) if len(x) else np.nan
    def middle(x):
        return np.nanmedian(np.abs(x)) if np.isfinite(x).any() else np.nan
    for name, (rows, beside) in groups.items():
        x, y = went(rows), None if beside is None else went(beside)
        x["clear_pre_30"] = np.where(np.abs(x["pre_30"]) >= 0.75, x["pre_30"], np.nan)
        for e, label in enumerate((*t.names, "ALL")):
            a = np.ones(len(rows), bool) if label == "ALL" else epoch[rows] == e
            line = dict(at=name, epoch=label, times=a.sum(), clear_pushes=np.isfinite(x["clear_pre_30"][a]).sum(), others=0)
            for k in set(spans) - {"hour_after_15"}:
                line[f"middle_{k}"] = middle(x[k][a])
            if beside is not None:
                b = np.ones(len(beside), bool) if label == "ALL" else epoch[beside] == e
                line |= {f"middle_{k}_without": middle(y[k][b]) for k in set(spans) - {"hour_after_15"}} | dict(others=b.sum())
            for k in ("pre", "hour", "two_hours"):
                there = x[k][a][np.isfinite(x[k][a])]
                line |= {f"over_2_atr_{k}": 100 * np.mean(np.abs(there) > 2) if len(there) else np.nan, f"up_{k}": right(there)}
            for k, of in (("pre", "hour"), ("pre", "two_hours"), ("pre_30", "first_15"), ("pre_30", "hour"), ("clear_pre_30", "first_15"), ("clear_pre_30", "hour"), ("first_5", "hour_after_5"), ("first_5", "two_hours_after_5"), ("first_15", "hour_after_15")):
                product = (x[of] * x[k])[a]
                there = np.isfinite(product)
                line[f"{of}_goes_the_way_of_{k}"] = right(product)
                intervals.append((name, label, f"{of}_goes_the_way_of_{k}_95", moves.interval_of_mean(100.0 * (product[there] > 0), t.week[rows][a][there], draws=1000) if there.sum() >= moves.LEAST else [None, None]))
            lines.append(line)
    return lines, intervals


def moments_alike(table, lines, intervals):
    rows_alike(table[[k for k in table if not k.endswith("_95")]], lines, ["at", "epoch"])
    told = table.set_index(["at", "epoch"])
    assert sum(k.endswith("_95") for k in table) == 9 and all(told.loc[(name, label), k] == v for name, label, k, v in intervals) and sum(v[0] is not None for *_, v in intervals) > 9


def test_every_release_and_every_fixed_time_as_one_moment_by_hand(rough, monkeypatch):
    monkeypatch.setattr(moves, "LEAST", 12)
    t, r, ny = rough.t, rough.o.releases, rough.ends.tz_convert("America/New_York")
    there, date, time, busy = t.week >= 0, ny.date, ny.time, {d.date() for d in r.release_utc.dt.tz_convert("America/New_York")}
    free, groups = np.array([d not in busy and d.weekday() != 3 for d in date]), {}
    for name, kinds in ({"ALL_AT_0830": KINDS["NUMBERS"]} | {k: v for k, v in KINDS.items() if k not in ("NEWS", "NUMBERS")}).items():
        rows = np.flatnonzero(rough.ends.isin(set(r.release_utc[r.event.isin(kinds)])) & there)
        hours = set(time[rows])
        groups[name] = rows, np.flatnonzero(free & there & np.array([q in hours for q in time]))
    table = study.at_releases(t, r)
    moments_alike(table, *moments(t, rough.ends, rough.close, groups))
    assert table.others.min() > 0 and table.times[table.epoch == "ALL"].min() > 8
    clock, minute, days = clocks(rough.ends), (ny.hour * 60 + ny.minute).to_numpy(), days_of(rough.ends, r)
    masks = {k: v == 0 for k, v in clock.items()} | {f"COMEX_OPEN_{k}": (minute == 500) & v for k, v in days.items()} | {f"NEW_YORK_08:30_{k}": (minute == 510) & v for k, v in days.items()}
    fix = clock["LBMA_PM"] == 0
    masks |= {"LBMA_PM AT NEW_YORK_10:00": fix & (minute == 600), "LBMA_PM NOT AT NEW_YORK_10:00": fix & (minute != 600), "NEW_YORK_10:00 WITHOUT THE FIX": ~fix & (minute == 600)}
    moments_alike(study.at_fixed_times(t, r), *moments(t, rough.ends, rough.close, {k: (np.flatnonzero(v & there), None) for k, v in masks.items()}))
    assert study.share(np.array([1.0, 0.0, 2.0, np.nan, -1.0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0])) == pytest.approx(200 / 3) and np.isnan(study.share(np.zeros(2), np.ones(2)))


def slow_leads(t, prices, gold):
    """Gold's five minutes beside those of each market up to three bars earlier and later."""
    lines, ends, epoch, year = [], pd.DatetimeIndex(t.clock, tz="UTC"), t.epoch[np.maximum(t.week, 0)], (pd.DatetimeIndex(t.bars.time) + FIVE).year
    own = usual_and_even(ends, gold, 1)[1].clip(-10, 10)
    for k, v in prices.items():
        x = pd.Series(usual_and_even(ends, v, 1)[1].clip(-10, 10))
        beside = {lag: x.shift(-lag).where(pd.Series(ends).shift(-lag) - pd.Series(ends) == lag * FIVE) for lag in range(-3, 4)}
        for name, here in ({name: epoch == e for e, name in enumerate(t.names) if e or k not in LATER} | ({} if k in LATER else {"2011-2012": (epoch == 0) & (year < 2013), "2013-2015": (epoch == 0) & (year > 2012)})).items():
            line = dict(market=k, epoch=name)
            for lag, b in beside.items():
                pair = pd.DataFrame(dict(a=own, b=b))[here & (t.week >= 0)].dropna()
                line |= {f"lag {lag:+d}": pair.a.corr(pair.b) if len(pair) > 1000 else np.nan, "bars": len(pair)}
            lines.append(line)
    return lines


def test_who_moves_before_and_after_by_hand(rough):
    t, gold, rng = rough.t, np.log(rough.close), np.random.default_rng(3)
    wild = np.cumsum(rng.normal(0, 1e-4, len(gold)) + np.where(rng.random(len(gold)) < 0.002, 4e-3, 0)) + np.r_[gold[0], gold[:-1]]  # follows gold one bar later, with jumps of over ten times the usual
    t, prices = t._replace(bars=t.bars.assign(time=t.bars.time + pd.Timedelta("365D"))), {"SILVER": rough.prices["SILVER"], "WILD": wild}  # the first epoch now has the turn of 2012
    table = study.leads(t, prices, gold)
    rows_alike(table, slow_leads(t, prices, gold), ["market", "epoch"])
    table = table[table.market == "WILD"].set_index("epoch")
    assert (table["lag +1"] > 0.5).all() and len(table) == 6 and min(table.bars["2011-2012"], table.bars["2013-2015"]) > 2000


def slow_order(t, c, prices, gold, least):
    """The table of who goes first, one move at a time."""
    lines, n, ends = [], len(t.clock), pd.DatetimeIndex(t.bars.time) + FIVE
    x = {k: (v, *usual_and_even(ends, v, 1)) for k, v in (("GOLD", gold), *prices.items())}
    starts = [np.flatnonzero(c.move == k)[0] for k in np.unique(c.move)]
    def clear(k, i, way):
        return next((j for j in range(-2, 7) if x[k][2][min(max(i + j, 0), n - 1)] * way >= 1.5), None)
    for k, (v, usual, _) in x.items():
        for e, name in enumerate(t.names):
            here = [(c.row[q], c.side[q]) for q in starts if c.epoch[q] == e and np.isfinite(v[c.row[q]]) and np.isfinite(usual[c.row[q]])]
            if len(here) < least or (k in LATER and e == 0):
                continue
            line = dict(market=k, epoch=name, moves=len(here))
            for o in (-60, -30, -15, -10, -5, 5, 10, 15, 30, 60):
                other = [(i, min(max(i + o // 5, 0), n - 1), way) for i, way in here]
                went = np.array([(v[j] - v[i] if o > 0 else v[i] - v[j]) * way / usual[i] for i, j, way in other if ends[j] - ends[i] == o * MIN])
                went = went[np.isfinite(went)]
                line |= {f"same way {o:+d}": 100 * np.mean(went[went != 0] > 0), f"size {o:+d}": went.mean()}
            gone = [(clear("GOLD", i, way), clear(k, i, way), clear(k, i, -way)) for i, way in here]
            gone = [q for q in gone if q[0] is not None]
            line |= dict(clear_before_gold=np.mean([b is not None and b < a for a, b, _ in gone]), clear_with_gold=np.mean([b == a for a, b, _ in gone]), clear_after_gold=np.mean([b is not None and b > a for a, b, _ in gone]), never_clear=np.mean([b is None for _, b, _ in gone]),
                         wrong_way_before_gold=np.mean([w is not None and w < a for a, _, w in gone]))
            lines.append({q: 100 * w if q.startswith(("clear", "never", "wrong")) else w for q, w in line.items()})
    return lines


def slow_clean(t, m, w, sides, prices, least):
    """How straight each large move ran, and the middle one of each group."""
    c, close, lines = moves.case(t, m, w, 2.0), t.bars.close.to_numpy(), []
    end, step = m.end[c.row], np.abs(np.diff(close))
    straight = np.array([abs(close[j] - close[i]) / step[i:j].sum() for i, j in zip(c.row, end)])
    groups = {f"{how}_BEFORE {k} {span}": sides["MARKETS" if k == "PAIR" else "MARKETS_FROM_2016"][f"GOLD_{span}_{how}_{k}"][c.row] * c.side for how in HOW for k in M5_GROUPS for span in ("5M", "15M", "60M")}
    for k, (members, enough) in M5_GROUPS.items():
        went = np.array([(prices[q][end] - prices[q][c.row]) * c.side for q in members])
        known = np.isfinite(went).all(0)
        groups |= {f"WITH_MEANWHILE {k}": known & ((went > 0).sum(0) >= enough), f"ALONE_MEANWHILE {k}": known & ((went > 0).sum(0) < len(members) / 2), f"AGAINST_MEANWHILE {k}": known & ((went < 0).sum(0) > len(members) / 2)}
    for name, v in groups.items():
        for e, label in enumerate(t.names):
            whole, size = c.epoch == e, np.abs(m.size[c.row])
            here = whole & (v != 0)
            if len(set(c.move[here])) >= least and (e or "PAIR" in name):
                lines.append(dict(window=w, group=name, epoch=label, starts=here.sum(), moves=len(set(c.move[here])), share_of_big=100 * here.sum() / whole.sum(), straight=np.median(straight[here]), straight_of_all=np.median(straight[whole]), middle_size=np.median(size[here]), middle_size_of_all=np.median(size[whole]),
                                  went_on=100 * np.mean(v[here] > 0) if "BEFORE" in name else np.nan))
    return lines


def test_how_straight_the_moves_ran_by_hand(tiny, rough, monkeypatch):
    monkeypatch.setattr(moves, "LEAST", 8)
    for w in (60, 120):
        lines = slow_clean(tiny.t, tiny.m[w], w, rough.s.sides, rough.prices, 8)
        rows_alike(study.clean(tiny.t, tiny.m[w], w, rough.s.sides, rough.prices), lines, ["group", "epoch"])
        assert {x["group"].split(" ")[0] for x in lines} == {f"{how}_{when}" for how in HOW for when in ("BEFORE", "MEANWHILE")}


def test_who_goes_first_and_what_luck_gives_by_hand(rough, monkeypatch):
    monkeypatch.setattr(moves, "LEAST", 6)
    t, keys = rough.t, dict(ORDER=["window", "limit", "market", "epoch"], LEADS=["market", "epoch"], CLEAN=["window", "group", "epoch"])
    def slow(t, m, prices, sides):
        gold = np.log(t.bars.close.to_numpy())
        return dict(ORDER=pd.DataFrame([dict(window=w, limit=size) | line for w in (60, 120) for size in (2.0, 3.0) for line in slow_order(t, moves.case(t, m[w], w, size), prices, gold, 6)]),
                    LEADS=pd.DataFrame(slow_leads(t, prices, gold)), CLEAN=pd.DataFrame([line for w in (60, 120) for line in slow_clean(t, m[w], w, sides, prices, 6)]))
    want, made = slow(t, rough.m, rough.prices, rough.s.sides), []
    for seed in (5000, 5001):
        q, way, other = moves.tape(moves.coin_bars(t.bars, seed), BEGIN)._replace(epoch=t.epoch, names=t.names), np.random.default_rng(seed).choice((-1.0, 1.0), len(t.clock)), {}
        for k, v in rough.prices.items():
            known = pd.Series(v).dropna()
            other[k] = (known.diff().fillna(known.iloc[0]) * np.where(known.index == known.index[0], 1, way[known.index])).cumsum().reindex(range(len(v))).to_numpy()
        made.append(slow(q, {w: moves.moves(q, w) for w in moves.WINDOWS}, other, dict(zip(("MARKETS", "MARKETS_FROM_2016"), drivers.markets(q, np.log(q.bars.close.to_numpy()), other)))))
    got = study.by_luck(t, rough.m, rough.prices, rough.s.sides, draws=2)
    assert set(got) == set(keys)
    for name, key in keys.items():
        every, table = pd.concat([x[name] for x in made]).drop(columns=["moves", "starts", "bars"], errors="ignore").groupby(key), want[name].set_index(key)
        luck = {f"{k} luck": mean for k, mean in every.mean().items()} | {f"{k} beyond": (table[k] - mean) / every[k].std() for k, mean in every.mean().items()}
        rows_alike(got[name], table.join(pd.DataFrame(luck)).reset_index(), key)
        assert len(table) > 20 and table.index.get_level_values("epoch").nunique() == (6 if name == "LEADS" else 4)


# The coin market, and the files


def test_a_coin_market_is_turned_whole(rough):
    seed = 9
    t, m, s, o = study.prepare(seed, rough.bars, rough.o, BEGIN)
    way, seen = np.random.default_rng(seed).choice((-1.0, 1.0), len(t.clock)), rough.ends
    pd.testing.assert_frame_equal(t.bars, moves.coin_bars(rough.bars, seed))
    assert pd.Timestamp(t.bars.time[np.flatnonzero(t.week >= 0)[0]]) >= BEGIN - 7 * DAY
    for w in moves.WINDOWS:
        np.testing.assert_array_equal(m[w].usd, moves.moves(t, w).usd)
    for k, v in rough.prices.items():
        known = np.flatnonzero(np.isfinite(v))
        np.testing.assert_allclose(np.diff(s.prices[k][known]), np.diff(v[known]) * way[known[1:]], atol=1e-10)
        assert np.isfinite(s.prices[k][known]).all()
    def turned_share(a, b):
        a, b = a.diff()[1:], b.diff()[1:]
        np.testing.assert_allclose(a.abs(), b.abs(), atol=1e-10)
        return (np.sign(a) != np.sign(b)).mean()
    assert all(0.4 < turned_share(rough.o.daily[k], o.daily[k]) < 0.6 for k in ("VIX", "REAL_YIELD")) and all(0.4 < turned_share(rough.o.hourly[k], o.hourly[k]) < 0.6 for k in ("STOCKS", "OIL", "BRENT", "COPPER", "PLATINUM", "PALLADIUM"))
    for k in ("NOTE", "EURO", "YEN", "SILVER"):
        at = o.hourly[k].index[(o.hourly[k].index > "2012-01-01") & (o.hourly[k].index < "2012-05-01")]
        five, hour = pd.Series(s.prices[k], seen).reindex(at).diff(), o.hourly[k][at].diff()
        ok = five.notna() & (pd.Series(at, at).diff() == pd.Timedelta("1h"))
        np.testing.assert_allclose(hour[ok], five[ok], atol=1e-10)
        assert ok.sum() > 1000
    same(s.sides["HOURS"], drivers.hours(t, np.log(t.bars.close.to_numpy()), o))
    assert not any(v.any() for v in s.sides["MARKETS_FROM_2016"].values()) and s.sides["MARKETS"]["NOTE_15M"].any()  # this tape ends in 2012
    t, m, s, o = study.prepare(None, rough.bars, rough.o, BEGIN)
    assert o is rough.o and t.bars is rough.bars
    same(s.sides["HOURS"] | s.sides["NEWS"] | s.time, rough.s.sides["HOURS"] | rough.s.sides["NEWS"] | rough.s.time)
    split_, first = study.without_2015(rough.t, rough.s), rough.t.epoch[np.maximum(rough.t.week, 0)] == 0
    for family, group_ in rough.s.sides.items():
        same(split_.sides[family], {k: np.where(first, 0, v) for k, v in group_.items()} if family == "MARKETS_FROM_2016" else group_)
    same(split_.context, {k: v & ~first if any(q in k for q in ("_TRIO", "_FOUR", "_SIX", "TRIO_", "FOUR_", "SIX_")) else v for k, v in rough.s.context.items()})


def test_the_short_line_turns_the_points_back():
    tables = {"A": pd.DataFrame({"way": [1, -1, 1], "points x": [1.0, 2.0, 3.0], "points y": [4.0, 6.0, np.nan]})}
    got = json.loads(study.short({"A": dict(ceiling=1.5, best_score=2.0, stable=1, over_luck_in_all_epochs=2, tries=6)}, tables))
    assert got == {"A": dict(ceiling=1.5, best_score=2.0, stable=1, over_luck_in_all_epochs=2, mean_points=round((1 - 2 + 3 + 4 - 6) / 5, 3))}


def test_the_files_say_what_was_counted(tiny, rough, tmp_path, monkeypatch):
    t, m, learned, asked = tiny.t, tiny.m, [], []
    s = tiny.s._replace(sides={f: g | {k: v for k, v in rough.s.sides[f].items() if k.startswith("GOLD_5M_WITH")} for f, g in tiny.s.sides.items()})
    monkeypatch.setattr(moves, "together", lambda *x: learned.append(x) or dict(window=x[4]))
    monkeypatch.setattr(study, "by_luck", lambda *x: asked.append(x) or {k: pd.DataFrame(dict(a=[i])) for i, k in enumerate(("ORDER", "LEADS", "CLEAN"))})
    monkeypatch.setattr(checked, "code", lambda: {})
    monkeypatch.setattr(study.minutes_of_day, "__defaults__", (5,))
    monkeypatch.setattr(moves.drawn, "__defaults__", (100, 11))
    study.tell(t, m, s, tiny.o, tiny.found, tiny.tables, tiny.cases, tmp_path, 0.0)
    got = json.loads((tmp_path / "RESULT.json").read_text())
    def plain(x):
        return json.loads(json.dumps(x))
    assert set(got["signs"]) == {f"{f} | {k} | {w} | {size}" for f, g in s.sides.items() for k in g for w in (60, 120) for size in SIZES[f]}
    for key in ("FIXED_TIMES | CROSSED_50 | 120 | 0", "FIXED_TIMES | INTO_LBMA_PM_30M | 60 | 3", "MARKETS | NOTE_15M | 120 | 2", "MARKETS_FROM_2016 | YEN_15M | 60 | 2"):
        family, k, w, size = key.split(" | ")
        c, v = tiny.cases[int(w), int(size)], s.sides[family][k]
        assert got["signs"][key] == plain(moves.page(t, c, v[c.row].astype(float))) and got["signs_on_all_starts"][f"{family} | {k} | {w}"] == plain(moves.whole(t, m[int(w)], v))
    for family, table in tiny.tables.items():
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{family}.parquet"), table)
        for _, line in table.head(25).iterrows():
            key = f"{family} | {line['name']} | {line.window} | {line.limit:g}"
            page, every = got["best"][key], got["best_on_all_starts"][key]
            on = np.abs(listed(s)[family][line.of][m[line.window].known])
            assert every["ALL"]["starts"] == on.sum() and set(page) == {*t.names, "ALL"}
            for e in t.names[1:]:
                assert page[e]["right"] == pytest.approx(line[f"right {e}"], abs=0.006) and page[e]["moves"] == line[f"moves {e}"]
            if line.limit == 0:  # every start that moved at all, so the two countings are one
                assert every[t.names[1]]["right"] == pytest.approx(line[f"right {t.names[1]}"], abs=0.006)
    def alike(name, want):
        np.testing.assert_allclose(pd.read_csv(tmp_path / name).select_dtypes("number"), want.select_dtypes("number"), rtol=1e-9, err_msg=name)
    for w in (60, 120):
        for size in (2.0, 3.0):
            alike(f"WHEN_{w}_{size:g}.csv", study.when(t, m[w], s, size, w))
    for i, k in enumerate(("ORDER", "LEADS", "CLEAN")):
        alike(f"{k}.csv", pd.DataFrame(dict(a=[i])))
    alike("AT_FIXED_TIMES.csv", study.at_fixed_times(t, tiny.o.releases))
    alike("RELEASES.csv", study.at_releases(t, tiny.o.releases))
    alike("MINUTES.csv", study.minutes_of_day(t, m, tiny.cases))
    assert asked[0][1] is m and asked[0][2] is s.prices and asked[0][3] is s.sides and [x[4] for x in learned] == [60, 120] and got["together"] == {"60": dict(window=60), "120": dict(window=120)}
    for x in learned:
        assert x[3] is m and x[1] is s.fields
        pd.testing.assert_frame_equal(x[2], pd.DataFrame({k: v if k.startswith("since_") else -v for k, v in s.fields.items()}))
    assert set(got["anatomy"]) == {f"{w} min over {size} ATR {e}" for w in (60, 120) for size in (2, 3) for e in t.names}
