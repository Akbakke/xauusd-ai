"""The driver study: nothing is read early, every sign is what it is called, and a market that leads is found while one that only follows is not. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.data import SEALED_FROM, checked, outside
from gx1.studies import big_moves_drivers_state_v1 as drivers
from gx1.studies import big_moves_drivers_v1 as study
from gx1.studies import big_moves_v1 as moves
from gx1.studies import us10y_lead_v1 as lead
from tests.test_big_moves_v1 import BEGIN, FIVE, split
from tests.test_us10y_lead_v1 import market

NEWS = pd.DataFrame(dict(release_utc=pd.DatetimeIndex(["2012-01-06 13:30", "2012-01-13 13:30", "2012-01-25 19:00", "2012-02-03 13:30", "2012-02-15 13:30", "2012-02-29 13:30", "2012-03-13 18:00", "2012-03-14 12:30", "2012-04-06 12:30"], tz="UTC"),
                         event=["nfp", "cpi", "fomc", "nfp", "ppi", "gdp", "fomc", "retail", "nfp"]))


def others(bars, note, seed=3, ahead=None):
    """Five more markets that follow gold bar by bar with noise of their own. With `ahead` they show some of what gold does in the next twelve bars."""
    rng, close, seen = np.random.default_rng(seed), np.log(bars.close.to_numpy()), pd.DatetimeIndex(bars.time) + FIVE
    change = np.diff(close, prepend=close[0])
    five = {"NOTE": note}
    for i, k in enumerate(("EURO", "YEN", "SILVER", "POUND", "CANADA")):
        own = rng.normal(0, 3e-4, len(close)) + 0.5 * change + (0 if ahead is None or k != "EURO" else ahead * (np.r_[close[12:], np.full(12, close[-1])] - close))
        five[k] = pd.Series(i + np.cumsum(own), seen)[lambda v: (i > 0) | (v.index.minute % 15 != 10)]  # the euro has a hole every third bar
    full = {k: v[v.index.minute == 0] for k, v in five.items()} | {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, (seen.minute == 0).sum())), seen[seen.minute == 0]) for k in ("PLATINUM", "PALLADIUM", "COPPER", "STOCKS", "OIL", "BRENT")}
    days = pd.date_range("2010-06-01 21:00", "2012-06-01", freq="B", tz="UTC")
    daily = {k: way * pd.Series(20 + np.cumsum(rng.normal(0, 0.3, len(days))), days) for k, (_, way) in drivers.DAILY.items()}
    return drivers.Outside(five, full, daily, NEWS)


@pytest.fixture(scope="module")
def small():
    bars, note = market(seed=4)
    o = others(bars, note)
    t = moves.tape(bars, BEGIN)
    return bars, o, t, {w: moves.moves(t, w) for w in moves.WINDOWS}, drivers.read(t, o)


def everything(s):
    return {f"{f} {k}": v for f, g in s.sides.items() for k, v in g.items()} | {f"C {k}": v for k, v in s.context.items()} | {f"T {k}": v for k, v in s.time.items()} | {f"F {k}": s.fields[k].to_numpy(float) for k in s.fields}


def test_nothing_sees_later_prices(small):
    bars, o, t, _, s = small
    full = everything(s)
    for i in (20011, 25000, 31234):
        until = pd.Timestamp(bars.time[i]) + FIVE
        def cut(x):
            return {k: v[v.index <= until] for k, v in x.items()}
        early = moves.tape(bars.iloc[: i + 1].reset_index(drop=True), BEGIN)
        got = everything(drivers.read(early, drivers.Outside(cut(o.five), cut(o.hourly), cut(o.daily), o.releases)))  # when a release comes is known before, what it did to the price is not
        assert set(got) == set(full)
        for k, v in got.items():
            np.testing.assert_array_equal(v[-3000:], full[k][i - 2999 : i + 1], err_msg=k)


def test_upside_down_the_signs_turn_and_the_contexts_stay(small):
    bars, o, t, _, s = small
    back = bars[["time", "volume"]].assign(**{k: 1500**2 / bars[of] for k, of in dict(open="open", high="low", low="high", close="close").items()})
    turned = drivers.read(moves.tape(back, BEGIN), drivers.Outside({k: -v for k, v in o.five.items()}, {k: -v for k, v in o.hourly.items()}, {k: -v for k, v in o.daily.items()}, o.releases))
    use = t.week >= 0
    for f, group in s.sides.items():
        for k, v in group.items():
            if k.startswith("UP_"):
                assert np.array_equal(v, turned.sides[f][k]), k
            elif "_50" not in k and "_100" not in k:  # round prices lie elsewhere upside down
                assert (v[use] == -turned.sides[f][k][use]).mean() > 0.998, (f, k)
    for k, v in s.context.items():
        if "_50" not in k and "_100" not in k and "THIS_YEAR" not in k:
            assert (v[use] == turned.context[k][use]).mean() > 0.998, k
    x = drivers.turned(s.fields)
    for k in x:
        a, b = x[k].to_numpy(float)[use], turned.fields[k].to_numpy(float)[use]
        ok = np.isfinite(a)
        assert np.array_equal(ok, np.isfinite(b)) and np.quantile(np.abs(a[ok] - b[ok]), 0.99) < 0.02 * np.std(a[ok]) + 1e-9, k


def test_every_sign_and_context_happens_and_is_one_or_the_other(small):
    *_, t, m, s = small
    for group in s.sides.values():
        for k, v in group.items():
            assert v.dtype == np.int8 and set(np.unique(v)) <= {-1, 0, 1} and len(v) == len(t.clock), k
    for k, v in (s.context | s.time).items():
        assert np.asarray(v).dtype == bool and len(v) == len(t.clock), k
    silent = {k for g in s.sides.values() for k, v in g.items() if not v.any()}
    assert len(silent) < 190 and all(k.startswith(("GOLD_2ATR_A", "GOLD_60M_AGAINST", "GOLD_15M_AGAINST", "GOLD_5M_AGAINST", "GOLD_1H_A", "GOLD_4H_A", "GOLD_24H_A")) or "OTHER_WAY" in k or any(w in k for w in ("AFTER_", "PRE_")) and (k.split("_")[-1] in ("CPI", "FOMC", "GDP", "NFP", "PPI", "RETAIL") or k.endswith(("GOLD_NOT", "CLEAR", "AS_BEFORE")) or "CLAIMS" in k) for k in silent), silent  # nine releases are too few for every sign of each kind
    assert set(s.clock) <= set(s.context) and sum(k.startswith("LBMA_PM") for k in s.clock) == 14 and set(s.time) == {f"{a}_{k}" for a in ("BEFORE", "AFTER") for k in (*drivers.ANCHORS, "NEWS")}


# The clock, by hand


def prices_at(t):
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    return ends, dict(zip(ends, t.bars.close.to_numpy()))


def side(v, limit):
    return 0 if not abs(v) >= limit else int(np.sign(v))


def test_fixed_times_by_hand(small):
    _, _, t, _, s = small
    ends, price = prices_at(t)
    x, hits = s.sides["FIXED_TIMES"], 0
    for name, (zone, hour) in {"LBMA_AM": ("Europe/London", "10:30"), "COMEX_OPEN": ("America/New_York", "08:20"), "LBMA_PM": ("Europe/London", "15:00"), "SETTLEMENT": ("America/New_York", "13:30")}.items():
        for day in pd.date_range("2012-01-10", "2012-05-20", freq="3D"):
            at = pd.Timestamp(f"{day.date()} {hour}", tz=zone).tz_convert("UTC")
            if at not in price or at + 4 * FIVE not in price or at - 13 * FIVE not in price:
                continue
            i, before = ends.get_loc(at), {k: price[at] - price[at - pd.Timedelta(minutes=k)] for k in (30, 60)}
            after = {k: price[at + pd.Timedelta(minutes=k)] - price[at] for k in (5, 15)}
            for j in range(-14, 8):
                a = t.atr[i + j]
                want = {f"UP_HOUR_BEFORE_{name}": int(j == -12), f"UP_AFTER_{name}": int(0 <= j <= 3)}
                want |= {f"INTO_{name}_{k}M{c}": side(before[k] / a, limit) * (0 <= j <= 3) for k, c, limit in ((30, "", 0.25), (30, "_CLEAR", 0.75), (60, "", 0.25), (60, "_CLEAR", 1.0))}
                first = {5: side(after[5] / a, 0.1) * (1 <= j <= 3), 15: side(after[15] / a, 0.25) * (3 <= j <= 5)}
                pushed = side(before[30] / a, 0.25)
                want |= {f"FIRST_{k}M_AFTER_{name}": v for k, v in first.items()} | {f"GOES_ON_AFTER_{name}": first[15] if pushed == first[15] else 0, f"TURNS_AFTER_{name}": first[15] if pushed == -first[15] else 0}
                for k, v in want.items():
                    assert x[k][i + j] == v, (name, at, j, k)
                    hits += v != 0
    assert hits > 1000
    ny = ends.tz_convert("America/New_York")
    kinds = dict(NEWS_DAY=0, CLAIMS_DAY=0, QUIET_DAY=0)
    for i in np.flatnonzero((ny.hour == 8) & (ny.minute == 30))[20:60]:
        early = pd.Timestamp(ny[i].date()) in {pd.Timestamp("2012-01-06"), pd.Timestamp("2012-01-13"), pd.Timestamp("2012-02-03"), pd.Timestamp("2012-02-15"), pd.Timestamp("2012-02-29"), pd.Timestamp("2012-03-14"), pd.Timestamp("2012-04-06")}
        at = ends[i]
        if at - 2 * FIVE in price:
            want, kind = side((price[at] - price[at - 2 * FIVE]) / t.atr[i], 0.1), "NEWS_DAY" if early else "CLAIMS_DAY" if at.dayofweek == 3 else "QUIET_DAY"
            kinds[kind] += want != 0
            assert x["FROM_0820_TO_0830"][i - 1 : i + 2].tolist() == [0, want, 0] and all(x[f"FROM_0820_TO_0830_{k}"][i] == want * (k == kind) for k in kinds)
            assert all(s.context[f"COMEX_OPEN_{k}"][i - 3 : i + 11].tolist() == [False] + [k == kind] * 13 for k in kinds)
    assert min(kinds.values()) > 1


def test_round_prices_by_hand(small):
    _, _, t, _, s = small
    ends, price = prices_at(t)
    x, b, count = s.sides["FIXED_TIMES"], t.bars, dict(CROSSED=0, TOWARDS=0, TURNED=0)
    near = np.zeros(len(ends), bool)
    for zone, hour in (("Europe/London", "10:30"), ("America/New_York", "08:20"), ("Europe/London", "15:00"), ("America/New_York", "13:30")):
        h, mn = map(int, hour.split(":"))
        local = ends.tz_convert(zone)
        near |= np.abs(local.hour * 60 + local.minute - (h * 60 + mn)) <= 30
    for i in np.flatnonzero(t.week >= 0)[::11]:
        c, a, old, past = b.close[i], t.atr[i], price.get(ends[i] - 3 * FIVE), price.get(ends[i] - 6 * FIVE)
        for n in (50, 100):
            want = dict(CROSSED=0 if old is None or c // n == old // n else int(np.sign(c - old)), TOWARDS=0, TURNED=0)
            gap = (n * round(c / n) - c) / a
            want["TOWARDS"] = int(np.sign(gap)) if 0.05 <= abs(gap) <= 0.5 else 0
            under, over = n * (c // n), n * (c // n) + n
            if past is not None:
                up = b.low[i - 5 : i + 1].min() <= under + 0.05 * a and c >= under + 0.25 * a and past >= under
                down = b.high[i - 5 : i + 1].max() >= over - 0.05 * a and c <= over - 0.25 * a and past <= over
                want["TURNED"] = int(up) - int(down)
            for k, v in want.items():
                assert x[f"{k}_{n}"][i] == v and x[f"{k}_{n}_AT_FIXED_TIME"][i] == v * near[i], (k, n, i)
                count[k] += v != 0
    assert min(count.values()) > 5


# Other markets, by hand


def test_moves_of_the_markets_by_hand(small):
    _, o, t, _, s = small
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    logs = {"GOLD": pd.Series(np.log(t.bars.close.to_numpy()), ends)} | {k: v.reindex(ends, method="ffill", tolerance=pd.Timedelta("20min")) for k, v in o.five.items()}
    clock, look = pd.Series(ends, ends), np.random.default_rng(1).choice(np.arange(12000, len(ends)), 150, replace=False)
    groups = {"PAIR": (("NOTE", "EURO"), 2), "TRIO": (("NOTE", "YEN", "SILVER"), 3), "FOUR": (("NOTE", "EURO", "YEN", "SILVER"), 4), "SIX": (tuple(drivers.FIVE_MINUTE), 6)}
    for span, n in (("5M", 1), ("15M", 3), ("60M", 12)):
        ok = (clock - clock.shift(n)) == n * FIVE
        size = {k: (v - v.shift(n)).where(ok) for k, v in logs.items()}
        even = {k: (v / v.abs().shift(n).rolling(5520, min_periods=2760).mean()).to_numpy() for k, v in size.items()}
        for i in look:
            e = {k: v[i] for k, v in even.items()}
            for k in e:
                assert s.fields[f"{k.lower()}_{span.lower()}"][i] == pytest.approx(e[k], nan_ok=True, rel=1e-6, abs=1e-9)
            def got(name):
                return next(g[name][i] for g in (s.sides["MARKETS"], s.sides["MARKETS_FROM_2016"]) if name in g)
            for k in drivers.FIVE_MINUTE:
                clear = side(e[k], 1.5)
                assert got(f"{k}_{span}") == (0 if np.isnan(e[k]) else np.sign(e[k])) and got(f"{k}_{span}_CLEAR") == clear and got(f"{k}_{span}_FIRST") == (clear if abs(e["GOLD"]) < 0.5 else 0) and got(f"{k}_{span}_OTHER_WAY") == (clear if clear * e["GOLD"] <= -0.5 else 0)
            for g, (members, enough) in groups.items():
                v = [e[k] for k in members]
                known = not np.isnan(v).any()
                up, down, gold = sum(q > 0 for q in v), sum(q < 0 for q in v), side(e["GOLD"], 1.5)
                same = known * (int(up >= enough) - int(down >= enough))
                along, other = (up, down) if gold > 0 else (down, up)
                want = {f"{g}_{span}": same, f"{g}_{span}_CLEAR": same * (np.mean(np.abs(v)) >= 1.5), f"{g}_{span}_GOLD_NOT": same if abs(e["GOLD"]) < 0.5 else 0, f"{g}_{span}_OTHER_WAY": same if same * e["GOLD"] <= -0.5 else 0,
                        f"GOLD_{span}_WITH_{g}": gold * known * (along >= enough), f"GOLD_{span}_ALONE_{g}": gold * known * (along < len(members) / 2), f"GOLD_{span}_AGAINST_{g}": gold * known * (other > len(members) / 2)}
                for k, q in want.items():
                    assert got(k) == (0 if np.isnan(q) else q), (k, i)
                assert [s.context[f"{g}_{span}_{k}"][i] for k in ("AGREES", "OPPOSITE", "STILL")] == [same != 0, bool(known and up and down), bool(known and same == 0 and not (up and down))], (g, i)


def test_hourly_markets_speak_at_the_full_hour_of_closed_hours(small):
    _, o, t, _, s = small
    ends, x = pd.DatetimeIndex(t.bars.time) + FIVE, s.sides["HOURS"]
    assert all(not v[ends.minute != 0].any() for v in x.values())
    full = ends[ends.minute == 0]
    for name in ("STOCKS", "OIL"):
        v = o.hourly[name]
        for span, h in (("1H", 1), ("4H", 4)):
            for at in full[2000:3000:37]:
                now, then = (v[v.index <= q] for q in (at, at - pd.Timedelta(hours=h)))
                if at - now.index[-1] <= pd.Timedelta("3h") and at - pd.Timedelta(hours=h) - then.index[-1] <= pd.Timedelta("3h"):
                    assert x[f"{name}_{span}"][ends.get_loc(at)] == np.sign(now.iloc[-1] - then.iloc[-1])
    v = o.daily["VIX"]
    for at in full[2000:3000:37]:
        assert x["VIX_DAY"][ends.get_loc(at)] == np.sign(v[v.index <= at].diff().iloc[-1]) and x["VIX_WEEK"][ends.get_loc(at)] == np.sign(v[v.index <= at].diff(5).iloc[-1])


# The releases, by hand


def test_the_answer_to_a_release_by_hand(small):
    _, o, t, _, s = small
    ends, price = prices_at(t)
    five = {k: dict(zip(ends, outside.seen(v, ends, "20min"))) for k, v in o.five.items()}
    first = s.sides["NEWS"] | s.sides["MARKETS_FROM_2016"]
    for name, kinds in (("NEWS", set(NEWS.event)), ("NUMBERS", set(NEWS.event) - {"fomc"}), ("NFP", {"nfp"}), ("FOMC", {"fomc"})):
        due = [r for r, e in NEWS.itertuples(index=False) if e in kinds]
        speaks = {k: [r + pd.Timedelta(minutes=k) for r in due] for k in (0, 5, 15)}
        for k in (5, 15):
            assert set(ends[np.flatnonzero(first[f"GOLD_{k}M_AFTER_{name}"])]) <= set(speaks[k])
            for r in due:
                i = ends.get_loc(r + pd.Timedelta(minutes=k))
                went = {"GOLD": np.sign(price[ends[i]] - price[r])} | {m: np.nan_to_num(np.sign(v[ends[i]] - v[r])) for m, v in five.items()}
                for m in went if name in ("NEWS", "NUMBERS") else ("GOLD", "NOTE", "EURO"):
                    assert first[f"{m}_{k}M_AFTER_{name}"][i] == went[m], (m, r)
                assert first[f"GOLD_NOTE_EURO_{k}M_AFTER_{name}"][i] == (went["GOLD"] if went["GOLD"] == went["NOTE"] == went["EURO"] else 0)
                if name in ("NEWS", "NUMBERS"):
                    four = [went[m] for m in ("NOTE", "EURO", "YEN", "SILVER")]
                    assert first[f"FOUR_{k}M_AFTER_{name}"][i] == (four[0] if len(set(four)) == 1 else 0)
                    pre = side((price[r] - price[r - pd.Timedelta("1h")]) / t.atr[i], 0.25)
                    assert first[f"GOLD_{k}M_AFTER_{name}_AS_BEFORE"][i] == (went["GOLD"] if went["GOLD"] == pre else 0) and first[f"GOLD_{k}M_AFTER_{name}_NOT_AS_BEFORE"][i] == (went["GOLD"] if went["GOLD"] == -pre else 0)
        for r in due:
            i = ends.get_loc(r)
            assert first[f"PRE_{name}"][i] == side((price[r] - price[r - pd.Timedelta("1h")]) / t.atr[i], 0.25) and first[f"UP_AFTER_{name}"][i] == 1 and first[f"UP_HOUR_BEFORE_{name}"][i - 12 : i + 1].tolist() == [1] + [0] * 12
            assert s.context[f"HOUR_BEFORE_{name}"][i - 13 : i + 1].tolist() == [False] + [True] * 12 + [False] and s.context[f"HOUR_AFTER_{name}"][i - 1 : i + 13].tolist() == [False] + [True] * 12 + [False]


def test_the_table_of_releases_by_hand(small):
    _, _, t, _, _ = small
    ends, price = prices_at(t)
    q = split(t)
    line = study.at_releases(q, NEWS).set_index(["at", "epoch"]).loc[("NFP", "ALL")]
    due = [r for r, e in NEWS.itertuples(index=False) if e == "nfp"]
    def went(a, b):
        return np.array([(price[r + pd.Timedelta(minutes=b)] - price[r + pd.Timedelta(minutes=a)]) / t.atr[ends.get_loc(r)] for r in due])
    assert line.times == 3 and line.middle_pre == pytest.approx(np.median(np.abs(went(-60, 0)))) and line.middle_first_5 == pytest.approx(np.median(np.abs(went(0, 5)))) and line.middle_two_hours == pytest.approx(np.median(np.abs(went(0, 120))))
    assert line.up_hour == pytest.approx(100 * (went(0, 60) > 0).mean()) and line.hour_after_5_goes_the_way_of_first_5 == pytest.approx(100 * (went(5, 65) * went(0, 5) > 0).mean()) and line.hour_goes_the_way_of_pre == pytest.approx(100 * (went(0, 60) * went(-60, 0) > 0).mean())
    days = sorted({e.tz_convert("America/New_York").date() for e in ends[t.week >= 0]} - {r.tz_convert("America/New_York").date() for r in NEWS.release_utc})
    beside = [e for e in (pd.Timestamp(f"{d} 08:30", tz="America/New_York").tz_convert("UTC") for d in days if d.weekday() != 3) if e in price and t.week[ends.get_loc(e)] >= 0]
    assert line.others == len(beside) > 50 and line.middle_first_5_without == pytest.approx(np.median([abs(price[e + FIVE] - price[e]) / t.atr[ends.get_loc(e)] for e in beside if e + FIVE in price]))


def test_the_table_of_fixed_times_by_hand(small):
    _, _, t, _, _ = small
    ends, price = prices_at(t)
    table = study.at_fixed_times(split(t), NEWS).set_index(["at", "epoch"])
    use = ends[t.week >= 0]
    def at(zone, hour, keep=lambda e: True):
        local = use.tz_convert(zone)
        return [e for e in use[local.strftime("%H:%M") == hour] if keep(e)]
    def ten(e):
        return e.tz_convert("America/New_York").strftime("%H:%M") == "10:00"
    numbers = {r.tz_convert("America/New_York").date() for r, e in NEWS.itertuples(index=False) if e != "fomc"}
    want = {"LBMA_AM": at("Europe/London", "10:30"), "SETTLEMENT": at("America/New_York", "13:30"), "LBMA_PM AT NEW_YORK_10:00": at("Europe/London", "15:00", ten), "LBMA_PM NOT AT NEW_YORK_10:00": at("Europe/London", "15:00", lambda e: not ten(e)),
            "NEW_YORK_10:00 WITHOUT THE FIX": at("America/New_York", "10:00", lambda e: e.tz_convert("Europe/London").hour != 15), "NEW_YORK_08:30_NEWS_DAY": at("America/New_York", "08:30", lambda e: e.tz_convert("America/New_York").date() in numbers)}
    for name, times in want.items():
        line = table.loc[(name, "ALL")]
        assert line.times == len(times) > 3, name
        x = np.array([[(price.get(e + pd.Timedelta(minutes=b), np.nan) - price.get(e + pd.Timedelta(minutes=a), np.nan)) / t.atr[ends.get_loc(e)] for a, b in ((-30, 0), (0, 15), (0, 60))] for e in times]).T
        assert line.middle_pre_30 == pytest.approx(np.nanmedian(np.abs(x[0]))) and line.middle_first_15 == pytest.approx(np.nanmedian(np.abs(x[1]))) and line.up_hour == pytest.approx(100 * np.mean(x[2][np.isfinite(x[2])] > 0))
        for key, far in (("first_15", 1), ("hour", 2)):
            ok = np.isfinite(x[0]) & np.isfinite(x[far]) & (x[0] * x[far] != 0)
            pushed = ok & (np.abs(x[0]) >= 0.75)
            assert line[f"{key}_goes_the_way_of_pre_30"] == pytest.approx(100 * (x[0] * x[far] > 0)[ok].mean()) and line[f"{key}_goes_the_way_of_clear_pre_30"] == pytest.approx(100 * (x[0] * x[far] > 0)[pushed].mean() if pushed.any() else np.nan, nan_ok=True)


# Who goes first


def test_a_market_that_leads_by_one_bar_shows_it():
    bars, note = market(stop="2012-09-01", seed=6)
    t = split(moves.tape(bars, BEGIN))
    gold = np.log(bars.close.to_numpy())
    rng = np.random.default_rng(1)
    ahead = {"LEADS": np.r_[gold[1:], gold[-1]] + np.cumsum(rng.normal(0, 1e-5, len(gold))), "FOLLOWS": np.r_[gold[0], gold[:-1]] + np.cumsum(rng.normal(0, 1e-5, len(gold)))}
    table = study.leads(t, ahead, gold).groupby("market")[["lag -1", "lag +0", "lag +1"]].mean()
    assert table.loc["LEADS", "lag -1"] > 0.9 > 0.1 > abs(table.loc["LEADS", "lag +1"]) and table.loc["FOLLOWS", "lag +1"] > 0.9 > 0.1 > abs(table.loc["FOLLOWS", "lag -1"])
    m = {w: moves.moves(t, w) for w in moves.WINDOWS}
    with pytest.MonkeyPatch.context() as patch:  # the two invented markets in the place of the real groups
        patch.setattr(drivers, "GROUPS", {"PAIR": (("LEADS", "FOLLOWS"), 2)})
        patch.setattr(drivers, "markets", lambda q, g, p: ({f"GOLD_{span}_{how}_PAIR": np.ones(len(q.clock), np.int8) for span in drivers.AGO for how in drivers.HOW}, {f"GOLD_{span}_{how}_{k}": np.zeros(len(q.clock), np.int8) for span in drivers.AGO for how in drivers.HOW for k in ("TRIO", "FOUR", "SIX")}, {}))
        sides = dict(zip(("MARKETS", "MARKETS_FROM_2016"), drivers.markets(t, None, None)))
        tables = study.by_luck(t, {w: v._replace(size=v.size * 2) for w, v in m.items()}, ahead, sides, draws=4)
    got = tables["ORDER"]
    lags = tables["LEADS"].groupby("market").mean(numeric_only=True)
    assert lags.loc["LEADS", "lag -1 beyond"] > 10 and lags.loc["FOLLOWS", "lag +1 beyond"] > 10 and abs(lags.loc["LEADS", "lag -1 luck"]) < 0.05
    runs = tables["CLEAN"].set_index(["window", "group", "epoch"])
    assert {"straight luck", "straight beyond", "went_on beyond"} <= set(runs) and runs.straight.between(0, 1).all() and runs["straight luck"].notna().any() and runs["straight luck"].dropna().between(0, 1).all()
    got = got[(got.window == 60) & (got.limit == 2)].groupby("market").mean(numeric_only=True)
    assert got.loc["GOLD", "same way +60"] == 100 and got.loc["GOLD", "clear_with_gold"] == 100
    assert got.loc["LEADS", "clear_before_gold"] > got.loc["GOLD", "clear_before_gold"] + 30 and got.loc["FOLLOWS", "clear_after_gold"] > 50


def test_how_straight_the_moves_ran_by_hand(small, monkeypatch):
    monkeypatch.setattr(moves, "LEAST", 3)
    _, _, t, m, s = small
    t = split(t)
    table = study.clean(t, m[60], 60, s.sides, s.prices, limit=1.0).set_index(["group", "epoch"])
    c, close = moves.case(t, m[60], 60, 1.0), t.bars.close.to_numpy()
    for name, e in (("GOLD_60M", 3), ("FOUR", 2), ("PAIR", 1)):
        straight, went_on = [], []
        for i, side_, epoch in zip(c.row, c.side, c.epoch):
            end = m[60].end[i]
            other = [np.sign(s.prices[k][end] - s.prices[k][i]) * side_ for k in (("NOTE", "EURO") if name == "PAIR" else ("NOTE", "EURO", "YEN", "SILVER"))]
            call = s.sides["MARKETS"]["GOLD_60M_WITH_PAIR"][i]
            if epoch == e and (call if name == "GOLD_60M" else min(other) > 0 if name == "FOUR" else max(other) <= 0):
                straight.append(abs(close[end] - close[i]) / np.abs(np.diff(close[i : end + 1])).sum())
                went_on.append(call == side_)
        key = {"GOLD_60M": "WITH_BEFORE PAIR 60M", "FOUR": "WITH_MEANWHILE FOUR", "PAIR": "ALONE_MEANWHILE PAIR"}[name], t.names[e]
        line = table.loc[key]
        assert line.starts == len(straight) >= 3 and line.straight == pytest.approx(np.median(straight)) and (name != "GOLD_60M" or line.went_on == pytest.approx(100 * np.mean(went_on)))
    assert not any(e == t.names[0] and study.from_2016(k) for k, e in table.index)


def test_the_late_markets_are_silent_in_the_first_epoch(small):
    _, _, t, _, s = small
    t = split(t)
    got, first = study.without_2015(t, s), t.epoch[np.maximum(t.week, 0)] == 0
    for f, group in s.sides.items():
        for k, v in group.items():
            assert np.array_equal(got.sides[f][k], np.where(first, 0, v) if f == "MARKETS_FROM_2016" else v)
    for k, v in s.context.items():
        assert np.array_equal(got.context[k], v & ~first if any(w in k for w in ("TRIO", "FOUR", "SIX")) else v)
    table = study.leads(t, s.prices, np.log(t.bars.close.to_numpy()))
    assert not ((table.epoch == t.names[0]) & table.market.isin(drivers.LATER)).any() and {"2011-2012", "2013-2015"} <= set(table.epoch[table.market == "NOTE"])


def test_who_goes_first_by_hand(small):
    _, _, t, m, s = small
    t = split(t)
    c, gold = moves.case(t, m[60], 60, 1.5), np.log(t.bars.close.to_numpy())
    table = study.order(t, c, {"SILVER": s.prices["SILVER"]}, gold).set_index(["market", "epoch"])
    v, usual = s.prices["SILVER"], pd.Series(np.abs(lead.moved(t, s.prices["SILVER"], 1))).shift(1).rolling(5520, min_periods=2760).mean().to_numpy()
    jump = {k: drivers.even(t, x, 1) for k, x in dict(gold=gold, silver=v).items()}
    early, same, before = [], [], []
    for n in np.unique(c.move):
        first = np.flatnonzero(c.move == n)[0]
        i, way = c.row[first], c.side[first]
        if c.epoch[first] != 2 or np.isnan(usual[i]):
            continue
        bar = {k: next((j for j in range(-2, 7) if x[i + j] * way >= 1.5), None) for k, x in jump.items()}
        if bar["gold"] is not None:
            early.append(bar["silver"] is not None and bar["silver"] < bar["gold"])
        if t.clock[i] - t.clock[i - 1] == lead.FIVE:
            same.append((v[i] - v[i - 1]) * way)
        before.append((v[i + 2] - v[i]) * way / usual[i] if t.clock[i + 2] - t.clock[i] == 2 * lead.FIVE else np.nan)
    line = table.loc[("SILVER", "2022-2024")]
    assert len(before) == line.moves > 25 and line.clear_before_gold == pytest.approx(100 * np.mean(early)) and line["same way -5"] == pytest.approx(100 * np.mean(np.array(same) > 0)) and line["size +10"] == pytest.approx(np.nanmean(before))


def test_minutes_of_the_day_by_hand(small):
    _, _, t, m, _ = small
    t = split(t)
    table = study.minutes_of_day(t, m, {(60, 2.0): moves.case(t, m[60], 60, 2.0)}, least=5).set_index(["epoch", "closes"])
    ny = (pd.DatetimeIndex(t.bars.time) + FIVE).tz_convert("America/New_York")
    close, size = t.bars.close.to_numpy(), np.full(len(t.clock), np.nan)
    for i in range(1, len(close)):
        if t.clock[i] - t.clock[i - 1] == lead.FIVE:
            size[i] = abs(close[i] - close[i - 1]) / t.atr[i - 1]
    here = (t.week >= 0) & (t.epoch[np.maximum(t.week, 0)] == 3) & np.isfinite(size)
    at = here & (ny.hour == 10) & (ny.minute == 5)
    line = table.loc[("2025-2026H1", "10:05")]
    assert line.bars == at.sum() >= 5 and line.against_mean == pytest.approx(size[at].mean() / size[here].mean()) and line.over_1_atr == pytest.approx(100 * (size[at] > 1).mean())


# The measuring


def test_the_sums_are_those_of_a_slow_count(small):
    *_, t, m, s = small
    t = split(t)._replace(least_weeks=3)
    c = moves.case(t, m[60], 60, 1.0)
    listed = [(k, v) for k, v in study.tries(s, "MARKETS")]
    names, x, many, went = study.counted(t, c, listed)
    assert len(names) == len(set(names)) == len(s.sides["MARKETS"]) * 11
    for j in (0, 7, 100, 250):
        v = listed[j][1][c.row]
        for w in range(len(t.epoch)):
            on = (c.week == w) & (v != 0)
            assert (x.n[j, w], x.hit[j, w], x.call[j, w]) == (on.sum(), (v[on].astype(int) * c.side[on]).sum(), v[on].astype(int).sum())
        for e in range(4):
            on = (c.epoch == e) & (v != 0)
            assert many[j, e] == len(set(c.move[on])) and went[j, e] == c.side[on].astype(int).sum()
    name = "NOTE_15M & AFTER_LBMA_PM"
    assert np.array_equal(dict(listed)[name], s.sides["MARKETS"]["NOTE_15M"] * s.time["AFTER_LBMA_PM"])
    both = dict(study.tries(s, "WITH_MARKETS"))
    a, b = s.sides["FIXED_TIMES"]["INTO_LBMA_PM_30M"], s.sides["MARKETS"]["NOTE_15M"]
    assert np.array_equal(both["INTO_LBMA_PM_30M WITH NOTE_15M"], np.where(a * b > 0, a, 0)) and np.array_equal(both["INTO_LBMA_PM_30M AGAINST NOTE_15M"], np.where(a * b < 0, a, 0)) and not any("UP_" in k for k in both)


def test_a_line_says_what_the_page_says(small):
    *_, t, m, s = small
    t = split(t)._replace(least_weeks=3)
    found, tables, cases = study.study(t, s, {w: v._replace(size=v.size * 2) for w, v in m.items()}, draws=100)
    for family, table in tables.items():
        these = range(1, 4) if family == "MARKETS_FROM_2016" else range(4)
        assert found[family]["tries"] == 2 * len(table) and found[family]["epochs"] == [t.names[e] for e in these] and set(table.limit) <= set(study.SIZES[family])
        made = dict(study.tries(s, family))
        assert len(table) or family == "NEWS"  # nine releases are too few
        for _, line in table.iloc[sorted({0, len(table) // 2, len(table) - 1})[: len(table)]].iterrows():
            c = cases[line.window, line.limit]
            page = moves.page(t, c, (made[line.of][c.row] * line.way).astype(float))
            for e in t.names:
                assert page[e]["moves"] == line[f"moves {e}"]
                for k in ("right", "points", "up_right", "down_right"):
                    assert page[e][k] is None and np.isnan(line[f"{k} {e}"]) or page[e][k] == pytest.approx(line[f"{k} {e}"], abs=0.006), (line["name"], e, k)
            assert line.lowest_points == pytest.approx(min(line[f"points {t.names[e]}"] for e in these)) and line["name"] in (line.of, f"OPPOSITE OF ({line.of})", "DOWN_" + line.of[3:])
    bare = study.study(t, s, m, real=False, draws=50)
    assert not bare[1] and not any({"stable", "best_score"} & set(v) for v in bare[0].values())


def test_a_market_that_leads_is_found_and_one_that_follows_is_not():
    bars, note = market(stop="2014-02-01", seed=5, follow=0.0, link=0.0)
    for name, ahead in (("LEADS", 0.15), ("FOLLOWS", None)):
        o = others(bars, note, ahead=ahead)
        t = moves.tape(bars, BEGIN)
        m = {w: moves.moves(t, w) for w in moves.WINDOWS}
        m = {w: v._replace(size=v.size * 3) for w, v in m.items()}
        s = drivers.read(t, o)
        t = split(t)
        found, tables, _ = study.study(t, s, m, draws=400)
        stable = {k: set(v[v.STABLE]["name"]) for k, v in tables.items()}
        if name == "LEADS":
            assert "EURO_60M" in stable["MARKETS"] and not {k for k in stable["MARKETS"] if k.startswith("NOTE")}
        else:
            assert sum(map(len, stable.values())) <= 1, stable


def test_contexts_from_2016_are_asked_in_three_epochs(small):
    *_, t, m, s = small
    t = split(t)
    first = t.epoch[np.maximum(t.week, 0)] == 0
    wild = np.abs(np.nan_to_num(m[60].size)) > 1.5
    s = s._replace(context={"FOUR_5M_AGREES": wild & ~first, "PAIR_5M_AGREES": wild & ~first, "LBMA_PM +0 TO +10": wild, "VIX_HIGH_THIS_YEAR": wild}, clock=("LBMA_PM +0 TO +10",))
    table = study.when(t, m[60], s, 1.5, 60).groupby("context").first()
    assert table.epochs.to_dict() == {"FOUR_5M_AGREES": 3, "PAIR_5M_AGREES": 4, "LBMA_PM +0 TO +10": 4, "VIX_HIGH_THIS_YEAR": 4}
    assert table.holds["FOUR_5M_AGREES"] == 1 and table.holds["PAIR_5M_AGREES"] == 0 and table.holds["VIX_HIGH_THIS_YEAR"] == 1 and table.holds["LBMA_PM +0 TO +10"] == 1


# The coin


def test_the_coin_turns_gold_and_the_others_in_the_same_bar(small):
    bars, o, t, _, s = small
    coin, way = moves.coin_bars(bars, 9), np.random.default_rng(9).choice((-1.0, 1.0), len(bars))
    got = study.coin_prices(t, s.prices, 9)
    np.testing.assert_allclose(np.diff(np.log(coin.close)), np.diff(np.log(bars.close)) * way[1:], atol=1e-12)
    for k, v in s.prices.items():
        a, b = np.diff(v), np.diff(got[k])
        ok = np.isfinite(a)
        assert np.array_equal(np.isfinite(v), np.isfinite(got[k]))
        np.testing.assert_allclose(b[ok], (a * way[1:])[ok], atol=1e-10)
    turned = study.coin_outside(moves.tape(coin, BEGIN), o, 9)
    for k in ("YEN", "STOCKS"):
        a, b = o.hourly[k].diff().abs(), turned.hourly[k].diff().abs()
        assert k != "STOCKS" or np.allclose(a[1:], b[1:])
        assert abs(np.corrcoef(o.hourly[k].diff()[1:], turned.hourly[k].diff()[1:])[0, 1]) < 0.15
    at = turned.hourly["YEN"].index[500:900]
    np.testing.assert_allclose(turned.hourly["YEN"][at].diff()[1:], turned.five["YEN"][at].diff()[1:], atol=1e-10)
    assert turned.releases is o.releases and np.allclose(turned.daily["VIX"].diff().abs()[1:], o.daily["VIX"].diff().abs()[1:])


# The files


def test_daily_values_are_known_late_and_cut_at_the_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(checked, "FRED", tmp_path)
    text = {"VIXCLS": "observation_date,VIXCLS\n2026-06-25,15\n2026-06-26,16\n2026-06-29,.\n2026-06-30,17\n2026-07-01,unread\n", "DFII10": "observation_date,DFII10\n2026-06-25,2.0\n2026-06-26,2.1\n2026-06-29,2.2\n2026-06-30,2.3\n2026-07-02,unread\n"}
    monkeypatch.setattr(checked, "raw", lambda path, sha=None: text[path.stem].encode())
    vix, real = outside.daily("VIXCLS"), outside.daily("DFII10")
    assert vix.to_dict() == {pd.Timestamp(f"2026-06-{d} 21:00", tz="UTC"): v for d, v in ((25, 15.0), (26, 16.0), (30, 17.0))}
    assert real.to_dict() == {pd.Timestamp("2026-06-26 21:00", tz="UTC"): 2.0, pd.Timestamp("2026-06-29 21:00", tz="UTC"): 2.1, pd.Timestamp("2026-06-30 21:00", tz="UTC"): 2.2}  # Friday's yield is told on Monday, and the one of 30 June after the seal
    assert max(vix.index[-1], real.index[-1]) < SEALED_FROM
    text["DFII10"] = "observation_date,DFII10\n2026-05-21,2.0\n2026-05-22,2.1\n2026-05-26,2.2\n"
    assert [str(v) for v in outside.daily("DFII10").index.tz_convert("America/New_York").tz_localize(None)] == ["2026-05-22 17:00:00", "2026-05-26 17:00:00", "2026-05-27 17:00:00"]  # the Monday between was Memorial Day


@pytest.mark.skipif(not checked.GOLD.is_dir(), reason="the price files are not on this computer")
def test_the_daily_files():
    for name in ("VIXCLS", "DFII10"):
        v = outside.daily(name)
        assert v.index[-1] < SEALED_FROM and v.index[0] < pd.Timestamp("2009-01-01", tz="UTC") and v.index.is_monotonic_increasing and np.isfinite(v).all()
