"""The order book study, every number counted once more in another way. These catch errors that were put in on purpose and that the other tests let through. Invented prices and trades only."""

import io
import json
import sys

import numpy as np
import pandas as pd
import pytest

from gx1.data import SEALED_FROM
from gx1.features import gc_flow_windows_v1 as flow
from gx1.features import new_york
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_book_v1 as run
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import big_moves_v1 as moves
from gx1.studies import us10y_lead_v1 as lead
from tests.test_big_moves_book_v1 import MINUTE, read, trades
from tests.test_big_moves_v1 import BEGIN, split
from tests.test_us10y_lead_v1 import market

PROFILES, LEVELS = ("4H", "DAY", "YESTERDAY", "FIVE_DAYS"), ("poc", "vah", "val", "high", "low")
TWINS = {"buy": "sell", "bid_refill_contracts": "ask_refill_contracts", "bid_depletion_contracts": "ask_depletion_contracts", "tw_bid_contracts": "tw_ask_contracts", "buy_size_max_contracts": "sell_size_max_contracts"}
SIDED = ("ofi_contracts", "tw_imbalance", "tw_order_count_imbalance", "tw_microprice_offset_ticks")
PRICES = ("high_tick", "low_tick", "close_tick")
NEAR_LEVELS = "book_levels_near"  # another name than the one of the price, see the last test but one


def busy(bars):
    """Up to three minutes of trades in a bar, three new contracts, two of them within half an hour, and a distance to spot that drifts. Some bars without a trade, three hours without any, two
    thin days, minutes without trades, and quotes that cannot be used."""
    n, rng, made, rows = len(bars), np.random.default_rng(9), [], []
    still = (rng.random(n) < 0.02) | (np.isin(new_york.trading_day(bars.time), (60, 61)) & (rng.random(n) < 0.65))
    still[:300] = still[12000:12040] = True
    drift = np.round(30 * np.sin(np.arange(n) / 400)).astype(int)
    for back in (3, 2, 0):
        m, d = trades(bars, seed=20 + back, change=(14000, 14006, 18000))
        move, on, (no_ofi, no_bbo, no_size) = drift + rng.integers(-4, 5, n), ~still & (rng.random(n) < 0.8), rng.random((3, n)) < 0.04
        m = m.assign(bar_start_ns=m.bar_start_ns - back * MINUTE.value, covered_ns=rng.integers(1, 7, n) * 10**10, ofi_valid=~no_ofi, bbo_valid=~no_bbo, **{k: m[k] + move for k in PRICES})
        m = m.astype({k: float for k in (*flow.QUOTE, *flow.STATE, *TWINS, *TWINS.values()) if k not in ("buy", "sell")})
        m.loc[no_ofi, list(flow.QUOTE)], m.loc[no_bbo, ["tw_bid_contracts", "tw_ask_contracts", *flow.STATE]], m.loc[no_size, "buy_size_max_contracts"] = 1e6, 1e6, np.nan
        m.loc[~on, ["volume", "buy", "sell", "trades"]], m.loc[~on, list(PRICES)] = 0, 99999
        made.append(m[on | (rng.random(n) < 0.5)])
        rows.append(d.assign(bar_start_ns=d.bar_start_ns - back * MINUTE.value, price_tick=d.price_tick + np.repeat(move, 4))[np.repeat(on, 4)])
    return tuple(pd.concat(k).sort_values("bar_start_ns", kind="stable", ignore_index=True) for k in (made, rows))


@pytest.fixture(scope="module")
def wide():
    """Gold has two holes and ends before the futures."""
    bars, note = market(stop="2012-03-20", seed=3)
    minutes, ladder = busy(bars)
    bars = bars.drop(index=[*range(9000, 9004), 15000, 15001]).iloc[:-30].reset_index(drop=True)
    t, m, price, s, at = read(bars, note, minutes, ladder)
    fut, move = book.futures(t, minutes)
    return bars, minutes, ladder, (t, m, price, s, at), fut, move, book.profiles(t, fut, ladder, move)


def bar_by_hand(t, start):
    """The gold bar that opens with the five minutes this minute is in, or the next one when gold was closed."""
    start = np.asarray(start)
    return np.searchsorted(t.clock, start - start % (5 * MINUTE.value))


def traded(t, minutes):
    bar = bar_by_hand(t, minutes.bar_start_ns)
    return minutes.assign(bar=bar)[(minutes.volume > 0) & (bar < len(t.clock))]


def last_days(t, minutes):
    """The bars of a contract on its last day in UTC."""
    d = traded(t, minutes)
    newest = d.groupby("bar").contract_index.last().reindex(range(len(t.clock))).ffill().to_numpy()
    day, out = pd.DatetimeIndex(t.bars.time).floor("D"), np.zeros(len(t.clock), bool)
    for c in sorted(set(d.contract_index))[:-1]:
        at = d.bar[d.contract_index == c].max()
        out |= (day == day[at]) & (newest <= c) & (np.arange(len(out)) <= at)
    return out


def per(t, bar, v):
    return np.bincount(bar, np.nan_to_num(np.asarray(v, float)), len(t.clock))


def ago(v, k):
    return np.r_[np.full(k, np.nan), np.asarray(v, float)[:-k]]


def three(up, down):
    return np.asarray(up).astype(int) - np.asarray(down).astype(int)


def same(got, want, text=""):
    np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), rtol=1e-6, atol=1e-9, err_msg=text)


# What the plan says


def test_the_numbers_are_those_of_the_plan():
    assert (book.TICK, book.DAY, book.ROW, book.VALUE, book.NEAR, book.CLEAR, book.RECENT, book.SPANS) == (0.1, 276, 0.1, 0.7, 0.25, 0.1, 6, {"15m": 3, "1h": 12, "4h": 48})
    assert run.PARTS == {"2024 May-Dec": "2025-01-01", "2025 Jan-Jun": "2025-07-01", "2025 Jul-Dec": "2026-01-01", "2026 Jan-Jun": "2026-07-01"} and run.LEAST_WEEKS == 15 and run.START == pd.Timestamp("2024-05-13", tz="UTC")
    assert book.SWAP == TWINS and book.TURNS == SIDED


def test_files_are_read_with_their_checksum_and_never_past_the_seal(wide, monkeypatch):
    _, minutes, ladder, *_ = wide
    stamp, sizes = SEALED_FROM.value + MINUTE.value * np.arange(-6, 4), ["buy_size_max_contracts", "sell_size_max_contracts"]
    files = {"M1_GC_INPUTS": minutes.iloc[2000:2010].drop(columns=sizes).assign(bar_start_ns=stamp), "FOOTPRINT_M1_LEVELS": ladder.iloc[:10].assign(bar_start_ns=stamp),
             "M1_TRADE_SIZE_STATISTICS_UNMASKED": pd.DataFrame(dict(bar_start_ns=stamp[1:], buy_size_max_contracts=np.arange(9) + 1.0, sell_size_max_contracts=np.arange(9) + 21.0))}
    def raw(path, sha):
        assert sha == book.SHA[path.stem]
        out = io.BytesIO()
        files[path.stem].to_parquet(out)
        return out.getvalue()
    monkeypatch.setattr(book.checked, "raw", raw)
    m, rows = book.load()
    assert m.bar_start_ns.tolist() == rows.bar_start_ns.tolist() == stamp[:6].tolist()
    assert np.isnan(m.buy_size_max_contracts[0]) and m.buy_size_max_contracts[1:].tolist() == [1, 2, 3, 4, 5] and m.sell_size_max_contracts[1:].tolist() == [21, 22, 23, 24, 25]


# The book at each bar


def test_the_price_on_one_scale_by_hand(wide):
    _, minutes, _, (t, *_), fut, move, _ = wide
    spot, bars, want = t.bars.close.to_numpy() / 0.1, {}, np.full((len(t.clock), 3), np.nan)
    for i, *row in traded(t, minutes)[["bar", "contract_index", *PRICES]].itertuples(index=False):
        bars.setdefault(i, []).append(row)
    shift, held, far = {3: 0}, 3, []
    for i in sorted(bars):
        contract, _, _, close = bars[i][-1]
        if contract != held:
            shift[contract] = shift[held] - round(close - spot[i] - np.median([v for c, v in far[-12:] if c == held]))
        held = contract
        far.append((contract, close - spot[i]))
        want[i] = [max(r[1] for r in bars[i]), min(r[2] for r in bars[i]), close] + np.full(3, shift[contract])
    assert move == shift and sorted(shift) == [3, 4, 5, 6] and abs(shift[6] + 900) < 40 and shift[5] < shift[4] - 250
    np.testing.assert_array_equal(fut[["high", "low", "close"]], want)
    assert len(bars) < len(t.clock) - 400 and fut.close[9000] == close_of(minutes, t, 9000) and (fut.high - fut.low).max() > 8


def close_of(minutes, t, i):
    """The last trade before the close of bar i, which also holds what was traded while gold was closed before it."""
    return minutes[(minutes.volume > 0) & (minutes.bar_start_ns < t.clock[i] + 5 * MINUTE.value)].close_tick.iloc[-1]


def value_by_hand(vol, half):
    """Point of control, top and floor of the value, as places in `vol`, which begins and ends with a price that was traded."""
    place, total, wide_ = np.arange(len(vol)), vol.sum(), 2 * half + 1
    row = [vol[max(p - half, 0) : p + half + 1].sum() for p in place]
    mean = (place * vol).sum() / total
    poc = min(place, key=lambda p: (-row[p], abs(p - mean), p))
    top, floor, used = min(poc + half, len(vol) - 1), max(poc - half, 0), row[poc]
    while used < 0.7 * total:
        over, under = vol[top + 1 : top + 1 + wide_].sum() if top < len(vol) - 1 else -1, vol[max(floor - wide_, 0) : floor].sum() if floor > 0 else -1
        top, floor = min(top + wide_, len(vol) - 1) if over >= under else top, max(floor - wide_, 0) if under >= over else floor
        used = vol[floor : top + 1].sum()
    return poc, top, floor


def test_each_profile_by_hand(wide):
    _, _, ladder, (t, *_), fut, move, made = wide
    close, now = t.bars.close.to_numpy(), fut.close.to_numpy()
    bar = bar_by_hand(t, ladder.bar_start_ns)
    tick, sold = ladder.price_tick.to_numpy() + ladder.contract_index.map(move).to_numpy(), ladder.sell.to_numpy()
    begins = np.flatnonzero(np.r_[True, t.day[1:] != t.day[:-1]])
    thin = begins[[61, 62, 63, 66, 67]]
    look = np.unique(np.r_[np.random.default_rng(2).choice(np.flatnonzero(t.week >= 0), 30, replace=False), begins[40] + np.arange(9, 15), 8996 + np.arange(0, 60, 9), 12010 + np.arange(0, 60, 5), 13996 + np.arange(0, 30, 5), thin + 100, begins[30] + [20, 275]])
    unknown = {k: 0 for k in PROFILES}
    for i in look:
        day = t.day[i]
        level = (t.atr / close)[max(begins[day] - 5519, 0) : begins[day] + 1]
        half = max(round((np.nanmean(level) * close[begins[day]] - 1) / 2), 0)
        for p, (a, b, least) in {"4H": (i - 47, i, 24), "DAY": (begins[day], i, 12), "YESTERDAY": (begins[day - 1], begins[day] - 1, 138), "FIVE_DAYS": (begins[day - 5], begins[day] - 1, 1104)}.items():
            on, got = (bar >= a) & (bar <= b), made[p].iloc[i]
            if len(np.unique(bar[on])) < least or np.isnan(now[i]):
                unknown[p] += 1
                assert got.isna().all(), (i, p)
                continue
            low = tick[on].min()
            bought, lost, rest = (np.bincount(tick[on] - low, v[on]).astype(int) for v in (ladder.buy.to_numpy(), sold, ladder.unknown.to_numpy()))
            vol, net, here = bought + lost + rest, bought - lost, int(now[i]) - low
            poc, top, floor = value_by_hand(vol, half)
            place, near = np.arange(len(vol)), round(t.atr[i] / 0.1)
            want = dict(poc=low + poc, vah=low + top, val=low + floor, high=tick[on].max(), low=low, total=vol.sum(), above=vol[place > here].sum(), below=vol[place < here].sum(), close_up=vol[(place > here) & (place <= here + near)].sum(),
                        close_down=vol[(place < here) & (place >= here - near)].sum(), net_up=net[place > here].sum(), net_down=net[place < here].sum())
            assert got.to_dict() == want, (i, p)
    assert min(unknown.values()) > 0 and max(unknown.values()) < len(look) / 2


def test_row_width_and_mean_price_are_those_of_the_window():
    """Two bars: one trade far away, and then 30 contracts on both 10 and 20, and 5 on 11. The mean of the second bar is 14.7."""
    first, tick, sold = np.array([0, 1, 4]), np.array([90, 10, 11, 20]), np.array([500, 30, 5, 30])
    got = book._profile(np.array([0, 1, 1]), np.array([0, 1, 1]), first, tick, sold, -sold, np.full(3, 15.0), np.full(3, 50), np.array([0, 0, 1]), 100)
    assert got[:, :5].tolist() == [[90, 90, 90, 90, 90], [10, 20, 10, 20, 10], [11, 20, 10, 20, 10]] and got[2, 5:].tolist() == [65, 30, 35, 30, 35, -30, -35]
    assert book._area(np.array([3, 7]), 0, 1, 0, 10, 0.7) == (1, 1, 1)  # 7 of 10 are 70 percent


def test_each_field_of_the_profiles_by_hand(wide):
    *_, (t, _, _, s, _), fut, _, made = wide
    unit, now, want = t.atr / 0.1, fut.close.to_numpy(), {}
    for p in PROFILES:
        v, k = {q: made[p][q].to_numpy() for q in made[p]}, p.lower()
        middle = (v["high"] + v["low"]) / 2
        want |= {f"{q}_{k}": (now - v[q]) / unit for q in LEVELS} | {f"width_{k}": (v["vah"] - v["val"]) / unit, f"lean_{k}": (v["poc"] - middle) / (v["high"] - middle), f"most_below_{k}": (v["below"] - v["above"]) / v["total"],
                                                                     f"room_{k}": 1 - 2 * v["close_up"] / (v["close_up"] + v["close_down"]), f"net_{k}": (v["net_down"] + v["net_up"]) / v["total"],
                                                                     f"losers_{k}": (np.where(v["net_down"] < 0, -v["net_down"], 0) - np.where(v["net_up"] > 0, v["net_up"], 0) + 0 * v["total"]) / v["total"]}
    poc = [made[p].poc.to_numpy() for p in PROFILES]
    want |= dict(poc_4h_moved=(poc[0] - ago(poc[0], 12)) / unit, poc_day_moved=np.where(ago(t.day, 12) == t.day, poc[1] - ago(poc[1], 12), np.nan) / unit, poc_day_from_yesterday=(poc[1] - poc[2]) / unit, poc_yesterday_from_five_days=(poc[2] - poc[3]) / unit,
                 poc_cluster=(np.maximum.reduce(poc) - np.minimum.reduce(poc)) / unit)
    for k, v in want.items():
        same(s.fields[k], v, k)
        assert np.isfinite(v[t.week >= 0]).mean() > 0.7, k
    far = np.stack([want[f"{q}_{p.lower()}"] for p in PROFILES for q in ("poc", "vah", "val")], 1)
    for i in range(0, len(far), 7):
        prices = sorted(v for v in far[i] if abs(v) <= 0.25)
        if np.isnan(far[i]).any():
            assert np.isnan(s.fields[NEAR_LEVELS][i])  # one of the four is not known yet
            continue
        assert s.fields[NEAR_LEVELS][i] == (1 + sum(b - a > 0.05 for a, b in zip(prices, prices[1:])) if prices else 0)
    old = {f"{k}_{w}" for k in (*flow.SIGNED, *flow.PLAIN) for w in flow.WINDOWS}
    assert len(want) + 1 == 50 and set(s.fields) - set(want) - old == {NEAR_LEVELS, "one_sided_1h", *(f"{k}_{w}" for k in ("depth", "large", "absorbed") for w in ("15m", "1h", "4h"))} and len(s.fields.columns) == 108


def test_the_last_day_of_a_contract_is_the_one_before_the_new_one(wide):
    """One new contract comes at midnight in UTC, as they do, and one at noon. A minute without trades says nothing about the contract."""
    bars, minutes, _, (t, *_), *_ = wide
    day, at = pd.DatetimeIndex(bars.time).floor("D"), pd.DatetimeIndex(bars.time)
    begins = pd.to_datetime(["2012-02-08 00:00", "2012-02-22 12:00"], utc=True)
    one = pd.DataFrame(dict(bar_start_ns=t.clock, contract_index=3 + np.searchsorted(begins, at, side="right"), volume=10))
    empty = pd.DataFrame(dict(bar_start_ns=[pd.Timestamp("2012-01-17 09:02", tz="UTC").value, pd.Timestamp("2012-02-29 09:02", tz="UTC").value], contract_index=[4, 3], volume=0))
    got = book.thin_days(t, pd.concat([one, empty]).sort_values("bar_start_ns", ignore_index=True))
    want = (day == pd.Timestamp("2012-02-07", tz="UTC")) | ((day == pd.Timestamp("2012-02-22", tz="UTC")) & (at < begins[1]))
    assert np.array_equal(got, want) and want.sum() == 276 + 144


def test_the_last_day_is_found_when_the_old_contract_has_the_first_minute_after_midnight(wide):
    """So it is in nine of the eleven changes in the bought file: the last trade of the old contract is at 00:00, and the first of the new at 00:01."""
    bars, _, _, (t, *_), *_ = wide
    day, start = pd.DatetimeIndex(bars.time).floor("D"), np.sort(np.r_[t.clock, t.clock + MINUTE.value])
    got = book.thin_days(t, pd.DataFrame(dict(bar_start_ns=start, contract_index=3 + (start >= pd.Timestamp("2012-02-08 00:01", tz="UTC").value), volume=10)))
    assert got[day == pd.Timestamp("2012-02-07", tz="UTC")].all() and got.sum() <= 276 + 1


def test_each_field_of_the_flow_by_hand(wide):
    _, minutes, _, (t, _, _, s, _), _, _, _ = wide
    x, d, close, n = s.fields, traded(t, minutes), t.bars.close.to_numpy(), len(t.clock)
    held = np.where(d.bbo_valid, d.covered_ns, 0)
    time, thick, most, least = per(t, d.bar, held), per(t, d.bar, (d.tw_bid_contracts + d.tw_ask_contracts) * held), per(t, d.bar, d.buy_size_max_contracts), per(t, d.bar, d.sell_size_max_contracts)
    own = d[d.bar_start_ns < t.clock[d.bar] + 5 * MINUTE.value]
    own = own[own.bar_start_ns >= t.clock[own.bar]]  # the older module leaves out what was traded while gold was closed
    bought, sold, there = per(t, own.bar, own.buy), per(t, own.bar, own.sell), per(t, own.bar, own.volume) > 0
    last = own.groupby("bar").close_tick.last().reindex(range(n)).to_numpy() * 0.1 - close
    look = np.unique(np.r_[np.random.default_rng(5).choice(np.arange(7000, n), 60, replace=False), np.arange(9000, 9060, 7), np.arange(11995, 12080, 5), np.arange(13700, 14060, 9), np.arange(1400, 6900, 400)])
    thin = last_days(t, minutes)
    assert 250 < thin.sum() < 600 and not thin[14006:14100].any() and thin[13900:14000].all()
    for name, k in (("15m", 3), ("1h", 12), ("4h", 48)):
        went = np.where(t.clock - ago(t.clock, k) <= k * 5 * MINUTE.value, close - ago(close, k), np.nan) / t.atr
        delta, known = x[f"delta_{name}"].to_numpy(float), []
        for i in look:
            on, month = slice(i - k + 1, i + 1), slice(max(i - 5519, 0), i + 1)
            known.append(there[i] and there[on].sum() >= k / 2 and not thin[on].any())
            got = [x[f"{q}_{name}"][i] for q in ("delta", "depth", "large", "absorbed")]
            if not known[-1]:
                assert np.isnan(got).all(), (name, i)
                continue
            same(got[:3], [(bought[on].sum() - sold[on].sum()) / (bought[on].sum() + sold[on].sum()), np.log(thick[on].sum() / time[on].sum() / (thick[month].sum() / time[month].sum())), (most[on].sum() - least[on].sum()) / (most[on].sum() + least[on].sum())], f"{name} {i}")
            same(got[3], delta[i] / np.sqrt(np.nanmean(delta[month] ** 2)) - went[i] / np.sqrt(np.nanmean(went[month] ** 2)), f"absorbed {name} {i}")
        assert 0 < np.mean(known) < 1
    for i in range(16000, 17000, 50):
        assert x.basis_1h[i] == pytest.approx((last[i] - np.nanmean(last[i - 11 : i + 1])) / t.atr[i] if there[i - 11 : i + 1].sum() >= 6 and not thin[i - 11 : i + 1].any() else np.nan, abs=1e-4, nan_ok=True)
    same(x.one_sided_1h, np.abs(x.delta_1h.to_numpy(float)))
    raw = flow.fields(minutes, t.clock + 5 * MINUTE.value, close, t.atr)
    for k in raw:
        if k.endswith("_1d"):
            same(x[k], raw[k], k)  # a whole day is not emptied, only the shorter spans
    assert np.isfinite(x.delta_1d[thin]).mean() > 0.9


# What is called what


def test_each_context_by_hand(wide):
    *_, (t, m, price, s, _), fut, _, made = wide
    unit, now, x, known, want = t.atr / 0.1, fut.close.to_numpy(), s.fields, m[60].known, {}
    for name, k in {"VALUE_4H": "width_4h", "VALUE_DAY": "width_day", "VALUE_YESTERDAY": "width_yesterday", "VALUE_FIVE_DAYS": "width_five_days", "VOLUME_15M": "volume_15m", "VOLUME_1H": "volume_1h", "TRADE_SIZE_1H": "size_1h", "SPREAD_1H": "spread_1h",
                    "DEPTH_15M": "depth_15m", "DEPTH_1H": "depth_1h", "POC_CLUSTER": "poc_cluster", "ONE_SIDED_1H": "one_sided_1h"}.items():
        v = x[k].astype(float)
        low, high = v[known].dropna().quantile([0.2, 0.8])
        want |= {f"{name}_LOW": v <= low, f"{name}_HIGH": v >= high}
        assert s.cuts[name] == pytest.approx((low, high))
    with np.errstate(invalid="ignore"):
        for p in PROFILES:
            poc, vah, val, high, low = (made[p][k].to_numpy() for k in LEVELS)
            to = {k: np.abs(now - v) <= 0.25 * unit for k, v in dict(poc=poc, vah=vah, val=val, high=high, low=low).items()}
            want |= {f"INSIDE_VALUE_{p}": (val <= now) & (now <= vah), f"OUTSIDE_VALUE_{p}": (now < val) | (now > vah), f"AT_POC_{p}": to["poc"], f"AT_VALUE_EDGE_{p}": to["vah"] | to["val"], f"AT_TOP_OR_FLOOR_{p}": to["high"] | to["low"]}
        gold = state.gold_moved(t, 12)
        up, down, buyers, sellers = gold > 0, gold < 0, x.delta_1h.to_numpy() > 0, x.delta_1h.to_numpy() < 0
    want |= dict(BOOK_LEVELS_0=x[NEAR_LEVELS] == 0, BOOK_LEVELS_2_OR_MORE=x[NEAR_LEVELS] > 1, PRICE_AND_BUYERS_AGREE=(up & buyers) | (down & sellers), PRICE_AND_BUYERS_APART=(up & sellers) | (down & buyers))
    want |= {k: price.context[k] for k in ("BB_WIDTH_LOW", "EMA_CLUSTER_LOW", "ATR_Z_LOW", "ATR_Z_HIGH", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY")}
    assert set(s.context) == set(want) and s.time is price.time and len(s.time) > 30
    for k, v in want.items():
        np.testing.assert_array_equal(s.context[k], v, err_msg=k)


def test_each_sign_by_hand(wide):
    *_, (t, m, price, s, _), fut, _, made = wide
    unit, x, known = t.atr / 0.1, {k: s.fields[k].to_numpy(float) for k in s.fields}, m[60].known
    high, low, now = (fut[k].to_numpy() for k in ("high", "low", "close"))
    hour, half_hour = ago(now, 12), ago(now, 6)
    top6, floor6 = (np.r_[np.full(5, np.nan), how(np.lib.stride_tricks.sliding_window_view(v, 6), 1)] for v, how in ((high, np.max), (low, np.min)))  # unknown when one of the six is
    want = {k: price.sides[k] for k in ("GOLD_15M", "GOLD_1H", "NOTE_15M", "NOTE_1H", "UP")}
    def fifth(k, v):
        limit = pd.Series(np.abs(v))[known].dropna().quantile(0.8)
        assert s.cuts[k] == pytest.approx(limit)
        return three(v >= limit, v <= -limit)
    with np.errstate(invalid="ignore"):
        for name, k in {"DELTA": "delta", "FLOW": "ofi", "WAITING": "imbalance", "MICRO": "micro", "REFILL": "refill", "LARGE_TRADES": "large", "ABSORBED": "absorbed"}.items():
            for w in ("15m", "1h", "4h"):
                v, key = x[f"{k}_{w}"], f"{name}_{w.upper()}"
                want |= {f"{key}_STRONG": fifth(key, v) * (-1 if name == "ABSORBED" else 1)} | ({key: three(v > 0, v < 0)} if name in ("DELTA", "FLOW", "WAITING") else {})
        for p in PROFILES:
            poc, vah, val, top, floor = (made[p][k].to_numpy() for k in LEVELS)
            k, near, clear = p.lower(), 0.25 * unit, 0.1 * unit
            def comes(level):
                return three((np.abs(now - level) <= near) & (hour < level - near), (np.abs(now - level) <= near) & (hour > level + near))
            want |= {f"SIDE_OF_POC_{p}": three(now >= poc + near, now <= poc - near), f"OUT_OF_VALUE_{p}": three(now > vah + clear, now < val - clear),
                     f"BACK_IN_VALUE_{p}": three((floor6 < val - clear) & (now > val) & (now <= vah), (top6 > vah + clear) & (now < vah) & (now >= val)), f"THROUGH_POC_{p}": three((now > poc + clear) & (half_hour < poc - clear), (now < poc - clear) & (half_hour > poc + clear)),
                     f"COMES_TO_POC_{p}": comes(poc), f"COMES_TO_VALUE_EDGE_{p}": three(comes(vah) == 1, comes(val) == -1), f"AT_TOP_{p}": three(np.abs(top - now) <= near, np.abs(now - floor) <= near), f"POC_HIGH_IN_{p}": three(3 * (poc - floor) >= 2 * (top - floor), 3 * (top - poc) >= 2 * (top - floor)),
                     f"ROOM_{p}": fifth(f"ROOM_{p}", x[f"room_{k}"]), f"LOSERS_{p}": fifth(f"LOSERS_{p}", x[f"losers_{k}"])}
            want |= {f"NET_{p}_STRONG": fifth(f"NET_{p}", x[f"net_{k}"])} if p != "4H" else {}
            want |= {f"BEYOND_{p}": three(now > top + clear, now < floor - clear)} if p in ("YESTERDAY", "FIVE_DAYS") else {}
        for k in ("poc_4h_moved", "poc_day_moved", "poc_day_from_yesterday", "poc_yesterday_from_five_days"):
            want[k.upper()] = three(x[k] >= 0.25, x[k] <= -0.25)
        over, under = (np.all([f(now, made[p].poc.to_numpy()) for p in PROFILES], axis=0) for f in (np.greater, np.less))
    want["SAME_SIDE_OF_ALL_POCS"] = three(over, under)
    assert set(s.sides) == set(want)
    for k, v in want.items():
        np.testing.assert_array_equal(s.sides[k], v, err_msg=k)
        assert k == "UP" or min((v[known] == 1).sum(), (v[known] == -1).sum()) > 20, k


def test_from_which_side_the_price_came_by_hand(wide):
    *_, (t, _, price, _, at), fut, _, made = wide
    now, gold, far, want = fut.close.to_numpy(), t.bars.close.to_numpy(), state.pairs_of_levels(t, price.fields), {}
    levels = {f"{k.upper()}_{p}": (now, made[p][k].to_numpy(), t.atr / 0.1) for p in PROFILES for k in LEVELS} | {f"PRICE {k}_{side}": (gold, gold + far[k][i] * t.atr, t.atr) for k in ("YESTERDAY", "RANGE_H4", "RANGE_D1", "LEVEL_H1", "LEVEL_H4") for i, side in enumerate(("HIGH", "LOW"))}
    levels |= {f"PRICE ROUND_{n}": (gold, n * np.round(gold / n), t.atr) for n in (50, 100)}
    top, floor = new_york.yesterday(t.bars)
    same(levels["PRICE YESTERDAY_HIGH"][1], top)
    same(levels["PRICE YESTERDAY_LOW"][1], floor)
    for k, (v, level, unit) in levels.items():
        here, before = np.abs(v - level) <= 0.25 * unit, ago(v, 12)
        want |= {f"{k} FROM_BELOW": here & (before < level - 0.25 * unit), f"{k} FROM_ABOVE": here & (before > level + 0.25 * unit)}
    for k in (*(f"{k} FROM_{way}" for p in ("{}_4H", "{}_DAY", "PRICE RANGE_H4_{}", "PRICE RANGE_D1_{}") for k, way in ((p.format("HIGH"), "ABOVE"), (p.format("LOW"), "BELOW"))),):
        assert not want[k][t.week >= 0].any()
        del want[k]
    assert set(at) == set(want)
    for k, v in want.items():
        np.testing.assert_array_equal(at[k], v, err_msg=k)
        assert v[t.week >= 0].any(), k


def test_which_fields_turn_and_how(wide):
    x = wide[3][3].fields
    back, other = book.turned(x), {"vah": "val", "val": "vah", "high": "low", "low": "high"}
    plain = {NEAR_LEVELS, "poc_cluster", "one_sided_1h", *(f"width_{p.lower()}" for p in PROFILES), *(f"{k}_{w}" for k in ("volume", "size", "spread", "depth") for w in ("15m", "1h", "4h", "1d"))}
    for k in x:
        kind, _, rest = k.partition("_")
        same(back[k], x[k] if k in plain else -x[f"{other[kind]}_{rest}"] if kind in other else -x[k], k)
    assert list(back) == list(x)


# The coin


def test_the_coin_turns_every_trade_by_hand(wide):
    bars, minutes, ladder, (t, *_), fut, move, _ = wide
    got, rows = book.coin_book(t, minutes, ladder, 6)
    way, close, n = np.random.default_rng(6).choice((-1, 1), len(t.clock)), fut.close.to_numpy(), len(t.clock)
    gold, coin = np.diff(np.log(bars.close)), np.diff(np.log(moves.coin_bars(bars, 6).close))
    same(coin, gold * np.sign(coin) * np.sign(gold))
    assert np.array_equal(np.sign(coin) * np.sign(gold), way[1:])  # the same coin as the gold bars
    was, is_, (old, new) = np.full(n, np.nan), np.full(n, np.nan), [close[np.isfinite(close)][0]] * 2
    for i in np.flatnonzero(np.isfinite(close)):
        was[i], is_[i] = old, new
        old, new = close[i], new * (close[i] / old) ** way[i]
    def place(d, k):
        bar = bar_by_hand(t, d.bar_start_ns)
        return np.round(is_[bar] * ((d[k] + d.contract_index.map(move)) / was[bar]) ** way[bar])
    on = traded(t, minutes)
    now, turn = got.loc[on.index], way[on.bar] < 0
    ticks = {k: place(on, k).to_numpy() for k in PRICES}
    assert np.array_equal(now.close_tick, ticks["close_tick"]) and np.array_equal(now.high_tick, np.where(turn, ticks["low_tick"], ticks["high_tick"])) and np.array_equal(now.low_tick, np.where(turn, ticks["high_tick"], ticks["low_tick"]))
    for a, b in TWINS.items():
        np.testing.assert_array_equal(now[a], np.where(turn, on[b], on[a]), err_msg=a)
        np.testing.assert_array_equal(now[b], np.where(turn, on[a], on[b]), err_msg=b)
    for k in set(minutes) - set(PRICES) - set(TWINS) - set(TWINS.values()):
        np.testing.assert_array_equal(now[k], np.where(turn, -on[k], on[k]) if k in SIDED else on[k], err_msg=k)
    bar = bar_by_hand(t, ladder.bar_start_ns)
    old_rows = ladder[bar < n]
    new_rows, turn = rows.loc[old_rows.index], way[bar[bar < n]] < 0
    assert np.array_equal(new_rows.price_tick, place(old_rows, "price_tick")) and np.array_equal(new_rows.unknown, old_rows.unknown) and np.array_equal(new_rows.contract_index, old_rows.contract_index)
    assert np.array_equal(new_rows.buy, np.where(turn, old_rows.sell, old_rows.buy)) and np.array_equal(new_rows.sell, np.where(turn, old_rows.buy, old_rows.sell))


# The run


@pytest.mark.parametrize("seed", [None, 4])
def test_gold_and_book_get_the_same_coin_and_the_weeks_their_part(wide, monkeypatch, seed):
    bars, minutes, ladder, (_, _, price, *_), *_ = wide
    asked = {}
    def load(until, first):
        asked["load"] = (until, first)
        return bars
    def told(t, known, *more):
        asked["book" if more else "price"] = (t, known, *more)
        return ("BOOK", "AT") if more else price
    for where, name, what in ((run.data, "load", load), (run.book, "load", lambda: (minutes, ladder)), (run.state, "read", told), (run.book, "read", told), (run, "START", BEGIN), (run, "PARTS", {"a": "2012-01-01", "b": "2012-02-01", "c": "2012-03-01", "d": "2012-07-01"})):
        monkeypatch.setattr(where, name, what)
    t, m, one, s, at, used = run.prepare(seed)
    assert asked["load"] == (SEALED_FROM, "2023-06-01") and one is price and (s, at) == ("BOOK", "AT") and t.names == ("a", "b", "c", "d") and t.least_weeks == 15
    gold, (trades_, rows) = bars if seed is None else moves.coin_bars(bars, seed), (minutes, ladder) if seed is None else book.coin_book(lead.tape(bars, BEGIN), minutes, ladder, seed)
    same(t.bars.close, gold.close)
    pd.testing.assert_frame_equal(used, trades_)
    for name in ("price", "book"):
        assert asked[name][0] is t and np.array_equal(asked[name][1], moves.moves(t, 60).known)
    assert asked["book"][2] is price
    pd.testing.assert_frame_equal(asked["book"][3], trades_)
    pd.testing.assert_frame_equal(asked["book"][4], rows)
    time = pd.DatetimeIndex(t.bars.time)
    wednesday = [(d := time[t.week == w][0] + pd.Timedelta("1D")).normalize() + pd.Timedelta(days=2 - d.dayofweek) for w in range(len(t.epoch))]  # a week begins on Sunday evening
    assert all(d.dayofweek == 2 for d in wednesday) and t.epoch.tolist() == [0 if d.year == 2011 else d.month for d in wednesday] and set(t.epoch) == {0, 1, 2, 3}


def test_rises_and_falls_by_hand_everywhere(wide):
    _, minutes, _, (t, m, _, s, _), *_ = wide
    t = split(t)
    table = run.rises_and_falls(t, m, s.fields, minutes, {(w, 1.0): moves.case(t, m[w], w, 1.0) for w in (60, 120)}).set_index(["window", "part", "when", "what"])
    d = traded(t, minutes)
    good = d[d.ofi_valid]
    bought, sold, all_, ofi = per(t, d.bar, d.buy), per(t, d.bar, d.sell), per(t, d.bar, d.volume), per(t, good.bar, good.ofi_contracts)
    traded_ = np.where(all_ > 0, all_, np.nan)
    quotes = per(t, good.bar, good.bid_refill_contracts + good.ask_refill_contracts + good.bid_depletion_contracts + good.ask_depletion_contracts)
    before = ["delta_1h", "ofi_1h", "imbalance_1h", "large_1h", "absorbed_1h", *(f"{k}_{p.lower()}" for p in PROFILES for k in LEVELS), "most_below_day", "room_day", "net_day", "losers_day", "poc_day_moved", "volume_1h", "size_1h", "depth_1h", "spread_1h", "width_4h", "width_day"]
    assert len(table) == 2 * 5 * (len(before) + 3) and table.index.is_unique and (table.limit == 1).all()
    shares, weeks = {}, {}
    for w in (60, 120):
        size = m[w].size
        for group, rows in dict(rise=np.flatnonzero(size > 1), fall=np.flatnonzero(size < -1), quiet=np.flatnonzero(np.abs(size) < 0.5)).items():
            meanwhile = []
            for i in rows:
                on = slice(i + 1, i + w // 5 + 1)
                assert m[w].end[i] == i + w // 5 or i > 8900
                on = slice(i + 1, m[w].end[i] + 1)
                b, a = bought[on].sum(), sold[on].sum()
                meanwhile.append(((b - a) / (a + b), ofi[on].sum() / quotes[on].sum(), all_[on].mean() / np.nanmean(traded_[max(i - 5519, 0) : i + 1])))
            values = {("BEFORE", k): s.fields[k].to_numpy(float)[rows] for k in before} | {("MEANWHILE", k): v for k, v in zip(("delta", "ofi", "volume"), np.array(meanwhile).T)}
            for e, part in enumerate((*t.names, "ALL")):
                here = np.ones(len(rows), bool) if part == "ALL" else t.epoch[t.week[rows]] == e
                assert here.sum() > 100
                for (when, k), v in values.items():
                    v, line = v[here][np.isfinite(v[here])], table.loc[(w, part, when, k)]
                    same([line[group], line[f"{group}_over_0"]], [np.median(v), 100 * np.mean(v > 0)], f"{w} {part} {when} {k} {group}")
                    shares[w, part, when, k, group] = 100 * np.mean(v > 0)
                    if k == "poc_day":
                        weeks[w, part, group] = (values[when, k][here] > 0, np.isfinite(values[when, k][here]), t.week[rows[here]])
    for (w, part, when, k), line in table.iterrows():
        same(line.RISE_MINUS_FALL, shares[w, part, when, k, "rise"] - shares[w, part, when, k, "fall"])
        assert line.RISE_MINUS_FALL_95[0] <= line.RISE_MINUS_FALL <= line.RISE_MINUS_FALL_95[1]
        if k == "poc_day":
            assert line.RISE_MINUS_FALL_95 == run.rise_minus_fall(t, weeks[w, part, "rise"], weeks[w, part, "fall"])["RISE_MINUS_FALL_95"]


def test_rises_minus_falls_is_drawn_again_week_by_week(wide):
    """Every other week nearly all rises are over 0, and in the others few are. So the share is far less sure than 4000 separate starts would make it."""
    rng, weeks = np.random.default_rng(3), np.arange(5, 45)
    def one(tilt, n):
        week, ok = np.sort(rng.choice(weeks, n)), rng.random(n) < 0.9
        return (rng.random(n) < 0.5 + tilt * (-1.0) ** week) | ~ok, ok, week
    rise, fall = one(0.4, 4000), one(0.1, 3000)
    got = run.rise_minus_fall(wide[3][0]._replace(epoch=np.zeros(60, int)), rise, fall)
    same(got["RISE_MINUS_FALL"], 100 * (rise[0][rise[1]].mean() - fall[0][fall[1]].mean()))
    parts = [[(yes[ok & (week == w)].sum(), (ok & (week == w)).sum()) for w in weeks] for yes, ok, week in (rise, fall)]
    again = []
    for _ in range(3000):
        drawn = rng.integers(0, len(weeks), len(weeks))
        again.append(100 * np.subtract(*(np.divide(*np.sum([p[i] for i in drawn], 0)) for p in parts)))
    low, high = np.percentile(again, (2.5, 97.5))
    assert high - low > 12 and np.abs(np.subtract(got["RISE_MINUS_FALL_95"], (low, high))).max() < 0.1 * (high - low)
    nothing = (np.zeros(3, bool), np.zeros(3, bool), np.arange(3))
    assert np.isnan(run.rise_minus_fall(wide[3][0], nothing, nothing)["RISE_MINUS_FALL"])


@pytest.mark.parametrize("more, before, noise, adds", [((1, 2, 3, 4), (2, 3, 4), 1, True), ((1, -2, 3, 4), (2, 3, 4), 1, False), ((20, 20, 20, 20), (0.5, 0.5, 0.5), 30, False), ((1, 2, 3, 4), (-2, -3, -4), 1, False)])
def test_the_book_adds_only_when_it_helps_in_every_part_and_surely_before(wide, monkeypatch, more, before, noise, adds):
    t, m, price, s, _ = wide[3]
    rng, asked = np.random.default_rng(1), []
    week = [np.repeat(np.arange(25) + 25 * e, 4) for e in range(4)]
    points, off = [rng.normal(0, 40, 100) for _ in range(4)], [rng.normal(0, noise, 100) for _ in range(4)]
    def together(t_, x, back, m_, w, keep):
        which = (asked.append(w) or len(asked) - 1) % 3  # the price, the book, both
        own = lambda extra, e: (points[e] + [0, 99, 1][which] * (extra + off[e]) - 77 * (which == 1), week[e], points[e][:9] - 500 * which, week[e][:9])  # noqa: E731
        keep |= dict(OTHER_THREE=[own(k, e) for e, k in enumerate(more)], ONLY_BEFORE=[own(k, e + 1) for e, k in enumerate(before)])
        return {}
    monkeypatch.setattr(run.moves, "together", together)
    got = run.side_by_side(t, m, price, s)
    gain = np.concatenate([k + off[e + 1] for e, k in enumerate(before)])
    for w in (60, 120):
        line = got[f"BOTH MINUS PRICE {w}"]
        np.testing.assert_allclose([line[k] for k in t.names], [k + off[e].mean() for e, k in enumerate(more)], atol=0.0051)
        assert line["only_before"] == pytest.approx(gain.mean(), abs=0.0051) and line["only_before_97_5"] == moves.interval_of_mean(gain, np.concatenate(week[1:]), 97.5) != moves.interval_of_mean(gain, np.concatenate(week[1:]), 95) and line["THE_BOOK_ADDS"] is adds
        assert adds or (min(more) < 0) + (line["only_before_97_5"][0] < 0) == 1  # one reason at a time


def test_trees_get_the_price_the_book_and_both(wide, monkeypatch):
    t, m, price, s, _ = wide[3]
    asked = []
    week = np.repeat(np.arange(12), 5)
    def together(t_, x, back, m_, w, keep):
        asked.append((x, back, w))
        own = np.full(60, float(len(asked) ** 2)) + np.tile([-1, 0, 1, 2, 3], 12)
        keep |= dict(OTHER_THREE=[(own + e * len(asked), week, own[:12], week[:12]) for e in range(4)], ONLY_BEFORE=[(own + week, week, own[:12], week[:12])] * 3)
        return len(asked)
    monkeypatch.setattr(run.moves, "together", together)
    got = run.side_by_side(t, m, price, s)
    assert {k: v for k, v in got.items() if "MINUS" not in k} == {"PRICE 60": 1, "BOOK 60": 2, "BOTH 60": 3, "PRICE 120": 4, "BOOK 120": 5, "BOTH 120": 6}
    assert got["BOTH MINUS PRICE 60"] == {**{k: 8.0 + 2 * e for e, k in enumerate(t.names)}, "only_before": 8.0, "only_before_97_5": [8.0, 8.0], "THE_BOOK_ADDS": True}
    a, b = (price.fields, state.turned(price.fields)), (s.fields, book.turned(s.fields))
    for i, (x, back, w) in enumerate(asked):
        for got, k in ((x, 0), (back, 1)):
            want = [a[k], b[k], pd.concat([a[k], b[k]], axis=1)][i % 3]
            assert w == (60, 120)[i // 3] and list(got) == list(x)
            np.testing.assert_array_equal(got.to_numpy(float), want.to_numpy(float))
    assert asked[2][0].shape[1] == price.fields.shape[1] + 108


def test_no_field_of_the_price_and_the_book_has_the_same_name(wide, monkeypatch):
    """The trees with both stop at a name that is there twice, after everything else of the one run is told."""
    t, m, price, s, _ = wide[3]
    monkeypatch.setattr(run.moves, "together", lambda t_, x, back, m_, w, keep: keep.update(OTHER_THREE=[(np.zeros(4), np.arange(4))] * 4, ONLY_BEFORE=[(np.zeros(4), np.arange(4))] * 3) or [k for k, twice in zip(x, x.columns.duplicated()) if twice])
    got = run.side_by_side(t, m, price, s)
    assert not any(v for k, v in got.items() if "MINUS" not in k) and not got["BOTH MINUS PRICE 60"]["THE_BOOK_ADDS"]


def test_a_rehearsal_tells_no_direction_and_the_run_writes_what_it_should(wide, monkeypatch, tmp_path, capsys):
    _, minutes, _, (t, m, price, s, at), *_ = wide
    log, cases = [], {(60, 2.0): "A", (120, 3.0): "B"}
    def note(name, back=None):
        return lambda *a, **k: log.append((name, a, k)) or back
    for where, name, back in ((run, "prepare", (t, m, price, s, at, minutes)), (run.moves, "shares", None), (run.moves, "study", ({"ok": 1}, {}, cases, "LISTED")), (run.moves, "tell", None), (run.moves, "when", pd.DataFrame(dict(a=[1]))), (run.moves, "short", "SHORT"),
                              (run, "rises_and_falls", pd.DataFrame(dict(a=[2]))), (run, "side_by_side", {"T": 1}), (run.checked, "code", {})):
        monkeypatch.setattr(where, name, note(name, back))
    def go(*words):
        log.clear()
        monkeypatch.setattr(sys, "argv", ["x", *words])
        run.main()
        return {k: [(a, b) for name, a, b in log if name == k] for k in {name for name, *_ in log}}
    got = go("--rehearse")
    assert set(got) == {"prepare", "shares", "study"} and got["prepare"] == [((None,), {})] and [(a[1] is one, b) for (a, b), one in zip(got["study"], (price, s))] == [(True, dict(real=False))] * 2 and got["shares"][0][0][2] is s
    got = go("--coins", "2", "--first", "7")
    assert [a for a, _ in got["prepare"]] == [(7,), (8,)] and [a[1] is one for (a, _), one in zip(got["study"], (price, s) * 2)] == [True] * 4 and set(got) == {"prepare", "study", "short"}
    for words, seed in (((), None), (("--coins", "1", "--first", "5"), 5)):
        out = tmp_path / f"out{seed}"
        got = go("--out", str(out), *words)
        assert got["prepare"] == [((seed,), {})] and [b for _, b in got["study"]] == [dict(real=True)] * 2
        for (a, b), one, turn, name in zip(got["tell"], (price, s), (state.turned, book.turned), ("PRICE", "BOOK")):
            assert a[2] is one and a[7] == out / name and a[9] is turn and b == dict(trees=False) and (out / name).is_dir()
        assert [(a[0].names, a[1] is m[a[4]], a[2] is at, *a[3:]) for a, _ in got["when"]] == [(names, True, True, *k) for k in ((2.0, 60), (3.0, 120)) for names in (t.names, ("ALL",))]
        rises = got["rises_and_falls"][0][0]
        assert rises[2] is s.fields and rises[3] is minutes and rises[4] is cases and got["side_by_side"][0][0][2] is price and got["side_by_side"][0][0][3] is s
        assert {p.name for p in out.iterdir()} == {"PRICE", "BOOK", "LEVELS_60_2.csv", "LEVELS_120_3.csv", "RISES_AND_FALLS.csv", "RESULT.json"} and json.loads((out / "RESULT.json").read_text())["together"] == {"T": 1}
        with pytest.raises(FileExistsError):
            go("--out", str(out))
        assert not log  # a folder that is there stops it before anything is measured
    late = t._replace(bars=t.bars.assign(time=t.bars.time + (SEALED_FROM - t.bars.time.iloc[-1])))
    monkeypatch.setattr(run, "prepare", lambda seed: (late, m, price, s, at, minutes))
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        go("--rehearse")
    capsys.readouterr()


def test_a_level_is_told_for_each_part_and_for_all_weeks_as_one(wide):
    _, _, _, (t, m, _, _, at), *_ = wide
    t = split(t)
    some = {k: at[k] for k in ("POC_DAY FROM_BELOW", "HIGH_YESTERDAY FROM_BELOW")}
    shown = []
    table = run.levels(t, m[60], some, 1.0, 60).set_index(["context", "epoch"])
    size = np.nan_to_num(m[60].size)
    for k, on in some.items():
        on = on & m[60].known
        line = table.loc[(k, "ALL")]
        assert line.starts == on.sum() == table.loc[k].starts.iloc[:4].sum() and line.big == (on & (np.abs(size) > 1)).sum() and np.isnan(line.up) == (line.moves < 25)
        assert line.weeks == len(np.unique(t.week[on & (np.abs(size) > 1)]))
        if line.moves >= 25:
            assert line.up == pytest.approx(100 * (size[on] > 1).sum() / line.big) and line.up_95[0] <= line.up <= line.up_95[1]
            shown.append(k)
    assert shown


def test_two_signs_are_tried_in_the_four_states_of_the_plan(wide):
    _, _, _, (_, _, price, s, _), *_ = wide
    for one, want in ((price, {"VOLZ_HIGH", "EMA_CLUSTER_LOW", "BB_WIDTH_LOW", "LEVELS_2_OR_MORE"}), (s, {"VOLUME_1H_HIGH", "EMA_CLUSTER_LOW", "BB_WIDTH_LOW", "BOOK_LEVELS_2_OR_MORE"})):
        _, _, states, code = moves.codes(one)
        assert {states[i] for i in set(code[code[:, 1] >= 0][:, 4])} == {"ANY", *want}
    with pytest.raises(ValueError):
        moves.codes(s._replace(with_two=("VOLZ_HIGH",)))
