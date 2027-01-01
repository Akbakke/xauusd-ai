"""The order book study: volume per price is counted right, never read early, turns with the market, and only what is there is found. Invented prices and trades only."""

import numpy as np
import pandas as pd
import pytest

from gx1.features import gc_flow_windows_v1 as flow
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_book_v1 as run
from gx1.studies import big_moves_v1 as moves
from tests.test_big_moves_v1 import BEGIN, COMES, FIVE, plan, split, state
from tests.test_us10y_lead_v1 import market

MINUTE = pd.Timedelta("1min")


def trades(bars, seed=1, lead=None, change=()):
    """One minute of futures trades in each gold bar, on four prices. `lead` is the side that buyers take. A new and dearer contract begins at each bar in `change`."""
    rng, n = np.random.default_rng(seed), len(bars)
    start = (pd.DatetimeIndex(bars.time) + 4 * MINUTE).as_unit("ns").asi8
    contract = np.searchsorted(np.asarray(change, int), np.arange(n), side="right") + 3
    tick = np.round(bars.close.to_numpy() / 0.1).astype(int) + 120 + 300 * (contract - 3)
    at = np.stack([tick - 2, tick - 1, tick, tick + 1], 1)
    size = rng.integers(1, 60, (n, 4))
    share = rng.uniform(0.3, 0.7, n) if lead is None else np.where(lead == 0, rng.uniform(0.3, 0.7, n), 0.5 + 0.3 * lead)
    buy = np.round(size * share[:, None]).astype(int)
    unknown = rng.integers(0, 3, (n, 4))
    ladder = pd.DataFrame(dict(bar_start_ns=np.repeat(start, 4), contract_index=np.repeat(contract, 4), price_tick=at.ravel(), buy=buy.ravel(), sell=(size - buy).ravel(), unknown=unknown.ravel()))
    m = dict(bar_start_ns=start, contract_index=contract, trades=size.sum(1) // 3 + 1, volume=size.sum(1) + unknown.sum(1), buy=buy.sum(1), sell=(size - buy).sum(1), ofi_valid=True, bbo_valid=True, volume_valid=True, covered_ns=6 * 10**10, high_tick=tick + 1, low_tick=tick - 2, close_tick=tick,
             tw_imbalance=rng.uniform(-0.5, 0.5, n), tw_order_count_imbalance=rng.uniform(-0.5, 0.5, n), tw_microprice_offset_ticks=rng.normal(0, 1, n), tw_spread_ticks=rng.uniform(1, 4, n), tw_bid_contracts=rng.uniform(3, 9, n), tw_ask_contracts=rng.uniform(3, 9, n),
             buy_size_max_contracts=rng.integers(1, 30, n), sell_size_max_contracts=rng.integers(1, 30, n))
    m |= {k: rng.integers(1, 100, n).astype(float) for k in flow.QUOTE[1:]}
    m["ofi_contracts"] = m["bid_refill_contracts"] - m["bid_depletion_contracts"] - m["ask_refill_contracts"] + m["ask_depletion_contracts"]
    return pd.DataFrame(m), ladder


def read(bars, note, minutes, ladder):
    t = moves.tape(bars, BEGIN)
    m = {w: moves.moves(t, w) for w in moves.WINDOWS}
    price = state.read(t, m[60].known, note, plan(), COMES.assign(event=plan().event.to_numpy()))
    return (t, m, price, *book.read(t, m[60].known, price, minutes, ladder))


@pytest.fixture(scope="module")
def small():
    bars, note = market(stop="2012-03-20")
    minutes, ladder = trades(bars)
    return bars, note, minutes, ladder, read(bars, note, minutes, ladder)


def by_hand(t, ladder, first, last, half):
    """Volume and net bought per price over the bars first to last, and the sums of each row."""
    bar = book.bar_of(t, ladder.bar_start_ns)
    d = ladder[(bar >= first) & (bar <= last)]
    v = (d.buy + d.sell + d.unknown).groupby(d.price_tick).sum()
    net = (d.buy.astype(int) - d.sell.astype(int)).groupby(d.price_tick).sum()
    full = v.reindex(range(v.index.min() - half, v.index.max() + half + 1), fill_value=0)
    return v, net, full.rolling(2 * half + 1, center=True).sum().dropna()


def test_each_profile_is_the_one_counted_by_hand(small):
    bars, _, minutes, ladder, (t, *_) = small
    price, move = book.futures(t, minutes)
    made = book.profiles(t, price, ladder, move)
    close = t.bars.close.to_numpy()
    usual = pd.Series(t.atr / close).rolling(5520, min_periods=276).mean().to_numpy() * close
    days = pd.Series(t.day).drop_duplicates().index.to_numpy()
    for i in np.random.default_rng(2).choice(np.flatnonzero(t.week >= 0), 25, replace=False):
        today = np.searchsorted(days, i, side="right") - 1
        half = max(round((0.1 * usual[days[today]] / 0.1 - 1) / 2), 0)
        for name, (a, b) in {"4H": (i - 47, i), "DAY": (days[today], i), "YESTERDAY": (days[today - 1], days[today] - 1), "FIVE_DAYS": (days[today - 5], days[today] - 1)}.items():
            got = made[name].iloc[i]
            if name == "DAY" and i - days[today] < 11:
                assert np.isnan(got.poc)
                continue
            v, net, row = by_hand(t, ladder, a, b, half)
            now = price.close[i]
            assert row[got.poc] == row.max() and (got.high, got.low, got.total) == (v.index.max(), v.index.min(), v.sum())
            assert got.val <= got.poc <= got.vah and v[(v.index >= got.val) & (v.index <= got.vah)].sum() >= 0.7 * v.sum()
            assert v[(v.index > got.val + 2 * half) & (v.index < got.vah - 2 * half)].sum() < 0.7 * v.sum()  # without its outermost rows it holds less
            near = round(t.atr[i] / 0.1)
            assert (got.above, got.below) == (v[v.index > now].sum(), v[v.index < now].sum()) and (got.net_up, got.net_down) == (net[net.index > now].sum(), net[net.index < now].sum())
            assert (got.close_up, got.close_down) == (v[(v.index > now) & (v.index <= now + near)].sum(), v[(v.index < now) & (v.index >= now - near)].sum())


def test_the_busiest_row_and_the_value_around_it():
    vol = np.zeros(40, np.int64)
    vol[[10, 11, 12, 13, 14, 20, 30]] = [5, 10, 40, 10, 5, 30, 20]
    poc, top, floor = book._area(vol, 10, 30, 1, 120, 16.0)
    assert (poc, top, floor) == (12, 22, 10)  # 60 in the row of three, five more on both sides, an empty row, and then the row with the next 30
    assert book._area(vol[::-1].copy(), 9, 29, 1, 120, 23.0) == (27, 29, 17)
    even = np.zeros(20, np.int64)
    even[[4, 12]] = 10
    assert book._area(even, 4, 12, 0, 20, 8.1)[0] == 12 and book._area(even, 4, 12, 0, 20, 7.9)[0] == 4


def test_no_trade_is_read_before_its_five_minutes_are_over(small):
    bars, note, minutes, ladder, (t, m, price, s, at) = small
    cut = 18500
    end = bars.time[cut - 1] + FIVE
    early = minutes.bar_start_ns < end.value
    other = minutes.copy()
    other.loc[~early, ["buy", "volume", "close_tick", "tw_imbalance"]] = [500, 900, 30000, 0.9]
    later = ladder.copy()
    later.loc[later.bar_start_ns >= end.value, ["price_tick", "buy"]] = [30000, 999]
    _, _, _, got, at2 = read(bars, note, other, later)
    for k in s.fields:
        np.testing.assert_array_equal(s.fields[k].to_numpy()[:cut], got.fields[k].to_numpy()[:cut], err_msg=k)
    assert not s.fields.iloc[cut:].equals(got.fields.iloc[cut:])
    for k in at:
        assert np.array_equal(at[k][:cut], at2[k][:cut]), k
    shifted = minutes.assign(bar_start_ns=minutes.bar_start_ns + 5 * MINUTE.value)
    assert np.array_equal(book.bar_of(t, shifted.bar_start_ns)[:-1], book.bar_of(t, minutes.bar_start_ns)[1:])


def test_upside_down_the_book_turns(small):
    bars, note, minutes, ladder, (t, m, price, s, at) = small
    top = 4000.0
    turned = bars.copy()
    for one, other in (("open", "open"), ("close", "close"), ("high", "low"), ("low", "high")):
        turned[one] = top - bars[other]
        turned[f"bid_{one}"], turned[f"ask_{one}"] = top - bars[f"ask_{other}"], top - bars[f"bid_{other}"]
    mt = minutes.assign(close_tick=40000 - minutes.close_tick, high_tick=40000 - minutes.low_tick, low_tick=40000 - minutes.high_tick)
    for a, b in book.SWAP.items():
        mt[a], mt[b] = minutes[b], minutes[a]
    for k in book.TURNS:
        mt[k] = -minutes[k]
    lt = ladder.assign(price_tick=40000 - ladder.price_tick, buy=ladder.sell, sell=ladder.buy)
    _, _, _, other, at2 = read(turned, -note, mt, lt)
    back = book.turned(s.fields)
    assert list(back) == list(s.fields)
    on = slice(8000, None)
    for k in s.fields:
        a, b = back[k].to_numpy(float)[on], other.fields[k].to_numpy(float)[on]
        ok = np.isfinite(a) & np.isfinite(b)
        assert (np.isfinite(a) == np.isfinite(b)).mean() > 0.99 and np.corrcoef(a[ok], b[ok])[0, 1] > (0.9 if k.startswith("absorbed") else 0.97), k
    for k in s.sides:
        if k != "UP":
            assert (s.sides[k] != -other.sides[k])[on].mean() < 0.03, k
    for k in s.context:
        assert (np.asarray(s.context[k]) != np.asarray(other.context[k]))[on].mean() < 0.04, k
    for k in at:
        name, way = k.split(" FROM_")
        for a, b in (("VAH", "VAL"), ("VAL", "VAH"), ("HIGH", "LOW"), ("LOW", "HIGH")):
            if name.startswith(a):
                name = b + name[len(a) :]
                break
            if name.startswith("PRICE") and name.endswith(a):
                name = name[: -len(a)] + b
                break
        assert (at[k] != at2[f"{name} FROM_{'ABOVE' if way == 'BELOW' else 'BELOW'}"])[on].mean() < 0.02, k


def test_a_dearer_contract_changes_nothing(small):
    bars, note, minutes, ladder, (t, m, price, s, at) = small
    when = [14000, 18000]
    dear, rows = trades(bars, change=when)
    assert dear.close_tick.max() > minutes.close_tick.max() + 500
    _, move = book.futures(t, dear)
    assert move[3] == 0 and abs(move[4] + 300) <= 2 and abs(move[5] + 600) <= 3
    got = book.read(t, m[60].known, price, dear, rows)[0]
    for k in s.fields:
        if k.split("_")[0] not in ("basis", "vwap"):  # those of the older module are empty until the contract has traded as long as the window
            a, b = s.fields[k].to_numpy(float), got.fields[k].to_numpy(float)
            ok = np.isfinite(a)
            thin = book.thin_days(t, dear) if k.endswith(("_15m", "_1h", "_4h")) else np.zeros(len(a), bool)
            thin = pd.Series(thin.astype(float)).rolling(48, min_periods=1).max().to_numpy() > 0  # empty on the last day of a contract, and while a window holds some of it
            ok &= np.isfinite(b) | ~thin
            assert np.isfinite(b[ok]).mean() > 0.999 and ok.mean() > 0.7 and np.nanquantile(np.abs(a[ok] - b[ok]), 0.95) < 0.1 * np.nanstd(a) + 1e-9, k


def test_every_sign_and_context_of_the_book_happens(small):
    *_, (t, m, price, s, at) = small
    on = m[60].known
    for k, v in s.sides.items():
        assert v.dtype == np.int8 and set(np.unique(v)) <= {-1, 0, 1} and (k == "UP" or ((v[on] == 1).any() and (v[on] == -1).any())), k
    for k, v in (s.context | at).items():
        v = np.asarray(v)
        assert v.dtype == bool and v[on].any() and not v[on].all(), k
    for k in book.STRONG:
        v = np.abs(s.fields[f"{book.STRONG[k]}_1h"].to_numpy(float)[on])
        assert (s.sides[f"{k}_1H_STRONG"][on] != 0)[np.isfinite(v)].mean() == pytest.approx(0.2, abs=0.01), k
    assert not set(s.fields) & set(price.fields) and set(s.with_two) <= set(s.context) and not set(s.sides) & {"CLV_H1", "STRUCTURE_H1"}


def test_signs_of_the_profile_say_what_they_are_called(small):
    *_, (t, m, price, s, at) = small
    f = {k: s.fields[k].to_numpy(float) for k in s.fields}
    fut, _ = book.futures(t, small[2])
    close, unit = fut.close.to_numpy(), t.atr / 0.1
    for p in ("DAY", "YESTERDAY"):
        k = p.lower()
        poc, top, floor = f[f"poc_{k}"], f[f"vah_{k}"], f[f"val_{k}"]
        inside, outside_ = s.context[f"INSIDE_VALUE_{p}"], s.context[f"OUTSIDE_VALUE_{p}"]
        assert (inside ^ outside_)[np.isfinite(poc)].all() and (s.sides[f"OUT_OF_VALUE_{p}"] == np.where(top > 0.1, 1, np.where(floor < -0.1, -1, 0)))[np.isfinite(poc)].all()
        back, comes = s.sides[f"BACK_IN_VALUE_{p}"], s.sides[f"COMES_TO_POC_{p}"]
        for i in np.flatnonzero(back)[::29]:
            recent = fut.iloc[i - 5 : i + 1]
            out = (recent.high.max() - close[i]) / unit[i] + top[i] if back[i] < 0 else (recent.low.min() - close[i]) / unit[i] + floor[i]
            assert inside[i] and out * -back[i] > 0.1
        for i in np.flatnonzero(comes)[::29]:
            hour_ago = poc[i] - (close[i] - close[i - 12]) / unit[i]
            assert abs(poc[i]) <= 0.25 and hour_ago * comes[i] < -0.25
        assert np.array_equal(comes == 1, at[f"POC_{p} FROM_BELOW"]) and np.array_equal(comes == -1, at[f"POC_{p} FROM_ABOVE"])
    gold, d = t.bars.close.to_numpy(), {k if k.startswith("ROUND") else f"{k}_{side}": v for k, pair in state.pairs_of_levels(t, price.fields).items() for side, v in zip(("HIGH", "LOW"), pair)}
    for k in ("ROUND_50", "YESTERDAY_HIGH", "LEVEL_H1_LOW"):
        for way, name in ((1, "BELOW"), (-1, "ABOVE")):
            on = np.flatnonzero(at[f"PRICE {k} FROM_{name}"])
            assert len(on) > 20 and (np.abs(d[k][on]) <= 0.25).all()
            level = gold[on] + d[k][on] * t.atr[on]
            assert ((level - gold[on - 12]) * way > 0.25 * t.atr[on] - 1e-9).all()  # an hour ago it was on that side
            if k.startswith("ROUND"):
                np.testing.assert_allclose(level, 50 * np.round(level / 50), atol=1e-6)
    assert np.array_equal(s.sides["DELTA_1H"], np.nan_to_num(np.sign(f["delta_1h"])).astype(np.int8)) and np.array_equal(s.context["AT_POC_DAY"], np.abs(f["poc_day"]) <= 0.25)


def test_the_coin_turns_bar_and_trades_together(small):
    bars, _, minutes, ladder, (t, *_) = small
    m, rows = book.coin_book(t, minutes, ladder, 4)
    coin = moves.coin_bars(bars, 4)
    assert np.array_equal(m.volume, minutes.volume) and np.array_equal(np.sort(rows.buy + rows.sell + rows.unknown), np.sort(ladder.buy + ladder.sell + ladder.unknown))
    way = np.random.default_rng(4).choice((-1.0, 1.0), len(bars))
    assert np.array_equal(m.buy, np.where(way < 0, minutes.sell, minutes.buy)) and np.array_equal(m.tw_imbalance, np.where(way < 0, -minutes.tw_imbalance, minutes.tw_imbalance))
    gold, old, futures = np.diff(coin.close), np.diff(bars.close), np.diff(m.close_tick) * 0.1
    assert np.corrcoef(gold, futures)[0, 1] > 0.98 and abs(np.corrcoef(old, futures)[0, 1]) < 0.05
    assert (m.high_tick >= m.close_tick).all() and (m.low_tick <= m.close_tick).all()
    held = rows.assign(v=rows.buy + rows.sell + rows.unknown).groupby("bar_start_ns").agg(v=("v", "sum"), high=("price_tick", "max"), low=("price_tick", "min"))
    assert np.array_equal(held.v, m.volume) and np.array_equal(held.high, m.high_tick) and np.array_equal(held.low, m.low_tick)
    net, was = (rows.buy - rows.sell).groupby(rows.bar_start_ns).sum().to_numpy(), (ladder.buy - ladder.sell).groupby(ladder.bar_start_ns).sum().to_numpy()
    assert np.array_equal(net, was * way)


def test_the_four_parts_follow_the_wednesday():
    bars = pd.DataFrame(dict(time=pd.date_range("2024-05-13", "2026-06-30 23:55", freq="5min", tz="UTC")))
    days = bars.time.dt.floor("D").astype("datetime64[ns, UTC]").astype("int64").to_numpy() // (86400 * 10**9)
    week = (days - 2) // 7
    t = moves.Tape(None, None, pd.DatetimeIndex(bars.time).as_unit("ns").asi8, *[None] * 5, week - week[0], np.zeros(week[-1] - week[0] + 1, int), None, tuple(run.PARTS), 15)
    got = run.parts(t)
    middle = [pd.Timestamp((int(w) + week[0]) * 7 + 2 + 4, unit="D") for w in range(len(got))]
    assert all(d.dayofweek == 2 for d in middle) and [int(x) for x in got] == [0 if d < pd.Timestamp("2025-01-01") else 1 if d < pd.Timestamp("2025-07-01") else 2 if d < pd.Timestamp("2026-01-01") else 3 for d in middle] and middle[-1] == pd.Timestamp("2026-07-01")


def test_rises_and_falls_by_hand(small):
    _, _, minutes, _, (t, m, price, s, at) = small
    t = split(t)
    cases = {(60, 1.0): moves.case(t, m[60], 60, 1.0)}
    c = cases[60, 1.0]
    table = run.rises_and_falls(t, m, s.fields, minutes, cases).set_index(["part", "when", "what"])
    rise = c.row[(c.side > 0) & (c.epoch == 2)]
    assert table.loc[("2022-2024", "BEFORE", "delta_1h"), "rise"] == pytest.approx(np.nanmedian(s.fields.delta_1h.to_numpy(float)[rise]))
    bar = book.bar_of(t, minutes.bar_start_ns)
    buy, sell = np.bincount(bar, minutes.buy), np.bincount(bar, minutes.sell)
    share = [(buy[i + 1 : j + 1].sum() - sell[i + 1 : j + 1].sum()) / (buy[i + 1 : j + 1].sum() + sell[i + 1 : j + 1].sum()) for i, j in zip(rise, m[60].end[rise])]
    line = table.loc[("2022-2024", "MEANWHILE", "delta")]
    assert line.rise == pytest.approx(np.median(share)) and line.rise_over_0 == pytest.approx(100 * (np.array(share) > 0).mean())


def test_buyers_who_lead_are_found_and_a_coin_is_not():
    bars, note = market(stop="2013-12-01", seed=5, follow=0.0, link=0.0)
    close = bars.close.to_numpy()
    ahead = np.r_[close[24:] - close[:-24], np.zeros(24)]
    knows = np.where(np.random.default_rng(8).random(len(bars)) < 0.5, np.sign(ahead), 0)
    for name, lead in (("KNOWS", knows), ("NOTHING", None)):
        t, m, price, s, _ = read(bars, note, *trades(bars, lead=lead))
        t = split(t)
        m = {w: v._replace(size=v.size * 3) for w, v in m.items()}
        few = s._replace(context={k: s.context[k] for k in list(s.context)[::8]}, time={k: v for k, v in s.time.items() if k.startswith("HOUR_")}, with_two=())  # all the combinations take most of a minute
        found, tables, *_ = moves.study(t, few, m, draws=200, few=50)
        stable = {k: set(v[v.STABLE]["name"]) for k, v in tables.items()}
        if name == "NOTHING":
            assert not any(stable.values())
        else:
            assert "DELTA_1H" in stable["SIGNS"] and "delta_1h" in stable["FIELDS"] and not {k for k in stable["SIGNS"] if k.startswith(("WAITING", "MICRO", "REFILL"))}
            trees = moves.together(t, s.fields, book.turned(s.fields), m, 120)
            assert trees["FOUND_A_WAY"] and trees["ONLY_BEFORE ALL way_points"]["points"] > 5
