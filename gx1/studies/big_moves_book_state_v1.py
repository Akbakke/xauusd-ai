"""What the order book of gold futures looked like at the close of each M5 bar: where the volume lies, who took, and how thick the best bid and ask were.

The source is Databento MBP-1, May 2024 to June 2026, already reduced to minutes: each trade with the side that took, volume per price, and the best bid and
ask. Deeper orders are not in it. Minutes are added to M5 bars first, and nothing here looks at what came after. The measuring is in gx1.studies.big_moves_v1.

PROFILE  volume per price over the last 4 hours, today so far, yesterday, and the five whole trading days before today
POC      point of control: the middle of the busiest row. A row is a tenth of the mean H1 ATR of 20 trading days
VALUE    the rows around the POC that hold 70 percent of the volume. Its top is the VAH, its floor the VAL
TOP      highest and lowest traded price of the profile
ROLL     a new contract costs more than the old one. The step is taken out with the distance to spot, as it was known at the first bar of the new contract
THIN     the last day before a new contract is that of one which few still trade. The profiles are kept, but who took and how thick the best prices were is left empty
"""

import io

import numba
import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked
from gx1.features import gc_flow_windows_v1 as flow
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import us10y_lead_v1 as lead

FOLDER = flow.SOURCE.parent
SHA = {"M1_GC_INPUTS": "3c7b6a7955a5f64331b0c507538d993c3d3725f0338438f2ad3a77a70622b34f", "FOOTPRINT_M1_LEVELS": "5fa0b23a48cb3b2452e747875f42239f7c8a9437d9f3df9f061385367539836b",
       "M1_TRADE_SIZE_STATISTICS_UNMASKED": "882d8fb7c7ac8beb936ac17f8ec0f20934c30ec9eef16e10b57b62b23e8d6033"}
TICK, DAY, ROW, VALUE = flow.TICK, 276, 0.1, 0.7
PROFILES = ("4H", "DAY", "YESTERDAY", "FIVE_DAYS")
NEAR, CLEAR, RECENT = state.NEAR, 0.1, state.RECENT  # H1 ATR, H1 ATR, bars
SPANS = {"15m": 3, "1h": 12, "4h": 48}
SIGNED = ("poc", "lean", "most_below", "room", "net", "losers")  # of each profile. They turn with the market
PAIRS = {"vah": "val", "high": "low"}  # one becomes the other, turned
NEVER = {(f"{k}_{p}", way) for p in ("4H", "DAY") for k, way in (("HIGH", "ABOVE"), ("LOW", "BELOW"))} | {(f"PRICE RANGE_{tf}_{k}", way) for tf in ("H4", "D1") for k, way in (("HIGH", "ABOVE"), ("LOW", "BELOW"))}  # the price was not outside what holds the last hour
MOVED = ("poc_4h_moved", "poc_day_moved", "poc_day_from_yesterday", "poc_yesterday_from_five_days")
STRONG = {"DELTA": "delta", "FLOW": "ofi", "WAITING": "imbalance", "MICRO": "micro", "REFILL": "refill", "LARGE_TRADES": "large", "ABSORBED": "absorbed"}
FIFTHS = {"VALUE_4H": "width_4h", "VALUE_DAY": "width_day", "VALUE_YESTERDAY": "width_yesterday", "VALUE_FIVE_DAYS": "width_five_days", "VOLUME_15M": "volume_15m", "VOLUME_1H": "volume_1h",
          "TRADE_SIZE_1H": "size_1h", "SPREAD_1H": "spread_1h", "DEPTH_15M": "depth_15m", "DEPTH_1H": "depth_1h", "POC_CLUSTER": "poc_cluster", "ONE_SIDED_1H": "one_sided_1h"}
WITH_TWO = ("VOLUME_1H_HIGH", "EMA_CLUSTER_LOW", "BB_WIDTH_LOW", "BOOK_LEVELS_2_OR_MORE")
FROM_PRICE = ("BB_WIDTH_LOW", "EMA_CLUSTER_LOW", "ATR_Z_LOW", "ATR_Z_HIGH")  # contexts of the other study that are also tried with the book
PRICE_SIGNS = ("GOLD_15M", "GOLD_1H", "NOTE_15M", "NOTE_1H")
SWAP = {"buy": "sell", "bid_refill_contracts": "ask_refill_contracts", "bid_depletion_contracts": "ask_depletion_contracts", "tw_bid_contracts": "tw_ask_contracts", "buy_size_max_contracts": "sell_size_max_contracts"}
TURNS = ("ofi_contracts", "tw_imbalance", "tw_order_count_imbalance", "tw_microprice_offset_ticks")


def load():
    """Minutes and volume per price, from files whose checksum is known."""
    def read(name, columns):
        return pd.read_parquet(io.BytesIO(checked.raw(FOLDER / f"{name}.parquet", SHA[name])), columns=columns, filters=[("bar_start_ns", "<", SEALED_FROM.value)])
    minutes = read("M1_GC_INPUTS", [*flow.COLUMNS, "volume_valid", "tw_bid_contracts", "tw_ask_contracts"])
    sizes = read("M1_TRADE_SIZE_STATISTICS_UNMASKED", ["bar_start_ns", "buy_size_max_contracts", "sell_size_max_contracts"])
    minutes = minutes.merge(sizes, on="bar_start_ns", how="left", validate="one_to_one")
    return minutes, read("FOOTPRINT_M1_LEVELS", ["bar_start_ns", "contract_index", "price_tick", "buy", "sell", "unknown"])


def bar_of(t, start_ns):
    """Number of the first gold bar that closes at or after the five minutes this minute belongs to."""
    return np.searchsorted(t.clock + lead.FIVE, (np.asarray(start_ns) // flow.BUCKET + 1) * flow.BUCKET)


def futures(t, minutes):
    """Last, highest and lowest price per bar in ticks, all on one scale, and what each contract is moved by."""
    m = minutes[(minutes.volume.to_numpy() > 0) & (bar_of(t, minutes.bar_start_ns) < len(t.clock))]
    bar, contract = bar_of(t, m.bar_start_ns), m.contract_index.to_numpy()
    last = pd.DataFrame(dict(bar=bar, contract=contract, close=m.close_tick.to_numpy(float))).groupby("bar").last()
    spot = t.bars.close.to_numpy(float) / TICK
    far, order, move = last.close.to_numpy() - spot[last.index.to_numpy()], last.contract.to_numpy(), {}
    turn = np.r_[0, np.flatnonzero(np.diff(order)) + 1]
    for a in turn:
        move[int(order[a])] = 0 if a == 0 else move[int(order[a - 1])] - int(round(far[a] - np.median(far[max(a - 12, 0) : a][order[max(a - 12, 0) : a] == order[a - 1]])))
    add = np.array([move.get(int(c), 0) for c in contract])
    g = pd.DataFrame(dict(bar=bar, close=m.close_tick.to_numpy(float) + add, high=m.high_tick.to_numpy(float) + add, low=m.low_tick.to_numpy(float) + add)).groupby("bar").agg(dict(close="last", high="max", low="min"))
    return g.reindex(range(len(t.clock))), move


@numba.njit
def _area(vol, lo, hi, half, total, paid):
    """The busiest row, and the rows around it that hold the value. Equal rows: the one nearest to the mean price, and both sides at once."""
    run, best, poc, width = 0, -1, lo, 2 * half + 1
    for p in range(lo, min(lo + half, hi + 1)):
        run += vol[p]
    for p in range(lo, hi + 1):
        if p + half <= hi:
            run += vol[p + half]
        if p - half - 1 >= lo:
            run -= vol[p - half - 1]
        if run > best or (run == best and abs(p - paid) < abs(poc - paid)):
            best, poc = run, p
    low, high, used = max(poc - half, lo), min(poc + half, hi), best
    while used < VALUE * total:
        up, down = -1, -1
        if high < hi:
            up = vol[high + 1 : min(high + width, hi) + 1].sum()
        if low > lo:
            down = vol[max(low - width, lo) : low].sum()
        if up >= down:
            used, high = used + up, min(high + width, hi)
        if down >= up:
            used, low = used + down, max(low - width, lo)
    return poc, high, low


@numba.njit
def _profile(begin, end, first, tick, traded, net, price, near, half, size):
    """Profile over the bars `begin` to `end` for each bar. `first` is where the prices of a bar begin. Both ends only move forward."""
    out = np.full((len(begin), 12), np.nan)
    vol, side = np.zeros(size, np.int64), np.zeros(size, np.int64)
    a = b = 0  # bars in the profile now: a to b - 1
    lo, hi, total, paid = size, -1, 0, 0.0
    poc = top = floor = 0
    for i in range(len(begin)):
        if begin[i] < 0:
            continue
        changed = i == 0 or half[i] != half[i - 1]
        while b <= end[i]:
            for k in range(first[b], first[b + 1]):
                p = tick[k]
                vol[p] += traded[k]
                side[p] += net[k]
                total += traded[k]
                paid += float(p) * traded[k]
                lo, hi = min(lo, p), max(hi, p)
            b, changed = b + 1, True
        while a < begin[i]:
            for k in range(first[a], first[a + 1]):
                p = tick[k]
                vol[p] -= traded[k]
                side[p] -= net[k]
                total -= traded[k]
                paid -= float(p) * traded[k]
            a, changed = a + 1, True
        if total == 0:
            lo, hi = size, -1
            continue
        while vol[lo] == 0:
            lo += 1
        while vol[hi] == 0:
            hi -= 1
        if changed or poc == 0:
            poc, top, floor = _area(vol, lo, hi, half[i], total, paid / total)
        now = price[i]
        if np.isnan(now):
            continue
        now, above, below, close_up, close_down, net_up, net_down = int(now), 0, 0, 0, 0, 0, 0
        for p in range(max(now + 1, lo), hi + 1):
            above += vol[p]
            net_up += side[p]
            if p <= now + near[i]:
                close_up += vol[p]
        for p in range(lo, min(now, hi + 1)):
            below += vol[p]
            net_down += side[p]
            if p >= now - near[i]:
                close_down += vol[p]
        out[i] = (poc, top, floor, hi, lo, total, above, below, close_up, close_down, net_up, net_down)
    return out


def spans(t):
    """First and last bar of each profile, for each bar. -1 where the profile is not known."""
    n, at = len(t.clock), np.arange(len(t.clock))
    _, first, number = np.unique(t.day, return_index=True, return_inverse=True)
    last = np.r_[first[1:], n] - 1
    def days(back, until):
        ok = number >= back
        return np.where(ok, first[np.maximum(number - back, 0)], -1), np.where(ok, last[np.maximum(number - until, 0)], -1)
    return {"4H": (np.where(at >= 47, at - 47, -1), at), "DAY": (first[number], at), "YESTERDAY": days(1, 1), "FIVE_DAYS": days(5, 1)}


def profiles(t, price, ladder, move):
    """The four profiles at every bar, in ticks on the same scale as `price`."""
    bar = bar_of(t, ladder.bar_start_ns)
    keep = bar < len(t.clock)
    order = np.argsort(bar[keep], kind="stable")
    bar, rows = bar[keep][order], ladder[keep].iloc[order]
    add = pd.Series(rows.contract_index.to_numpy()).map(move).fillna(0).to_numpy(np.int64)
    tick, buy, sell, unknown = rows.price_tick.to_numpy(np.int64) + add, *(rows[k].to_numpy(np.int64) for k in ("buy", "sell", "unknown"))
    base = int(tick.min()) - 1
    first = np.searchsorted(bar, np.arange(len(t.clock) + 1))
    close = t.bars.close.to_numpy(float)
    usual = pd.Series(t.atr / close).rolling(lead.MONTH, min_periods=DAY).mean().to_numpy() * close
    _, start = np.unique(t.day, return_index=True)
    at_start = np.nan_to_num(usual[start[np.searchsorted(start, np.arange(len(close)), side="right") - 1]], nan=1.0)  # the row is as wide all day
    half = np.maximum(np.round((ROW * at_start / TICK - 1) / 2), 0).astype(np.int64)
    near = np.nan_to_num(np.round(t.atr / TICK), nan=1).astype(np.int64)
    names = ("poc", "vah", "val", "high", "low", "total", "above", "below", "close_up", "close_down", "net_up", "net_down")
    out = {}
    for name, (a, b) in spans(t).items():
        v = pd.DataFrame(_profile(a, b, first, tick - base, buy + sell + unknown, buy - sell, price.close.to_numpy() - base, near, half, int(tick.max()) - base + 2), columns=names)
        v[["poc", "vah", "val", "high", "low"]] += base
        traded = np.r_[0, np.cumsum(np.diff(first) > 0)]
        bars = np.where(a >= 0, traded[np.asarray(b) + 1] - traded[np.maximum(a, 0)], 0)
        v[bars < {"4H": 24, "DAY": 12, "YESTERDAY": DAY // 2, "FIVE_DAYS": 4 * DAY}[name]] = np.nan
        out[name] = v
    return out


def profile_fields(t, price, made):
    """Distances in H1 ATR from the price now, the shape of each profile, and who took the volume."""
    atr, now, x = t.atr / TICK, price.close.to_numpy(), {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, v in made.items():
            p = name.lower()
            x |= {f"{k}_{p}": (now - v[k].to_numpy()) / atr for k in ("poc", "vah", "val", "high", "low")}
            x[f"width_{p}"] = (v.vah - v.val).to_numpy() / atr
            x[f"lean_{p}"] = np.where(v.high > v.low, (2 * v.poc - v.high - v.low) / (v.high - v.low), 0.0) + 0 * v.poc.to_numpy()
            x[f"most_below_{p}"] = ((v.below - v.above) / v.total).to_numpy()
            x[f"room_{p}"] = ((v.close_down - v.close_up) / (v.close_down + v.close_up)).to_numpy()
            x[f"net_{p}"] = ((v.net_up + v.net_down) / v.total).to_numpy()
            x[f"losers_{p}"] = ((np.maximum(-v.net_down, 0) - np.maximum(v.net_up, 0)) / v.total).to_numpy()
        poc = {k: pd.Series(v.poc.to_numpy()) for k, v in made.items()}
        hour = {k: (v - v.shift(12)).to_numpy() for k, v in poc.items()}
        same_day = np.r_[np.zeros(12, bool), t.day[12:] == t.day[:-12]]
        x |= dict(poc_4h_moved=hour["4H"] / atr, poc_day_moved=np.where(same_day, hour["DAY"], np.nan) / atr, poc_day_from_yesterday=(poc["DAY"] - poc["YESTERDAY"]).to_numpy() / atr, poc_yesterday_from_five_days=(poc["YESTERDAY"] - poc["FIVE_DAYS"]).to_numpy() / atr)
        four = np.stack([v.to_numpy() for v in poc.values()])
        x["poc_cluster"] = (four.max(0) - four.min(0)) / atr
        x["book_levels_near"] = np.where(np.isfinite(four).all(0), state.prices_near([x[f"{k}_{p.lower()}"] for p in PROFILES for k in ("poc", "vah", "val")]), np.nan)
    return pd.DataFrame(x)


def thin_days(t, minutes):
    """The last day in UTC of each contract before the next one takes over. It follows from the calendar: two business days before the last one of the month before delivery."""
    m = minutes[minutes.volume.to_numpy() > 0]
    bar, contract = bar_of(t, m.bar_start_ns), m.contract_index.to_numpy()
    gone = np.flatnonzero(np.diff(contract))
    day, out = t.clock // (86400 * 10**9), np.zeros(len(t.clock), bool)
    for i, j in zip(bar[gone], bar_of(t, m.bar_start_ns.to_numpy()[gone] - 60 * 10**9)):  # the first minute after midnight is most often still the old contract's
        if i < len(out):
            out |= (day == day[j]) & (np.arange(len(out)) <= i)
    return out


def flow_fields(t, minutes):
    """The 48 fields of gc_flow_windows_v1, how thick the best bid and ask were, the largest trades, and buying that did not lift the price."""
    close = t.bars.close.to_numpy(float)
    x = flow.fields(minutes, t.clock + lead.FIVE, close, t.atr).astype(float)
    thin = pd.Series(thin_days(t, minutes).astype(float))
    for name, n in SPANS.items():
        x.loc[thin.rolling(n, min_periods=1).max().to_numpy() > 0, [k for k in x if k.endswith(f"_{name}")]] = np.nan
    m = minutes[minutes.volume.to_numpy() > 0]
    held = np.where(m.bbo_valid.to_numpy(), m.covered_ns.to_numpy(float), 0.0)
    bar = bar_of(t, m.bar_start_ns)
    d = pd.DataFrame(dict(bar=bar, held=held, thick=np.nan_to_num((m.tw_bid_contracts + m.tw_ask_contracts).to_numpy(float)) * held, buy=np.nan_to_num(m.buy_size_max_contracts.to_numpy(float)), sell=np.nan_to_num(m.sell_size_max_contracts.to_numpy(float))))
    b = d[d.bar < len(close)].groupby("bar").sum().reindex(range(len(close)), fill_value=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        long = b.thick.rolling(flow.USUAL, min_periods=flow.USUAL // 4).sum() / b.held.rolling(flow.USUAL, min_periods=flow.USUAL // 4).sum()
        for name, n in SPANS.items():
            s, there = b.rolling(n, min_periods=1).sum(), x[f"delta_{name}"].notna()
            x[f"depth_{name}"] = np.log((s.thick / s.held).where(s.held > 0) / long).where(there)
            x[f"large_{name}"] = ((s.buy - s.sell) / (s.buy + s.sell)).where(there)
            gold = pd.Series(state.gold_moved(t, n))
            def even(v):
                return v / np.sqrt((v**2).rolling(lead.MONTH, min_periods=DAY).mean())
            x[f"absorbed_{name}"] = even(x[f"delta_{name}"]) - even(gold)
        x["one_sided_1h"] = x.delta_1h.abs()
    return x.replace([np.inf, -np.inf], np.nan)


def signed(k):
    """Does this field change its sign when the market is turned upside down?"""
    kind, _, span = k.partition("_")
    return k in MOVED or k in {f"{s}_{p.lower()}" for s in SIGNED for p in PROFILES} or (span in flow.WINDOWS and kind in (*flow.SIGNED, "large", "absorbed"))


def turned(x):
    """The same moments with the market upside down."""
    other = {f"{a}_{p.lower()}": f"{b}_{p.lower()}" for p in PROFILES for a, b in (*PAIRS.items(), *((b, a) for a, b in PAIRS.items()))}
    return pd.DataFrame({k: -x[other[k]] if k in other else -x[k] if signed(k) else x[k] for k in x})


def levels(x):
    """Every level of every profile, and whether the price stands at it: coming from below, coming from above, or already there an hour ago."""
    out = {}
    for p in PROFILES:
        for k, name in (("poc", "POC"), ("vah", "VAH"), ("val", "VAL"), ("high", "HIGH"), ("low", "LOW")):
            out[f"{name}_{p}"] = x[f"{k}_{p.lower()}"].to_numpy(float)
    return out


def approach(went, far):
    """From which side the price came to a level it now stands at: +1 from below, -1 from above, 0 when it is not there or was there an hour ago as well. `went` is the last hour and
    `far` the price minus the level, both in H1 ATR."""
    with np.errstate(invalid="ignore"):
        before = far - went
        return np.where(np.abs(far) <= NEAR, (before < -NEAR).astype(np.int8) - (before > NEAR), 0).astype(np.int8)


def contexts(t, x, usable):
    out, cuts = {}, {}
    with np.errstate(invalid="ignore"):
        for name, k in FIFTHS.items():
            v = x[k].to_numpy(float)
            cuts[name] = tuple(float(q) for q in np.nanquantile(v[usable], (0.2, 0.8)))
            out[f"{name}_LOW"], out[f"{name}_HIGH"] = v <= cuts[name][0], v >= cuts[name][1]
        for p in PROFILES:
            f = {k: x[f"{k}_{p.lower()}"].to_numpy(float) for k in ("poc", "vah", "val", "high", "low")}
            out |= {f"INSIDE_VALUE_{p}": (f["vah"] <= 0) & (f["val"] >= 0), f"OUTSIDE_VALUE_{p}": (f["vah"] > 0) | (f["val"] < 0), f"AT_POC_{p}": np.abs(f["poc"]) <= NEAR,
                    f"AT_VALUE_EDGE_{p}": np.fmin(np.abs(f["vah"]), np.abs(f["val"])) <= NEAR, f"AT_TOP_OR_FLOOR_{p}": np.fmin(np.abs(f["high"]), np.abs(f["low"])) <= NEAR}
        gold, taken = np.sign(state.gold_moved(t, 12)), np.sign(x.delta_1h.to_numpy(float))
        out |= dict(BOOK_LEVELS_0=x.book_levels_near.to_numpy() == 0, BOOK_LEVELS_2_OR_MORE=x.book_levels_near.to_numpy() >= 2, PRICE_AND_BUYERS_AGREE=gold * taken > 0, PRICE_AND_BUYERS_APART=gold * taken < 0)
    return out, cuts


def signs(t, x, price, usable):
    """Every sign of the book, written the way it is usually read. The measuring counts both ways."""
    f, out, limit = {k: x[k].to_numpy(float) for k in x}, {}, {}
    def strong(name, v):
        limit[name] = float(np.nanquantile(np.abs(v[usable]), 0.8))
        return state.beyond(v, limit[name], -limit[name])
    high, low, close = (price[k] for k in ("high", "low", "close"))
    unit = t.atr / TICK
    went = (close - close.shift(12)).to_numpy() / unit
    with np.errstate(invalid="ignore"):
        for name, k in STRONG.items():
            for span in SPANS:
                key = f"{name}_{span.upper()}"
                out[f"{key}_STRONG"] = strong(key, f[f"{k}_{span}"]) * np.int8(-1 if name == "ABSORBED" else 1)  # buyers that did not lift the price met a large seller
                if name in ("DELTA", "FLOW", "WAITING"):
                    out[key] = np.sign(f[f"{k}_{span}"])
        reach_up, reach_down = ((v.rolling(RECENT).agg(how) - close).to_numpy() / unit for v, how in ((high, "max"), (low, "min")))
        before = (close.shift(RECENT) - close).to_numpy() / unit
        for p in PROFILES:
            k = p.lower()
            poc, top, floor = f[f"poc_{k}"], f[f"vah_{k}"], f[f"val_{k}"]
            out |= {f"SIDE_OF_POC_{p}": state.beyond(poc, NEAR, -NEAR), f"OUT_OF_VALUE_{p}": (top > CLEAR).astype(np.int8) - (floor < -CLEAR),
                    f"BACK_IN_VALUE_{p}": ((floor + reach_down < -CLEAR) & (floor > 0) & (top <= 0)).astype(np.int8) - ((top + reach_up > CLEAR) & (top < 0) & (floor >= 0)),
                    f"THROUGH_POC_{p}": ((poc > CLEAR) & (poc + before < -CLEAR)).astype(np.int8) - ((poc < -CLEAR) & (poc + before > CLEAR)),
                    f"COMES_TO_POC_{p}": approach(went, poc), f"COMES_TO_VALUE_EDGE_{p}": (approach(went, top) > 0).astype(np.int8) - (approach(went, floor) < 0),
                    f"AT_TOP_{p}": (np.abs(f[f"high_{k}"]) <= NEAR).astype(np.int8) - (np.abs(f[f"low_{k}"]) <= NEAR), f"POC_HIGH_IN_{p}": state.beyond(f[f"lean_{k}"], 1 / 3, -1 / 3),
                    f"ROOM_{p}": strong(f"ROOM_{p}", f[f"room_{k}"]), f"LOSERS_{p}": strong(f"LOSERS_{p}", f[f"losers_{k}"])}
            if p != "4H":
                out[f"NET_{p}_STRONG"] = strong(f"NET_{p}", f[f"net_{k}"])
            if p in ("YESTERDAY", "FIVE_DAYS"):
                out[f"BEYOND_{p}"] = (f[f"high_{k}"] > CLEAR).astype(np.int8) - (f[f"low_{k}"] < -CLEAR)
        out |= {name.upper(): state.beyond(f[name], NEAR, -NEAR) for name in MOVED}
        out["SAME_SIDE_OF_ALL_POCS"] = state.beyond(np.stack([np.sign(f[f"poc_{p.lower()}"]) for p in PROFILES]).sum(0), 4, -4)
    return {k: np.nan_to_num(np.asarray(v, float)).astype(np.int8) for k, v in out.items()}, limit


def read(t, usable, price_state, minutes=None, ladder=None):
    """The book at every bar. `price_state` is the state of the other study at the same bars. It gives the time of day and a few signs and contexts to combine with."""
    minutes, ladder = load() if minutes is None else (minutes, ladder)
    price, move = futures(t, minutes)
    x = pd.concat([profile_fields(t, price, profiles(t, price, ladder, move)), flow_fields(t, minutes)], axis=1)
    context, cuts = contexts(t, x, usable)
    sides, limit = signs(t, x, price, usable)
    context |= {k: price_state.context[k] for k in (*FROM_PRICE, *state.DAYS)}
    sides |= {k: price_state.sides[k] for k in (*PRICE_SIGNS, "UP")}
    gold, sides_ = t.bars.close, (("BELOW", 1), ("ABOVE", -1))
    went, went_gold = ((v - v.shift(12)).to_numpy() / unit for v, unit in ((price.close, t.atr / TICK), (gold, t.atr)))
    at = {f"{k} FROM_{way}": approach(went, v) == s for k, v in levels(x).items() for way, s in sides_ if (k, way) not in NEVER}
    for k, (a, b) in state.pairs_of_levels(t, price_state.fields).items():  # those count up to the level
        for name, v in ((k, a),) if k.startswith("ROUND") else ((f"{k}_HIGH", a), (f"{k}_LOW", b)):
            at |= {f"PRICE {name} FROM_{way}": approach(went_gold, -v) == s for way, s in sides_ if (f"PRICE {name}", way) not in NEVER}
    return state.State(x, price_state.time, context, sides, cuts | limit, WITH_TWO), at


def coin_book(t, minutes, ladder, seed):
    """The same futures trades with the coin of `coin_bars(bars, seed)`: where the coin turned a gold bar, the trades of those five minutes are turned as well."""
    way = np.random.default_rng(seed).choice((-1.0, 1.0), len(t.clock))
    price, move = futures(t, minutes)
    there = np.flatnonzero(price.close.notna().to_numpy())
    close = np.log(price.close.to_numpy()[there])
    before = np.r_[close[0], close[:-1]]
    start = np.full(len(t.clock), np.nan)
    start[there] = before[0] + np.r_[0, np.cumsum((close - before) * way[there])[:-1]]
    old = np.full(len(t.clock), np.nan)
    old[there] = before
    def place(rows, ticks):
        """Turned ticks, and whether the coin turned them. Rows outside the gold bars are left out by the reader."""
        bar = np.minimum(bar_of(t, rows.bar_start_ns), len(t.clock) - 1)
        add = pd.Series(rows.contract_index.to_numpy()).map(move).fillna(0).to_numpy(float)
        return [np.exp(start[bar] + way[bar] * (np.log(np.maximum(rows[k].to_numpy(float) + add, 1)) - old[bar])) for k in ticks], way[bar] < 0
    (high, low, last), back = place(minutes, ("high_tick", "low_tick", "close_tick"))
    m = minutes.assign(high_tick=np.round(np.fmax(high, low)), low_tick=np.round(np.fmin(high, low)), close_tick=np.round(last))
    for a, b in SWAP.items():
        m[a], m[b] = np.where(back, minutes[b], minutes[a]), np.where(back, minutes[a], minutes[b])
    for k in TURNS:
        m[k] = np.where(back, -minutes[k], minutes[k])
    (tick,), back = place(ladder, ("price_tick",))
    ok = np.isfinite(tick)
    d = ladder.assign(price_tick=np.where(ok, np.round(np.nan_to_num(tick)), 0).astype(np.int64), buy=np.where(back, ladder.sell, ladder.buy), sell=np.where(back, ladder.buy, ladder.sell))[ok]
    return m, d
