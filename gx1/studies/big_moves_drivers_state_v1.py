"""What came from outside gold at the close of each M5 bar: other markets, the fixed times of the day, round prices and US releases.

No technical indicator is used. The H1 ATR is only the unit for how far gold went. Every market is turned so that up is what is usually read as up for gold: a dearer note (lower
rates), a dearer euro, pound or silver, a cheaper dollar in yen and Canadian dollars, falling stocks, dearer oil and metals, a higher VIX, a lower real yield. Nothing here looks at
what came after. The measuring is in gx1.studies.big_moves_drivers_v1.

CLEAR      a move of at least 1.5 times its usual size, which is the mean of the 20 trading days before it began
FIRST      the market made a clear move, and gold less than half of its own usual move, either way
OTHER_WAY  the market made a clear move, and gold at least half of its usual move the other way
ALONE      gold made a clear move, and less than half of the markets in the group went the same way. Most often the others stood still
AGAINST    gold made a clear move, and more than half of the group went the other way
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from gx1.data import outside
from gx1.features import outside_markets_v1 as panel
from gx1.studies import us10y_lead_v1 as lead
from gx1.studies.big_moves_state_v1 import beyond

MINUTE, HOUR = 60 * 10**9, 3600 * 10**9
FIVE_MINUTE = {"NOTE": ("USB10Y_USD", 1), "EURO": ("EUR_USD", 1), "YEN": ("USD_JPY", -1), "SILVER": ("XAG_USD", 1), "POUND": ("GBP_USD", 1), "CANADA": ("USD_CAD", -1)}
WHOLE, LATER = ("NOTE", "EURO"), ("YEN", "SILVER", "POUND", "CANADA")  # five-minute bars in all four epochs, and only from October 2015
HOURLY = {"NOTE": ("USB10Y_USD", 1), "EURO": ("EUR_USD", 1), "YEN": ("USD_JPY", -1), "SILVER": ("XAG_USD", 1), "PLATINUM": ("XPT_USD", 1), "PALLADIUM": ("XPD_USD", 1), "COPPER": ("XCU_USD", 1),
          "STOCKS": ("SPX500_USD", -1), "OIL": ("WTICO_USD", 1), "BRENT": ("BCO_USD", 1)}
STAMPED_LATE, RIGHT_FROM = ("PLATINUM", "PALLADIUM"), pd.Timestamp("2012-05-02", tz="UTC")  # the source has them 4 to 5 hours late before this
DAILY = {"VIX": ("VIXCLS", 1), "REAL_YIELD": ("DFII10", -1)}
AGO = {"5M": 1, "15M": 3, "60M": 12}
CLEAR, LITTLE, AFTER_NEWS = 1.5, 0.5, 3.0
TRIO, FOUR = ("NOTE", "YEN", "SILVER"), ("NOTE", "EURO", "YEN", "SILVER")
GROUPS = {"PAIR": (WHOLE, 2), "TRIO": (TRIO, 3), "FOUR": (FOUR, 4), "SIX": (tuple(FIVE_MINUTE), 6)}  # members, and how many must go the same way
HOUR_GROUPS = {"TRIO": (TRIO, 3), "FOUR": (FOUR, 4), "MOST": (tuple(HOURLY), 8)}
ANCHORS = {"LBMA_AM": ("london", 630), "COMEX_OPEN": ("ny", 500), "LBMA_PM": ("london", 900), "SETTLEMENT": ("ny", 810)}
POOLED = {"NEWS": outside.EVENTS, "NUMBERS": tuple(k for k in outside.EVENTS if k != "fomc")}  # all six, and the five that come 08:30
NEWS = POOLED | {k.upper(): (k,) for k in outside.EVENTS}
STRIKES = (50, 100)
HOW = ("WITH", "ALONE", "AGAINST")


class Outside(NamedTuple):
    """Series by the time each value was known. Logs of prices, and the plain value of the daily ones, all turned so that up is up for gold."""
    five: dict
    hourly: dict
    daily: dict
    releases: pd.DataFrame


class Drivers(NamedTuple):
    fields: pd.DataFrame  # the moves of gold and the others over each span in their own usual size, and the clock
    prices: dict  # log price of each market with five-minute bars when each gold bar closed
    sides: dict  # family -> sign -> +1 up, -1 down, 0 silent
    time: dict  # the parts of the day the signs of other markets are also tried in
    context: dict
    clock: tuple  # contexts that are the time of day itself


def load():
    def one(name):
        return outside.notes() if name == "USB10Y_USD" else outside.euro(2010) if name == "EUR_USD" else outside.five_minute(name)
    hourly = {k: way * panel.load(name)[0] for k, (name, way) in HOURLY.items()}
    hourly |= {k: hourly[k][hourly[k].index >= RIGHT_FROM] for k in STAMPED_LATE}
    return Outside({k: way * one(name) for k, (name, way) in FIVE_MINUTE.items()}, hourly, {k: way * outside.daily(name) for k, (name, way) in DAILY.items()}, outside.events())


def whole_numbers(x):
    return {k: np.nan_to_num(np.asarray(v, float)).astype(np.int8) for k, v in x.items()}


def ends(t):
    return pd.DatetimeIndex(t.bars.time) + outside.FIVE


def before(t, x, minutes):
    """The value at the close that many minutes ago. Empty when no bar closed just then."""
    want = t.clock - np.asarray(minutes, np.int64) * MINUTE
    at = np.minimum(np.searchsorted(t.clock, want), len(want) - 1)
    return np.where(t.clock[at] == want, x[at], np.nan)


def even(t, x, n):
    """Change over `n` bars, in the usual size of such a change."""
    move = lead.moved(t, x, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return move / lead.usual(move, n)


# Other markets


def together(x, gold, groups, span, own=()):
    """Signs from the moves of the markets over one span: each of `own` alone, and each group when enough of it goes the same way."""
    out, way, still = {}, beyond(gold, CLEAR, -CLEAR), np.abs(gold) < LITTLE
    for k in own:
        clear = beyond(x[k], CLEAR, -CLEAR)
        out |= {f"{k}_{span}": np.sign(x[k]), f"{k}_{span}_CLEAR": clear, f"{k}_{span}_FIRST": np.where(still, clear, 0), f"{k}_{span}_OTHER_WAY": np.where(clear * gold <= -LITTLE, clear, 0)}
    for name, (members, enough) in groups.items():
        v = np.stack([x[k] for k in members])
        known, up, down = np.isfinite(v).all(0), (v > 0).sum(0), (v < 0).sum(0)
        same = np.where(known, (up >= enough).astype(int) - (down >= enough), 0)
        large = np.abs(np.nan_to_num(v)).mean(0) >= CLEAR
        along, other = np.where(way > 0, up, down), np.where(way > 0, down, up)
        out |= {f"{name}_{span}": same, f"{name}_{span}_CLEAR": same * large, f"{name}_{span}_GOLD_NOT": np.where(still, same, 0), f"{name}_{span}_OTHER_WAY": np.where(same * gold <= -LITTLE, same, 0),
                f"GOLD_{span}_WITH_{name}": np.where(known & (along >= enough), way, 0), f"GOLD_{span}_ALONE_{name}": np.where(known & (2 * along < len(members)), way, 0),
                f"GOLD_{span}_AGAINST_{name}": np.where(known & (2 * other > len(members)), way, 0)}
    return out


def markets(t, gold, prices):
    """Two families: markets with five-minute bars in all epochs, and those that begin in October 2015. And the moves behind them."""
    moves = {span: {"GOLD": even(t, gold, n)} | {k: even(t, v, n) for k, v in prices.items()} for span, n in AGO.items()}
    whole, later = {}, {}
    hour = (gold - before(t, gold, 60)) / (t.atr / np.exp(gold))
    with np.errstate(invalid="ignore"):
        for span, x in moves.items():
            whole |= together(x, x["GOLD"], {"PAIR": GROUPS["PAIR"]}, span, WHOLE)
            later |= together(x, x["GOLD"], {k: v for k, v in GROUPS.items() if k != "PAIR"}, span, LATER)
        for out, names in ((whole, ("PAIR",)), (later, ("TRIO", "FOUR", "SIX"))):  # the same for a move of gold that was already large
            far = beyond(hour, 2, -2)
            out |= {f"GOLD_2ATR_{how}_{k}": np.where(out[f"GOLD_60M_{how}_{k}"] == far, far, 0) for k in names for how in HOW}
    return whole_numbers(whole), whole_numbers(later), moves


def hours(t, gold, o):
    """Ten markets with hourly bars, and two daily numbers. They speak only at the full hour."""
    on = np.flatnonzero((t.clock + lead.FIVE) % HOUR == 0)
    at, out = ends(t)[on], {}
    def change(series, n, oldest):
        move = outside.seen(series, at, "3h") - outside.seen(series, at - pd.Timedelta(hours=n), oldest)
        return move / pd.Series(np.abs(move)).rolling(480, min_periods=240).mean().shift(n).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        for n, oldest in ((1, "3h"), (4, "3h"), (24, "3D")):
            x = {k: change(s, n, oldest) for k, s in o.hourly.items()}
            out |= together(x, change(pd.Series(gold, ends(t)), n, oldest), HOUR_GROUPS, f"{n}H", tuple(HOURLY))
        for k, s in o.daily.items():
            for name, n in (("DAY", 1), ("WEEK", 5)):
                move = s.diff(n)
                v = outside.seen(move / move.abs().rolling(20).mean().shift(n), at, "5D")
                out |= {f"{k}_{name}": np.sign(v), f"{k}_{name}_CLEAR": beyond(v, CLEAR, -CLEAR)}
    def put(v):
        full = np.zeros(len(t.clock), np.int8)
        full[on] = np.nan_to_num(v)
        return full
    return {k: put(v) for k, v in out.items()}


# The clock


def since(t):
    """Minutes from each fixed time to the close of the bar, the same day. Below 0 before it."""
    return {k: getattr(t, zone) % 1440 - at for k, (zone, at) in ANCHORS.items()}


def kinds_of_day(t, releases):
    """Days with one of the five numbers 08:30, Thursdays without one, when the weekly jobless claims come just then and the calendar does not know it, and the other days."""
    at = releases.release_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    early = np.isin(new_york_day(t), np.unique(at[at.dt.strftime("%H:%M") == "08:30"].dt.floor("D").to_numpy()))
    thursday = pd.DatetimeIndex(new_york_day(t)).dayofweek.to_numpy() == 3
    return dict(NEWS_DAY=early, CLAIMS_DAY=thursday & ~early, QUIET_DAY=~thursday & ~early)


def fixed_times(t, close, days):
    """Gold on its way into a fixed time, its first answer after it, and up or down at that time alone."""
    out, unit = {}, t.atr
    with np.errstate(invalid="ignore"):
        for name, s in since(t).items():
            after, near = np.maximum(s, 0), (s >= 0) & (s <= 15)
            at = before(t, close, after)
            into = {k: (at - before(t, close, after + k)) / unit for k in (30, 60)}
            out |= {f"UP_HOUR_BEFORE_{name}": s == -60, f"UP_AFTER_{name}": near}
            for k, clear in ((30, 0.75), (60, 1.0)):
                out |= {f"INTO_{name}_{k}M": beyond(into[k], 0.25, -0.25) * near, f"INTO_{name}_{k}M_CLEAR": beyond(into[k], clear, -clear) * near}
            answer = {}
            for k, least in ((5, 0.1), (15, 0.25)):
                v = (before(t, close, np.maximum(s - k, 0)) - at) / unit
                answer[k] = beyond(v, least, -least) * ((s >= k) & (s <= k + 10))
                out[f"FIRST_{k}M_AFTER_{name}"] = answer[k]
            pushed = beyond(into[30], 0.25, -0.25)
            out |= {f"GOES_ON_AFTER_{name}": np.where(pushed * answer[15] > 0, answer[15], 0), f"TURNS_AFTER_{name}": np.where(pushed * answer[15] < 0, answer[15], 0)}
        s = since(t)["COMEX_OPEN"]  # 08:20, and at 08:30 a number comes on some days
        ten = (before(t, close, np.maximum(s - 10, 0)) - before(t, close, np.maximum(s, 0))) / unit
        out["FROM_0820_TO_0830"] = beyond(ten, 0.1, -0.1) * (s == 10)
        for k in ("INTO_COMEX_OPEN_30M", "FIRST_5M_AFTER_COMEX_OPEN", "FROM_0820_TO_0830"):
            out |= {f"{k}_{kind}": out[k] * on for kind, on in days.items()}
    return out


def new_york_day(t):
    return ends(t).tz_convert("America/New_York").tz_localize(None).floor("D").to_numpy()


def strikes(t, near):
    """Round prices. CROSSED: on the other side than 15 minutes ago. TOWARDS: at most half an ATR away, read as drawn to it. TURNED: touched it in the last half hour and went back."""
    close, high, low, out = *(t.bars[k].to_numpy(float) for k in ("close", "high", "low")), {}
    old, past = before(t, close, 15), before(t, close, 30)
    top, floor = pd.Series(high).rolling(6).max().to_numpy(), pd.Series(low).rolling(6).min().to_numpy()
    with np.errstate(invalid="ignore"):
        for n in STRIKES:
            over, under, nearest = n * np.ceil(close / n), n * np.floor(close / n), n * np.round(close / n)
            gap = (nearest - close) / t.atr
            one = {"CROSSED": np.where(np.floor(close / n) != np.floor(old / n), np.sign(close - old), 0), "TOWARDS": np.where((np.abs(gap) <= 0.5) & (np.abs(gap) >= 0.05), np.sign(gap), 0),
                   "TURNED": ((floor <= under + 0.05 * t.atr) & (close >= under + 0.25 * t.atr) & (past >= under)).astype(int) - ((top >= over - 0.05 * t.atr) & (close <= over - 0.25 * t.atr) & (past <= over))}
            out |= {f"{k}_{n}": v for k, v in one.items()} | {f"{k}_{n}_AT_FIXED_TIME": v * near for k, v in one.items()}
    return {k: np.nan_to_num(v) for k, v in out.items()}


# The releases


def release_clock(t, releases, kinds):
    """Minutes since the last release of these kinds and minutes to the next, at the close of the bar."""
    r, now = np.unique(pd.DatetimeIndex(releases.release_utc[releases.event.isin(kinds)]).as_unit("ns").asi8), t.clock + lead.FIVE
    if not len(r):
        return np.full(len(now), 10**6), np.full(len(now), 10**6)
    last, following = np.searchsorted(r, now, side="right") - 1, np.searchsorted(r, now, side="left")
    return np.where(last >= 0, (now - r[np.maximum(last, 0)]) // MINUTE, 10**6), np.where(following < len(r), (r[np.minimum(following, len(r) - 1)] - now) // MINUTE, 10**6)


def news(t, close, gold, prices, releases):
    """The hour before a release, and the first 5 and 15 minutes after it in gold and in the other markets. Two families, as for the markets."""
    whole, later = {}, {}
    size = {k: {name: lead.usual(lead.moved(t, v, AGO[f"{k}M"]), AGO[f"{k}M"]) for name, v in prices.items()} for k in (5, 15)}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, kinds in NEWS.items():
            s, wait = release_clock(t, releases, kinds)
            at = before(t, close, np.minimum(s, 240))
            pre = (at - before(t, close, np.minimum(s, 240) + 60)) / t.atr
            whole |= {f"UP_HOUR_BEFORE_{name}": wait == 60, f"UP_AFTER_{name}": s == 0, f"PRE_{name}": beyond(pre, 0.25, -0.25) * (s == 0)}
            for k in (5, 15):
                on = s == k
                own = np.where(on, (close - before(t, close, k)) / t.atr, np.nan)
                x = {m: np.where(on, (v - before(t, v, k)) / size[k][m], np.nan) for m, v in prices.items()}
                went = {m: np.nan_to_num(np.sign(v)) for m, v in x.items()} | {"GOLD": np.nan_to_num(np.sign(own))}
                def same(names):
                    total = sum(went[m] for m in names)
                    return np.where(np.abs(total) == len(names), np.sign(total), 0)
                first = f"{k}M_AFTER_{name}"
                whole |= {f"{m}_{first}": went[m] for m in ("GOLD", *WHOLE)} | {f"GOLD_NOTE_EURO_{first}": same(("GOLD", *WHOLE))}
                if name in POOLED:
                    pair, pushed = same(WHOLE), beyond(pre, 0.25, -0.25)
                    whole |= {f"GOLD_{first}_CLEAR": beyond(own, 0.5, -0.5), f"NOTE_{first}_CLEAR": beyond(x["NOTE"], AFTER_NEWS, -AFTER_NEWS), f"EURO_{first}_CLEAR": beyond(x["EURO"], AFTER_NEWS, -AFTER_NEWS), f"PAIR_{first}": pair,
                              f"PAIR_{first}_GOLD_NOT": np.where(pair * went["GOLD"] <= 0, pair, 0), f"GOLD_{first}_AS_BEFORE": np.where(pushed * went["GOLD"] > 0, went["GOLD"], 0), f"GOLD_{first}_NOT_AS_BEFORE": np.where(pushed * went["GOLD"] < 0, went["GOLD"], 0)}
                    four = same(FOUR)
                    later |= {f"{m}_{first}": went[m] for m in LATER} | {f"FOUR_{first}": four, f"GOLD_AND_FOUR_{first}": np.where(four == went["GOLD"], four, 0), f"FOUR_{first}_GOLD_NOT": np.where(four * went["GOLD"] <= 0, four, 0)}
    return whole, later


# All of it


def read(t, o):
    close, seen = t.bars.close.to_numpy(float), ends(t)
    gold, prices = np.log(close), {k: outside.seen(s, seen, "20min") for k, s in o.five.items()}
    whole, later, moves = markets(t, gold, prices)
    news_whole, news_later = news(t, close, gold, prices, o.releases)
    clock, days = since(t), kinds_of_day(t, o.releases)
    near = np.any([np.abs(s) <= 30 for s in clock.values()], 0)
    sides = dict(FIXED_TIMES=whole_numbers(fixed_times(t, close, days) | strikes(t, near)), NEWS=whole_numbers(news_whole), MARKETS=whole, MARKETS_FROM_2016=later | whole_numbers(news_later), HOURS=hours(t, gold, o))
    s, wait = release_clock(t, o.releases, outside.EVENTS)
    time = {f"BEFORE_{k}": (v >= -60) & (v <= -5) for k, v in clock.items()} | {f"AFTER_{k}": (v >= 0) & (v <= 60) for k, v in clock.items()} | dict(BEFORE_NEWS=(wait >= 5) & (wait <= 60), AFTER_NEWS=(s >= 5) & (s <= 120))
    around = {f"{k} {a:+d} TO {a + 10:+d}": (v >= a) & (v <= a + 10) for k, v in clock.items() for a in range(-60, 121, 15)}
    around["SETTLEMENT 13:00 TO 13:35"] = (clock["SETTLEMENT"] >= -30) & (clock["SETTLEMENT"] <= 5)
    ten, fix = ((v >= 0) & (v <= 10) for v in (t.ny % 1440 - 600, clock["LBMA_PM"]))  # the same bars except some weeks a year, when only one of the countries has changed its clock
    around |= {"NEW_YORK_10:00 WITHOUT THE FIX": ten & ~fix, "LBMA_PM NOT AT NEW_YORK_10:00": fix & ~ten}
    context = dict(around)
    for name, kinds in NEWS.items():
        s, wait = release_clock(t, o.releases, kinds)
        context |= {f"HOUR_BEFORE_{name}": (wait >= 5) & (wait <= 60), f"HOUR_AFTER_{name}": (s >= 0) & (s <= 55), f"SECOND_HOUR_AFTER_{name}": (s >= 60) & (s <= 120)}
    day = clock["COMEX_OPEN"]
    context |= {f"COMEX_OPEN_{kind}": (day >= 0) & (day <= 60) & on for kind, on in days.items()}
    context |= {k: v != 0 for k, v in sides["FIXED_TIMES"].items() if k.startswith(("CROSSED", "TOWARDS", "TURNED"))}
    for k, v in clock.items():
        at_it, pushed = (v >= 0) & (v <= 15), sides["FIXED_TIMES"][f"INTO_{k}_30M_CLEAR"] != 0
        context |= {f"PUSHED_INTO_{k}": at_it & pushed, f"CALM_INTO_{k}": at_it & (sides["FIXED_TIMES"][f"INTO_{k}_30M"] == 0)}
    for part, names in (("MARKETS", ("PAIR",)), ("MARKETS_FROM_2016", ("TRIO", "FOUR", "SIX"))):
        for span in AGO:
            for k in names:
                v = sides[part]
                x = np.stack([moves[span][m] for m in GROUPS[k][0]])
                with np.errstate(invalid="ignore"):
                    known, agree, apart = np.isfinite(x).all(0), v[f"{k}_{span}"] != 0, (x > 0).any(0) & (x < 0).any(0)
                context |= {f"{k}_{span}_AGREES": agree, f"{k}_{span}_OPPOSITE": known & apart, f"{k}_{span}_STILL": known & ~agree & ~apart, f"{k}_{span}_AGREES_CLEAR": v[f"{k}_{span}_CLEAR"] != 0}
                context |= {f"GOLD_{span}_{how}_{k}": v[f"GOLD_{span}_{how}_{k}"] != 0 for how in HOW}
    for k in o.daily:
        v = outside.seen((DAILY[k][1] * o.daily[k]).rolling(250, min_periods=200).rank(pct=True), seen, "5D")  # as it is quoted, so a high yield is high
        context |= {f"{k}_HIGH_THIS_YEAR": v >= 0.8, f"{k}_LOW_THIS_YEAR": v <= 0.2}
    fields = {f"{k.lower()}_{span.lower()}": v for span, x in moves.items() for k, v in x.items()} | {f"since_{k.lower()}": v.astype(float) for k, v in clock.items()}
    s, _ = release_clock(t, o.releases, outside.EVENTS)
    fields |= dict(since_news=np.minimum(s, 240).astype(float))
    return Drivers(pd.DataFrame(fields), prices, sides, time, context, tuple(around))


def turned(x):
    """The same moments with gold and every other market upside down. The clock is as it was."""
    return pd.DataFrame({k: x[k] if k.startswith("since_") else -x[k] for k in x})
