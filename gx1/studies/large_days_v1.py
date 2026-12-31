"""After the largest moves of the last day, does the market go on the same way? One rule, no model, on prices it was not found on.

    python -m gx1.studies.large_days_v1 --out NEW_FOLDER

RULE     the move of the last day is the log close now minus the log close one trading day of bars ago (276 M5 bars or 23 hours). When it is
         larger, up or down, than the limit that 10 percent of the bars passed in the three calendar months before, the call goes the same
         way. The limit is set again every month and never from answers. This is the rule as it was found on gold in 2016-June 2026
ANSWER   from the next open, which limit is reached first within five trading days, 2 H1 ATR above or below? For gold also at least 10 dollars.
         Neither, or both in one bar, is a half
POINTS   the share of right calls minus what the same call at another moment of the next twelve months would have got (gx1.judge.right_way)

Two questions, and the rule HOLDS only if both are answered yes
OTHERS   silver, platinum, palladium, copper, two oils, S&P 500, the US ten-year note, the euro and the yen, hourly, 2010-June 2026, all calls together
OLD_GOLD gold on M5, July 2006 to December 2015

Yes means: the mean is above zero with a 95 percent interval above zero (blocks of four whole weeks, drawn once for all markets together), buys alone and
sells alone are above zero and each at least a tenth of the calls, and there are calls in every year that weigh at least 30 weeks. OTHERS also
asks that at least six of the ten markets are above zero, that the six that are not metals get more than half of the points of all ten, since metals
follow gold, and that 2010-2015 alone is above zero, since the rule was found on gold in the years after.
OLD_GOLD_ABOVE_ZERO only tells which side of zero old gold fell on. Ten years of gold are too few to be sure even of a true pattern.

Told beside it, and decides nothing: every market and period, the largest 5 and 20 percent, every bar, size measured in H1 ATR, how far the
price went against the calls, gold in the years the rule was found, and gold on hours, to see that the coarser bars give the same answer.
Direction only, no costs. A yes approves nothing for trading. The prices are old ones, used before for other questions.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd

from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.data import SEALED_FROM, checked, need
from gx1.features import market_panel_v1 as panel
from gx1.gbdt import data, evaluate
from gx1.judge import net_move, right_way
from gx1.labels import hundred_pips as label
from gx1.models.four_experts import called

GOLD = "XAU_USD"
METALS = ("XAG_USD", "XPT_USD", "XPD_USD", "XCU_USD")
NOT_METALS = ("WTICO_USD", "BCO_USD", "SPX500_USD", "USB10Y_USD", "EUR_USD", "USD_JPY")
OTHERS = METALS + NOT_METALS
SHARE, MONTHS = 0.10, 3
SHOWN_SHARES = (0.05, 0.20, 1.0)
LONGEST_DAY = 5.0  # calendar days. A move over a longer hole in the prices is not the move of a day
OTHERS_SPAN, OLD_SPAN = ("2010-01", "2026-06"), ("2006-07", "2015-12")
PARTS = {"2010-2015": ("2010-01", "2015-12"), "2016-2021": ("2016-01", "2021-12"), "2022-2026H1": ("2022-01", "2026-06")}
LEAST_MARKETS, DRAWS = 6, 4000


class Tape(NamedTuple):
    bars: pd.DataFrame
    atr: np.ndarray  # H1 ATR known when the bar closed
    day: int  # bars in a trading day
    most: int  # bars before the race is called off
    least: float  # smallest distance, in the price of the market


def hourly(name):
    """One market of the panel without Friday 17:00 to Sunday 18:00 in New York, the clock of the gold tape. For the euro and the yen that also takes
    a live hour on Sunday. Platinum and palladium are stamped 4-5 hours late until about 1 May 2012, so there it takes live hours on Friday."""
    bars = panel.load(name)[0]
    bars = bars[~scheduled_weekly_closure_mask(bars.time)].reset_index(drop=True)
    need(bars.time.iloc[-1] < SEALED_FROM, "SEALED_PRICES")
    return Tape(bars, hour_atr(bars), 23, 115, label.LEAST if name == GOLD else 0.0)


def gold(first=data.gold.FIRST):
    bars = data.load(SEALED_FROM, first)
    return Tape(bars, data.atr(bars), 276, label.MOST, label.LEAST)


def hour_atr(bars):
    """Wilder ATR14 of hourly bars, the one that just closed with it. The same as gx1.gbdt.data.atr at the end of an hour."""
    prev = bars.close.shift()
    reach = pd.concat([bars.high - bars.low, (bars.high - prev).abs(), (bars.low - prev).abs()], axis=1).max(axis=1)
    return reach.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


@numba.njit
def race(o, h, l, reach, known, most):  # noqa: E741
    """The limit reached first from the next open: +1, -1 or 0. Bars it took, how far the price went each way before that, and if a call up or down got
    there before the price had gone half as far against it."""
    n = len(o)
    side, took = np.zeros(n, np.int8), np.full(n, most, np.int32)
    low, high = np.zeros(n), np.zeros(n)
    tight = np.zeros((2, n), np.bool_)
    for t in np.flatnonzero(known):
        a, r = o[t + 1], reach[t]
        for k in range(t + 1, t + 1 + most):
            u, d = h[k] >= a + r, l[k] <= a - r
            low[t], high[t] = max(low[t], a - l[k]), max(high[t], h[k] - a)
            if u or d:
                took[t] = k - t
                if u and d:
                    side[t] = 1 if o[k] >= a + r else (-1 if o[k] <= a - r else 0)
                else:
                    side[t] = 1 if u else -1
                tight[0, t], tight[1, t] = side[t] == 1 and low[t] < r / 2, side[t] == -1 and high[t] < r / 2
                break
    return side, took, low, high, tight


def moved(tape):
    """Log move of the last trading day. Empty where there is no such day."""
    close, clock, n = np.log(tape.bars.close.to_numpy(float)), pd.DatetimeIndex(tape.bars.time).as_unit("ns").asi8 / 864e11, tape.day
    out = np.full(len(close), np.nan)
    out[n:] = np.where(clock[n:] - clock[:-n] <= LONGEST_DAY, close[n:] - close[:-n], np.nan)
    return out


def largest(move, month, share):
    """+1, -1 or 0. `month` counts months without a break. A month gets calls only when the three before it are in the data."""
    out, there = np.zeros(len(move), np.int8), np.isfinite(move)
    for m in np.unique(month):
        if share == 1:
            out[(month == m) & there] = np.sign(move[(month == m) & there])
        elif np.isin(np.arange(m - MONTHS, m), month).all():
            past = move[(month >= m - MONTHS) & (month < m) & there]
            out[month == m] = called(np.nan_to_num(move[month == m]), past, share)
    return out


def number(month):
    return pd.Period(month, "M").ordinal


def measured(tape, name, shares=(SHARE, *SHOWN_SHARES)):
    """Every call of the rule with its answer, one table for all shares. `size` "atr" measures the move in H1 ATR, only for the tenth."""
    bars, n = tape.bars, len(tape.bars)
    known = np.isfinite(tape.atr) & (tape.atr > 0) & (np.arange(n) < n - tape.most - 1)
    reach = np.where(known, np.maximum(tape.least, label.ATRS * np.where(known, tape.atr, 0)), np.nan)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))  # noqa: E741
    side, took, low, high, tight = race(o, h, l, reach, known, tape.most)
    at, stamp = right_way.calendar(bars.time), pd.DatetimeIndex(bars.time)
    month, row = (stamp.year.to_numpy() - 1970) * 12 + stamp.month.to_numpy() - 1, np.flatnonzero(known)
    usual, up, down = (np.full(n, np.nan) for _ in range(3))
    for out, value in ((usual, side.astype(float)), (up, tight[0]), (down, tight[1])):
        out[row] = right_way.coming(value[row], at.day[row])
    move, told = moved(tape), []
    in_atr = move * c / np.where(tape.atr > 0, tape.atr, np.nan)
    for size, m, some in (("log", move, shares), ("atr", in_atr, (SHARE,))):
        for share in some:
            call = largest(m, month, share)
            on = np.flatnonzero(known & (call != 0))
            w = call[on]
            told.append(pd.DataFrame(dict(
                market=name, size=size, share=share, row=on.astype(np.int32), month=month[on].astype(np.int32), year=at.year[on].astype(np.int16), week=at.week[on].astype(np.int32), call=w, side=side[on],
                points=right_way.points(w, side[on].astype(float), usual[on]), luck=50 + 50 * w * usual[on], reach=reach[on], took=took[on],
                against=np.where(w > 0, low[on], high[on]) / reach[on], tight=np.where(w > 0, tight[0, on], tight[1, on]), tight_luck=np.where(w > 0, up[on], down[on]))))
    return pd.concat(told, ignore_index=True)


def within(table, span, markets=None, share=SHARE, size="log"):
    on = (table.share == share) & (table["size"] == size) & (table.month >= number(span[0])) & (table.month <= number(span[1]))
    return table[on if markets is None else on & table.market.isin(markets)]


def page(t):
    """One group of calls. Blocks are weeks of the calendar, so all markets of the same weeks are drawn together."""
    if t.empty:
        return None
    mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None  # noqa: E731
    buy, right = t.call > 0, t.side == t.call
    quarters = lambda v: [round(float(q), 3) for q in np.quantile(v, (0.5, 0.75, 0.9))] if len(v) else None  # noqa: E731
    by_market = t.groupby("market").points.mean()
    return dict(
        calls=len(t), points=mean(t.points), points_ci=evaluate.interval(t.points.to_numpy(), t.week.to_numpy() // right_way.BLOCK, draws=DRAWS),
        buys=round(float(buy.mean()), 3), points_buys=mean(t.points[buy]), points_sells=mean(t.points[~buy]), right=mean(100 * right), wrong=mean(100 * (t.side == -t.call)), luck=mean(t.luck),
        neither=mean(100 * (t.side == 0)),
        always_buying_the_same_bars=mean(50 + 50.0 * t.side), markets_above_zero=int((by_market > 0).sum()), mean_of_markets=mean(by_market), weeks_by_weight=round(net_move.weight(t.week.to_numpy()), 1),
        years={int(y): dict(calls=len(g), points=mean(g.points)) for y, g in t.groupby("year")},
        against_right=quarters(t.against[right]), half_against=dict(right=mean(100 * t.tight), luck=mean(100 * t.tight_luck), points=mean(100 * (t.tight - t.tight_luck)), ci=evaluate.interval(100 * (t.tight - t.tight_luck).to_numpy(), t.week.to_numpy() // right_way.BLOCK, draws=DRAWS)))


def yes(p, span):
    """Surely above zero, both ways, with calls enough in every year."""
    if p is None:
        return False
    years = range(int(span[0][:4]), int(span[1][:4]) + 1)
    both = right_way.LEAST_SIDE <= p["buys"] <= 1 - right_way.LEAST_SIDE and p["points_buys"] > 0 and p["points_sells"] > 0
    return bool(p["points"] > 0 and p["points_ci"][0] > 0 and both and set(p["years"]) == set(years) and p["weeks_by_weight"] >= net_move.LEAST_WEEKS)


def verdict(others, not_metals, others_early, old_gold):
    first = (yes(others, OTHERS_SPAN) and others["markets_above_zero"] >= LEAST_MARKETS and not_metals is not None and not_metals["points"] > others["points"] / 2
             and others_early is not None and others_early["points"] > 0)
    second = yes(old_gold, OLD_SPAN)
    return dict(OTHERS=bool(first), OLD_GOLD=second, HOLDS=bool(first and second), OLD_GOLD_ABOVE_ZERO=bool(old_gold is not None and old_gold["points"] > 0))


def judged(table):
    """`table` holds the ten markets and gold on hours by their names, and gold on M5 as GOLD_M5."""
    deciding = dict(others=page(within(table, OTHERS_SPAN, OTHERS)), not_metals=page(within(table, OTHERS_SPAN, NOT_METALS)),
                    others_early=page(within(table, PARTS["2010-2015"], OTHERS)), old_gold=page(within(table, OLD_SPAN, ["GOLD_M5"])))
    beside = {"metals": page(within(table, OTHERS_SPAN, METALS))}
    for name in OTHERS:
        beside[name] = page(within(table, OTHERS_SPAN, [name]))
    for part, span in PARTS.items():
        for name, some in (("ten markets", OTHERS), ("metals", METALS), ("not metals", NOT_METALS), ("gold M5", ["GOLD_M5"]), ("gold on hours", [GOLD])):
            beside[f"{name}, {part}"] = page(within(table, span, some))
    beside["gold M5, 2006H2-2009"] = page(within(table, (OLD_SPAN[0], "2009-12"), ["GOLD_M5"]))
    for tag, how in {**{f"largest {100 * s:.0f} percent": dict(share=s) for s in SHOWN_SHARES}, "size in H1 ATR": dict(size="atr")}.items():
        beside[f"ten markets, {tag}"] = page(within(table, OTHERS_SPAN, OTHERS, **how))
        beside[f"old gold, {tag}"] = page(within(table, OLD_SPAN, ["GOLD_M5"], **how))
    return dict(verdict=verdict(**deciding), deciding=deciding, beside=beside)


def line(p):
    return "nothing" if p is None else (f"{p['points']:+.2f} {list(p['points_ci'])} buys {p['points_buys']} ({100 * p['buys']:.0f} %) sells {p['points_sells']}, right {p['right']:.1f} wrong {p['wrong']:.1f} neither {p['neither']:.1f} luck {p['luck']:.1f} always buying "
                                        f"{p['always_buying_the_same_bars']:.1f}, {p['calls']} calls worth {p['weeks_by_weight']:.0f} weeks, {p['markets_above_zero']} markets above zero, against {p['against_right']}, half against {p['half_against']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir()
    began = time.time()
    table = pd.concat([measured(gold(), "GOLD_M5"), *(measured(hourly(name), name) for name in (GOLD, *OTHERS))], ignore_index=True)
    table.to_parquet(a.out / "CALLS.parquet")
    result = dict(plan=__doc__, **judged(table), source=checked.code())
    result["calls_sha256"], result["seconds"] = hashlib.sha256((a.out / "CALLS.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for part in ("deciding", "beside"):
        for name, p in result[part].items():
            print(f"{name:38s} {line(p)}")
    for name, p in result["deciding"].items():
        print("years", name, json.dumps(p["years"]))
    print(result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
