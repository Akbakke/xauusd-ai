"""Do the best entries pay with OANDA's costs if the bot only opens when the spread is small? No orders.

PLAN, fixed before any result was read. The user, 26 December 2026: "OANDA" as broker. The tape holds OANDA's own bid
and ask. entry_timing_study_v1 found that the entries are clearly positive without spread and unproven with it.
Spread by hour and year was looked at first: it is flat over the day apart from 16-19 New York time.
- Forecasts of SELECTIVE_DIRECTION_V2_20261226_001, surest 10 percent, runs as in entry_timing_study_v1.
- Three entries, the best three there: FOUR_HOURS FIRST, ONE_HOUR STRONG and ONE_HOUR CONFIRM.
- ANY opens as before. HOURS opens only outside 16-19 New York time. CHEAP opens only when the spread divided by
  the H1 ATR is at most the median of all bars of the year before. A run waits for the first bar that qualifies.
- One position at a time, following stop of two limits, bid and ask. Bought positions pay 6 percent a year on the full
  value for the time held, sold ones get nothing. The rate is an assumption, not OANDA's quote.
- Six tests, HOURS and CHEAP on three entries. A rule PAYS when mean R after financing is above zero with a 99.17
  percent interval over four-week blocks, above zero in 2016-2021, 2022-2024 and 2025-2026H1, sells are not below zero,
  and it beats RANDOM entries of the same month, hour and side that also meet the rule, 95 percent interval.
- The entries were picked on these same years, so a pass is unconfirmed. 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import chart_setup_study_v1 as charts
from gx1.audit import entry_timing_study_v1 as timing
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import ride_the_move_study_v1 as riding
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

ENTRIES = (("FOUR_HOURS", "FIRST"), ("ONE_HOUR", "STRONG"), ("ONE_HOUR", "CONFIRM"))
RULES, SPANS, TESTS, RATE = ("ANY", "HOURS", "CHEAP"), horizons.SPANS, 6, 0.06
_SHARED = {}


def allowed(bars, cost, atr, years):
    """Bars where each rule lets a position open."""
    known = (bars.time + pd.Timedelta(minutes=5)).dt.tz_convert("America/New_York").dt.hour.to_numpy()
    share, cheap = cost / atr, np.zeros(len(bars), bool)
    for y in range(SPANS["all"][0], SPANS["all"][1] + 1):
        cheap[years == y] = share[years == y] <= np.nanmedian(share[years == y - 1])
    return dict(ANY=np.ones(len(bars), bool), HOURS=(known < 16) | (known > 18), CHEAP=cheap)


def enter(rows, call, level, close, half, gap, rule, open_):
    """First bar of each run where the entry rule is met and a position may open."""
    new = np.r_[True, (np.diff(rows) > gap) | (np.diff(call) != 0)]
    of, start = np.cumsum(new) - 1, rows[new]
    ready = dict(FIRST=np.ones(len(rows), bool), STRONG=level >= 2, CONFIRM=call * (close[rows] - close[start[of]]) >= half[rows])[rule]
    at = np.flatnonzero(ready & open_[rows])
    at = at[np.unique(of[at], return_index=True)[1]]
    return rows[at], call[at]


def _trade(job):
    (name, entry), rule = job
    open_ = _SHARED["allowed"][rule]
    riding._SHARED[name] = _SHARED[job]
    riding._SHARED["pool"] = [p[open_[p]] for p in _SHARED["pool"]]
    return riding.one_test((name, 2.0))


def after_financing(d, close, now):
    """Trades with R after financing. Random entries pay the same per R as the trade they are matched to."""
    i, out = d[:, 0].astype(int), d.copy()
    years = (now[np.minimum(i + d[:, 3].astype(int), len(now) - 1)] - now[i]) / (365 * 86400e9)
    fee = np.where(d[:, 1] > 0, RATE * years * close[i] / d[:, 4], 0)
    out[:, 2] -= fee
    out[:, 5] -= fee
    return out


def judge(d, years, block):
    page, at, sells = riding.page(d, years, block), d[:, 0].astype(int), d[:, 1] < 0
    whole, total = page["all"], np.r_[0, np.cumsum(d[:, 2])]
    whole.update(mean_r_9917=charts.interval(d[:, 2], block[at], 0.05 / TESTS), buys_r=round(float(d[~sells, 2].mean()), 3), sells_r=round(float(d[sells, 2].mean()), 3),
                 random_buys_r=round(float(np.nanmean(d[~sells, 5])), 3), random_sells_r=round(float(np.nanmean(d[sells, 5])), 3),
                 worst_fall_r=round(float((np.maximum.accumulate(total) - total).max()), 1), without_best_ten=round(float(np.sort(d[:, 2])[:-10].mean()), 3))
    page["by_year"] = {int(y): [int((years[at] == y).sum()), round(float(d[years[at] == y, 2].mean()), 2)] for y in np.unique(years[at])}
    page["pays"] = bool(whole["mean_r_9917"][0] > 0 and all(page[s]["mean_r"] > 0 for s in SPANS) and whole["sells_r"] >= 0 and whole["over_random_95"][0] > 0)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of SELECTIVE_DIRECTION_V2")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, result = time.time(), run.load_tape(), {}
    years, now, atr, close = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS, model.h1_atr(bars), bars.close.to_numpy(float)
    block, cost = ((now // 10**9 // 86400 + 3) // 7) // 4, horizons.spread(bars)
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    riding._SHARED.update(q=charts.quotes(bars), atr=atr, cell=cell)
    _SHARED.update(allowed=allowed(bars, cost, atr, years), pool=np.split(order, np.flatnonzero(np.diff(cell[order])) + 1))
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        stored_rows, stored = z["rows"], {k: z[k] for k in timing.NAMES}
    for name, entry in ENTRIES:
        horizon, size = horizons.HORIZONS[name]
        p = np.full(len(bars), np.nan)
        p[stored_rows] = stored[name]
        level = timing.sure_calls(p, years, horizons.first_reach(bars, horizon, size)[1])
        rows = np.flatnonzero(level)
        for rule in RULES:
            _SHARED[(name, entry), rule] = enter(rows, np.where(p[rows] > 0.5, 1, -1), level[rows], close, size * atr / 2, horizon, entry, _SHARED["allowed"][rule])
    jobs = [(e, r) for e in ENTRIES for r in RULES]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        done = dict(zip(jobs, pool.map(_trade, jobs, chunksize=1)))
    for (e, rule), raw in done.items():
        key, d = "_".join(e), after_financing(raw, close, now)
        page = judge(d, years, block)
        page["all"].update(spread_r=round(float((cost[d[:, 0].astype(int)] / d[:, 4]).mean()), 3), before_financing=round(float(raw[:, 2].mean()), 3))
        result.setdefault(key, {})[rule] = page
        print(f"{key:20}{rule:6}", page["all"], {s: page[s]["mean_r"] for s in SPANS if s != "all"}, "pays", page["pays"], "\n     ", page["by_year"], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "TRADES.npz", **{f"{'_'.join(e)}|{r}": d for (e, r), d in done.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, result=result, seconds=round(time.time() - began), forecasts=run.sha((a.forecasts / "FORECASTS.npz").read_bytes()),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, timing.__file__, riding.__file__, charts.__file__, horizons.__file__))}), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
