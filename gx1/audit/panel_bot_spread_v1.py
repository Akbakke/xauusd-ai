"""Can a stricter version of the eleven-market bot stand a doubled spread better? No orders.

PLAN, fixed before any result was read. panel_bot_ready_v1 showed that a doubled spread takes half the gain or more.
- Eight settings: open only when the expected move beats 3, 4, 6 or 8 spreads, with the forecast for 12 hours or the
  mean of the forecasts for 12 and 23 hours. The bot still believes in the normal spread. The first setting is today's bot.
- The setting with the best Sharpe in 2016-2021 when the spread is doubled is CHOSEN.
- It becomes the next version only when, against today's bot, Sharpe with doubled spread is higher in 2013-2015 and in
  2022-2026H1, the daily gain over both periods together, each bot scaled to the same volatility, has a 95 percent
  interval above zero, and Sharpe with normal spread is at least nine tenths of today's in both periods.
- Both periods have been used once before to confirm today's bot. No TEST.
"""

import argparse
import itertools
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_bot_ready_v1 as ready
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import build_panel_bot_v1 as build
from gx1.scripts import run_selective_direction_v1 as run

SETTINGS = tuple(itertools.product(("12", "12+23"), (3, 4, 6, 8)))
JUDGED = ("2013-2015", "2022-2026H1")


def side_of(d, moves, blend, k):
    """`moves` holds the expected log move per horizon. The price of trading is that of the shorter horizon."""
    move = moves[12] if blend == "12" else (moves[12] + moves[23]) / 2
    spread, out = np.nan_to_num(d["spread"], nan=np.inf), np.zeros(len(move), np.int8)
    for first, last in ((2013, 2015), (2016, 2026)):
        side = value.positions(np.nan_to_num(move), {s: k * spread + d["fee"][s] * 12 / value.YEAR_HOURS for s in (1, -1)}, d["open_"])
        out += np.where((d["years"] >= first) & (d["years"] <= last), side, 0).astype(np.int8)
    return out


def both(day):
    return pd.concat([check.within(day, *ready.PERIODS[p]) for p in JUDGED])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of PANEL_VALUE_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, data = time.time(), build.load_data()
    value._S["data"] = data
    p = {(h, m): np.zeros(len(d["years"])) for h in (12, 23) for m, d in data.items()}
    jobs = [(check.INPUTS, h, y, w) for h in (12, 23) for y in check.FRESH for w in value.WINDOWS]
    with multiprocessing.get_context("fork").Pool(value.WORKERS) as pool:
        for (_, h, _, _), got in zip(jobs, pool.imap(value._fit, jobs)):
            for m, (r, v) in got.items():
                p[h, m][r] += v / len(value.WINDOWS)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        for h, m in p:
            late = data[m]["years"] >= 2016
            p[h, m][late] = z[f"{check.INPUTS}|{h}|{m}"][late]
    days, result = {}, {"settings": {}}
    for s in SETTINGS:
        side = {m: side_of(d, {h: p[h, m] * d["atr"] * np.sqrt(h) for h in (12, 23)}, *s) for m, d in data.items()}
        for name, times in (("normal", 1), ("double", 2)):
            days[s, name] = check.by_day({m: value.gain(d, side[m], times) for m, d in data.items()}, data).sum(axis=1)
        changes = sum(int((np.diff(np.r_[0, v]) != 0).sum()) for v in side.values())
        result["settings"]["|".join(map(str, s))] = page = {n: {k: value.stats(days[s, n], v) for k, v in ready.PERIODS.items()} for n in ("normal", "double")}
        page["changes_per_year"] = round(changes / 13.5)
        print(s, "changes a year", page["changes_per_year"], {n: {k: (v["yearly"], v["sharpe"]) for k, v in page[n].items()} for n in ("normal", "double")}, flush=True)
    chosen, old = max(SETTINGS, key=lambda s: value.stats(days[s, "double"], ready.PERIODS["2016-2021"])["sharpe"]), SETTINGS[0]
    x, y = both(days[chosen, "double"]), both(days[old, "double"])
    gap = value.interval((x / x.std() - y / y.std()).to_numpy())

    def sharpe(s, name, k):
        return value.stats(days[s, name], ready.PERIODS[k])["sharpe"]

    checks = dict(another_setting=chosen != old, better_with_double_spread=all(sharpe(chosen, "double", k) > sharpe(old, "double", k) for k in JUDGED), interval_above_zero=gap[0] > 0,
                  normal_spread_kept=all(sharpe(chosen, "normal", k) >= 0.9 * sharpe(old, "normal", k) for k in JUDGED))
    checks = {k: bool(v) for k, v in checks.items()}
    result.update(chosen=list(chosen), scaled_gain_95=gap, checks=checks, replaces=all(checks.values()))
    print("CHOSEN", chosen, "scaled gain with double spread", gap, checks, "REPLACES", result["replaces"], "seconds", round(time.time() - began))
    a.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"|".join([*map(str, s), n]): v for (s, n), v in days.items()}).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began),
        source={q.name: run.sha(q.read_bytes()) for q in map(Path, (__file__, ready.__file__, build.__file__, check.__file__, value.__file__, mp.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
