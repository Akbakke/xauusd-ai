"""The chosen eleven-market bot on three years nobody has looked at, without market drift, and on an account. No orders.

PLAN, fixed before any result was read. panel_value_study_v1 chose TOGETHER, 12 hours, K 3 on 2016-2021 and it passed on
2022-2026H1. Nothing is changed here.
- FRESH YEARS: 2013, 2014 and 2015, the only other years with real bid and ask in every market. The same trees, taught
  only on bars before each year. They have three to five years to learn from, and spreads were wider.
  CONFIRMED when the result of the three years together is above zero and above 95 percent of the moved copies.
- DRIFT: the daily result is regressed on the daily moves of the eleven markets, weights fitted over each period. What is
  left, with a 95 percent interval over four-week blocks, is not explained by having been long in rising markets.
- ACCOUNT: positions scaled so that the year before gave 10 percent yearly volatility, 2017-2026H1. Yearly percent, worst
  fall, worst month, share of months above zero, and the margin needed with the European limits of 1:30 for the two
  currencies, 1:20 for gold and the S&P 500, 1:10 for other metals and oil and 1:5 for the note. Description.
- Sunday evening is counted with Monday. The value study left it out by mistake.
- No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import run_selective_direction_v1 as run

INPUTS, HOURS, MARGIN = "TOGETHER", 12, 3
FRESH, GOAL = (2013, 2014, 2015), 0.10
LEVERAGE = {"EUR_USD": 30, "USD_JPY": 30, "XAU_USD": 20, "SPX500_USD": 20, "USB10Y_USD": 5}


def bot(d, expected, first, last, spread_times=1.0):
    """Side after each bar and result per bar for the frozen rule."""
    move, spread = expected * d["atr"] * np.sqrt(HOURS), np.nan_to_num(d["spread"], nan=np.inf)
    side = value.positions(np.nan_to_num(move), {s: MARGIN * spread + d["fee"][s] * HOURS / value.YEAR_HOURS for s in (1, -1)}, d["open_"])
    side[(d["years"] < first) | (d["years"] > last)] = 0
    return side, value.gain(d, side, spread_times)


def by_day(parts, data):
    """Sum over markets per trading day. The day ends at 17 UTC and the weekend belongs to Monday."""
    out = []
    for m, g in parts.items():
        day = (pd.to_datetime(data[m]["now"], utc=True) + pd.Timedelta("7h")).floor("D")
        day = day + pd.to_timedelta(np.array([0, 0, 0, 0, 0, 2, 1])[day.dayofweek], unit="D")
        out.append(pd.Series(g).groupby(day).sum().rename(m))
    return pd.concat(out, axis=1).fillna(0)


def within(d, a, b):
    return d[(d.index.year >= a) & (d.index.year <= b)]


def drift(day, moves, a, b):
    """Yearly result that the markets' own moves do not explain."""
    y, x = within(day, a, b), within(moves, a, b).reindex(within(day, a, b).index).fillna(0).to_numpy()
    full = np.c_[np.ones(len(x)), x]
    w = np.linalg.lstsq(full, y.to_numpy(), rcond=None)[0]
    left = y - x @ w[1:]
    return dict(result=round(float(y.mean() * 260), 2), without_drift=round(float(left.mean() * 260), 2), without_drift_95=value.interval(left.to_numpy()))


def account(day, sizes):
    """Percent of the account per day, and margin share. The scale of a year comes from the year before."""
    scale = pd.Series({y: GOAL / (within(day, y - 1, y - 1).std() * np.sqrt(260)) for y in range(2017, 2027)})
    r = day[day.index.year >= 2017] * scale.reindex(day.index.year[day.index.year >= 2017]).to_numpy()
    total, month = np.r_[1, (1 + r).cumprod()], (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    margin = sizes[sizes.index.year >= 2017] * scale.reindex(sizes.index.year[sizes.index.year >= 2017]).to_numpy()
    return r, dict(yearly_percent=round(100 * 260 * float(r.mean()), 1), volatility_percent=round(100 * float(r.std() * np.sqrt(260)), 1), worst_fall_percent=round(100 * float((1 - total / np.maximum.accumulate(total)).max()), 1),
                   worst_month_percent=round(100 * float(month.min()), 1), months_above_zero_percent=round(100 * float((month > 0).mean())),
                   by_year={int(y): round(100 * float(v), 1) for y, v in ((1 + r).groupby(r.index.year).prod() - 1).items()},
                   margin_percent=dict(typical=round(100 * float(margin.median())), high_95=round(100 * float(margin.quantile(0.95))), highest=round(100 * float(margin.max()))), scale={int(k): round(float(v), 5) for k, v in scale.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of PANEL_VALUE_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, fork = time.time(), multiprocessing.get_context("fork")
    with fork.Pool(value.WORKERS) as pool:
        data = dict(zip(mp.MARKETS, pool.map(value.prepare, mp.MARKETS, chunksize=1)))
    extra = value.together(data)
    for m, d in data.items():
        d["x"] = np.concatenate([d["x"], extra[m]], 1)
    value._S.update(data=data, columns=data["XAU_USD"]["columns"])
    jobs = [(INPUTS, HOURS, y, w) for y in FRESH for w in value.WINDOWS]
    fresh = {m: np.zeros(len(d["years"])) for m, d in data.items()}
    with fork.Pool(value.WORKERS) as pool:
        for got in pool.imap(value._fit, jobs, chunksize=1):
            for m, (r, p) in got.items():
                fresh[m][r] += p / len(value.WINDOWS)
    print("trained", round(time.time() - began), flush=True)
    old = {m: bot(d, fresh[m], FRESH[0], FRESH[-1]) for m, d in data.items()}
    days = by_day({m: g for m, (_, g) in old.items()}, data)
    copies = value.moved({m: s for m, (s, _) in old.items()}, data, (FRESH[0], FRESH[-1]))
    base = sum(float(g.sum()) for _, g in old.values())
    total = within(days, *FRESH[::2]).sum(axis=1)
    result = dict(fresh=dict(all=value.stats(total, FRESH[::2]), yearly_95=value.interval(total.to_numpy()), beats_moved_percent=round(100 * float((base > copies).mean()), 1),
                             by_year={int(y): round(float(v), 1) for y, v in total.groupby(total.index.year).sum().items()},
                             changes={m: int((np.diff(np.r_[0, s]) != 0).sum()) for m, (s, _) in old.items()}, markets={m: round(float(g.sum()), 1) for m, (_, g) in old.items()}))
    result["fresh"]["confirmed"] = bool(base > 0 and result["fresh"]["beats_moved_percent"] >= 95)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        late = {m: bot(d, z[f"{INPUTS}|{HOURS}|{m}"].astype(float), 2016, 2026) for m, d in data.items()}
    day = by_day({m: g for m, (_, g) in late.items()}, data)
    moves = by_day({m: np.r_[np.log(d["open"][1:] / d["open"][:-1]), 0] / np.sqrt(np.nanmean(np.square(d["atr"] * np.sqrt(23)))) for m, d in data.items()}, data)
    book = within(day, 2016, 2026).sum(axis=1)
    result["drift"] = {"2013-2015": drift(total, moves, 2013, 2015), "2016-2021": drift(book, moves, 2016, 2021), "2022-2026H1": drift(book, moves, 2022, 2026)}
    parts = []
    for m, (s, _) in late.items():
        d = data[m]
        new = np.r_[s[0] != 0, s[1:] != s[:-1]]
        size = np.abs(s) * pd.Series(np.where(new, 1 / (d["atr"] * np.sqrt(23)), np.nan)).ffill().fillna(0).to_numpy() / LEVERAGE.get(m, 10)
        parts.append(pd.Series(size, pd.to_datetime(d["now"], utc=True)))
    margin = pd.concat(parts, axis=1).ffill(limit=4).fillna(0).sum(axis=1)
    r, result["account"] = account(book, margin)
    dear = by_day({m: bot(d, np.load(a.forecasts / "FORECASTS.npz")[f"{INPUTS}|{HOURS}|{m}"].astype(float), 2016, 2026, 1.5)[1] for m, d in data.items()}, data).sum(axis=1)
    result["account_half_more_spread"] = account(within(dear, 2016, 2026), margin)[1]
    for k, v in result.items():
        for n, w in v.items():
            print(k, n, w, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"risk_units": pd.concat([total, book]), "account": r}).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), forecasts=run.sha((a.forecasts / "FORECASTS.npz").read_bytes()),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, value.__file__, mp.__file__))}), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
