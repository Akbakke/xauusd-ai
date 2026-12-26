"""Teach one model on eleven markets how far price will go, and trade only when that beats the cost. No orders.

PLAN, fixed before any result was read. market_panel_direction_study_v1 found real direction in all eleven markets, but
the sure calls were worth about as much as the spread. A call can be sure and still too small.
- Same hourly bars, 50 indicators, trees taught on all markets at once and on each moment turned upside down.
- The model is taught the size: the log move over the next 12, 23, 69 or 115 hours in units of ATR times the square root
  of the hours, cut at 4. Every fourth hour is used. Fits end one horizon and a day before the forecast year.
- Two input sets. ALONE is the market itself. TOGETHER adds six fields: how far the other ten markets say this one
  should have moved over 4, 23 and 115 hours (ridge weights from the 1,500 hours before), and the gap to what it did.
- The bot looks once an hour at each market. It opens when the expected move is more than K spreads plus financing for
  the horizon, K 1, 2 or 3, and closes when the expected move turns against it. It fills at the next bar's opening bid or
  ask, and does not open 16-19 New York time. Each position is sized to the same daily risk. Results are in risk units.
- 24 settings. The one with the best yearly gain over its own variation (Sharpe) in 2016-2021 is CHOSEN and nothing
  else counts. It PASSES when in 2022-2026H1 its mean is above zero with a 95 percent interval over four-week blocks,
  above zero in 2022-2024 and in 2025-2026H1, above zero without gold and with half more spread, and above 95 percent of
  copies where the same positions are moved in time by 4 to 100 weeks.
- 2022-2026H1 has been seen in earlier studies, so a pass is a candidate and not a proof. No TEST.
"""

import argparse
import itertools
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.features import market_panel_v1 as mp
from gx1.models import native_m5_selective_direction_v1 as v1
from gx1.scripts import run_selective_direction_v1 as run

HOURS, INPUTS, MARGINS, WINDOWS = (12, 23, 69, 115), ("ALONE", "TOGETHER"), (1, 2, 3), (None, 5)
YEARS, THIN, CUT, MEMORY, RIDGE, WORKERS, YEAR_HOURS = range(2016, 2027), 4, 4.0, 1500, 0.1, 6, 6000
TREES = dict(max_iter=200, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=10, random_state=7)
PICK, CHECK = (2016, 2021), (2022, 2026)
_S = {}


def implied(moves):
    """What each column should have done given the others, with weights from the MEMORY rows before. Rows are common hours."""
    x, n = np.nan_to_num(moves), moves.shape[1]
    xx = np.cumsum((x[:, :, None] * x[:, None, :]).reshape(len(x), -1), 0)
    past = np.zeros_like(xx)
    past[1:] = xx[:-1]
    past[MEMORY + 1:] -= xx[:-MEMORY - 1]
    past = past.reshape(-1, n, n) / MEMORY
    weights = np.zeros((len(x), n, n), "float32")
    for j in range(n):
        o = [k for k in range(n) if k != j]
        left = past[:, o][:, :, o] + RIDGE * np.eye(n - 1)
        weights[:, j, o] = np.linalg.solve(left, past[:, o, j][..., None])[..., 0]
    weights[:MEMORY] = np.nan
    return weights


def together(data):
    """Six fields per market and bar: implied move by the others and own gap to it, over 4, 23 and 115 common hours."""
    hours = np.unique(np.concatenate([d["now"] for d in data.values()]))
    level = np.stack([pd.Series(np.log(d["close"]), d["now"]).reindex(hours).ffill(limit=80).to_numpy() for d in data.values()], 1)
    step = pd.DataFrame(level).diff()
    unit = np.sqrt((step**2).rolling(500, min_periods=250).mean().shift())
    scaled = (step / unit.replace(0, np.nan)).clip(-10, 10)
    weights, out = implied(scaled.to_numpy()), {m: [] for m in data}
    for n in (4, 23, 115):
        total = scaled.rolling(n, min_periods=n // 2).sum().to_numpy() / np.sqrt(n)
        guess = np.einsum("tjk,tk->tj", weights, np.nan_to_num(total))
        for j, m in enumerate(data):
            at = np.searchsorted(hours, data[m]["now"])
            out[m] += [guess[at, j], (total - guess)[at, j]]
    return {m: np.stack(v, 1).astype("float32") for m, v in out.items()}


def target(d, hours):
    c, unit = np.log(d["close"]), d["atr"] * np.sqrt(hours)
    y = np.full(len(c), np.nan)
    y[:-hours] = (c[hours:] - c[:-hours]) / unit[:-hours]
    return np.clip(y, -CUT, CUT)


def fit_rows(d, hours, year):
    at, first = np.arange(len(d["years"])), int(np.searchsorted(d["now"], pd.Timestamp(year=year, month=1, day=1, tz="UTC").value))
    return np.flatnonzero((at > mp.WARMUP) & (at < first - hours - 24) & (at % THIN == 0))


def _fit(job):
    from sklearn.ensemble import HistGradientBoostingRegressor

    inputs, hours, year, length = job
    xs, ys, out = [], [], {}
    for d in _S["data"].values():
        r = fit_rows(d, hours, year)
        r = r[d["years"][r] >= (2010 if length is None else year - length)]
        xs.append(d["x"][r]), ys.append(target(d, hours)[r])
    keep, y = 50 if inputs == "ALONE" else None, np.concatenate(ys)
    x = np.concatenate(xs)
    z = turned(x)
    trees = HistGradientBoostingRegressor(**TREES).fit(np.concatenate([x, z])[:, :keep], np.r_[y, -y])
    for m, d in _S["data"].items():
        r = np.flatnonzero(d["years"] == year)
        out[m] = r, (trees.predict(d["x"][r][:, :keep]) - trees.predict(turned(d["x"][r])[:, :keep])) / 2
    return out


def turned(x):
    return np.concatenate([mp.turned(pd.DataFrame(x[:, :50], columns=_S["columns"])).to_numpy(), -x[:, 50:]], 1)


def positions(expected, price, open_):
    """-1, 0 or 1 held after each bar. Opens when the expected move beats the price of trading, closes when it turns."""
    want = np.where(expected > price[1], 1, np.where(-expected > price[-1], -1, 0)) * open_
    out, held = np.zeros(len(expected), np.int8), 0
    for i, (w, e) in enumerate(zip(want.tolist(), expected.tolist())):
        if held and held * e < 0:
            held = 0
        if w:
            held = w
        out[i] = held
    return out


def gain(d, side, spread_times=1.0):
    """Result per bar in daily risk units after half a spread per change and financing. Decided at close, filled at next opening."""
    new = np.r_[side[0] != 0, side[1:] != side[:-1]]
    size = pd.Series(np.where(new, 1 / (d["atr"] * np.sqrt(23)), np.nan)).ffill().fillna(0).to_numpy()
    held = np.r_[0, (side * size)[:-1]]  # held from the opening of this bar
    o, half = d["open"], np.nan_to_num(d["half_open"], nan=np.nanmedian(d["half_open"]))
    move = np.r_[np.log(o[1:] / o[:-1]), 0]
    days = np.r_[np.diff(d["now"]), mp.HOUR_NS] / 86400e9
    fee = np.where(held > 0, d["fee"][1], d["fee"][-1]) * np.abs(held) * days / 365
    return held * move - np.abs(np.diff(np.r_[0, held])) * half * spread_times - fee


def _bot(job):
    inputs, hours, k, market = job
    d = _S["data"][market]
    expected = d["p"][inputs, hours] * d["atr"] * np.sqrt(hours)
    spread = np.nan_to_num(d["spread"], nan=np.inf)
    price = {s: k * spread + d["fee"][s] * hours / YEAR_HOURS for s in (1, -1)}
    side = positions(np.nan_to_num(expected), price, d["open_"])
    side[d["years"] < YEARS[0]] = 0
    return side, gain(d, side), gain(d, side, 1.5)


def stats(day, span):
    x = day[(day.index.year >= span[0]) & (day.index.year <= span[1])]
    total = np.r_[0, x.cumsum()]
    return dict(yearly=round(float(x.mean() * 260), 2), sharpe=round(float(x.mean() / max(x.std(), 1e-12) * np.sqrt(260)), 2), worst_fall=round(float((np.maximum.accumulate(total) - total).max()), 1))


def by_day(gains, data):
    """Sum over markets per weekday."""
    parts = [pd.Series(g).groupby(pd.to_datetime(data[m]["now"], utc=True).floor("D")).sum() for m, g in gains.items()]
    day = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    return day[day.index.dayofweek < 5]


def interval(day):
    block = np.arange(len(day)) // 20
    total, count = np.bincount(block, day), np.bincount(block)
    draw = np.random.default_rng(14).integers(0, len(count), (10000, len(count)))
    return [round(260 * float(v), 2) for v in np.percentile(total[draw].sum(1) / count[draw].sum(1), [2.5, 97.5])]


def moved(sides, data, span, draws=300):
    """Yearly result when the same positions are placed 4 to 100 weeks away inside the period."""
    rng, out = np.random.default_rng(15), []
    for weeks in rng.uniform(4, 100, draws):
        total = 0.0
        for m, side in sides.items():
            on = (data[m]["years"] >= span[0]) & (data[m]["years"] <= span[1])
            s = np.zeros_like(side)
            s[on] = np.roll(side[on], int(weeks * 115))
            total += gain(data[m], s)[on].sum()
        out.append(total)
    return np.array(out)


def prepare(market):
    bars, digest = mp.load(market)
    x, years, now = mp.features(bars), bars.time.dt.year.to_numpy(), mp.clock(bars) + mp.HOUR_NS
    ny = pd.to_datetime(now, utc=True).tz_convert("America/New_York").hour
    opening = (bars.ask_open - bars.bid_open).to_numpy(float) / bars.open.to_numpy(float) / 2
    return dict(x=x.to_numpy(), columns=list(x.columns), years=years, now=now, atr=mp.atr(bars), close=bars.close.to_numpy(float), open=bars.open.to_numpy(float), spread=mp.spreads(bars),
                half_open=np.where(opening > 0, opening, np.nan), open_=((ny < 16) | (ny > 18)).astype(int), fee={s: mp.financing(market, s, years) for s in (1, -1)}, digest=digest, p={})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, fork = time.time(), multiprocessing.get_context("fork")
    with fork.Pool(WORKERS) as pool:
        data = dict(zip(mp.MARKETS, pool.map(prepare, mp.MARKETS, chunksize=1)))
    extra = together(data)
    for m, d in data.items():
        d["x"] = np.concatenate([d["x"], extra[m]], 1)
    _S.update(data=data, columns=data["XAU_USD"]["columns"])
    print("prepared", round(time.time() - began), flush=True)
    jobs = list(itertools.product(INPUTS, HOURS, reversed(YEARS), WINDOWS))
    with fork.Pool(WORKERS) as pool:
        for (inputs, hours, _, _), got in zip(jobs, pool.imap(_fit, jobs, chunksize=1)):
            for m, (r, p) in got.items():
                data[m]["p"].setdefault((inputs, hours), np.zeros(len(data[m]["years"])))[r] += p / len(WINDOWS)
    print("trained", round(time.time() - began), flush=True)
    settings, result = list(itertools.product(INPUTS, HOURS, MARGINS)), {}
    with fork.Pool(WORKERS) as pool:
        bots = dict(zip([(*s, m) for s in settings for m in mp.MARKETS], pool.map(_bot, [(*s, m) for s in settings for m in mp.MARKETS], chunksize=4)))
    days = {s: by_day({m: bots[(*s, m)][1] for m in mp.MARKETS}, data) for s in settings}
    for s in settings:
        trades = sum(int((np.diff(np.r_[0, bots[(*s, m)][0]]) != 0).sum()) for m in mp.MARKETS)
        result["|".join(map(str, s))] = dict(pick=stats(days[s], PICK), changes=trades)
        print(s, "2016-2021", result["|".join(map(str, s))], flush=True)
    chosen = max(settings, key=lambda s: stats(days[s], PICK)["sharpe"])
    side, day = {m: bots[(*chosen, m)][0] for m in mp.MARKETS}, days[chosen]
    late = day[(day.index.year >= CHECK[0]) & (day.index.year <= CHECK[1])]
    on = {m: (d["years"] >= CHECK[0]) & (d["years"] <= CHECK[1]) for m, d in data.items()}
    base, copies = sum(bots[(*chosen, m)][1][on[m]].sum() for m in mp.MARKETS), moved(side, data, CHECK)
    check = dict(all=stats(day, CHECK), yearly_95=interval(late), early=stats(day, (2022, 2024)), newest=stats(day, (2025, 2026)),
                 without_gold=stats(by_day({m: bots[(*chosen, m)][1] for m in mp.MARKETS if m != "XAU_USD"}, data), CHECK),
                 dearer=stats(by_day({m: bots[(*chosen, m)][2] for m in mp.MARKETS}, data), CHECK), beats_moved_percent=round(100 * float((base > copies).mean()), 1), moved_yearly=round(float(copies.mean() / len(late) * 260), 2),
                 by_year={int(y): round(float(v), 1) for y, v in day[day.index.year >= 2016].groupby(day[day.index.year >= 2016].index.year).sum().items()},
                 markets={m: [int((np.diff(np.r_[0, side[m][on[m]]]) != 0).sum()), round(float(bots[(*chosen, m)][1][on[m]].sum() / len(late) * 260), 2), round(100 * float((side[m][on[m]] != 0).mean()), 1), round(float(side[m][on[m]].mean()), 2)] for m in mp.MARKETS})
    passes = bool(check["yearly_95"][0] > 0 and check["early"]["yearly"] > 0 and check["newest"]["yearly"] > 0 and check["without_gold"]["yearly"] > 0 and check["dearer"]["yearly"] > 0 and check["beats_moved_percent"] >= 95)
    print("CHOSEN", chosen, "PASSES", passes)
    for k, v in check.items():
        print("  ", k, v, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **{f"{i}|{h}|{m}": d["p"][i, h].astype("float32") for m, d in data.items() for i, h in d["p"]})
    pd.DataFrame({"|".join(map(str, s)): v for s, v in days.items()}).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, settings=result, chosen=list(chosen), check=check, passes=passes, seconds=round(time.time() - began), panel={m: d["digest"] for m, d in data.items()},
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, mp.__file__, v1.__file__))}), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
