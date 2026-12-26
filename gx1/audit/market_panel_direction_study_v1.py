"""Does the gold recipe work on ten other markets, and does one model taught on all of them do better? No orders.

PLAN, fixed before any result was read. The user, 26 December 2026: go through the whole project and try what can
give a setup that is good enough to trade. The recipe found on gold: call only the surest tenth, enter on the first call
of a run, one position at a time, follow with a stop of two limits.
- Eleven OANDA markets, closed hourly bars, 50 indicators from each market's own prices. Only spreads were looked at.
- Horizons FOUR_HOURS (4 bars, 1.5 ATR) and ONE_DAY (23 bars, 3.6 ATR): which side of the close is touched first.
- OWN: trees per market. POOLED: the same trees on all markets at once. Both see every row as it is and turned
  upside down, and are the mean of five years and all years since 2010. Fits end before the forecast year for all markets.
- Surest tenth per market, limits from the year before. A market is traded in a year only when its median spread was at
  most 0.15 hourly ATR the year before. Buy at ask, leave at bid, and the reverse. Financing as in market_panel_v1.
- Four tests. A test PAYS when mean R over all markets is above zero with a 98.75 percent interval over four-week
  blocks shared by all markets, above zero in 2016-2021, 2022-2024 and 2025-2026H1, above zero without gold with a 95
  percent interval, and better than RANDOM entries of the same market, month, hour and side, 95 percent interval.
- Gold's years are reused. The other ten have not been used for this recipe. 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import chart_setup_study_v1 as charts
from gx1.audit import ride_the_move_study_v1 as riding
from gx1.features import market_panel_v1 as mp
from gx1.models import native_m5_selective_direction_v1 as v1
from gx1.scripts import run_selective_direction_v1 as run

HORIZONS = {"FOUR_HOURS": (4, 1.5, 2), "ONE_DAY": (23, 3.6, 4)}  # bars, limit in ATR, keep every nth training hour
MODELS, YEARS, TESTS, DEAR, TRAIL, WORKERS = ("OWN", "POOLED"), range(2015, 2027), 4, 0.15, 2.0, 6
SPANS = {"all": (2016, 2026), **run.PERIODS}
TREES = {"OWN": v1.HGB, "POOLED": dict(v1.HGB, max_iter=200, max_leaf_nodes=31, min_samples_leaf=2000)}
_S = {}


def fit_rows(d, horizon, start_ns, since):
    """Decided rows whose outcome closed a day or more before the forecast year starts."""
    bars, _, thin = HORIZONS[horizon]
    at = np.arange(len(d["years"]))
    first = int(np.searchsorted(d["now"], start_ns))
    return np.flatnonzero((at > mp.WARMUP) & (at < first - bars - 24) & (d["side"][horizon] != 0) & (d["years"] >= since) & (at % thin == 0))


def _fit(job):
    from sklearn.ensemble import HistGradientBoostingClassifier

    kind, horizon, year, length = job
    start = pd.Timestamp(year=year, month=1, day=1, tz="UTC").value
    out, since = {}, 2010 if length is None else year - length
    for group in ([list(_S["data"])] if kind == "POOLED" else [[m] for m in _S["data"]]):
        part = [(_S["data"][m], fit_rows(_S["data"][m], horizon, start, since)) for m in group]
        x = np.concatenate([d[k][r] for k in ("x", "z") for d, r in part])
        up = np.concatenate([d["side"][horizon][r] > 0 for d, r in part])
        trees = HistGradientBoostingClassifier(**TREES[kind]).fit(x, np.r_[up, ~up])
        for m in group:
            d = _S["data"][m]
            r = np.flatnonzero((d["years"] == year) & (np.arange(len(d["years"])) > mp.WARMUP))
            out[m] = r, (trees.predict_proba(d["x"][r])[:, 1] + 1 - trees.predict_proba(d["z"][r])[:, 1]) / 2
    return out


def runs(rows, call, gap):
    """First row of every run of calls the same way."""
    new = np.r_[True, (np.diff(rows) > gap) | (np.diff(call) != 0)] if len(rows) else np.zeros(0, bool)
    return rows[new], call[new]


def _trade(job):
    """Trades of one market: row, side, R after spread and financing, bars held, stop distance, random R, four-week block, year, spread R."""
    kind, horizon, market = job
    d, (bars, size, _) = _S["data"][market], HORIZONS[horizon]
    p, y, picked = d["p"][kind, horizon], d["years"], []
    for year in YEARS[1:]:
        before, here = p[(y == year - 1) & np.isfinite(p)], np.flatnonzero((y == year) & np.isfinite(p))
        if d["cost"][year - 1] <= DEAR:
            picked.append(here[v1.tier(p[here], v1.cutoffs(before)) >= 1])
    rows = np.concatenate(picked) if picked else np.zeros(0, int)
    rows, side = runs(rows, np.where(p[rows] > 0.5, 1, -1), bars)
    far, rng, free, out = TRAIL * size * d["atr"] * d["close"], np.random.default_rng([12, *map(ord, market)]), -1, []
    for i, s in zip(rows.tolist(), side.tolist()):
        if i <= free or not np.isfinite(d["spread"][i]):
            continue
        got = riding.ride(d["q"], i, s, far[i])
        if got is None:
            continue
        free = i + got[1]
        fee = float(mp.financing(market, s, y[i])[0]) * (d["now"][min(free, len(y) - 1)] - d["now"][i]) / (365 * 86400e9) * d["close"][i] / far[i]
        rest = [riding.ride(d["q"], k, s, far[k]) for k in rng.choice(d["pool"][d["cell"][i]], riding.DRAWS).tolist()]
        rest = [r[0] for r in rest if r is not None]
        out.append((i, s, got[0] - fee, got[1], far[i], np.mean(rest) - fee if rest else np.nan, d["block"][i], y[i], d["spread"][i] * d["close"][i] / far[i]))
    return np.array(out, float).reshape(-1, 9)


def judge(d, gold):
    page = {}
    for label, (a, b) in SPANS.items():
        t = d[(d[:, 7] >= a) & (d[:, 7] <= b)]
        page[label] = dict(count=len(t), mean_r=round(float(t[:, 2].mean()), 3), random_r=round(float(np.nanmean(t[:, 5])), 3))
    ok, rest = np.isfinite(d[:, 5]), d[~gold]
    page["all"].update(mean_r_9875=charts.interval(d[:, 2], d[:, 6], 0.05 / TESTS), over_random_95=charts.interval(d[ok, 2] - d[ok, 5], d[ok, 6], 0.05),
                       without_gold=round(float(rest[:, 2].mean()), 3), without_gold_95=charts.interval(rest[:, 2], rest[:, 6], 0.05),
                       won_percent=round(100 * float((d[:, 2] > 0).mean()), 1), buys_percent=round(100 * float((d[:, 1] > 0).mean()), 1),
                       buys_r=round(float(d[d[:, 1] > 0, 2].mean()), 3), sells_r=round(float(d[d[:, 1] < 0, 2].mean()), 3),
                       spread_r=round(float(d[:, 8].mean()), 3), median_hours=round(float(np.median(d[:, 3])), 1))
    page["pays"] = bool(page["all"]["mean_r_9875"][0] > 0 and all(page[s]["mean_r"] > 0 for s in SPANS) and page["all"]["without_gold_95"][0] > 0 and page["all"]["over_random_95"][0] > 0)
    return page


def hits(kind, horizon):
    """Share right among the surest tenth that touched a limit, per market, against what the same share of up calls gives by chance."""
    out = {}
    for m, d in _S["data"].items():
        p, y, side, right, luck = d["p"][kind, horizon], d["years"], d["side"][horizon], [], []
        for year in YEARS[1:]:
            here = np.flatnonzero((y == year) & np.isfinite(p) & (side != 0))
            r = here[v1.tier(p[here], v1.cutoffs(p[(y == year - 1) & np.isfinite(p)])) >= 1]
            up, base = p[r] > 0.5, (side[here] > 0).mean()
            right.append(up == (side[r] > 0)), luck.append(np.where(up, base, 1 - base))
        right, luck = np.concatenate(right), np.concatenate(luck)
        out[m] = dict(calls=len(right), hit_percent=round(100 * float(right.mean()), 1), over_chance=round(100 * float((right - luck).mean()), 1))
    return out


def prepare(market):
    bars, digest = mp.load(market)
    x, years, now = mp.features(bars), bars.time.dt.year.to_numpy(), mp.clock(bars) + mp.HOUR_NS
    spread, atr = mp.spreads(bars), mp.atr(bars)
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + bars.time.dt.hour.to_numpy()))[0]
    order = np.argsort(cell, kind="stable")
    share = spread / atr
    return dict(x=x.to_numpy(), z=mp.turned(x).to_numpy(), years=years, now=now, atr=atr, close=bars.close.to_numpy(float), spread=spread, digest=digest, cell=cell,
                pool=np.split(order, np.flatnonzero(np.diff(cell[order])) + 1), block=((now // 10**9 // 86400 + 3) // 7) // 4, q={k: bars[k].to_numpy(float) for k in mp.QUOTES},
                cost={y: float(np.nanmedian(share[years == y])) if np.isfinite(share[years == y]).mean() > 0.9 else np.inf for y in range(2010, 2027)},
                side={h: mp.first_reach(bars, v[0], v[1])[0] for h, v in HORIZONS.items()}, p={})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, fork = time.time(), multiprocessing.get_context("fork")
    with fork.Pool(WORKERS) as pool:
        _S["data"] = dict(zip(mp.MARKETS, pool.map(prepare, mp.MARKETS, chunksize=1)))
    print("prepared", round(time.time() - began), "columns", _S["data"]["XAU_USD"]["x"].shape[1], flush=True)
    jobs = [(k, h, y, w) for w in (None, 5) for k in ("POOLED", "OWN") for h in HORIZONS for y in reversed(YEARS)]
    with fork.Pool(WORKERS) as pool:
        for (kind, horizon, _, _), got in zip(jobs, pool.imap(_fit, jobs, chunksize=1)):
            for m, (r, p) in got.items():
                store = _S["data"][m]["p"].setdefault((kind, horizon), np.zeros(len(_S["data"][m]["years"])))
                store[r] += p / 2
    for d in _S["data"].values():
        for p in d["p"].values():
            p[p == 0] = np.nan
    print("trained", round(time.time() - began), flush=True)
    jobs = [(k, h, m) for k in MODELS for h in HORIZONS for m in mp.MARKETS]
    with fork.Pool(WORKERS) as pool:
        trades = dict(zip(jobs, pool.map(_trade, jobs, chunksize=1)))
    result = {}
    for kind in MODELS:
        for horizon in HORIZONS:
            parts = [trades[kind, horizon, m] for m in mp.MARKETS]
            page = judge(np.concatenate(parts), np.repeat([m == "XAU_USD" for m in mp.MARKETS], [len(t) for t in parts]))
            page["markets"] = {m: [len(t), round(float(t[:, 2].mean()), 3)] for m, t in zip(mp.MARKETS, parts) if len(t)}
            page["hits"] = hits(kind, horizon)
            result[f"{kind}|{horizon}"] = page
            print(kind, horizon, "pays", page["pays"], page["all"], {s: page[s]["mean_r"] for s in SPANS if s != "all"}, "\n  trades", page["markets"], "\n  hits", {m: (v["hit_percent"], v["over_chance"]) for m, v in page["hits"].items()}, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "TRADES.npz", **{"|".join(k): v for k, v in trades.items()})
    np.savez(a.out / "FORECASTS.npz", **{f"{k}|{h}|{m}": d["p"][k, h].astype("float32") for m, d in _S["data"].items() for k, h in d["p"]})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, result=result, seconds=round(time.time() - began), panel={m: d["digest"] for m, d in _S["data"].items()},
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, mp.__file__, riding.__file__, charts.__file__, v1.__file__))}), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
