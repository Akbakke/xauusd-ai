"""The judge of the joined network. The demands below were locked before any real answer was learned.

    python -m gx1.audit.joined_network_report_v1 --walk GX1_RUNS/JOINED_WALK --out NEW_FOLDER

A call is made on the surest 10 percent of the bars: the size of the forecast is beyond nine of ten forecasts in the three months before
the year. The three seeds are averaged first. A move is close[t+H] - open[t+1] the called way, in H1 ATR. The rise of gold is taken out:
the mean move in dollars of all bars in the same quarter. What is left is compared with the spread, half at the open and half at the close.

Demands, for 1 hour and 4 hours each, with whole trading weeks drawn and 97.5 percent intervals because there are two horizons:
DIRECTION  the move without the rise is above zero in 2016-2021, 2022-2024 and 2025-June 2026, and surely so over all years and since 2022
BETTER     it is surely larger than that of TREES and of TREES_PLAIN over all years, and not smaller than either since 2022
PAYS       what is left after the spread is above zero in all three periods, and surely so since 2022. Without financing and slippage
PASSED is all three on the same horizon. LEAD is DIRECTION and BETTER, is written down and opens nothing. Anything else is FAILED: not shown
to be better. The better of the two horizons counts, and the network is laid aside without new settings only when both are FAILED.

Two more questions are answered yes or no beside the verdict. They do not decide:
READS_ORDER  the forecasts surely agree less with the moves when the closed steps are put in opposite order, the present staying in place.
             Measured as correlation over every fourth bar of all years, called or not
ADDS         the mean of the forecasts of network and TREES, with its own limit for the surest 10 percent, surely moves further than TREES
             alone over all years, and not less since 2022

TREES        LightGBM on today's 61 fields with the same answer, years, limits and mirror. It learns from at most 150,000 bars, evenly in time
TREES_PLAIN  the trees that moved furthest at four hours on 29 December, used on both horizons: without the mirror, moves cut at three ATR, two thirds of the fields per tree,
             60,000 bars since April 2010. Renewed once a year like the others. The network must beat these as well
TREES_NOW    TREES on the network's own newest picture: does reading the steps add anything to seeing the present?
JOINED+TREES the mean of the two, each in its own spread
All years have been used many times. PASSED would open one check on prices from 2027, not trading. Prices from 1 July 2026 are not read.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from gx1.audit import joined_network_v1 as net
from gx1.features import joined_bars_v1 as joined
from gx1.gbdt import data, evaluate, pipeline
from gx1.gbdt.config import Config, variant
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.setups import close_model

JUDGED = {"1h": 2, "4h": 3}  # place among the horizons of the network
PERIODS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
SPANS = {"all": (2016, 2026), "since 2022": (2022, 2026), **PERIODS}
SURE, PERCENT, YEARS = 0.10, 97.5, (2016, 2026)
TODAY = variant(Config(), "LIKE_TODAY")
TREES = dict(TODAY.lightgbm, objective="regression", n_estimators=250, n_jobs=1, deterministic=True, verbose=-1)  # the rounds of the measurement of 29 December
GROWN = {"TREES": "F61", "TREES_PLAIN": "F61", "TREES_NOW": "NOW"}  # what they see
PLAIN = dict(first=20000, most_rows=60000, colsample_bytree=0.66, cut=3.0)
_SHARED = {}


def one_tree(job):
    """Forecasts for the limit months and the year."""
    name, fold, h, seed = job
    import lightgbm

    x, z, score = _SHARED[GROWN[name]], _SHARED[GROWN[name] + "_TURNED"], np.r_[fold.before, fold.test]
    if name == "TREES_PLAIN":
        y, rows = _SHARED["size"][:, h].clip(-PLAIN["cut"], PLAIN["cut"]), np.arange(PLAIN["first"] + seed, fold.fit[-1] + 1)
        rows = rows[np.isfinite(y[rows])]
        rows = rows[:: max(TODAY.every, -(-len(rows) // PLAIN["most_rows"]))]
        how = dict(TREES, colsample_bytree=PLAIN["colsample_bytree"])
        return lightgbm.LGBMRegressor(**how, random_state=seed).fit(x[rows], y[rows] - y[rows].mean()).booster_.predict(x[score], num_threads=1).astype(np.float32)
    y = _SHARED["y"][:, h].astype(float)
    rows = fold.fit[np.isfinite(y[fold.fit])]
    rows = rows[seed % 3 :: max(TODAY.every, -(-len(rows) // TODAY.most_rows))]
    m = lightgbm.LGBMRegressor(**TREES, random_state=seed).fit(np.concatenate([x[rows], z[rows]]), np.r_[y[rows], -y[rows]]).booster_
    return ((m.predict(x[score], num_threads=1) - m.predict(z[score], num_threads=1)) / 2).astype(np.float32)


def called(before, now):
    """+1, -1 or 0 when the forecast is not among the surest."""
    return evaluate.calls(now.astype(float) + 0.5, np.quantile(np.abs(before.astype(float)), 1 - SURE))


def ranking(p, up):
    """Chance that a bar that rose had a higher forecast than one that fell. Equal forecasts share their place."""
    a = up.sum()
    return float((rankdata(p)[up].sum() - a * (a + 1) / 2) / (a * (len(up) - a)))


def without_rise(move, quarter):
    """Moves minus the mean move of all known bars of the same quarter. In dollars, since a steady rise is more ATR on calm days than on wild ones."""
    return move - pd.Series(move).groupby(quarter).transform("mean").to_numpy()


def trading_week(time):
    """A new number every Sunday 17:00 in New York, when the market is closed."""
    days = (time.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta("7h")).dt.floor("D")
    return ((days - pd.Timestamp("2010-01-04")).dt.days // 7).to_numpy()


def page(call, p, t):
    """One forecaster on one horizon, in every span of years. `t` has size, net, cost, week, year and night of each bar, all known."""
    out = {}
    size, clean, cost, week, year, night = (t[k].to_numpy() for k in ("size", "net", "cost", "week", "year", "night"))
    for name, (a, b) in SPANS.items():
        inside = (year >= a) & (year <= b)
        on = inside & (call != 0)
        if not on.any():
            out[name] = dict(calls=0)
            continue
        c, w, moved = call[on], week[on], inside & (size != 0)
        move, hit = c * clean[on], c * size[on] > 0
        left, risen = move - cost[on], (size[inside] > 0).mean()
        mean = lambda v: round(float(v.mean()), 4) if len(v) else None  # noqa: E731
        out[name] = dict(calls=int(on.sum()), called=round(float(on.sum() / inside.sum()), 4), ups=mean(c > 0), risen=mean(size[inside] > 0), right=mean(hit), luck=mean(np.where(c > 0, risen, (size[inside] < 0).mean())),
                         move=mean(move), move_ci=evaluate.interval(move, w, percent=PERCENT), move_with_rise=mean(c * size[on]), buys=mean(move[c > 0]), sells=mean(move[c < 0]), spread=mean(cost[on]),
                         left=mean(left), left_ci=evaluate.interval(left, w, percent=PERCENT), over_night=mean(night[on]),
                         ranking=round(ranking(p[moved], size[moved] > 0), 4), correlation=round(net.correlation(p[inside], clean[inside].clip(-6, 6)), 4))
    return out


def against(one, two, t):
    """Mean move of the calls of `one` minus those of `two`, whole weeks drawn together. In H1 ATR."""
    out, clean, week, year = {}, t["net"].to_numpy(), t["week"].to_numpy(), t["year"].to_numpy()
    for name, (a, b) in SPANS.items():
        inside = (year >= a) & (year <= b)
        rows = [np.flatnonzero(inside & (c != 0)) for c in (one, two)]
        if min(map(len, rows)) == 0:
            out[name] = None
            continue
        _, within = np.unique(week[inside], return_inverse=True)  # only the weeks of this span are drawn
        place = np.full(len(year), -1)
        place[inside] = np.arange(inside.sum())
        g = evaluate.gap(*[((c * clean)[r], place[r]) for c, r in zip((one, two), rows)], within, PERCENT)
        out[name] = {k: round(v / 100, 4) for k, v in g.items()}
    return out


def fall(whole, spoiled, size, week, draws=4000, seed=13):
    """How much the correlation with the moves falls when the input is spoiled, whole weeks drawn."""
    _, k = np.unique(week, return_inverse=True)
    p, q, y = (v.astype(float) - v.mean() for v in (whole, spoiled, size))
    sums = np.stack([np.bincount(k, v) for v in (np.ones(len(p)), p, q, y, p * p, q * q, y * y, p * y, q * y)], 1)
    pick = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))

    def gap(s):
        n, p, q, y, pp, qq, yy, py, qy = np.moveaxis(s, -1, 0)
        agree = lambda a, aa, ay: (ay / n - a * y / n**2) / np.sqrt((aa / n - (a / n) ** 2) * (yy / n - (y / n) ** 2))  # noqa: E731
        return agree(p, pp, py) - agree(q, qq, qy)

    low, high = np.percentile(gap(sums[pick].sum(1)), [50 - PERCENT / 2, 50 + PERCENT / 2])
    return dict(correlation=round(net.correlation(spoiled, size), 4), falls_by=round(float(gap(sums.sum(0))), 4), low=round(float(low), 4), high=round(float(high), 4), like_the_whole=round(float(np.corrcoef(p, q)[0, 1]), 3))


def surely_more(gap):
    return bool(all(gap.values()) and gap["all"]["low"] > 0 and gap["since 2022"]["points"] >= 0)


def verdict(p, versus, order):
    parts, beside = [p[k] for k in PERIODS], dict(READS_ORDER=bool(order["low"] > 0), ADDS=surely_more(versus["JOINED+TREES minus TREES"]))
    if not all(q["calls"] for q in parts):
        return dict(DIRECTION=False, BETTER=False, PAYS=False, **beside, verdict="FAILED")
    direction = all(q["move"] > 0 for q in parts) and p["all"]["move_ci"][0] > 0 and p["since 2022"]["move_ci"][0] > 0
    better = surely_more(versus["TREES"]) and surely_more(versus["TREES_PLAIN"])
    pays = all(q["left"] > 0 for q in parts) and p["since 2022"]["left_ci"][0] > 0
    return dict(DIRECTION=bool(direction), BETTER=bool(better), PAYS=bool(pays), **beside,
                verdict="PASSED" if direction and better and pays else "LEAD" if direction and better else "FAILED")


def forecasts(root, folds):
    """The saved forecasts of every year and seed, all made by the code that is here now with the locked choice."""
    found = sorted(p.parent for p in root.parent.glob(f"{root.name}_*/RUN.json"))
    notes = [json.loads((f / "RUN.json").read_text()) for f in found]
    model.need(notes and all(n["source"] == net.source() and tuple(n["chosen"]) == net.CHOSEN for n in notes), "TAUGHT_WITH_OTHER_CODE")
    parts = {}
    for f in folds:
        for seed in net.SEEDS:
            path = [d / f"FOLD_{f.name}_{seed}.npz" for d in found if (d / f"FOLD_{f.name}_{seed}.npz").exists()]
            model.need(len(path) == 1, f"ONE_FORECAST_{f.name}_{seed}")
            parts[f.name, seed] = z = dict(np.load(path[0]))
            model.need(np.array_equal(z["before"], f.before) and np.array_equal(z["test"], f.test) and np.array_equal(z["some"], f.test[::4]), "SAME_ROWS")
    return found, parts


def judge(root, out, workers):
    began = time.time()
    bars = joined.without_weekends(data.load("2026-07-01", "2010-01-01"))
    atr, (x, shapes, charts) = data.atr(bars), joined.pictures(bars)
    folds = list(net.folds(bars, joined.first_ready(x, charts, net.LENGTH), f"{YEARS[0]}-01-01", "2026-07-01"))
    found, parts = forecasts(root, folds)
    fields = data.fields(bars)
    now_turned = np.concatenate([joined.turned(x, joined.NAMES_TURNED), *(joined.turned(s, joined.SHAPE_TURNED) for s in shapes)], 1)
    _SHARED.update(F61=fields.to_numpy(np.float32), F61_TURNED=data.turned(fields).to_numpy(np.float32), NOW=np.concatenate([x, *shapes], 1), NOW_TURNED=now_turned, y=net.answers(bars, atr),
                   size=np.stack([close_model.outcome(bars, atr, n).size for n in net.HORIZONS.values()], 1))
    jobs = [(w, f, h, s) for f in reversed(folds) for h in JUDGED.values() for w in GROWN for s in net.SEEDS]
    with pipeline.seated(workers) as pool:
        grown = {(w, f.name, h, s): p for (w, f, h, s), p in zip(jobs, pool.map(one_tree, jobs))}
    print("trees", len(jobs), "seconds", round(time.time() - began), flush=True)
    week, year, quarter = trading_week(bars.time), bars.time.dt.year.to_numpy(), (bars.time.dt.year * 4 + bars.time.dt.quarter).to_numpy()
    row, some = np.concatenate([f.test for f in folds]), np.concatenate([f.test[::4] for f in folds])
    result = dict(plan=__doc__, chosen=net.CHOSEN, rows={f.name: [len(f.fit), len(f.before), len(f.test)] for f in folds}, results={}, minus={}, spoiled={}, verdict={})
    kept = dict(row=row)
    for name, h in JUDGED.items():
        length = net.HORIZONS[name]
        o = close_model.outcome(bars, atr, length)
        judged = np.full(len(bars), np.nan)
        judged[row] = o.move[row]
        clean = without_rise(judged, quarter) / atr
        night = np.r_[charts[-1].k[length:] > charts[-1].k[1 : len(bars) - length + 1], np.zeros(length, bool)]  # held over 17:00 in New York
        ok = o.known[row]
        t = pd.DataFrame(dict(size=o.size, net=clean, cost=o.cost / atr, week=week, year=year, night=night)).iloc[row[ok]].reset_index(drop=True)
        seen = {w: [] for w in ("JOINED", *GROWN, "JOINED+TREES")}
        for f in folds:
            both = dict(JOINED=np.mean([parts[f.name, s]["p"][:, h] for s in net.SEEDS], 0), **{w: np.mean([grown[w, f.name, h, s] for s in net.SEEDS], 0) for w in GROWN})
            both["JOINED+TREES"] = sum(both[w] / np.std(both[w][: len(f.before)]) for w in ("JOINED", "TREES"))
            for w, p in both.items():
                seen[w].append((called(p[: len(f.before)], p[len(f.before) :]), p[len(f.before) :]))
        calls = {}
        for w, pairs in seen.items():
            call, p = (np.concatenate([q[i] for q in pairs]) for i in (0, 1))
            calls[w], kept[f"{name}_{w}"], kept[f"{name}_{w}_call"] = call[ok], p, call
            result["results"][f"{name} {w}"] = page(call[ok], p[ok], t)
        result["minus"][name] = {w: against(calls["JOINED"], calls[w], t) for w in GROWN}
        result["minus"][name]["JOINED+TREES minus TREES"] = against(calls["JOINED+TREES"], calls["TREES"], t)
        known = o.known[some]
        mean = lambda key: np.concatenate([np.mean([parts[f.name, s][key][:, h] for s in net.SEEDS], 0) for f in folds])[known]  # noqa: E731
        whole = pd.Series(kept[f"{name}_JOINED"], row)[some].to_numpy()[known]
        size = clean[some][known].clip(-6, 6)
        result["spoiled"][name] = dict(AS_IT_IS=round(net.correlation(whole, size), 4), **{k: fall(whole, mean(k), size, week[some][known]) for k in net.SPOILED})
        result["verdict"][name] = verdict(result["results"][f"{name} JOINED"], result["minus"][name], result["spoiled"][name]["BACKWARDS"])
    result.update(source=net.source(), seconds=round(time.time() - began), runs=[str(f) for f in found])
    pd.DataFrame(kept).to_parquet(out / "FORECASTS.parquet")
    net.publish(out, "RESULT.json", result)
    for key, spans in result["results"].items():
        for span, q in spans.items():
            print(f"{key:18s}{span:12s}", {k: q.get(k) for k in ("calls", "ups", "right", "luck", "move", "move_ci", "buys", "sells", "spread", "left", "left_ci", "over_night", "ranking", "correlation")})
    print(json.dumps({k: result[k] for k in ("minus", "spoiled", "verdict", "seconds")}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--walk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=9)
    a = parser.parse_args()
    a.out.mkdir()
    judge(a.walk, a.out, a.workers)


if __name__ == "__main__":
    main()
