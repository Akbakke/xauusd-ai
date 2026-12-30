"""Purged walk-forward for market direction: twins out, CatBoost picks the fields, LightGBM and CatBoost learn on them, ranks are joined.

python -m gx1.gbdt.pipeline --out <new folder> --train-months 24|60|0 [--variant LOCKED] [--horizons 1h 4h] [--workers 8]

Judged by gx1.judge.net_move alone: the mean move the called way from the next open, in H1 ATR, after the spread and without gold's
own rise. The share of right calls and the comparison with today's model are shown beside it and decide nothing. No trades.
Every choice in a fold (fields, rounds, rank scale, probabilities, limits) uses only rows before its test period.
TODAY is version 2 of the selective direction model, with its stored walk-forward forecasts on the same rows.

This is the model we have, measured again: it learns which side the price reaches first or ends on, never how far. The one that learns
the move itself is gx1.setups.close_model.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import cycle, islice
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked
from gx1.features import new_york
from gx1.gbdt import data, evaluate, importance, labels
from gx1.gbdt.config import HORIZONS, VARIANTS, Config, variant
from gx1.gbdt.evaluate import auc
from gx1.gbdt.models import Ranks, Slope, Trees
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge import net_move as rule
from gx1.labels import net_move

KINDS = ("LIGHTGBM", "CATBOOST")
WARMUP = 20000  # bars before the slowest field is settled
PERIODS = {"2016-2021": (2016, 2021), "2022-2026H1": (2022, 2026)}
LOOKS = 4  # two lengths of history on two horizons
_SHARED = {}


def level(share):
    return f"top{round(100 * share)}"


def seated(workers):
    """A pool where every worker keeps to one core. CatBoost starts threads by the number of cores it sees, whatever it is told,
    and the guarded runner allows 64 threads for all workers together."""
    context = multiprocessing.get_context("fork")
    cores = context.SimpleQueue()
    for core in islice(cycle(sorted(os.sched_getaffinity(0))), workers):
        cores.put(core)
    return ProcessPoolExecutor(workers, mp_context=context, initializer=_sit, initargs=(cores,))


def _sit(cores):
    os.sched_setaffinity(0, {cores.get()})


def one_fold(job):
    """Twins out, CatBoost picks the fields, both kinds learn on them, ranks are joined, limits are set. All before the test period."""
    fold, horizon = job
    cfg, x, z, names, answer = *(_SHARED[k] for k in ("cfg", "x", "z", "names")), _SHARED["answers"][horizon]
    if cfg.target != "SIDE":  # the rate models come straight here
        raise ValueError("PIPELINE_LEARNS_A_SIDE")
    weight = _SHARED["weights"][horizon]
    if cfg.train_months != 24:
        weight = weight * labels.fade((_SHARED["days"][fold.test[0]] - _SHARED["days"]) / 30.44, cfg.half_life_months)

    def thin(rows):
        rows = rows[answer.side[rows] != 0]
        return rows[:: max(cfg.every, -(-len(rows) // cfg.most_rows))]

    fit, tune, calibrate = thin(fold.fit), thin(fold.tune), thin(fold.calibrate)

    def see(rows, cols):
        """Fields, answers and weights, with the same rows upside down after them."""
        up, w = (answer.side[rows] > 0).astype(float), weight[rows]
        if not cfg.mirror:
            return x[np.ix_(rows, cols)], up, w
        return np.concatenate([x[np.ix_(rows, cols)], z[np.ix_(rows, cols)]]), np.r_[up, 1 - up], np.r_[w, w]

    def score(model, rows, cols):
        s = model.score(x[np.ix_(rows, cols)])
        return (s - model.score(z[np.ix_(rows, cols)])) / 2 if cfg.mirror else s

    single = importance.without_twins(x[fit], cfg.twins)
    referee, seen = Trees("CATBOOST", cfg).fit(*see(fit, single), *see(tune, single)), see(tune, single)
    share = importance.shap_share(referee, seen[0], seen[2])
    chosen = np.sort(single[np.argsort(-share, kind="stable")[: cfg.keep]])
    shap, missed = np.zeros((2, len(names)))
    shap[single] = share

    ranks, note, known = {}, dict(rounds={}, slope={}, rows=len(fit), singles=len(single), chosen=[names[c] for c in chosen]), answer.known[fold.calibrate]
    for kind in KINDS:
        model = Trees(kind, cfg).fit(*see(fit, chosen), *see(tune, chosen))
        scale = Ranks(score(model, fold.calibrate[known], chosen))
        ranks[kind] = {part: scale(score(model, rows, chosen)) for part, rows in (("learn", calibrate), ("before", fold.calibrate[known]), ("now", fold.test))}
        note["rounds"][kind] = int(model.rounds)
        if kind == "CATBOOST":
            missed[chosen] = importance.missed(model, *see(tune, chosen), np.random.default_rng(cfg.seed))
    ranks["BOTH"] = {part: (ranks["LIGHTGBM"][part] + ranks["CATBOOST"][part]) / 2 for part in ranks["CATBOOST"]}
    out = []
    for version, rank in ranks.items():
        slope = Slope().fit(rank["learn"] - 0.5, (answer.side[calibrate] > 0).astype(float), weight[calibrate])
        before, now = (slope.chance_up(rank[part] - 0.5) for part in ("before", "now"))
        note["slope"][version] = round(float(slope.slope), 3)
        levels = {level(s): evaluate.calls(now, np.quantile(np.abs(before - 0.5), 1 - s)) for s in cfg.surest}
        out.append(pd.DataFrame(dict(version=version, row=fold.test, up=now, **levels)))
    return fold.name, horizon, pd.concat(out, ignore_index=True), dict(note, shap=shap, missed=missed)


def today(answers, bars, surest):
    """Version 2 of the selective model as it is: its yearly forecasts, and calls beyond the limits from the year before. It knows 1h and 4h only."""
    from gx1.scripts import run_selective_direction_v1 as run

    stored = np.load(run.TAPE.parents[3] / "GX1_RUNS/SELECTIVE_DIRECTION_V2_20261226_001/FORECASTS.npz")
    years = bars.time.dt.year.to_numpy()
    now, inside = data.same_bars(stored["rows"], bars)
    out, rows = {}, now[inside]
    for name, key in (("1h", "ONE_HOUR"), ("4h", "FOUR_HOURS")):
        if name not in answers:
            continue
        p, y, known = stored[key][inside], years[rows], answers[name].known[rows]
        out[name] = pd.DataFrame(dict(row=rows, up=p))
        for s in surest:
            call = np.zeros(len(rows), np.int8)
            for year in np.unique(y)[1:]:
                call[y == year] = evaluate.calls(p[y == year], np.quantile(np.abs(p[(y == year - 1) & known] - 0.5), 1 - s))
            out[name][level(s)] = call
    return out


def regimes(bars, x, atr):
    """What anyone could know at the time: year, calm or wild against the year before, slow trend, part of the day."""
    size = pd.Series(atr / bars.close.to_numpy(float))
    rank = size.rolling(69000, min_periods=20000).rank(pct=True).to_numpy()
    return dict(year=bars.time.dt.year.to_numpy(), swings=np.select([rank < 1 / 3, rank < 2 / 3], ["calm", "usual"], "wild"),
                slow_trend=np.where(x["ema200_h4"].to_numpy() > 0, "up", "down"),
                hours_new_york=np.array(["00-06", "06-12", "12-18", "18-24"])[new_york.minute(bars.time) // 360])


def judge(told, answer, groups, week, month, length, surest, outcome, atr, at):
    """One version on one horizon. `net` is what counts. The rest is information: every bar, all calls, the first of each run, periods and market states."""
    whole = told.sort_values("row")
    told = told[answer.known[told.row.to_numpy()]].sort_values("row")
    row, up = told.row.to_numpy(), told.up.to_numpy()
    side, later, year, w, m = answer.side[row], answer.later[row], groups["year"][row], week[row], month[row]
    done, every = side != 0, np.where(up >= 0.5, 1, -1)
    show = lambda call, on=slice(None): evaluate.page(call[on], side[on], later[on], evaluate.luck(call, side, year)[on], w[on], m[on], up[on])  # noqa: E731
    out = dict(auc=round(auc(up[done], side[done] > 0), 4), every_bar=show(every))
    for s in surest:
        sure = told[level(s)].to_numpy()
        parts = (sure, side, later, evaluate.luck(sure, side, year), w, m)
        out[level(s)] = dict(net=rule.judge(whole.row.to_numpy(), whole[level(s)].to_numpy(), outcome, atr, at), all=show(sure), share_called=round(float((sure != 0).mean()), 4), first_calls=show(np.where(evaluate.first_of_run(row, sure, length), sure, 0)),
                             periods={p: show(sure, (year >= a) & (year <= b)) for p, (a, b) in PERIODS.items()}, by={name: evaluate.by_group(g[row], *parts) for name, g in groups.items()},
                             moved={p: evaluate.moved(sure[on], answer.move[row][on], year[on], w[on], m[on]) for p, on in {"all": year > 0, **{p: (year >= a) & (year <= b) for p, (a, b) in PERIODS.items()}}.items()},
                             up_calls=show(np.where(sure > 0, 1, 0)), down_calls=show(np.where(sure < 0, -1, 0)))
    return out


def against(told, old, name, outcome, atr, years, week):
    """Calls of a version minus those of TODAY at the same level of sureness, in H1 ATR after drift and spread, on the bars both have seen."""
    both = np.intersect1d(told.row, old.row)
    both, sets = both[outcome.known[both]], []
    if len(both) == 0:
        return None
    size, spread = outcome.size[both], outcome.cost[both] / atr[both]
    usual = rule.drift(size, years[both])
    for t in (told, old):
        call = t.set_index("row")[name].reindex(both).to_numpy()
        rows = np.flatnonzero(call != 0)
        if len(rows) == 0:
            return None
        sets.append((rule.left(call, size, usual, spread)[rows], rows))
    return evaluate.gap(*sets, week[both], 100 - 5 / LOOKS, scale=1, digits=4)


def verdict(page, versus):
    """The one demand, for BOTH at 10 percent on one horizon. Whether it beats today's model is told beside it."""
    return dict(**rule.verdict(page["net"]), better_than_today=bool(versus is not None and versus["low"] > 0))


def walk(cfg, workers, out, benchmark=today):
    if cfg.target != "SIDE":
        raise ValueError("PIPELINE_LEARNS_A_SIDE")
    began, bars = time.time(), data.load(cfg.end)
    at = rule.when(bars.time)
    x, atr = data.fields(bars), data.atr(bars)
    z = data.turned(x)
    if cfg.others:
        more = data.others(bars, cfg.others == "LATE")
        x, z = pd.concat([x, more], axis=1), pd.concat([z, data.turned_others(more)], axis=1)
    answers, names = {h: labels.direction(bars, atr, how, cfg.answer) for h, how in cfg.horizons.items()}, list(x.columns)
    outcomes = {h: net_move.outcome(bars, atr, how.bars) for h, how in cfg.horizons.items()}
    days = (bars.time - pd.Timestamp("2010-01-04", tz="UTC")).dt.total_seconds().to_numpy() / 86400
    _SHARED.update(cfg=cfg, days=days, x=x.to_numpy(np.float32), z=z.to_numpy(np.float32), names=names, answers=answers, weights={h: labels.weights(a, cfg) for h, a in answers.items()})
    folds = list(purged_walk_forward(bars.time, cfg, WARMUP))
    told, notes = {h: [] for h in cfg.horizons}, []
    with seated(workers) as pool:
        for n, (name, h, rows, note) in enumerate(pool.map(one_fold, [(f, h) for f in folds for h in cfg.horizons]), 1):
            told[h].append(rows)
            notes.append(dict(fold=name, horizon=h, **note))
            if n % 14 == 0:
                print("done", n, "of", len(folds) * len(cfg.horizons), "seconds", round(time.time() - began), flush=True)
    groups, week = regimes(bars, x, atr), at.week
    month = groups["year"] * 12 + bars.time.dt.month.to_numpy()
    old, result = benchmark(answers, bars, cfg.surest), dict(config=cfg.as_dict(), folds=len(folds), results={}, fields={}, verdict={})
    for h, parts in told.items():
        table = pd.concat(parts, ignore_index=True)
        table.to_parquet(out / f"FORECASTS_{h}.parquet")
        page = lambda t: judge(t, answers[h], groups, week, month, cfg.horizons[h].bars, cfg.surest, outcomes[h], atr, at)  # noqa: B023, E731
        result["results"][h] = pages = {v: page(g) for v, g in table.groupby("version")}
        if h in old:
            seen = old[h][old[h].row.isin(table.row)]
            pages["TODAY"] = page(seen)
            for v, g in table.groupby("version"):
                for s in cfg.surest:
                    pages[v][level(s)]["against_today"] = against(g, seen, level(s), outcomes[h], atr, groups["year"], week)
        best = pages["BOTH"][level(cfg.surest[0])]
        result["verdict"][h] = verdict(best, best.get("against_today"))
        mine = [n for n in notes if n["horizon"] == h]
        times = Counter(f for n in mine for f in n["chosen"])
        shap, missed = (np.mean([n[k] for n in mine], 0) for k in ("shap", "missed"))
        result["fields"][h] = sorted((dict(field=f, chosen=round(times[f] / len(mine), 3), shap=round(float(s), 4), missed=round(float(m) * 1e5, 2))
                                      for f, s, m in zip(names, shap, missed)), key=lambda d: -d["chosen"])
    result["rounds"] = {v: float(np.median([n["rounds"][v] for n in notes])) for v in notes[0]["rounds"]}
    result["no_opinion_share"] = {v: round(float(np.mean([n["slope"][v] == 0 for n in notes])), 3) for v in notes[0]["slope"]}
    result["rows_learned"] = [int(f([n["rows"] for n in notes])) for f in (min, np.median, max)]
    result["singles"] = [int(f([n["singles"] for n in notes])) for f in (min, np.median, max)]
    learned = (bars.time >= pd.Timestamp(cfg.learn_from, tz="UTC")).to_numpy()
    result["drift"] = data.drift(x[learned], bars.time.dt.year[learned]).round(2).head(12).to_dict()
    result["source"] = checked.code()
    result["seconds"] = round(time.time() - began)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-months", type=int, choices=(24, 60, 0), required=True, help="0 is everything since 2010")
    ap.add_argument("--variant", choices=VARIANTS, default="LOCKED")
    ap.add_argument("--horizons", nargs="+", choices=HORIZONS, default=["1h", "4h"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first-test", default=Config.first_test)
    ap.add_argument("--end", default=Config.end)
    a = ap.parse_args()
    if a.end > Config.end:
        raise SystemExit("SEALED_PRICES")
    a.out.mkdir()
    result = dict(variant=a.variant, **walk(variant(replace(Config(), horizons={h: HORIZONS[h] for h in a.horizons}, train_months=a.train_months, first_test=a.first_test, end=a.end), a.variant), a.workers, a.out))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for h, versions in result["results"].items():
        for v, r in versions.items():
            print(h, f"{v:8s} auc {r['auc']} every bar {r['every_bar']['right']}")
            for name in map(level, Config.surest):
                q = r[name]
                print("  ", f"{name:5s}", "called", q["share_called"], "against today", q.get("against_today"))
                for p, n in q["net"].items():
                    print("       ", f"{p:12s}", rule.line(n))
    print("verdict", result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
