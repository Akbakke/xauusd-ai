"""Walk forward with LightGBM and CatBoost, all fields and the chosen few, and report how often the direction is right.

python -m gx1.gbdt.pipeline --out <new folder> [--train-months 24] [--workers 8]

Choices made inside a fold (rounds, fields, probabilities, the limit) use only rows before its test period.
TODAY is version 2 of the selective direction model, with its stored walk-forward forecasts on the same rows.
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

from gx1.audit.long_history_banks_v1 import auc
from gx1.gbdt import data, evaluate, importance, labels
from gx1.gbdt.config import Config
from gx1.gbdt.models import Slope, Trees
from gx1.gbdt.splits import purged_walk_forward

KINDS, SETS = ("LIGHTGBM", "CATBOOST"), ("ALL", "CHOSEN")
WARMUP = 20000  # bars before the slowest field is settled
PERIODS = {"2016-2021": (2016, 2021), "2022-2026H1": (2022, 2026)}
LOOKS = 6  # three lengths of history on two horizons
_SHARED = {}


def teach(answer, weight, fold, cfg):
    """Both kinds on all fields, then on the chosen ones. Returns {(kind, set): (calibrate, test)} and a note."""
    x, z, names = (_SHARED[k] for k in ("x", "z", "names"))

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

    chances, note = {}, dict(rounds={}, slope={}, rows=len(fit))

    def run(kind, which, cols):
        model = Trees(kind, cfg).fit(*see(fit, cols), *see(tune, cols))
        slope = Slope().fit(score(model, calibrate, cols), (answer.side[calibrate] > 0).astype(float), weight[calibrate])
        chances[kind, which] = tuple(slope.chance_up(score(model, rows, cols)) for rows in (fold.calibrate, fold.test))
        note["rounds"][f"{kind}_{which}"], note["slope"][f"{kind}_{which}"] = int(model.rounds), round(float(slope.slope), 3)
        return model

    every = np.arange(x.shape[1])
    models, rng = [run(k, "ALL", every) for k in KINDS], np.random.default_rng(cfg.seed)
    up = (answer.side[tune] > 0).astype(float)
    shaps = [importance.shap_share(m, x[tune]) for m in models]
    perms = [importance.permutation(m, x[tune], up, weight[tune], rng) for m in models]
    chosen = importance.choose(shaps, perms, x[tune], cfg.keep, cfg.alike)
    for kind in KINDS:
        run(kind, "CHOSEN", chosen)
    note.update(chosen=[names[j] for j in chosen], shap=np.mean(shaps, 0), permutation=np.concatenate(perms).mean(0))
    return chances, note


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
    fold, horizon = job
    cfg, answer = _SHARED["cfg"], _SHARED["answers"][horizon]
    seen, note = teach(answer, _SHARED["weights"][horizon], fold, cfg)
    versions = {f"{k}_{w}": [(k, w)] for w in SETS for k in KINDS} | {f"BOTH_{w}": [(k, w) for k in KINDS] for w in SETS}
    rows, known = [], answer.known[fold.calibrate]
    for version, members in versions.items():
        before, now = (np.mean([seen[m][part] for m in members], 0) for part in (0, 1))
        limit = np.quantile(np.abs(before[known] - 0.5), 1 - cfg.surest)
        rows.append(pd.DataFrame(dict(version=version, row=fold.test, up=now, call=evaluate.calls(now, limit))))
    return fold.name, horizon, pd.concat(rows, ignore_index=True), note


def today(answers, years):
    """Version 2 as it is: its yearly forecasts, and calls beyond the limit from the year before."""
    from gx1.scripts import run_selective_direction_v1 as run

    stored = np.load(run.TAPE.parents[3] / "GX1_RUNS/SELECTIVE_DIRECTION_V2_20261226_001/FORECASTS.npz")
    inside = stored["rows"] < len(years)
    out, rows = {}, stored["rows"][inside]
    for name, key in (("1h", "ONE_HOUR"), ("4h", "FOUR_HOURS")):
        p, y, known, call = stored[key][inside], years[rows], answers[name].known[rows], np.zeros(len(rows), np.int8)
        for year in np.unique(y)[1:]:
            call[y == year] = evaluate.calls(p[y == year], np.quantile(np.abs(p[(y == year - 1) & known] - 0.5), 0.9))
        out[name] = pd.DataFrame(dict(row=rows, up=p, call=call))
    return out


def regimes(bars, x, atr):
    """What anyone could know at the time: year, calm or wild against the year before, slow trend, part of the day."""
    size = pd.Series(atr / bars.close.to_numpy(float))
    rank = size.rolling(69000, min_periods=20000).rank(pct=True).to_numpy()
    return dict(year=bars.time.dt.year.to_numpy(), swings=np.select([rank < 1 / 3, rank < 2 / 3], ["calm", "usual"], "wild"),
                slow_trend=np.where(x["ema200_h4"].to_numpy() > 0, "up", "down"),
                hours_utc=np.array(["00-06", "06-12", "12-18", "18-24"])[bars.time.dt.hour.to_numpy() // 6])


def judge(told, answer, groups, week, length):
    """One version on one horizon: all bars, the surest calls, the first call of each run, periods and market states."""
    told = told[answer.known[told.row.to_numpy()]].sort_values("row")
    row, up = told.row.to_numpy(), told.up.to_numpy()
    side, later, year, w = answer.side[row], answer.later[row], groups["year"][row], week[row]
    done, every = side != 0, np.where(up >= 0.5, 1, -1)
    sure = told.call.to_numpy()
    first = np.where(evaluate.first_of_run(row, sure, length), sure, 0)
    show = lambda call, m=slice(None): evaluate.page(call[m], side[m], later[m], evaluate.luck(call, side, year)[m], w[m], up[m])  # noqa: E731
    parts = (sure, side, later, evaluate.luck(sure, side, year), w)
    return dict(auc=round(auc(up[done], side[done] > 0), 4), every_bar=show(every), surest=show(sure), share_called=round(float((sure != 0).mean()), 4),
                first_calls=show(first), periods={p: show(sure, (year >= a) & (year <= b)) for p, (a, b) in PERIODS.items()},
                by={name: evaluate.by_group(g[row], *parts) for name, g in groups.items()},
                up_calls=show(np.where(sure > 0, 1, 0)), down_calls=show(np.where(sure < 0, -1, 0)))


def against(told, old, answer, years, week):
    """Surest calls of a version minus those of TODAY, in points over luck, on the bars both have seen."""
    both = np.intersect1d(told.row, old.row)
    both, sets = both[answer.known[both]], []
    side = answer.side[both]
    for t in (told, old):
        call = t.set_index("row").call.reindex(both).to_numpy()
        rows = np.flatnonzero((call != 0) & (side != 0))
        sets.append(((call == side)[rows] - evaluate.luck(call, side, years[both])[rows], rows))
    return evaluate.gap(*sets, week[both], 100 - 5 / LOOKS)


def verdict(page, versus):
    """The locked demand for BOTH_CHOSEN on one horizon."""
    years = [v["over_luck"] > 0 for v in page["by"]["year"].values() if v["decided"]]
    return dict(FINDS_DIRECTION=bool(all(p["decided"] and p["over_luck_95"][0] > 0 for p in page["periods"].values()) and sum(years) >= 9), years_over_luck=f"{sum(years)} of {len(years)}",
                BETTER_THAN_TODAY=bool(versus["low"] > 0))


def walk(cfg, workers, out, benchmark=today):
    began, bars = time.time(), data.load(cfg.end)
    x, atr = data.fields(bars), data.atr(bars)
    answers, names = {h: labels.direction(bars, atr, how) for h, how in cfg.horizons.items()}, list(x.columns)
    _SHARED.update(cfg=cfg, x=x.to_numpy(np.float32), z=data.turned(x).to_numpy(np.float32), names=names, answers=answers, weights={h: labels.uniqueness(a) for h, a in answers.items()})
    folds = list(purged_walk_forward(bars.time, cfg, WARMUP))
    told, notes = {h: [] for h in cfg.horizons}, []
    with seated(workers) as pool:
        for n, (name, h, rows, note) in enumerate(pool.map(one_fold, [(f, h) for f in folds for h in cfg.horizons]), 1):
            told[h].append(rows)
            notes.append(dict(fold=name, horizon=h, **note))
            if n % 14 == 0:
                print("done", n, "of", len(folds) * len(cfg.horizons), "seconds", round(time.time() - began), flush=True)
    groups, week = regimes(bars, x, atr), ((bars.time - pd.Timestamp("2010-01-04", tz="UTC")).dt.days // 7).to_numpy()
    old, result = benchmark(answers, groups["year"]), dict(config=cfg.as_dict(), folds=len(folds), results={}, fields={}, verdict={})
    for h, parts in told.items():
        table = pd.concat(parts, ignore_index=True)
        table.to_parquet(out / f"FORECASTS_{h}.parquet")
        page = lambda t: judge(t, answers[h], groups, week, cfg.horizons[h].bars)  # noqa: B023, E731
        result["results"][h] = pages = {v: page(g) for v, g in table.groupby("version")}
        if h in old:
            seen = old[h][old[h].row.isin(table.row)]
            pages["TODAY"] = page(seen)
            for v, g in table.groupby("version"):
                pages[v]["against_today"] = against(g, seen, answers[h], groups["year"], week)
            result["verdict"][h] = verdict(pages["BOTH_CHOSEN"], pages["BOTH_CHOSEN"]["against_today"])
        mine = [n for n in notes if n["horizon"] == h]
        times = Counter(f for n in mine for f in n["chosen"])
        shap, perm = (np.mean([n[k] for n in mine], 0) for k in ("shap", "permutation"))
        result["fields"][h] = sorted((dict(field=f, chosen=round(times[f] / len(mine), 3), shap=round(float(s), 4), permutation=round(float(p) * 1e5, 2))
                                      for f, s, p in zip(names, shap, perm)), key=lambda d: -d["chosen"])
    result["rounds"] = {v: float(np.median([n["rounds"][v] for n in notes])) for v in notes[0]["rounds"]}
    result["no_opinion_share"] = {v: round(float(np.mean([n["slope"][v] == 0 for n in notes])), 3) for v in notes[0]["slope"]}
    result["rows_learned"] = [int(f([n["rows"] for n in notes])) for f in (min, np.median, max)]
    result["drift"] = data.drift(x[WARMUP:], bars.time.dt.year[WARMUP:]).round(2).head(12).to_dict()
    result["seconds"] = round(time.time() - began)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-months", type=int, default=Config.train_months, help="0 is everything since 2010")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first-test", default=Config.first_test)
    ap.add_argument("--end", default=Config.end)
    a = ap.parse_args()
    if a.end > Config.end:
        raise SystemExit("SEALED_PRICES")
    a.out.mkdir()
    result = walk(replace(Config(), train_months=a.train_months, first_test=a.first_test, end=a.end), a.workers, a.out)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for h, versions in result["results"].items():
        for v, r in versions.items():
            s, f = r["surest"], r["first_calls"]
            print(h, f"{v:15s} auc {r['auc']} all {r['every_bar']['right']} surest", s.get("right"), s.get("right_95"), "over luck", s.get("over_luck"), "calls", r["share_called"], "first", f.get("right"),
                  {p: q.get("right") for p, q in r["periods"].items()}, "against today", r.get("against_today"))
    print("verdict", result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
