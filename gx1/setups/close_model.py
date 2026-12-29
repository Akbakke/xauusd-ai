"""Where does the price close, seen from the next open? Nothing else: no limits, no highs or lows, no stop.

    python -m gx1.setups.close_model --out NEW_FOLDER [--workers 8]

At the close of every M5 bar t the model says up or down for `close[t+H] - open[t+1]`, with H of 3, 6, 12 and 48 bars.
What the price does on the way does not exist here. It learns only from clear moves, more than 0.4 H1 ATR (also 0.25, and 0 as a
control), and is tested on every bar, since nobody knows beforehand which moves will be clear. The limits for the surest 10 and 5
percent come from every bar of the three months before each test period.

Fields: the 61 for gold and the nine for US ten-year notes, which start in November 2011. In every round twins go out, CatBoost's
SHAP picks 18, and LightGBM and CatBoost learn on them from everything since 2010. Their ranks are joined.

Locked demands: filter 0.4, both trees joined, surest 10 percent, whole weeks drawn, 98.75 percent intervals (four horizons).
FINDS_DIRECTION  right more often than luck in all three periods, and the interval over all years is above zero
PAYS_SPREAD      the mean move is larger than the spread in all three periods, and the interval of what is left is above zero
Luck is a call the same way at a random bar of the same year. An unchanged price is a wrong call.
"""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit.long_history_banks_v1 import auc
from gx1.gbdt import data, evaluate, importance, labels, pipeline
from gx1.gbdt.config import Config, Horizon, variant
from gx1.gbdt.models import Ranks, Trees
from gx1.gbdt.splits import purged_walk_forward
from gx1.setups import leads, rate_agreement, rate_model

HORIZONS = {"15m": 3, "30m": 6, "1h": 12, "4h": 48}
FILTERS = (0.4, 0.25, 0.0)
MAIN = 0.4
SUREST = {"top10": 0.10, "top5": 0.05}
PERIODS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
MOST_ROWS = 100000
_SHARED = {}


@dataclass(frozen=True)
class Outcome:
    move: np.ndarray  # close[t+H] - open[t+1] in dollars, mid prices. NaN where not known
    size: np.ndarray  # the same in H1 ATR known at t
    cost: np.ndarray  # half the spread at that open and half at that close, in dollars
    known: np.ndarray


def outcome(bars, atr, length):
    """The two prices and nothing between them."""
    known, n = labels.can_be_followed(bars, atr, length), len(bars)
    row = np.flatnonzero(known)
    start, stop = bars.open.to_numpy(float), bars.close.to_numpy(float)
    wide_open, wide_close = ((bars[f"ask_{k}"] - bars[f"bid_{k}"]).to_numpy(float) for k in ("open", "close"))
    move, cost = np.full(n, np.nan), np.full(n, np.nan)
    move[row] = stop[row + length] - start[row + 1]
    cost[row] = (wide_open[row + 1] + wide_close[row + length]) / 2
    return Outcome(move, move / np.where(known, atr, np.nan), cost, known)


def learnable(rows, size, least):
    """Clear moves only, evenly thinned in time. Used on the parts before the test, never on the test."""
    rows = rows[np.isfinite(size[rows]) & (np.abs(size[rows]) > least)]
    return rows[:: max(1, -(-len(rows) // MOST_ROWS))]


def settings(first_test="2016-01-01", end="2026-07-01"):
    """Trees and history as in version 3, fields chosen as in the user's locked method of version 2."""
    cfg = variant(replace(Config(), horizons={h: Horizon(n, 0.0) for h, n in HORIZONS.items()}, train_months=0, first_test=first_test, end=end), "LIKE_TODAY")
    return replace(cfg, twins=Config.twins, keep=Config.keep, surest=tuple(SUREST.values()))


def judge_of_fields(cfg):
    """It only ranks fields, so it takes larger steps than the two models that forecast."""
    return replace(cfg, catboost=dict(cfg.catboost, learning_rate=0.1), patience=40)


def one_fold(job):
    fold, horizon, least = job
    cfg, x, z, names, size = *(_SHARED[k] for k in ("cfg", "x", "z", "names")), _SHARED["size"][horizon]
    fit, tune = learnable(fold.fit, size, least), learnable(fold.tune, size, least)
    before = fold.calibrate[np.isfinite(size[fold.calibrate])]  # every bar, clear or not

    def see(rows, cols):
        up = (size[rows] > 0).astype(float)
        return np.concatenate([x[np.ix_(rows, cols)], z[np.ix_(rows, cols)]]), np.r_[up, 1 - up], np.ones(2 * len(rows))

    def score(model, rows, cols):
        return (model.score(x[np.ix_(rows, cols)]) - model.score(z[np.ix_(rows, cols)])) / 2

    single = importance.without_twins(x[fit], cfg.twins)
    seen = see(tune, single)
    share = importance.shap_share(Trees("CATBOOST", judge_of_fields(cfg)).fit(*see(fit, single), *seen), seen[0], seen[2])
    chosen = np.sort(single[np.argsort(-share, kind="stable")[: cfg.keep]])
    lean, note = {}, dict(fold=fold.name, horizon=horizon, filter=least, learned=len(fit), tuned=len(tune), singles=len(single), chosen=[names[c] for c in chosen], rounds={})
    for kind in pipeline.KINDS:
        model = Trees(kind, cfg).fit(*see(fit, chosen), *see(tune, chosen))
        scale = Ranks(score(model, before, chosen))
        lean[kind] = [scale(score(model, rows, chosen)) - 0.5 for rows in (before, fold.test)]
        note["rounds"][kind] = int(model.rounds)
    lean["BOTH"] = [(a + b) / 2 for a, b in zip(lean["LIGHTGBM"], lean["CATBOOST"])]
    told = []
    for version, (past, now) in lean.items():
        levels = {k: evaluate.calls(now + 0.5, np.quantile(np.abs(past), 1 - s)) for k, s in SUREST.items()}
        told.append(pd.DataFrame(dict(horizon=horizon, filter=least, version=version, row=fold.test.astype(np.int32), lean=now.astype(np.float32), **levels)))
    return pd.concat(told, ignore_index=True), note


def judge(row, call, out, atr, year, week, percent=95.0):
    """Every call in all years and in each period. Only bars with a known outcome; luck and drift are those of all of them in that year."""
    ok = out.known[row]
    row, call = row[ok], call[ok]
    move, size, y = out.move[row], out.size[row], year[row]
    luck, drift = np.zeros(len(row)), np.zeros(len(row))
    for v in np.unique(y):
        at = y == v
        luck[at] = np.where(call[at] > 0, (move[at] > 0).mean(), (move[at] < 0).mean())
        drift[at] = size[at].mean()
    pages = {}
    for name, (a, b) in dict(all=(int(y.min()), int(y.max())), **PERIODS).items():
        inside = (y >= a) & (y <= b)
        on = inside & (call != 0)
        if not on.any():
            continue
        c, w, cost = call[on], week[row[on]], out.cost[row[on]]
        right, got = (c * move[on] > 0).astype(float), c * move[on]
        left = (got - cost) / atr[row[on]]
        pages[name] = dict(calls=int(on.sum()), called=round(float(on.sum() / inside.sum()), 4), ups=round(float((c > 0).mean()), 3), right=round(float(right.mean()), 4), luck=round(float(luck[on].mean()), 4),
                           over=round(float((right - luck[on]).mean()), 4), over_ci=evaluate.interval(right - luck[on], w, percent=percent),
                           usd=round(float(got.mean()), 4), spread_usd=round(float(cost.mean()), 4), left_usd=round(float((got - cost).mean()), 4),
                           atr=round(float((c * size[on]).mean()), 4), atr_without_drift=round(float((c * (size[on] - drift[on])).mean()), 4), spread_atr=round(float((cost / atr[row[on]]).mean()), 4),
                           left_atr=round(float(left.mean()), 4), left_ci=evaluate.interval(left, w, percent=percent))
    return pages


def verdict(pages):
    parts = [pages.get(p) for p in PERIODS]
    whole = all(parts)
    return dict(FINDS_DIRECTION=bool(whole and all(p["over"] > 0 for p in parts) and pages["all"]["over_ci"][0] > 0),
                PAYS_SPREAD=bool(whole and all(p["left_atr"] > 0 for p in parts) and pages["all"]["left_ci"][0] > 0))


def prepare(cfg):
    bars = data.load(cfg.end)
    atr, x = data.atr(bars), data.fields(bars)
    rate = rate_model.fields(bars, atr, rate_agreement.notes(cfg.end))
    z = pd.concat([data.turned(x), rate_model.turned(rate)], axis=1)
    x = pd.concat([x, rate], axis=1)
    out = {h: outcome(bars, atr, n) for h, n in HORIZONS.items()}
    _SHARED.update(cfg=cfg, x=x.to_numpy(np.float32), z=z.to_numpy(np.float32), names=list(x.columns), size={h: o.size for h, o in out.items()})
    return bars, atr, out


def walk(cfg, bars, filters, workers, began):
    jobs = [(f, h, least) for least in filters for h in HORIZONS for f in purged_walk_forward(bars.time, cfg, pipeline.WARMUP)]
    told, notes = [], []
    with pipeline.seated(workers) as pool:
        for n, (rows, note) in enumerate(pool.map(one_fold, jobs), 1):
            told.append(rows)
            notes.append(note)
            if n % 63 == 0:
                print("done", n, "of", len(jobs), "seconds", round(time.time() - began), flush=True)
    return pd.concat(told, ignore_index=True), notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--first-test", default="2016-01-01")
    parser.add_argument("--end", default="2026-07-01")
    a = parser.parse_args()
    if a.end > Config.end:
        raise SystemExit("SEALED_PRICES")
    a.out.mkdir()
    began, cfg = time.time(), settings(a.first_test, a.end)
    bars, atr, out = prepare(cfg)
    parts, notes = [], []
    for least in FILTERS:  # each is on disk before the next begins
        told, said = walk(cfg, bars, (least,), a.workers, began)
        told.to_parquet(a.out / f"PART_{least:g}.parquet")
        parts.append(told)
        notes += said
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(a.out / "FORECASTS.parquet")
    year, week = bars.time.dt.year.to_numpy(), ((bars.time - pd.Timestamp("2010-01-04", tz="UTC")).dt.days // 7).to_numpy()
    result = dict(plan=__doc__, config=cfg.as_dict(), results={}, verdict={}, every_bar={}, learning={})
    for (h, least, version), t in table.groupby(["horizon", "filter", "version"]):
        key, row, main_one = f"{h} {least:g} {version}", t.row.to_numpy(), least == MAIN and version == "BOTH"
        result["results"][key] = {k: judge(row, t[k].to_numpy(), out[h], atr, year, week, 98.75 if main_one else 95.0) for k in SUREST}
        ok = out[h].known[row] & (np.nan_to_num(out[h].move[row]) != 0)
        result["every_bar"][key] = dict(auc=round(auc(t.lean.to_numpy()[ok], out[h].move[row[ok]] > 0), 4), right=round(float(((t.lean.to_numpy()[ok] > 0) == (out[h].move[row[ok]] > 0)).mean()), 4))
        if main_one:
            result["verdict"][h] = verdict(result["results"][key]["top10"])
    for h in HORIZONS:
        for least in FILTERS:
            mine = [n for n in notes if n["horizon"] == h and n["filter"] == least]
            times = pd.Series([f for n in mine for f in n["chosen"]]).value_counts()
            clear = np.abs(out[h].size[out[h].known]) > least
            result["learning"][f"{h} {least:g}"] = dict(clear_share=round(float(clear.mean()), 4), learned=[int(q([n["learned"] for n in mine])) for q in (min, np.median, max)], fewest_tuned=min(n["tuned"] for n in mine),
                                                       rounds={k: float(np.median([n["rounds"][k] for n in mine])) for k in pipeline.KINDS}, chosen={f: round(int(c) / len(mine), 2) for f, c in times.items()})
    result["source"] = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, leads.__file__, rate_model.__file__, rate_agreement.__file__, pipeline.__file__)}
    result["forecasts_sha256"], result["seconds"] = hashlib.sha256((a.out / "FORECASTS.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for key, levels in result["results"].items():
        if key.endswith("BOTH"):
            print(key, result["every_bar"][key])
            for k, pages in levels.items():
                for p, q in pages.items():
                    print("  ", k, p, {i: q[i] for i in ("calls", "called", "right", "luck", "over_ci", "usd", "spread_usd", "atr", "spread_atr", "left_ci")})
    print({k: {i: v[i] for i in ("clear_share", "learned", "fewest_tuned", "rounds")} for k, v in result["learning"].items()})
    print(result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
