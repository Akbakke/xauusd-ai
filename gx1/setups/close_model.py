"""Where does the price close, seen from the next open? Nothing else: no limits, no highs or lows, no stop.

    python -m gx1.setups.close_model --out NEW_FOLDER [--workers 8]

At the close of every M5 bar t the model says up or down for `close[t+H] - open[t+1]`, with H of 3, 6, 12 and 48 bars.
What the price does on the way does not exist here. It learns the move itself, in H1 ATR with its sign, and not only up or down. Moves
beyond 3 H1 ATR are learned as 3, but judged as they were. On one
and four hours it learns only from clear moves, more than 0.4 H1 ATR (also 0.25, and 0 as a control). On 15 and 30 minutes it learns
from every move. It is tested on every bar, since nobody knows beforehand which moves will be clear. The surest 10 and 5 percent
are those ranked highest against every bar of the three months before each test period. A model that expects almost nothing still has a
highest tenth. `expected` is the forecast itself: the move in H1 ATR if it turns out clear, so with a filter it is too large for the
average bar.

Fields: the 61 for gold and the nine for US ten-year notes, which start in November 2011. In every round twins go out, CatBoost's
SHAP picks 18, and LightGBM and CatBoost learn on them from everything since 2010. Their ranks are joined.

The one demand, from gx1.judge.net_move, for the first filter of each horizon, both trees joined, surest 10 percent:
EARNS_AFTER_SPREAD  the mean move the called way, without gold's own rise and after the spread, is above zero with a 95 percent
                    interval above zero, whole weeks drawn, both in 2016-June 2026 and in 2022-June 2026 alone
The share of right calls is shown beside it and decides nothing.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked
from gx1.gbdt import data, evaluate, importance, pipeline
from gx1.gbdt.config import Config, Horizon, variant
from gx1.gbdt.models import Ranks, Trees
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge import net_move as rule
from gx1.labels.net_move import outcome, target
from gx1.setups import rate_agreement, rate_model

HORIZONS = {"15m": 3, "30m": 6, "1h": 12, "4h": 48}
FILTERS = {"15m": (0.0,), "30m": (0.0,), "1h": (0.4, 0.25, 0.0), "4h": (0.4, 0.25, 0.0)}  # H1 ATR. The first one of each horizon is judged
MAIN = {h: f[0] for h, f in FILTERS.items()}
SUREST = {"top10": 0.10, "top5": 0.05}
MOST_ROWS = 100000
_SHARED = {}


def learnable(rows, size, least):
    """Clear moves only, evenly thinned in time. Used on the parts before the test, never on the test."""
    rows = rows[np.isfinite(size[rows]) & (np.abs(size[rows]) > least)]
    return rows[:: max(1, -(-len(rows) // MOST_ROWS))]


def settings(first_test="2016-01-01", end="2026-07-01"):
    """Trees and history as in version 3, fields chosen as in the user's locked method of version 2."""
    cfg = variant(replace(Config(), horizons={h: Horizon(n, 0.0) for h, n in HORIZONS.items()}, train_months=0, first_test=first_test, end=end), "LIKE_TODAY")
    return replace(cfg, twins=Config.twins, keep=Config.keep, surest=tuple(SUREST.values()), target="MOVE")


def judge_of_fields(cfg):
    """It only ranks fields, so it takes larger steps than the two models that forecast."""
    return replace(cfg, catboost=dict(cfg.catboost, learning_rate=0.1), patience=40)


def one_fold(job):
    fold, horizon, least = job
    cfg, x, z, names, size = *(_SHARED[k] for k in ("cfg", "x", "z", "names")), _SHARED["size"][horizon]
    fit, tune = learnable(fold.fit, size, least), learnable(fold.tune, size, least)
    before = fold.calibrate[np.isfinite(size[fold.calibrate])]  # every bar, clear or not

    def see(rows, cols):
        move = target(size[rows])
        return np.concatenate([x[np.ix_(rows, cols)], z[np.ix_(rows, cols)]]), np.r_[move, -move], np.ones(2 * len(rows))

    def score(model, rows, cols):
        return (model.score(x[np.ix_(rows, cols)]) - model.score(z[np.ix_(rows, cols)])) / 2

    single = importance.without_twins(x[fit], cfg.twins)
    seen = see(tune, single)
    share = importance.shap_share(Trees("CATBOOST", judge_of_fields(cfg)).fit(*see(fit, single), *seen), seen[0], seen[2])
    chosen = np.sort(single[np.argsort(-share, kind="stable")[: cfg.keep]])
    lean, expected, note = {}, {}, dict(fold=fold.name, horizon=horizon, filter=least, learned=len(fit), tuned=len(tune), singles=len(single), chosen=[names[c] for c in chosen], rounds={})
    for kind in pipeline.KINDS:
        model = Trees(kind, cfg).fit(*see(fit, chosen), *see(tune, chosen))
        past, now = (score(model, rows, chosen) for rows in (before, fold.test))
        scale, expected[kind] = Ranks(past), now
        lean[kind] = [scale(s) - 0.5 for s in (past, now)]
        note["rounds"][kind] = int(model.rounds)
    lean["BOTH"] = [(a + b) / 2 for a, b in zip(lean["LIGHTGBM"], lean["CATBOOST"])]
    expected["BOTH"] = np.mean([expected[k] for k in pipeline.KINDS], 0)
    told = []
    for version, (past, now) in lean.items():
        levels = {k: evaluate.calls(now + 0.5, np.quantile(np.abs(past), 1 - s)) for k, s in SUREST.items()}
        told.append(pd.DataFrame(dict(horizon=horizon, filter=least, version=version, row=fold.test.astype(np.int32), lean=now.astype(np.float32), expected=expected[version].astype(np.float32), **levels)))
    return pd.concat(told, ignore_index=True), note


def prepare(cfg):
    bars = data.load(cfg.end)
    atr, x = data.atr(bars), data.fields(bars)
    rate = rate_model.fields(bars, atr, rate_agreement.notes(cfg.end))
    z = pd.concat([data.turned(x), rate_model.turned(rate)], axis=1)
    x = pd.concat([x, rate], axis=1)
    out = {h: outcome(bars, atr, n) for h, n in HORIZONS.items()}
    _SHARED.update(cfg=cfg, x=x.to_numpy(np.float32), z=z.to_numpy(np.float32), names=list(x.columns), size={h: o.size for h, o in out.items()})
    return bars, atr, out


def walk(cfg, bars, least, workers, began):
    """One filter on every horizon that uses it."""
    jobs = [(f, h, least) for h in HORIZONS if least in FILTERS[h] for f in purged_walk_forward(bars.time, cfg, pipeline.WARMUP)]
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
    for least in sorted({f for fs in FILTERS.values() for f in fs}, reverse=True):  # each is on disk before the next begins
        told, said = walk(cfg, bars, least, a.workers, began)
        told.to_parquet(a.out / f"PART_{least:g}.parquet")
        parts.append(told)
        notes += said
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(a.out / "FORECASTS.parquet")
    at = rule.when(bars.time)
    result = dict(plan=__doc__, config=cfg.as_dict(), results={}, verdict={}, every_bar={}, learning={})
    for (h, least, version), t in table.groupby(["horizon", "filter", "version"]):
        key, row, lean = f"{h} {least:g} {version}", t.row.to_numpy(), t.lean.to_numpy()
        result["results"][key] = {k: rule.judge(row, t[k].to_numpy(), out[h], atr, at) for k in SUREST}
        ok = out[h].known[row] & (np.nan_to_num(out[h].move[row]) != 0)
        result["every_bar"][key] = dict(auc=round(evaluate.auc(lean[ok], out[h].move[row[ok]] > 0), 4), right=round(float(((lean[ok] > 0) == (out[h].move[row[ok]] > 0)).mean()), 4))
        if least == MAIN[h] and version == "BOTH":
            result["verdict"][h] = rule.verdict(result["results"][key]["top10"])
    for h in HORIZONS:
        for least in FILTERS[h]:
            mine = [n for n in notes if n["horizon"] == h and n["filter"] == least]
            times = pd.Series([f for n in mine for f in n["chosen"]]).value_counts()
            clear = np.abs(out[h].size[out[h].known & (bars.time >= pd.Timestamp(cfg.learn_from, tz="UTC")).to_numpy()]) > least
            sure = table[(table.horizon == h) & (table["filter"] == least) & (table.version == "BOTH") & (table.top10 != 0)]
            sure = sure[out[h].known[sure.row.to_numpy()]]
            hoped, spread = (sure.top10 * sure.expected).to_numpy(), (out[h].cost / atr)[sure.row.to_numpy()]
            result["learning"][f"{h} {least:g}"] = dict(clear_share=round(float(clear.mean()), 4), top10_median_expected_if_clear_atr=round(float(np.median(hoped)), 4), top10_share_expecting_more_than_the_spread_if_clear=round(float((hoped > spread).mean()), 4),
                                                       share_of_rounds_with_a_kind_under_five_trees=round(float(np.mean([min(n["rounds"].values()) < 5 for n in mine])), 4), learned=[int(q([n["learned"] for n in mine])) for q in (min, np.median, max)], fewest_tuned=min(n["tuned"] for n in mine),
                                                       rounds={k: float(np.median([n["rounds"][k] for n in mine])) for k in pipeline.KINDS}, chosen={f: round(int(c) / len(mine), 2) for f, c in times.items()})
    result["source"] = checked.code()
    result["forecasts_sha256"], result["seconds"] = hashlib.sha256((a.out / "FORECASTS.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for key, levels in result["results"].items():
        if key.endswith("BOTH"):
            print(key, result["every_bar"][key])
            for k, pages in levels.items():
                for p, q in pages.items():
                    print("  ", k, f"{p:12s}", rule.line(q))
    print({k: {i: v[i] for i in v if i != "chosen"} for k, v in result["learning"].items()})
    print(result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
