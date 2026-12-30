"""The one-hour direction model (MOVE, version 3) with US ten-year notes built in. Direction only, no trades.

    python -m gx1.setups.rate_model --out NEW_FOLDER [--late] [--workers 8]

Nine fields from five-minute note prices, used once their bar has closed: how far rates moved in 15, 30 and 60 minutes and four
hours against their usual move, how much of the move gold has left to do, how closely the two follow each other, and the age of
the price. Notes start in October 2015. Older rows have no such fields, and trees learn from them as before.

Everything else is as in version 3: same trees and settings. The comparison is the same model without the nine fields, taught in the
same run on the same bars. Until 30 December 2026 it was the stored forecasts of version 3, but those were made with the clock in UTC.
Tested from January 2018, when rates have been learned from for two years. `--late` gives the model rates that are 28 days old.

RATES_HELP, both trees joined, surest 10 percent, every call judged by where the price stood an hour later:
1. more points over luck than without rates in all years, 95 percent interval above zero, whole weeks drawn,
2. not fewer points in 2018-2021 nor in 2022-June 2026,
3. over luck in both periods, 95 percent interval above zero,
4. more points over luck than the same model with late rates. Run only if 1 to 3 are true.

This answers a question about direction, by a demand fixed when it was asked. It does not say that anything earns money: gx1.judge.net_move alone does that.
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
from gx1.features.regime_macro import usual
from gx1.gbdt import data, evaluate, labels, pipeline
from gx1.gbdt.config import HORIZONS, Config, variant
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge.net_move import when
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.setups import leads

FIRST_TEST, HOUR, LEVEL = "2018-01-01", "1h", "top10"
PERIODS = {"2018-2021": (2018, 2021), "2022-2026H1": (2022, 2026)}
SPANS = {"15m": 3, "30m": 6, "60m": 12}
SAME_UPSIDE_DOWN = ["rate_link", "rate_age"]


def fields(bars, atr, note, late=None):
    """`note` is the log note price by the end of each bar."""
    if late is not None:
        note = pd.Series(note.to_numpy(), note.index + late)
    close = bars.close.to_numpy(float)
    gold, rate = np.log(close), -leads.seen(note, bars, "20min")
    out = {f"rate_push_{k}": leads.change(rate, n) / usual(rate, n) for k, n in dict(SPANS, **{"4h": 48}).items()}
    for k, n in SPANS.items():
        weight, tie = leads.link(gold, rate, n)
        out[f"rate_left_{k}"] = (weight * leads.change(rate, n) - leads.change(gold, n)) * close / atr
        if k == "30m":
            out["rate_link"] = tie
    ends, known = (pd.DatetimeIndex(x).as_unit("ns").asi8 for x in (bars.time + leads.FIVE, note.index))
    age = (ends - known[np.maximum(np.searchsorted(known, ends, side="right") - 1, 0)]) / 6e10
    out["rate_age"] = np.where(np.isfinite(rate), age, np.nan)
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan).clip(-20, 20)


def turned(x):
    """Upside down gold and upside down rates still follow each other as closely."""
    return (-x).assign(**{k: x[k] for k in SAME_UPSIDE_DOWN})


def settings():
    """Version 3 to the letter. Both horizons stay, since the longest one sets the gap between parts, but only one hour is learned."""
    return variant(replace(Config(), horizons={h: HORIZONS[h] for h in (HOUR, "4h")}, train_months=0, first_test=FIRST_TEST), "MOVE")


def share(bars, cfg, extra):
    """What the workers read. `extra` is a frame of rate fields, or None for version 3 as it was."""
    x, atr = data.fields(bars), data.atr(bars)
    z = data.turned(x)
    if extra is not None:
        cfg, x, z = replace(cfg, keep=999), pd.concat([x, extra], axis=1), pd.concat([z, turned(extra)], axis=1)
    answer = labels.direction(bars, atr, cfg.horizons[HOUR], cfg.answer)
    days = (bars.time - pd.Timestamp("2010-01-04", tz="UTC")).dt.total_seconds().to_numpy() / 86400
    pipeline._SHARED.update(cfg=cfg, days=days, x=x.to_numpy(np.float32), z=z.to_numpy(np.float32), names=list(x.columns), answers={HOUR: answer}, weights={HOUR: labels.weights(answer, cfg)})
    return list(x.columns), answer, days


def hits(table, answer, year):
    """One row per call, with points over luck."""
    t = table[answer.known[table.row.to_numpy()]]
    call, row = t[LEVEL].to_numpy(), t.row.to_numpy()
    side = answer.side[row]
    luck = evaluate.luck(call, side, year[row])
    on = (call != 0) & (side != 0)
    return pd.DataFrame(dict(row=row[on], year=year[row[on]], right=(call == side)[on].astype(float), over=((call == side) - luck)[on], way=(call * answer.move[row])[on]))


def compare(new, old, week, percent=95.0):
    out = {}
    for name, (a, b) in dict(all=(2018, 2026), **PERIODS).items():
        n, o = (t[(t.year >= a) & (t.year <= b)] for t in (new, old))
        rows = np.union1d(n.row, o.row)
        out[name] = {k: dict(calls=len(t), right=round(float(t.right.mean()), 4), over=round(float(t.over.mean()), 4), over_95=evaluate.interval(t.over.to_numpy(), week[t.row]), moved=round(float(t.way.mean()), 4)) for k, t in (("new", n), ("old", o))}
        out[name]["gap"] = evaluate.gap(*((t.over.to_numpy(), np.searchsorted(rows, t.row)) for t in (n, o)), week[rows], percent)
    return out


def verdict(c):
    first = c["all"]["gap"]["low"] > 0
    second = all(c[p]["gap"]["points"] >= 0 for p in PERIODS)
    third = all(c[p]["new"]["over_95"][0] > 0 for p in PERIODS)
    return dict(more_than_before=first, not_fewer_in_a_period=second, over_luck_in_both=third, says="RATES_HELP_IF_LATE_IS_WORSE" if first and second and third else "RATES_DO_NOT_HELP")


def moments(tables, bars, atr, answer, note, week):
    """At the moments where the rate rule fires: how often does each model lean the right way, sure or not?"""
    gold, rate = np.log(bars.close.to_numpy(float)), -leads.seen(note, bars, "20min")
    fires = np.any([leads.lead(gold, rate, atr / bars.close.to_numpy(float), n) != 0 for n in leads.SPANS.values()], 0)
    out = {}
    for name, t in tables.items():
        row, up = t.row.to_numpy(), t.up.to_numpy()
        on = fires[row] & answer.known[row] & (answer.side[row] != 0) & (up != 0.5)
        right = ((up[on] > 0.5) == (answer.side[row[on]] > 0)).astype(float)
        out[name] = dict(bars=int(on.sum()), right=round(float(right.mean()), 4), right_95=evaluate.interval(right, week[row[on]]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--late", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    a.out.mkdir()
    began, cfg = time.time(), settings()
    bars, note = data.load(cfg.end), leads.outside("USB10Y_USD")
    atr = data.atr(bars)
    folds, taught, configs, rounds = list(purged_walk_forward(bars.time, cfg, pipeline.WARMUP)), {}, {}, {}
    for part, extra in (("WITHOUT", None), ("WITH", fields(bars, atr, note, pd.Timedelta("28D") if a.late else None))):
        names, answer, days = share(bars, cfg, extra)
        told, notes = [], []
        with pipeline.seated(a.workers) as pool:
            for n, (name, _, rows, said) in enumerate(pool.map(pipeline.one_fold, [(f, HOUR) for f in folds]), 1):
                told.append(rows)
                notes.append(dict(fold=name, **said))
                if n % 8 == 0:
                    print(part, "done", n, "of", len(folds), "seconds", round(time.time() - began), flush=True)
        taught[part], configs[part], rounds[part] = pd.concat(told, ignore_index=True), pipeline._SHARED["cfg"].as_dict(), {n["fold"]: n["rounds"] for n in notes}
    table, stored = taught["WITH"], taught["WITHOUT"]
    table.to_parquet(a.out / "FORECASTS_1h.parquet")
    stored.to_parquet(a.out / "FORECASTS_1h_WITHOUT.parquet")
    year, week, result = bars.time.dt.year.to_numpy(), when(bars.time).week, dict(plan=__doc__, late=a.late, folds=len(folds), config=configs, rounds=rounds, against_the_same_without={})
    for v in ("BOTH", "LIGHTGBM", "CATBOOST"):
        new, old = (t[t.version == v] for t in (table, stored))
        model.need(np.array_equal(new.row, old.row), "ROWS")
        result["against_the_same_without"][v] = compare(hits(new, answer, year), hits(old, answer, year), week)
    both = {k: t[t.version == "BOTH"] for k, t in (("new", table), ("old", stored))}
    result["verdict"] = verdict(result["against_the_same_without"]["BOTH"])
    result["every_bar_auc"] = {k: round(pipeline.auc(t.up.to_numpy()[ok], answer.side[t.row.to_numpy()[ok]] > 0), 4) for k, t in both.items() for ok in [answer.side[t.row.to_numpy()] != 0]}
    result["when_the_rate_rule_fires"] = moments(both, bars, atr, answer, note, week)
    result["by_year"] = {k: hits(t, answer, year).groupby("year").over.agg(["size", "mean"]).round(4).to_dict("index") for k, t in both.items()}
    size, lost = (np.mean([n[k] for n in notes], 0) for k in ("shap", "missed"))
    result["fields"] = sorted((dict(field=f, shap=round(float(s), 4), missed=round(float(m) * 1e5, 2)) for f, s, m in zip(names, size, lost)), key=lambda d: -d["shap"])
    result["source"] = checked.code()
    result["forecasts_sha256"] = {f: hashlib.sha256((a.out / f).read_bytes()).hexdigest() for f in ("FORECASTS_1h.parquet", "FORECASTS_1h_WITHOUT.parquet")}
    result["seconds"] = round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for v, c in result["against_the_same_without"].items():
        for p, q in c.items():
            print(v, p, q)
    print(result["verdict"], result["every_bar_auc"], result["when_the_rate_rule_fires"], result["by_year"], sep="\n")
    print([(i, f["field"], f["shap"]) for i, f in enumerate(result["fields"], 1) if f["field"].startswith("rate_")], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
