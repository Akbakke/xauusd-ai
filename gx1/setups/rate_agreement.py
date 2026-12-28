"""Do sure calls get better when ten-year notes point the same way? One test on 2012-2015, years neither part was tried on.

    python -m gx1.setups.rate_agreement --out NEW_FOLDER [--workers 8]

The model is MOVE on one hour from version 3, unchanged and without rate fields, learned again every other month on everything
since 2010. The rate rule is `lead` from track 2, unchanged: the 15-minute rule, or the 30-minute one when that is silent.
Both were made on 2016-June 2026. The gold prices of 2012-2015 have taught later models, but have judged neither of the two.

AGREEMENT, surest 10 percent, every call judged by where the price stood an hour later, whole weeks drawn, 95 percent intervals:
HELPS       calls where the rule points the same way are over luck, and beat the other sure calls, both intervals above zero
NO_HELP     they do not beat the other sure calls
UNCLEAR     anything between, or fewer than 200 such calls
RULE, each of the two by itself as in track 2 (limits 1.0 H1 ATR, two hours, two hours apart, luck is same month, hour and side):
REPEATS     over luck, 97.5 percent interval above zero
GONE        not over luck
UNCLEAR     anything between
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.gbdt import data, evaluate, labels, pipeline
from gx1.gbdt.config import Horizon
from gx1.gbdt.splits import purged_walk_forward
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.setups import leads, market, rate_model, rules
from gx1.setups import setup_scanner as scan

OLDER = Path("/home/andre2/GX1_DATA/research/OANDA_NOTES_M5_2011_2015/USB10Y_USD_M5.parquet")
YEARS, LEAST = (2012, 2015), 200


def settings():
    return replace(rate_model.settings(), first_test=f"{YEARS[0]}-01-01", end=f"{YEARS[1] + 1}-01-01")


def notes(end):
    """Older and newer note closes in one row, by the end of the bar."""
    old = pd.read_parquet(OLDER, columns=["time", "close"])
    old = pd.Series(np.log(old.close.to_numpy(float)), pd.DatetimeIndex(old.time) + leads.FIVE)
    both = pd.concat([old, leads.outside("USB10Y_USD")])
    model.need(both.index.is_unique and both.index.is_monotonic_increasing, "NOTE_TIMES")
    return both[both.index <= pd.Timestamp(end, tz="UTC")]


def rate_rule(bars, atr, note):
    close = bars.close.to_numpy(float)
    gold, rate = np.log(close), -leads.seen(note, bars, "20min")
    return {k: leads.lead(gold, rate, atr / close, n) for k, n in leads.SPANS.items()}


def joined(rule):
    return np.where(rule["15m"] != 0, rule["15m"], rule["30m"])


def agreement(table, answer, way, year, week):
    """The three groups of sure calls, and the gap between those that agree and all the others."""
    t = table[answer.known[table.row.to_numpy()]]
    row, call = t.row.to_numpy(), t.top10.to_numpy()
    side = answer.side[row]
    right, luck = (call == side).astype(float), evaluate.luck(call, side, year[row])
    sure = (call != 0) & (side != 0)
    group = dict(same=sure & (way[row] == call), against=sure & (way[row] == -call), silent=sure & (way[row] == 0), others=sure & (way[row] != call), sure=sure)
    out = {}
    for k, on in group.items():
        out[k] = dict(calls=int(on.sum()))
        if on.any():
            over = (right - luck)[on]
            out[k] |= dict(right=round(float(right[on].mean()), 4), over=round(float(over.mean()), 4), over_95=evaluate.interval(over, week[row][on]), moved=round(float((call * answer.move[row])[on].mean()), 4),
                           years={int(y): [int((year[row][on] == y).sum()), round(float(over[year[row][on] == y].mean()), 4)] for y in np.unique(year[row][on])})
    if group["same"].any() and group["others"].any():
        out["gap"] = evaluate.gap(*(((right - luck)[group[k]], np.flatnonzero(group[k])) for k in ("same", "others")), week[row], 95.0)
    return out


def says_agreement(a):
    if a["same"]["calls"] < LEAST:
        return "UNCLEAR"
    if a["gap"]["points"] <= 0:
        return "NO_HELP"
    return "HELPS" if a["gap"]["low"] > 0 and a["same"]["over_95"][0] > 0 else "UNCLEAR"


def alone(bars, atr, rule, year, week):
    """Track 2 again on these years."""
    known = labels.can_be_followed(bars, atr, max(n for _, n in scan.RACES.values())) & (year >= YEARS[0]) & (year <= YEARS[1])
    cell = pd.factorize(year * 10000 + bars.time.dt.month.to_numpy() * 100 + market.read(bars).ny // 60)[0]
    reach, length = leads.RACES[leads.MAIN]
    way, out = labels.direction(bars, atr, Horizon(length, reach)), {}
    for k, side in rule.items():
        row = rules.cooled(np.where(known, side, 0), scan.COOLDOWN)
        over, right = np.zeros(len(row)), np.zeros(len(row))
        for s in (1, -1):
            hit = np.where(known, np.where(way.later == 0, 0.5, way.later == s), 0.0)
            here = side[row] == s
            right[here], over[here] = hit[row[here]], (hit - scan.usual(hit, cell, known))[row[here]]
        low, high = evaluate.interval(over, week[row], draws=20000, percent=97.5)
        out[k] = dict(events=len(row), right=round(float(right.mean()), 4), over=round(float(over.mean()), 4), over_975=(low, high), says="REPEATS" if low > 0 else "GONE" if over.mean() <= 0 else "UNCLEAR",
                      years={int(y): [int((year[row] == y).sum()), round(float(over[year[row] == y].mean()), 4)] for y in np.unique(year[row])})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    a.out.mkdir()
    began, cfg = time.time(), settings()
    bars = data.load(cfg.end)
    atr, note = data.atr(bars), notes(cfg.end)
    rule = rate_rule(bars, atr, note)
    _, answer, days = rate_model.share(bars, cfg, None)
    with pipeline.seated(a.workers) as pool:
        told = [rows for _, _, rows, _ in pool.map(pipeline.one_fold, [(f, rate_model.HOUR) for f in purged_walk_forward(bars.time, cfg, pipeline.WARMUP)])]
    table = pd.concat(told, ignore_index=True)
    table.to_parquet(a.out / "FORECASTS_1h.parquet")
    year, week = bars.time.dt.year.to_numpy(), (days // 7).astype(int)
    here = (year >= YEARS[0]) & (year <= YEARS[1])
    result = dict(plan=__doc__, config=cfg.as_dict(), bars=int(here.sum()), fresh_note=round(float(np.isfinite(leads.seen(note, bars, "20min"))[here].mean()), 4), rule_speaks=round(float((joined(rule) != 0)[here].mean()), 4))
    result["agreement"] = {v: agreement(g, answer, joined(rule), year, week) for v, g in table.groupby("version")}
    result["rule_alone"] = alone(bars, atr, rule, year, week)
    result["verdict"] = dict(agreement=says_agreement(result["agreement"]["BOTH"]), rule={k: v["says"] for k, v in result["rule_alone"].items()})
    result["source"] = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, leads.__file__, rate_model.__file__, pipeline.__file__)}
    result["notes_sha256"], result["forecasts_sha256"] = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (OLDER, a.out / "FORECASTS_1h.parquet"))
    result["seconds"] = round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("plan", "config", "source")}, indent=1))


if __name__ == "__main__":
    main()
