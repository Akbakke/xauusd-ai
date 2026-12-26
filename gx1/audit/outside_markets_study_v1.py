"""Do dollar, yen, US ten-year notes, silver and S&P 500 help the same tree model call gold's direction?

PLAN, fixed before any score was read:
- Same tree settings, tape, target, yearly walk-forward, limits and hit rules as run_selective_direction_v1.
- TREES: the 61 fields (forecasts saved by long_history_banks_v1). OUTSIDE: 61 + the 26 fields of
  outside_markets_v1. SHAM: the same 26 fields with the other markets delayed 28 days, which shows what
  26 extra columns without information do. ALONE: the 26 fields and the clock, without the 61.
- Primary: OUTSIDE beats TREES in the surest 10 percent with a paired week-block interval above zero,
  no period below TREES, and more hits than SHAM.
- Outside prices are hourly and 0-55 minutes old, so a failure does not rule out faster lead and lag.
- 2025-2026H1 is reused DEV. No TEST, no change to any active profile, orders or economics.
- Operator decision 26 December 2026: "Ja, test det".
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import long_history_banks_v1 as banks
from gx1.audit import long_history_report_v1 as report
from gx1.features import outside_markets_v1 as outside
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

WORKERS = 7
DELAY = pd.Timedelta("28D")
CLOCK = ["hs", "hc", "dow"]


def verdict(result):
    gap, spans = result["OUTSIDE"]["minus_TREES"]["surest_10_percent"], ("all", *run.PERIODS)
    hits = {k: result[k]["surest_10_percent"]["all"]["hit_percent"] for k in ("OUTSIDE", "SHAM")}
    checks = dict(above_trees_with_interval=gap["all"]["week_block_95"][0] > 0,
                  no_period_below_trees=all(gap[k]["difference"] >= 0 for k in spans),
                  above_sham=hits["OUTSIDE"] > hits["SHAM"])
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began = time.time()
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, part = bars.time.dt.year.to_numpy(), report.session(bars)
    week = (model.clock(bars) // 10**9 // 86400 + 3) // 7
    week = week - week.min()
    loaded = {k: outside.load(v) for k, v in outside.MARKETS.items()}
    others = {k: v[0] for k, v in loaded.items()}
    old, new, sham = model.features(bars), outside.fields(bars, others), outside.fields(bars, others, DELAY)
    print("fields", new.shape, round(time.time() - began), flush=True)
    with np.load(a.banks / "FORECASTS.npz") as z:
        rows, trees = z["rows"], z["TREES"]
    forecasts = {"TREES": {y: (rows[years[rows] == y], trees[years[rows] == y]) for y in run.YEARS}}
    for name, x in (("OUTSIDE", (old, new)), ("SHAM", (old, sham)), ("ALONE", (old[CLOCK], new))):
        forecasts[name] = run.walk_forward(np.concatenate([v.to_numpy() for v in x], 1), side, years, WORKERS)
        model.need(all(np.array_equal(forecasts[name][y][0], forecasts["TREES"][y][0]) for y in run.YEARS), "SAME_ROWS")
        print(name, round(time.time() - began), flush=True)
    result = banks.summary(forecasts, side, resolved, years, week)
    out = dict(plan=__doc__, chosen={}, new_fields=list(new.columns), panel_sha256={k: v[1] for k, v in loaded.items()},
               source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, outside.__file__, model.__file__))},
               missing_percent={k: round(100 * float(v), 2) for k, v in new[years >= 2010].isna().mean().items()},
               verdict=verdict(result), result=result,
               sessions=report.by_session(forecasts, side, resolved, years, part), seconds=round(time.time() - began))
    a.out.mkdir(parents=True, exist_ok=False)
    run.publish(a.out / "RESULT.json", (json.dumps(out, indent=1) + "\n").encode())
    np.savez(a.out / "FORECASTS.npz", rows=rows, **{k: np.concatenate([f[y][1] for y in run.YEARS]) for k, f in forecasts.items()})
    report.show(out)
    print("verdict", out["verdict"])


if __name__ == "__main__":
    main()
