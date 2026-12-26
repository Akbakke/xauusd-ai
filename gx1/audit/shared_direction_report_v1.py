"""Judge the shared network against the tree model and the yearly fresh TRANSFORMER on identical rows.

PLAN, fixed before any score of the shared network was read:
- SHARED is primary. Two seeds are averaged, as for TRANSFORMER.
- Success: more hits than TREES and TRANSFORMER in the surest 10 percent, paired week-block interval
  above zero against TREES, and no period (2016-21, 2022-24, 2025-26H1) below TREES.
- TREES+SHARED is the equal blend, each divided by its 2015 spread. PLAIN and LARGE are description.
- 2025-2026H1 is reused DEV, so success here is not confirmation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gx1.audit import long_history_banks_v1 as banks
from gx1.audit import long_history_report_v1 as earlier
from gx1.audit import shared_direction_network_v1 as shared
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

TIERS = (("every_bar", 0), ("surest_10_percent", 1), ("surest_2_percent", 2))
SEEDS = (1, 2)


def load(folders, variant):
    """Mean of the seeds per year. A year saved twice (restart) must be identical, and all years must exist."""
    import torch

    found, bind = {}, set()
    for folder in folders:
        for path in folder.glob(f"{variant}_*.pt"):
            seed, year = map(int, path.stem.split("_")[1:])
            s = torch.load(path, map_location="cpu", weights_only=True)
            bind.add((s["bind"]["source"], s["bind"]["passes"], s["bind"]["first"]))
            rows, p = s["rows"].numpy(), s["p"].numpy()
            if (seed, year) in found:
                shared.need(np.array_equal(p, found[seed, year][1]), "TWO_VERSIONS")
            found[seed, year] = rows, p
    shared.need(len(bind) == 1 and set(found) == {(s, y) for s in SEEDS for y in run.YEARS}, "INCOMPLETE_" + variant)
    return {y: (found[SEEDS[0], y][0], np.mean([found[s, y][1] for s in SEEDS], axis=0)) for y in run.YEARS}


def verdict(result):
    page, spans = result["SHARED"], ("all", *run.PERIODS)
    gap = page["minus_TREES"]["surest_10_percent"]
    checks = dict(above_trees_with_interval=gap["all"]["week_block_95"][0] > 0,
                  no_period_below_trees=all(gap[k]["difference"] >= 0 for k in spans),
                  above_transformer=page["minus_TRANSFORMER"]["surest_10_percent"]["all"]["difference"] > 0)
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--networks", type=Path, nargs="+", required=True)
    parser.add_argument("--shared", type=Path, nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", default=["SHARED"], choices=list(shared.VARIANTS))
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, week = bars.time.dt.year.to_numpy(), (model.clock(bars) // 10**9 // 86400 + 3) // 7
    week = week - week.min()
    with np.load(a.banks / "FORECASTS.npz") as z:
        rows, trees = z["rows"], z["TREES"]
    f = {"TREES": {y: (rows[years[rows] == y], trees[years[rows] == y]) for y in run.YEARS}}
    f["TRANSFORMER"], chosen = earlier.pick(earlier.load(a.networks, "TRANSFORMER", side), side)
    f.update({v: load(a.shared, v) for v in a.variants})
    for name in f:
        shared.need(all(np.array_equal(f[name][y][0], f["TREES"][y][0]) for y in run.YEARS), "SAME_ROWS")
    f["TREES+SHARED"] = banks.blend(f["TREES"], f["SHARED"])
    result = banks.summary(f, side, resolved, years, week)
    for name in (*a.variants, "TREES+SHARED"):
        result[name]["minus_TRANSFORMER"] = {
            t: {k: banks.paired(f[name], f["TRANSFORMER"], side, resolved, years, week, level, s)
                for k, s in {"all": (2016, 2026), **run.PERIODS}.items()} for t, level in TIERS}
    sessions = earlier.by_session(f, side, resolved, years, earlier.session(bars))
    out = dict(plan=__doc__, inputs=[str(p) for p in (a.banks, *a.networks, *a.shared)], chosen=chosen,
               verdict=verdict(result), result=result, sessions=sessions)
    run.publish(a.out, (json.dumps(out, indent=1) + "\n").encode())
    earlier.show(out | dict(chosen=dict(TRANSFORMER=chosen)))
    print("verdict", out["verdict"])


if __name__ == "__main__":
    main()
