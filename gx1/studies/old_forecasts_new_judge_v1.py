"""The forecasts we already have, in front of the new judge. Nothing is learned and no setting is chosen here.

    python -m gx1.studies.old_forecasts_new_judge_v1 --out NEW_FILE.json

Every call is the one its own run stored, on the bars it was made for. Only the judgement is new: the mean move the called way from
the next open, in H1 ATR, without gold's own rise and after the spread. The years are used many times, so this is no proof of anything.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.gbdt import data, pipeline
from gx1.gbdt.config import Config, Horizon
from gx1.judge import net_move as judge
from gx1.labels import net_move

RUNS = Path("/home/andre2/GX1_RUNS")
HORIZONS = {"15m": 3, "30m": 6, "1h": 12, "2h": 24, "4h": 48}
MOVE = {"version 3": ("GBDT_V3_0M_MOVE_20261227_001", ("1h", "4h")), "version 4": ("GBDT_V4_0M_MOVE_20261227_001", ("30m", "2h")), "version 8, with notes, from 2018": ("GBDT_V8_RATES_20261228_001", ("1h",))}


def stored():
    """Name, horizon, bar numbers of its own time, and calls."""
    for name, (folder, horizons) in MOVE.items():
        for h in horizons:
            t = pd.read_parquet(RUNS / folder / f"FORECASTS_{h}.parquet", columns=["version", "row", "top10"], filters=[("version", "==", "BOTH")])
            yield f"{name}, surest 10 %", h, t.row.to_numpy(), t.top10.to_numpy()
    for h in ("15m", "30m", "1h", "4h"):
        t = pd.read_parquet(RUNS / "GBDT_V10_CLOSE_20261229_001/PART_0.4.parquet", columns=["row", "top10"], filters=[("version", "==", "BOTH"), ("horizon", "==", h)])
        yield "version 10, surest 10 %", h, t.row.to_numpy(), t.top10.to_numpy()
    t = pd.read_parquet(RUNS / "GBDT_V11_GATES_20261229_001/GATES.parquet")
    b, c, green = t.B_top20.to_numpy(), t.C_top20.to_numpy(), t.green.to_numpy()
    for h in ("1h", "4h"):
        yield "version 11, all three gates open", h, t.row.to_numpy(), np.where(green & (b == c), c, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bars = data.load(Config.end)
    atr, at = data.atr(bars), judge.when(bars.time)
    out, pages = {h: net_move.outcome(bars, atr, n) for h, n in HORIZONS.items()}, []

    def show(name, h, row, call):
        page = judge.judge(row, call, out[h], atr, at)
        pages.append(dict(model=name, horizon=h, **judge.verdict(page), periods=page))
        print(f"{name}, {h}: {judge.verdict(page)}")
        for period, p in page.items():
            print(f"    {period:12s} {judge.line(p)}")

    old = pipeline.today({h: out[h] for h in ("1h", "4h")}, bars, (0.10,))
    for h, t in old.items():
        t = t[at.year[t.row] >= 2016]
        show("version 2 of the selective model, surest 10 %", h, t.row.to_numpy(), t.top10.to_numpy())
    for name, h, rows, call in stored():
        now, there = data.same_bars(rows, bars)
        show(name, h, now[there], call[there])
    a.out.write_text(json.dumps(dict(plan=__doc__, horizons={h: Horizon(n, 0.0).bars for h, n in HORIZONS.items()}, results=pages), indent=1) + "\n")


if __name__ == "__main__":
    main()
