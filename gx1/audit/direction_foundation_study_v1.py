"""Does the new foundation help the same model? Old fields, new fields, and new fields with one model per session.

PLAN, fixed before any score was read:
- Same tree settings, tape, target, yearly walk-forward, limits and hit rules as run_selective_direction_v1.
- TREES: the 61 fields. FOUNDATION: 61 + the fields in direction_foundation_v1. SESSION: the same
  fields, but a separate model per UTC session (22-06, 06-12, 12-22). LINES: FOUNDATION plus M5
  trendlines with a 96-bar window instead of 16. RULE: side of the M5 EMA200.
- Primary: FOUNDATION against TREES in the surest 10 percent, paired week-block interval above zero,
  and no period below TREES. SESSION and LINES are secondary. The 12-22 session is reported by itself.
- The new fields were designed after looking at these same years, so this is development evidence.
- 2025-2026H1 is reused DEV. No TEST, M1, external data, orders or economics.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from gx1.audit import long_history_banks_v1 as banks
from gx1.audit import long_history_report_v1 as report
from gx1.features import direction_foundation_v1 as foundation
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

WORKERS = 6


def per_session(x, side, years, part):
    """Each session's model learns and forecasts only its own bars."""
    pieces = [run.walk_forward(x, np.where(part == i, side, 0).astype(np.int8), years, WORKERS) for i in range(3)]
    out = {}
    for y in run.YEARS:
        rows = pieces[0][y][0]
        out[y] = rows, np.choose(part[rows], [p[y][1] for p in pieces])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began = time.time()
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, part = bars.time.dt.year.to_numpy(), report.session(bars)
    week = (model.clock(bars) // 10**9 // 86400 + 3) // 7
    week = week - week.min()
    old, new = model.features(bars), foundation.fields(bars)
    both = np.concatenate([old.to_numpy(), new.to_numpy()], 1)
    forecasts = {"TREES": run.walk_forward(old.to_numpy(), side, years, WORKERS)}
    print("trees", round(time.time() - began), flush=True)
    forecasts["FOUNDATION"] = run.walk_forward(both, side, years, WORKERS)
    print("foundation", round(time.time() - began), flush=True)
    lines = foundation.m5_lines(bars, WORKERS)
    print("lines built", round(time.time() - began), flush=True)
    forecasts["LINES"] = run.walk_forward(np.concatenate([both, lines.to_numpy()], 1), side, years, WORKERS)
    print("lines", round(time.time() - began), flush=True)
    forecasts["SESSION"] = per_session(both, side, years, part)
    print("session", round(time.time() - began), flush=True)
    forecasts["RULE"] = report.rule(bars, forecasts["TREES"])
    result = dict(plan=__doc__, chosen={}, new_fields=list(new.columns),
                  source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, foundation.__file__, model.__file__))},
                  result=banks.summary(forecasts, side, resolved, years, week),
                  sessions=report.by_session(forecasts, side, resolved, years, part), seconds=round(time.time() - began))
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", rows=np.concatenate([forecasts["TREES"][y][0] for y in run.YEARS]),
             **{k: np.concatenate([f[y][1] for y in run.YEARS]) for k, f in forecasts.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(result, indent=1) + "\n").encode())
    report.show(result)


if __name__ == "__main__":
    main()
