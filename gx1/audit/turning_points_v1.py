"""Does the direction model turn at tops and bottoms? Description from stored forecasts, nothing is fitted.

The user, 26 December 2026: 4000 to 4100 and back to 4000 within an hour is first UP and then DOWN. The
target already says so, since it asks which side is reached first and is asked again at every bar. This page
shows how the calls do along such legs.
- A leg runs between turning points on M5 closes. A turning point is known when price has come back by the
  limit of the horizon, so legs are drawn with hindsight. Just after a turn the last move always points the
  wrong way, and just before a turn the right way. A coin is right half the time everywhere.
- ALONG means the call points to the end of the leg. That flatters calls late in a leg, when little of it is
  left. NEXT is therefore also shown: the call matches the side of the target reached first, decided rows only.
- FOLLOW calls the direction of the last hour.
- Every 15 minutes, 2018-2024, forecasts of all_fields_direction_study_v1. TRAIN years looked at before.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

PARTS = {"0-10": (-1, 0.1), "10-25": (0.1, 0.25), "25-50": (0.25, 0.5), "50-75": (0.5, 0.75), "75-100": (0.75, 1.01)}
VARIANTS, YEARS = ("BASE", "ALL", "TODAY", "MIX"), range(2018, 2025)


def turns(close, reach):
    """Bars of alternating tops and bottoms, each left behind by at least `reach` at the bar that proved it."""
    start = int(np.flatnonzero(np.isfinite(reach))[0])
    c, r, out, way, top, floor = close.tolist(), reach.tolist(), [], 0, start, start
    for i in range(start, len(c)):
        if way >= 0 and c[i] > c[top]:
            top = i
        if way <= 0 and c[i] < c[floor]:
            floor = i
        if way >= 0 and c[top] - c[i] >= r[i]:
            out.append(top)
            way, floor = -1, i
        elif way <= 0 and c[i] - c[floor] >= r[i]:
            out.append(floor)
            way, top = 1, i
    return np.array(out)


def along(close, t, rows):
    """For each row between two turns: inside or not, up leg or not, and the share of the leg already done."""
    leg = np.searchsorted(t, rows, side="right") - 1
    inside = (leg >= 0) & (leg < len(t) - 1)
    leg = np.clip(leg, 0, len(t) - 2)
    a, b = close[t[leg]], close[t[leg + 1]]
    return inside, b > a, (close[rows] - a) / np.where(b == a, 1, b - a)


def page(up, leg_up, done, use, side):
    def share(right, m):
        return round(100 * float(right[m].mean()), 1) if m.any() else None

    parts = {k: use & (done >= a) & (done < b) for k, (a, b) in PARTS.items()}
    return {k: dict(count=int(m.sum()), along_percent=share(up == leg_up, m), next_percent=share(up == (side > 0), m & (side != 0)))
            for k, m in {**parts, "all": use}.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction-study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    bars = run.load_tape()
    close, atr, result = bars.close.to_numpy(float), model.h1_atr(bars), {}
    with np.load(a.direction_study / "FORECASTS.npz") as z:
        f = {k: z[k] for k in z.files}
    row = f["row"]
    years = bars.time.dt.year.to_numpy()[row]
    follow = close[row] > close[np.maximum(row - model.HORIZON, 0)]
    for name in ("ONE_HOUR", "FOUR_HOURS", "ONE_DAY"):
        horizon, size = horizons.HORIZONS[name]
        side, resolved = (v[row] for v in horizons.first_reach(bars, horizon, size))
        inside, leg_up, done = along(close, turns(close, size * atr), row)
        use = inside & (years >= YEARS[0]) & (years <= YEARS[-1])
        result[name] = dict(FOLLOW=dict(every_row=page(follow, leg_up, done, use, side)))
        for v in VARIANTS:
            p, sure = f[f"{name}|{v}"], np.zeros(len(row), bool)
            for y in YEARS:
                here = years == y
                sure[here] = model.tier(p[here], model.cutoffs(p[(years == y - 1) & resolved])) >= 1
            result[name][v] = dict(every_row=page(p > 0.5, leg_up, done, use, side),
                                   surest_10_percent=page(p > 0.5, leg_up, done, use & sure, side))
        for v, pages in result[name].items():
            for k, d in pages.items():
                print(f"{name:11}{v:7}{k:18}along", [q["along_percent"] for q in d.values()], "next", [q["next_percent"] for q in d.values()], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, source_sha256=run.sha(Path(__file__).read_bytes()), forecasts_sha256=run.sha((a.direction_study / "FORECASTS.npz").read_bytes()),
        result=result), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
