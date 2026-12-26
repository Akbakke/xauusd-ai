"""Freeze the eleven-market bot: trees, trading rule and size, taught on everything before 1 July 2026. Sends no orders.

The build first repeats the stored forecasts for 2026 with the same code, and stops if they differ.
`decide` gives the wanted position per market from closed hourly bars. It reads no prices itself.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import joblib
import numpy as np

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import run_selective_direction_v1 as run

RULE = dict(inputs=check.INPUTS, hours=check.HOURS, spreads_needed=check.MARGIN, no_opening_new_york_hours=[16, 17, 18], close_when="the expected move turns against the position",
            size="1 / (ATR14 of hourly log price * sqrt(23)) times scale", yearly_volatility_goal=check.GOAL)


def fit(data, last_row, first_year):
    """`last_row` gives the first forecast row of each market."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    xs, ys = [], []
    for m, d in data.items():
        at = np.arange(len(d["years"]))
        r = np.flatnonzero((at > mp.WARMUP) & (at < last_row[m] - check.HOURS - 24) & (at % value.THIN == 0) & (d["years"] >= first_year))
        xs.append(d["x"][r]), ys.append(value.target(d, check.HOURS)[r])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return HistGradientBoostingRegressor(**value.TREES).fit(np.concatenate([x, value.turned(x)]), np.r_[y, -y])


def expected(trees, x):
    """Expected move over twelve hours in units of ATR times the square root of the hours."""
    z = value.turned(x)
    return np.mean([(t.predict(x) - t.predict(z)) / 2 for t in trees], axis=0)


def load_data():
    with multiprocessing.get_context("fork").Pool(value.WORKERS) as pool:
        data = dict(zip(mp.MARKETS, pool.map(value.prepare, mp.MARKETS, chunksize=1)))
    extra = value.together(data)
    for m, d in data.items():
        d["x"] = np.concatenate([d["x"], extra[m]], 1)
    value._S.update(columns=data["XAU_USD"]["columns"])
    return data


def decide(trees, data, scale, first_year):
    """Share of the account wanted in each market after the last closed bar. Positive is bought."""
    out = {}
    for m, d in data.items():
        rows, p = np.flatnonzero(d["years"] >= first_year), np.zeros(len(d["years"]))
        p[rows] = expected(trees, d["x"][rows])
        side = check.bot(d, p, first_year, 9999)[0]
        i = len(side) - 1
        while i and side[i] and side[i - 1] == side[i]:
            i -= 1
        out[m] = float(side[-1] * scale / (d["atr"][i] * np.sqrt(23)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of PANEL_VALUE_STUDY")
    parser.add_argument("--checked", type=Path, required=True, help="folder of PANEL_BOT_CHECK")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, data = time.time(), load_data()
    start = {m: int(np.flatnonzero(d["years"] == 2026)[0]) for m, d in data.items()}
    again, worst = [fit(data, start, y) for y in (2010, 2021)], 0.0
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        for m, d in data.items():
            worst = max(worst, float(np.abs(expected(again, d["x"][start[m]:]) - z[f"{check.INPUTS}|{check.HOURS}|{m}"][start[m]:]).max()))
    mp.need(worst < 1e-6, "FORECASTS_NOT_REPEATED")
    trees = [fit(data, {m: len(d["years"]) for m, d in data.items()}, y) for y in (2010, 2021)]
    scale = json.loads((a.checked / "RESULT.json").read_text())["result"]["account"]["scale"]["2026"]
    a.out.mkdir(parents=True, exist_ok=False)
    joblib.dump(trees, a.out / "MODEL.joblib")
    back = joblib.load(a.out / "MODEL.joblib")
    x = data["XAU_USD"]["x"][-500:]
    mp.need((expected(back, x) == expected(trees, x)).all(), "SAVED_MODEL_DIFFERS")
    wanted = decide(back, data, scale, 2026)
    run.publish(a.out / "MANIFEST.json", (json.dumps(dict(
        name="PANEL_BOT_V1", rule=RULE, scale=scale, markets=list(mp.MARKETS), taught_before=str(mp.END), repeats_stored_2026_within=worst, model=run.sha((a.out / "MODEL.joblib").read_bytes()),
        panel={m: d["digest"] for m, d in data.items()}, orders=False, TEST_read=False, example_after_last_bar={m: round(v, 3) for m, v in wanted.items()},
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, check.__file__, value.__file__, mp.__file__))}), indent=1) + "\n").encode())
    print("repeats 2026 within", worst, "wanted after the last bar", {m: round(v, 3) for m, v in wanted.items()}, "seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
