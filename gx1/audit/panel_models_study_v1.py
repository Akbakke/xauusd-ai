"""Do other kinds of models add anything to the trees on eleven markets? No orders.

PLAN, fixed before any result was read. The user, 26 December 2026: also try other models and other training. Same 56
fields, target, rows, yearly forecasts and trading rule as the chosen bot (TOGETHER, 12 hours, K 3).
- LINEAR: ridge regression. NET: a neural network with 128 and 64 units, eight passes, mean of two seeds. Both see every
  moment as it is and upside down, all years since 2010. No setting is tuned.
- ALL: the plain mean of the stored trees, LINEAR and NET.
- ALL replaces the trees only when its correlation with the outcome is higher by an amount with a 95 percent interval
  above zero over four-week blocks, and Sharpe is higher in 2016-2021 and in 2022-2026H1. Otherwise the trees stay.
- A transformer was written too, but the run guard has not admitted it to the graphics card, so it was not run.
- Reused years. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import run_selective_direction_v1 as run

KINDS = ("LINEAR", "NET 1", "NET 2")
_S = value._S


def ready(x, scale):
    return np.clip(np.nan_to_num(x / scale, nan=0, posinf=0, neginf=0), -5, 5).astype("float32")


def _fit(job):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    kind, year = job
    xs, ys, out = [], [], {}
    for d in _S["data"].values():
        r = value.fit_rows(d, check.HOURS, year)
        r = r[d["years"][r] >= 2010]
        xs.append(d["x"][r]), ys.append(value.target(d, check.HOURS)[r])
    x, y = np.concatenate(xs), np.concatenate(ys)
    scale = np.nanstd(x, 0) + 1e-6
    both, goal = np.concatenate([ready(x, scale), ready(value.turned(x), scale)]), np.r_[y, -y].astype("float32")
    model = Ridge(alpha=1000.0) if kind == "LINEAR" else MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1.0, batch_size=2048, learning_rate_init=5e-4, max_iter=8, random_state=int(kind[-1]))
    model.fit(both, goal)
    for m, d in _S["data"].items():
        r = np.flatnonzero(d["years"] == year)
        out[m] = r, (model.predict(ready(d["x"][r], scale)) - model.predict(ready(value.turned(d["x"][r]), scale))) / 2
    return out


def link(p, q, data):
    """Correlation with the outcome for p and q, and the 95 percent interval of the difference over four-week blocks."""
    y, a, b, w = [], [], [], []
    for m, d in data.items():
        t = value.target(d, check.HOURS)
        on = (d["years"] >= 2016) & np.isfinite(t)
        y.append(t[on]), a.append(p[m][on]), b.append(q[m][on]), w.append(d["now"][on] // (28 * 86400 * 10**9))
    y, a, b, w = map(np.concatenate, (y, a, b, w))
    _, w = np.unique(w, return_inverse=True)
    part = {k: np.bincount(w, v) for k, v in dict(ay=a * y, by=b * y, aa=a * a, bb=b * b, yy=y * y).items()}
    draw = np.random.default_rng(16).integers(0, w.max() + 1, (5000, w.max() + 1))
    s, whole = {k: v[draw].sum(1) for k, v in part.items()}, {k: float(v.sum()) for k, v in part.items()}
    gap = s["by"] / np.sqrt(s["bb"] * s["yy"]) - s["ay"] / np.sqrt(s["aa"] * s["yy"])
    return dict(trees=round(whole["ay"] / np.sqrt(whole["aa"] * whole["yy"]), 4), this=round(whole["by"] / np.sqrt(whole["bb"] * whole["yy"]), 4), gain_95=[round(float(v), 4) for v in np.percentile(gap, [2.5, 97.5])])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of PANEL_VALUE_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, fork = time.time(), multiprocessing.get_context("fork")
    with fork.Pool(value.WORKERS) as pool:
        data = dict(zip(mp.MARKETS, pool.map(value.prepare, mp.MARKETS, chunksize=1)))
    extra = value.together(data)
    for m, d in data.items():
        d["x"] = np.concatenate([d["x"], extra[m]], 1)
    _S.update(data=data, columns=data["XAU_USD"]["columns"])
    jobs, made = [(k, y) for k in reversed(KINDS) for y in reversed(value.YEARS)], {k: {m: np.zeros(len(d["years"])) for m, d in data.items()} for k in KINDS}
    with fork.Pool(value.WORKERS) as pool:
        for (kind, _), got in zip(jobs, pool.imap(_fit, jobs, chunksize=1)):
            for m, (r, p) in got.items():
                made[kind][m][r] = p
    print("trained", round(time.time() - began), flush=True)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        trees = {m: z[f"{check.INPUTS}|{check.HOURS}|{m}"].astype(float) for m in data}
    net = {m: (made["NET 1"][m] + made["NET 2"][m]) / 2 for m in data}
    arms, result, saved = dict(TREES=trees, LINEAR=made["LINEAR"], NET=net, ALL={m: (trees[m] + net[m] + made["LINEAR"][m]) / 3 for m in data}), {}, {}
    for name, p in arms.items():
        day = check.by_day({m: check.bot(d, p[m], 2016, 2026)[1] for m, d in data.items()}, data).sum(axis=1)
        saved[name] = day
        result[name] = {f"{x}-{y}": value.stats(day, (x, y)) for x, y in (value.PICK, value.CHECK, (2025, 2026))}
        result[name].update(link=link(trees, p, data), typical_size=round(float(np.mean([np.abs(p[m][d["years"] >= 2016]).mean() for m, d in data.items()])), 4))
        print(name, result[name], flush=True)
    new, old = result["ALL"], result["TREES"]
    result["replaces"] = bool(new["link"]["gain_95"][0] > 0 and all(new[k]["sharpe"] > old[k]["sharpe"] for k in ("2016-2021", "2022-2026")))
    print("REPLACES", result["replaces"], "seconds", round(time.time() - began))
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **{f"{k}|{m}": p.astype("float32") for k in KINDS for m, p in made[k].items()})
    pd.DataFrame(saved).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, check.__file__, value.__file__, mp.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
