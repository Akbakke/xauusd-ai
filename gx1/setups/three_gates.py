"""Three small models with one task each, and a plain rule: a call only when all three gates are open.

    python -m gx1.setups.three_gates --out NEW_FOLDER [--workers 8]

A  danger     will the price leave the next open by more than 1.8 H1 ATR within an hour, up or down? Sees only regime fields.
B  compass    close four hours later against the next open, in H1 ATR, learned from moves above 0.35. Sees only rates, H4, D1 and 50 days.
C  timing     close one hour later against the next open, in H1 ATR, learned from moves above 0.25. Sees only M5 to H1 structure.
A learns a yes or no. B and C learn the move itself with its sign, not only up or down. Moves beyond 3 H1 ATR are learned as 3.
No field is given to two models. The high and low in A contain its close as well, so the close needs no test of its own.

Each model is tuned by itself. Six settings of LightGBM and CatBoost walk forward from 2013, two months at a time, on everything
since 2010. For each test year the setting that was best in the three years before it is used: by AUC for A, and for B and C by how
closely forecast and move followed each other. Ranks of the two kinds are joined.
The rule, with limits from the three months before each test period: danger below its median, B and C both among their surest 20
percent (15 is shown beside it), and both the same way. Nothing is learned from how the three fit together.

The one demand, from gx1.judge.net_move, for all three gates at 20 percent, 1h and 4h:
EARNS_AFTER_SPREAD    the mean move the called way, without gold's own rise and after the spread, is above zero with a 95 percent
                      interval above zero, whole weeks drawn, both in 2016-June 2026 and in 2022-June 2026 alone
Told beside it, and decides nothing: the share of right calls, and whether the light does its work, in 2016-2021, 2022-2024 and 2025-June 2026:
WEEDS_OUT_BIG_LOSSES  among C's sure calls, losses above 2 H1 ATR are rarer behind a green light than a red one, in all three periods and by interval
GREEN_IS_WORTH_MORE   the same calls go further the called way behind a green light, in all three periods and by interval
"""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked
from gx1.features import new_york
from gx1.gbdt import data, evaluate, importance, labels, pipeline
from gx1.gbdt.config import Config, Horizon
from gx1.gbdt.models import Ranks, Trees
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge import net_move as rule
from gx1.labels.net_move import outcome, target
from gx1.setups import leads, rate_agreement, rate_model

HOUR, FOUR = 12, 48
DANGER, BIG = 1.8, 2.0  # H1 ATR
CLEAR = {"B": 0.35, "C": 0.25}
LENGTH = {"A": HOUR, "B": FOUR, "C": HOUR}
SUREST = {"top20": 0.20, "top15": 0.15}
PERIODS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}  # of the light
LOOK_BACK = 3  # years of forecasts that choose the setting
MOST_ROWS = 80000
MONOLITH = Path("/home/andre2/GX1_RUNS/GBDT_V10_CLOSE_20261229_001/PART_0.4.parquet")
SETTINGS = {f"{size}_{brake}": (depth, leaves, least, pull) for size, depth, leaves in (("small", 3, 7), ("medium", 4, 15), ("large", 6, 31)) for brake, least, pull in (("loose", 200, 10.0), ("tight", 1500, 200.0))}
FIFTY = 50 * 276
_SHARED = {}


@dataclass(frozen=True)
class Task:
    x: np.ndarray
    z: np.ndarray  # upside down, or None: danger has no up and down
    names: list
    y: np.ndarray  # 1 or 0 for danger, else the move in H1 ATR, cut at 3. NaN where not known
    learn: np.ndarray  # rows it may learn from
    known: np.ndarray


# ---- fields -------------------------------------------------------------------------------------------------------------

def wilder(group, high, low, close):
    """ATR14 per group of bars, in the order they come."""
    g = pd.DataFrame(dict(h=high, l=low, c=close)).groupby(group).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    prev = g.c.shift()
    span = pd.concat([g.h - g.l, (g.h - prev).abs(), (g.l - prev).abs()], axis=1).max(axis=1)
    return span.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


def daily_atr(bars):
    """Of the last trading day that had ended. A day ends 17:00 in New York."""
    day = new_york.trading_day(bars.time)
    return np.r_[np.nan, wilder(day, bars.high.to_numpy(float), bars.low.to_numpy(float), bars.close.to_numpy(float))][day]


def quarter_atr(bars):
    """Of the last M15 bar that had closed when the M5 bar closed."""
    quarter = pd.factorize(bars.time.dt.floor("15min"))[0]
    last = bars.time.dt.minute.to_numpy() % 15 == 10
    return np.r_[np.nan, wilder(quarter, bars.high.to_numpy(float), bars.low.to_numpy(float), bars.close.to_numpy(float))][quarter + last]


def danger_fields(bars, atr):
    """Regime only: how wild the last bars are against the last hours and days, unusual volume, New York clock and weekday."""
    minute = new_york.minute(bars.time)
    volume = bars.volume.astype(float)
    x = dict(m15_over_h1=np.log(quarter_atr(bars) / atr), h1_over_d1=np.log(atr / daily_atr(bars)))
    for name, n in (("volume_5m", 1), ("volume_1h", 12), ("volume_4h", 48)):
        now = volume.rolling(n).sum()
        usual = now.groupby(minute).transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())  # same time of day, last 20 days
        x[name] = np.log(now / usual)
    x.update(ny_sin=np.sin(minute * np.pi / 720), ny_cos=np.cos(minute * np.pi / 720), ny_minute=minute, weekday=new_york.weekday(bars.time))
    return pd.DataFrame(x).replace([np.inf, -np.inf], np.nan)


def compass_fields(bars, base, note):
    """Ten-year yield moves, H4 and D1 trend, yesterday's high and low, and the place in the last 50 days."""
    close, high, low = (bars[k].astype(float) for k in ("close", "high", "low"))
    gold, rate, day = np.log(close.to_numpy()), -leads.seen(note, bars, "20min"), daily_atr(bars)
    x = base[[f"{k}_{t}" for t in ("h4", "d1") for k in ("ema20", "ema50", "ema200", "rsi", "donch")] + ["ret1380", "ret5520", "pdh", "pdl"]].copy()
    for name, n in (("1h", 12), ("4h", 48), ("1d", 276), ("5d", 1380), ("20d", 5520)):
        x[f"rate_{name}"] = leads.change(rate, n) / rate_model.usual(rate, n)
    weight, x["rate_link"] = leads.link(gold, rate, FOUR)
    x["rate_left_4h"] = (weight * leads.change(rate, FOUR) - leads.change(gold, FOUR)) * close.to_numpy() / day
    top, floor = high.rolling(FIFTY).max(), low.rolling(FIFTY).min()
    x["place_50d"], x["top_50d"], x["floor_50d"] = (close - floor) / (top - floor), (close - top) / day, (close - floor) / day
    x["move_50d"] = close.diff(FIFTY) / day / np.sqrt(50)
    return x.replace([np.inf, -np.inf], np.nan)


def timing_fields(bars, base, atr):
    """Distance to M15 and H1 averages, RSI, bar shapes, and the nearest tops and bottoms. No clock and no returns."""
    close, high, low = (bars[k].astype(float) for k in ("close", "high", "low"))
    x = base[[f"{k}_{t}" for t in ("m15", "h1") for k in ("ema20", "ema50", "ema200")] + [f"{k}_{t}" for t in ("m5", "m15", "h1") for k in ("rsi", "body", "clv", "rng", "donch")]].copy()
    for name, n in (("1h", 12), ("4h", 48)):
        x[f"top_{name}"], x[f"floor_{name}"] = (close - high.rolling(n).max()) / atr, (close - low.rolling(n).min()) / atr
    # the last turning point: highest or lowest of 13 bars, known when six bars have closed after it
    x["top_turn"] = (close - high.shift(6).where(high.shift(6) == high.rolling(13).max()).ffill()) / atr
    x["floor_turn"] = (close - low.shift(6).where(low.shift(6) == low.rolling(13).min()).ffill()) / atr
    return x.replace([np.inf, -np.inf], np.nan)


SAME, SHARES = ("rng_", "rate_link"), ("rsi_", "donch_", "clv_", "place_")


def turned(x):
    """The same moments with gold and rates upside down."""
    y = {}
    for k in x.columns:
        if k in ("pdh", "pdl"):
            y[k] = -x["pdl" if k == "pdh" else "pdh"]
        elif k.startswith(("top_", "floor_")):
            y[k] = -x[k.replace("top_", "floor_") if k.startswith("top_") else k.replace("floor_", "top_")]
        else:
            y[k] = x[k] if k.startswith(SAME) else 1 - x[k] if k.startswith(SHARES) else -x[k]
    return pd.DataFrame(y)


# ---- answers ------------------------------------------------------------------------------------------------------------

def reach(bars, atr, length=HOUR):
    """Farthest the price gets from the next open, up or down, within `length` bars, in H1 ATR."""
    known, start = labels.can_be_followed(bars, atr, length), bars.open.shift(-1)
    up, down = bars.high.shift(-length).rolling(length).max() - start, start - bars.low.shift(-length).rolling(length).min()
    return np.where(known, np.maximum(up, down) / np.where(known, atr, np.nan), np.nan)


def tasks(bars, atr, note):
    base = data.fields(bars)
    out = {k: outcome(bars, atr, n) for k, n in LENGTH.items()}
    far = reach(bars, atr)
    danger = np.where(np.isfinite(far), far > DANGER, np.nan)
    a = danger_fields(bars, atr)
    made = {"A": Task(a.to_numpy(np.float32), None, list(a.columns), danger, np.isfinite(far), np.isfinite(far))}
    for k, x in (("B", compass_fields(bars, base, note)), ("C", timing_fields(bars, base, atr))):
        size = out[k].size
        made[k] = Task(x.to_numpy(np.float32), turned(x).to_numpy(np.float32), list(x.columns), target(size), np.nan_to_num(np.abs(size)) > CLEAR[k], out[k].known)
    return made, {"1h": out["C"], "4h": out["B"]}, far


# ---- learning -----------------------------------------------------------------------------------------------------------

def settings(first_walk="2013-01-01", end="2026-07-01"):
    return replace(Config(), horizons={"1h": Horizon(HOUR, 0.0), "4h": Horizon(FOUR, 0.0)}, train_months=0, first_test=first_walk, end=end, patience=60)


def trees(cfg, name, moves=False):
    depth, leaves, least, pull = SETTINGS[name]
    return replace(cfg, target="MOVE" if moves else "SIDE", lightgbm=dict(cfg.lightgbm, learning_rate=0.05, max_depth=depth, num_leaves=leaves, min_child_samples=least, reg_lambda=pull, colsample_bytree=0.7),
                   catboost=dict(cfg.catboost, learning_rate=0.05, depth=depth, l2_leaf_reg=pull, rsm=0.7))


def one_fit(job):
    """One model with one setting in one round. Forecasts for every bar of the three months before the test, and of the test."""
    fold, part, name = job
    task = _SHARED["tasks"][part]
    cfg = trees(_SHARED["cfg"], name, task.z is not None)

    def pick(rows):
        rows = rows[task.learn[rows]]
        return rows[:: max(1, -(-len(rows) // MOST_ROWS))]

    def see(rows):
        y = task.y[rows]
        if task.z is None:
            return task.x[rows], y, np.ones(len(rows))
        return np.concatenate([task.x[rows], task.z[rows]]), np.r_[y, -y], np.ones(2 * len(rows))

    def score(model, rows):
        s = model.score(task.x[rows])
        return (s if task.z is None else (s - model.score(task.z[rows])) / 2).astype(np.float32)

    fit, tune, out = pick(fold.fit), pick(fold.tune), {}
    seen, ok = see(tune), task.known[fold.test]
    for kind in pipeline.KINDS:
        model = Trees(kind, cfg).fit(*see(fit), *seen)
        now = score(model, fold.test)
        some = np.linspace(0, len(seen[0]) - 1, 2000).astype(int)
        out[kind] = dict(before=score(model, fold.calibrate), now=now, rounds=int(model.rounds), skill=skill(now[ok], task.y[fold.test][ok], task.z is None), shap=importance.shap_share(model, seen[0][some], seen[2][some]))
    return out


def skill(now, y, danger):
    """AUC for a yes or no. For a move, the correlation of forecast and move: what a wrong side costs then counts by its size."""
    if danger:
        return evaluate.auc(now, y > 0)
    return float(np.corrcoef(now, y)[0, 1]) if np.std(now) > 0 else 0.0


def best_setting(told, years, year):
    """The setting with the best mean skill in the years before. `told` is {setting: skill per round}."""
    past = (years < year) & (years >= year - LOOK_BACK)
    if not past.any():
        raise RuntimeError(f"NOTHING_TO_CHOOSE_FROM {year}")
    return max(told, key=lambda k: np.mean(np.asarray(told[k])[past]))


def place(before, now):
    """Share of the three months before that was lower."""
    line = np.sort(before)
    return (np.searchsorted(line, now, "left") + np.searchsorted(line, now, "right")) / (2 * len(line))


def gates(fits, folds, made, first_test):
    """`fits` is {(round, part, setting): one_fit}. The rule, round by round."""
    years = np.array([int(f.name[:4]) for f in folds])
    score = {(p, k): {s: [fits[i, p, s][k]["skill"] for i in range(len(folds))] for s in SETTINGS} for p in made for k in pipeline.KINDS}
    chosen, tables, shap = {}, [], {p: [] for p in made}
    for i, fold in enumerate(folds):
        if fold.name < first_test:
            continue
        table = dict(row=fold.test.astype(np.int32))
        for part, task in made.items():
            known, sides = task.known[fold.calibrate], {"before": [], "now": []}
            for kind in pipeline.KINDS:
                name = chosen.setdefault(f"{part} {kind}", {}).setdefault(int(years[i]), best_setting(score[part, kind], years, years[i]))
                f = fits[i, part, name][kind]
                past = f["before"][known]
                scale = Ranks(past) if part != "A" else lambda s, past=past: place(past, s)
                sides["before"].append(scale(past))
                sides["now"].append(scale(f["now"]))
                shap[part].append(f["shap"])
            before, now = (np.mean(sides[k], 0) for k in ("before", "now"))
            if part == "A":
                table.update(danger=now.astype(np.float32), green=now < np.median(before))
            else:
                table[f"lean_{part}"] = (now - 0.5).astype(np.float32)
                for level, share in SUREST.items():
                    table[f"{part}_{level}"] = evaluate.calls(now, np.quantile(np.abs(before - 0.5), 1 - share))
        tables.append(pd.DataFrame(table))
    looks = {p: {f: round(float(s), 4) for f, s in sorted(zip(made[p].names, np.mean(v, 0)), key=lambda q: -q[1])} for p, v in shap.items()}
    return pd.concat(tables, ignore_index=True), chosen, looks


# ---- judging ------------------------------------------------------------------------------------------------------------

def combined(t, level):
    """What each gate adds. The last one is the rule."""
    b, c, green = t[f"B_{level}"].to_numpy(), t[f"C_{level}"].to_numpy(), t.green.to_numpy()
    both = np.where(b == c, c, 0)
    return {"C": c, "B": b, "A+C": np.where(green, c, 0), "A+B": np.where(green, b, 0), "B+C": both, "A+B+C": np.where(green, both, 0)}


def apart(row, call, known, length):
    """One call at a time: the next one waits until the time of the last one is over."""
    keep, last = np.zeros(len(row), bool), -(10**9)
    for i in np.flatnonzero((call != 0) & known[row]):
        if row[i] - last >= length:
            keep[i], last = True, row[i]
    return np.where(keep, call, 0)


def per_week(pages, row, at):
    for name, p in pages.items():
        a, b = {**rule.DEMANDS, **rule.SHOWN}[name]
        p["per_week"] = round(p["calls"] / len(np.unique(at.week[row][(at.year[row] >= a) & (at.year[row] <= b)])), 2)
    return pages


def light(row, call, green, size, year, week):
    """The sure calls of one hour behind green and red: how often they lose or win more than two H1 ATR, and how far they go."""
    ok = np.isfinite(size[row]) & (call != 0)
    row, way, green = row[ok], (call * np.nan_to_num(size[row]))[ok], green[ok]
    pages = {}
    for name, (a, b) in dict(all=(0, 9999), **PERIODS).items():
        here = (year[row] >= a) & (year[row] <= b)
        if not (here & green).any() or not (here & ~green).any():
            continue
        w, g, rows = way[here], green[here], np.arange(here.sum())
        lost = (w < -BIG).astype(float)
        one = {k: dict(calls=int(on.sum()), right=round(float((w[on] > 0).mean()), 4), big_loss=round(float(lost[on].mean()), 4), big_win=round(float((w[on] > BIG).mean()), 4), atr=round(float(w[on].mean()), 4)) for k, on in (("green", g), ("red", ~g))}
        gap = lambda v: evaluate.gap((v[g], rows[g]), (v[~g], rows[~g]), week[row][here], 97.5)  # noqa: B023, E731
        pages[name] = dict(**one, big_losses_stopped=round(float(lost[~g].sum() / max(lost.sum(), 1)), 4), calls_stopped=round(float((~g).mean()), 4), big_loss_gap=gap(lost), atr_gap=gap(w))
    return pages


def danger_page(t, far, size, year):
    """How well A sees the wild hours, before any direction is asked for."""
    row = t.row.to_numpy()
    ok = np.isfinite(far[row])
    row, danger, green = row[ok], t.danger.to_numpy()[ok], t.green.to_numpy()[ok]
    out = {}
    for name, (a, b) in dict(all=(0, 9999), **PERIODS).items():
        on = (year[row] >= a) & (year[row] <= b)
        if on.any():
            wild, big, g = far[row[on]] > DANGER, np.abs(np.nan_to_num(size[row[on]])) > BIG, green[on]
            out[name] = dict(bars=int(on.sum()), green=round(float(g.mean()), 4), auc=round(evaluate.auc(danger[on], wild), 4), wild_green=round(float(wild[g].mean()), 4), wild_red=round(float(wild[~g].mean()), 4),
                             big_green=round(float(big[g].mean()), 4), big_red=round(float(big[~g].mean()), 4))
    return out


def light_verdict(pages):
    parts = [pages.get(p) for p in PERIODS]
    whole = all(parts) and "all" in pages
    return dict(WEEDS_OUT_BIG_LOSSES=bool(whole and all(p["big_loss_gap"]["points"] < 0 for p in parts) and pages["all"]["big_loss_gap"]["high"] < 0),
                GREEN_IS_WORTH_MORE=bool(whole and all(p["atr_gap"]["points"] > 0 for p in parts) and pages["all"]["atr_gap"]["low"] > 0))


def judge_all(t, out, far, bars, atr):
    at, row = rule.when(bars.time), t.row.to_numpy()
    size = out["1h"].size
    result = dict(danger=danger_page(t, far, size, at.year), light={}, results={}, verdict={})
    for level in SUREST:
        result["light"][f"C {level}"] = light(row, t[f"C_{level}"].to_numpy(), t.green.to_numpy(), size, at.year, at.week)
        for name, call in combined(t, level).items():
            for h, length in (("1h", HOUR), ("4h", FOUR)):
                main_one = level == "top20" and name == "A+B+C"
                key = f"{h} {level} {name}"
                pages = {k: per_week(rule.judge(row, c, out[h], atr, at), row, at) for k, c in (("every", call), ("apart", apart(row, call, out[h].known, length))) if (c[out[h].known[row]] != 0).any()}
                result["results"][key] = pages
                if main_one:
                    result["verdict"][h] = rule.verdict(pages.get("every", {}))
    result["the_light"] = light_verdict(result["light"]["C top20"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--first-walk", default="2013-01-01")
    parser.add_argument("--first-test", default="2016-01-01")
    parser.add_argument("--end", default="2026-07-01")
    a = parser.parse_args()
    if a.end > Config.end:
        raise SystemExit("SEALED_PRICES")
    a.out.mkdir()
    began, cfg = time.time(), settings(a.first_walk, a.end)
    bars = data.load(cfg.end)
    atr = data.atr(bars)
    made, out, far = tasks(bars, atr, rate_agreement.notes(cfg.end))
    _SHARED.update(cfg=cfg, tasks=made)
    folds = list(purged_walk_forward(bars.time, cfg, pipeline.WARMUP))
    print("ready", round(time.time() - began), "rounds", len(folds), {k: (len(v.names), round(float(np.nanmean(v.y[v.learn])), 4), round(float(v.learn.mean()), 3)) for k, v in made.items()}, flush=True)
    keys = [(i, p, s) for i in range(len(folds)) for p in made for s in SETTINGS]
    fits = {}
    with pipeline.seated(a.workers) as pool:
        for key, told in zip(keys, pool.map(one_fit, [(folds[i], p, s) for i, p, s in keys])):
            fits[key] = told
            if len(fits) % 108 == 0:
                print("done", len(fits), "of", len(keys), "seconds", round(time.time() - began), flush=True)
    table, chosen, shap = gates(fits, folds, made, a.first_test)
    table.to_parquet(a.out / "GATES.parquet")
    np.savez_compressed(a.out / "SCORES.npz", **{f"{folds[i].name} {p} {s} {k} {w}": fits[i, p, s][k][w] for i, p, s in keys for k in pipeline.KINDS for w in ("before", "now")})
    result = dict(plan=__doc__, config=cfg.as_dict(), settings=SETTINGS, chosen=chosen, shap=shap, **judge_all(table, out, far, bars, atr))
    if a.first_test == "2016-01-01":  # version 10 behind the same light. Decides nothing
        old = pd.read_parquet(MONOLITH)
        old = old[(old.horizon == "1h") & (old.version == "BOTH")]
        now, there = data.same_bars(old.row, bars)
        old = pd.Series(old.top10.to_numpy()[there], now[there]).reindex(table.row).fillna(0).to_numpy(np.int8)
        at = rule.when(bars.time)
        result["light"]["VERSION_10 top10"] = light(table.row.to_numpy(), old, table.green.to_numpy(), out["1h"].size, at.year, at.week)
        result["version_10_green"] = {h: per_week(rule.judge(table.row.to_numpy(), np.where(table.green, old, 0), out[h], atr, at), table.row.to_numpy(), at) for h in ("1h",)}
    result["skill"] = {f"{p} {k}": {s: round(float(np.mean([fits[i, p, s][k]["skill"] for i in range(len(folds))])), 4) for s in SETTINGS} for p in made for k in pipeline.KINDS}
    result["rounds"] = {f"{p} {k}": {s: float(np.median([fits[i, p, s][k]["rounds"] for i in range(len(folds))])) for s in SETTINGS} for p in made for k in pipeline.KINDS}
    result["source"] = checked.code()
    result["gates_sha256"], result["seconds"] = hashlib.sha256((a.out / "GATES.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for k in ("danger", "light", "the_light", "chosen", "skill", "rounds", "shap"):
        print(k, json.dumps(result[k]))
    for key, pages in result["results"].items():
        for how, periods in pages.items():
            for p, q in periods.items():
                print(key, how, f"{p:12s}", rule.line(q), "a week", q["per_week"])
    print(result["verdict"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
