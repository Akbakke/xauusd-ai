"""Four small models with one subject each, asked the same question, and joined.

    python -m gx1.models.four_experts --out NEW_FOLDER [--workers 8]

At the close of every M5 bar each model says how far the price closes from the next open, four hours later, in H1 ATR with its sign.
It sees only the fields of its own module in gx1.features.connected: structure (20), price shape (18), trend (6), or regime and macro
(15). Regime fields have no up or down of their own, so that model has an opinion only through the ten-year note.

All else is as in gx1.setups.close_model on four hours, first filter: LightGBM and CatBoost with the same settings, learned from clear
moves only (more than 0.4 H1 ATR, cut at 3), every row also upside down, two months tested at a time. They learn on everything from 2010
to half a year before the test. The next three months decide how many trees, and the last three give the scale of ranks and the limits
for the surest calls. The ranks of the two kinds are joined. No field is chosen by the answers: each model gets all of its own.

TOGETHER   the four count the same. Nothing is learned from how they fit together
WEIGHED    a fifth model of the same kind sees the four answers and the regime fields, and learns whom to listen to when. It learns only
           from answers given before the prices were known, from 2013 on
ONE_MODEL  one model with all 59 fields, as a control. Does it help to split them?

The demand, from gx1.judge.net_move, the surest 10 percent, judged from January 2016 to June 2026:
main question    TOGETHER is EARNS_AFTER_SPREAD with its 95 percent interval
five more        WEIGHED and each of the four alone, with 99 percent, since five questions have five chances to be lucky
Splitting helps if TOGETHER minus ONE_MODEL is above zero with a 95 percent interval above zero in both periods. Otherwise it is not known.
Told beside it, and decides nothing: the four without one of them, the surest 5 percent, every year and four shorter periods, what always
buying in the same bars would have left, and the gaps between the versions and against the stored run of close_model.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked, need
from gx1.features import connected
from gx1.gbdt import data, evaluate, importance, pipeline
from gx1.gbdt.config import Config, Horizon
from gx1.gbdt.models import Ranks, Trees
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge import net_move as rule
from gx1.labels.net_move import outcome, target
from gx1.setups import close_model

LENGTH, FILTER = close_model.HORIZONS["4h"], close_model.MAIN["4h"]
EXPERTS = tuple(connected.CONNECTED)
REGIME, TOGETHER, WEIGHED, ONE_MODEL = "regime_macro", "TOGETHER", "WEIGHED", "ONE_MODEL"
SUREST = close_model.SUREST
ASKED = (WEIGHED, *EXPERTS)  # the five questions beside the main one
MAIN_PERCENT, ASKED_PERCENT = 95.0, 99.0
SPANS = {"2016-2018": (2016, 2018), "2019-2021": (2019, 2021), "2022-2023": (2022, 2023), "2024-2026H1": (2024, 2026)}  # shown only
BASELINE = Path("/home/andre2/GX1_RUNS/BASELINE_CLOSE_20261230_001")  # close_model on the same bars, 30 December 2026
_SHARED = {}


def settings(first_walk="2013-01-01", end="2026-07-01"):
    return replace(close_model.settings(first_walk, end), horizons={"4h": Horizon(LENGTH, 0.0)})


def called(now, past, share):
    """+1, -1 or 0. Only a lean beyond the limit is a call, so a model without an opinion never makes one, and nor does a bar exactly at it."""
    return np.where(np.abs(now) > np.quantile(np.abs(past), 1 - share) + 1e-9, np.sign(now), 0).astype(np.int8)


def with_usual_wait(x):
    """The calendar ends at the seal, so in the last days of June 2026 the minutes to the next release are empty. Trees that never saw that
    field empty read it as 0 minutes. Those bars get the usual wait, the middle value of all bars before."""
    wait = x.news_next_minutes
    return x.assign(news_next_minutes=wait.where(wait.notna() | x.news_last_minutes.isna(), wait.median()))


def one_fit(job):
    """One model in one round: its lean, -0.5 to 0.5, for the three months before the test and for the test."""
    fold, name = job
    cfg, size, (x, z) = _SHARED["cfg"], _SHARED["size"], _SHARED["fields"][name]
    fit, tune = (close_model.learnable(rows, size, FILTER) for rows in (fold.fit, fold.tune))
    before = fold.calibrate[np.isfinite(size[fold.calibrate])]  # every bar, clear or not
    need(not (np.isnan(x[np.r_[before, fold.test]]).any(0) & ~np.isnan(x[fit]).any(0)).any(), f"EMPTY_FOR_THE_FIRST_TIME {name} {fold.name}")

    def see(rows):
        move = target(size[rows])
        return np.concatenate([x[rows], z[rows]]), np.r_[move, -move], np.ones(2 * len(rows))

    seen, past, now, note = see(tune), [], [], dict(fold=fold.name, model=name, learned=len(fit), tuned=len(tune), rounds={}, shap={})
    some = np.linspace(0, len(seen[0]) - 1, 2000).astype(int)
    for kind in pipeline.KINDS:
        model = Trees(kind, cfg).fit(*see(fit), *seen)
        old, new = ((model.score(x[rows]) - model.score(z[rows])) / 2 for rows in (before, fold.test))
        scale = Ranks(old)
        past.append(scale(old) - 0.5)
        now.append(scale(new) - 0.5)
        note["rounds"][kind] = int(model.rounds)
        note["shap"][kind] = importance.shap_share(model, seen[0][some], seen[2][some])
    return dict(before=before, past=np.mean(past, 0), now=np.mean(now, 0), note=note)


def every_fit(folds, names, workers, began):
    """{(round, model): one_fit}. The workers see what `_SHARED` holds when this is called."""
    jobs, made = [(f, n) for f in folds for n in names], {}
    with pipeline.seated(workers) as pool:
        for (fold, name), got in zip(jobs, pool.map(one_fit, jobs)):
            made[fold.name, name] = got
            if len(made) % 60 == 0:
                print("done", len(made), "of", len(jobs), "seconds", round(time.time() - began), flush=True)
    return made


def since(fold, row):
    """The same round with nothing before `row` to learn from."""
    return replace(fold, **{part: getattr(fold, part)[getattr(fold, part) >= row] for part in ("fit", "tune", "calibrate")})


def answers(made, folds, bars):
    """What each of the four said about every bar while its price four hours later was still unknown. Empty before the first round."""
    out = np.full((bars, len(EXPERTS)), np.nan, np.float32)
    for fold in folds:
        for k, name in enumerate(EXPERTS):
            out[fold.test, k] = made[fold.name, name]["now"]
    return out


def joined(parts):
    """The four, or some of them, count the same."""
    return np.mean([p["past"] for p in parts], 0), np.mean([p["now"] for p in parts], 0)


def table_of(made, folds):
    """All versions, round by round, with limits from the three months before each test."""
    told = []
    for fold in folds:
        four = {n: made[fold.name, n] for n in EXPERTS}
        need(all(np.array_equal(four[n]["before"], made[fold.name, k]["before"]) for n in EXPERTS for k in (WEIGHED, ONE_MODEL)), "ROUNDS_DIFFER")
        lean = {TOGETHER: joined(four.values()), **{k: (made[fold.name, k]["past"], made[fold.name, k]["now"]) for k in (WEIGHED, *EXPERTS, ONE_MODEL)},
                **{f"WITHOUT_{n}": joined([p for k, p in four.items() if k != n]) for n in EXPERTS}}
        for version, (past, now) in lean.items():
            levels = {k: called(now, past, s) for k, s in SUREST.items()}
            told.append(pd.DataFrame(dict(version=version, row=fold.test.astype(np.int32), lean=now.astype(np.float32), **levels)))
    return pd.concat(told, ignore_index=True)


def apart(one, two, out, atr, at):
    """Mean of `left` for the calls of `one` minus that of `two`, two tables of the same bars, whole weeks drawn together."""
    need(np.array_equal(one.row, two.row), "BARS_DIFFER")
    row = one.row.to_numpy()
    ok = out.known[row]
    row, pages = row[ok], {}
    year, usual, spread = at.year[row], rule.drift(out.size[row], at.year[row]), out.cost[row] / atr[row]
    for name, (a, b) in rule.DEMANDS.items():
        inside, sets = (year >= a) & (year <= b), []
        for t in (one, two):
            call = t.top10.to_numpy()[ok]
            rows = np.flatnonzero(inside & (call != 0))
            sets.append((rule.left(call[rows], out.size[row[rows]], usual[rows], spread[rows]), rows))
        if min(len(s[1]) for s in sets):
            week = np.where(inside, at.week[row], at.week[row][inside][0])  # weeks outside the period have no calls and are not drawn
            pages[name] = evaluate.gap(*sets, week, 95, scale=1, digits=4)
    return pages


def beside(t, out, atr, at):
    """For information: shorter periods, every year, and what always buying in the same bars would have left."""
    row = t.row.to_numpy()
    ok = out.known[row]
    row, call = row[ok], t.top10.to_numpy()[ok]
    year, usual, spread = at.year[row], rule.drift(out.size[row], at.year[row]), out.cost[row] / atr[row]
    got, buy = rule.left(call, out.size[row], usual, spread), rule.left(1, out.size[row], usual, spread)
    page = dict(spans={}, years={}, buying_the_same_bars={})
    for name, (a, b) in SPANS.items():
        on = (call != 0) & (year >= a) & (year <= b)
        if on.any():
            page["spans"][name] = dict(calls=int(on.sum()), left_atr=round(float(got[on].mean()), 4), left_ci=evaluate.interval(got[on], at.week[row][on], draws=4000))
    for y in np.unique(year[call != 0]):
        on = (call != 0) & (year == y)
        page["years"][int(y)] = dict(calls=int(on.sum()), ups=round(float((call[on] > 0).mean()), 3), left_atr=round(float(got[on].mean()), 4))
    for name, (a, b) in rule.DEMANDS.items():
        on = (call != 0) & (year >= a) & (year <= b)
        if on.any():
            page["buying_the_same_bars"][name] = round(float(buy[on].mean()), 4)
    return page


def judge_all(table, out, atr, at):
    result = dict(results={}, verdict={}, asked={}, every_bar={}, beside={}, gaps={})
    of = {v: t.reset_index(drop=True) for v, t in table.groupby("version", sort=False)}
    for version, t in of.items():
        row, lean = t.row.to_numpy(), t.lean.to_numpy()
        result["results"][version] = {k: rule.judge(row, t[k].to_numpy(), out, atr, at, percent=MAIN_PERCENT) for k in SUREST}
        if version in ASKED:
            pages = rule.judge(row, t.top10.to_numpy(), out, atr, at, percent=ASKED_PERCENT)
            result["asked"][version] = dict(**rule.verdict(pages), left_ci_99={k: p["left_ci"] for k, p in pages.items()})
        ok = out.known[row] & (np.nan_to_num(out.move[row]) != 0)
        result["every_bar"][version] = dict(auc=round(evaluate.auc(lean[ok], out.move[row[ok]] > 0), 4), follows=round(float(np.corrcoef(lean[ok], target(out.size[row[ok]]))[0, 1]), 4), silent=round(float((lean == 0).mean()), 4))
        result["beside"][version] = beside(t, out, atr, at)
    result["verdict"] = rule.verdict(result["results"][TOGETHER]["top10"])
    result["alike"] = pd.DataFrame({n: of[n].lean for n in EXPERTS}).corr().round(3).to_dict()
    for name, two in dict({f"{TOGETHER} against {k}": of[k] for k in (ONE_MODEL, WEIGHED)}, **{f"{TOGETHER} against {k}": of[k] for k in of if k.startswith("WITHOUT_")}).items():
        result["gaps"][name] = apart(of[TOGETHER], two, out, atr, at)
    return result, of


def baseline():
    """close_model, four hours, first filter, both trees: the same trees and rows, but 18 fields picked among 70 in every round."""
    stored = BASELINE / "FORECASTS.parquet"
    need(hashlib.sha256(stored.read_bytes()).hexdigest() == json.loads((BASELINE / "RESULT.json").read_text())["forecasts_sha256"], "BASELINE_CHANGED")
    return pd.read_parquet(stored, filters=[("horizon", "==", "4h"), ("filter", "==", FILTER), ("version", "==", "BOTH")]).sort_values("row").reset_index(drop=True)


def prepare(cfg):
    """Everything the workers need, in `_SHARED`."""
    bars = data.load(cfg.end)
    atr, x = data.atr(bars), connected.fields(bars)
    x = {**x, REGIME: with_usual_wait(x[REGIME])}
    z = connected.turned(x)
    fields = {n: (x[n].to_numpy(np.float32), z[n].to_numpy(np.float32)) for n in EXPERTS}
    fields[ONE_MODEL] = tuple(np.concatenate([fields[n][side] for n in EXPERTS], axis=1) for side in (0, 1))
    out = outcome(bars, atr, LENGTH)
    names = {n: list(x[n].columns) for n in EXPERTS}
    names[ONE_MODEL], names[WEIGHED] = [k for n in EXPERTS for k in names[n]], [*EXPERTS, *names[REGIME]]
    _SHARED.update(cfg=cfg, fields=fields, size=out.size)
    return bars, atr, out, names


def walk(cfg, bars, first_test, workers, began):
    """The four and the control in every round since 2013, then the one that weighs them, from `first_test`."""
    folds = list(purged_walk_forward(bars.time, cfg, pipeline.WARMUP))
    judged = [f for f in folds if f.name >= first_test]
    made = every_fit(folds, EXPERTS, workers, began)
    made.update(every_fit(judged, (ONE_MODEL,), workers, began))
    said, (x, z) = answers(made, folds, len(bars)), _SHARED["fields"][REGIME]
    _SHARED["fields"][WEIGHED] = np.concatenate([said, x], axis=1), np.concatenate([-said, z], axis=1)
    made.update(every_fit([since(f, folds[0].test[0]) for f in judged], (WEIGHED,), workers, began))
    return made, judged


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
    old = baseline() if a.first_test == "2016-01-01" and a.end == Config.end else None  # read first, so a missing file stops the run before it has begun
    bars, atr, out, names = prepare(cfg)
    print("ready", round(time.time() - began), {k: len(v) for k, v in names.items()}, flush=True)
    made, judged = walk(cfg, bars, a.first_test, a.workers, began)
    table = table_of(made, judged)
    table.to_parquet(a.out / "FORECASTS.parquet")
    at = rule.when(bars.time)
    result = dict(plan=__doc__, config=cfg.as_dict(), filter=FILTER, fields=names, learning={})
    judged_page, of = judge_all(table, out, atr, at)
    result.update(judged_page)
    if old is not None:
        result["gaps"][f"{TOGETHER} against close_model"] = apart(of[TOGETHER], old, out, atr, at)
    for name, fields in names.items():
        mine = [v["note"] for (_, n), v in made.items() if n == name]
        share = np.mean([n["shap"][k] for n in mine for k in pipeline.KINDS], 0)
        result["learning"][name] = dict(rounds_walked=len(mine), learned=[int(q([n["learned"] for n in mine])) for q in (min, np.median, max)], fewest_tuned=min(n["tuned"] for n in mine), trees={k: float(np.median([n["rounds"][k] for n in mine])) for k in pipeline.KINDS},
                                        share_of_rounds_with_a_kind_under_five_trees=round(float(np.mean([min(n["rounds"].values()) < 5 for n in mine])), 4), shap={f: round(float(s), 4) for f, s in sorted(zip(fields, share), key=lambda q: -q[1])})
    result["source"] = checked.code()
    result["forecasts_sha256"], result["seconds"] = hashlib.sha256((a.out / "FORECASTS.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for version, levels in result["results"].items():
        print(version, result["every_bar"][version], result["asked"].get(version, ""))
        for k, pages in levels.items():
            for p, q in pages.items():
                print("  ", f"{k:5s} {p:12s}", rule.line(q))
    for key in ("gaps", "alike", "learning"):
        print(key, json.dumps(result[key]))
    print("spans", json.dumps({v: p["spans"] for v, p in result["beside"].items()}))
    print("years", json.dumps(result["beside"][TOGETHER]["years"]))
    print(TOGETHER, result["verdict"], {k: v["EARNS_AFTER_SPREAD"] for k, v in result["asked"].items()}, "seconds", result["seconds"])


if __name__ == "__main__":
    main()
