"""Which way does gold go at least 100 pips? Four subjects, three kinds of model, each tuned alone on the years before, then joined.

    python -m gx1.models.hundred_pips --out NEW_FOLDER [--workers 8]

The answer is gx1.labels.hundred_pips: from the next open, which limit does the price reach first, at least 100 pips and at least 2 H1 ATR away.

SUBJECTS   structure, price shape, trend, and regime and macro, each with the fields of its own module in gx1.features.connected. The trend
           also gets the return over 5 and 20 days, since a move of 100 pips can take a day. ONE_MODEL has all of them, as a control
KINDS      LOGISTIC (up or down, large moves count more), LIGHTGBM and CATBOOST (the pull itself)
TUNING     every kind is tried with many settings for every subject. History is one of them: everything since 2010, or only the last eight,
           five or three years. The settings are drawn once, before any answer is seen, and are the same for every subject and year. Each draw of
           trees is tried with all four lengths, so that the lengths can be compared
WALK       one fit for each year from 2013, learned from what came before it, with six days empty between. So every setting has a forecast for
           every year, made without knowing that year
PICK       for a year Y the five best settings of each kind and subject are those whose forecasts followed the pull best in the five years before Y.
           Their ranks are averaged. The last six days of each year are left out, since their answers run into the next. So nothing from Y or
           later is used
JOINED     the twelve models (four subjects, three kinds) weigh as much as they have shown: the middle setting's fit with the pull in the
           five years before, never below zero. EQUAL counts all twelve the same
OLD YEARS  THREE_YEARS and SINCE_2010 are joined the same way, but from the settings with that history only. In 2025 three years means 2022-2024
CALLS      the surest 10 percent, by the limit that would have given 10 percent in the three months before. It is set again every month, from the
           forecasts as they were made and never from answers. A limit set once a year left whole years without a call when a new fit was
           more careful than the one before. Of 3, 6 and 12 months, three gave the most even share on invented answers and lost nothing

The demand is gx1.judge.right_way, POINTS_THE_WAY, January 2022 to June 2026:
main question   JOINED, with a 95 percent interval
five more       each of the four subjects alone, and ONE_MODEL, with 99 percent, since five questions have five chances to be lucky
A second question, judged on its own: is it seen coming that the limit is reached within eight hours (KNOWS_WHEN)? It never changes a call.
Told beside it, and decides nothing: 2016-2021, every year, the surest 5 percent, EQUAL, plain 100 pips without the 2 ATR, how far the
price went against the right calls, THREE_YEARS against SINCE_2010, and close_model on the same bars.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked, need
from gx1.features import connected, new_york
from gx1.gbdt import data, pipeline
from gx1.gbdt.models import Ranks, Trees, one_thread  # Trees also makes CatBoost importable
from gx1.judge import net_move, right_way
from gx1.labels import hundred_pips as label
from gx1.models.four_experts import baseline, called

SUBJECTS = tuple(connected.CONNECTED)
TREND, REGIME = "trend_anchor", "regime_macro"
SLOW = ("ret1380", "ret5520")  # gold's own move over 5 and 20 days, two of the 61 fields
ONE_MODEL, JOINED, EQUAL = "ONE_MODEL", "JOINED", "EQUAL"
BY_HISTORY = {"THREE_YEARS": 3, "SINCE_2010": 0}  # joined from one length of history only, to see if old years help or hurt
KINDS = ("LOGISTIC", "LIGHTGBM", "CATBOOST")
ASKED, ASKED_PERCENT = (*SUBJECTS, ONE_MODEL), 99.0
FIRST_LEARNED, FIRST_YEAR, FIRST_JUDGED, LAST_YEAR = 2010, 2013, 2016, 2026
HISTORY = (0, 8, 5, 3)  # years learned from, 0 is everything
TREES = (50, 100, 200, 400)
STRENGTH = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2)  # of the logistic model, small is a hard brake. Above 1e-2 nothing changes
DRAWS, BEST, LOOK_BACK = 48, 5, 5
STEP = 17  # learn from every 17th bar. Not 12 or 18, which would always hit the same minutes of the hour
GAP = label.MOST + 48  # bars left empty before a tested year, both in what is learned and in the marks: the longest answer and four hours more
SUREST = {"top10": 0.10, "top5": 0.05}
MONTHS = 3  # of forecasts that set the limit for the next month
LONGEST_WAIT = 2880.0  # minutes to or from news. Beyond two days it is only "far away"
WHEN = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=15, min_child_samples=1000, reg_lambda=50.0, colsample_bytree=0.6, subsample=0.7, subsample_freq=1, max_bin=63)
_SHARED = {}


def drawn(kind, draws=DRAWS, seed=20261231):
    """The settings to try. Each is tried with every length of history before the next is drawn."""
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    one = lambda *v: v[int(rng.integers(len(v)))]  # noqa: E731
    out = []
    for i in range((draws if kind != "LOGISTIC" else min(draws, 8)) // len(HISTORY)):
        if kind == "LOGISTIC":
            how = dict(clip=(2.0, 4.0)[i])
        elif kind == "LIGHTGBM":
            how = dict(learning_rate=one(0.01, 0.03, 0.1), num_leaves=one(4, 8, 16, 31), min_child_samples=one(250, 500, 1000, 2000, 4000), reg_lambda=one(1.0, 10.0, 50.0, 250.0), colsample_bytree=one(0.3, 0.6, 1.0), subsample=one(0.5, 0.7))
        else:
            how = dict(learning_rate=one(0.02, 0.05, 0.1), depth=one(2, 3, 4, 6), l2_leaf_reg=one(3.0, 30.0, 100.0, 300.0), rsm=one(0.3, 0.6, 1.0), subsample=one(0.5, 0.7))
        out += [dict(years=years, **how) for years in HISTORY]
    return out


def stages(kind):
    """Settings that cost nothing extra: the same trees stopped earlier, or the logistic model with another brake."""
    return STRENGTH if kind == "LOGISTIC" else TREES


def scores(kind, how, x, y, asked):
    """One fit. For every stage a score for each array in `asked`. `x` and `y` already hold the rows upside down."""
    how = {k: v for k, v in how.items() if k != "years"}
    if kind == "LOGISTIC":
        from sklearn.linear_model import LogisticRegression

        mean, spread = np.nanmean(x, 0), np.nanstd(x, 0)
        ready = lambda a: np.nan_to_num(np.clip((a - mean) / np.where(spread > 0, spread, 1), -how["clip"], how["clip"]))  # noqa: E731
        z, sets, out = ready(x), [ready(a) for a in asked], []
        for c in STRENGTH:
            model = LogisticRegression(C=c, fit_intercept=False, max_iter=300).fit(z, y > 0, sample_weight=np.abs(y))
            out.append([a @ model.coef_[0] for a in sets])
        return out
    if kind == "LIGHTGBM":
        import lightgbm

        model = lightgbm.LGBMRegressor(objective="regression", n_estimators=TREES[-1], subsample_freq=1, max_bin=63, random_state=7, n_jobs=1, deterministic=True, verbose=-1, **how).fit(x, y)
        return [[model.booster_.predict(a, num_iteration=k, num_threads=1) for a in asked] for k in TREES]
    import catboost

    model = one_thread(catboost.CatBoostRegressor(loss_function="RMSE", iterations=TREES[-1], bootstrap_type="Bernoulli", border_count=63, random_seed=7, thread_count=1, verbose=False, allow_writing_files=False, **how)).fit(catboost.Pool(x, y, thread_count=1))
    return [[model.predict(a, prediction_type="RawFormulaVal", ntree_end=k, thread_count=1) for a in asked] for k in TREES]


def learned_rows(year_of, year, years, known, step=None):
    """Rows for the fit that is asked about `year`: from the first year allowed to `GAP` bars before the year begins."""
    first = max(FIRST_LEARNED, year - years) if years else FIRST_LEARNED
    begins = int(np.searchsorted(year_of, year))
    rows = np.arange(int(np.searchsorted(year_of, first)), begins - GAP)
    return rows[known[rows]][:: step or STEP]


def follows(score, pull):
    """Correlation between the forecast and the pull. A score that never moves follows nothing."""
    if score.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(score, pull)[0, 1])


def one_fit(job):
    """One setting for one kind, subject and year: its score for every bar of the year at each stage, and how well each followed the pull."""
    subject, kind, draw, year = job
    (x, z), pull, known, year_of = _SHARED["fields"][subject], _SHARED["pull"], _SHARED["known"], _SHARED["year"]
    how = _SHARED["draws"][kind][draw]
    fit, test = learned_rows(year_of, year, how["years"], known), np.flatnonzero(year_of == year)
    need(not (np.isnan(x[fit]).all(0) & ~np.isnan(x[test]).all(0)).any(), f"EMPTY_FOR_THE_FIRST_TIME {subject} {year}")
    told = scores(kind, how, np.concatenate([x[fit], z[fit]]), np.r_[pull[fit], -pull[fit]], (x[test], z[test]))
    score = np.array([(a - b) / 2 for a, b in told], dtype=np.float32)
    ok = known[test]
    ok[-GAP:] = False  # their answers run into the next year, which these marks decide for
    return score.astype(np.float16), [follows(s[ok], pull[test][ok]) for s in score], len(fit)


def every_fit(subjects, years, workers, began):
    """{(subject, kind, year): scores [draw, stage, bar]} and the table of how well each followed the pull."""
    jobs = [(s, k, d, y) for y in reversed(years) for s in subjects for k in KINDS for d in range(len(_SHARED["draws"][k]))]
    made, table = {}, []
    with pipeline.seated(workers) as pool:
        for n, (job, (score, fit, learned)) in enumerate(zip(jobs, pool.map(one_fit, jobs, chunksize=2)), 1):
            subject, kind, draw, year = job
            box = made.setdefault((subject, kind, year), np.zeros((len(_SHARED["draws"][kind]), *score.shape), np.float16))
            box[draw] = score
            table += [dict(subject=subject, kind=kind, draw=draw, stage=i, year=year, years_learned=_SHARED["draws"][kind][draw]["years"], follows=f, learned=learned) for i, f in enumerate(fit)]
            if n % 500 == 0:
                print("done", n, "of", len(jobs), "seconds", round(time.time() - began), flush=True)
    return made, pd.DataFrame(table)


def looked_at(year, first=FIRST_YEAR):
    """The years that may decide anything about `year`: the five before it that were tested."""
    return [y for y in range(year - LOOK_BACK, year) if y >= first]


def picked(table, subject, kind, year, history=None):
    """The five best settings before `year`, one stage each, and what the middle setting had shown. `history` keeps only that length."""
    t = table[(table.subject == subject) & (table.kind == kind) & table.year.isin(looked_at(year))]
    t = t if history is None else t[t.years_learned == history]
    mean = t.groupby(["draw", "stage"]).follows.mean()
    best = mean.groupby(level="draw").idxmax()
    order = mean[best.to_numpy()].sort_values(ascending=False, kind="stable").index[:BEST]
    return [(int(d), int(s)) for d, s in order], max(0.0, float(mean.median()))


def lean_of(made, subject, kind, year, picks):
    """Mean rank of the picked settings, -0.5 to 0.5, for the year before (`past`) and for `year` itself (`now`). The scale is that of the year before."""
    past, now = [], []
    for draw, stage in picks:
        old, new = (made[subject, kind, y][draw, stage].astype(np.float32) for y in (year - 1, year))
        scale = Ranks(old)
        past.append(scale(old) - 0.5)
        now.append(scale(new) - 0.5)
    return np.mean(past, 0), np.mean(now, 0)


def weighed(leans, weights):
    """Mean of (past, now) pairs. With no evidence for any of them they count the same."""
    w = np.asarray(weights, float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    return tuple(sum(v * one[side] for v, one in zip(w, leans)) for side in (0, 1))


def surest(now, past, month, month_past, share, months=None):
    """+1, -1 or 0 for the bars of a year. `past` is the year before, and each month is measured against the `MONTHS` that came before it."""
    out, both, when = np.zeros(len(now), np.int8), np.r_[past, now], np.r_[month_past, month + 12]
    for m in np.unique(month):
        out[month == m] = called(now[month == m], both[(when < m + 12) & (when >= m + 12 - (months or MONTHS))], share)
    return out


def table_of(made, table, years, year_of):
    """All versions, year by year."""
    told, notes, month = [], [], _SHARED["month"]
    for year in years:
        lean, shown = {}, {}
        for subject in (*SUBJECTS, ONE_MODEL):
            for kind in KINDS:
                picks, shown[subject, kind] = picked(table, subject, kind, year)
                lean[subject, kind] = lean_of(made, subject, kind, year, picks)
                notes.append(dict(year=year, subject=subject, kind=kind, shown=round(shown[subject, kind], 4), picks=[dict(_SHARED["draws"][kind][d], stage=stages(kind)[s]) for d, s in picks]))
        twelve = [(s, k) for s in SUBJECTS for k in KINDS]
        versions = {JOINED: weighed([lean[m] for m in twelve], [shown[m] for m in twelve]), EQUAL: weighed([lean[m] for m in twelve], np.zeros(12)),
                    **{s: weighed([lean[s, k] for k in KINDS], [shown[s, k] for k in KINDS]) for s in (*SUBJECTS, ONE_MODEL)}}
        for version, history in BY_HISTORY.items():
            got = [(m, *picked(table, *m, year, history)) for m in twelve]
            versions[version] = weighed([lean_of(made, *m, year, picks) for m, picks, _ in got], [mark for *_, mark in got])
        row, before = np.flatnonzero(year_of == year).astype(np.int32), year_of == year - 1
        for version, (past, now) in versions.items():
            told.append(pd.DataFrame(dict(version=version, row=row, lean=now.astype(np.float32), **{k: surest(now, past, month[row], month[before], s) for k, s in SUREST.items()})))
    return pd.concat(told, ignore_index=True), notes


def when_fields(x, ans, atr):
    """The regime fields, which have no up or down, and how far away the limit is."""
    return x[REGIME].assign(reach_atr=(ans.reach / atr).astype("float32"))


def one_when(year):
    """The chance that the limit is reached within eight hours, from trees and from a plain table of the New York hour and the distance."""
    import lightgbm

    x, came, known, year_of, cell = (_SHARED[k] for k in ("when", "came", "known", "year", "cell"))
    fit, test = learned_rows(year_of, year, 0, known), np.flatnonzero(year_of == year)
    model = lightgbm.LGBMClassifier(**WHEN, random_state=7, n_jobs=1, deterministic=True, verbose=-1).fit(x[fit], came[fit])
    all_before = learned_rows(year_of, year, 0, known, step=1)
    n = int(cell.max()) + 1
    count, total = np.bincount(cell[all_before], minlength=n), np.bincount(cell[all_before], came[all_before], n)
    plain = np.where(count >= 500, total / np.maximum(count, 1), came[all_before].mean())
    return pd.DataFrame(dict(row=test.astype(np.int32), chance=model.booster_.predict(x[test], num_threads=1).astype(np.float32), plain=plain[cell[test]].astype(np.float32)))


def calm_news(x):
    """Minutes to and from news, never more than two days. The calendar ends at the seal, and an empty next release is then two days away."""
    gone = x.news_last_minutes.clip(upper=LONGEST_WAIT)
    return x.assign(news_last_minutes=gone, news_next_minutes=x.news_next_minutes.clip(upper=LONGEST_WAIT).where(x.news_next_minutes.notna() | gone.isna(), LONGEST_WAIT))


def prepare(draws=DRAWS):
    """Everything the workers need, in `_SHARED`."""
    bars = data.load(SEALED_FROM)
    atr, base = data.atr(bars), data.fields(bars)
    x = dict(connected.fields(bars, base))
    z = connected.turned(x)
    for side, sign in ((x, 1), (z, -1)):
        side[TREND] = pd.concat([side[TREND], sign * base[list(SLOW)].reset_index(drop=True)], axis=1).astype("float32")
        side[REGIME] = calm_news(side[REGIME])
    ans, year = label.answer(bars, atr), bars.time.dt.year.to_numpy()
    fields = {n: (x[n].to_numpy(np.float32), z[n].to_numpy(np.float32)) for n in SUBJECTS}
    fields[ONE_MODEL] = tuple(np.concatenate([fields[n][side] for n in SUBJECTS], axis=1) for side in (0, 1))
    away = ans.reach / atr
    group = np.digitize(np.nan_to_num(away, nan=2.0), (2.0001, 2.5, 3.0, 4.0))
    _SHARED.update(fields=fields, pull=np.nan_to_num(ans.pull), known=ans.known, year=year, month=bars.time.dt.month.to_numpy(), draws={k: drawn(k, draws) for k in KINDS}, when=when_fields(x, ans, atr).to_numpy(np.float32),
                   came=(ans.took <= label.NEAR).astype(float), cell=group * 24 + new_york.minute(bars.time) // 60)
    names = {n: list(x[n].columns) for n in SUBJECTS}
    return bars, atr, ans, {**names, ONE_MODEL: [k for n in SUBJECTS for k in names[n]]}


def of_history(table):
    """How well each length of history followed the pull, mean over its settings, in the years nobody had seen when it learned."""
    out = {}
    for name, (a, b) in {"2013-2015": (2013, 2015), right_way.BEFORE: (2016, 2021), right_way.NOW: (2022, 2026), "2025-2026H1": (2025, 2026)}.items():
        for kind in KINDS:
            t = table[(table.kind == kind) & table.year.between(a, b)]
            out[f"{kind} {name}"] = {("all" if y == 0 else f"{y} years"): round(float(v), 4) for y, v in t.groupby("years_learned").follows.mean().items()}
    return out


def judge_all(table, ans, plain, at, old=None):
    result = dict(results={}, verdict={}, asked={}, gaps={}, plain_100_pips={}, every_bar={})
    of = {v: t.sort_values("row").reset_index(drop=True) for v, t in table.groupby("version", sort=False)}
    for version, t in of.items():
        row = t.row.to_numpy()
        result["results"][version] = {k: right_way.judge(row, t[k].to_numpy(), ans, at) for k in SUREST}
        result["plain_100_pips"][version] = right_way.judge(row, t.top10.to_numpy(), plain, at)
        if version in ASKED:
            pages = right_way.judge(row, t.top10.to_numpy(), ans, at, percent=ASKED_PERCENT)
            result["asked"][version] = dict(**right_way.verdict(pages), points_ci_99={k: p["points_ci"] for k, p in pages.items()})
        ok = ans.known[row]
        result["every_bar"][version] = {name: round(follows(t.lean.to_numpy()[ok & on], ans.pull[row][ok & on]), 4) for name, (a, b) in right_way.SPANS.items() if (on := (at.year[row] >= a) & (at.year[row] <= b)).any()}
    result["verdict"] = right_way.verdict(result["results"][JOINED]["top10"])
    for one, other in ((JOINED, EQUAL), (JOINED, ONE_MODEL), tuple(BY_HISTORY)):
        result["gaps"][f"{one} against {other}"] = right_way.gap(of[one].top10, of[other].top10, of[one].row, ans, at)
    if old is not None:
        need(np.array_equal(old.row, of[JOINED].row), "BARS_DIFFER")
        result["results"]["close_model 4h"] = {"top10": right_way.judge(old.row.to_numpy(), old.top10.to_numpy(), ans, at)}
        result["gaps"][f"{JOINED} against close_model 4h"] = right_way.gap(of[JOINED].top10, old.top10, old.row, ans, at)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    a.out.mkdir()
    began, old = time.time(), baseline()  # read first, so a missing file stops the run before it has begun
    bars, atr, ans, names = prepare()
    year_of, at = _SHARED["year"], right_way.calendar(bars.time)
    print("ready", round(time.time() - began), {k: len(v) for k, v in names.items()}, flush=True)
    made, tuning = every_fit((*SUBJECTS, ONE_MODEL), range(FIRST_YEAR, LAST_YEAR + 1), a.workers, began)
    tuning.to_parquet(a.out / "TUNING.parquet")
    judged = range(FIRST_JUDGED, LAST_YEAR + 1)
    table, notes = table_of(made, tuning, judged, year_of)
    table.to_parquet(a.out / "FORECASTS.parquet")
    with pipeline.seated(a.workers) as pool:
        near = pd.concat(pool.map(one_when, judged), ignore_index=True)
    near.to_parquet(a.out / "WHEN.parquet")
    result = dict(plan=__doc__, demand=right_way.__doc__, fields=names, draws=_SHARED["draws"], stages={k: stages(k) for k in KINDS}, when_settings=WHEN)
    result.update(judge_all(table, ans, label.answer(bars, atr, atrs=0.0), at, old))
    result["when"] = right_way.when(near.chance, near.plain, near.row, ans, at)
    result.update(history=of_history(tuning), picks=notes, source=checked.code())
    result["forecasts_sha256"], result["seconds"] = hashlib.sha256((a.out / "FORECASTS.parquet").read_bytes()).hexdigest(), round(time.time() - began)
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    for version, levels in result["results"].items():
        print(version, result["every_bar"].get(version, ""), result["asked"].get(version, ""))
        for k, pages in levels.items():
            for p, q in pages.items():
                print("  ", f"{k:5s} {p:12s}", right_way.line(q))
    for version in (JOINED, ONE_MODEL, *BY_HISTORY):
        print("plain 100 pips", version, {p: right_way.line(q) for p, q in result["plain_100_pips"][version].items()})
        print("years", version, json.dumps({p: q["years"] for p, q in result["results"][version]["top10"].items()}))
    for key in ("gaps", "history", "when"):
        print(key, json.dumps(result[key]))
    print(JOINED, result["verdict"], {k: v["POINTS_THE_WAY"] for k, v in result["asked"].items()}, "KNOWS_WHEN", result["when"]["KNOWS_WHEN"], "seconds", result["seconds"])


if __name__ == "__main__":
    main()
