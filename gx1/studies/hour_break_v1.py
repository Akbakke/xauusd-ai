"""Can what is known at the very moment gold breaks out of a wild hour tell a break that goes on from one that snaps back? No orders, stops, targets, lots, spread or money.

    python -m gx1.studies.hour_break_v1 --count                       how many triggers and fields there are. Nothing of how they ended is told
    python -m gx1.studies.hour_break_v1 --run FOLDER                  the answers, once
    python -m gx1.studies.hour_break_v1 --run FOLDER --until 2015     a trial on the years before 2015: no later price is read, and nothing is told of the book
    python -m gx1.studies.hour_break_v1 --run FOLDER --coin SEED      every answer is one throw of a coin over the real bars. There is nothing to find but how large the bars are

The plan and its demands are docs/HOUR_BREAK_V1.md. Hours, triggers, answers and fields are in `hour_break_state_v1`.

LEARNED   on the triggers of WILD hours, from full and half hours, that had ended five days or more before the quarter (the month for BOOK and ROCKET) they are asked about. Never on later ones
JUDGED    the triggers of WILD full hours, so no two come from the same minutes
TREES     LightGBM, the mean log odds of three seeds. BASE sees clock, chance of the hour and unrest. ALL also PRICE and CONFIRM. NO_PRICE and NO_CONFIRM are ALL without one of them
LINE      a logistic regression on the fields of ALL. WIDE: ALL, learned on the triggers of every hour
BOOK      ALL as it stands, and small trees on the order book that learn what ALL missed
ROCKET    ALL as it stands, and a ridge regression that learns what ALL missed from 15 minutes of the book, seen through the 84 fixed kernels of MiniRocket
PICKED    the third that a model likes best: over the limit that two thirds of its own forecasts of the 12 months before were under. Known at T. No limit before it has 150 of them
LIFT      share of HIT among PICKED minus the share among all, which is what always following the break gives
EXCESS    HIT minus LUCK, what the same bars give when a coin says which way each goes. BEYOND: EXCESS of PICKED minus EXCESS of all. Large bars give more HIT by themselves, and that is no skill
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import lightgbm
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from gx1.data import SEALED_FROM, checked, need
from gx1.features import new_york
from gx1.models import clean_expansion as trees, steady_expansion as steady
from gx1.studies import expansion_score_v1 as score, hour_break_state_v1 as state

SETS = {"BASE": ("BASE",), "ALL": ("BASE", "PRICE", "CONFIRM"), "NO_PRICE": ("BASE", "CONFIRM"), "NO_CONFIRM": ("BASE", "PRICE")}
HOW = dict(trees.HOW, num_leaves=8, min_data_in_leaf=200)
SMALL = dict(trees.HOW, num_leaves=4, min_data_in_leaf=100, feature_fraction=0.7)
SMALL_TREES, HOLD = 60, 100.0  # trees on the book, and one over the variance a weight of LINE is thought to have
FIRST, QUARTER, MONTH = pd.Timestamp("2013-01-01", tz="UTC"), pd.DateOffset(months=3), pd.DateOffset(months=1)
BOOK_LEARNS, BOOK_FIRST, BOOK_JUDGED = (pd.Timestamp(t, tz="UTC") for t in ("2024-05-01", "2024-08-01", "2024-11-01"))
PICK, LEAST = 1 / 3, 150
TARGETS = {"hit": ("luck", ""), "hit_rest": ("luck_rest", "_rest")}
EPOCHS, NEW, WITH_BOOK = score.EPOCHS, score.EPOCHS[1:], "BOOK"
BLOCKS = (1, 8)
PAIRS = {"3": ("ALL", "BASE"), "4": ("ALL", "NO_CONFIRM"), "5": ("ALL", "NO_PRICE"), "": ("LINE", "ALL"), " ": ("WIDE", "ALL")}
BOOK_PAIRS = {"6": ("BOOK", "ALL"), "7": ("ROCKET", "ALL")}
FILTERS = {"NOTE_AGREES": lambda x: x.note_5 > 0, "SILVER_AGREES": lambda x: x.silver_5 > 0, "BOTH_AGREE": lambda x: x.agree == 2, "FULL_BODY": lambda x: x.body >= 0.7, "MUCH_VOLUME": lambda x: x.volume_bar >= np.log(1.5),
           "ALL_FOUR": lambda x: (x.agree == 2) & (x.body >= 0.7) & (x.volume_bar >= np.log(1.5))}
BOOK_FILTERS = {"OFI_AGREES": lambda x: x.ofi_5m > 0, "CVD_STRONG": lambda x: x.cvd_5m >= 1, "LAST_MINUTE_AGREES": lambda x: (x.ofi_1m > 0) & (x.cvd_1m > 0), "LITTLE_ABSORBED": lambda x: x.absorb_5m <= 1 / 3,
                "MUCH_ABSORBED": lambda x: x.absorb_5m >= 2 / 3, "BOOK_ALL": lambda x: (x.ofi_5m > 0) & (x.cvd_5m >= 1) & (x.absorb_5m <= 1 / 2)}
NEEDS = {"NOTE_AGREES": ("note_5",), "SILVER_AGREES": ("silver_5",), "BOTH_AGREE": ("agree",), "ALL_FOUR": ("agree",)}


# Forecasts


def periods(first, last, step):
    out = [first]
    while out[-1] + step < last:
        out.append(out[-1] + step)
    return out


def one_quarter(begin):
    """Every forecast of one quarter. It sees what `walk` shared."""
    rows, x, columns = (trees._SHARED[k] for k in ("rows", "x", "columns"))
    wild, now = rows.wild.to_numpy(), rows.time
    test, out = np.flatnonzero(wild & (now >= begin) & (now < begin + QUARTER)), {}
    if not len(test):
        return test, out, {}, dict(year=f"{begin:%Y-%m}", rows=0)
    for target in TARGETS:
        y = rows[target].to_numpy(float)
        for name in (*SETS, "WIDE") if target == "hit" else ("BASE", "ALL"):
            pool = np.arange(len(rows)) if name == "WIDE" else np.flatnonzero(wild)
            fold = trees.fold(rows.iloc[pool], begin, asked=False)
            fold = trees.Fold(fold.year, *(pool[getattr(fold, k)] for k in ("fit", "stop", "learn")), test)
            own = [columns.index(n) for g in SETS.get(name, SETS["ALL"]) for n in state.GROUPS[g]]
            told, many, _ = trees.grown(lambda part, k, own=own: x[np.ix_(part, own)], y, fold, [dict(HOW, seed=s) for s in trees.SEEDS])
            out[f"{name} {target}"] = told.mean(0)
            if name == "ALL" and target == "hit":
                z = x[:, own].astype(float)
                middle, wide = steady.scale(z[fold.learn])
                z = np.c_[np.ones(len(z)), np.nan_to_num((z - middle) / np.where(wide > 0, wide, 1)).clip(-4, 4)]
                out["LINE hit"] = z[test] @ steady.fitted(z[fold.learn], y[fold.learn], hold=np.r_[1e-3, np.full(z.shape[1] - 1, HOLD)])
                note = dict(learned=len(fold.learn), trees=many)
    return test, out, {}, dict(year=f"{begin:%Y-%m}", rows=len(test), **note)


def walk(rows, x, processes=7):
    need(list(x.columns) == [n for g in SETS["ALL"] for n in state.GROUPS[g]], "FIELDS_DIFFER")
    what = dict(rows=rows[["time", "end", "wild", *TARGETS]], x=np.ascontiguousarray(x.to_numpy(np.float32)), columns=list(x.columns))
    told, _, notes = trees.walk(rows, x, None, periods(FIRST, rows.time.max(), QUARTER), processes, one_quarter, what)
    return {k: v.astype(float) for k, v in told.items()}, notes


def expit(z):
    return 1 / (1 + np.exp(-z))


def with_book(rows, x, odds, lines, good):
    """BOOK and ROCKET: month by month, what the book adds to the log odds of ALL. Where the book is silent ALL stands as it is."""
    y, now, end = rows.hit.to_numpy(float), rows.time, rows.end
    there, usable = np.isfinite(odds) & (now >= BOOK_LEARNS).to_numpy(), np.isfinite(x.to_numpy(float)).any(1)
    out = {k: np.where(there & (now >= BOOK_FIRST).to_numpy(), v, np.nan) for k, v in (("BOOK", odds), ("ROCKET", expit(odds)))}
    for begin in periods(BOOK_FIRST, now.max(), MONTH):
        learn, test = (there & (end <= begin - trees.GAP).to_numpy()), there & ((now >= begin) & (now < begin + MONTH)).to_numpy()
        a, b = np.flatnonzero(learn & usable), np.flatnonzero(test & usable)
        if len(b):
            data = lightgbm.Dataset(x.iloc[a].to_numpy(np.float32), y[a], init_score=odds[a], params=SMALL)
            out["BOOK"][b] += np.mean([lightgbm.train(dict(SMALL, seed=s), data, SMALL_TREES).predict(x.iloc[b].to_numpy(np.float32), raw_score=True, num_threads=1) for s in trees.SEEDS], 0)
        a, b = np.flatnonzero(learn & good), np.flatnonzero(test & good)
        if len(b):
            seen = Rocket(lines[a])
            one, two = seen(lines[a]), seen(lines[b])
            middle, wide = one.mean(0), one.std(0) + 1e-3
            out["ROCKET"][b] += RidgeCV(np.logspace(0, 7, 15)).fit((one - middle) / wide, y[a] - expit(odds[a])).predict((two - middle) / wide)
    return out


class Rocket:
    """The fixed kernels of MiniRocket: nine steps long, three of them 2 and six -1, all 84 ways. The share of the places where a kernel gives more than a limit is one field.
    Each kernel looks at one to three of the lines together, drawn once. The limits are taken from what the kernels give on the triggers it learns from. Fifteen steps leave room for no wider ones."""
    EACH = 24  # limits for each kernel

    def __init__(self, lines, seed=7):
        rng, kernels = np.random.default_rng(seed), list(combinations(range(9), 3))
        self.weight = np.full((len(kernels), 9), -1.0)
        for i, k in enumerate(kernels):
            self.weight[i, list(k)] = 2.0
        self.use = np.zeros((len(kernels), lines.shape[1]))
        for row in self.use:
            row[rng.choice(lines.shape[1], rng.integers(1, 4), replace=False)] = 1.0
        given = self._given(lines)
        self.limit = np.quantile(given.transpose(1, 0, 2).reshape(len(kernels), -1), (np.arange(self.EACH) + 0.5) / self.EACH, axis=1).T

    def _given(self, lines):
        padded = np.pad(lines, ((0, 0), (0, 0), (4, 4)))
        steps = np.lib.stride_tricks.sliding_window_view(padded, 9, axis=2)  # rows, lines, places, nine
        return np.einsum("rcpk,wc,wk->rwp", steps, self.use, self.weight, optimize=True)

    def __call__(self, lines):
        given = self._given(lines)
        return np.stack([(given > self.limit[:, i][None, :, None]).mean(2) for i in range(self.EACH)], 2).reshape(len(lines), -1)


def picked(odds, rows, asked):
    """1 over the limit that 1 - PICK of the model's own forecasts of the 12 months before the month were under, 0 under it. NaN with fewer than LEAST of them, or no forecast. Only `asked` rows count."""
    now, out = rows.time, np.full(len(rows), np.nan)
    told = asked & np.isfinite(odds)
    if told.any():
        for begin in periods(now[told].min().normalize().replace(day=1), now.max(), MONTH):
            was, here = (told & ((now >= a) & (now < b)).to_numpy() for a, b in ((begin - pd.DateOffset(months=12), begin), (begin, begin + MONTH)))
            if was.sum() >= LEAST:
                out[here] = odds[here] > np.quantile(odds[was], 1 - PICK)
    return out


# Scores


class Judge:
    """Numbers of one set of triggers, in the sample and in weeks drawn again. `epoch` is -1 for the triggers that are not in it."""

    def __init__(self, rows, epoch, names, block):
        self.rows, self.names, self.block = rows, names, block
        self.drawn = score.weeks(rows.week.to_numpy(), epoch, block=block)
        need(len(names) <= len(self.drawn), "TOO_MANY_EPOCHS")

    def each(self, on):
        """Name of the epoch, the rows of it that are `on`, their weeks, the draws, and how many weeks hold one of those rows."""
        for name, (week, many) in zip(self.names, self.drawn):
            at = np.flatnonzero((week >= 0) & on)
            if len(at):
                yield name, at, week[at], many.astype(float), len(np.unique(week[at]))

    def picked(self, pick, target="hit"):
        """PICKED against all, over the rows where the model could say yes or no."""
        luck, tail = TARGETS[target]
        out, y, c = [], self.rows[target].to_numpy(float), self.rows[luck].to_numpy(float)
        rest = {n: self.rows[f"{n}{tail}"].to_numpy(float) for n in ("back", "still", "mirror", "ended")}
        for name, at, week, many, weeks in self.each(np.isfinite(pick)):
            w, one = pick[at], np.ones(len(at))
            mean = lambda v, heavy: score.means(v[at], heavy, week, many)  # noqa: E731
            hit, all_, sure, usual = mean(y, w), mean(y, one), mean(y - c, w), mean(y - c, one)
            row = dict(epoch=name, block=self.block, triggers=len(at), weeks=weeks, per_week=len(at) / weeks, picked=int(w.sum()), picked_per_week=w.sum() / weeks, hits=int((w * y[at]).sum()))
            for n, v in dict(follow=all_, hit=hit, lift=hit - all_, excess_all=usual, excess=sure, beyond=sure - usual, ended_all=mean(rest["ended"], one), ended=mean(rest["ended"], w)).items():
                row[n], (row[f"{n}_low"], row[f"{n}_high"]) = float(v[0]), score.span(v[1:])
            row |= {f"{n}{k}": float(mean(rest[n], v)[0]) for n in ("back", "still", "mirror") for k, v in (("_all", one), ("", w))} | dict(luck_all=float(mean(c, one)[0]), luck=float(mean(c, w)[0]))
            row["enough"] = len(np.unique(week[(w > 0) & (y[at] > 0)])) >= score.LEAST
            out.append(row)
        return out

    def auc(self, odds, target="hit"):
        """{epoch: AUC in every draw}, on the rows where every model of `odds` has a forecast."""
        y, out = self.rows[target].to_numpy(float), {}
        for name, at, week, many, _ in self.each(np.isfinite(list(odds.values())).all(0)):
            out[name] = {m: score.walked(v[at], y[at], week, many.astype(np.int64))[:, 0] for m, v in odds.items()}
        return out

    def between(self, one, two, target="hit"):
        """Share of HIT among what one model picked minus the same of another, on the rows where both could say."""
        y, out = self.rows[target].to_numpy(float), {}
        for name, at, week, many, _ in self.each(np.isfinite(one) & np.isfinite(two)):
            out[name] = score.means(y[at], one[at], week, many) - score.means(y[at], two[at], week, many)
        return out


def line(v):
    return dict(zip(("value", "low", "high"), (float(v[0]), *score.span(v[1:]))))


def over(t, *names):
    """Are the lower ends over zero in every line, and are there enough weeks?"""
    return bool(len(t) and t.enough.all() and all((t[f"{n}_low"] > 0).all() for n in names))


def judge(s, odds, book, judged):
    """Every table, and the answers that single weeks and eight weeks drawn together both give."""
    rows, x = s.rows, s.x
    later = (rows.time >= BOOK_JUDGED).to_numpy()
    worlds = [(rows.epoch.to_numpy(), EPOCHS, odds, PAIRS)]
    if book:
        worlds.append((np.where(later, 0, -1), (WITH_BOOK,), {k: v for k, v in odds.items() if k.split()[0] in ("BASE", "ALL") and k.endswith(" hit")} | {f"{k} hit": v for k, v in book.items()}, BOOK_PAIRS))
    told, pairs, aucs, filters = [], [], [], []
    for block in BLOCKS:
        for epoch, names, models, asked in worlds:
            j = Judge(rows, np.where(judged, epoch, -1), names, block)
            pick = {k: picked(v, rows, judged) for k, v in models.items()}
            for k, p in pick.items():
                told += [dict(model=k.split()[0], target=k.split()[1], **r) for r in j.picked(p, k.split()[1])]
            for target in TARGETS:
                own = {k.split()[0]: v for k, v in models.items() if k.endswith(f" {target}")}
                drawn = j.auc(own, target) if own else {}
                aucs += [dict(epoch=e, block=block, model=m, target=target, **line(v)) for e, d in drawn.items() for m, v in d.items()]
                if target == "hit":
                    for q, (one, two) in asked.items():
                        gap = j.between(pick[f"{one} hit"], pick[f"{two} hit"])
                        pairs += [dict(question=q.strip(), one=one, two=two, epoch=e, block=block, number="auc", **line(d[one] - d[two])) for e, d in drawn.items()]
                        pairs += [dict(question=q.strip(), one=one, two=two, epoch=e, block=block, number="picked", **line(v)) for e, v in gap.items()]
        j = Judge(rows, np.where(judged, rows.epoch, -1), EPOCHS, block)
        for name, rule in FILTERS.items():
            known = np.isfinite(x[list(NEEDS.get(name, ("body",)))]).all(1).to_numpy()
            filters += [dict(filter=name, **r) for r in j.picked(np.where(known, rule(x).to_numpy(float), np.nan))]
        if "ofi_5m" in x:
            j = Judge(rows, np.where(judged & (rows.time >= BOOK_LEARNS).to_numpy(), 0, -1), (WITH_BOOK,), block)
            known = np.isfinite(x[["ofi_5m", "cvd_5m", "absorb_5m", "ofi_1m", "cvd_1m"]]).all(1).to_numpy()
            filters += [dict(filter=name, **r) for name, rule in BOOK_FILTERS.items() for r in j.picked(np.where(known, rule(x).to_numpy(float), np.nan))]
    told, pairs, aucs, filters = (pd.DataFrame(t) for t in (told, pairs, aucs, filters))
    return dict(PICKED=told, PAIRS=pairs, AUC=aucs, FILTERS=filters), answers(told, pairs, filters)


def answers(told, pairs, filters):
    def main(model, target="hit", epochs=NEW):
        t = told[(told.model == model) & (told.target == target) & told.epoch.isin(epochs)]
        full = len(t) == len(epochs) * len(BLOCKS)
        return dict(lift=full and over(t, "lift"), skill=full and over(t, "excess", "beyond"))

    def pair(q, epochs, both=False):
        t = pairs[(pairs.question == q) & pairs.epoch.isin(epochs)] if len(pairs) else pairs
        t = t if not len(t) else t[(t.number == "auc")]
        ok = len(t) == len(epochs) * len(BLOCKS) and bool((t.low > 0).all())
        return ok and (not both or bool((pairs[(pairs.question == q) & (pairs.number == "picked") & pairs.epoch.isin(epochs)].value > 0).all()))

    all_, rest, book, rocket = main("ALL"), main("ALL", "hit_rest"), main("BOOK", epochs=(WITH_BOOK,)), main("ROCKET", epochs=(WITH_BOOK,))
    out = {"1": all_["lift"], "2": all_["skill"], "3": pair("3", NEW), "4": pair("4", NEW), "5": pair("5", NEW), "6": pair("6", (WITH_BOOK,), True), "7": pair("7", (WITH_BOOK,), True)}
    simple = {}
    for name, t in filters.groupby("filter", sort=False):
        t = t[t.epoch.isin((*NEW, WITH_BOOK))]
        simple[name] = len(t) == (len(NEW) if name in FILTERS else 1) * len(BLOCKS) and over(t, "lift", "excess", "beyond")
    return dict(ANSWER=out, PASSED=bool(out["1"] and out["2"] and out["3"]), REST_OF_THE_HOUR=rest, BOOK_PICKED=book, ROCKET_PICKED=rocket, FILTERS=simple)


def baseline(rows, hours):
    """Always following the break: every trigger, by epoch, in WILD full hours, in all full hours, and with the book. And how many hours there were to choose from."""
    out, whole = [], rows.whole_hour.to_numpy()
    book = (rows.time >= BOOK_LEARNS).to_numpy()
    for block in BLOCKS:
        for where, on in (("WILD", whole & rows.wild.to_numpy()), ("EVERY_HOUR", whole), ("WILD_HALF_HOURS", ~whole & rows.wild.to_numpy())):
            for target in TARGETS:
                for epoch, names in ((rows.epoch.to_numpy(), EPOCHS), (np.where(book, 0, -1), (WITH_BOOK,))):
                    j = Judge(rows, np.where(on, epoch, -1), names, block)
                    out += [dict(hours=where, target=target, **{k: v for k, v in r.items() if not k.startswith(("picked", "lift", "beyond"))}) for r in j.picked(np.ones(len(rows)), target)]
    full = (hours["bars"] == state.BARS).to_numpy() & (new_york.minute(hours.time) % 60 == 0) & (hours.epoch >= 0).to_numpy()
    many = hours[full].groupby("epoch").agg(hours=("wild", "size"), wild=("wild", "sum"), weeks=("week", "nunique"))
    return pd.DataFrame(out), many


def ready(until, book):
    s, hours = state.load(until)
    if not book:
        return s, hours, None, None
    now, side = pd.DatetimeIndex(s.rows.time).as_unit("ns").asi8, s.rows.side.to_numpy()
    b = state.Book(state.minutes())
    lines, good = b.lines(now, side)
    return s._replace(x=pd.concat([s.x, b.fields(now, side)], axis=1)), hours, lines, good


def count(s, hours, good):
    """What there is, and nothing of how it ended."""
    rows, x = s.rows, s.x
    on = (rows.wild & rows.whole_hour).to_numpy()
    print(baseline(rows.assign(**{k: 0.0 for t in TARGETS.values() for k in (t[0], *(f"{n}{t[1]}" for n in state.RACES))}), hours)[1].to_string())
    print(rows[on].groupby("epoch").agg(triggers=("k", "size"), weeks=("week", "nunique"), up=("side", lambda v: (v > 0).mean()), bar=("bar", "mean")).to_string())
    print("rows in all", len(rows), "wild", int(rows.wild.sum()), "wild full hours", int(on.sum()))
    print("with a field, percent, by year, wild full hours")
    print((100 * np.isfinite(x[on]).groupby(rows.year[on]).mean()).round(0).astype(int).T.to_string())
    if good is not None:
        print("15 good minutes, percent", round(100 * good[on & (rows.time >= BOOK_LEARNS).to_numpy()].mean(), 1))
    print(x[on].describe(percentiles=[0.05, 0.5, 0.95]).T.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--run", type=Path, help="a new folder")
    parser.add_argument("--until", type=int, help="no price from this year on")
    parser.add_argument("--coin", type=int, help="seed of the invented answers")
    parser.add_argument("--processes", type=int, default=7)
    a = parser.parse_args()
    if bool(a.count) == bool(a.run):
        parser.error("choose one of --count and --run")
    began, until = time.time(), SEALED_FROM if a.until is None else pd.Timestamp(f"{a.until}-01-01", tz="UTC")
    s, hours, lines, good = ready(until, a.until is None)
    print("triggers", len(s.rows), "seconds", round(time.time() - began), flush=True)
    if a.count:
        return count(s, hours, good)
    a.run.mkdir()
    rows = s.rows
    if a.coin is not None:
        many = {"hit": np.full(len(rows), state.BARS), "hit_rest": state.BARS - 1 - rows.bar.to_numpy()}
        rows = rows.assign(**{k: state.one_coin(s.path, s.there, n, a.coin) for k, n in many.items()}, **{f"{k}{t}": np.nan for k in ("back", "still", "mirror", "ended") for t in ("", "_rest")})
        s = s._replace(rows=rows)
    source = checked.code()
    judged = (rows.wild & rows.whole_hour & (rows.epoch >= 0)).to_numpy()
    odds, notes = walk(rows, s.x[[n for g in SETS["ALL"] for n in state.GROUPS[g]]], a.processes)
    book = None if lines is None else with_book(rows, s.x[list(state.BOOK)], odds["ALL hit"], lines, good)
    tables, answer = judge(s, odds, book, judged)
    tables["ALWAYS_FOLLOW"], many = baseline(rows, hours)
    for name, t in tables.items():
        t.to_csv(a.run / f"{name}.csv", index=False)
    pd.concat([rows, s.x.drop(columns="bar"), pd.DataFrame({f"odds {k}": v for k, v in (odds | {f"{k} hit": v for k, v in (book or {}).items()}).items()})], axis=1).assign(judged=judged).to_parquet(a.run / "TRIGGERS.parquet")
    (a.run / "RESULT.json").write_text(json.dumps(dict(plan=[__doc__, state.__doc__], until=str(until), coin=a.coin, **answer, hours={EPOCHS[int(k)]: {n: int(v) for n, v in r.items()} for k, r in many.iterrows()}, notes=notes, how=HOW, small=SMALL, source=source,
                                                       seconds=round(time.time() - began)), indent=1) + "\n")
    print(json.dumps({k: v for k, v in answer.items()}), "seconds", round(time.time() - began), flush=True)


if __name__ == "__main__":
    main()
