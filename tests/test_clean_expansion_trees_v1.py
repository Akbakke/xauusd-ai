"""The trees learn only from windows that were over long before the year they tell, find what is there, and find nothing where there is nothing. Invented markets only."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from gx1.data import outside
from gx1.features import new_york
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees
from gx1.models import regime_hmm

UTC = dict(tz="UTC")
FIELDS = trees.names(g for g in trees.GROUPS if g != "REGIME")
HIDDEN = "r60"  # the one field that knows how wild the week is
HOW = dict(trees.HOW)  # of the plan


@pytest.fixture(scope="module", autouse=True)
def small_leaves():
    """The invented market has 6,500 starts, and leaves of a thousand are too coarse for it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trees, "HOW", dict(HOW, min_data_in_leaf=300))
        yield


def starts(first="2009-06-01", last="2012-12-31", clocks=("03:00", "08:00", "08:05", "08:30", "08:35", "13:35", "14:00"), zone=label.ZONE):
    """A few starts a day."""
    time = pd.DatetimeIndex(np.sort(np.concatenate([(pd.bdate_range(first, last) + pd.Timedelta(f"{c}:00")).to_numpy() for c in clocks]))).tz_localize(zone).tz_convert("UTC")
    bars = np.where(time.minute % 30 == 0, label.LONG, label.SHORT)
    day = (time.tz_convert(label.ZONE).tz_localize(None) + label.SEVEN).floor("D")
    year = day.year.to_numpy()
    return pd.DataFrame(dict(at=np.arange(len(time)), bars=bars, time=time, end=time + pd.to_timedelta(bars * 5, unit="min"), week=day - pd.to_timedelta(day.dayofweek, unit="D"), year=year,
                             epoch=np.select([year < 2011, year <= 2021, year <= 2024], [-1, 0, 1], 2)))


def market(seed=0):
    """Weeks are calm or wild, and the clock and the releases count too. Only HIDDEN tells of the week. Everything else in the fields of the market is noise."""
    rng, rows = np.random.default_rng(seed), starts()
    week = pd.factorize(rows.week)[0]
    wild = rng.normal(size=week.max() + 1)[week]
    x = pd.DataFrame(rng.normal(size=(len(rows), len(FIELDS))).astype(np.float32), columns=FIELDS)
    x["ny_minute"], x["weekday"], x["offset"] = new_york.minute(rows.time), new_york.weekday(rows.time), rows.bars * 5
    x[HIDDEN] = wild + rng.normal(size=len(rows)) / 4
    minute = new_york.local(rows.time).to_numpy().astype("datetime64[m]").astype(np.int64)
    days = pd.bdate_range("2009-06-01", "2027-01-01")
    due = 0
    for k, kind in enumerate(outside.EVENTS):
        dates = np.sort(rng.choice(days, len(days) // 15, replace=False)) + np.timedelta64(8 * 60 + 30 if k % 3 else 14 * 60, "m")
        waits = np.append(dates.astype("datetime64[m]").astype(np.int64), 2**40)
        x[f"to_{kind}"] = np.minimum(waits[np.searchsorted(waits, minute)] - minute, 4320)
        due = due + (x[f"to_{kind}"] < 60)
    x["soon"] = due
    lift = -2 + 1.2 * wild + 1.0 * (due > 0) + 0.8 * np.isin(x.ny_minute, (510, 515, 840))
    size = np.exp(0.5 * lift + 0.4 * rng.normal(size=len(rows)))
    clean = (rng.random(len(rows)) < expit(lift)).astype(float)
    known = pd.date_range(rows.time.iloc[0].normalize(), rows.time.iloc[-1], freq="h")
    hours = pd.DataFrame(dict(known=known, x=np.repeat(rng.normal(size=len(known) // 30 + 1), 30)[: len(known)] + rng.normal(size=len(known)) / 2))
    return rows.assign(size=size, dominant=size * 0.7, opposite=size * 0.3, reach=size / 300, clean=clean), x.astype(np.float32), hours


def told(rows, x, hours, year):
    """One year in this process."""
    trees._hold(trees.shared(rows, x, hours))
    return trees.one_fold(year)


def only(monkeypatch, *some):
    """Fewer models, where the question is not about all of them."""
    monkeypatch.setattr(trees, "SETS", {n: trees.SETS[n] for n in some})
    monkeypatch.setattr(trees, "SIZED", ())


def auc(rows, got, name):
    return roc_auc_score(rows.clean.to_numpy()[got[0]], got[1][name])


@pytest.fixture(scope="module")
def planted():
    return market()


@pytest.fixture(scope="module")
def found(planted):
    return told(*planted, 2012)


# Folds


@pytest.fixture(scope="module")
def whole():
    return starts(last="2026-06-30", clocks=("00:00", "13:30", "13:35", "23:00"), zone="UTC")


def test_every_year_is_told_once_and_nothing_is_learned_from_it(whole):
    made = trees.folds(whole, range(trees.FIRST, trees.LAST + 1))
    assert [f.year for f in made] == list(range(2010, 2027))
    told_ = np.concatenate([f.test for f in made])
    assert np.array_equal(told_, np.flatnonzero(whole.time >= "2010-01-01"))
    for f in made:
        assert (whole.time.iloc[f.test].dt.year == f.year).all()
        assert pd.Timestamp(f"{f.year}-01-01", **UTC) - whole.end.iloc[f.learn].max() >= trees.GAP
        assert whole.time.iloc[f.stop].min() - whole.end.iloc[f.fit].max() >= trees.GAP
        assert np.isin(f.stop, f.learn).all() and np.isin(f.fit, f.learn).all() and not np.isin(f.fit, f.stop).any() and not np.isin(f.test, f.learn).any()
        assert f.stop[-1] == f.learn[-1] and f.fit[0] == f.learn[0] == 0


def test_folds_are_those_of_a_slow_count(whole):
    for year in (2010, 2011, 2012, 2013, 2020):
        f, last = trees.folds(whole, [year])[0], pd.Timestamp(f"{year}-01-01", **UTC) - pd.Timedelta("5D")
        learn = [i for i, e in enumerate(whole.end) if e <= last]
        first = whole.time[0]
        mark = last - pd.DateOffset(years=1) if first + pd.DateOffset(years=3) <= last else last - (last - first) / 4
        stop = [i for i in learn if whole.time[i] >= mark]
        fit = [i for i in learn if whole.end[i] <= whole.time[stop[0]] - pd.Timedelta("5D")]
        assert f.learn.tolist() == learn and f.stop.tolist() == stop and f.fit.tolist() == fit
    spans = {y: whole.time.iloc[f.stop].agg(["min", "max"]) for y in (2012, 2013) for f in trees.folds(whole, [y])}
    assert (spans[2012]["max"] - spans[2012]["min"]).days < 240 and 355 < (spans[2013]["max"] - spans[2013]["min"]).days < 367  # 31 months, and 43


def test_a_window_that_ends_just_at_the_gap_is_the_last_one_learned():
    rows = starts(last="2011-02-01", clocks=("13:00",), zone="UTC")
    extra = pd.DatetimeIndex(["2010-12-26 23:00", "2010-12-26 23:05", "2010-12-26 23:10"], **UTC)
    rows = pd.concat([rows, pd.DataFrame(dict(time=extra, end=extra + pd.Timedelta("1h")))]).sort_values("time", ignore_index=True)
    assert rows.time[trees.folds(rows, [2011])[0].learn[-1]] == extra[0]


def test_a_year_without_rows_stops_the_run(whole):
    with pytest.raises(ValueError, match="EMPTY_YEAR 2027"):
        trees.folds(whole, [2027])


# Sets and the table


def test_sets_are_those_of_the_plan():
    assert trees.names(trees.SETS["CLOCK"]) == [*trees.GROUPS["CLOCK"], *trees.GROUPS["CALENDAR"]]
    full = trees.names(trees.SETS["FULL"])
    assert len(set(full)) == len(full) and sorted(full) == sorted([*FIELDS, *regime_hmm.NAMES])
    for name, missing in {"NO_HMM": {"REGIME"}, "NO_CROSS": {"CROSS"}, "HMM": {"VOLATILITY", "CROSS"}, "VOL": {"REGIME", "CROSS"}, "CLOCK": {"REGIME", "CROSS", "VOLATILITY"}, "FULL": set()}.items():
        assert set(trees.GROUPS) - set(trees.SETS[name]) == missing
    assert all("REGIME" not in s[:-1] for s in trees.SETS.values())


def test_table_is_a_slow_count(planted):
    rows, x, _ = planted
    fold = trees.folds(rows, [2012])[0]
    got = trees.table(*trees.cells(rows, x), rows.clean.to_numpy(), fold.learn, fold.test)
    waits = [tuple(w if w < 60 else None for w in line) for line in x[[f"to_{k}" for k in outside.EVENTS]].to_numpy().tolist()]
    slot, clean, none = list(zip(x.ny_minute // 30, rows.bars)), rows.clean.tolist(), (None,) * len(outside.EVENTS)
    usual, release, seen = np.mean([clean[i] for i in fold.learn]), np.mean([clean[i] for i in fold.learn if waits[i] != none]), set()
    for i, value in zip(fold.test[::5], got[::5]):
        if waits[i] != none:
            like, towards, extra = [clean[j] for j in fold.learn if waits[j] == waits[i]], release, 20
        else:
            like, towards, extra = [clean[j] for j in fold.learn if waits[j] == none and slot[j] == slot[i]], usual, 50
        share = (sum(like) + extra * towards) / (len(like) + extra)
        assert value == pytest.approx(np.log(share / (1 - share)), abs=1e-9)
        seen.add((waits[i], slot[i]))
    assert len(seen) > 10


def test_table_knows_what_is_due_in_the_window_and_what_came_five_minutes_ago():
    """08:00, 08:05, 08:30 and 08:35 on a day with two releases at 08:30, 07:35 whose window ends with them, and the same on a day with none."""
    rows = pd.DataFrame(dict(bars=[12, 11, 12, 11, 11] * 2))
    x = pd.DataFrame(dict(offset=5.0 * rows.bars, ny_minute=[480, 485, 510, 515, 455] * 2, **{f"{way}_{k}": 999.0 for way in ("to", "since") for k in trees.outside.EVENTS}))
    for kind in ("cpi", "gdp"):
        x.loc[:4, f"to_{kind}"], x.loc[3, f"since_{kind}"] = [30, 25, 0, 4320, 55], 5
    x.loc[5:, "to_fomc"] = np.nan
    cell, due = trees.cells(rows, x)
    assert due.tolist() == [True] * 4 + [False] * 6 and len(set(cell[:4])) == 4 and not set(cell[:4]) & set(cell[4:]) and cell[4] == cell[9]
    x.loc[3, "since_gdp"] = 1440
    assert trees.cells(rows, x)[0][3] not in cell[:3] and trees.cells(rows, x)[1][3]  # one release is not two


def test_table_is_finite_when_nothing_was_clean():
    cell, due, learn = np.array([0, 0, 1, 2]), np.array([False, False, True, True]), np.array([0, 1])
    assert np.allclose(trees.table(cell, due, np.zeros(4), learn, np.array([2, 3])), np.log(trees.SURE / (1 - trees.SURE)))


# What the trees find


def test_a_planted_field_is_found_by_those_who_see_it(planted, found):
    rows = planted[0]
    best = roc_auc_score(rows.clean.to_numpy()[found[0]], planted[1][HIDDEN].to_numpy()[found[0]])
    seeing, blind = {n: auc(rows, found, n) for n in ("VOL", "NO_HMM", "NO_CROSS", "FULL")}, {n: auc(rows, found, n) for n in ("TABLE", "CLOCK", "HMM")}
    assert min(seeing.values()) > max(best, 0.75) and max(blind.values()) < 0.66 < min(seeing.values())
    assert min(blind[n] for n in ("TABLE", "CLOCK")) > 0.55  # the clock and the releases are known to them
    note = found[3]
    assert next(iter(note["strongest"])) == HIDDEN and len(note["strongest"]) == 15 and note["groups"]["VOLATILITY"] > 0.5 and sum(note["groups"].values()) == pytest.approx(1, abs=1e-3)


def test_sizes_are_quantiles_and_know_the_week(planted, found):
    rows = planted[0]
    test, log = found[0], np.log(planted[0]["size"].to_numpy())
    for name in trees.SIZED:
        q = found[2][name]
        assert q.shape == (len(test), 3) and np.allclose((log[test][:, None] <= q).mean(0), trees.QUANTILES, atol=0.07)
    loss = {n: np.mean([np.maximum(a * (d := log[test] - q[:, i]), (a - 1) * d).mean() for i, a in enumerate(trees.QUANTILES)]) for n, q in found[2].items()}
    assert loss["FULL"] < 0.85 * loss["CLOCK"] and len(rows) == len(log)


def test_nothing_is_found_where_the_weeks_are_mixed(planted, found, monkeypatch):
    """The answers of another week at the same clock time: the clock is worth as much as before, and what the fields say of the market nothing."""
    (rows, x, hours), gap = planted, []
    only(monkeypatch, "CLOCK", "HMM", "VOL", "FULL")
    for seed in (1, 2, 3):
        mixed = label.swapped(rows.assign(epoch=0), seed)
        got = told(mixed, x.iloc[mixed["at"]].reset_index(drop=True), hours, 2012)
        gap.append([auc(mixed, got, n) - auc(mixed, got, "CLOCK") for n in ("FULL", "VOL", "HMM")])
        assert len(mixed) > 0.9 * len(rows) and auc(mixed, got, "CLOCK") > 0.55
    assert np.mean(gap, 0).max() < 0.02 < auc(rows, found, "FULL") - auc(rows, found, "CLOCK") - 0.1


def test_no_answer_or_field_from_the_gap_or_later_changes_what_was_learned(planted, found):
    """Everything from the gap on is exchanged: answers, hours, and the fields of other starts. The fields of the tested starts in the first half-year are left."""
    rows, x, hours = (d.copy() for d in planted)
    rng, late = np.random.default_rng(5), (rows.end > pd.Timestamp("2012-01-01", **UTC) - trees.GAP).to_numpy()
    asked = (rows.time >= "2012-01-01") & (rows.time < "2012-07-01")
    for k in ("clean", "size"):
        rows.loc[late, k] = rng.permutation(1 - rows[k][late] if k == "clean" else 9 * rows[k][late])
    x[late & ~asked] = rng.normal(size=(int((late & ~asked).sum()), x.shape[1])).astype(np.float32) * 50
    hours.loc[hours.known >= "2012-07-01", "x"] = 7.0
    test, scores, sizes, note = told(rows, x, hours, 2012)
    same = asked.to_numpy()[test]
    assert np.array_equal(test, found[0]) and same.sum() > 800 and note["trees"] == found[3]["trees"] and note["size_trees"] == found[3]["size_trees"]
    for before, now in ((found[1], scores), (found[2], sizes)):
        for name in before:
            assert np.array_equal(before[name][same], now[name][same]), name


def test_an_answer_before_the_gap_does_count(planted, found, monkeypatch):
    """The test above would be worth nothing if the answers were never read."""
    only(monkeypatch, "CLOCK", "FULL")
    rows = planted[0].copy()
    early = np.flatnonzero(rows.end <= pd.Timestamp("2012-01-01", **UTC) - trees.GAP)[-400:]
    rows.loc[early, "clean"] = 1 - rows.clean[early]
    _, scores, _, _ = told(rows, *planted[1:], 2012)
    assert all((scores[n] != found[1][n]).mean() > 0.9 for n in scores)


# How they are learned


def test_settings_are_those_of_the_plan():
    """One number changed by a slip would be a run of another plan."""
    assert HOW == dict(objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10,
                             max_bin=127, deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1)
    assert (trees.LEAST, trees.MOST, trees.PATIENCE, trees.SEEDS, trees.SIZED, trees.QUANTILES) == (20, 1500, 60, (1, 2, 3), ("CLOCK", "FULL"), (0.5, 0.75, 0.9))
    assert (trees.GAP, trees.FIRST, trees.LAST, trees.SLOT_ROWS, trees.RELEASE_ROWS) == (pd.Timedelta("5D"), 2010, 2026, 50, 20)


def test_a_forecast_is_the_mean_of_three_seeds_and_sizes_are_asked_in_logs(planted, monkeypatch):
    rows, x, hours = planted
    rows, asked = rows.assign(size=rows["size"].where(rows.index > 0, 0.0)), []
    answer = {("binary", s): 10.0**s for s in (1, 2, 3)} | {("quantile", 1, q): q for q in (0.5, 0.75, 0.9)}  # which seed and question gives which number
    monkeypatch.setattr(trees, "grown", lambda see, y, fold, hows: asked.append(y) or (np.array([np.full(len(fold.test), answer[tuple(h[k] for k in ("objective", "seed", "alpha") if k in h)]) for h in hows]),
                                                                                       [20] * len(hows), np.ones(see(fold.fit, 0).shape[1])))
    test, scores, sizes, _ = told(rows, x, hours, 2012)
    assert all((scores[n] == 370).all() and scores[n].shape == test.shape for n in trees.SETS) and all((sizes[n] == [0.5, 0.75, 0.9]).all() and sizes[n].shape == (len(test), 3) for n in trees.SIZED)
    logs = np.log(np.r_[0.01, rows["size"][1:]])  # a window where the price stood still
    assert [np.array_equal(y, rows.clean) for y in asked] == [True, False, *[True] * 6, False] and all(np.allclose(asked[i], logs, rtol=1e-12) for i in (1, 8))


def test_the_hmm_learns_until_the_end_of_each_part(planted, monkeypatch):
    rows, x, hours = planted
    asked, seen = [], []
    monkeypatch.setattr(trees.regime_hmm, "fields", lambda h, until, times: asked.append(until) or pd.DataFrame(np.full((len(times), 4), len(asked)), columns=regime_hmm.NAMES))
    monkeypatch.setattr(trees, "grown", lambda see, y, fold, hows: seen.append([see(p, k) for p, k in ((fold.fit, 0), (fold.stop, 0), (fold.learn, 1), (fold.test, 1))]) or (np.zeros((len(hows), len(fold.test))), [1] * len(hows), np.ones(seen[-1][0].shape[1])))
    told(rows, x, hours, 2012)
    fold = trees.folds(rows, [2012])[0]
    assert asked == [rows.end[fold.fit].max(), rows.end[fold.learn].max()] and asked[0] < rows.time[fold.stop[0]] <= asked[1] < pd.Timestamp("2011-12-28", **UTC)
    order = [n for name in trees.SETS for n in ([name] * 2 if name in trees.SIZED else [name])]
    assert len(seen) == len(order)
    for name, parts in zip(order, seen):
        own = [n for n in trees.names(trees.SETS[name]) if n in FIELDS]
        for part, k, v in zip((fold.fit, fold.stop, fold.learn, fold.test), (1, 1, 2, 2), parts):
            assert v.dtype == np.float32 and np.array_equal(v[:, : len(own)], x[own].to_numpy()[part]) and (v[:, len(own):] == k).all()
            assert v.shape[1] == len(trees.names(trees.SETS[name]))


def test_trees_are_counted_on_stop_and_learned_again_on_learn(planted, monkeypatch):
    """The number is that of the lowest loss on `stop` that the next PATIENCE trees did not beat, between LEAST and MOST, and the forecast is that of a model learned on all of `learn`."""
    import lightgbm

    rows, x, _ = planted
    fold, clean, own = trees.folds(rows, [2012])[0], rows.clean.to_numpy(), x[[HIDDEN, "ny_minute", "soon"]].to_numpy()
    how = dict(trees.HOW, seed=3)
    asked = []
    told_, count, gain = trees.grown(lambda part, k: asked.append((part.tolist(), k)) or own[part], clean, fold, [how])
    assert sorted(asked) == sorted((part.tolist(), k) for part, k in ((fold.fit, 0), (fold.stop, 0), (fold.learn, 1), (fold.test, 1)))  # the HMM that stops the trees has not seen `stop`
    model = lightgbm.train(how, lightgbm.Dataset(own[fold.fit], clean[fold.fit], params=how), 500)
    y = clean[fold.stop]
    loss = [np.mean(np.logaddexp(0, s) - y * s) for s in (model.predict(own[fold.stop], raw_score=True, num_iteration=n) for n in range(1, 501))]
    best = next(n for n in range(500) if loss[n] == min(loss[: n + trees.PATIENCE + 1])) + 1
    assert count == [best] and trees.LEAST < best < 440
    again = lightgbm.train(how, lightgbm.Dataset(own[fold.learn], clean[fold.learn], params=how), count[0]).predict(own[fold.test], raw_score=True)
    assert np.allclose(told_[0], again) and gain.argmax() == 0
    monkeypatch.setattr(trees, "MOST", 30)
    assert trees.grown(lambda part, k: own[part], clean, fold, [how])[1] == [30]
    two = trees.grown(lambda part, k: own[part], clean, fold, [dict(how, seed=4), how])[0]  # a model is the same whoever shares its data, up to the 200,000 rows that LightGBM measures its bins on
    assert not np.array_equal(*two) and np.array_equal(two[1], trees.grown(lambda part, k: own[part], clean, fold, [how])[0][0])
    noise = np.random.default_rng(1).permutation(clean)
    assert trees.grown(lambda part, k: own[part], noise, fold, [how])[1] == [trees.LEAST]


# The whole walk


def test_walk_in_other_processes_gives_the_same(planted, found, monkeypatch, capfd):
    import os

    rows, x, hours = planted
    before = dict(os.environ)
    scores, sizes, notes = trees.walk(rows, x, hours, [2011, 2012], 2)
    assert dict(os.environ) == before and capfd.readouterr().out.count("done after") == 2
    assert list(scores) == ["TABLE", *trees.SETS] and list(sizes) == list(trees.SIZED) and [n["year"] for n in notes] == [2011, 2012]
    inside = rows.time.dt.year.isin([2011, 2012]).to_numpy()
    for v in (*scores.values(), *sizes.values()):
        assert v.dtype == np.float32 and len(v) == len(rows) and np.array_equal(np.isfinite(v if v.ndim == 1 else v.all(1) * v.sum(1)), inside)
    for name in scores:
        assert np.array_equal(scores[name][found[0]], found[1][name].astype(np.float32)), name
    for name in sizes:
        assert np.array_equal(sizes[name][found[0]], found[2][name].astype(np.float32)), name
    assert {k: v for k, v in notes[1].items() if k != "seconds"} == {k: v for k, v in found[3].items() if k != "seconds"}


def test_fields_that_do_not_fit_stop_the_run(planted):
    rows, x, hours = planted
    for wrong in (x.drop(columns=HIDDEN), x.iloc[1:], x.assign(more=1.0)):
        with pytest.raises(ValueError, match="FIELDS_DIFFER"):
            trees.shared(rows, wrong, hours)


def test_ready_hands_everything_on(monkeypatch):
    bars, seen = SimpleNamespace(name="bars"), {}
    monkeypatch.setattr(trees.data, "load", lambda end, since: seen.update(end=end, since=since) or bars)
    monkeypatch.setattr(trees.data, "atr", lambda b: "atr")
    monkeypatch.setattr(trees.label, "rows", lambda b, a: ("rows", b, a))
    monkeypatch.setattr(trees.unrest_v1, "fields", lambda b, a, r: ("x", b, a, r))
    monkeypatch.setattr(trees.unrest_v1, "hours", lambda b: ("hours", b))
    got = trees.ready("2015-01-01")
    assert seen == dict(end="2015-01-01", since="2009-06-01")
    assert got.bars is bars and got.atr == "atr" and got.rows == ("rows", bars, "atr") and got.x == ("x", bars, "atr", got.rows) and got.hours == ("hours", bars)
