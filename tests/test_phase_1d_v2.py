"""The run of phase 1D on the steady ruler: the right forecasts are held against each other, every model gets the same chances for releases, and the demands of the plan are read the way they are written. Invented starts only."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from gx1.data import outside
from gx1.features import new_york
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, steady_expansion as steady
from gx1.studies import expansion_score_v1 as score, phase_1d_v1 as first, phase_1d_v2 as phase

ZONE, EVENTS = "America/New_York", list(outside.EVENTS)
CLOCK = {"02:00": -3.0, "08:00": -2.2, "08:30": -1.5, "08:35": -1.8, "13:00": -2.0}  # how clean it is at each start
LIFT = dict(cpi=0.8, fomc=1.2, gdp=0.5, nfp=2.0, ppi=0.6, retail=1.0)  # and how much cleaner with a release in the window or just before it
SIZED = ("CLOCK", "TREES", "NET", "MODEL")
ALL = ["1a", "1b", "2", "3", "4", "6", "7", "8", "9", "10"]


def invented(seed=1, lift=LIFT, later=0.0):
    """Five starts a day from 2010 to June 2026. The clock, a mood of the day and the releases decide what is clean. A release comes at 08:30 every fourth day, and sometimes two. From 2022 all hours are `later` cleaner."""
    rng, day = np.random.default_rng(seed), pd.bdate_range("2010-01-04", "2026-06-29")
    n, many = len(day) * len(CLOCK), len(CLOCK)
    time = pd.DatetimeIndex(np.sort(np.concatenate([(day + pd.Timedelta(f"{t}:00")).to_numpy() for t in CLOCK]))).tz_localize(ZONE).tz_convert("UTC")
    hour, year = np.tile(list(CLOCK), len(day)), np.repeat(day.year.to_numpy(), many)
    clock, mood = np.tile(list(CLOCK.values()), len(day)), np.repeat(rng.normal(0, 1, len(day)), many)
    x = pd.DataFrame({k: np.zeros(n) for k in trees.names(steady.SETS["TREES"])}).assign(ny_minute=new_york.minute(time), offset=np.where(hour == "08:35", 55.0, 60.0), vix=np.arange(n))  # the line, to know it again
    x["h1_vs_20d"] = np.where(np.arange(n) % 50 == 7, np.nan, np.random.default_rng([seed, 1]).normal(-0.05, 0.4, n))  # only V1 has to do with it
    comes = (rng.random((len(day), 6)) < 1 / 24) * 1.0
    for k, kind in enumerate(EVENTS):
        on = np.repeat(comes[:, k] > 0, many)
        x[f"to_{kind}"], x[f"since_{kind}"] = np.select([on & (hour == "08:00"), on & (hour == "08:30")], [30.0, 0.0], 4320.0), np.where(on & (hour == "08:35"), 5.0, 1440.0)
    lift = np.repeat(comes @ [lift[k] for k in EVENTS], many) * np.isin(hour, ("08:00", "08:30", "08:35"))
    truth = expit(clock + mood + lift + later * (year >= 2022))
    clean = (rng.random(n) < truth).astype(float)
    size = np.exp(0.3 * (clock + mood + lift) + rng.normal(0.5, 0.3, n)) + clean
    local = time.tz_convert(ZONE).tz_localize(None).normalize()
    bars = np.where(hour == "08:35", 11, 12)
    rows = pd.DataFrame({"at": np.arange(n) * 6 + 100, "bars": bars, "time": time, "end": time + pd.to_timedelta(bars * 5, unit="min"), "size": size, "dominant": np.where(clean > 0, 1.6, 0.8), "opposite": np.where(rng.random(n) < 0.3, 0.6, 0.2) * (clean == 0) + 0.1 * clean,
                         "reach": 1e-3 * size * np.exp(rng.normal(0, 0.2, n)), "clean": clean, "week": local - pd.to_timedelta(local.dayofweek, unit="D"), "year": year, "epoch": np.select([year < 2011, year <= 2021, year <= 2024], [-1, 0, 1], 2)})
    return SimpleNamespace(rows=rows, x=x, clock=clock, mood=mood, lift=lift, truth=truth, kind=steady.kinds(rows, x), over=x.h1_vs_20d.astype("float32").fillna(0.0).to_numpy(float), releases=time[(hour == "08:30") & (np.repeat(comes.sum(1), many) > 0)])


@pytest.fixture(scope="module")
def world():
    return invented()


def told(w, knows=0.0):
    """What the models say. None of them knows more of the releases than `knows` of their lift, and MODEL alone knows the whole mood."""
    raw = {k: w.clock + part * w.mood + knows * w.lift for k, part in dict(TABLE=0, RULE=0.25, CLOCK=0, TREES=0.3, NET=0.3, MODEL=1.0, V1=0.25).items()}
    middle = {k: 0.3 * raw[k] + 0.6 for k in SIZED}
    return raw, {k: np.c_[v, v + 0.25, v + 0.45] for k, v in middle.items()}


def judged(out, w, raw, sizes, coin=None):
    return phase.judge(out, w.rows, raw, sizes, 0.6 * w.truth if coin is None else coin, w.releases, w.kind)


@pytest.fixture(scope="module", autouse=True)
def few_draws():
    """300 instead of 2000, which would take minutes here. What is planted is so large that the ends of an interval need no more."""
    with pytest.MonkeyPatch.context() as patch:
        for f in (score.judged, score.sized, score.reliability, score.inside_large, score.against_coin, score.in_price):
            assert f.__defaults__[:2] == (2000, 29)
            patch.setattr(f, "__defaults__", (300, *f.__defaults__[1:]))
        yield


@pytest.fixture(scope="module")
def whole(world, tmp_path_factory):
    """One judgement, and the folder with its tables."""
    out = tmp_path_factory.mktemp("judged")
    return judged(out, world, *told(world)), out


@pytest.fixture
def quick(monkeypatch):
    """Only the sets, pairs and numbers that an answer rests on, and none of the tables that are only shown."""
    every = phase.sets
    monkeypatch.setattr(phase, "SHOWN", (("MODEL", "PLAIN"),))
    monkeypatch.setattr(score, "BETTER", {k: score.BETTER[k] for k in ("auc", "brier", "top10", "pinball")})
    monkeypatch.setattr(phase, "ALONE", ("ANY_RELEASE",))
    monkeypatch.setattr(phase, "sets", lambda *a: {k: v for k, v in every(*a).items() if k in ("ALL60", "ANY_RELEASE")})
    for name in ("reliability", "inside_large", "makeup", "by_year"):
        monkeypatch.setattr(score, name, lambda *a: pd.DataFrame())


@pytest.fixture(scope="module")
def unmoved(world):
    """The chances put right on the models' own forecasts, and no more."""
    return {k: score.calibrated(v, world.rows.clean, world.rows.year, 2010) for k, v in told(world)[0].items()}


@pytest.fixture(scope="module")
def chances(world, unmoved):
    """The chances as the plan says them: then moved for releases, as learned from test year 2012 on. PLAIN is MODEL before that."""
    return {k: steady.released(v, world.rows.clean, world.rows.year, world.kind, 2011) for k, v in unmoved.items()} | dict(PLAIN=unmoved["MODEL"])


def both(got):
    return list(got["MAIN"].values())


# The answers


def test_every_question_is_a_yes_when_it_is_planted(whole):
    got, _ = whole
    assert list(got["MAIN"]) == ["weeks drawn 1 at a time", "weeks drawn 8 at a time"] and all(list(v) == ALL for v in both(got))
    assert all(v == dict.fromkeys(ALL, 1) for v in both(got)) and got["ANSWER"] == dict.fromkeys([*ALL, "5"], 1) and got["PASSED"] is True
    assert got["QUESTION_5"]["kept"] and all(0.8 < got["QUESTION_5"][e]["slope"] < 1.25 for e in phase.NEW) and got["SIGNALS"]["1a"] is True
    json.dumps(got)


def test_a_model_that_knows_only_clock_and_calendar_passes_nothing(world, quick, tmp_path):
    """Everybody knows the clock and how much each release gives, and a little noise besides. No chance is missed at releases, so they have nothing to gain there either."""
    rng, (raw, sizes) = np.random.default_rng(2), told(world)
    n = len(world.rows)
    noise = {k: world.clock + world.lift + 0.05 * rng.normal(size=n) for k in raw}
    got = judged(tmp_path, world, noise, {k: 0.3 * noise[k][:, None] + [0.6, 0.85, 1.05] + 0.01 * rng.normal(size=(n, 1)) for k in sizes}, world.truth)
    assert not got["PASSED"] and all(v <= 0 for one in both(got) for v in one.values()) and not any(got["SIGNALS"].values()) and all(got["ANSWER"][k] <= 0 for k in ALL)


def test_no_miss_at_releases_is_no_yes_to_question_six(world, quick, tmp_path):
    """The same good model, but one that knows the releases already."""
    got = judged(tmp_path, world, *told(world, 1.0))
    assert [v["6"] for v in both(got)] == [0, 0] and got["ANSWER"]["6"] == 0 and got["ANSWER"]["1a"] == got["ANSWER"]["5"] == 1 and got["PASSED"]
    moved = pd.read_csv(tmp_path / "RELEASES_TOGETHER.csv").set_index("number")
    assert abs(moved.gap["brier"]) < 0.004 and moved.side["brier"] < 1


def test_question_six_must_hold_in_each_epoch_and_keep_its_word(world, quick, tmp_path):
    """A lift that is nearly gone in 2025. One that is first there in 2022: the moves are late, and the chances far too low. And one so small that the gain may be luck."""
    def asked(name, size):
        w = SimpleNamespace(**vars(world))
        part = np.select([w.rows.epoch == 0, w.rows.epoch == 1, w.rows.epoch == 2], size, 0.0)
        w.truth = expit(w.clock + w.mood + part * (w.lift > 0))
        w.rows = w.rows.assign(clean=(np.random.default_rng(3).random(len(w.rows)) < w.truth).astype(float))
        (tmp_path / name).mkdir()
        got = judged(tmp_path / name, w, *told(w))
        together, page = (pd.read_csv(tmp_path / name / f"RELEASES_TOGETHER{f}.csv") for f in ("", "_PAGE"))
        each = pd.read_csv(tmp_path / name / "AGAINST.csv").query("one == 'MODEL' and two == 'PLAIN' and set == 'ANY_RELEASE' and number == 'brier'").set_index("epoch").gap
        m = page.set_index("model").loc["MODEL"]
        return got["ANSWER"]["6"], int(together.set_index("number").side["brier"]), [bool(each[e] > 0) for e in phase.NEW], abs(m["gap"]) / m.base
    yes, side, each, off = asked("gone", (0.9, 1.5, 0.2))
    assert (yes, side, each) == (0, 1, [True, False]) and off < 0.2
    yes, side, each, off = asked("late", (0.0, 2.5, 2.5))
    assert (yes, side, each) == (0, 1, [True, True]) and off > 0.2
    yes, side, each, off = asked("small", (0.5, 0.7, 0.3))
    assert (yes, side, each) == (0, 0, [True, True]) and off < 0.2


def test_passed_needs_one_two_and_three_and_nothing_else(world, quick, tmp_path, monkeypatch):
    """Every second week of the market. What LIFT and the signals say is put in by hand, and only how far the chosen hours went is counted."""
    on = (world.rows.week.diff().gt(pd.Timedelta(0)).cumsum() % 2 == 0).to_numpy()
    w = SimpleNamespace(rows=world.rows[on].reset_index(drop=True), releases=world.releases, **{k: getattr(world, k)[on] for k in ("clock", "mood", "lift", "truth", "kind")})
    raw, sizes = told(w)
    answers, shown = dict.fromkeys(phase.QUESTIONS, 1) | {"7": 0, "8": -1, "9": 0}, {"1a": True, "1b": True}
    monkeypatch.setattr(first, "lift", lambda held, n: answers[n])
    monkeypatch.setattr(first, "signals", lambda tables, n: shown.get(n, False))

    def asked(w=w, coin=None):
        got = judged(tmp_path, w, raw, sizes, coin)
        assert got["PASSED"] == all(got["ANSWER"][k] == 1 for k in ("1a", "1b", "2", "3"))
        return got["PASSED"], [got["ANSWER"][k] for k in ("1a", "1b", "2", "3")], got
    passed, main, got = asked(coin=w.truth)  # no cleaner than the coin, and no better than the trees
    assert passed and main == [1, 1, 1, 1] and [got["ANSWER"][k] for k in ("4", "7", "8", "9")] == [0, 0, -1, 0]
    for i, name in enumerate(("1a", "1b")):
        answers[name] = 0
        assert asked()[:2] == (False, [int(k != i) for k in range(2)] + [1, 1])
        answers[name] = 1
    shown["1a"] = False
    assert asked()[:2] == (False, [1, 1, 0, 1])
    shown["1a"] = True
    chance = [steady.released(score.calibrated(raw[m], w.rows.clean, w.rows.year, 2010), w.rows.clean, w.rows.year, w.kind, 2011) for m in ("MODEL", "CLOCK")]
    ours, clocks = (score.top(np.where(w.rows.bars == 12, c, np.nan), 0.1, w.rows.epoch) for c in chance)
    for seed in range(50):  # the sizes are of any start, and the chosen hours went a little farther in both epochs by luck alone
        size = np.random.default_rng(seed).permutation(w.rows["size"])
        if all(((ours - clocks) * size)[w.rows.epoch == e].sum() > 0 for e in (1, 2)):
            break
    assert asked(SimpleNamespace(**vars(w) | dict(rows=w.rows.assign(size=size))))[:2] == (False, [1, 1, 1, 0])
    price = pd.read_csv(tmp_path / "IN_PRICE.csv").query("model == 'MODEL' and share == 0.1 and epoch in @phase.NEW")
    assert (price.steady_gap > 0).all() and (price.steady_gap_low < 0).any()
    monkeypatch.setattr(first, "signals", lambda tables, n, calls=[]: calls.append(n) or n == "1a" or calls.count("1b") != 2)  # a yes with single weeks, and not with eight together
    passed, main, got = asked()
    assert not passed and main == [1, 1, 0, 1] and [v["2"] for v in both(got)] == [1, 0]


def test_hours_that_are_no_cleaner_than_all_others_are_no_yes_to_question_four(world, quick, tmp_path):
    got = judged(tmp_path, world, *told(world), world.truth - 0.2)  # every hour, chosen or not, is twenty points cleaner than its coin
    coin = pd.read_csv(tmp_path / "COIN.csv").query("model == 'MODEL' and share == 0.1")
    assert (coin.side == 1).all() and (coin.beyond_side < 1).all() and [v["4"] for v in both(got)] == [0, 0]


def test_chances_that_are_far_too_low_do_not_keep_their_word(quick, tmp_path):
    """From 2022 every hour is much cleaner than in the years the chances were put right on. Who is clean is told as well as before."""
    w = invented(later=1.3)
    got = judged(tmp_path, w, *told(w))
    low = got["QUESTION_5"][phase.NEW[0]]
    assert got["ANSWER"]["5"] == 0 and not got["QUESTION_5"]["kept"] and low["promised"] < 0.8 * low["seen"] and got["ANSWER"]["1a"] == 1


# The tables behind them


def slow_sets(w):
    """Which starts are hours, which have to do with a release, and which hours are left when those and 08:30 are gone, by the clock."""
    due, hour, half = set(w.releases), (w.rows.bars == 12).tolist(), (w.x.ny_minute == 510).tolist()
    now, just, soon = ([t + pd.Timedelta(minutes=m) in due for t in w.rows.time] for m in (0, -5, 30))
    on = dict(ALL60=hour, RELEASE=[a and b for a, b in zip(hour, now)], AFTER5=[not a and b for a, b in zip(hour, just)], BEFORE30=[a and b and not c for a, b, c in zip(hour, soon, now)])
    on |= dict(REST=[a and not b and not c for a, b, c in zip(hour, on["BEFORE30"], half)], ANY_RELEASE=np.any([on["RELEASE"], on["AFTER5"], on["BEFORE30"]], 0))
    return {k: np.array(v) for k, v in on.items()}


def test_every_model_is_moved_for_releases_but_plain(world, whole, chances):
    page = pd.read_csv(whole[1] / "PAGE.csv").set_index(["set", "epoch", "model"])
    assert set(page.index.get_level_values("model")) == {"TABLE", "RULE", "CLOCK", "TREES", "NET", "MODEL", "V1", "PLAIN"} and set(page.index.get_level_values("epoch")) == set(score.EPOCHS)
    clean = world.rows.clean.to_numpy()
    for name, on in slow_sets(world).items():
        for e, epoch in enumerate(score.EPOCHS):
            at = on & (world.rows.epoch == e).to_numpy()
            for model, c in chances.items():
                line = page.loc[(name, epoch, model)]
                assert (line["rows"], line.clean, line.lacking) == (at.sum(), clean[at].sum(), 0)
                np.testing.assert_allclose([line["mean"], line.brier, line.base], [c[at].mean(), ((c - clean)[at] ** 2).mean(), clean[at].mean()], rtol=1e-9)
    for e, epoch in enumerate(phase.NEW, 1):  # question 5 is about the chances that were moved
        at = ((world.rows.bars == 12) & (world.rows.epoch == e)).to_numpy()
        np.testing.assert_allclose([whole[0]["QUESTION_5"][epoch][k] for k in ("promised", "seen")], [chances["MODEL"][at].mean(), clean[at].mean()], rtol=1e-9)
    gone = [(page.loc[("ANY_RELEASE", phase.NEW[0], m)]["gap"]) for m in ("PLAIN", "MODEL", "CLOCK", "TABLE", "V1", "RULE")]
    assert gone[0] < -0.08 and max(abs(g) for g in gone[1:]) < 0.05  # all promised too little there, and now none does
    for name in ("NY_0830_NO_RELEASE", "REST"):  # no hour with a release in it is left in either
        still = page.loc[name]
        for e in score.EPOCHS:
            np.testing.assert_array_equal(still.loc[(e, "MODEL")], still.loc[(e, "PLAIN")])


def test_no_chance_is_moved_before_2013_and_2011_teaches_nothing(world, whole, monkeypatch):
    """The chances of 2011 stand on a few months, so what was missed then is no measure. Here they are given by hand, for a line through the scores would still learn from 2011."""
    year = pd.read_csv(whole[1] / "BY_YEAR.csv").set_index(["year", "model"])
    for y in range(2011, 2027):
        assert year.loc[(y, "MODEL")].equals(year.loc[(y, "PLAIN")]) == (y < 2013)

    class Heard(Exception):
        pass

    def heard(rows, chance, *a, **k):
        raise Heard(chance)
    monkeypatch.setattr(score, "calibrated", lambda v, clean, year, first: expit(v))
    monkeypatch.setattr(score, "judged", heard)

    def moved(*garbled):
        w = SimpleNamespace(**vars(world) | dict(rows=world.rows.assign(clean=world.rows.clean.where(~world.rows.year.isin(garbled), 1 - world.rows.clean))))
        with pytest.raises(Heard) as got:
            judged(None, w, *told(w))
        return got.value.args[0]
    was, late, raw = moved(), (world.rows.year >= 2013).to_numpy() & world.kind.any(1), told(world)[0]
    assert set(was) == {*raw, "PLAIN"} and all(np.array_equal(was[k] != expit(raw[k]), late) for k in raw)
    for k, v in moved(2010, 2011).items():
        np.testing.assert_array_equal(v, was[k], err_msg=k)
    for k, v in moved(2012).items():
        assert np.array_equal(v != was[k], late & (k != "PLAIN"))


def test_the_top_is_taken_among_the_hours_and_how_far_it_went_is_the_size(world, whole, chances):
    """Questions 2 and 3, counted from a sorted list."""
    against, price = (pd.read_csv(whole[1] / f"{f}.csv") for f in ("AGAINST", "IN_PRICE"))
    price, rows = price.set_index(["epoch", "model", "share"]), world.rows
    for e, epoch in enumerate(score.EPOCHS):
        at = np.flatnonzero((rows.bars == 12) & (rows.epoch == e))
        many = len(at) / 10

        def top(v, m):  # the last one counts with what is left of a tenth. Nobody ties but the two that know only the clock
            v = v.to_numpy()[at[np.argsort(-chances[m][at], kind="stable")]]
            return (v[: int(many)].sum() + (many % 1) * v[int(many)]) / many
        line = against[(against.one == "MODEL") & (against.two == "TREES") & (against.set == "ALL60") & (against.epoch == epoch) & (against.number == "top10")].iloc[0]
        assert str(line.question) == "7"
        np.testing.assert_allclose([line.value, line.other], [top(rows.clean, m) for m in ("MODEL", "TREES")], rtol=1e-9)
        for m in ("MODEL", "TREES"):
            np.testing.assert_allclose(price.loc[(epoch, m, 0.1)][["size", "bps"]], [top(rows["size"], m), 1e4 * top(rows.reach, m)], rtol=1e-9)
        weight = score.top(np.where(rows.bars == 12, chances["CLOCK"], np.nan), 0.1, rows.epoch) * (rows.epoch == e)
        assert weight.sum() == pytest.approx(many) and price.loc[(epoch, "CLOCK", 0.1)]["size"] == pytest.approx((weight * rows["size"]).sum() / weight.sum())
        ours, clocks = price.loc[(epoch, "MODEL", 0.1)], price.loc[(epoch, "CLOCK", 0.1)]
        assert ours.steady == ours["size"] and ours.steady_gap == pytest.approx(ours["size"] - clocks["size"]) and ours.bps_gap == pytest.approx(ours.bps - clocks.bps) and 0 < ours.steady_gap_low < ours.steady_gap < ours.steady_gap_high
    wide = pd.read_csv(whole[1] / "IN_PRICE_8_WEEKS.csv").set_index(["epoch", "model", "share"])
    np.testing.assert_allclose(wide.steady_gap, price.steady_gap)
    assert not np.allclose(wide.steady_gap_low, price.steady_gap_low)


def test_the_coin_is_also_held_against_the_hours_over_the_limit_of_the_year_before(world, whole, chances):
    """COIN_LIVE, counted from a sorted list: an hour is in when its chance is over the last one that had a place in the top tenth of the hours a year ago."""
    t, rows, hour = pd.read_csv(whole[1] / "COIN_LIVE.csv"), world.rows, (world.rows.bars == 12).to_numpy()
    assert len(t) == 3 * 8 and {*t} == {*pd.read_csv(whole[1] / "COIN.csv")} - {"share"}
    t, lead = t.set_index(["model", "epoch"]), rows.clean.to_numpy() - 0.6 * world.truth
    for m, c in chances.items():
        over = np.zeros(len(rows), bool)
        for y in range(2011, 2027):
            was = np.sort(c[hour & (rows.year == y - 1)])[::-1]
            over |= hour & (rows.year == y).to_numpy() & (c > was[int(np.ceil(len(was) / 10)) - 1])
        for e, epoch in enumerate(score.EPOCHS):
            line, at, every = t.loc[(m, epoch)], over & (rows.epoch == e).to_numpy(), hour & (rows.epoch == e).to_numpy()
            np.testing.assert_allclose([line["rows"], line.seen, line.coin, line.gap, line.beyond], [at.sum(), rows.clean[at].mean(), 0.6 * world.truth[at].mean(), lead[at].mean(), lead[at].mean() - lead[every].mean()], rtol=1e-9, err_msg=m)
            assert line.low < line.gap < line.high and line.beyond_low < line.beyond < line.beyond_high
            assert m != "MODEL" or (line.side == line.beyond_side == 1 and line["rows"] != every.sum() / 10)  # a tenth of last year is not a tenth of this one


def test_the_lead_is_also_shown_with_no_model_moved_for_releases(world, whole, chances, unmoved):
    t, held = (pd.read_csv(whole[1] / f"{f}.csv").set_index(["one", "two", "set", "epoch", "number"]) for f in ("AGAINST_UNMOVED", "AGAINST"))
    assert {i[:3] for i in t.index} == {("MODEL", k, "ALL60") for k in ("CLOCK", "TABLE", "RULE")} and {i[3] for i in t.index} == set(score.EPOCHS) and {"auc", "brier", "top10"} < {i[4] for i in t.index} and "verdict" not in t
    for k in ("CLOCK", "TABLE", "RULE"):
        for e, epoch in enumerate(score.EPOCHS):
            at, which = ((world.rows.bars == 12) & (world.rows.epoch == e)).to_numpy(), ("MODEL", k, "ALL60", epoch)
            clean = world.rows.clean.to_numpy()[at]
            for lines, c in ((t, unmoved), (held, chances)):
                lost, auc = ([f(c[m][at]) for m in ("MODEL", k)] for f in (lambda p: ((p - clean) ** 2).mean(), lambda p: roc_auc_score(clean, p)))
                np.testing.assert_allclose(lines.loc[(*which, "brier")][["value", "other", "gap"]].to_numpy(float), [*lost, lost[1] - lost[0]], rtol=1e-9)
                np.testing.assert_allclose(lines.loc[(*which, "auc")][["value", "other", "gap"]].to_numpy(float), [*auc, auc[0] - auc[1]], rtol=1e-9)
            assert t.gap[(*which, "brier")] != held.gap[(*which, "brier")] and t.low[(*which, "auc")] < t.gap[(*which, "auc")] < t.high[(*which, "auc")]


def test_question_six_is_counted_from_2022_on_as_one(world, whole, chances):
    on = slow_sets(world)["ANY_RELEASE"] & (world.rows.epoch >= 1).to_numpy()
    lost = {m: ((chances[m] - world.rows.clean)[on] ** 2).mean() for m in ("MODEL", "PLAIN")}
    together, page = (pd.read_csv(whole[1] / f"RELEASES_TOGETHER{f}.csv") for f in ("", "_PAGE"))
    brier, model = together.set_index("number").loc["brier"], page.set_index("model").loc["MODEL"]
    assert set(together.epoch) == set(page.epoch) == {"2022-2026H1"} and set(together.number) == {"auc", "brier"} and "verdict" not in together
    np.testing.assert_allclose([brier.value, brier.other, brier["gap"]], [lost["MODEL"], lost["PLAIN"], lost["PLAIN"] - lost["MODEL"]], rtol=1e-9)
    assert model["rows"] == on.sum() and model["mean"] == pytest.approx(chances["MODEL"][on].mean()) and 0 < brier.low < brier["gap"] < brier.high


def test_each_kind_of_release_is_shown_with_what_was_promised_and_what_came(world, whole, chances):
    """Hours for what comes at T or later in the window, and the 55 minutes after it. A day with two kinds stands under both."""
    t, rows, hour = pd.read_csv(whole[1] / "BY_RELEASE.csv"), world.rows, (world.rows.bars == 12).to_numpy()
    assert len(t) == 3 * 7 * 4 and not t.duplicated(["phase", "event", "epoch"]).any()
    t = t.set_index(["phase", "event", "epoch"])
    clocks = dict(AT="08:30", AFTER="08:35", BEFORE="08:00")
    here = rows.time.dt.tz_convert(ZONE).dt.strftime("%H:%M")
    for phase_, clock in clocks.items():
        none = np.zeros(len(rows), bool)
        for event in EVENTS:
            on = (here == clock).to_numpy() & ((world.x[f"to_{event}"] < 60) | (world.x[f"since_{event}"] == 5)).to_numpy()
            none |= on
            for epoch, e in (("2011-2021", [0]), ("2022-2024", [1]), ("2025-2026H1", [2]), ("2022-2026H1", [1, 2])):
                at, line = on & rows.epoch.isin(e).to_numpy(), t.loc[(phase_, event, epoch)]
                assert line["rows"] == at.sum() and line.clean == rows.clean[at].sum() and (hour[at] == (phase_ != "AFTER")).all()
                np.testing.assert_allclose([line.came, line.MODEL, line.PLAIN, line.CLOCK], [rows.clean[at].mean(), *(chances[m][at].mean() for m in ("MODEL", "PLAIN", "CLOCK"))], rtol=1e-9)
        assert t.loc[(phase_, "any", "2022-2026H1")]["rows"] == (none & (rows.epoch >= 1)).sum()
    nfp = t.loc[("AT", "nfp", "2022-2026H1")]
    assert nfp["rows"] > 30 and nfp.came > nfp.PLAIN + 0.2 and abs(nfp.came - nfp.MODEL) < 0.1


def test_no_verdict_on_few_releases_and_every_pair_is_there(whole):
    held, size = (pd.read_csv(whole[1] / f"{f}.csv", dtype=dict(question=str)) for f in ("AGAINST", "SIZE_AGAINST"))
    assert held[held.set.isin(["RELEASE", "AFTER5", "BEFORE30", "ANY_RELEASE"])].verdict.isna().all() and held[held.set == "ALL60"].verdict.notna().all() and size[size.set.isin(phase.ALONE)].verdict.isna().all()
    assert {(r.question, r.one, r.two) for r in held[["question", "one", "two"]].dropna().itertuples()} == {("1a", "MODEL", "CLOCK"), ("1b", "MODEL", "TABLE"), ("7", "MODEL", "TREES"), ("8", "MODEL", "V1"), ("9", "MODEL", "RULE")}
    assert {(r.one, r.two) for r in held[held.question.isna()].itertuples()} == set(phase.SHOWN) and {(r.one, r.two) for r in size[size.question == "10"].itertuples()} == {("MODEL", "CLOCK")}
    assert held[held.number.isin(["live10", "live20"])].side.isna().all() and held[held.number == "auc"].side.notna().all()
    gap = held[(held.question == "1a") & (held.set == "ALL60") & (held.number == "auc") & (held.epoch == phase.NEW[1])].iloc[0]
    assert whole[0]["gaps"]["MODEL - CLOCK"][phase.NEW[1]]["auc"] == [round(gap[k], 5) for k in ("gap", "low", "high")] and set(whole[0]["gaps_size"][phase.NEW[0]]) == {"pinball", "pinball50", "pinball75", "pinball90"}
    for name in ("RELIABILITY", "INSIDE_LARGE", "MAKEUP", "COIN_LIVE", "AGAINST_UNMOVED", "BY_YEAR", "AGAINST_FROM_2012", "SIZE_PAGE", "COIN_8_WEEKS", "AGAINST_8_WEEKS"):
        assert len(pd.read_csv(whole[1] / f"{name}.csv"))
    year = pd.read_csv(whole[1] / "BY_YEAR.csv")
    assert set(year.year) == set(range(2011, 2027)) and set(pd.read_csv(whole[1] / "AGAINST_FROM_2012.csv").epoch) == {"2011-2021"}


def test_sets_are_those_of_a_slow_count():
    """Every half hour and five past for three weeks, and releases at all sorts of minutes. Exactly an hour later is the next window."""
    time = pd.date_range("2012-03-05", "2012-03-26", freq="30min", tz="UTC", inclusive="left")
    time = time.append(time + pd.Timedelta("5min")).sort_values()
    rows = pd.DataFrame(dict(time=time, bars=np.where(time.minute % 30 == 0, 12, 11)))
    rng = np.random.default_rng(1)
    due = pd.DatetimeIndex(rng.choice(pd.date_range("2012-03-05", "2012-03-27", freq="6h", tz="UTC"), 40, replace=False)) + pd.to_timedelta(rng.choice([0, 0, 15, 30, 45, 5], 40), unit="min")
    got, hour = phase.sets(rows, due), pd.Timedelta("60min")
    assert not due.is_monotonic_increasing
    want = {k: [] for k in ("ALL60", "RELEASE", "AFTER5", "BEFORE30", "ANY_RELEASE", "REST")}
    for t, bars, minute in zip(rows.time, rows.bars, new_york.minute(rows.time)):
        long = bars == 12
        at, after, before = long and any(d == t for d in due), not long and any(d + pd.Timedelta("5min") == t for d in due), long and any(t < d < t + hour for d in due)
        for k, v in zip(want, (long, at, after, before and not at, at or after or before, long and not at and not before and minute not in (180, 510, 570, 600, 840))):
            want[k].append(v)
    for k, v in want.items():
        assert got[k].tolist() == v and sum(v) >= 5, k
    assert list(got) == [*score.sets(rows, due), "BEFORE30", "ANY_RELEASE"] and score.sets(rows, due)["REST"].sum() > got["REST"].sum() + 5
    for other in (due.sort_values(), due[::-1].append(due)):  # in any order, and each of them as often as you like
        assert all(np.array_equal(v, got[k]) for k, v in phase.sets(rows, other).items())
    two = phase.sets(rows, pd.DatetimeIndex(["2012-03-06 12:00", "2012-03-06 12:30"], tz="UTC"))  # one at T and one later: it is RELEASE and not BEFORE30
    assert [rows.time[two[k]].dt.strftime("%H:%M").tolist() for k in ("RELEASE", "BEFORE30")] == [["12:00", "12:30"], ["11:30"]] and two["ANY_RELEASE"].sum() == 5
    assert rows.time[(two["ALL60"] & ~two["REST"] & (rows.time.dt.day == 6)).to_numpy()].dt.strftime("%H:%M").tolist() == ["08:00", "11:30", "12:00", "12:30", "13:30", "14:30", "15:00", "19:00"]  # those three and the five slots


def test_rows_that_are_not_in_order_are_refused():
    """BEFORE30 is counted by the place in the line, so it would be given to other starts. Two starts at the same time are no order either."""
    rows, due = pd.DataFrame(dict(time=pd.to_datetime(["2012-03-06 12:00", "2012-03-06 09:00"], utc=True), bars=12)), pd.DatetimeIndex(["2012-03-06 12:30"], tz="UTC")
    assert phase.sets(rows[::-1], due)["BEFORE30"].tolist() == [False, True]
    for wrong in (rows, pd.concat([rows[::-1], rows[:1]])):
        with pytest.raises(ValueError, match="ROWS_IN_ORDER"):
            phase.sets(wrong, due)


# The forecasts


def saved(path, at, raw, sizes, nets, source):
    """A folder with the trees and the three networks."""
    path.mkdir(exist_ok=True)
    np.savez(path / "TREES.npz", at=at, **{f"score {k}": v for k, v in raw.items()}, **{f"size {k}": v for k, v in sizes.items()})
    (path / "TREES.json").write_text(json.dumps({"source": source}))
    for s, (one, three) in nets.items():
        (path / f"NET_{s}").mkdir(exist_ok=True)
        np.savez(path / f"NET_{s}/NET_{s}.npz", at=at, score=one, size=three)
        (path / f"NET_{s}/NET_{s}.json").write_text(json.dumps({"source": source}))


def sums(path):
    return {n: hashlib.sha256((path / n).read_bytes()).hexdigest() for n in phase.SHA}


@pytest.fixture
def before(tmp_path, monkeypatch):
    """PHASE_1D_V1 with a start for every bar, and so more starts than are asked about now. Its BLEND tells the number of the bar."""
    at = np.arange(200)
    told_ = np.where(at < 20, np.nan, at / 10)  # and its first starts had no forecast
    size = np.ones((200, 3))
    saved(tmp_path / "V1", at, {k: told_ + 1 if k == "FULL" else told_ * 0 for k in ("TABLE", "CLOCK", "FULL")}, dict(CLOCK=size, FULL=size), {s: (told_ - 2 + 0.5 * (s - 1), size) for s in (1, 2, 3)}, {"old.py": "z"})
    monkeypatch.setattr(phase, "BEFORE", tmp_path / "V1")
    monkeypatch.setattr(phase, "SHA", sums(tmp_path / "V1"))
    return tmp_path / "V1"


def ours(path, at, names=("TABLE", "RULE", "CLOCK", "TREES")):
    raw = {k: np.arange(len(at)) + 10.0 * i for i, k in enumerate(names)}
    sizes = {k: np.full((len(at), 3), v) for k, v in dict(CLOCK=1.0, TREES=2.0).items()}
    saved(path, at, raw, sizes, {s: (np.arange(len(at)) * 2.0 + s, np.full((len(at), 3), 3.0 + s)) for s in (1, 2, 3)}, {"models/steady_expansion.py": "a", "studies/phase_1d_v2.py": "old"})
    return raw, sizes


def test_the_model_is_the_mean_of_trees_and_net_and_v1_stands_on_its_own_bars(before, tmp_path):
    at = np.array([23, 24, 60, 61, 131, 199])
    raw, sizes = ours(tmp_path / "V2", at)
    now = {"models/steady_expansion.py": "a", "studies/phase_1d_v2.py": "new"}
    got, large = phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at)), now)
    assert set(got) == {"TABLE", "RULE", "CLOCK", "TREES", "NET", "MODEL", "V1"} and set(large) == set(SIZED)
    for k in raw:
        np.testing.assert_array_equal(got[k], raw[k])
    np.testing.assert_allclose(got["NET"], np.arange(6) * 2 + 2)
    np.testing.assert_allclose(got["MODEL"], (raw["TREES"] + np.arange(6) * 2 + 2) / 2)
    np.testing.assert_allclose(large["MODEL"], np.full((6, 3), 3.5))
    np.testing.assert_allclose(got["V1"], at / 10 + (1 - 1.5) / 2)  # of the same bar, not of the same line
    with pytest.raises(ValueError, match="FORECASTS_OF_OTHER_CODE"):
        phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at)), now | {"models/steady_expansion.py": "b"})
    with pytest.raises(ValueError, match="TREES_OF_OTHER_ROWS"):
        phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at + 1)), now)
    (tmp_path / "V2/NET_3/NET_3.npz").unlink()
    with pytest.raises(FileNotFoundError):
        phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at)), now)


def test_starts_that_v1_never_saw_and_files_that_were_changed_stop_the_answer(before, tmp_path):
    for i, at in enumerate(([30, 40, 200], [30, 40, 999])):
        ours(tmp_path / f"V2_{i}", np.array(at))
        with pytest.raises(ValueError, match="V1_NEVER_SAW"):
            phase.forecasts(tmp_path / f"V2_{i}", pd.DataFrame(dict(at=at)), {})
    at = np.array([30, 40, 50])
    ours(tmp_path / "V2", at)
    assert len(phase.SHA) == 4
    for name in phase.SHA:  # the network of one seed is enough
        file = before / name
        was = file.read_bytes()
        file.write_bytes(was + b"\0")
        with pytest.raises(ValueError, match="FILE_CHANGED"):
            phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at)), {})
        file.write_bytes(was)
    assert set(phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=at)), {})[0]) > {"V1"}
    ours(tmp_path / "V3", at, names=("TABLE", "CLOCK", "TREES", "FULL"))  # the trees of another study
    with pytest.raises(ValueError, match="MODELS_DIFFER"):
        phase.forecasts(tmp_path / "V3", pd.DataFrame(dict(at=at)), {})


def test_a_start_that_v1_lacks_between_two_others_stops_the_answer(tmp_path, monkeypatch):
    at = np.array([10, 12, 14, 16])
    size = np.ones((4, 3))
    saved(tmp_path / "V1", at, dict(FULL=at * 1.0), dict(FULL=size), {s: (at * 1.0, size) for s in (1, 2, 3)}, {})
    monkeypatch.setattr(phase, "BEFORE", tmp_path / "V1")
    monkeypatch.setattr(phase, "SHA", sums(tmp_path / "V1"))
    ours(tmp_path / "V2", np.array([12, 13, 16]))
    with pytest.raises(ValueError, match="V1_NEVER_SAW"):
        phase.forecasts(tmp_path / "V2", pd.DataFrame(dict(at=[12, 13, 16])), {})


def nine_years(seed=3):
    """400 starts a year. What is clean hangs on how high the H1 ATR is against the ruler, with a bend, and V1 knows nothing of that. Now and then it says nothing at all."""
    rng, year = np.random.default_rng(seed), np.repeat(np.arange(2009, 2018), 400)
    raw, over = rng.normal(-1.0, 0.8, len(year)), rng.normal(-0.1, 0.6, len(year))
    truth = raw + 1.5 * over - 0.8 * over**2
    return np.where(rng.random(len(year)) < 0.05, np.nan, raw), over, (rng.random(len(year)) < expit(truth)).astype(float), year, truth


def test_v1_is_told_how_high_the_h1_atr_is_by_the_line_of_a_slow_search():
    """A weight for its own score, for the new number and for its square, learned on the up to three test years before. 2010 is the first that may teach, and stays as it was."""
    raw, over, clean, year, truth = nine_years()
    got, said = phase.on_the_ruler(raw, over, clean, year), np.isfinite(raw)
    np.testing.assert_array_equal(got[~said | (year <= 2010)], raw[~said | (year <= 2010)])
    z = np.array([[1.0, r, o, o * o] for r, o in zip(raw, over)])
    for y in range(2011, 2018):
        now, past = said & (year == y), said & np.isin(year, [b for b in (y - 1, y - 2, y - 3) if b >= 2010])

        def loss(w, z=z[past], c=clean[past]):
            s = z @ w
            return -np.log(np.where(c > 0, expit(s), expit(-s))).sum() + 1e-3 * (w @ w) / 2, z.T @ (expit(s) - c) + 1e-3 * w
        np.testing.assert_allclose(got[now], z[now] @ minimize(loss, np.zeros(4), jac=True, method="BFGS", options=dict(gtol=1e-7)).x, atol=1e-5)
    late = said & (year > 2010)
    found, blind, best = (roc_auc_score(clean[late], s[late]) for s in (got, raw, truth))
    assert best - 0.01 < found and found > blind + 0.05  # what was planted is found


def test_v1_hears_no_answer_of_the_year_itself_or_later():
    """Nor anything that is older than three years. Every start is told by its own two numbers and the line."""
    raw, over, clean, year, _ = nine_years()
    got, said = phase.on_the_ruler(raw, over, clean, year), np.isfinite(raw)
    for y in range(2010, 2018):
        late = np.arange(len(year)) >= np.searchsorted(year, y) + 200  # from the middle of the year on all is another
        new = phase.on_the_ruler(np.where(late, 1 - raw, raw), np.where(late, -over, over), np.where(year >= y, 1 - clean, clean), year)
        np.testing.assert_array_equal(new[~late], got[~late])
        for back in range(1, 6):
            new = phase.on_the_ruler(raw, over, np.where(year == y - back, 1 - clean, clean), year)[said & (year == y)]
            assert (new != got[said & (year == y)]).all() if back <= 3 and y - back >= 2010 else np.array_equal(new, got[said & (year == y)])


# From the first step to the last


@pytest.fixture
def stage(world, tmp_path, monkeypatch):
    """Invented prices, a walk that says what it was given, and V1 beside it, which goes wrong by how high the H1 ATR is against the ruler. Nothing is learned."""
    raw, sizes = told(world)
    lean = raw["V1"] - 1.5 * world.over + 0.8 * world.over**2
    n, asked = len(world.rows), []
    bars, ruler = object(), np.full(n * 6 + 200, 2.0)

    def ready(end):
        on = (world.rows.time < pd.Timestamp(end)).to_numpy()
        asked.append(("ready", end))
        return trees.Ready(bars, ruler, world.rows[on].reset_index(drop=True), world.x[on].reset_index(drop=True).astype("float32"), None)

    def walk(rows, x, hours, years, processes, job, what):
        asked.append(("walk", rows, x, hours, years, processes, job, what))
        line = x.vix.to_numpy().astype(int)
        on = rows.year.isin(years).to_numpy()
        return ({k: np.where(on, raw[k][line], np.nan) for k in ("TABLE", "RULE", "CLOCK", "TREES")}, {k: np.where(on[:, None], sizes[k][line], np.nan) for k in ("CLOCK", "TREES")}, [dict(year=y) for y in years])

    def paths(*a):
        asked.append(("paths", a))
        return len(a[2]), None
    monkeypatch.setattr(steady, "ready", ready)
    monkeypatch.setattr(trees, "walk", walk)
    monkeypatch.setattr(label, "paths", paths)
    monkeypatch.setattr(label, "coin", lambda many, there: (0.6 * world.truth[:many], None))
    monkeypatch.setattr(outside, "events", lambda: pd.DataFrame(dict(release_utc=world.releases.repeat(2))))
    monkeypatch.setattr(phase.checked, "code", lambda: {"models/steady_expansion.py": "a", "studies/phase_1d_v2.py": "b"})
    full = np.r_[world.rows["at"] - 3, world.rows["at"]]
    order = np.argsort(full)
    size, v1 = np.ones((2 * n, 3)), np.r_[np.full(n, 99.0), lean][order]
    saved(tmp_path / "V1", full[order], dict(FULL=v1), dict(FULL=size), {s: (v1, size) for s in (1, 2, 3)}, {})
    monkeypatch.setattr(phase, "BEFORE", tmp_path / "V1")
    monkeypatch.setattr(phase, "SHA", sums(tmp_path / "V1"))

    def nets(out, rows):
        line = np.searchsorted(world.rows["at"], rows["at"])
        for s in (1, 2, 3):
            (out / f"NET_{s}").mkdir()
            np.savez(out / f"NET_{s}/NET_{s}.npz", at=rows["at"], score=(2 * raw["MODEL"] - raw["TREES"])[line], size=(2 * sizes["MODEL"] - sizes["TREES"])[line])
            (out / f"NET_{s}/NET_{s}.json").write_text(json.dumps({"source": {"models/steady_expansion.py": "a", "audit/net.py": "c"}}))
    return SimpleNamespace(asked=asked, nets=nets, bars=bars, ruler=ruler, v1=lean, out=tmp_path / "V2")


def run(monkeypatch, *words):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, words)])
    phase.main()


def test_from_learning_to_the_answer(world, stage, quick, monkeypatch, capsys):
    run(monkeypatch, "--trees", stage.out, "--processes", 3)
    (_, end), (_, rows, x, hours, years, processes, job, what) = stage.asked
    assert end == pd.Timestamp("2026-07-01", tz="UTC") and years == range(2010, 2027) and processes == 3 and hours is None and job is steady.one_fold and list(what["ruled"]) == list(steady.RULED) and len(what["x"]) == len(rows) == len(x)
    page, kept = json.loads((stage.out / "TREES.json").read_text()), np.load(stage.out / "TREES.npz")
    assert set(kept) == {"at", "score TABLE", "score RULE", "score CLOCK", "score TREES", "size CLOCK", "size TREES"} and np.array_equal(kept["at"], world.rows["at"]) and page["years"] == [2010, 2026] and page["null"] is None and page["sets"] == {k: list(v) for k, v in steady.SETS.items()}
    assert "auc" not in capsys.readouterr().out.lower()
    with pytest.raises(FileExistsError):
        run(monkeypatch, "--trees", stage.out)
    with pytest.raises(ValueError, match="NETS"):  # there is no answer without the network
        run(monkeypatch, "--score", stage.out)
    stage.nets(stage.out, world.rows)
    stage.asked.clear()
    run(monkeypatch, "--score", stage.out)
    (_, end), (_, (bars, ruler, asked)) = stage.asked
    assert bars is stage.bars and ruler is stage.ruler and len(asked) == len(world.rows)  # the coin is thrown in the ruler
    result = json.loads((stage.out / "RESULT.json").read_text())
    assert result["ANSWER"] == dict.fromkeys([*ALL, "5"], 1) and result["PASSED"] and result["years"] == [2010, 2026] and result["questions"] == {k: list(v) for k, v in phase.QUESTIONS.items()} and '"1a": 1' in capsys.readouterr().out
    assert pd.read_csv(stage.out / "PAGE.csv").lacking.eq(0).all()
    with pytest.raises(ValueError, match="ALREADY_ANSWERED"):
        run(monkeypatch, "--score", stage.out)


def test_a_rehearsal_on_early_years_reads_nothing_later_and_answers_nothing(world, stage, quick, monkeypatch):
    run(monkeypatch, "--trees", stage.out, "--years", "2010-2014")
    stage.nets(stage.out, stage.asked[1][1])
    run(monkeypatch, "--score", stage.out, "--years", "2010-2014")
    assert [a[1] for a in stage.asked if a[0] == "ready"] == [pd.Timestamp("2015-01-01", tz="UTC")] * 2
    result, page = json.loads((stage.out / "RESULT.json").read_text()), pd.read_csv(stage.out / "PAGE.csv").query("set == 'ALL60' and model == 'V1'").set_index("epoch")
    assert not result["PASSED"] and set(result["ANSWER"].values()) == {0} and page["rows"].tolist() == [((world.rows.year.between(2011, 2014)) & (world.rows.bars == 12)).sum(), 0, 0]


def test_only_the_asked_years_count_also_for_v1(world, stage, monkeypatch):
    given = []
    monkeypatch.setattr(phase, "judge", lambda *a: given.append(a) or dict(ANSWER={}, PASSED=False))
    run(monkeypatch, "--trees", stage.out, "--years", "2012-2014")
    stage.nets(stage.out, stage.asked[1][1])
    run(monkeypatch, "--score", stage.out, "--years", "2012-2014")
    _, rows, raw, _, coin, releases, kind = given[0]
    inside = rows.year.between(2012, 2014).to_numpy()
    assert all(np.array_equal(np.isfinite(v), inside) for v in raw.values()) and len(raw) == 7
    for k in {*raw} - {"NET", "V1"}:
        np.testing.assert_allclose(raw[k][inside], told(world)[0][k][: len(rows)][inside], rtol=1e-9, err_msg=k)
    v1 = np.where(inside, stage.v1[: len(rows)], np.nan)
    np.testing.assert_allclose(raw["V1"], phase.on_the_ruler(v1, world.over[: len(rows)], rows.clean, rows.year), atol=1e-7)
    np.testing.assert_allclose(raw["V1"][rows.year == 2012], v1[rows.year == 2012], rtol=1e-9)  # it has 2010 and 2011 too, and no line is learned on them
    later, plan = (rows.year >= 2013).to_numpy(), told(world)[0]["V1"][: len(rows)]
    assert np.corrcoef(raw["V1"][later], plan[later])[0, 1] > 0.98 > 0.85 > np.corrcoef(v1[later], plan[later])[0, 1]  # its mistake is gone
    np.testing.assert_array_equal(kind, world.kind[: len(rows)])
    np.testing.assert_array_equal(coin, 0.6 * world.truth[: len(rows)])
    assert list(releases) == list(world.releases)  # each time once


def test_in_the_null_market_the_fields_stay_and_the_answers_are_of_another_week(world, stage, monkeypatch):
    given = []
    monkeypatch.setattr(phase, "judge", lambda *a: given.append(a) or dict(ANSWER={}, PASSED=False))
    run(monkeypatch, "--trees", stage.out, "--null", 5)
    _, rows, x, *_ = stage.asked[1]
    line, mixed = x.vix.to_numpy().astype(int), label.swapped(world.rows, 5)
    assert 0.9 * len(world.rows) < len(rows) <= len(world.rows) and np.array_equal(world.rows["at"].to_numpy()[line], rows["at"])  # each start has its own fields
    pd.testing.assert_frame_equal(rows, mixed)
    assert (rows["size"].to_numpy() != world.rows["size"].to_numpy()[line]).mean() > 0.99 and json.loads((stage.out / "TREES.json").read_text())["null"] == 5
    stage.nets(stage.out, rows)
    run(monkeypatch, "--score", stage.out, "--null", 5)
    _, asked, raw, _, coin, _, kind = given[0]
    pd.testing.assert_frame_equal(asked, mixed)
    np.testing.assert_array_equal(kind, world.kind[line])
    np.testing.assert_allclose(raw["V1"], phase.on_the_ruler(stage.v1[line], world.over[line], mixed.clean, mixed.year), atol=1e-7)  # each start has its own H1 ATR
    assert np.isnan(coin).all() and len(coin) == len(asked)


def test_a_missing_forecast_stops_the_answer(world, stage, monkeypatch):
    run(monkeypatch, "--trees", stage.out)
    stage.nets(stage.out, world.rows)
    kept = dict(np.load(stage.out / "TREES.npz"))
    kept["score RULE"][np.flatnonzero(world.rows.year == 2023)[7]] = np.nan
    np.savez(stage.out / "TREES.npz", **kept)
    with pytest.raises(ValueError, match="A_FORECAST_IS_MISSING"):
        run(monkeypatch, "--score", stage.out)
    assert not (stage.out / "RESULT.json").exists()
    for words in ((), ("--trees", "a", "--score", "b")):
        with pytest.raises(SystemExit):
            run(monkeypatch, *words)


def test_questions_and_constants_are_those_of_the_plan():
    assert phase.QUESTIONS == {"1a": ("MODEL", "CLOCK"), "1b": ("MODEL", "TABLE"), "7": ("MODEL", "TREES"), "8": ("MODEL", "V1"), "9": ("MODEL", "RULE")}
    assert ("MODEL", "PLAIN") in phase.SHOWN and phase.ALONE == ("RELEASE", "AFTER5", "BEFORE30", "ANY_RELEASE") and phase.NEW == ("2022-2024", "2025-2026H1") and score.EPOCHS == ("2011-2021", *phase.NEW)
    assert (first.LEAST, first.SLOPE, first.NEAR, first.BLOCK, first.NETS) == (0.002, (0.8, 1.25), 0.2, 8, (1, 2, 3)) and (score.DRAWS, score.SEED, score.PERCENT, score.LEAST, score.BACK, score.SHARES, score.QUANTILES) == (2000, 29, 95.0, 10, 3, (0.1, 0.2), (0.5, 0.75, 0.9))
    assert (trees.FIRST, phase.POOR, trees.LAST, trees.GAP, trees.SINCE) == (2010, 2011, 2026, pd.Timedelta("5D"), "2009-06-01") and phase.BEFORE.name == "PHASE_1D_V1_20270101_001"
    assert set(phase.SHA) == {"TREES.npz", *(f"NET_{s}/NET_{s}.npz" for s in (1, 2, 3))} and all(len(v) == 64 and set(v) <= set("0123456789abcdef") for v in phase.SHA.values()) and len(set(phase.SHA.values())) == 4
