"""Each model sees its own fields only, nothing from later reaches a forecast, the fifth learns from forecasts made in time, and a plain rule joins the four."""

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from gx1.features import connected
from gx1.gbdt import data, evaluate, pipeline
from gx1.gbdt.models import Ranks
from gx1.gbdt.splits import purged_walk_forward
from gx1.judge import net_move as rule
from gx1.labels.net_move import Outcome
from gx1.models import four_experts as fe
from gx1.setups import close_model

FIRST_WALK, FIRST_TEST, LAST = "2012-03-01", "2012-11-01", "2013-01-01"  # two rounds are judged, November and January
TEN_YEARS = pd.Timedelta(days=10 * 365 + 5)  # the tested months are moved to 2022 and 2023, inside the periods that are judged


def test_the_same_question_and_trees_as_the_close_model():
    mine, theirs = fe.settings("2016-01-01"), close_model.settings()
    assert (fe.LENGTH, fe.FILTER, fe.SUREST) == (48, 0.4, close_model.SUREST) and mine.longest == theirs.longest == 48
    assert replace(mine, horizons=theirs.horizons) == theirs and fe.settings().first_test == "2013-01-01"


def test_what_is_asked():
    assert fe.EXPERTS == ("structure_smc", "price_action", "trend_anchor", "regime_macro") and fe.ASKED == ("WEIGHED", *fe.EXPERTS) and fe.ONE_MODEL not in fe.ASKED
    assert (fe.MAIN_PERCENT, fe.ASKED_PERCENT) == (rule.PERCENT, 99.0) and 100 - fe.ASKED_PERCENT == (100 - fe.MAIN_PERCENT) / len(fe.ASKED)


def tape(start="2011-07-01", end="2013-03-01", seed=1):
    time = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    time = time[(time.dayofweek < 5) & (time.hour != 22)]
    close = 1500 + np.cumsum(np.random.default_rng(seed).normal(0, 0.5, len(time)))
    return pd.DataFrame(dict(time=time, open=close, high=close + 1, low=close - 1, close=close, volume=100.0, bid_open=close - 0.1, ask_open=close + 0.1, bid_close=close - 0.1, ask_close=close + 0.1))


def row_of(bars, day):
    return int((bars.time < pd.Timestamp(day, tz="UTC")).sum())


@pytest.fixture(scope="module")
def world():
    """`channel_h1`, a price shape field, tells much about the move, but only when `atr_z_h1` is above zero. The first structure field,
    often empty, tells a little. The rest is noise."""
    patch, bars, rng = pytest.MonkeyPatch(), tape(), np.random.default_rng(2)
    n = len(bars)
    x = {m: pd.DataFrame(rng.normal(size=(n, len(names))), columns=list(names), dtype="float32") for m, names in connected.CONNECTED.items()}
    level = x["structure_smc"].columns[0]
    x["structure_smc"][level] = x["structure_smc"][level].where(rng.random(n) > 0.3)
    cuts = [row_of(bars, day) + 2000 for day in (FIRST_TEST, LAST)]
    for c in cuts:
        x["structure_smc"].loc[c - 5 : c - 1, level] = np.nan  # so that a value fetched from later bars would show
    size = np.where(x["regime_macro"].atr_z_h1 > 0, 1.2, 0.0) * x["price_action"].channel_h1.to_numpy() + 0.3 * x["structure_smc"][level].fillna(0).to_numpy() + rng.normal(size=n)
    size[-48:] = np.nan
    given = dict(x=x, size=size)
    patch.setattr(data, "load", lambda end: bars)
    patch.setattr(data, "atr", lambda b: np.full(len(b), 5.0))
    patch.setattr(connected, "fields", lambda b: given["x"])
    patch.setattr(fe, "outcome", lambda *a: Outcome(given["size"] * 5, given["size"], np.full(n, 0.2), np.isfinite(given["size"])))
    patch.setattr(pipeline, "WARMUP", 100)
    cfg = fe.settings(FIRST_WALK, "2013-03-01")
    cfg = replace(cfg, lightgbm=dict(cfg.lightgbm, n_estimators=60, learning_rate=0.1), catboost=dict(cfg.catboost, iterations=60, learning_rate=0.1))
    yield bars, given, cfg, cuts
    patch.undo()
    fe._SHARED.clear()


def go(cfg):
    bars, atr, out, names = fe.prepare(cfg)
    made, judged = fe.walk(cfg, bars, FIRST_TEST, 4, 0)
    return bars, atr, out, names, made, judged, fe.table_of(made, judged)


@pytest.fixture(scope="module")
def ran(world):
    got = go(world[2])
    return *got, dict(fe._SHARED["fields"])


def test_every_model_has_its_own_fields_and_no_others(world, ran):
    names, held, x = ran[3], ran[-1], world[1]["x"]
    assert all(tuple(names[m]) == connected.CONNECTED[m] for m in fe.EXPERTS) and len(names[fe.ONE_MODEL]) == len(set(names[fe.ONE_MODEL])) == 59
    assert names[fe.WEIGHED] == [*fe.EXPERTS, *connected.CONNECTED["regime_macro"]]
    same = lambda a, b: np.array_equal(a, b, equal_nan=True)  # noqa: E731
    for side, right in enumerate((x, connected.turned(x))):
        assert all(same(held[m][side], right[m].to_numpy()) for m in fe.EXPERTS)
        assert same(held[fe.ONE_MODEL][side], np.concatenate([held[m][side] for m in fe.EXPERTS], axis=1)) and same(held[fe.WEIGHED][side][:, 4:], held["regime_macro"][side])


def test_every_bar_is_told_once_by_every_version(ran):
    bars, _, _, _, _, judged, table, _ = ran
    test = np.concatenate([f.test for f in judged])
    assert [f.name for f in judged] == [FIRST_TEST, LAST] and test[0] == row_of(bars, FIRST_TEST) and np.array_equal(test, np.arange(test[0], len(bars)))
    assert table.version.nunique() == 11 and all(np.array_equal(t.row, test) for _, t in table.groupby("version"))


def test_the_one_who_knows_finds_it_and_the_fifth_learns_whom_to_hear(ran):
    _, _, out, _, _, _, table, held = ran
    table = table[out.known[table.row.to_numpy()]]
    skill = {v: np.corrcoef(t.lean, out.size[t.row.to_numpy()])[0, 1] for v, t in table.groupby("version")}
    assert skill["price_action"] > 0.35 and skill["price_action"] > skill["structure_smc"] > 0.05 and max(abs(skill["trend_anchor"]), abs(skill["regime_macro"])) < 0.05
    assert skill["WITHOUT_price_action"] < skill["TOGETHER"] < skill["price_action"] < skill["WEIGHED"]
    wild = held["regime_macro"][0][:, connected.CONNECTED["regime_macro"].index("atr_z_h1")] > 0
    sure = table[(table.version == "WEIGHED") & (table.top10 != 0)]
    assert wild[sure.row.to_numpy()].mean() > 0.9  # it listens only when the shape means something


def test_the_four_count_the_same(ran):
    table = ran[6]
    lean = table.pivot(index="row", columns="version", values="lean")
    assert np.allclose(lean["TOGETHER"], lean[list(fe.EXPERTS)].mean(axis=1), atol=1e-6)
    assert np.allclose(lean["WITHOUT_trend_anchor"], lean[["structure_smc", "price_action", "regime_macro"]].mean(axis=1), atol=1e-6)


def test_the_fifth_sees_only_what_was_said_in_time(ran):
    """What the four are quoted for a bar comes from the round that tested that bar, so none of them had learned from it."""
    bars, _, _, _, made, judged, _, held = ran
    said, first = held[fe.WEIGHED][0][:, :4], row_of(bars, FIRST_WALK)
    assert np.isnan(said[:first]).all() and np.isfinite(said[first:]).all() and np.array_equal(held[fe.WEIGHED][1][:, :4], -said, equal_nan=True)
    for fold in judged:
        assert np.array_equal(said[fold.test, 1], made[fold.name, "price_action"]["now"].astype(np.float32))
    small = fe.since(judged[-1], first)
    assert small.fit[0] == first and small.test is judged[-1].test and np.array_equal(small.calibrate, judged[-1].calibrate) and small.tune[0] > small.fit[-1] + 48


def test_everyone_learns_from_all_the_years_and_the_fifth_from_the_first_answer(world, ran):
    bars, _, _, _, made, judged, _, _ = ran
    for fold in judged:
        for name in (*fe.EXPERTS, fe.ONE_MODEL, fe.WEIGHED):
            f = fe.since(fold, row_of(bars, FIRST_WALK)) if name == fe.WEIGHED else fold
            assert [made[fold.name, name]["note"][k] for k in ("learned", "tuned")] == [len(close_model.learnable(rows, world[1]["size"], 0.4)) for rows in (f.fit, f.tune)]


class Spy:
    """Stands in for the trees and keeps what it is handed. Its score is not odd by itself, and another one for each kind."""

    rounds, handed = 1, []

    def __init__(self, kind, cfg=None):
        self.kind = kind

    def fit(self, *a):
        self.handed.append(a)
        return self

    def score(self, x):
        return x[:, 0] + x[:, 0] ** 2 if self.kind == "LIGHTGBM" else x[:, 1] - 3 * x[:, 0]

    def shap(self, x):
        return np.ones(x.shape)


def test_what_the_trees_are_handed(world, ran, monkeypatch):
    """Clear moves only, thinned, cut at three, each also upside down, stopped on the three months after, ranked against all bars before the test."""
    bars, given, cfg, _ = world
    monkeypatch.setattr(fe, "Trees", Spy)
    monkeypatch.setattr(close_model, "MOST_ROWS", 5000)
    size = given["size"] * 1.5  # so that some are beyond three
    monkeypatch.setitem(fe._SHARED, "size", size)
    fold, (x, z) = next(purged_walk_forward(bars.time, cfg, 100)), ran[-1]["price_action"]
    Spy.handed.clear()
    got = fe.one_fit((fold, "price_action"))
    fit, tune = (close_model.learnable(rows, size, 0.4) for rows in (fold.fit, fold.tune))
    assert len(Spy.handed) == 2 and 2500 < len(fit) <= 5000 and np.abs(size[fit]).max() > 3 and np.array_equal(got["before"], fold.calibrate[np.isfinite(size[fold.calibrate])])
    for a, y, _, b, v, _ in Spy.handed:
        for rows, fields, answers in ((fit, a, y), (tune, b, v)):
            move = np.clip(size[rows], -3, 3)
            assert np.array_equal(fields, np.r_[x[rows], z[rows]]) and np.array_equal(answers, np.r_[move, -move])
    lean = {"past": [], "now": []}
    for kind in pipeline.KINDS:
        half = lambda rows: (Spy(kind).score(x[rows]) - Spy(kind).score(z[rows])) / 2  # noqa: B023, E731
        for part, rows in (("past", got["before"]), ("now", fold.test)):
            lean[part].append(Ranks(half(got["before"]))(half(rows)) - 0.5)
    assert all(np.allclose(got[k], np.mean(v, 0), atol=1e-12) for k, v in lean.items())


@pytest.mark.parametrize("which", (0, 1))
def test_nothing_later_changes_a_forecast(world, ran, which):
    """All fields and answers from the middle of a round on are replaced, and everything is run again. Forecasts before it stay the same to
    the last digit, also those the fifth model makes. Later ones do not."""
    bars, given, cfg, cuts = world
    table, cut, kept = ran[6], cuts[which], dict(given)
    rng, rows = np.random.default_rng(5), np.arange(len(bars))
    given["x"] = {m: f.mask(np.broadcast_to((rows >= cut)[:, None], f.shape), pd.DataFrame(rng.normal(3, 2, f.shape), columns=f.columns)).astype("float32") for m, f in kept["x"].items()}
    given["size"] = np.where((rows >= cut - 48) & np.isfinite(kept["size"]), -9.0, kept["size"])  # also the answers that end after the cut
    again = go(cfg)[6]
    given.update(kept)
    before = table.row < cut
    assert before.sum() > 11 * 1000
    pd.testing.assert_frame_equal(again[before], table[before], check_exact=True)
    assert (again.lean[~before] != table.lean[~before]).mean() > 0.9


def test_limits_come_from_before_the_test(ran):
    _, _, _, _, made, judged, table, _ = ran
    for fold in judged:
        past = np.mean([made[fold.name, m]["past"] for m in fe.EXPERTS], 0)
        t = table[(table.version == "TOGETHER") & table.row.isin(fold.test)]
        for k, share in fe.SUREST.items():
            assert np.mean((t[k] != 0) == (np.abs(t.lean) > np.quantile(np.abs(past), 1 - share))) > 0.9999  # all but what the stored digits round away
        assert made[fold.name, "trend_anchor"]["before"].max() + 96 <= fold.test[0]


def test_a_bar_exactly_at_the_limit_is_no_call():
    past = np.linspace(-0.5, 0.5, 11)
    assert np.quantile(np.abs(past), 0.9) == 0.5 and fe.called(np.array([0.5, -0.5, 0.5 + 1e-6, 0.0]), past, 0.1).tolist() == [0, 0, 1, 0]
    assert fe.called(np.array([0.0, 0.2, -0.2]), np.zeros(5), 0.1).tolist() == [0, 1, -1]  # no opinion is never a call


def test_a_field_that_was_never_empty_in_learning_may_not_be_empty_later(world, ran, monkeypatch):
    bars, _, cfg, _ = world
    fold, (x, z) = next(purged_walk_forward(bars.time, cfg, 100)), ran[-1]["trend_anchor"]
    hole = x.copy()
    hole[fold.test[-1], 2] = np.nan
    monkeypatch.setitem(fe._SHARED, "fields", {"trend_anchor": (hole, z)})
    with pytest.raises(ValueError, match="EMPTY_FOR_THE_FIRST_TIME"):
        fe.one_fit((fold, "trend_anchor"))


def test_the_wait_after_the_last_known_release():
    """Before the first release nobody waits. After the last planned one the wait is not known, and that is not the same as no wait at all."""
    x = pd.DataFrame(dict(news_next_minutes=[np.nan, 10.0, 30.0, 50.0, np.nan], news_last_minutes=[np.nan, 5.0, 5.0, 5.0, 5.0], volz_tod=[np.nan] * 5))
    got = fe.with_usual_wait(x)
    assert np.array_equal(got.news_next_minutes, [np.nan, 10, 30, 50, 30], equal_nan=True) and got.drop(columns="news_next_minutes").equals(x.drop(columns="news_next_minutes"))


def test_gap_between_two_versions(ran):
    """Against a count by hand, both with the drift of the year and the spread taken off."""
    bars, atr, out, _, _, _, table, _ = ran
    at = rule.when(bars.time + TEN_YEARS)
    of, left = {v: t.reset_index(drop=True) for v, t in table.groupby("version")}, {}
    got = fe.apart(of["price_action"], of["trend_anchor"], out, atr, at)
    for v in ("price_action", "trend_anchor"):
        t = of[v][out.known[of[v].row.to_numpy()]]
        row, call = t.row.to_numpy(), t.top10.to_numpy()
        usual = pd.Series(out.size[row]).groupby(at.year[row]).transform("mean").to_numpy()
        left[v] = (call * (out.size[row] - usual) - 0.04)[call != 0].mean()
    assert got["2022-2026H1"]["points"] == pytest.approx(left["price_action"] - left["trend_anchor"], abs=1e-4) and got["2022-2026H1"]["low"] > 0
    with pytest.raises(ValueError, match="BARS_DIFFER"):
        fe.apart(of["price_action"], of["trend_anchor"].iloc[1:].reset_index(drop=True), out, atr, at)


def test_the_five_side_questions_need_99_percent(ran, monkeypatch):
    bars, atr, out, _, _, _, table, _ = ran
    at, asked, real = rule.when(bars.time + TEN_YEARS), [], rule.judge
    monkeypatch.setattr(rule, "judge", lambda *a, percent: asked.append(percent) or real(*a, percent=percent))
    result, _ = fe.judge_all(table, out, atr, at)
    assert asked.count(99.0) == 5 and asked.count(95.0) == 2 * 11 and set(result["asked"]) == set(fe.ASKED)
    assert result["asked"]["price_action"]["left_ci_99"]["2022-2026H1"][0] < result["results"]["price_action"]["top10"]["2022-2026H1"]["left_ci"][0]
    assert result["verdict"] == dict(EARNS_AFTER_SPREAD=False) and not any(v["EARNS_AFTER_SPREAD"] for v in result["asked"].values())  # four months are not the whole period


def test_each_verdict_is_read_from_its_own_page(ran, monkeypatch):
    bars, atr, out, _, _, _, table, _ = ran
    monkeypatch.setattr(rule, "judge", lambda row, call, *a, percent: {"p": dict(left_ci=0, told=(percent, tuple(call)))})
    monkeypatch.setattr(rule, "verdict", lambda pages: dict(EARNS_AFTER_SPREAD=pages["p"]["told"]))
    result, of = fe.judge_all(table, out, atr, rule.when(bars.time + TEN_YEARS))
    assert result["verdict"]["EARNS_AFTER_SPREAD"] == (95.0, tuple(of["TOGETHER"].top10))
    assert all(v["EARNS_AFTER_SPREAD"] == (99.0, tuple(of[k].top10)) for k, v in result["asked"].items())


def test_what_is_told_beside_it():
    """Two calls in one year: one right buy, one wrong sale in a year that rose by one on average."""
    out = Outcome(np.array([20.0, 20.0, -10.0, 10.0]), np.array([2.0, 2.0, -1.0, 1.0]), np.full(4, 1.0), np.ones(4, bool))
    at = rule.when(pd.date_range("2024-03-04", periods=4, freq="5min", tz="UTC"))
    page = fe.beside(pd.DataFrame(dict(row=np.arange(4), top10=[1, -1, 0, 0])), out, np.full(4, 10.0), at)
    assert page["years"][2024] == dict(calls=2, ups=0.5, left_atr=-0.1) and page["buying_the_same_bars"]["2022-2026H1"] == 0.9 and page["spans"]["2024-2026H1"]["calls"] == 2


def test_the_stored_baseline_is_checked_and_filtered(tmp_path, monkeypatch):
    rows = [("4h", 0.4, "BOTH", 7, 1), ("4h", 0.4, "BOTH", 5, -1), ("1h", 0.4, "BOTH", 5, 1), ("4h", 0.25, "BOTH", 5, 1), ("4h", 0.4, "CATBOOST", 5, 1)]
    pd.DataFrame(rows, columns=["horizon", "filter", "version", "row", "top10"]).to_parquet(tmp_path / "FORECASTS.parquet")
    note = dict(forecasts_sha256=hashlib.sha256((tmp_path / "FORECASTS.parquet").read_bytes()).hexdigest())
    (tmp_path / "RESULT.json").write_text(json.dumps(note))
    monkeypatch.setattr(fe, "BASELINE", tmp_path)
    assert fe.baseline()[["row", "top10"]].to_numpy().tolist() == [[5, -1], [7, 1]]
    (tmp_path / "RESULT.json").write_text(json.dumps(dict(forecasts_sha256="0")))
    with pytest.raises(ValueError, match="BASELINE_CHANGED"):
        fe.baseline()


def test_the_seal(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path / "a"), "--end", "2026-07-02"])
    with pytest.raises(SystemExit, match="SEALED_PRICES"):
        fe.main()
    assert not (tmp_path / "a").exists() and evaluate.calls(np.array([0.5]), 0.0).tolist() == [0]
