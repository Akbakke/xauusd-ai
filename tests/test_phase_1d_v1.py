"""The run of phase 1D: the right forecasts are held against each other, and the demands of the plan are read the way they are written. Invented starts only."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from gx1.studies import expansion_score_v1 as score
from gx1.studies import phase_1d_v1 as phase

ZONE = "America/New_York"


@pytest.fixture(scope="module")
def starts():
    """Four starts a day from 2010 to June 2026, with a mood of the day that decides half of what is clean, and the clock the rest."""
    rng = np.random.default_rng(1)
    day = pd.bdate_range("2010-01-04", "2026-06-29")
    time = pd.DatetimeIndex(np.sort(np.concatenate([(day + pd.Timedelta(t)).to_numpy() for t in ("02:00:00", "08:30:00", "08:35:00", "13:00:00")]))).tz_localize(ZONE).tz_convert("UTC")
    clock = np.tile([-3.0, -0.5, -1.0, -2.0], len(day))
    mood = np.repeat(rng.normal(0, 1, len(day)), 4)
    clean = (rng.random(len(time)) < expit(clock + mood)).astype(float)
    year = time.year.to_numpy()
    local = time.tz_convert(ZONE).tz_localize(None).normalize()
    size = np.exp(0.3 * (clock + mood) + rng.normal(0.5, 0.3, len(time))) + clean
    rows = pd.DataFrame({"at": np.arange(len(time)) * 6, "bars": np.tile([12, 12, 11, 12], len(day)), "time": time, "size": size, "dominant": np.where(clean > 0, 1.6, 0.8), "clean": clean,
                         "opposite": np.where(rng.random(len(time)) < 0.3, 0.6, 0.2) * (clean == 0) + 0.1 * clean, "reach": 1e-3 * size, "ruler": np.exp(rng.normal(0, 0.2, len(time))), "week": local - pd.to_timedelta(local.dayofweek, unit="D"), "year": year, "epoch": np.select([year < 2011, year <= 2021, year <= 2024], [-1, 0, 1], 2)})
    return rows, clock, mood


def folder(path, rows, raw, sizes, nets=None):
    np.savez(path / "TREES.npz", at=rows["at"], **{f"score {k}": v for k, v in raw.items()}, **{f"size {k}": v for k, v in sizes.items()})
    for seed, (one, three) in (nets or {}).items():
        (path / f"NET_{seed}").mkdir()
        np.savez(path / f"NET_{seed}/NET_{seed}.npz", at=rows["at"], score=one, size=three)
        (path / f"NET_{seed}/NET_{seed}.json").write_text(json.dumps({"source": {"labels.py": "a", "net.py": "c"}}))
    (path / "TREES.json").write_text(json.dumps({"source": {"labels.py": "a", "trees.py": "b", "studies/score.py": "old"}}))
    return path


def told(rows, clock, mood):
    raw = {k: clock + w * mood for k, w in (("TABLE", 0), ("CLOCK", 0), ("MEMORY", 0.2), ("HMM", 0.5), ("VOL", 0.8), ("NO_HMM", 0.95), ("NO_CROSS", 0.95), ("FULL", 1.0))}
    middle = {k: 0.3 * (clock + w * mood) + 0.6 for k, w in (("CLOCK", 0), ("FULL", 1))}
    return raw, {k: np.c_[v, v + 0.25, v + 0.45] for k, v in middle.items()}


def test_the_network_is_the_mean_of_its_seeds_and_the_blend_of_both(starts, tmp_path):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    nets = {s: (raw["FULL"] + s, sizes["FULL"] + s) for s in (1, 2, 3)}
    got, large = phase.forecasts(folder(tmp_path, rows, raw, sizes, nets), rows)
    assert set(got) == {*raw, "TCN", "BLEND"} and set(large) == set(phase.SIZED)
    np.testing.assert_allclose(got["TCN"], raw["FULL"] + 2)
    np.testing.assert_allclose(got["BLEND"], raw["FULL"] + 1)
    np.testing.assert_allclose(large["BLEND"], sizes["FULL"] + 1)
    own = {"labels.py": "a", "studies/score.py": "new", "unknown.py": "x"}
    assert set(phase.forecasts(tmp_path, rows, source=own)[0]) == set(got)  # the score may be another than the one that was there when the trees were learned
    for network in (True, False):
        with pytest.raises(ValueError, match="FORECASTS_OF_OTHER_CODE"):
            phase.forecasts(tmp_path, rows, network, {"labels.py": "changed"})
    with pytest.raises(ValueError, match="OTHER_ROWS"):
        phase.forecasts(tmp_path, rows.assign(at=rows["at"] + 1))
    (tmp_path / "NET_2/NET_2.json").write_text(json.dumps({"source": {"labels.py": "changed", "net.py": "c"}}))
    with pytest.raises(ValueError, match="DIFFERENT_CODE"):
        phase.forecasts(tmp_path, rows)
    np.savez(tmp_path / "NET_2/NET_2.npz", at=rows["at"] + 1, score=raw["FULL"], size=sizes["FULL"])
    with pytest.raises(ValueError, match="NETS_OF_OTHER_ROWS"):
        phase.forecasts(tmp_path, rows)
    (tmp_path / "NET_3/NET_3.json").unlink()
    (tmp_path / "NET_3/NET_3.npz").unlink()
    (tmp_path / "NET_3").rmdir()
    for network in (True, False):  # two of three is never right
        with pytest.raises(ValueError, match="NETS"):
            phase.forecasts(tmp_path, rows, network)
    for s in (1, 2):
        (tmp_path / f"NET_{s}/NET_{s}.npz").unlink()
        (tmp_path / f"NET_{s}/NET_{s}.json").unlink()
        (tmp_path / f"NET_{s}").rmdir()
    with pytest.raises(ValueError, match="NETS"):
        phase.forecasts(tmp_path, rows)
    assert set(phase.forecasts(tmp_path, rows, network=False)[0]) == set(raw)


def test_every_question_is_asked_and_answered(starts, tmp_path):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    raw["BLEND"], raw["TCN"], sizes["TCN"], sizes["BLEND"] = raw["FULL"] + 0.3, raw["FULL"] + 0.6, sizes["CLOCK"], sizes["FULL"]
    truth = expit(clock + mood)
    releases = rows.time[(rows.bars == 12) & (rows.time.dt.tz_convert(ZONE).dt.hour == 8)][::15]
    got = phase.judge(tmp_path, rows, raw, sizes, 0.6 * truth, releases)
    first, second = got["MAIN"]["weeks drawn 1 at a time"], got["MAIN"]["weeks drawn 8 at a time"]
    assert list(first) == [*phase.QUESTIONS, "8", "9"] == list(second)
    assert got["ANSWER"] == {k: v if second[k] == v else 0 for k, v in first.items()}
    assert got["QUESTION_8"]["weeks drawn 8 at a time"][score.EPOCHS[1]]["beyond_side"] == 1
    assert [got["SIGNALS"][k] for k in ("1a", "1b", "3a", "6")] == [True, True, True, False]
    assert got["PASSED"] and [got["ANSWER"][k] for k in ("1a", "1b", "2a", "2b", "3a", "3b", "6", "8", "9")] == [1, 1, 1, 1, 1, 1, 0, 1, 1]  # the blend only says the same in other words, and calibration takes that away
    assert got["QUESTION_7"]["kept"] and all(0.8 < got["QUESTION_7"][e]["slope"] < 1.25 for e in score.EPOCHS[1:])
    json.dumps(got)
    held = pd.read_csv(tmp_path / "AGAINST.csv")
    assert held[held.set.isin(phase.ALONE)].verdict.isna().all() and held[held.set == "ALL60"].verdict.notna().all()
    gap = held[(held.question == "1a") & (held.set == "ALL60") & (held.number == "auc") & (held.epoch == score.EPOCHS[2])].iloc[0]
    assert got["gaps"]["FULL - CLOCK"][score.EPOCHS[2]]["auc"] == [round(gap[k], 5) for k in ("gap", "low", "high")]
    wide = pd.read_csv(tmp_path / "AGAINST_8_WEEKS.csv")
    assert np.allclose(wide.gap, held.gap, equal_nan=True) and not np.allclose(wide.low, held.low, equal_nan=True)
    coin = pd.read_csv(tmp_path / "COIN.csv").query("model == 'FULL'")
    hours = (rows.bars == 12).to_numpy()
    for e, name in enumerate(score.EPOCHS):  # the top is taken among the hours, and its rows are an eighth or a tenth of them, not of all starts
        on = hours & (rows.epoch == e).to_numpy()
        part = coin[coin.epoch == name].set_index("share")
        assert np.isclose(part.rows[0.1], 0.1 * on.sum()) and np.isclose(part.gap[1.0], (rows.clean - 0.6 * truth)[on].mean()) and np.isclose(part.beyond[1.0], 0) and np.isclose(part.beyond[0.1], part.gap[0.1] - part.gap[1.0])
    live = pd.read_csv(tmp_path / "COIN_LIVE.csv").query("model == 'FULL'")
    assert np.allclose(live.seen, pd.read_csv(tmp_path / "PAGE.csv").query("model == 'FULL' and set == 'ALL60'").live10)
    assert held[held.number.isin(["live10", "live20"])].side.isna().all() and held[held.number == "auc"].side.notna().all()
    year = pd.read_csv(tmp_path / "BY_YEAR.csv").query("model == 'FULL'").set_index("year")
    assert year.index.tolist() == list(range(2011, 2027)) and np.isclose(year.seen[2023], rows.clean[hours & (rows.year == 2023)].mean()) and year.slope.between(0.6, 1.6).all() and year.auc.min() > 0.7
    made = pd.read_csv(tmp_path / "MAKEUP.csv")
    assert np.allclose(made[["CLEAN", "BOTH_WAYS", "CHOP", "QUIET"]].sum(1), 1)


def test_hours_that_are_no_cleaner_than_all_others_are_no_yes_to_question_eight(starts, tmp_path):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    truth = expit(clock + mood)
    got = phase.judge(tmp_path, rows, raw, sizes, truth - 0.2, rows.time[:0])  # every hour, chosen or not, is twenty points cleaner than its coin
    coin = pd.read_csv(tmp_path / "COIN.csv").query("model == 'FULL' and share == 0.1")
    assert (coin.side == 1).all() and (coin.beyond_side == 0).all() and got["MAIN"]["weeks drawn 1 at a time"]["8"] == 0


def test_the_ruler_is_shown(starts, tmp_path):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    ruler = np.exp(-mood / 4)  # the model likes hours after a calm stretch
    rows = rows.assign(ruler=ruler, reach=1e-3 * rows["size"] * ruler)
    phase.judge(tmp_path, rows, raw, sizes, expit(clock + mood), rows.time[:0])
    price = pd.read_csv(tmp_path / "IN_PRICE.csv").set_index(["epoch", "model", "share"])
    hours = (rows.bars == 12).to_numpy()
    for e, name in enumerate(score.EPOCHS):
        on = hours & (rows.epoch == e).to_numpy()
        every = price.loc[(name, "FULL", 1.0)]
        assert np.allclose(every[["bps", "size", "ruler", "steady", "bps_gap"]], [1e4 * rows.reach[on].mean(), rows["size"][on].mean(), rows.ruler[on].mean(), (rows["size"] * rows.ruler)[on].mean(), 0])
        top, clock_top = price.loc[(name, "FULL", 0.1)], price.loc[(name, "CLOCK", 0.1)]
        assert top.ruler < 0.8 < clock_top.ruler and all(np.isclose(top[f"{k}_gap"], top[k] - clock_top[k]) and top[f"{k}_gap_low"] < top[f"{k}_gap"] < top[f"{k}_gap_high"] and clock_top[f"{k}_gap"] == 0 for k in ("bps", "steady"))
    steady = pd.read_csv(tmp_path / "STEADY_RULER.csv").set_index(["epoch", "model"])
    plain = pd.read_csv(tmp_path / "PAGE.csv").query("set == 'ALL60'").set_index(["epoch", "model"])
    gain = [t.auc.xs("FULL", level=1) - t.auc.xs("CLOCK", level=1) for t in (steady, plain)]
    assert (gain[0] < gain[1] - 0.05).all()
    late = pd.read_csv(tmp_path / "AGAINST_FROM_2012.csv")
    assert set(late.epoch) == {score.EPOCHS[0]} and "verdict" not in late and late[late.number == "live10"].side.isna().all() and late[late.number == "auc"].side.notna().all() and not np.isclose(late.gap[0], pd.read_csv(tmp_path / "AGAINST.csv").gap[0])


def test_a_model_that_knows_only_the_clock_passes_nothing(starts, tmp_path):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    rng = np.random.default_rng(2)
    noise = {k: clock + 0.05 * rng.normal(size=len(rows)) for k in raw}
    got = phase.judge(tmp_path, rows, noise, {k: sizes["CLOCK"] + 0.01 * rng.normal(size=(len(rows), 1)) for k in sizes}, expit(clock + mood), rows.time[:0])
    assert not got["PASSED"] and all(v <= 0 for v in got["MAIN"]["weeks drawn 1 at a time"].values()) and "6" not in got["MAIN"]["weeks drawn 1 at a time"]


def test_a_chance_that_is_too_sure_or_too_high_does_not_keep_its_word():
    def page(slope, mean):
        return pd.DataFrame([dict(set="ALL60", model="FULL", epoch=e, slope=slope, slope_low=0.1, slope_high=3.0, mean=mean, base=0.10, gap=mean - 0.10) for e in score.EPOCHS])
    assert phase.keeps_its_word(page(1.0, 0.11), "FULL")[0] and not phase.keeps_its_word(page(0.79, 0.10), "FULL")[0] and not phase.keeps_its_word(page(1.26, 0.10), "FULL")[0]
    assert not phase.keeps_its_word(page(1.0, 0.121), "FULL")[0] and not phase.keeps_its_word(page(1.0, 0.079), "FULL")[0]
    mixed = page(1.0, 0.10)
    mixed.loc[2, "slope"] = 2.0
    assert not phase.keeps_its_word(mixed, "FULL")[0]
    mixed = page(1.0, 0.10)
    mixed.loc[0, "slope"] = 2.0  # the years before 2022 decide nothing
    assert phase.keeps_its_word(mixed, "FULL")[0]


def test_a_sure_gap_that_is_too_small_is_no_lift():
    def held(new, old=0.0001, verdict=1):
        return pd.DataFrame([dict(question="4", set="ALL60", epoch=e, number=n, gap=g, verdict=verdict) for n in ("auc", "brier") for e, g in zip(score.EPOCHS, (old, *new) if n == "auc" else (1e-5,) * 3)])
    assert [phase.lift(held(g), "4") for g in ((0.002, 0.003), (0.0019, 0.01), (0.01, 0.0019))] == [1, 0, 0]
    assert phase.lift(held((-0.003, -0.0019), verdict=-1), "4") == 0 and phase.lift(held((-0.003, -0.002), verdict=-1), "4") == -1 and phase.lift(held((0.01, 0.01), verdict=0), "4") == 0


def test_better_signals_must_hold_everywhere():
    def table(a, b):
        return pd.DataFrame([dict(question="1a", set="ALL60", epoch=e, number=n, side=s) for n in ("top10", "auc") for e, s in zip(score.EPOCHS, (0, a, b) if n == "top10" else (0, 0, 0))])
    assert phase.signals([table(1, 1), table(1, 1)], "1a")
    assert not any(phase.signals(t, "1a") for t in ([table(1, 1), table(1, 0)], [table(0, 1), table(1, 1)], [table(1, 1), table(-1, 1)]))


def test_the_files_say_what_the_answer_says(starts, tmp_path, monkeypatch):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    monkeypatch.setattr(phase, "LEAST", 0.9)  # so large that no gap is enough
    got = phase.judge(tmp_path, rows, raw, sizes, expit(clock + mood), rows.time[:0])
    held = pd.read_csv(tmp_path / "AGAINST.csv")
    assert not got["PASSED"] and held[held.question.notna() & (held.set == "ALL60")].verdict.eq(0).all() and held[(held.one == "FULL") & (held.two == "MEMORY") & (held.set == "ALL60")].verdict.eq(1).all()


def test_a_missing_forecast_stops_the_answer(starts, tmp_path, monkeypatch):
    rows, clock, mood = starts
    raw, sizes = told(rows, clock, mood)
    monkeypatch.setattr(phase.trees.data, "load", lambda *a: None)
    monkeypatch.setattr(phase.trees.data, "atr", lambda bars: np.ones(int(rows["at"].max()) + 20))
    monkeypatch.setattr(phase.label, "rows", lambda bars, atr: rows.drop(columns="ruler").assign(at=rows["at"] + 1))
    monkeypatch.setattr(phase.label, "paths", lambda *a: (None, None))
    monkeypatch.setattr(phase.label, "coin", lambda *a: (expit(clock + mood), None))
    raw["HMM"] = np.where(rows.year == 2023, np.nan, raw["HMM"])
    folder(tmp_path, rows.assign(at=rows["at"] + 1), raw, sizes, {})
    with pytest.raises(ValueError, match="MISSING"):
        phase.answer(tmp_path, range(2010, 2027), None, False)
    assert not (tmp_path / "RESULT.json").exists()


def test_no_price_from_after_the_last_test_year():
    assert phase.until(range(2010, 2015)) == pd.Timestamp("2015-01-01", tz="UTC") and phase.until(range(2010, 2027)) == pd.Timestamp("2026-07-01", tz="UTC")


def test_the_questions_are_those_of_the_plan():
    assert phase.QUESTIONS == {"1a": ("FULL", "CLOCK"), "1b": ("FULL", "TABLE"), "2a": ("HMM", "CLOCK"), "2b": ("HMM", "TABLE"), "3a": ("VOL", "CLOCK"), "3b": ("VOL", "TABLE"), "4": ("FULL", "NO_HMM"), "5": ("FULL", "NO_CROSS"), "6": ("BLEND", "FULL")}
    assert (phase.SLOPE, phase.NEAR, phase.BLOCK, phase.NETS, phase.LEAST) == ((0.8, 1.25), 0.2, 8, (1, 2, 3), 0.002) and np.isclose(logit(0.5), 0)
