"""Models that are kept say of later starts what the yearly walk says of them, also when nothing of the years they learned from is there. Invented markets only."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from gx1.audit import expansion_tcn_v1 as net
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, frozen_expansion as frozen, steady_expansion as steady
from tests.test_steady_expansion_v1 import PLANS, market, tape, told, utc

YEAR, FIRST, CPU = 2012, pd.Timestamp("2012-01-01", tz="UTC"), torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def small():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trees, "HOW", dict(trees.HOW, min_data_in_leaf=300, learning_rate=0.1))
        patch.setattr(trees, "MOST", 60)
        torch.set_num_threads(2)
        yield


@pytest.fixture(scope="module")
def world():
    rows, x = market()
    return SimpleNamespace(rows=rows, x=x)


@pytest.fixture(scope="module")
def kept(world):
    return frozen.learn(world, FIRST)


def test_kept_models_say_what_the_walk_says(world, kept):
    test, scores, sizes, note = told(world.rows, world.x, YEAR)
    later = SimpleNamespace(rows=world.rows.iloc[test].reset_index(drop=True), x=world.x.iloc[test].reset_index(drop=True))
    got, large = frozen.tell(json.loads(json.dumps(kept)), later.rows, later.x)  # nothing of the years before is there
    assert list(got) == ["TABLE", "RULE", "CLOCK", "TREES"] and list(large) == ["CLOCK", "TREES"] and len(test) > 1000
    for name, v in got.items():
        np.testing.assert_allclose(v, scores[name], rtol=0, atol=1e-9, err_msg=name)
    for name, v in large.items():
        np.testing.assert_allclose(v, sizes[name], rtol=0, atol=1e-9, err_msg=name)
    assert kept["rows"] == {k: note["rows"][k] for k in ("fit", "stop", "learn")} and kept["many"]["TREES clean"] == note["trees"]["TREES"]


def test_the_order_and_the_company_of_the_starts_do_not_matter(world, kept):
    """TABLE numbers its lines by who comes first, and RULE has scales of its own. Neither may be taken from the starts that are asked about."""
    some = np.random.default_rng(1).choice(len(world.rows), 400, replace=False)
    whole, large = frozen.tell(kept, world.rows, world.x)
    part, less = frozen.tell(kept, world.rows.iloc[some], world.x.iloc[some])
    for name in whole:
        np.testing.assert_array_equal(whole[name][some], part[name], err_msg=name)
    for name in large:
        np.testing.assert_array_equal(large[name][some], less[name], err_msg=name)


def test_nothing_from_five_days_before_or_later_is_learned(world, kept):
    late = (world.rows.end > FIRST - trees.GAP).to_numpy()
    rng = np.random.default_rng(3)
    other = SimpleNamespace(rows=world.rows.assign(clean=np.where(late, rng.random(len(late)) < 0.5, world.rows.clean).astype(float), size=np.where(late, 9.0, world.rows["size"])), x=world.x.mask(np.repeat(late[:, None], world.x.shape[1], 1), 1.0))
    again = frozen.learn(other, FIRST)
    assert again == kept and pd.Timestamp(kept["last"]) <= FIRST - trees.GAP and kept["first"] == "2012-01-01 00:00:00+00:00"


def test_it_may_be_kept_on_any_day_and_when_nothing_later_is_there(world, kept):
    day = utc("2012-07-01")
    there = (world.rows.end <= day).to_numpy()
    cut = SimpleNamespace(rows=world.rows[there].reset_index(drop=True), x=world.x[there].reset_index(drop=True))
    fold = trees.fold(cut.rows, day, asked=False)
    assert len(fold.test) == 0 and cut.rows.end.iloc[fold.learn].max() <= day - trees.GAP < cut.rows.end.max()
    some = frozen.learn(cut, day)
    assert some == frozen.learn(world, day) and some != kept
    with pytest.raises(ValueError, match="EMPTY_YEAR"):
        trees.fold(cut.rows, day)  # asked about a year that has not come


def test_other_fields_are_refused(world, kept):
    for x in (world.x[world.x.columns[::-1]], world.x.iloc[:-1]):
        with pytest.raises(ValueError, match="FIELDS_DIFFER"):
            frozen.tell(kept, world.rows, x)


def test_a_line_that_was_never_seen_gets_the_usual_share(world, kept):
    rows, x = world.rows.iloc[[0]], world.x.iloc[[0]].assign(ny_minute=np.float32(1385.0))
    for k in x.filter(regex="^to_|^since_"):
        x[k] = np.float32(4320 if k.startswith("to_") else 1440)
    assert frozen.tell(kept, rows, x)[0]["TABLE"][0] == pytest.approx(np.log(kept["table"]["usual"] / (1 - kept["table"]["usual"])))


def test_a_kept_network_says_the_same_of_a_cold_tape(tmp_path, monkeypatch):
    """One file, read again and asked about bars that begin later: it has the scales with it, and says what the walk says of the same year."""
    for k, v in dict(PASSES=2, BATCH=64).items():
        monkeypatch.setattr(net, k, v)
    bars = tape("2011-09-01", "2012-03-01", 5)
    vix = pd.Series(np.random.default_rng(1).uniform(12, 30, 200), pd.date_range("2011-08-01 21:00", periods=200, tz="UTC"))
    ready = steady.made(bars, plans=PLANS, vix=vix)
    fold, first = trees.fold(ready.rows, utc("2012-02-01"), asked=False), utc("2012-02-01")
    monkeypatch.setattr(steady, "ready", lambda end: ready)
    net.keep(str(first.date()), 1, tmp_path, CPU, steady, steady.NO_MARKETS)
    note = json.loads((tmp_path / "FROZEN_1.json").read_text())
    assert note["learn"] == len(fold.learn) and pd.Timestamp(note["last"]) <= first - trees.GAP
    score, size = net.told(tmp_path / "FROZEN_1.npz", ready, CPU, steady.NO_MARKETS)
    assert len(score) == len(ready.rows) and np.isfinite(score).all() and size.shape == (len(score), 3)
    cold = steady.made(bars[bars.time >= "2011-12-01"].reset_index(drop=True), plans=PLANS, vix=vix)
    some, _ = net.told(tmp_path / "FROZEN_1.npz", cold, CPU, steady.NO_MARKETS)
    at = ready.rows.time.searchsorted(cold.rows.time)
    same = np.flatnonzero((cold.rows.time >= "2012-02-20").to_numpy())
    steady_fields = np.isclose(cold.x.iloc[same], ready.x.iloc[at[same]], atol=1e-6, equal_nan=True).all(1)
    warm_bars = np.allclose(cold.atr[cold.rows["at"].iloc[same]], ready.atr[ready.rows["at"].iloc[at[same]]])
    assert np.array_equal(ready.rows.time.iloc[at], cold.rows.time) and warm_bars
    if steady_fields.any():
        np.testing.assert_allclose(some[same][steady_fields], score[at[same]][steady_fields], atol=1e-4)
    assert abs(some[same] - score[at[same]]).mean() < 0.3 and label.LONG == 12
