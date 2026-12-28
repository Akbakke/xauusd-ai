"""The one test of sure calls that agree with ten-year notes: right groups, right years, and the locked verdicts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gx1.scripts import fetch_outside_m5_v1 as fetcher
from gx1.setups import rate_agreement as agree
from gx1.setups import rate_model


def test_the_years_are_before_everything_that_made_the_two_parts():
    cfg, before = agree.settings(), rate_model.settings()
    assert (cfg.first_test, cfg.end) == ("2012-01-01", "2016-01-01")
    assert {k: v for k, v in cfg.as_dict().items() if k not in ("first_test", "end")} == {k: v for k, v in before.as_dict().items() if k not in ("first_test", "end")}


def test_the_fetch_stays_inside_the_older_years():
    manifest = json.loads((Path(__file__).parents[1] / "configs/research/NOTES_M5_20261228_002.json").read_text())
    start, stop = fetcher.scope(manifest)
    assert manifest["markets"] == ["USB10Y_USD"] and start < pd.Timestamp("2012-01-01", tz="UTC") and stop == pd.Timestamp("2015-10-01", tz="UTC")
    assert Path(manifest["data_directory"]) == agree.OLDER.parent


def test_the_short_rule_goes_first():
    np.testing.assert_array_equal(agree.joined({"15m": np.array([1, 0, -1, 0]), "30m": np.array([-1, -1, 0, 0])}), [1, -1, -1, 0])


def told(right_when_same, right_else, n=12000):
    rng = np.random.default_rng(2)
    side = rng.choice([-1, 1], n)
    way = np.where(rng.random(n) < 0.4, rng.choice([-1, 1], n), 0)
    guess = rng.choice([-1, 1], n)
    same = way == guess
    good = rng.random(n) < np.where(same, right_when_same, right_else)
    side = np.where(good, guess, -guess)
    answer = rate_model.labels.Direction(side, side, np.arange(n), np.ones(n, bool), side.astype(float))
    table = pd.DataFrame(dict(row=np.arange(n), top10=np.where(np.arange(n) % 4 == 0, 0, guess)))
    return table, answer, way, np.repeat([2012, 2013, 2014, 2015], n // 4), np.arange(n) // 60


def test_groups_and_verdict():
    data = told(0.7, 0.52)
    a = agree.agreement(*data)
    table, _, way, *_ = data
    call = table.top10.to_numpy()
    assert a["same"]["calls"] == ((call != 0) & (way == call)).sum() and a["same"]["calls"] + a["others"]["calls"] == a["sure"]["calls"] == (call != 0).sum()
    assert a["against"]["calls"] + a["silent"]["calls"] == a["others"]["calls"]
    assert a["same"]["right"] == pytest.approx(0.7, abs=0.03) and a["gap"]["points"] == pytest.approx(18, abs=4) and agree.says_agreement(a) == "HELPS"
    assert agree.says_agreement(agree.agreement(*told(0.45, 0.55))) == "NO_HELP"


@pytest.mark.parametrize("calls, points, low, over, says", [(199, 9, 5, 0.05, "UNCLEAR"), (500, 3, -1, 0.05, "UNCLEAR"), (500, 3, 1, -0.01, "UNCLEAR"), (500, 0, -3, 0.05, "NO_HELP"), (500, 3, 0.1, 0.01, "HELPS")])
def test_the_locked_verdicts(calls, points, low, over, says):
    assert agree.says_agreement(dict(same=dict(calls=calls, over_95=(over, 1)), gap=dict(points=points, low=low))) == says
