"""The user's own example: up a hundred dollars and back again is two legs, and the target follows both."""

import numpy as np

from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import turning_points_v1 as turning
from tests.test_native_m5_selective_direction_v1 import bars

PATH = np.r_[4000 - 5.0 * np.arange(8)[::-1] ** 0, np.linspace(4000, 4100, 7), np.linspace(4085, 4000, 6), np.linspace(4015, 4100, 6)]


def test_up_and_back_is_two_legs():
    t = turning.turns(PATH, np.full(len(PATH), 40.0))
    assert PATH[t[-2:]].tolist() == [4100, 4000] and t[-1] - t[-2] == 6
    rows = np.arange(t[-2], t[-1])
    t = np.r_[int(np.argmin(PATH[: t[-2]])), t[-2:]]
    inside, up, done = turning.along(PATH, t, rows)
    assert inside.all() and not up.any() and done[0] == 0 and (np.diff(done) > 0).all() and done[-1] < 1
    first = turning.along(PATH, t, np.arange(t[0] + 1, t[1]))
    assert first[1].all()


def test_the_target_is_up_at_the_bottom_and_down_at_the_top(monkeypatch):
    data = bars(1200).iloc[:len(PATH)].copy().reset_index(drop=True)
    data["open"] = data["close"] = PATH
    data["high"], data["low"] = PATH + 1, PATH - 1
    monkeypatch.setattr(horizons.model, "h1_atr", lambda b: np.full(len(b), 40.0))
    side, resolved = horizons.first_reach(data, 12, 0.75)
    assert side[7] == 1 and side[14] == -1 and PATH[7] < 4001 and PATH[14] == 4100 and resolved[14]


def test_shares_are_counted_by_part():
    leg_up, done = np.ones(100, bool), np.linspace(0, 0.99, 100)
    side = np.where(done >= 0.75, -1, 1)  # late in the leg the next move is down
    side[:5] = 0
    got = turning.page(done >= 0.5, leg_up, done, np.ones(100, bool), side)
    assert [v["along_percent"] for v in got.values()] == [0, 0, 0, 100, 100, 50]
    assert [v["next_percent"] for v in got.values()] == [0, 0, 0, 100, 0, 26.3] and got["all"]["count"] == 100
