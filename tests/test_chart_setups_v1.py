"""Each setup is found where it was drawn, never earlier than it could be seen, and results match a slow walk."""

import copy

import numpy as np
import pandas as pd
import pytest

from gx1.audit import chart_setup_study_v1 as study
from gx1.features import chart_setups_v1 as charts
from gx1.models import native_m5_selective_direction_v1 as model
from tests.test_native_m5_selective_direction_v1 import bars


@pytest.fixture(autouse=True)
def short_start(monkeypatch):
    monkeypatch.setattr(model, "WARMUP_BARS", 400)


def drawn(path, day_high=1e9, day_low=-1e9, wick=0.2):
    """Bars that open at the last close and go straight to the next point. ATR is fixed at 1."""
    c = np.asarray(path, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(dict(open=o, high=np.maximum(o, c) + wick, low=np.minimum(o, c) - wick, close=c, atr=1.0,
                             day_high=day_high, day_low=day_low, day=0, row=np.arange(len(c))))


def flat(n=60, at=100.0):
    return [at + 0.05 * (i % 2) for i in range(n)]


def test_retest_of_yesterdays_high():
    got = charts.buys(drawn([*flat(), 101.5, 102.2, 101.6, 101.05, 101.5], day_high=101.0), 24)["RETEST"]
    assert got == [(64, pytest.approx(min(101.05 - 0.2, 101.0) - 0.25))]
    assert not charts.buys(drawn([*flat(), 101.1, 101.05, 101.2], day_high=101.0), 24)["RETEST"]  # never left the level


def test_false_break_of_yesterdays_low():
    f = drawn([*flat(), 98.8, 98.5, 99.4], day_low=99.0)
    assert charts.buys(f, 24)["FALSE_BREAK"] == [(62, pytest.approx(98.3 - 0.25))]
    slow = drawn([*flat(), 98.8, 98.7, 98.6, 98.5, 99.4], day_low=99.0)
    assert not charts.buys(slow, 24)["FALSE_BREAK"]


def test_double_bottom_breaks_its_neck_once():
    down, up = [100 - 0.5 * i for i in range(1, 9)], [96 + 0.5 * i for i in range(1, 5)]
    path = [*flat(), *down, *up, *[98 - 0.5 * i for i in range(1, 5)], *[96 + 0.5 * i for i in range(1, 8)]]
    got = charts.buys(drawn(path), 24)["DOUBLE"]
    assert len(got) == 1 and path[got[0][0]] > 98.2 >= path[got[0][0] - 1] and got[0][1] == pytest.approx(95.8 - 0.25)


def test_falling_line_is_broken_once():
    path = [*flat(), *[100 + 0.5 * i for i in range(1, 7)], *[103 - 0.5 * i for i in range(1, 9)], *[99 + 0.5 * i for i in range(1, 5)],
            *[101 - 0.5 * i for i in range(1, 7)], *[98 + 0.5 * i for i in range(1, 9)]]
    got = charts.buys(drawn(path), 24)["LINE_BREAK"]
    x1, x2 = 60 + 5, 60 + 6 + 8 + 3
    value = [103.2 + (101.2 - 103.2) / (x2 - x1) * (i - x1) for i in range(len(path))]
    first = next(i for i in range(x2 + 1, len(path)) if path[i] > value[i])
    assert [g[0] for g in got] == [first]


def test_bounce_needs_three_turns_at_the_level():
    leg = [*[100 + 0.5 * i for i in range(1, 6)], *[102.5 - 0.5 * i for i in range(1, 6)]]
    got = charts.buys(drawn([*[101.0 + 0.3 * i for i in range(50)][::-1], 100.5, 100.0, *leg, *leg, *leg, *leg, 100.5, 101.0]), 24)["BOUNCE"]
    assert got and got[0][0] >= 50 + 2 + 30  # the third low must be confirmed first


def test_later_bars_change_no_earlier_setup_and_selling_mirrors_buying():
    data = bars(12000)
    whole, part = charts.find(data, "M15"), charts.find(data[:9000], "M15")
    assert sum(len(v) for v in part.values()) > 20
    for k in charts.TARGET:
        early = whole[k][whole[k][:, 0] < 8980]
        np.testing.assert_allclose(early, part[k][part[k][:, 0] < 8980])
    f, per_day = charts.frame(data, "M15")
    one, two = charts.buys(f, per_day), charts.buys(charts.mirrored(charts.mirrored(f)), per_day)
    assert one == two


def test_yesterday_is_the_previous_new_york_day():
    data = bars(3000)
    f, _ = charts.frame(data, "H1")
    day = (data.time.dt.tz_convert("America/New_York") + pd.Timedelta("7h")).dt.tz_localize(None).dt.floor("D")
    i = 200
    today = day[f.row[i]]
    before = data[(day == day[day < today].max()).to_numpy()]
    assert len(before) >= 100 and f.day_high[i] == before.high.max() and f.day_low[i] == before.low.min()


def quote(n=7000):
    rng = np.random.default_rng(3)
    c = 100 + np.cumsum(rng.normal(0, 0.05, n))
    o = np.r_[c[0], c[:-1]] + rng.normal(0, 0.02, n)
    mid = dict(open=o, close=c, high=np.maximum(o, c) + 0.02, low=np.minimum(o, c) - 0.02)
    return {f"{s}_{k}": v + d for s, d in (("bid", -0.03), ("ask", 0.03)) for k, v in mid.items()}


@pytest.mark.parametrize("side", [1, -1])
def test_result_matches_a_slow_walk(side):
    q = quote()
    out, back = ("bid", "ask") if side > 0 else ("ask", "bid")
    for i in range(0, 1200, 60):
        enter, want = q[back + "_close"][i], None
        for k in range(i + 1, i + 1 + study.LONGEST):
            worst, best = (q[out + "_low"][k], q[out + "_high"][k]) if side > 0 else (q[out + "_high"][k], q[out + "_low"][k])
            if side * (worst - enter) <= -1.0:
                want = min(-1.0, side * (q[out + "_open"][k] - enter)), k - i
            elif side * (best - enter) >= 2.0:
                want = 2.0, k - i
            if want:
                break
        want = want or (side * (q[out + "_close"][i + study.LONGEST] - enter), study.LONGEST)
        assert study.hold(q, i, side, 1.0, 2.0) == pytest.approx(want)
    assert study.hold(q, 6990, side, 50.0, 2.0) is None


def test_success_needs_every_part():
    good = {k: dict(mean_r=0.1, random_r=0.0) for k in study.SPANS}
    good["all"]["mean_r_9967"] = [0.01, 0.2]
    assert study.verdict(good)["success"]
    for span, key, bad in (("all", "mean_r_9967", [-0.01, 0.2]), ("2010-2015", "mean_r", -0.01), ("all", "random_r", 0.2)):
        case = copy.deepcopy(good)
        case[span][key] = bad
        assert not study.verdict(case)["success"]
