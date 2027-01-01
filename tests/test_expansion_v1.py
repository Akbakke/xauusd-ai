"""Triggers of an expansion: each goes off on the right bar and no other, nothing looks ahead, and the counting finds what is there and nothing else. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.studies import big_moves_v1 as moves
from gx1.studies import expansion_state_v1 as expansion
from gx1.studies import expansion_v1 as study
from tests.test_big_moves_v1 import COMES, plan
from tests.test_rule_miner_v1 import RELEASES
from tests.test_us10y_lead_v1 import market

OUTSIDE = COMES.assign(event=plan().event.to_numpy())


def prepared(bars, note):
    k = study.prepare(bars=bars[["time", "open", "high", "low", "close", "volume"]], outside=(note, plan(), OUTSIDE), with_book=False)
    return k


@pytest.fixture(scope="module")
def small():
    bars, note = market(stop="2012-08-01")
    return bars, note, prepared(bars, note)


def thirds(k):
    """Call the thirds of an invented tape the three epochs."""
    n = len(k.t.epoch)
    return k._replace(t=k.t._replace(epoch=np.arange(n) * 3 // n))


def day_of(k, text):
    """Bars of one trading day, by its New York date."""
    day = (pd.DatetimeIndex(k.t.bars.time).tz_convert("America/New_York").tz_localize(None) + pd.Timedelta("7h")).floor("D")
    return np.flatnonzero(day == pd.Timestamp(text))


def at(t, hhmm):
    """Is this the bar that closes then in New York?"""
    return t.ny % 1440 == int(hhmm[:2]) * 60 + int(hhmm[3:])


# The triggers


def test_the_night_is_locked_at_two(small):
    _, _, k = small
    t, b = k.t, k.t.bars
    (top, floor), _ = expansion.asia(t)
    ny = pd.DatetimeIndex(b.time).tz_convert("America/New_York")
    opened = (ny.hour * 60 + ny.minute).to_numpy()
    for text in ("2012-01-11", "2012-03-13", "2012-05-02"):
        i = day_of(k, text)
        night = i[(opened[i] >= 1080) | (opened[i] < 120)]
        after = i[(opened[i] >= 120) & (opened[i] < 1020)]
        assert len(night) == 96 and len(after) == 180
        assert np.isnan(top[night]).all() and (top[after] == b.high[night].max()).all() and (floor[after] == b.low[night].min()).all()


def by_hand(k, top, floor):
    """The rule for a break of a level, bar by bar: outside now, inside at one of the last three closes, and no such break that way the last hour."""
    c, out, last = k.t.bars.close.to_numpy(), np.zeros(len(k.t.clock), np.int8), {1: -99, -1: -99}
    for i in range(3, len(c)):
        if k.t.day[i - 3] != k.t.day[i]:
            continue
        for way, outside in ((1, c[i] > top[i] and min(c[i - 3 : i]) <= top[i]), (-1, c[i] < floor[i] and max(c[i - 3 : i]) >= floor[i])):
            if outside:
                if i - last[way] > 12:
                    out[i] = way
                last[way] = i
    return out


def test_breaks_of_the_night_and_of_yesterday(small):
    _, _, k = small
    from gx1.features import new_york
    for name, pair in (("ASIA", expansion.asia(k.t)[0]), ("YESTERDAY", new_york.yesterday(k.t.bars))):
        mine = by_hand(k, *pair)
        assert np.array_equal(k.fired[name], mine) and (mine > 0).sum() > 30 and (mine < 0).sum() > 30


def test_rolling_ranges_end_before_the_bar(small):
    _, _, k = small
    b = k.t.bars
    c, h, l = (b[x].to_numpy() for x in ("close", "high", "low"))  # noqa: E741
    for name, n in expansion.RANGES.items():
        raw = np.array([0] * n + [int(c[i] > h[i - n : i].max()) - int(c[i] < l[i - n : i].min()) for i in range(n, len(c))], np.int8)
        assert np.array_equal(k.fired[name], expansion.fresh(raw, 12)) and (k.fired[name] != 0).sum() > 100


def test_a_run_of_new_highs_is_one_break():
    side = np.array([0, 1, 1, 0, 1] + [0] * 12 + [1] + [-1] + [0] * 11 + [-1, 1], np.int8)
    out = expansion.fresh(side, 12)
    assert np.flatnonzero(out).tolist() == [1, 17, 18, 31] and out[[1, 17, 18, 31]].tolist() == [1, 1, -1, 1]


def test_hard_and_expanding_by_hand(small):
    _, _, k = small
    b, z = k.t.bars, k.s.fields.volz_tod.to_numpy()
    hard, wide = expansion.strength(k.t, z)
    o, h, l, c = (b[x].to_numpy() for x in ("open", "high", "low", "close"))  # noqa: E741
    for i in range(20000, 23000, 7):
        body = c[i] - o[i]
        strong = abs(body) >= 0.5 * (h[i] - l[i]) and abs(body) >= 0.15 * k.t.atr[i] and z[i] > 0
        assert hard[i] == (np.sign(body) if strong else 0)
        quarter = [h[i - 3 * j - 2 : i - 3 * j + 1].max() - l[i - 3 * j - 2 : i - 3 * j + 1].min() for j in range(13)]
        hour = [h[i - 12 * j - 11 : i - 12 * j + 1].max() - l[i - 12 * j - 11 : i - 12 * j + 1].min() for j in range(2)]
        assert wide[i] == (quarter[0] >= 1.5 * np.mean(quarter[1:]) and hour[0] > hour[1])
    assert np.array_equal(k.fired["BURST"], expansion.fresh((hard * wide).astype(np.int8), 12))


def test_breaks_after_a_release(small):
    _, _, k = small
    b, ends = k.t.bars, pd.DatetimeIndex(k.t.bars.time) + pd.Timedelta("5min")
    seen = 0
    for first in (5, 10):
        want = np.zeros(len(b), np.int8)
        for r in RELEASES:
            opening = np.flatnonzero((ends > r) & (ends <= r + pd.Timedelta(minutes=first)))
            later = np.flatnonzero((ends > r + pd.Timedelta(minutes=first)) & (ends <= r + pd.Timedelta("60min")))
            assert len(opening) == first // 5 and len(later) == 12 - first // 5
            for way, out in ((1, b.close[later] > b.high[opening].max()), (-1, b.close[later] < b.low[opening].min())):
                if out.any():
                    want[later[out.to_numpy().argmax()]] = way
                    seen += 1
        assert np.array_equal(k.fired[f"EVENT_{first}"], want)
    assert seen > 15


def test_the_value_area_needs_two_closes():
    day = np.zeros(40, np.int64)
    t = type("T", (), dict(day=day))()
    close = np.r_[np.full(10, 100.0), 103, 100, 103, 104, 105, np.full(25, 100.0)]
    edges, holes = np.array([[102.0, 98.0]]), [np.array([[90.0, 95.0]])]
    def levels(*_):
        return edges, holes
    old, expansion.day_levels = expansion.day_levels, levels
    try:
        out = expansion.volume_triggers(t, close, None)[0]
    finally:
        expansion.day_levels = old
    assert np.flatnonzero(out["VALUE"]).tolist() == [13] and out["VALUE"][13] == 1 and not out["LVN"].any()


def test_a_valley_lies_between_two_hills():
    hills = np.r_[np.full(40, 2), np.full(50, 100), np.full(30, 10), np.full(40, 60), np.full(60, 1)]
    (found,) = expansion.valleys(1000, hills, 5)
    assert abs(found[0] - 1090) <= 5 and abs(found[1] - 1120) <= 5  # the thin ends are no valley
    assert expansion.valleys(0, np.r_[np.full(50, 100), np.full(30, 40), np.full(50, 60)], 5) == []  # 40 is more than half of the lower hill, 60


def test_through_a_valley_in_a_quarter_of_an_hour():
    day, start = np.zeros(12, np.int64), np.array([0, 1])
    floor, top = np.array([10.0]), np.array([12.0])
    quick = np.array([9, 9, 9, 9, 11, 13, 14, 14, 11, 9, 9, 9], float)
    slow = np.array([9, 9, 11, 11, 11, 11, 13, 14, 14, 14, 14, 14], float)
    assert np.flatnonzero(expansion._through(quick, day, start, floor, top, 3)).tolist() == [5, 9] and expansion._through(quick, day, start, floor, top, 3)[9] == -1
    assert not expansion._through(slow, day, start, floor, top, 3).any()


def test_volume_is_spread_over_the_bar(small):
    _, _, k = small
    days = expansion.spot_days(k.t)
    assert len(days) == k.t.day[-1] + 1
    for d in (30, 90):
        i = np.flatnonzero(k.t.day == d)
        base, v, bars = days[d]
        assert bars == len(i) and base == round(k.t.bars.low[i].min() * 10) and base + len(v) - 1 == round(k.t.bars.high[i].max() * 10)
        assert v.sum() == pytest.approx(1000 * k.t.bars.volume[i].sum(), rel=0.01)


def test_levels_of_a_day_come_from_the_days_before(small):
    _, _, k = small
    edges, holes = expansion.day_levels(k.t, expansion.spot_days(k.t))
    bars = k.t.bars.copy()
    here = (k.t.day == 80) & (k.t.into > 65)  # the first bar says how wide a row is that day
    bars.loc[here, ["open", "high", "low", "close"]] *= 1.05
    other, more = expansion.day_levels(k.t._replace(bars=bars), expansion.spot_days(k.t._replace(bars=bars)))
    assert np.array_equal(edges[:81], other[:81], equal_nan=True) and not np.array_equal(edges[81], other[81]) and all(np.array_equal(a, b) for a, b in zip(holes[:81], more[:81]))
    assert sum(map(len, holes)) > 20


def test_any_and_two(small):
    _, _, k = small
    f = k.fired
    for i in np.flatnonzero(f["ANY"])[::20]:
        assert any(f[n][i] == f["ANY"][i] for n in expansion.ORDERED) and not any(f[n][i] == -f["ANY"][i] for n in expansion.ORDERED)
    for i in range(1000, len(f["ANY"]), 5):
        way = f["ANY"][i]
        lately = {expansion.FAMILIES[n] for n in expansion.ORDERED for j in range(3) if way and f[n][i - j] == way}
        assert f["TWO_OR_MORE"][i] == (way if len(lately) >= 2 else 0)
    assert 20 < (f["TWO_OR_MORE"] != 0).sum() < (f["ANY"] != 0).sum() / 2


def test_windows_by_the_clock(small):
    _, _, k = small
    t, w = k.t, k.windows
    assert w["NEW_YORK"][at(t, "07:30")].all() and w["NEW_YORK"][at(t, "10:30")].all() and not w["NEW_YORK"][at(t, "07:25")].any() and not w["NEW_YORK"][at(t, "10:35")].any()
    assert not (w["NEW_YORK"] & w["LONDON"]).any() and not (w["ASIA"] & w["ALL_THREE"]).any()
    london = pd.DatetimeIndex(t.bars.time).tz_convert("Europe/London") + pd.Timedelta("5min")
    minute = (london.hour * 60 + london.minute).to_numpy()
    assert minute[w["LONDON"]].min() == 480
    for r in RELEASES:
        ends = pd.DatetimeIndex(t.bars.time) + pd.Timedelta("5min")
        assert ((ends[w["RELEASE"]] - r) / pd.Timedelta("1min")).to_series().between(0, 20).sum() == 3


# Nothing looks ahead


@pytest.mark.parametrize("stop", ["2012-03-13 18:07", "2012-05-04 12:41", "2012-06-20 06:02"])
def test_nothing_changes_when_the_rest_is_gone(small, stop):
    bars, note, k = small
    stop = pd.Timestamp(stop, tz="UTC")
    there = bars.time + pd.Timedelta("5min") <= stop
    cut = bars[there].reset_index(drop=True)
    short = prepared(cut, note[note.index <= stop])
    n = len(cut)
    for name, v in k.fired.items():
        assert np.array_equal(v[:n], short.fired[name]), name
    for name, v in k.filters.items():
        if name in ("TREND", "NOTE", "QUIET_NIGHT", "NOTE_GOLD_4H"):  # the others lean on a limit that is the same in all years
            assert np.array_equal(v[:n], short.filters[name]), name
    for name, v in k.windows.items():
        assert np.array_equal(v[:n], short.windows[name]), name


# The counting


def test_two_hours_of_silence_each_way():
    side = np.zeros(60, np.int8)
    side[[0, 10, 23, 24, 30, 47, 48]] = [1, -1, 1, 1, -1, 1, 1]
    assert study.apart(side, 24).tolist() == [0, 10, 24, 48]


def test_signals_need_all_three(small):
    _, _, k = small
    for a in study.arms(k)[::9]:
        assert (k.fired[a.trigger][a.row] == a.side).all() and k.windows[a.place][a.row].all() and k.known[a.row].all()
        assert a.filter == study.NONE or (k.filters[a.filter][a.row] == a.side).all()
        for way in (1, -1):
            assert len(a.row) < 2 or (np.diff(a.row[a.side == way]) >= 24).all()


def pushed(k, name, edge, seed=3):
    """The same market, where `edge` of the signals of one trigger go the right way by decree."""
    rng, size = np.random.default_rng(seed), {w: v.copy() for w, v in k.size.items()}
    row = np.flatnonzero(k.fired[name])
    row = row[rng.random(len(row)) < edge]
    for v in size.values():
        v[row] = np.abs(v[row]) * k.fired[name][row]
    return k._replace(size=size)


def test_an_edge_is_found_and_luck_is_not(small, monkeypatch):
    _, _, k = small
    monkeypatch.setattr(study, "LEAST", 15)
    monkeypatch.setattr(study, "LEAST_WEEKS", 8)
    k = thirds(k)
    plain = study.study(k, 500)
    found = study.study(pushed(k, "RANGE_4H", 0.7), 500)
    hit = found[3][found[3].STABLE]
    assert plain[0]["stable"] <= 2 and len(hit) > 3 and {"RANGE_4H"} <= set(hit.trigger)
    assert found[3][(found[3].trigger == "RANGE_4H") & (found[3]["filter"] == "NONE") & (found[3].place == "ALL_THREE")].STABLE.all()
    turned = study.study(pushed(k._replace(fired={n: v if n != "RANGE_4H" else -v for n, v in k.fired.items()}), "RANGE_4H", 0.7)._replace(fired=k.fired), 500)[3]
    assert turned[(turned.trigger == "RANGE_4H") & (turned["filter"] == "NONE") & (turned.place == "ALL_THREE")].CLEARLY_WORSE.all()


def test_the_opposite_way_is_never_called_stable(small, monkeypatch):
    _, _, k = small
    monkeypatch.setattr(study, "LEAST", 15)
    monkeypatch.setattr(study, "LEAST_WEEKS", 8)
    table = study.study(thirds(k), 300)[3]
    assert (table.score[table.STABLE] > 0).all() and not (table.STABLE & table.CLEARLY_WORSE).any()


def test_a_trigger_turned_upside_down_looks_the_same(small):
    _, _, k = small
    row = np.flatnonzero(k.known & (k.fired["ANY"] != 0))[:400]
    side = k.fired["ANY"][row]
    a, b = study.oriented(k, row, side), study.oriented(k, row, -side)
    assert list(a) == list(b) and (a.body == -b.body).all() and np.array_equal(a.gold_15m.to_numpy(), -b.gold_15m.to_numpy(), equal_nan=True) and np.array_equal(a.range_1h, b.range_1h)


def test_it_is_gone_when_the_years_are_sealed():
    bars, _ = market(start="2026-06-25", stop="2026-07-03")
    with pytest.raises(Exception, match="SEALED_PRICES"):
        study.prepare(bars=bars, with_book=False)


def test_moves_are_those_of_step_one(small):
    _, _, k = small
    for w in study.WINDOWS:
        assert np.array_equal(k.size[w], moves.moves(k.t, w).size, equal_nan=True)