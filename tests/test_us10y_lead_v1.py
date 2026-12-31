"""Jerks in the ten-year note: the signals, the three ways out, luck and the demand. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.data import SEALED_FROM
from gx1.gbdt import trades as old_trades
from gx1.judge import net_move
from gx1.setups import leads
from gx1.studies import us10y_lead_v1 as study

FIVE = pd.Timedelta("5min")


def hours(start, stop):
    """Five-minute bars from Sunday 18:00 to Friday 17:00 in New York, without the hour from 17:00."""
    time = pd.date_range(start, stop, freq="5min", tz="UTC", inclusive="left")
    ny = time.tz_convert("America/New_York")
    m, d = ny.hour * 60 + ny.minute, ny.dayofweek
    return time[((d < 4) & ((m < 1020) | (m >= 1080))) | ((d == 4) & (m < 1020)) | ((d == 6) & (m >= 1080))]


def market(start="2011-11-01", stop="2012-06-01", seed=1, spread=0.3, follow=0.0, rise=0.0, link=1.5):
    """Gold and the note, bar by bar. Gold does `link` of the note's move at once and `follow` of it in the bar after."""
    time, rng = hours(start, stop), np.random.default_rng(seed)
    n = len(time)
    wave = 1 + 0.5 * np.sin(np.arange(n) / 1500)  # quiet weeks and wild ones
    push = rng.standard_t(3, n) * 1e-4 * wave
    gold = np.log(1500) + np.cumsum(rise + rng.normal(0, 4e-4, n) * wave + link * push + follow * np.r_[0, push[:-1]])
    c = np.exp(gold)
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 2e-5, n))
    wide = np.abs(rng.normal(0, 2e-4, (2, n)))
    h, l = np.maximum(o, c) * np.exp(wide[0]), np.minimum(o, c) * np.exp(-wide[1])  # noqa: E741
    bars = pd.DataFrame(dict(time=time, open=o, high=h, low=l, close=c, volume=rng.integers(50, 500, n).astype(float)))
    half = spread / 2 * (1 + 0.5 * rng.random(n))
    for k in ("open", "high", "low", "close"):
        bars[f"bid_{k}"], bars[f"ask_{k}"] = bars[k] - half, bars[k] + half
    note = pd.Series(np.log(125) + np.cumsum(push), pd.DatetimeIndex(time) + FIVE)
    return bars, note


@pytest.fixture(scope="module")
def small():
    bars, note = market()
    return study.tape(bars), note


def test_no_trade_is_open_at_17_in_new_york(small):
    t, _ = small
    begin, end = study.rows(t)
    ny = pd.DatetimeIndex(t.bars.time).tz_convert("America/New_York")
    on = begin >= 0
    assert on.sum() > 10000 and np.array_equal(on, t.open_for)
    assert (begin[on] == np.flatnonzero(on) + 1).all()
    for e in end.values():
        assert (t.day[e[on]] == t.day[np.flatnonzero(on)]).all() and (e[on] >= begin[on]).all()
    closed = (ny.hour * 60 + ny.minute).to_numpy() + 5
    assert t.into[on].max() == 1320 and closed[on][(t.into[on] == 1320)].tolist() == [900] * (t.into[on] == 1320).sum()
    assert (t.clock[end["2H"][on]] - t.clock[begin[on]]).max() == 23 * study.FIVE and (t.clock[end["1H"][on]] - t.clock[begin[on]]).max() == 11 * study.FIVE


def test_time_forms_pay_the_spread_on_both_sides(small):
    t, _ = small
    (real, plain), (begin, end) = study.results(t), study.rows(t)
    i = np.flatnonzero(t.open_for)[777]
    a, b, q = begin[i], end["1H"][i], t.bars
    assert b == a + 11
    assert real[0, 0, i] == pytest.approx((q.bid_close[b] - q.ask_open[a]) / t.atr[i])
    assert real[0, 1, i] == pytest.approx((q.bid_open[a] - q.ask_close[b]) / t.atr[i])
    assert plain[0, 0, i] == pytest.approx((q.close[b] - q.open[a]) / t.atr[i]) and plain[0, 1, i] == pytest.approx(-plain[0, 0, i])
    on = t.open_for
    cost = (plain - real)[:2][:, :, on]
    assert cost.min() > 0


def slow(q, side, i, a, b, size):
    """The breakout form once more, one bar at a time, with the prices as they are."""
    if side > 0:
        paid, best = q.ask_open[a], -np.inf
        for k in range(a, b + 1):
            stop = max(paid - 0.5 * size, best - size)
            if q.bid_low[k] <= stop:
                return (min(stop, q.bid_open[k]) - paid) / size
            best = max(best, q.bid_high[k])
        return (q.bid_close[b] - paid) / size
    paid, best = q.bid_open[a], np.inf
    for k in range(a, b + 1):
        stop = min(paid + 0.5 * size, best + size)
        if q.ask_high[k] >= stop:
            return (paid - max(stop, q.ask_open[k])) / size
        best = min(best, q.ask_low[k])
    return (paid - q.ask_close[b]) / size


def test_the_breakout_form_is_the_slow_one(small):
    t, _ = small
    real, (begin, end) = study.results(t)[0], study.rows(t)
    some = np.random.default_rng(0).choice(np.flatnonzero(t.open_for), 400, replace=False)
    q = {k: t.bars[k].to_numpy() for k in t.bars}
    q = type("Q", (), q)
    for s, side in enumerate((1, -1)):
        want = [slow(q, side, i, begin[i], end["BREAKOUT"][i], t.atr[i]) for i in some]
        assert np.allclose(real[2, s, some], want)
    got = real[2][:, t.open_for]
    assert got.max() > 2 and np.median(got) < 0  # few large wins, many small losses


def test_a_gap_through_the_stop_is_filled_at_the_open():
    o, h, l, c = (np.array(v, float) for v in ([0, 100, 90], [0, 101, 91], [0, 99.8, 89], [0, 100, 90]))  # noqa: E741
    got = study._ride(o, o, h, l, c, np.array([2.0, 1, 1]), np.array([1, -1, -1]), np.array([2, -1, -1]), 0.5, 1.0)
    assert got[0] == pytest.approx((90 - 100) / 2)


def test_the_stop_follows_only_bars_that_have_closed():
    o, h, l, c = (np.array(v, float) for v in ([0, 100, 104, 104], [0, 104, 104.5, 104], [0, 99.5, 103, 101], [0, 104, 104, 102]))  # noqa: E741
    got = study._ride(o, o, h, l, c, np.array([2.0, 1, 1, 1]), np.array([1, -1, -1, -1]), np.array([3, -1, -1, -1]), 0.5, 1.0)
    assert got[0] == pytest.approx((102.5 - 100) / 2)  # not stopped in the first bar, where the fall to 99.5 may have come after the top


def test_left_takes_out_the_rise():
    bars, note = market(rise=2e-5, spread=0.0)
    t = study.tape(bars)
    raw, mid = study.results(t)
    real, plain = study.left(t, raw, mid)
    year = t.bars.time.dt.year.to_numpy()
    assert np.allclose(raw[:, :, t.open_for], mid[:, :, t.open_for])
    for y in np.unique(year[t.open_for]):
        here = t.open_for & (year == y)
        assert np.allclose(plain[:, :, here].mean(2), 0) and mid[0, 0, here].mean() > 0
    usual = net_move.drift(mid[0, 0, t.open_for], year[t.open_for])
    assert np.allclose(real[0, 1, t.open_for], net_move.left(-1, mid[0, 0, t.open_for], usual, 0))


def test_a_jerk_is_four_times_the_usual_and_needs_an_unbroken_clock(small):
    t, note = small
    seen = study.note_seen(t, note)
    for n in (1, 3):
        side, move = study.jerk(t, seen, n), study.moved(t, seen, n)
        i = np.flatnonzero(side)
        assert 50 < len(i) < 0.1 * len(side)
        for k in i[:: len(i) // 20]:
            past = [abs(move[j]) for j in range(k - n - study.MONTH + 1, k - n + 1) if j >= 0 and np.isfinite(move[j])]
            assert abs(seen[k] - seen[k - n]) >= 4 * np.mean(past) and side[k] == np.sign(seen[k] - seen[k - n])
            assert t.clock[k] - t.clock[k - n] == n * study.FIVE
    gap = np.flatnonzero(np.diff(t.clock) > study.FIVE) + 1
    assert np.isnan(study.moved(t, seen, 1)[gap]).all() and np.isfinite(study.moved(t, seen, 1, 60)[gap]).any()


def test_the_leading_rule_is_the_confirmed_one(small):
    t, note = small
    seen, c = study.note_seen(t, note), t.bars.close.to_numpy()
    want = leads.lead(np.log(c), -leads.seen(note, t.bars, "20min"), t.atr / c, 3)  # as gx1.setups.rate_agreement has it, with rates and not prices
    assert np.array_equal(study.signals(t, seen)["LEAD_M15"], want)


def test_a_note_price_over_20_minutes_old_is_not_used(small):
    t, note = small
    at = t.bars.time[20000] + FIVE
    holed = note[(note.index <= at) | (note.index > at + pd.Timedelta("1h"))]
    seen = study.note_seen(t, holed)
    assert seen[20004] == note[at] and np.isnan(seen[20005]) and np.isnan(seen[20012]) and seen[20013] == note[at + pd.Timedelta("1h5min")]


def test_nothing_later_changes_a_signal_or_an_earlier_trade(small):
    t, note = small
    releases = pd.DatetimeIndex(["2012-02-03 13:30", "2012-03-14 18:00"], tz="UTC")
    cut = 25000
    whole, part = study.listing(t, note, releases), study.listing(study.tape(t.bars.iloc[:cut]), note, releases)
    late = part_note = note[note.index <= t.bars.time[cut - 1] + FIVE]
    assert len(late) < len(note)
    blind = study.listing(study.tape(t.bars.iloc[:cut]), part_note, releases)
    total = 0
    for k, (row, side) in whole.items():
        old = row < cut - 300
        for other in (part, blind):
            r, s = other[k]
            assert np.array_equal(r[r < cut - 300], row[old]) and np.array_equal(s[r < cut - 300], side[old])
        total += old.sum()
    assert total > 500


def test_a_release_is_seen_only_after_it_came(small):
    t, _ = small
    came = pd.Timestamp("2012-02-03 13:30", tz="UTC")
    since = study.since_release(t, pd.DatetimeIndex([came]))
    ends = t.bars.time + FIVE
    assert np.isinf(since[(ends <= came).to_numpy()]).all()
    first = np.flatnonzero((ends > came).to_numpy())[0]
    assert since[first : first + 7].tolist() == [5, 10, 15, 20, 25, 30, 35]
    g = study.groups(t, since)
    assert g["EVENT"].sum() == 6 and not (g["EVENT"] & g["SESSION"]).any()


def test_the_groups_follow_local_clocks(small):
    t, _ = small
    g = study.groups(t, np.full(len(t.clock), np.inf))
    assert np.array_equal(g["SESSION"], g["LONDON"] | g["NEW_YORK"]) and np.array_equal(~g["SESSION"], g["ASIA"])
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    london, ny = ends.tz_convert("Europe/London"), ends.tz_convert("America/New_York")
    for i in np.random.default_rng(2).choice(np.flatnonzero(t.open_for), 500):
        l, n = london[i].hour * 60 + london[i].minute, ny[i].hour * 60 + ny[i].minute  # noqa: E741
        want = "NEW_YORK" if 500 <= n <= 900 else "LONDON" if l >= 480 and 0 < n < 500 else "ASIA"
        assert g[want][i], (london[i], ny[i])


def test_at_most_one_trade_in_two_hours(small):
    t, note = small
    for row, side in study.listing(t, note, pd.DatetimeIndex(["2012-02-03 13:30"], tz="UTC")).values():
        assert (np.diff(row) >= 24).all() and t.open_for[row].all() and np.isin(side, (-1, 1)).all()


def test_weeks_and_slots(small):
    t, _ = small
    on = t.open_for
    assert t.week[on].min() == 0 and len(t.epoch) == t.week.max() + 1
    assert len(set(zip(t.week.tolist(), t.slot.tolist()))) == len(t.week)  # one bar for each week and slot
    ny = pd.DatetimeIndex(t.bars.time).tz_convert("America/New_York")
    same = pd.DataFrame(dict(slot=t.slot, at=ny.strftime("%a %H:%M"))).drop_duplicates()
    assert same.slot.is_unique and same["at"].is_unique


def test_a_week_belongs_to_the_epoch_of_its_wednesday():
    bars, _ = market("2015-11-01", "2016-02-01")
    t = study.tape(bars)
    year = t.bars.time.dt.year.to_numpy()
    wednesday = pd.DatetimeIndex(t.bars.time).dayofweek == 2
    want = np.where(year <= 2015, 0, 1)
    assert set(t.epoch) == {0, 1} and (t.epoch[t.week[wednesday]] == want[wednesday]).all()


def by_hand(value, week):
    """Mean over its uncertainty with a week as one observation, the long way."""
    m, S = value.mean(), 0.0
    for w in np.unique(week):
        S += (value[week == w] - m).sum() ** 2
    k = len(np.unique(week))
    return m / (np.sqrt(S * k / (k - 1)) / len(value))


def invented(tries=6, weeks=80, seed=3, edge=0.0):
    rng = np.random.default_rng(seed)
    epoch = np.repeat(np.arange(4), weeks // 4)
    count = rng.integers(0, 6, (tries, weeks)).astype(float)
    way = np.where(count > 0, rng.normal(0, 1, (tries, weeks)) * np.sqrt(count) + edge * count, 0)
    return study.Weeks(count, way, -way - 0.1 * count), epoch


def test_the_score_is_mean_over_uncertainty_by_week(small):
    t, _ = small
    rng = np.random.default_rng(1)
    row = np.sort(rng.choice(np.flatnonzero(t.open_for), 600, replace=False))
    side = rng.choice((-1, 1), 600).astype(np.int8)
    value = np.nan_to_num(study.results(t)[0])
    one = t._replace(epoch=np.repeat(np.arange(4), len(t.epoch) // 4 + 1)[: len(t.epoch)])
    n, weeks, mean, score = study.epochs(study.sums(one, [(row, side), (row[:300], side[:300])], value), one.epoch)
    assert n.shape == (6, 4)
    for f in range(3):
        for e in range(4):
            here = one.epoch[t.week[row]] == e
            got = value[f, np.where(side > 0, 0, 1), row][here]
            assert n[f, e] == here.sum() and weeks[f, e] == len(np.unique(t.week[row][here])) and mean[f, e] == pytest.approx(got.mean())
            assert score[f, e] == pytest.approx(by_hand(got, t.week[row][here]))


def test_flips_turn_whole_weeks_and_the_same_for_every_try():
    w, epoch = invented()
    best, many, kept = study.flipped(w, epoch, 50, seed=9, edges=(0.0, 0.5), at_a_time=4)
    rng = np.random.default_rng(9)
    turn = [rng.integers(0, 2, ((epoch == e).sum(), 50)) for e in range(4)]
    for d in (0, 17, 49):
        f = np.concatenate([x[:, d] for x in turn]).astype(bool)
        score = study.epochs(study.Weeks(w.count, np.where(f, w.other, w.way), w.way), epoch)[3]
        assert best[d] == pytest.approx(score.min(1).max(), abs=1e-4) and many[d] == (score.min(1) > 0).sum()
        more = study.epochs(study.Weeks(w.count, np.where(f, w.other, w.way) + 0.5 * w.count, w.way), epoch)[3]
        assert np.allclose(kept[0.0][:, d], score.min(1), atol=1e-4) and np.allclose(kept[0.5][:, d], more.min(1), atol=1e-3)


def test_moved_trades_keep_epoch_weekday_and_time(small):
    t, _ = small
    one = t._replace(epoch=np.repeat(np.arange(4), len(t.epoch) // 4 + 1)[: len(t.epoch)])
    rng = np.random.default_rng(5)
    row = np.sort(rng.choice(np.flatnonzero(t.open_for), 900, replace=False))
    side = rng.choice((-1, 1), 900).astype(np.int8)
    value = np.nan_to_num(study.results(t)[0])
    best, _ = study.carried(one, [(row, side)], value, np.ones(3, bool), 3, seed=7)
    rng, first = np.random.default_rng(7), np.searchsorted(one.epoch, np.arange(4))
    length = np.diff(np.r_[first, len(one.epoch)])
    at = {(w, s): i for i, (w, s) in enumerate(zip(t.week, t.slot)) if t.open_for[i]}
    for d in range(3):
        step, new, way = [rng.integers(1, k) for k in length], [], []
        for r, s in zip(row, side):
            e = one.epoch[t.week[r]]
            to = at.get((first[e] + (t.week[r] - first[e] + step[e]) % length[e], t.slot[r]))
            if to is not None:
                assert one.epoch[t.week[to]] == e and to != r
                new.append(to), way.append(s)
        score = study.epochs(study.sums(one, [(np.array(new), np.array(way, np.int8))], value), one.epoch)[3]
        assert best[d] == pytest.approx(score.min(1).max())


def test_the_answers():
    t = type("T", (), dict(epoch=np.repeat(np.arange(4), 25)))
    one = np.ones((5, 100))
    count = one * 2
    count[4, 60:75] = 0  # too few weeks in an epoch
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 0.2, (5, 100))
    way = noise + np.array([1.0, 0.12, 0.0, -1.0, 1.0])[:, None] * count
    way[2, 25:50] -= 3
    w = study.Weeks(count, way, -way)
    bare = study.Weeks(count, way + 0.2, -way)
    use = study.enough(*study.epochs(w, t.epoch)[:2])
    assert use.tolist() == [True, True, True, True, False]
    got = study.verdicts(t, w, bare, w, use, dict(ceiling=2.0, ceiling_without_spread=30.0))
    assert got.APPROVED.tolist() == [True, True, False, False, False] and got.SURE.tolist() == [True, False, False, False, False]
    assert got.score[1] == pytest.approx(study.epochs(w, t.epoch)[3][1].min()) and np.isnan(got.score[4])
    assert not study.verdicts(t, w, bare, study.Weeks(count, way - count, -way), use, dict(ceiling=2.0, ceiling_without_spread=30.0)).SURE.any()  # it must hold with one rise too
    assert not study.verdicts(t, w, bare, study.Weeks(count, way + 9 * count, -way), use, dict(ceiling=2.0, ceiling_without_spread=100.0)).SURE.any()  # and one rise alone is not enough
    count[0, 5:] = 0
    count[0, :5] = 40
    assert not study.enough(*study.epochs(study.Weeks(count, way, way), t.epoch)[:2])[0]


def test_sealed_prices_stop_the_run():
    bars, _ = market("2026-06-15", "2026-07-02")
    with pytest.raises(ValueError, match="SEALED"):
        study.tape(bars, pd.Timestamp("2026-06-20", tz="UTC"))
    assert bars.time.iloc[-1] >= SEALED_FROM


def test_an_edge_put_in_is_found_and_none_is_not():
    """Gold follows the note one bar later, or it does not. The whole way from prices to scores."""
    for follow, there in ((3.0, True), (0.0, False)):
        bars, note = market(follow=follow, seed=11, spread=0.05)
        t = study.tape(bars)
        t = t._replace(epoch=np.repeat(np.arange(4), len(t.epoch) // 4 + 1)[: len(t.epoch)])
        real, plain = study.left(t, *study.results(t))
        row, side = study.trades(t, study.jerk(t, study.note_seen(t, note), 1), np.ones(len(t.clock), bool))
        score = study.epochs(study.sums(t, [(row, side)], np.nan_to_num(real)), t.epoch)[3]
        assert (score[0].min() > 1) == there, score


def test_the_old_triple_barrier_gives_the_same_first_stop(small):
    """Where the trailing stop never moved past the first one and the day was long enough, the old tool agrees."""
    t, _ = small
    real = study.results(t)[0]
    old = old_trades.triple_barrier(t.bars, t.atr, 100.0, 0.5, 6, 1)
    on = t.open_for & old.known & (np.abs(old.r + 1) < 1e-9) & (real[2, 0] > -0.5000001) & (real[2, 0] < -0.4999999)
    assert on.sum() > 1000


def test_the_numbers_of_the_plan():
    s = study
    assert (s.TIGHT, s.TRAIL, s.LAST_ENTRY, s.MONTH, s.JERK, s.COOLDOWN, s.AFTER) == (0.5, 1.0, 1320, 5520, 4.0, 24, 30)
    assert (s.LEAST, s.LEAST_WEEKS, s.PERCENT, s.FLIPS, s.MOVES) == (40, 20, 95.0, 10000, 1000) and s.HOURS == {"1H": 1, "2H": 2} and s.BARS == {"M5": 1, "M15": 3}
    assert s.START == pd.Timestamp("2011-12-01", tz="UTC") and list(s.EPOCHS.values()) == [(2011, 2015), (2016, 2021), (2022, 2024), (2025, 2026)]
    assert (s.FIRST_ENTRY, s.LONGEST_WAIT) == (65, 15)


def test_no_trade_before_the_start(small):
    t, _ = small
    assert t.bars.time[np.flatnonzero(t.open_for)[0]] == pd.Timestamp("2011-12-01", tz="UTC")


@pytest.mark.parametrize("start, stop, wednesday, before, after", [("2021-12-01", "2022-02-01", "2022-01-05", 1, 2), ("2024-12-01", "2025-02-01", "2025-01-01", 2, 3)])
def test_the_other_two_borders(start, stop, wednesday, before, after):
    t = study.tape(market(start, stop)[0])
    monday = pd.Timestamp(wednesday, tz="UTC") - pd.Timedelta("2D")
    epoch, new = t.epoch[t.week], (t.bars.time >= monday).to_numpy()
    assert set(epoch[new]) == {after} and set(epoch[t.bars.time < monday - pd.Timedelta("3D")]) == {before}


def test_the_drift_is_from_mid_prices_so_the_spread_stays(small):
    t, _ = small
    raw, mid = study.results(t)
    real, plain = study.left(t, raw, mid)
    year = t.bars.time.dt.year.to_numpy()
    for y in (2011, 2012):
        here = t.open_for & (year == y)
        cost = (mid - raw)[:, :, here].mean(2)
        assert (cost > 0.01).all() and np.allclose(real[:, :, here].mean(2), -cost) and np.allclose(plain[:, :, here].mean(2), 0)


def test_a_short_day_and_a_hole():
    bars, _ = market()
    ny = bars.time.dt.tz_convert("America/New_York")
    short = (ny.dt.date == pd.Timestamp("2012-02-22").date()) & (ny.dt.hour.between(13, 16))
    hole = (ny.dt.date == pd.Timestamp("2012-02-15").date()) & (ny.dt.hour == 11) & (ny.dt.minute < 30)
    t = study.tape(bars[~(short | hole)].reset_index(drop=True))
    begin, end = study.rows(t)
    on = np.flatnonzero(t.open_for)
    for form, e in end.items():
        assert (t.day[e[on]] == t.day[on]).all(), form
    for form, h in study.HOURS.items():
        assert (t.clock[end[form][on]] - t.clock[begin[on]]).max() < 12 * h * study.FIVE


def test_one_bar_late(small):
    t, _ = small
    on, (begin, end) = np.flatnonzero(t.open_for)[:-30], study.rows(t, late=1)  # the tape itself ends in the middle of a day
    assert (begin[on] == on + 2).all() and (end["1H"][on] == on + 13).all()


def test_all_jerks_and_only_those(small):
    t, note = small
    seen = study.note_seen(t, note)
    for n in (1, 3):
        move = study.moved(t, seen, n)
        size, side = np.abs(move), study.jerk(t, seen, n)
        close = np.flatnonzero(size >= 3 * study.usual(move, n))  # those near the limit, on both sides of it
        for k in close[close > 20000][::5]:
            usual = np.nanmean(size[k - n - 5519 : k - n + 1])  # moves that were over when this one began
            assert side[k] == (np.sign(move[k]) if size[k] >= 4 * usual else 0) and study.usual(move, n)[k] == pytest.approx(usual, rel=1e-9)


def test_the_four_signals_have_the_right_length(small):
    t, note = small
    seen, c = study.note_seen(t, note), t.bars.close.to_numpy()
    got = study.signals(t, seen)
    for name, n in (("M5", 1), ("M15", 3)):
        assert np.array_equal(got[f"JERK_{name}"], study.jerk(t, seen, n)) and np.array_equal(got[f"LEAD_{name}"], leads.lead(np.log(c), seen, t.atr / c, n))


def test_the_wait_is_counted_from_the_trades_of_the_group(small):
    t, note = small
    releases = pd.DatetimeIndex(pd.date_range("2011-12-02 13:30", "2012-05-30 13:30", freq="B", tz="UTC"))
    since = study.since_release(t, releases)
    found, by, got = study.signals(t, study.note_seen(t, note)), study.groups(t, since), study.listing(t, note, releases)
    for (k, g), (row, side) in got.items():
        want, last = [], -100
        for i in np.flatnonzero((found[k] != 0) & by[g] & t.open_for):
            if i >= last + 24:
                want.append(i)
                last = i
        assert row.tolist() == want and side.tolist() == found[k][want].tolist(), (k, g)


def test_the_other_way_is_the_opposite_trade_on_real_quotes(small):
    t, _ = small
    value = np.nan_to_num(study.results(t)[0])
    row = np.flatnonzero(t.open_for)[::97]
    side = np.where(np.arange(len(row)) % 3, 1, -1).astype(np.int8)
    w = study.sums(t, [(row, side), (row, -side)], value)
    assert np.allclose(w.other[:3], w.way[3:]) and np.allclose(w.way[:3], w.other[3:]) and (w.way[:3].sum(1) + w.other[:3].sum(1) < 0).all()


def test_enough_is_forty_trades_in_twenty_weeks_in_every_epoch():
    n, weeks = np.full((5, 4), 40.0), np.full((5, 4), 20.0)
    n[1, 2], weeks[2, 0], n[3], weeks[4, 1:] = 39, 19, [500, 500, 500, 39], 19
    assert study.enough(n, weeks).tolist() == [True, False, False, False, False]


def test_the_ceiling_is_the_higher_of_the_two_and_a_result_is_not_told(small):
    t, _ = small
    t = t._replace(epoch=np.repeat(np.arange(4), len(t.epoch) // 4 + 1)[: len(t.epoch)])
    keep, study_least = (study.LEAST, study.LEAST_WEEKS), (20, 4)
    study.LEAST, study.LEAST_WEEKS = study_least
    try:
        real, plain = study.left(t, *study.results(t))
        rng, on = np.random.default_rng(0), np.flatnonzero(t.open_for)
        listed = [(np.sort(rng.choice(on, k, replace=False)), rng.choice((-1, 1), k).astype(np.int8)) for k in (30, 600, 900, 1200)]
        w, bare, use, told = study.ceilings(t, listed, real, plain, 200, 40)
        assert use.tolist() == [False] * 3 + [True] * 9
        zero = np.nan_to_num
        ours, free = study.sums(t, listed, zero(real)), study.sums(t, listed, zero(plain))
        assert np.array_equal(w.way, ours.way) and np.array_equal(bare.way, free.way) and (w.way.sum(1) < bare.way.sum(1)).all()
        some = lambda x: study.Weeks(*(v[use] for v in x))  # noqa: E731
        flip = np.percentile(study.flipped(some(ours), t.epoch, 200)[0], 95)
        move = np.percentile(study.carried(t, listed, zero(real), use, 40)[0], 95)
        without = np.percentile(study.flipped(some(free), t.epoch, 200, seed=303)[0], 95)
        moved = np.percentile(study.carried(t, listed, zero(plain), use, 40, seed=404)[0], 95)
        assert told["ceiling"] == pytest.approx(max(flip, move), abs=1e-4) and abs(flip - move) > 1e-3
        assert told["ceiling_without_spread"] == pytest.approx(max(without, moved), abs=1e-4) and without > flip and moved > move
        assert (told["flip_without_spread"], told["move_without_spread"]) == (pytest.approx(without, abs=1e-4), pytest.approx(moved, abs=1e-4))
    finally:
        study.LEAST, study.LEAST_WEEKS = keep


@pytest.mark.parametrize("turn, away", [(1.0, 2.0), (2.0, 1.0)])
def test_the_higher_ceiling_counts_whichever_it_is(small, monkeypatch, turn, away):
    t, _ = small
    monkeypatch.setattr(study, "flipped", lambda w, epoch, draws, seed=101, edges=(): (np.full(9, turn + (seed == 303) * 10), np.ones(9), {}))
    monkeypatch.setattr(study, "carried", lambda t, listed, value, use, draws, seed=202: (np.full(9, away + (seed == 404) * 10), np.ones(9)))
    monkeypatch.setattr(study, "enough", lambda n, weeks: np.ones(len(n), bool))
    flat = np.zeros((3, 2, len(t.clock)))
    told = study.ceilings(t, [(np.array([50]), np.array([1], np.int8))], flat, flat, 9, 9)[3]
    assert (told["flip"], told["move"], told["ceiling"]) == (turn, away, 2.0)
    assert (told["flip_without_spread"], told["move_without_spread"], told["ceiling_without_spread"]) == (turn + 10, away + 10, 12.0)


def test_the_answers_use_the_right_score_and_ceiling():
    t = type("T", (), dict(epoch=np.repeat(np.arange(4), 25)))
    noise = np.random.default_rng(4).normal(0, 0.2, 100)
    count = np.full((3, 100), 2.0)
    way = noise + np.array([0.1, -0.2, 0.1])[:, None] * count
    bare = way + np.array([0.6, 0.6, 0.0])[:, None] * count
    w, free = study.Weeks(count, way, -way), study.Weeks(count, bare, -bare)
    low, low_free = (study.epochs(x, t.epoch)[3].min(1) for x in (w, free))
    limit = (low[0] + low_free[1]) / 2
    got = study.verdicts(t, w, free, w, np.array([True, True, False]), dict(ceiling=0.0, ceiling_without_spread=limit))
    assert low[0] > 0 > low[1] and low[0] < limit < low_free[1]
    assert got.APPROVED.tolist() == [True, False, False] and not got.SURE.any() and got.DIRECTION.tolist() == [True, True, False]
    high = study.verdicts(t, w, free, w, np.array([True] * 3), dict(ceiling=-1.0, ceiling_without_spread=low_free.max() + 1))
    assert not high.DIRECTION.any() and not high.SURE.any()


def test_approved_needs_above_zero_and_above_the_ceiling():
    t = type("T", (), dict(epoch=np.repeat(np.arange(4), 25)))
    count = np.full((2, 100), 2.0)
    way = np.random.default_rng(4).normal(0, 0.2, 100) + np.array([0.1, -0.2])[:, None] * count
    w, use = study.Weeks(count, way, -way), np.array([True, True])
    good, bad = study.epochs(w, t.epoch)[3].min(1)
    assert bad < 0 < good
    ask = lambda ceiling: study.verdicts(t, w, w, w, use, dict(ceiling=ceiling, ceiling_without_spread=ceiling)).APPROVED.tolist()  # noqa: E731
    assert ask(bad - 1) == [True, False] and ask(good - 0.01) == [True, False] and ask(good + 0.01) == [False, False]


def test_the_page_tells_the_side_that_was_taken(small):
    t, _ = small
    raw, mid = study.results(t)
    real, plain = study.left(t, raw, mid)
    row = np.flatnonzero(t.open_for)[::400]
    one = study.left(t, raw, mid, one=True)[0] + 0.5  # the invented prices are of one year, so make it different
    up = study.page(t, row, np.ones(len(row), np.int8), real[0], plain[0], raw[0], one[0])
    assert up["left"] == pytest.approx(real[0, 0, row].mean(), abs=1e-4) and up["left_buys"] == up["left"] and up["left_sells"] is None and up["on_real_quotes"] == pytest.approx(raw[0, 0, row].mean(), abs=1e-4)
    assert up["before_spread"] == pytest.approx(plain[0, 0, row].mean(), abs=1e-4) and up["left_one_rise"] == pytest.approx(one[0, 0, row].mean(), abs=1e-4) and up["left_usd"] == pytest.approx((real[0, 0, row] * t.atr[row]).mean(), abs=1e-4)
    down, now, late = study.page(t, row, -np.ones(len(row), np.int8), real[2], plain[2], raw[2], one[2]), study.tell(t), study.tell(t, late=1)
    assert down["left_sells"] == down["left"] == pytest.approx(real[2, 1, row].mean(), abs=1e-4) and down["buys"] == 0
    both = study.both_pages(t, row, -np.ones(len(row), np.int8), now, late, 2)
    assert both["left"] == down["left"] and both["one_bar_late"]["left"] == pytest.approx(np.nanmean(late.real[2, 1, row]), abs=1e-4) != both["left"]


def test_moving_skips_the_tries_that_are_not_used():
    t = study.tape(market()[0])
    t = t._replace(epoch=np.repeat(np.arange(4), len(t.epoch) // 4 + 1)[: len(t.epoch)])
    value, on, rng = np.nan_to_num(study.results(t)[0]), np.flatnonzero(t.open_for), np.random.default_rng(1)
    a, b = ((np.sort(rng.choice(on, 500, replace=False)), np.full(500, side, np.int8)) for side in (1, -1))
    yes, no = [True] * 3, [False] * 3
    only = study.carried(t, [b], value, np.array(yes), 5)[0]
    assert np.array_equal(study.carried(t, [a, b], value, np.array(no + yes), 5)[0], only)
    one = [study.carried(t, [b], value, np.eye(3, dtype=bool)[f], 5)[0] for f in range(3)]
    assert np.array_equal(np.max(one, 0), only) and not np.array_equal(one[0], only) and not np.array_equal(one[2], only)


def cut(bars, note, i):
    """What was known when bar i closed."""
    return bars.iloc[: i + 1], note[note.index <= bars.time[i] + FIVE]


def test_a_signal_is_the_same_when_the_tape_ends_there(small):
    t, note = small
    bars = t.bars
    all_ = study.signals(t, study.note_seen(t, note))
    for name, side in all_.items():
        turn = np.flatnonzero(np.r_[False, side[1:] != side[:-1]] & t.open_for)  # where it begins or ends
        for i in turn[20:: len(turn) // 8]:
            for j in (i - 1, i):
                part = study.tape(cut(bars, note, j)[0])
                got = study.signals(part, study.note_seen(part, cut(bars, note, j)[1]))[name]
                assert got[-1] == side[j] and part.atr[-1] == t.atr[j], (name, j)


def test_one_rise_is_the_mean_of_all_years(small):
    t, _ = small
    raw, mid = study.results(t)
    real, plain = study.left(t, raw, mid, one=True)
    assert np.allclose((mid - plain)[:, :, t.open_for], mid[:, :, t.open_for].mean(2)[:, :, None]) and np.allclose((raw - real)[:, :, t.open_for], (mid - plain)[:, :, t.open_for])


def test_both_rises_are_told_and_they_differ_over_two_years(small):
    t, _ = small
    later = np.where(np.arange(len(t.clock)) < 20000, 0, 366)
    t = t._replace(bars=t.bars.assign(time=t.bars.time + pd.to_timedelta(later, unit="D")))
    now, (raw, mid) = study.tell(t), study.results(t)
    for got, want in ((now.raw, raw), (now.real, study.left(t, raw, mid)[0]), (now.plain, study.left(t, raw, mid)[1]), (now.one, study.left(t, raw, mid, one=True)[0])):
        assert np.array_equal(got, want, equal_nan=True)
    assert np.nanmax(np.abs(now.one - now.real)) > 1e-3


def test_no_signal_before_18_and_no_long_wait():
    bars, _ = market()
    ny = bars.time.dt.tz_convert("America/New_York")
    early = bars[(ny.dt.hour == 18) & (ny.dt.minute < 15)]
    early = early.assign(time=early.time - pd.Timedelta("1h"))  # some bars from 17:00, as the tape has before 2016
    ten = (ny.dt.date == pd.Timestamp("2012-02-15").date()) & (ny.dt.hour == 11)
    hole = (ten & ny.dt.minute.between(5, 15)) | (ten & ny.dt.minute.between(30, 45))  # three bars gone, and four
    t = study.tape(pd.concat([bars[~hole], early]).sort_values("time", ignore_index=True))
    at = pd.DatetimeIndex(t.bars.time).tz_convert("America/New_York")
    assert len(t.clock) == len(bars) - 7 + len(early) and not t.open_for[at.hour == 17].any() and t.open_for[(at.hour == 18) & (at.minute == 0) & (at >= "2011-12-02")].all()
    day = np.flatnonzero(at.date == pd.Timestamp("2012-02-15").date())
    open_ = dict(zip(at[day].strftime("%H:%M"), t.open_for[day]))
    assert open_["11:00"] and not open_["11:25"] and open_["11:20"]


def test_a_note_that_goes_against_gold_turns_the_leading_rule():
    bars, note = market(link=-1.5)
    t = study.tape(bars)
    seen = study.note_seen(t, note)
    side, move = study.signals(t, seen)["LEAD_M15"], study.moved(t, seen, 3, 10**6)
    on = side != 0
    assert on.sum() > 50 and (side[on] == -np.sign(move[on])).all()
