"""Large moves, every number counted once more in another way. Each of these catches errors that were put in on purpose and that the other tests let through. Invented prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from gx1.data import outside
from gx1.features import new_york
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import big_moves_v1 as study
from gx1.studies import us10y_lead_v1 as lead
from tests.test_big_moves_v1 import COMES, plan, read, split
from tests.test_us10y_lead_v1 import FIVE, market


@pytest.fixture(scope="module")
def small():
    bars, note = market()
    t, m, s = read(bars, note)
    return bars, note, (split(t), m, s)


@pytest.fixture(scope="module")
def large(small):
    """The same tape with moves large enough for 2 and 3 H1 ATR."""
    _, note, (t, m, s) = small
    return t, {w: v._replace(size=v.size * 2.5, slow=v.slow * 2.5) for w, v in m.items()}, s, lead.note_seen(t, note)


def three(v, up, down):
    return np.where(v >= up, 1, np.where(v <= down, -1, 0))


def ago(v, k):
    return np.r_[np.full(k, np.nan), v[:-k]]


# The plan's numbers


def test_the_numbers_are_those_of_the_plan():
    assert study.WINDOWS == (60, 120) and (study.BIG, study.EXTREME, study.QUIET) == (2.0, 3.0, 0.5)
    assert (study.LEAST, study.LEAST_WEEKS, study.PERCENT, study.BEST, study.TEN, study.DRAWS, study.FEW) == (25, 20, 98.3, 20, 10, 4000, 1000)
    assert study.SETS == ((60, 2.0), (60, 3.0), (120, 2.0), (120, 3.0))
    assert set(study.NOT_IN_COMBINATIONS) == {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "LEVELS_1", "RELEASE_IN_16_TO_60M", "RELEASE_IN_61_TO_120M", *(f"RELEASE_15M_{k}" for k in ("CPI", "FOMC", "GDP", "NFP", "PPI", "RETAIL")),
                                              *(f"HOUR_{h:02}" for h in range(24) if h != 17), *(f"AT_{k}" for k in ("YESTERDAY", "RANGE_H4", "RANGE_D1", "LEVEL_H1", "LEVEL_H4", "ROUND_50", "ROUND_100"))}
    assert (state.NEAR, state.SAME, state.LEAST_BREAK, state.RECENT, state.H4_RANGE, state.D1_RANGE) == (0.25, 0.05, 0.25, 6, 960, 5520)
    assert state.FIFTHS["V12_276"] == "v12_276" and state.FIFTHS["V276_5520"] == "v276_5520" and state.FIFTHS["RANGE_1H"] == "range_1h" and state.FIFTHS["RANGE_3H"] == "range_3h"


# What is known at the start


def test_own_fields_by_hand(small):
    bars, note, (t, m, s) = small
    close, high, low = (t.bars[k].to_numpy() for k in ("close", "high", "low"))
    x, seen, atr = s.fields, lead.note_seen(t, note), t.atr
    level, log = atr / close, np.log(close)
    mean = lambda v, n: pd.Series(v).ewm(span=n, adjust=False).mean().to_numpy()  # noqa: E731
    for i in np.flatnonzero(m[60].known & (t.into > 200))[9000::1501]:
        assert x.range_1h[i] == pytest.approx((high[i - 11 : i + 1].max() - low[i - 11 : i + 1].min()) / atr[i])
        assert x.range_3h[i] == pytest.approx((high[i - 35 : i + 1].max() - low[i - 35 : i + 1].min()) / atr[i])
        assert x.m5_bars_1h[i] == pytest.approx((high - low)[i - 11 : i + 1].mean() / atr[i])
        assert x.m15_bars_3h[i] == pytest.approx(np.mean([high[j - 2 : j + 1].max() - low[j - 2 : j + 1].min() for j in range(i - 33, i + 1, 3)]) / atr[i])
        assert x.atr_level[i] == pytest.approx(level[i] / np.nanmean(level[i - 5519 : i + 1]))
        at = [log[i], *(mean(log[: i + 1], n)[-1] for n in (240, 600, 960))]
        assert x.ema_cluster[i] == pytest.approx((max(at) - min(at)) / level[i])
        assert x.gold_15m[i] == pytest.approx((close[i] - close[i - 3]) / atr[i])
        for k, n in (("note_5m", 1), ("note_15m", 3)):
            past = np.abs(np.where(t.clock[n:] - t.clock[:-n] == n * lead.FIVE, seen[n:] - seen[:-n], np.nan))  # past[j] ends at bar j + n
            assert x[k][i] == pytest.approx((seen[i] - seen[i - n]) / np.nanmean(past[max(i - 2 * n - 5519, 0) : i - 2 * n + 1]))


def test_yesterday_and_the_h4_level_are_counted_by_their_price(small):
    bars, note, (t, m, s) = small
    close, d = t.bars.close.to_numpy(), {k: np.abs(v) for k, v in state.near(t, s.fields).items()}
    day = (new_york.local(t.bars.time) + pd.Timedelta("7h")).dt.date.to_numpy()
    days, n = list(dict.fromkeys(day)), pd.Series(1, day).groupby(level=0).sum()
    for i in np.flatnonzero(m[60].known)[6000::1999]:
        before = [q for q in days[: days.index(day[i])] if n[q] >= 100][-1]
        there = t.bars[day == before]
        assert d["YESTERDAY"][i] == pytest.approx(min(abs(close[i] - there.high.max()), abs(close[i] - there.low.min())) / t.atr[i])
    for tf in ("h1", "h4"):  # at the close of the bar the field counts from the price now
        up, down, unit = (s.fields[f"mtf_level_{k}_dist_atr_{tf}"].to_numpy(float) for k in ("above", "below", "above"))
        newest = np.flatnonzero(np.r_[False, (up[1:] != up[:-1]) | (down[1:] != down[:-1])] & t.open_for)[20:]
        ok = newest[np.isfinite(d[f"LEVEL_{tf.upper()}"][newest]) & np.isfinite(up[newest]) & np.isfinite(down[newest])]
        ratio = d[f"LEVEL_{tf.upper()}"][ok] * t.atr[ok] / np.fmin(np.abs(up[ok]), np.abs(down[ok]))  # the ATR of that chart
        assert len(ok) > 50 and np.nanmedian(np.abs(ratio - pd.Series(ratio).rolling(9, center=True, min_periods=1).median())) < (0.02 if tf == "h1" else 0.25) * np.nanmedian(ratio)


def test_a_level_keeps_its_price_until_the_next_hour_closes(small):
    """At the close of the H1 bar a level above and one below are as far away if they change places. Later in the hour they are not."""
    t, m, s = small[2]
    close, d = t.bars.close.to_numpy(), np.abs(state.near(t, s.fields)["LEVEL_H1"])
    up, down = (s.fields[f"mtf_level_{k}_dist_atr_h1"].to_numpy(float) for k in ("above", "below"))
    assert np.nanmin(up) >= 0 and np.nanmin(down) >= 0
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    for i in np.flatnonzero(m[60].known & (ends.minute == 30) & np.isfinite(up) & np.isfinite(down))[300::41]:
        j = i - 6  # the last close of an H1 bar
        want = min(abs(close[i] - (close[j] + up[i] * t.atr[j])), abs(close[i] - (close[j] - down[i] * t.atr[j]))) / t.atr[i]
        assert d[i] == pytest.approx(want, abs=2e-3)


def test_contexts_say_what_the_plan_says(small):
    bars, note, (t, m, s) = small
    x, close, log = s.fields, t.bars.close.to_numpy(), np.log(t.bars.close.to_numpy())
    f = {k: x[k].to_numpy(float) for k in x}
    names = {"ATR_Z": "atr_z_h1", "BB_WIDTH": "bb_width_atr_h1", "RANGE_1H": "range_1h", "RANGE_3H": "range_3h", "M5_BARS_1H": "m5_bars_1h", "M15_BARS_3H": "m15_bars_3h", "ATR_LEVEL": "atr_level", "V12_276": "v12_276", "V276_5520": "v276_5520", "EMA_CLUSTER": "ema_cluster", "VOLZ": "volz_tod", "NOTE_LINK": "note_link"}
    on = m[60].known
    for k, field in names.items():
        low, high = np.nanquantile(f[field][on], (0.2, 0.8))
        assert np.array_equal(s.context[f"{k}_LOW"], f[field] <= low) and np.array_equal(s.context[f"{k}_HIGH"], f[field] >= high), k
    ema = np.stack([pd.Series(log).ewm(span=n, adjust=False).mean().to_numpy() for n in (240, 600, 960)])
    over = (log > ema).sum(0)
    rose = (ema[:, 12:] > ema[:, :-12]).sum(0)
    one_way = np.r_[np.zeros(12, bool), (rose == 3) | (rose == 0)]
    hour = np.where(t.clock - ago(t.clock.astype(float), 12) == 12 * lead.FIVE, np.abs(close - ago(close, 12)) / t.atr, np.nan)
    a, b, fast, slow_, levels = f["mtf_smc_structure_bias_h1"], f["mtf_smc_structure_bias_h4"], f["rsi_m15"], f["rsi_h1"], f["levels_near"]
    day = (new_york.local(t.bars.time) + pd.Timedelta("7h")).dt.day_name().str.upper()
    want = dict(EMAS_ONE_SIDE=(over == 3) | (over == 0), EMAS_BOTH_SIDES=(over == 1) | (over == 2), EMAS_POINT_ONE_WAY=one_way,
                STRUCTURE_AGREES=((a > 0) & (b > 0)) | ((a < 0) & (b < 0)), STRUCTURE_AGAINST=((a > 0) & (b < 0)) | ((a < 0) & (b > 0)), STRUCTURE_MIXED=(a == 0) | (b == 0),
                RSI_AGREES=(np.minimum(fast, slow_) >= 0.55) | (np.maximum(fast, slow_) <= 0.45), RSI_APART=(np.maximum(fast, slow_) >= 0.55) & (np.minimum(fast, slow_) <= 0.45),
                LEVELS_0=levels < 1, LEVELS_1=levels == 1, LEVELS_2_OR_MORE=levels > 1, LEVELS_3_OR_MORE=levels > 2, GOLD_STILL=hour <= 0.25, GOLD_MOVING=hour >= 1,
                NOTE_STILL=np.abs(f["note_1h"]) <= 0.5, NOTE_MOVING=np.abs(f["note_1h"]) >= 1.5, **{k: (day == k).to_numpy() for k in ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY")}, **{f"AT_{k}": np.abs(v) <= 0.25 for k, v in state.near(t, s.fields).items()})
    for k, v in want.items():
        assert (np.asarray(s.context[k])[6000:] == v[6000:]).mean() > 0.9999, k
    assert set(want) | {f"{k}_{e}" for k in names for e in ("LOW", "HIGH")} == set(s.context)


def test_the_parts_of_the_day_begin_when_the_plan_says(small):
    t, s = small[2][0], small[2][2]
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    ny, london = (ends.tz_convert(z) for z in ("America/New_York", "Europe/London"))
    ny, london = (pd.Series(v.hour * 60 + v.minute) for v in (ny, london))
    first = lambda k, clock: int(clock[s.time[k]].min())  # noqa: E731
    assert first("ASIA_TO_LONDON", london) == 420 and first("LONDON", london) == 540 and first("LONDON_TO_NEW_YORK", ny) == 450 and first("NEW_YORK_MORNING", ny) == 540 and first("NEW_YORK_AFTERNOON", ny) == 720
    got = clock_of_kind(t, s)
    assert got == {k: 7 * int((COMES.assign(event=plan().event.to_numpy()).event == k.lower()).sum()) for k in got}


def clock_of_kind(t, s):
    return {k.upper(): int(s.time[f"RELEASE_15M_{k.upper()}"].sum()) for k in outside.EVENTS}


def test_signs_point_the_way_the_plan_says(small):
    bars, note, (t, m, s) = small
    close, high, low = (t.bars[k].to_numpy() for k in ("close", "high", "low"))
    log, f, seen = np.log(close), {k: s.fields[k].to_numpy(float) for k in s.fields}, lead.note_seen(t, note)
    whole = lambda k: t.clock - ago(t.clock.astype(float), k) == k * lead.FIVE  # noqa: E731
    gold = {k: np.where(whole(k), (close - ago(close, k)) / t.atr, np.nan) for k in (1, 2, 3, 12, 48)}
    want = {}
    for name, k in (("NOTE_5M", "note_5m"), ("NOTE_15M", "note_15m"), ("NOTE_1H", "note_1h"), ("NOTE_4H", "note_4h")):
        want |= {name: np.sign(f[k]), f"{name}_CLEAR": three(f[k], 1.5, -1.5), f"{name}_STRONG": three(f[k], 3, -3)}
    for name, k in (("NOTE_5M", 1), ("NOTE_15M", 3), ("NOTE_1H", 12), ("NOTE_4H", 48)):  # the note itself went that way
        ok = whole(k) & np.isfinite(f[name.lower()])
        assert ok.sum() > 20000 and np.array_equal(s.sides[name][ok], np.sign(seen - ago(seen, k))[ok]), name
    zones = dict(CLUSTER=f["ema_cluster"] <= s.cuts["EMA_CLUSTER"][0], NARROW_BB=f["bb_width_atr_h1"] <= s.cuts["BB_WIDTH"][0], QUIET_3H=f["range_3h"] <= s.cuts["RANGE_3H"][0], LEVELS=f["levels_near"] >= 2)
    for k in (1, 2, 3):
        want[f"GOLD_{5 * k}M"] = three(gold[k], 0.25, -0.25)
        want |= {f"OUT_OF_{z}_{5 * k}M": three(gold[k], 0.25, -0.25) * (ago(v.astype(float), k) > 0) for z, v in zones.items()}
    day = new_york.trading_day(t.bars.time)
    by = t.bars.groupby(day).agg(h=("high", "max"), l=("low", "min"), n=("high", "size"))
    top, floor = (by[k].where(by.n >= 100).ffill().shift().to_numpy()[day] for k in ("h", "l"))
    ema = np.stack([pd.Series(log).ewm(span=n, adjust=False).mean().to_numpy() for n in (240, 600, 960)])
    over, rose = (log > ema).sum(0), np.r_[np.full(12, 1), (ema[:, 12:] > ema[:, :-12]).sum(0)]
    want |= dict(GOLD_15M_JUMP=three(gold[3], 1, -1), GOLD_1H_JUMP=three(gold[12], 1, -1), GOLD_1H=np.sign(f["ret12"]), GOLD_4H=np.sign(f["ret48"]), GOLD_DAY=np.sign(f["ret276"]), CLV_H1=three(f["clv_h1"], 0.8, 0.2), BODY_H1=three(f["body_h1"], 0.6, -0.6),
                 RSI_M15=three(f["rsi_m15"], 0.65, 0.35), RSI_H1=three(f["rsi_h1"], 0.65, 0.35), EDGE_OF_RANGE_H4=three(f["donch_h4"], 0.9, 0.1), CHANNEL_H1=three(f["channel_h1"], 0.6, -0.6), EMAS_SIDE=three(over, 3, 0), EMAS_POINT=three(rose, 3, 0), BEYOND_YESTERDAY=(close > top).astype(int) - (close < floor))
    for tf in ("h1", "m15"):
        lower, upper = f[f"mtf_candle_raw_lower_wick_share_{tf}"], f[f"mtf_candle_raw_upper_wick_share_{tf}"]
        want[f"WICK_{tf.upper()}"] = (lower >= 0.5).astype(int) - (upper >= 0.5)  # a long wick below is read as up
        want[f"REJECTS_YESTERDAY_{tf.upper()}"] = (f[f"rejection_pdl_{tf}"] >= 0.3).astype(int) - (f[f"rejection_pdh_{tf}"] >= 0.3)
    for tf in ("h1", "h4"):
        want[f"SWEPT_SWING_{tf.upper()}"] = (f[f"mtf_smc_sweep_down_depth_atr_{tf}"] > 0).astype(int) - (f[f"mtf_smc_sweep_up_depth_atr_{tf}"] > 0)
        want |= {f"BROKE_SWING_{tf.upper()}": np.sign(f[f"mtf_smc_bos_displacement_atr_{tf}"]), f"STRUCTURE_{tf.upper()}": np.sign(f[f"mtf_smc_structure_bias_{tf}"])}
    for k, v in want.items():
        assert (s.sides[k][6000:] == np.nan_to_num(v)[6000:]).mean() > 0.9999, k
    some = np.flatnonzero(m[60].known)[6000::37]
    for tf, n in (("H4", 960), ("D1", 5520)):  # the range ended half an hour ago
        edge = {i: (high[i - 5 - n : i - 5].max(), low[i - 5 - n : i - 5].min()) for i in some if i - 5 - n >= 0}
        for i, (up, down) in edge.items():
            assert s.sides[f"BROKE_RANGE_{tf}"][i] == int(close[i] > up + 0.1 * t.atr[i]) - int(close[i] < down - 0.1 * t.atr[i])
            assert s.sides[f"SWEPT_RANGE_{tf}"][i] == int(low[i - 5 : i + 1].min() < down and close[i] > down) - int(high[i - 5 : i + 1].max() > up and close[i] < up)
    k = s.sides["BROKE_YESTERDAY"]
    assert ((k > 0) <= (close > top)).all() and ((k < 0) <= (close < floor)).all() and np.abs(k).mean() < 0.5 * np.abs(s.sides["BEYOND_YESTERDAY"]).mean()  # only just broken
    k = np.where(t.into > 65 + 60, s.sides["SWEPT_YESTERDAY"], 0)
    assert (k > 0).sum() > 50 and (pd.Series(low).rolling(12).min().to_numpy()[k > 0] < floor[k > 0]).all() and (pd.Series(high).rolling(12).max().to_numpy()[k < 0] > top[k < 0]).all()
    since = lead.since_release(t, COMES.release_utc)
    for i in np.flatnonzero((since <= 120) & (s.sides["GOLD_SINCE_RELEASE"] != 0)):
        assert s.sides["GOLD_SINCE_RELEASE"][i] == np.sign(close[i] - close[i - int(np.ceil(since[i] / 5))])


# The moves and the score


def test_the_slow_yardstick_is_the_mean_of_twenty_days(small):
    t, m, _ = small[2]
    close = t.bars.close.to_numpy()
    for w in study.WINDOWS:
        for i in np.flatnonzero(m[w].known)[9000::1777]:
            assert m[w].slow[i] == pytest.approx(m[w].usd[i] / (np.nanmean((t.atr / close)[i - 5519 : i + 1]) * close[i]))


def test_two_hours_part_two_moves_of_the_long_window(small):
    t = small[2][0]
    at = np.flatnonzero(study.moves(t, 120).known)[1000]
    row = at + np.array([0, 24, 49])  # two hours, and two hours and five minutes
    assert study.separate(t, row, np.array([1, 1, 1]), 120).tolist() == [0, 0, 1] and study.separate(t, row, np.array([-1, -1, -1]), 60).tolist() == [0, 1, 2]


def test_enough_is_asked_of_every_epoch():
    on = [np.arange(120) // 30 == e for e in range(4)]
    n = np.ones((3, 120))
    n[1, 100:] = 0  # ten weeks in the last epoch
    many = np.array([[25, 25, 25, 25], [99, 99, 99, 99], [99, 99, 99, 24]])
    assert study.enough(study.Sums(n, n, n), many, on).tolist() == [True, False, False]


def tries(seed, count, weeks=120, edge=0.0):
    rng = np.random.default_rng(seed)
    n, side = rng.integers(1, 9, (count, weeks)).astype(float), rng.normal(edge, 1, (count, weeks))
    call = np.round(rng.uniform(-1, 1, (count, weeks)) * n)
    return study.Sums(n, np.clip(np.round(side * n), -n, n), call), rng.integers(8, 20, weeks).astype(float), np.round(rng.normal(0, 4, weeks))


def test_the_ceiling_is_the_best_of_all_tries_both_ways_in_all_groups():
    on, groups = [np.arange(120) // 30 == e for e in range(4)], [tries(1, 4), tries(2, 7), tries(3, 5)]
    best, many = study.luck(groups, on, 300, 9)
    coin = np.concatenate([study.coins(120, 250, 9), study.coins(120, 250, 259)[:, :50]], 1)
    assert len(best) == 300 and abs(coin.mean()) < 0.03
    for d in (0, 7, 131, 249, 250, 299):
        got = []
        for s, every, ups in groups:
            turned = study.Sums(s.n, s.hit * coin[:, d], s.call)
            z = np.stack([study.score(turned, every, ups * coin[:, d], e)[1][:, 0] for e in on])
            got += [*z.min(0), *(-z).min(0)]
        assert best[d] == pytest.approx(max(got)) and many[d] == (np.array(got) > 0).sum()


def test_intervals_are_as_wide_as_they_say(small):
    rng = np.random.default_rng(4)
    t, _, _ = small[2]
    weeks = len(t.epoch)
    week = np.repeat(np.arange(weeks), 40)
    side, call = np.where(rng.random(len(week)) < 0.5, 1.0, -1.0), np.where(rng.random(len(week)) < 0.5, 1.0, -1.0)
    p = study.right(t, week, side, call)
    for e in range(5):
        k = (t.epoch[week] == e) | (e == 4)
        by = pd.Series(100.0 * (side == call)[k]).groupby(week[k]).mean()
        wide = 2 * 1.96 * by.std(ddof=0) / np.sqrt(len(by))
        assert np.diff(p[e]["right_95"])[0] == pytest.approx(wide, rel=0.12) and np.diff(p[e]["points_95"])[0] == pytest.approx(wide, rel=0.25)
        assert p[e]["right"] == pytest.approx(100 * (side == call)[k].mean(), abs=0.006)
    value = rng.normal(3, 1, len(week)) + (week % 2)
    size = np.where(week % 2, 1, 3)
    got = study.interval_of_mean(np.repeat(value, size), np.repeat(week, size))  # weeks of different size, and the mean is of the starts
    assert np.mean(got) == pytest.approx(3.25, abs=0.08) and np.diff(got)[0] == pytest.approx(2 * 1.96 * 0.25 * np.sqrt(1 / weeks) * np.sqrt(3), rel=0.25)


def test_the_page_of_all_epochs_and_of_all_starts_by_hand(small):
    t, m, s = small[2]
    c, side = study.case(t, m[60], 60, 1.0), s.sides["BODY_H1"]
    call = side[c.row].astype(float)
    p, w = study.page(t, c, call), study.whole(t, m[60], side, 1.0)
    row = np.flatnonzero(m[60].known)
    epoch, size = t.epoch[t.week[row]], m[60].size[row]
    share = [np.mean(c.side[c.epoch == e]) for e in range(4)]
    k = call != 0
    assert p["ALL"]["starts"] == k.sum() and p["ALL"]["moves"] == len(set(c.move[k])) and p["ALL"]["weeks"] == len(set(c.week[k]))
    assert p["ALL"]["points"] == pytest.approx(50 * np.mean(call[k] * (c.side[k] - np.array(share)[c.epoch[k]])), abs=0.006)
    for e, name in enumerate((*study.EPOCHS, "ALL")):
        q = k & ((c.epoch == e) | (e == 4))
        assert p[name]["moves"] == len(set(c.move[q])) and p[name]["weeks"] == len(set(c.week[q])) and p[name]["down_right"] == pytest.approx(100 * np.mean(c.side[q & (call < 0)] < 0), abs=0.006)
        here = (epoch == e) | (e == 4)
        on = here & (side[row] != 0)
        got = size[on] * side[row][on]
        assert w[name]["starts"] == on.sum() and w[name]["share_of_time"] == pytest.approx(100 * on.sum() / here.sum(), abs=0.006) and w[name]["right"] == pytest.approx(50 + 50 * np.sign(got).mean(), abs=0.006)
        assert w[name]["big_right"] == pytest.approx(100 * (got > 1.0).mean(), abs=0.006) and w[name]["big_wrong"] == pytest.approx(100 * (got < -1.0).mean(), abs=0.006)
    assert study.whole(t, m[60], side) == study.whole(t, m[60], side, 2.0)


# When


def test_when_by_hand_in_both_yardsticks(small):
    t, m, s = small[2]
    half = (t.ny % 60 < 30) & ((t.ny % 1440) // 60 == 10)
    grow, other = np.where(half, 3, 1), np.where(s.context["ATR_LEVEL_LOW"], 2.0, 1.0)
    one = m[60]._replace(size=m[60].size * grow, slow=m[60].slow * other)
    context = {"HALF": half, "HOUR": (t.ny % 1440) // 60 == 10, "CALM": s.context["ATR_LEVEL_LOW"], "LATE": t.ny % 1440 > 900}
    got = study.when(t, one, context, 1.5, 60).set_index(["context", "epoch"])
    known, epoch, slot = m[60].known, t.epoch[np.maximum(t.week, 0)], (t.ny % 1440) // 30
    big, calm = np.abs(one.size) > 1.5, np.abs(one.size) < 0.5
    limit = np.sort(np.abs(one.slow[known & np.isfinite(one.slow)]))[-big.sum()]
    wide = np.abs(one.slow) >= limit
    for k, on in context.items():
        for e, name in enumerate(study.EPOCHS):
            here = known & (epoch == e)
            line, q = got.loc[(k, name)], here & on
            by = lambda v: np.mean([v[here & (slot == h)].mean() for h in slot[q]])  # noqa: E731
            want = dict(starts=q.sum(), share_of_time=100 * q.sum() / here.sum(), share_of_big=100 * (big & q).sum() / (big & here).sum(), share_of_quiet=100 * (calm & q).sum() / (calm & here).sum(), chance=100 * big[q].mean(),
                        lift=big[q].mean() / big[here].mean(), lift_same_clock=big[q].mean() / by(big), lift_slow=wide[q].mean() / wide[here].mean(), lift_slow_same_clock=wide[q].mean() / by(wide))
            for column, v in want.items():
                assert line[column] == pytest.approx(v, rel=0.02, abs=1e-6), (k, name, column)
            for column in ("lift", "lift_slow", "lift_slow_same_clock"):
                low, high = line[f"{column}_95"]
                assert low <= line[column] * 1.001 and high >= line[column] * 0.999, (k, name, column)
    assert got.loc["HALF"].lift_same_clock.round(3).eq(1).all() and (got.loc["HOUR"].lift_same_clock.round(3) == 1).all()


def test_a_state_holds_only_when_all_four_epochs_do():
    def table(**k):
        return pd.DataFrame([dict(context=name, lift_95=v) for name, four in k.items() for v in four])
    over, under, none = [1.1, 1.5], [0.5, 0.9], [0.9, 1.2]
    got = study.holds(table(OVER=[over] * 4, UNDER=[under] * 4, THREE=[over, over, over, none], THREE_UNDER=[under, under, none, under], EMPTY=[over, over, [None, None], over]), "lift").to_dict()
    assert got == dict(OVER=1, UNDER=-1, THREE=0, THREE_UNDER=0, EMPTY=0)


def test_a_time_of_day_is_not_asked_to_beat_itself(small):
    t, m, s = small[2]
    hour, calm = (t.ny % 1440) // 60 == 10, np.asarray(s.context["MONDAY"])
    one = m[60]._replace(size=m[60].size * np.where(hour, 3, 1), slow=m[60].slow * np.where(hour, 3, 1))
    got = study.when(t, one, {"HOUR_10": hour, "TEN": hour, "MONDAY": calm}, 1.5, 60).groupby("context")["holds"].first()
    assert got.to_dict() == {"HOUR_10": 1, "TEN": 0, "MONDAY": 0} and set(study.CLOCK) == {k for k in s.time if not k.startswith("RELEASE")}


def test_hours_and_best_times_by_hand(large):
    t, m, s, _ = large
    known, size, epoch, hour = m[60].known, m[60].size, t.epoch[np.maximum(t.week, 0)], (t.ny % 1440) // 60
    table = study.hours(t, m[60], 2.0, 60).set_index(["epoch", "hour"])
    for e, name in enumerate(study.EPOCHS):
        for h in (3, 10, 19):
            q, line = known & (epoch == e) & (hour == h), table.loc[(name, h)]
            big = np.abs(size[q]) > 2
            assert line.starts == q.sum() and line.big == big.sum() and line.chance == pytest.approx(100 * big.mean())
    table, c = study.best_times(t, m[60], 60, s), study.case(t, m[60], 60, 2.0)
    assert len(table) > 50 and table.lowest.is_monotonic_decreasing and not set(table.context) & set(state.DAYS) and table[(table.time == "ANY") & (table.context == "ANY")].lowest_lift.iloc[0] == pytest.approx(1)
    for _, line in table.iloc[:: len(table) // 25].iterrows():
        on = known & (True if line.time == "ANY" else s.time[line.time]) & (True if line.context == "ANY" else s.context[line.context])
        lifts = []
        for e, name in enumerate(study.EPOCHS):
            q = on & (epoch == e)
            chance, usual = (np.abs(size[q]) > 2).mean(), (np.abs(size[known & (epoch == e)]) > 2).mean()
            lifts.append(chance / usual)
            assert line[f"chance {name}"] == pytest.approx(100 * chance) and line[f"lift {name}"] == pytest.approx(chance / usual) and line[f"moves {name}"] == len(set(c.move[on[c.row] & (c.epoch == e)])) >= 25
        assert line.lowest_lift == pytest.approx(min(lifts)) and line.share_of_time == pytest.approx(100 * on[known].mean()) and line.share_of_big == pytest.approx(100 * on[c.row].mean())


def test_the_anatomy_by_hand(large):
    t, m, s, seen = large
    close, epoch = t.bars.close.to_numpy(), t.epoch[np.maximum(t.week, 0)]
    for w in study.WINDOWS:
        got = study.anatomy(t, m[w], w, seen, close)
        assert list(got) == [f"{w} min over {x} ATR {e}" for x in (2, 3) for e in study.EPOCHS]
        for x in (2, 3):
            for e, name in enumerate(study.EPOCHS):
                here = np.flatnonzero(m[w].known & (epoch == e))
                row = [i for i in here if abs(m[w].size[i]) > x]
                went = np.array([close[i + w // 5] - close[i] for i in row])
                moves = {}
                for way in (1, -1):
                    at = t.clock[[i for i, g in zip(row, went) if g * way > 0]]
                    moves[way] = 1 + sum(b - a > w * study.MINUTE for a, b in zip(at, at[1:]))
                other = np.array([seen[i + w // 5] - seen[i] for i in row])
                ok = np.isfinite(other) & (other != 0)
                line = got[f"{w} min over {x} ATR {name}"]
                assert line["starts"] == len(here) and line["big"] == len(row) and line["separate_up"] == moves[1] and line["separate_down"] == moves[-1] and line["separate_moves"] == moves[1] + moves[-1]
                assert line["chance"] == pytest.approx(100 * len(row) / len(here), abs=0.006) and line["a_week"] == pytest.approx((moves[1] + moves[-1]) / (t.epoch == e).sum(), abs=0.006) and line["up"] == pytest.approx(100 * (went > 0).mean(), abs=0.06)
                assert line["middle_usd"] == pytest.approx(np.median(np.abs(went)), abs=0.006) and line["middle_percent"] == pytest.approx(100 * np.median(np.abs(went) / close[row]), abs=0.0006)
                assert line["note_went_the_same_way"] == pytest.approx(100 * (np.sign(other) == np.sign(went))[ok].mean(), abs=0.06)
                assert line["done_after"] == pytest.approx({f"{k} min": 100 * np.median([(close[i + k // 5] - close[i]) / g for i, g in zip(row, went)]) for k in (5, 15, 30)}, abs=0.06)


# The run


def test_every_combination_of_the_plan_is_tried(small):
    s = small[2][2]
    sides, times, states, code = study.codes(s)
    a, b, k = len(times) - 23, len(states), len(sides)  # the hours come last, and only with the side alone
    one, two = code[code[:, 1] < 0], code[code[:, 1] >= 0]
    assert a == 1 + 6 + 5 and set(times[a:]) == set(study.HOURS) and not set(states) & {*state.DAYS, *study.NOT_IN_COMBINATIONS} and len(one) == k * (a * b - 1) + 23 and (one[one[:, 3] >= a][:, 0] == sides.index("UP")).all() and two[:, 3].max() == a - 1
    assert len(two) == (k - 1) * (k - 2) // 2 * 2 * (a + 4) and set(two[:, 2]) == {1, -1} and not ((two[:, 3] > 0) & (two[:, 4] > 0)).any()
    assert {states[i] for i in set(two[:, 4])} == {"ANY", "VOLZ_HIGH", "EMA_CLUSTER_LOW", "BB_WIDTH_LOW", "LEVELS_2_OR_MORE"} and sides.index("UP") not in set(two[:, :2].ravel())
    i, j = sides.index("NOTE_15M"), sides.index("GOLD_1H")
    i, j = min(i, j), max(i, j)
    assert study.told((i, j, -1, 2, 0), *(sides, times, states)) == f"{sides[i]} AGAINST {sides[j]} & {times[2]}" and study.told((i, j, 1, 0, 3), sides, times, states) == f"{sides[i]} WITH {sides[j]} & {states[3]}" and study.told((i, -1, 1, 0, 3), sides, times, states) == f"{sides[i]} & {states[3]}"


@pytest.fixture(scope="module")
def whole_study(large):
    t, m, s, _ = large
    few = {k: s.sides[k] for k in ("NOTE_5M", "NOTE_15M", "GOLD_1H", "RSI_H1", "WICK_H1", "UP")}
    less = s._replace(sides=few, fields=s.fields[["ret12", "note_1h", "rsi_h1", "gold_15m"]], time={k: s.time[k] for k in ("LONDON", "NEW_YORK_MORNING")})
    old, study.LEAST = study.LEAST, 5
    t = t._replace(least_weeks=4)
    yield t, m, less, study.study(t, less, m, draws=300, few=60)
    study.LEAST = old


def test_every_line_of_the_tables_by_hand(whole_study):
    t, m, s, (found, tables, cases, listed) = whole_study
    for family, table in tables.items():
        assert found[family]["tries"] == 2 * len(table) and found[family]["stable"] == (table.score > max(found[family]["ceiling"], 0)).sum() == table.STABLE.sum() and found[family]["over_luck_in_all_epochs"] == (table.score > 0).sum()
        for _, line in table.iloc[:: max(len(table) // 12, 1)].iterrows():
            c = cases[line.window, line.limit]
            if family == "FIELDS":
                calls, there = (v[0] for v in study.field_calls(c, s.fields[[line["name"]]]))
            else:
                calls = (s.sides[line["of"]] if family == "SIGNS" else study.call_of(s, listed, line) * np.int8(line.way))[c.row].astype(float)
                there = calls != 0
            points, scores = [], []
            for e, name in enumerate(study.EPOCHS):
                here = (c.epoch == e) & there
                got = line.way * calls[here] * (c.side[here] - c.side[c.epoch == e].mean())
                by = pd.Series(got - got.mean()).groupby(c.week[here]).sum()
                points.append(50 * got.mean())
                scores.append(got.mean() / (np.sqrt((by**2).sum() * len(by) / (len(by) - 1)) / here.sum()))
                assert (family == "FIELDS" or line[f"right {name}"] == pytest.approx(50 + 50 * np.mean(line.way * calls[here] * c.side[here]))) and line[f"points {name}"] == pytest.approx(points[-1]) and line[f"moves {name}"] == len(set(c.move[here]))
            assert line.score == pytest.approx(min(scores), rel=1e-4) and line.lowest_points == pytest.approx(min(points))
    assert set(tables["SIGNS"].limit) == {2.0, 3.0} and set(tables["SIGNS"].window) == {60, 120} == set(tables["COMBINATIONS"].window) and study.table_of_tries(tables)["SIGNS"] == pytest.approx(np.mean([line.way * line[f"points {e}"] for _, line in tables["SIGNS"].iterrows() for e in study.EPOCHS]), abs=0.001)


def test_the_ceiling_of_a_family_is_over_every_window_and_size(whole_study):
    t, m, s, (found, tables, cases, listed) = whole_study
    on, weeks, groups = study.epochs_of(t), len(t.epoch), []
    for c in cases.values():
        calls = np.stack([s.sides[k][c.row] for k in s.sides]).astype(float)
        sums = study.plain_sums(c, calls, weeks)
        many = np.array([[len(set(c.move[(h != 0) & (c.epoch == e)])) for e in range(4)] for h in calls])
        use = study.enough(sums, many, on, 4)
        groups.append((study.Sums(*(v[use] for v in sums)), *study.totals(c, weeks)))
    alone = [study.luck([g], on, 300, 202)[0] for g in groups]
    assert found["SIGNS"]["ceiling"] == pytest.approx(np.percentile(np.max(alone, 0), 98.3), abs=1e-4) and np.argmax(alone, 0).max() == 3
    mean = np.array([np.diff(v["by_luck"])[0] for k, v in found["UNSEEN"].items() if k != "MEAN"])
    assert np.diff(found["UNSEEN"]["MEAN"]["by_luck"])[0] < 0.75 * mean.mean()  # the mean of four epochs moves less than one


def test_the_best_are_chosen_without_the_epoch_they_are_tried_on():
    on, s = [np.arange(120) // 30 == e for e in range(4)], tries(8, 200)
    got = study.unseen([s], on)
    p, z = (np.stack([study.score(*s, e)[i][:, 0] for e in on]) for i in (0, 1))
    for e, name in enumerate(study.EPOCHS):
        others = [k for k in range(4) if k != e]
        every = sorted([(z[others, i].min(), p[e, i]) for i in range(200)] + [((-z[others, i]).min(), -p[e, i]) for i in range(200)], reverse=True)
        assert got[name][0] == pytest.approx(np.mean([v for _, v in every[:20]]), abs=1e-4)


def test_every_line_of_the_field_table_by_hand(large):
    t, m, s, _ = large
    less, epoch = s._replace(fields=s.fields[["ret12", "volz_tod", "note_1h"]]), t.epoch[np.maximum(t.week, 0)]
    cases = {(60, 2.0): study.case(t, m[60], 60, 2.0), (120, 3.0): study.case(t, m[120], 120, 3.0)}
    table = study.field_table(t, less, m, cases).set_index(["window", "limit", "epoch", "field"])
    assert len(table) == 2 * 4 * 3
    for (w, x, name, k), line in table.iterrows():
        v, e = s.fields[k].to_numpy(float), list(study.EPOCHS).index(name)
        here = m[w].known & (epoch == e) & np.isfinite(v)
        big, up = here & (np.abs(m[w].size) > x), m[w].size > 0
        higher = lambda a, b: np.mean([(a > y).mean() + 0.5 * (a == y).mean() for y in b])  # noqa: E731
        assert line.middle_big == pytest.approx(np.median(v[big])) and line.middle_rest == pytest.approx(np.median(v[here & ~big]))
        calm = here & (np.abs(m[w].size) < 0.5)
        assert line.middle_quiet == pytest.approx(np.median(v[calm])) and line.tells_from_quiet == pytest.approx(higher(v[big], v[calm]))
        assert line.tells_when == pytest.approx(higher(v[big], v[here & ~big])) and line.tells_way == pytest.approx(higher(v[big & up], v[big & ~up]))


class Small:
    """Stands in for the trees: says what it was taught with, and answers by one field."""
    taught = []

    def __init__(self, **k):
        pass

    def fit(self, x, y):
        Small.taught.append((x, np.asarray(y)))
        self.way = len(Small.taught) % 2 == 0  # WHEN is taught first, then WAY
        return self

    def predict_proba(self, x):
        v = np.nan_to_num(x["gold_15m"].to_numpy(float)) if self.way else np.nan_to_num(x["range_1h"].to_numpy(float))
        p = 1 / (1 + np.exp(-v))
        return np.stack([1 - p, p], 1)


def test_all_together_learns_on_other_epochs_and_counts_right(large, monkeypatch):
    import lightgbm
    monkeypatch.setattr(lightgbm, "LGBMClassifier", Small)
    Small.taught = []
    t, m, s, _ = large
    got, epoch, size = study.together(t, s.fields, state.turned(s.fields), m, 60), t.epoch[np.maximum(t.week, 0)], m[60].size
    known, slot = np.flatnonzero(m[60].known), (t.ny % 1440) // 30
    plan_ = [(how, e, learn) for e in range(4) for how, learn in (("OTHER_THREE", [k for k in range(4) if k != e]), ("ONLY_BEFORE", list(range(e)))) if learn]
    assert list(got)[:-5] == [f"{how} {study.EPOCHS[e]}" for how, e, _ in plan_] and len(Small.taught) == 12
    assert got[f"ONLY_BEFORE {study.EPOCHS[3]}"] == got[f"OTHER_THREE {study.EPOCHS[3]}"] and plan_.pop() == ("ONLY_BEFORE", 3, [0, 1, 2])  # the same trees
    every = dict(OTHER_THREE=[], ONLY_BEFORE=[])
    for n, (how, e, learn) in enumerate(plan_):
        (x, y), (x2, y2) = Small.taught[2 * n : 2 * n + 2]
        assert np.isin(epoch[x.index], learn).all() and set(epoch[x.index]) == set(learn) and np.array_equal(y, np.abs(size[x.index]) > 2)
        half = len(x2) // 2
        row = x2.index[:half]
        assert np.array_equal(row, x2.index[half:]) and np.isin(epoch[row], learn).all() and len(row) == (np.isin(epoch[known], learn) & (np.abs(size[known]) > 2)).sum() and np.array_equal(y2[:half], size[row] > 0) and np.array_equal(y2[half:], size[row] < 0)
        np.testing.assert_allclose(x2.gold_15m.to_numpy()[half:], -x2.gold_15m.to_numpy()[:half])
        b = known[epoch[known] == e]
        q = b[np.abs(size[b]) > 2]
        line, call = got[f"{how} {study.EPOCHS[e]}"], np.sign(np.nan_to_num(s.fields.gold_15m.to_numpy(float)))
        points = 50 * call[q] * (np.sign(size[q]) - np.sign(size[q]).mean())
        assert line["way_right"] == pytest.approx(50 + 50 * (call[q] * np.sign(size[q])).mean(), abs=0.006) and line["way_points"] == pytest.approx(points.mean(), abs=0.006) and line["way_points_95"][0] < points.mean() < line["way_points_95"][1]
        lean = np.abs(np.tanh(np.nan_to_num(s.fields.gold_15m.to_numpy(float))[q] / 2))
        sure = lean >= np.quantile(lean, 0.8)
        assert line["way_points_surest_fifth"] == pytest.approx(points[sure].mean(), abs=0.3)
        v = s.fields.range_1h.to_numpy(float)[b]
        top = b[v >= np.quantile(v, 0.95)]
        assert line["usual_chance"] == pytest.approx(100 * len(q) / len(b), abs=0.006) and line["chance_in_most_likely_5_percent"] == pytest.approx(100 * (np.abs(size[top]) > 2).mean(), abs=0.15) and line["share_of_big_in_them"] == pytest.approx(100 * (np.abs(size[top]) > 2).sum() / len(q), abs=0.15)
        side = call[top] * size[top]
        assert line["in_most_likely_5_percent"]["big_right"] == pytest.approx(100 * (side > 2).mean(), abs=0.15) and line["in_most_likely_5_percent"]["big_wrong"] == pytest.approx(100 * (side < -2).mean(), abs=0.15)
        r = lambda a, c: np.mean([(a > z).mean() + 0.5 * (a == z).mean() for z in c])  # noqa: E731
        big = np.abs(size[b]) > 2
        assert line["when_auc"] == pytest.approx(r(v[big], v[~big]), abs=2e-4)
        a = x.index
        chance = np.array([(np.abs(size[a][slot[a] == h]) > 2).mean() if (slot[a] == h).any() else 0 for h in range(48)])[slot[b]]
        assert line["when_auc_of_clock_alone"] == pytest.approx(r(chance[big], chance[~big]), abs=1e-4)
        every[how].append((points, t.week[q]))
    every["ONLY_BEFORE"].append(every["OTHER_THREE"][-1])
    for how, v in every.items():
        assert got[f"{how} ALL way_points"]["points"] == pytest.approx(np.concatenate([p for p, _ in v]).mean(), abs=0.006)
    p, week = (np.concatenate(v) for v in zip(*every["ONLY_BEFORE"]))
    by = pd.DataFrame(dict(w=week, left=p - p.mean())).groupby("w").left.sum()
    wide = np.sqrt((by**2).sum()) / len(p)  # one week is one observation
    low, high = got["ONLY_BEFORE ALL way_points"]["points_97_5"]
    assert high - low == pytest.approx(2 * 2.241 * wide, rel=0.12) and "points_95" not in got["OTHER_THREE ALL way_points"]
    assert got["FOUND_A_WAY"] == (min(p.mean() for p, _ in every["OTHER_THREE"]) > 0 and low > 0)


def test_the_files_say_what_the_functions_say(large, whole_study, monkeypatch, tmp_path):
    t, m, _, seen = large
    _, _, s, (found, tables, cases, listed) = whole_study
    monkeypatch.setattr(lead, "note_seen", lambda *a: seen)
    monkeypatch.setattr(study, "together", lambda *a: {})
    study.tell(t, m, s, found, tables, cases, listed, tmp_path, 0.0)
    told = json.loads((tmp_path / "RESULT.json").read_text())
    for w in study.WINDOWS:
        for x in (2.0, 3.0):
            want = study.when(t, m[w], s.time | s.context, x, w)
            got = pd.read_csv(tmp_path / f"WHEN_{w}_{x:g}.csv")
            np.testing.assert_allclose(got.chance, want.chance)
            for column in ("lift", "lift_same_clock", "lift_slow", "lift_slow_same_clock"):
                assert got.groupby("context", sort=False)[f"{column}_in_all"].first().to_dict() == study.holds(want, column).to_dict(), column
            c = cases[w, x]
            assert told["signs"][f"NOTE_5M | {w} | {x:g}"]["ALL"]["starts"] == (s.sides["NOTE_5M"][c.row] != 0).sum()
        assert told["signs_on_all_starts"][f"NOTE_5M | {w}"]["ALL"]["big_right"] == pytest.approx(100 * (m[w].size * s.sides["NOTE_5M"] > 2)[m[w].known & (s.sides["NOTE_5M"] != 0)].mean(), abs=0.006)
    line = tables["COMBINATIONS"].iloc[0]
    key = f"{line['name']} | {line.window}"
    for e in study.EPOCHS:
        assert told["combinations"][key][e]["points"] == pytest.approx(line[f"points {e}"], abs=0.006) and told["combinations"][key][e]["right"] == pytest.approx(line[f"right {e}"], abs=0.006)
    assert {p.name for p in tmp_path.iterdir()} == {"RESULT.json", "FIELDS.csv", "FIELDS.parquet", "SIGNS.parquet", "COMBINATIONS.parquet", *(f"{k}_{w}_{x}.csv" for k in ("WHEN", "HOURS") for w in (60, 120) for x in (2, 3)), *(f"{k}_{w}.csv" for k in ("BEST_TIMES", "WAY_IN_BEST") for w in (60, 120))}


def test_a_coin_bar_begins_where_the_last_one_ended():
    bars, _ = market(stop="2011-12-01")
    got = study.coin_bars(bars, 3)
    gap, old = np.log(got.open.to_numpy()[1:] / got.close.to_numpy()[:-1]), np.log(bars.open.to_numpy()[1:] / bars.close.to_numpy()[:-1])
    np.testing.assert_allclose(np.abs(gap), np.abs(old), atol=1e-12)
    assert got.close[0] == pytest.approx(bars.close[0]) or got.close[0] == pytest.approx(bars.open[0] ** 2 / bars.close[0])


def test_the_fifths_are_cut_on_the_bars_a_window_can_start_from(monkeypatch):
    bars, note = market(stop="2012-02-15")
    asked = {}
    monkeypatch.setattr(state, "read", lambda t, usable, *a: asked.update(usable=usable))
    t, m, _ = study.prepare(bars, pd.Timestamp("2011-12-01", tz="UTC"))
    assert np.array_equal(asked["usable"], m[60].known) and not asked["usable"][t.bars.time < pd.Timestamp("2011-12-01", tz="UTC") - pd.Timedelta("7D")].any() and list(m) == [60, 120]


def test_all_epochs_together_weigh_every_start_the_same(small):
    t, rng = small[2][0], np.random.default_rng(6)
    week = np.repeat(np.arange(len(t.epoch)), np.where(t.epoch == 0, 90, 10))
    side, call = np.where(rng.random(len(week)) < 0.3 + 0.1 * t.epoch[week], 1.0, -1.0), np.where(rng.random(len(week)) < 0.6, 1.0, -1.0)
    call = np.where(t.epoch[week] == 0, side, call)  # always right in the first epoch, which has most starts
    base = np.array([side[t.epoch[week] == e].mean() for e in range(4)])[t.epoch[week]]
    assert study.right(t, week, side, call)[4]["points"] == pytest.approx(50 * np.mean(call * (side - base)), abs=0.006)


def test_no_window_starts_between_17_and_18():
    """Before 2016 the real tape has some bars there. The invented one has none, so they are put in."""
    bars, _ = market(stop="2012-02-01")
    day = pd.Timestamp("2012-01-18 17:00", tz="America/New_York").tz_convert("UTC")
    at = int(np.searchsorted(bars.time, day))
    more = pd.concat([bars.iloc[[at - 1]]] * 12, ignore_index=True).assign(time=pd.date_range(day, periods=12, freq="5min"))
    t = lead.tape(pd.concat([bars.iloc[:at], more, bars.iloc[at:]], ignore_index=True), pd.Timestamp("2011-12-01", tz="UTC"))
    known = study.moves(t, 60).known
    assert not known[at : at + 12].any() and known[at + 12] and t.into[at + 12] == 65
