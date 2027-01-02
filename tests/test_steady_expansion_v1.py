"""The steady ruler and all that is measured with it are known at T, releases move a chance only by what the years before missed, and the models find what is there. Invented markets only."""

import json
import sys
from types import SimpleNamespace

import lightgbm
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

from gx1.audit import expansion_tcn_v1 as net, long_history_networks_v1 as networks
from gx1.data import outside
from gx1.features import new_york, unrest_v1 as unrest
from gx1.gbdt import data
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, steady_expansion as steady

UTC, FIVE, CPU, OHLC = dict(tz="UTC"), pd.Timedelta("5min"), torch.device("cpu"), ["open", "high", "low", "close"]
FIELDS = [*unrest.GROUPS["CLOCK"], *unrest.GROUPS["CALENDAR"], *unrest.GROUPS["VOLATILITY"]]
EVENTS = list(outside.EVENTS)


def utc(t):
    return pd.Timestamp(t, **UTC)


def tape(first, last, seed):
    """M5 bars when gold is open in New York, with calm and wild weeks and hours, and a bar missing now and then."""
    rng, time = np.random.default_rng(seed), pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left")
    ny = time.tz_convert(label.ZONE)
    time = time[~((ny.dayofweek == 5) | ((ny.dayofweek == 4) & (ny.hour >= 17)) | ((ny.dayofweek == 6) & (ny.hour < 18)) | (ny.hour == 17)) & (rng.random(len(time)) >= 0.002)]
    n, week = len(time), (time - time[0]).days // 7
    wild = np.exp(rng.normal(0, 0.6, week[-1] + 1))[week] * np.repeat(np.exp(rng.normal(0, 0.5, n // 40 + 1)), 40)[:n]
    close = 1500 * np.exp(np.cumsum(rng.normal(0, 3e-4, n) * wild))
    start = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(time=time, open=start, high=np.maximum(start, close) * np.exp(rng.exponential(1e-4, n) * wild), low=np.minimum(start, close) * np.exp(-rng.exponential(1e-4, n) * wild), close=close, volume=1.0))


def planned():
    """Releases at 08:30 in New York, Fed decisions at 14:00 and one at 14:15, two kinds at once, a report that was called off while two windows counted on it, and one that was told of after the two had begun."""
    def line(kind, due, known="1990-01-01", gone="2026-07-01", came=True):
        return dict(release_utc=pd.Timestamp(due, tz=label.ZONE).tz_convert("UTC"), event=kind, known_from=utc(known), seen_to=utc(gone), came=came)

    days = dict(cpi=("09-15", "10-19", "11-16", "12-16", "01-19", "02-17"), ppi=("09-14", "10-18", "11-16", "12-15", "01-19", "02-16"), nfp=("10-07", "11-04", "12-02", "01-06", "02-03"), gdp=("09-29", "10-27", "11-22", "12-22", "01-27"), retail=("10-14", "11-15", "01-12"))
    rows = [line(kind, f"{2011 + (d < '06')}-{d} 08:30") for kind, all_ in days.items() for d in all_]
    rows += [line("fomc", t) for t in ("2011-09-21 14:15", "2011-11-02 12:30", "2011-12-13 14:15", "2012-01-25 12:30")]
    rows += [line("retail", "2011-12-13 08:30", gone="2011-12-13 13:10", came=False), line("retail", "2012-02-14 08:30", known="2012-02-14 13:10")]
    return pd.DataFrame(rows).sort_values("release_utc", ignore_index=True)


PLANS = planned()


def seen(bars, vix):
    """What `steady.ready` makes of some bars, with the releases and the VIX of this file."""
    atr = data.atr(bars)
    wide = steady.ruler(atr)
    rows = label.rows(bars, wide)
    return SimpleNamespace(bars=bars, atr=atr, wide=wide, rows=rows, x=steady.fields(bars, atr, rows, plans=PLANS, vix=vix), vix=vix)


@pytest.fixture(scope="module", autouse=True)
def threads():
    torch.set_num_threads(2)


@pytest.fixture(scope="module")
def world():
    """Half a year of gold."""
    day = pd.bdate_range("2011-05-02", "2012-02-24")
    vix = pd.Series(15 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.05, len(day)))), (day + pd.Timedelta("17h")).tz_localize(label.ZONE).tz_convert("UTC"))
    return seen(tape("2011-08-08", "2012-02-25", 1), vix)


# The ruler and the fields


def test_the_ruler_is_the_slow_mean_of_the_atr_of_the_last_twenty_days(world):
    atr = world.atr.tolist()
    for i in (0, 2760, 2950, 5400, 5519, 5520, 5533, 9001, 20000, len(atr) - 1):
        known = [v for v in atr[max(0, i - 5519) : i + 1] if v == v]
        want = sum(known) / len(known) if len(known) >= 2760 else np.nan
        np.testing.assert_allclose(world.wide[i], want, rtol=1e-9)
    first = int(np.flatnonzero(np.isfinite(world.wide))[0])
    assert np.isfinite(atr[: first + 1]).sum() == 2760 and world.rows["at"][0] - 1 - first < 6  # the first start of all is the first one with a ruler
    still = pd.Series(world.wide[first:]).pct_change().abs().max(), pd.Series(world.atr[first:]).pct_change().abs().max()
    assert still[0] < 0.01 < still[1]


def test_outcomes_are_measured_with_the_ruler_known_at_t(world):
    """Counted here bar by bar with the clock. The H1 ATR of now would have given other answers."""
    b, other = world.bars, label.rows(world.bars, world.atr).set_index("at")
    for i in range(7, len(world.rows), 211):
        r = world.rows.loc[i]
        unit = world.wide[b.time.searchsorted(r.time) - 1]
        window = b[(b.time >= r.time) & (b.time < r.end)]
        p0 = window.open.iloc[0]
        up, down = (window.high.max() - p0) / unit, (p0 - window.low.min()) / unit
        np.testing.assert_allclose(r[["size", "dominant", "opposite"]].to_numpy(float), [up + down, max(up, down), min(up, down)], rtol=1e-9)
        assert r.clean == (max(up, down) >= 1.5 and min(up, down) < 0.5) and r.end - r.time == pd.Timedelta("60min" if r.time.minute % 30 == 0 else "55min")
    assert 0.02 < world.rows.clean.mean() < 0.3 and (world.rows.clean.to_numpy() != other.clean[world.rows["at"]].to_numpy()).mean() > 0.01


def test_fields_are_those_of_unrest_turned_into_the_ruler(world, monkeypatch):
    def nobody(*a, **k):
        raise AssertionError("another market was read")
    for name in ("notes", "five_minute", "yen", "euro"):
        monkeypatch.setattr(outside, name, nobody)
    monkeypatch.setattr(unrest, "outside_prices", nobody)
    rng, t = np.random.default_rng(4), pd.DatetimeIndex(world.bars.time) + FIVE
    others = {m: pd.Series(rng.normal(0, 1e-4, len(t)).cumsum(), t) for m in unrest.MARKETS}
    whole = unrest.fields(world.bars, world.atr, world.rows, PLANS, others, world.vix)  # the fields as they were, with four markets in them
    x = steady.fields(world.bars, world.atr, world.rows, plans=PLANS, vix=world.vix)
    assert list(x) == FIELDS == trees.names(steady.SETS["TREES"]) and len(FIELDS) == 39 and (x.dtypes == "float32").all() and whole.filter(regex="^(note|silver|yen|euro)").notna().any().all()
    turned = ["r5", "r15", "r30", "r60", "r120", "r240", "slot_reach"]
    assert list(steady.IN_ATR) == turned
    pd.testing.assert_frame_equal(x.drop(columns=turned), whole[[n for n in FIELDS if n not in turned]], check_exact=True)
    last, close, minute = world.rows["at"].to_numpy() - 1, world.bars.close.to_numpy(), new_york.minute(world.rows.time)
    for i in (0, 40, 1500, 3333, 6000, len(x) - 1):
        bars, ruler = world.bars[: last[i] + 1], world.wide[last[i]]
        for n in (5, 15, 30, 60, 120, 240):
            assert x[f"r{n}"][i] == pytest.approx((bars.high[-n // 5 :].max() - bars.low[-n // 5 :].min()) / ruler, rel=1e-5)
        assert x.h1_vs_20d[i] == pytest.approx(np.log(world.atr[last[i]] / ruler), abs=1e-5)
        old = world.rows[(world.rows.end <= world.rows.time[i]) & (minute == minute[i])]
        assert x.slot_reach[i] == pytest.approx(old.reach[-20:].mean() * close[last[i]] / ruler, rel=1e-5) if len(old) >= 10 else np.isnan(x.slot_reach[i])
        assert x.slot_clean[i] == pytest.approx(old.clean[-60:].mean(), abs=1e-6) if len(old) >= 30 else np.isnan(x.slot_clean[i])  # how often it was clean in the ruler, not in the H1 ATR
    assert x.slot_clean.iloc[-1] == x.slot_clean.iloc[-1] and (x.r60 / whole.r60 - 1).abs().max() > 0.3


def test_ready_hands_everything_on_and_reads_no_other_market(world, monkeypatch):
    asked = []

    def nobody(*a, **k):
        raise AssertionError("another market was read")
    for name in ("notes", "five_minute", "yen", "euro"):
        monkeypatch.setattr(outside, name, nobody)
    monkeypatch.setattr(steady.data, "load", lambda end, since: asked.append((end, since)) or world.bars)
    monkeypatch.setattr(outside, "plans", lambda: PLANS)
    monkeypatch.setattr(outside, "daily", lambda name: asked.append(name) or world.vix)
    got = steady.ready("2015-01-01")
    assert asked == [("2015-01-01", "2009-06-01"), "VIXCLS"] and got.bars is world.bars and got.hours is None
    np.testing.assert_array_equal(got.atr, world.wide)  # the coin and the network are given the ruler too
    pd.testing.assert_frame_equal(got.rows, world.rows)
    pd.testing.assert_frame_equal(got.x, world.x)


def test_another_market_from_t_on_changes_nothing_that_a_forecast_for_t_is_made_of(world):
    """Every price from T on is another, and so is every VIX after T."""
    was, rng = steady.shared(world.rows, world.x), np.random.default_rng(6)
    kind = steady.kinds(world.rows, world.x)
    eyes = net.Market(world.bars, world.wide, world.rows, steady.NO_MARKETS, CPU)
    for k in (0, 1201, 4444, int(np.flatnonzero(kind[:, 0])[-4]), len(world.rows) - 30):
        at, t = int(world.rows["at"][k]), world.rows.time[k]
        bars = world.bars.copy()
        bars.loc[at:, OHLC] = bars.loc[at:, OHLC].to_numpy() * np.exp(rng.normal(0, 0.03, len(bars) - at))[:, None]
        new = seen(bars, world.vix.where(world.vix.index <= t, world.vix * 3))
        now = steady.shared(new.rows, new.x)
        np.testing.assert_array_equal(new.wide[:at], world.wide[:at])
        pd.testing.assert_frame_equal(new.x[: k + 1], world.x[: k + 1], check_exact=True)
        pd.testing.assert_frame_equal(new.rows[["at", "bars", "time", "end"]], world.rows[["at", "bars", "time", "end"]])
        for name in ("x", "cell", "due", "ruled"):
            np.testing.assert_array_equal(np.asarray(now[name])[: k + 1], np.asarray(was[name])[: k + 1], err_msg=name)
        np.testing.assert_array_equal(steady.kinds(new.rows, new.x), kind)  # the plans are the same, whatever the price does
        later = net.Market(new.bars, new.wide, new.rows, steady.NO_MARKETS, CPU)
        pick, up = torch.tensor([max(k - 1, 0), k]), torch.ones(2)
        assert torch.equal(eyes.steps(pick, up).nan_to_num(-9), later.steps(pick, up).nan_to_num(-9))
        assert (new.x[k + 1 :][["r5", "r240", "h1_vs_20d"]].to_numpy() != world.x[k + 1 :][["r5", "r240", "h1_vs_20d"]].to_numpy()).mean() > 0.5 and (new.rows["size"][k:] != world.rows["size"][k:]).mean() > 0.9  # it is seen afterwards


# Releases


def test_kinds_are_those_of_a_slow_count(world):
    """What stood in the plans at T, compared as times. AT comes with T, AFTER came five minutes before it, BEFORE comes before the window ends."""
    rows, got, many = world.rows, steady.kinds(world.rows, world.x), {}
    assert got.shape == (len(rows), 3 + 3 * 6) and set(np.unique(got)) == {0.0, 1.0} and steady.PHASES == ("AT", "AFTER", "BEFORE")
    near = np.zeros(len(rows), bool)
    for due in PLANS.release_utc:
        near |= ((rows.time > due - pd.Timedelta("3h")) & (rows.time < due + pd.Timedelta("3h"))).to_numpy()
    assert near.sum() > 300 and not got[~near].any()
    for i in np.flatnonzero(near):
        t, end, want = rows.time[i], rows.end[i], np.zeros((3, 6))
        for p in PLANS.itertuples():
            stands, k = p.known_from <= t < p.seen_to, EVENTS.index(p.event)
            want[0, k] += p.release_utc == t and stands
            want[1, k] += p.came and p.release_utc + FIVE == t
            want[2, k] += stands and t < p.release_utc < end
        assert got[i].tolist() == [*want.any(1).astype(float), *want.ravel()], t
        for p, k in zip(*np.nonzero(want)):
            many[steady.PHASES[p], rows.bars[i]] = many.get((steady.PHASES[p], rows.bars[i]), 0) + 1
    assert min(many[k] for k in (("AT", 12), ("AFTER", 11), ("BEFORE", 12), ("BEFORE", 11))) >= 20 and ("AT", 11) not in many and ("AFTER", 12) not in many
    def of(t):
        return {n for n, v in zip([*steady.PHASES, *(f"{p} {k}" for p in steady.PHASES for k in EVENTS)], got[rows.time.searchsorted(utc(t))]) if v}
    assert of("2011-11-16 13:30") == {"AT", "AT cpi", "AT ppi"} and of("2011-11-16 13:35") == {"AFTER", "AFTER cpi", "AFTER ppi"} and of("2011-11-16 13:05") == {"BEFORE", "BEFORE cpi", "BEFORE ppi"}
    assert of("2011-11-16 12:30") == of("2011-11-16 12:35") == set()  # both windows end as the numbers come
    assert of("2011-12-13 19:00") == of("2011-12-13 19:05") == {"BEFORE", "BEFORE fomc"} and of("2011-12-13 19:30") == set()  # a decision at 14:15
    assert of("2011-12-13 13:05") == {"BEFORE", "BEFORE retail"} and of("2011-12-13 13:30") == set()  # called off at 13:10
    assert of("2012-02-14 13:05") == set() and of("2012-02-14 13:30") == {"AT", "AT retail"} and of("2012-02-14 13:35") == {"AFTER", "AFTER retail"}  # told at 13:10


YEARS = np.repeat(np.arange(2010, 2015), 1500)


def releases(seed=1):
    """1500 starts a year. Half of them have to do with a release in one phase, and a fifth of those with two kinds. The last kind never comes."""
    rng = np.random.default_rng(seed)
    kind = np.zeros((len(YEARS), 21))
    for i in np.flatnonzero(rng.random(len(YEARS)) < 0.5):
        phase = rng.integers(3)
        for k in rng.choice(5, 1 + (rng.random() < 0.2), replace=False):
            kind[i, [phase, column(phase, k)]] = 1
    return kind


def column(phase, k):
    return 3 + 6 * phase + k


def test_a_planted_miss_of_one_kind_is_moved_towards_the_truth():
    """Every chance is 15 percent. At the jobs report half of them come, and five minutes after the prices one in twenty."""
    kind, rng, nfp, cpi = releases(), np.random.default_rng(2), column(0, EVENTS.index("nfp")), column(1, EVENTS.index("cpi"))
    truth = np.select([kind[:, nfp] > 0, kind[:, cpi] > 0], [0.5, 0.02], 0.15)
    clean, chance = (rng.random(len(YEARS)) < truth).astype(float), np.full(len(YEARS), 0.15)
    got = steady.released(chance, clean, YEARS, kind, 2010)
    alone = kind[:, 3:].sum(1) == 1
    def mean(on, year=2014):
        return got[(on > 0) & alone & (YEARS == year)].mean()
    assert 0.38 < mean(kind[:, nfp]) < 0.55 and mean(kind[:, cpi]) < 0.08 and abs(mean(kind[:, column(0, 1)]) - 0.15) < 0.07 and abs(mean(kind[:, column(2, 0)]) - 0.15) < 0.05
    assert mean(kind[:, nfp], 2012) > 0.25 and np.array_equal(got[YEARS <= 2011], chance[YEARS <= 2011])  # one year of misses is something, and the two first years have none
    for y in (2012, 2013, 2014):
        on = (YEARS == y) & (kind[:, 0] > 0)
        assert ((got - clean)[on] ** 2).mean() < ((chance - clean)[on] ** 2).mean() - 0.01


def test_rows_without_a_release_or_a_chance_are_left_alone():
    rng, kind = np.random.default_rng(3), releases()
    chance, clean = np.where(rng.random(len(YEARS)) < 0.1, np.nan, rng.uniform(0, 0.4, len(YEARS))), (rng.random(len(YEARS)) < 0.3).astype(float)
    chance[:4] = chance[-4:] = 0, 1, 0.5, 0.2  # the sure ones too
    kind[-4:-2] = 0
    got, near = steady.released(chance, clean, YEARS, kind, 2010), kind.any(1)
    np.testing.assert_array_equal(got[~near | (YEARS <= 2011)], chance[~near | (YEARS <= 2011)])
    told = np.isfinite(chance)
    assert np.array_equal(np.isfinite(got), told) and (got[told] >= 0).all() and (got[told] <= 1).all() and (got != chance)[near & told & (YEARS > 2011)].all()
    clean[~told] = np.nan  # a start that was never told of is not learned from
    np.testing.assert_array_equal(steady.released(chance, clean, YEARS, kind, 2010), got)
    np.testing.assert_array_equal(steady.released(chance, clean, YEARS, np.zeros_like(kind), 2010), chance)


def test_what_is_moved_was_learned_in_the_test_years_before_and_never_in_the_first():
    """`first` is a year whose chances are not to be trusted. Neither it nor a year before it teaches anything, and the year after it is not moved."""
    rng, kind = np.random.default_rng(4), releases()
    chance = rng.uniform(0.02, 0.4, len(YEARS))
    clean = (rng.random(len(YEARS)) < chance).astype(float)
    for first in (2010, 2011):
        got = steady.released(chance, clean, YEARS, kind, first)
        assert np.array_equal(got != chance, (YEARS > first + 1) & kind.any(1))
        for y in (2010, 2011, 2012, 2013, 2014):
            on = YEARS == y
            other, told = np.where(on, 1 - clean, clean), np.where(on, 1 - chance, chance)
            new = steady.released(told, other, YEARS, kind, first)
            np.testing.assert_array_equal(new[YEARS < y], got[YEARS < y])
            np.testing.assert_array_equal(steady.released(chance, other, YEARS, kind, first)[on], got[on])  # its own answers change nothing in the year itself
            after = (YEARS > y) & kind.any(1)
            assert (new[after] != got[after]).all() if y > first else np.array_equal(new[after], got[after])


def test_moves_are_those_of_a_slow_search():
    """The weights that make the log loss, and half of each weight squared over its spread squared, as small as can be."""
    rng, kind = np.random.default_rng(5), releases()
    chance = rng.uniform(0.02, 0.4, len(YEARS))
    clean = (rng.random(len(YEARS)) < np.where(kind[:, 0] > 0, 0.3, chance)).astype(float)
    got = steady.released(chance, clean, YEARS, kind, 2010)
    spread = np.r_[[1.0] * 3, [0.5] * 18]
    for y in (2012, 2014):
        past, on = (YEARS > 2010) & (YEARS < y) & kind.any(1), (YEARS == y) & kind.any(1)

        def loss(w, offset=logit(chance[past]), z=kind[past], c=clean[past]):
            p = expit(offset + z @ w)
            return -np.log(np.where(c > 0, p, 1 - p)).sum() + ((w / spread) ** 2).sum() / 2, z.T @ (p - c) + w / spread**2
        best = minimize(loss, np.zeros(21), jac=True, method="BFGS", options=dict(gtol=1e-7, maxiter=2000)).x
        np.testing.assert_allclose(got[on], expit(logit(chance[on]) + kind[on] @ best), atol=1e-6)
        assert np.abs(best[[column(p, 5) for p in range(3)]]).max() < 1e-6  # nothing is known of a kind that never came


def test_few_cases_move_little():
    """`n` cases and all of them clean: the move of the phase and the kind together is 1.25 * n * (1 - the chance it ends at)."""
    def move(n, good, chance=0.1):
        kind = np.zeros((n + 1, 21))
        kind[:, [0, column(0, 3)]] = 1
        got = steady.released(np.full(n + 1, chance), np.r_[np.arange(n) < good, False], np.r_[np.full(n, 2011), 2012], kind, 2010)
        return logit(got[-1]) - logit(chance)
    for n in (1, 2, 5, 40):
        assert move(n, n) == pytest.approx(brentq(lambda d, n=n: d - 1.25 * n * (1 - expit(logit(0.1) + d)), 0, 20), abs=1e-6)
        assert move(n, 0) == pytest.approx(brentq(lambda d, n=n: d + 1.25 * n * expit(logit(0.1) + d), -20, 0), abs=1e-6)
    full = logit(0.5) - logit(0.1)  # half of them came
    assert 0 < move(2, 1) < 0.5 * full < move(10, 5) < move(40, 20) < move(4000, 2000) < full < 1.01 * move(4000, 2000)
    assert -0.13 < move(1, 0) < 0 < move(1, 1) < 1.05  # one single release


def test_two_releases_at_once_add_up():
    """In log odds. Two kinds in the same phase share the move of the phase. A release that came and another that is due are two phases."""
    rng, kind = np.random.default_rng(7), releases()
    a, b = column(0, 0), column(0, 4)
    truth = expit(-2 + 1.0 * kind[:, 0] + 1.0 * kind[:, a] - 0.8 * kind[:, b] - 0.7 * kind[:, 1] + 0.9 * kind[:, 2])
    last = np.zeros((7, 21))
    for line, some in zip(last, ([0, a], [0, b], [0, a, b], [0, column(0, 5)], [1, column(1, 2)], [2, column(2, 1)], [1, column(1, 2), 2, column(2, 1)])):
        line[some] = 1
    asked = np.array([0.05, 0.1, 0.3, 0.2, 0.15, 0.5, 0.02])
    chance, clean = np.r_[np.full(len(YEARS), expit(-2)), asked], np.r_[(rng.random(len(YEARS)) < truth), np.zeros(7)]
    got = steady.released(chance, clean, np.r_[YEARS, np.full(7, 2015)], np.r_[kind, last], 2010)[-7:]
    one, two, both, phase, after, before, mixed = logit(got) - logit(asked)
    assert both == pytest.approx(one + two - phase, abs=1e-9) and mixed == pytest.approx(after + before, abs=1e-9)
    assert min(abs(v) for v in (one, both, phase, after, before)) > 0.3 and one > both > two  # and none of them is nothing


# What is learned without a library


def test_fitted_is_the_logistic_regression_of_others():
    rng = np.random.default_rng(8)
    z, offset = np.c_[np.ones(500), rng.normal(size=(500, 3)), rng.random(500) < 0.02].astype(float), rng.normal(-1, 1, 500)
    y = (rng.random(500) < expit(offset + z @ [0.3, 1.0, -0.5, 0.0, 1.0])).astype(float)
    for hold in (1e-3, 2.0, np.array([0.1, 1.0, 4.0, 1e-3, 30.0])):
        def loss(w, hold=hold):
            p = expit(offset + z @ w)
            return -np.log(np.where(y > 0, p, 1 - p)).sum() + (hold * w * w).sum() / 2, z.T @ (p - y) + hold * w
        np.testing.assert_allclose(steady.fitted(z, y, offset, hold), minimize(loss, np.zeros(5), jac=True, method="BFGS", options=dict(gtol=1e-8)).x, atol=1e-5)
    for hold in (1e-3, 1.0, 50.0):
        other = LogisticRegression(C=1 / hold, fit_intercept=False, solver="newton-cholesky", tol=1e-10, max_iter=1000).fit(z, y).coef_[0]
        np.testing.assert_allclose(steady.fitted(z, y, hold=hold), other, atol=1e-5)
    parted = steady.fitted(z[:, :2], (z[:, 1] > 0).astype(float), hold=1e-3)  # one number tells it all, and the answer still has an end
    assert np.isfinite(parted).all() and 10 < parted[1] < 1000


def numbers(n=6000, seed=9):
    """What RULE sees, and a clean move that bends with two of them."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({k: np.exp(rng.normal(0, 0.6, n)) for k in ("r15", "r60", "slot_reach")}).assign(h1_vs_20d=rng.normal(-0.1, 0.4, n))
    odds, log = rng.normal(-2, 0.5, n), np.log(x[["r15", "r60", "slot_reach"]])
    clean = (rng.random(n) < expit(odds + 1.5 * log.r15 - 2.5 * x.h1_vs_20d**2 + 0.5)).astype(float)
    x.loc[rng.random(n) < 0.1, "slot_reach"] = np.nan
    return odds, x, clean


def test_rule_is_a_line_bent_once_through_five_numbers():
    assert steady.RULED == ("r15", "r60", "slot_reach", "h1_vs_20d")
    odds, x, clean = numbers()
    learn, asked = np.arange(0, 4000, 2), np.arange(4000, 6000)
    got = steady.rule(odds, x.assign(other=9.0)[["other", *reversed(x.columns)]], clean, learn, asked)  # by name, wherever they stand
    v = np.log(x[["r15", "r60", "slot_reach"]]).assign(h1_vs_20d=x.h1_vs_20d, odds=odds)
    z = ((v - v.iloc[learn].mean()) / v.iloc[learn].std(ddof=0)).clip(-5, 5).fillna(0.0)
    z = np.c_[np.ones(len(z)), z, z**2]
    model = LogisticRegression(C=1000, fit_intercept=False, solver="newton-cholesky", tol=1e-10, max_iter=1000).fit(z[learn], clean[learn])
    np.testing.assert_allclose(got, z[asked] @ model.coef_[0], atol=1e-4)
    found, table = (roc_auc_score(clean[asked], s) for s in (got, odds[asked]))
    line = LogisticRegression(C=1000).fit(z[learn][:, 1:6], clean[learn]).decision_function(z[asked][:, 1:6])
    assert found > table + 0.05 and found > roc_auc_score(clean[asked], line) + 0.01  # it finds what was planted, and the bend is worth something
    best = roc_auc_score(clean[asked], (odds + 1.5 * np.log(x.r15) - 2.5 * x.h1_vs_20d**2)[asked])
    assert found > best - 0.01


def test_rule_is_measured_on_learn_only():
    """Everything outside `learn` is another market: the answers for the starts that stayed are the same to the last digit."""
    odds, x, clean = numbers()
    learn, asked = np.arange(0, 4000, 2), np.arange(4000, 6000)
    got = steady.rule(odds, x, clean, learn, asked)
    other, much, answers = odds.copy(), x.copy(), clean.copy()
    out = np.r_[np.arange(1, 4000, 2), np.arange(5000, 6000)]
    other[out], answers[out] = 7.0, 1 - clean[out]
    answers[asked] = 1 - clean[asked]
    much.iloc[out] = 1e4
    new = steady.rule(other, much, answers, learn, asked)
    np.testing.assert_array_equal(new[:1000], got[:1000])
    assert (new[1000:] != got[1000:]).all()
    answers[learn[:200]] = 1 - clean[learn[:200]]
    assert (steady.rule(odds, x, answers, learn, asked) != got).all()  # the answers in `learn` do count


def test_a_number_that_is_missing_or_far_away_does_not_decide_alone():
    odds, x, clean = numbers()
    learn, usual = np.arange(5000), np.log(x.slot_reach[:5000]).mean()
    some = x.iloc[[5001] * 6].reset_index(drop=True)
    some["slot_reach"], some["r15"] = [np.nan, np.exp(usual), 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1e-3, 1e9, 1e6]
    got = steady.rule(np.r_[odds, [-2.0] * 6], pd.concat([x, some], ignore_index=True), np.r_[clean, np.zeros(6)], learn, np.arange(6000, 6006))
    assert got[0] == pytest.approx(got[1], abs=1e-9) and got[2] == got[3] and got[4] == got[5] and np.isfinite(got).all()


def lines(many=40, n=3000, seed=12):
    """Starts in `many` lines of TABLE, a fourth of them with a release, and answers that hang on nothing else. Learned from are six of seven in the first two thirds."""
    rng = np.random.default_rng(seed)
    cell = rng.integers(many, size=n)
    due = cell >= 0.75 * many
    return cell, due, (rng.random(n) < np.where(due, 0.35, 0.1)).astype(float), np.flatnonzero(np.arange(2 * n // 3) % 7 > 0)


def fifths(learn):
    """Five pieces in a row, and the first ones have one start more where it does not add up."""
    size, more = divmod(len(learn), 5)
    ends = [(k + 1) * size + min(k + 1, more) for k in range(5)]
    return [learn[a:b] for a, b in zip([0, *ends], ends)]


def test_rule_is_told_of_a_start_what_table_says_without_its_own_fifth():
    """Counted here start by start."""
    cell, due, clean, learn = lines()
    assert len(learn) % 5 == 4
    odds = trees.table(cell, due, clean, learn, np.arange(len(cell)))
    was = odds.copy()
    got = steady.unseen(odds, cell, due, clean, learn)
    for part in fifths(learn):
        left = [i for i in learn if i < part[0] or i > part[-1]]
        for i in part:
            same, extra = [clean[j] for j in left if cell[j] == cell[i]], 20 if due[i] else 50
            usual = np.mean([clean[j] for j in left if due[j]]) if due[i] else np.mean(clean[left])
            assert got[i] == pytest.approx(logit((sum(same) + extra * usual) / (len(same) + extra)), abs=1e-9)
    asked = np.setdiff1d(np.arange(len(cell)), learn)
    np.testing.assert_array_equal(got[asked], was[asked])  # what TABLE says of all others, the test year too, is counted on the whole of `learn`
    np.testing.assert_array_equal(odds, was)  # and TABLE itself is as it was
    assert (got[learn] != was[learn]).all()


def test_no_answer_of_the_own_fifth_or_outside_the_learning_years_reaches_rule():
    cell, due, clean, learn = lines()
    odds, asked = trees.table(cell, due, clean, learn, np.arange(len(cell))), np.setdiff1d(np.arange(len(cell)), learn)
    got = steady.unseen(odds, cell, due, clean, learn)
    for part in fifths(learn):
        other = clean.copy()
        other[part], other[asked] = 1 - clean[part], 1 - clean[asked]
        new, rest = steady.unseen(odds, cell, due, other, learn), np.setdiff1d(learn, part)
        np.testing.assert_array_equal(new[part], got[part])
        assert (new[rest] != got[rest]).all()  # in the other four it does count


def test_rule_puts_no_trust_in_a_table_that_knows_nothing():
    """1,500 lines with one or two starts each, and no line is cleaner than another. With its own answer in it TABLE looks good where RULE learns, and RULE falls for it."""
    cell, due, clean, learn = lines(many=1500, seed=13)
    due, clean = np.zeros(len(cell), bool), (np.random.default_rng(14).random(len(cell)) < 0.2).astype(float)
    asked, x = np.arange(2000, 3000), numbers(len(cell))[1]
    odds = trees.table(cell, due, clean, learn, np.arange(len(cell)))
    fair = steady.unseen(odds, cell, due, clean, learn)
    assert roc_auc_score(clean[learn], odds[learn]) > 0.75 and roc_auc_score(clean[learn], fair[learn]) < 0.55
    def loss(told):
        said = steady.rule(told, x, clean, learn, asked)
        return (np.logaddexp(0, said) - clean[asked] * said).mean()
    assert loss(fair) < loss(odds) - 0.05


# The trees and the table, on a small planted market


HIDDEN = "r60"  # the one field that knows how wild the week is. RULE sees it too


@pytest.fixture(scope="module", autouse=True)
def small_leaves():
    """The invented market has 6,500 starts, and leaves of a thousand are too coarse for it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trees, "HOW", dict(trees.HOW, min_data_in_leaf=300))
        yield


def market(seed=0):
    """A few starts a day. Weeks are calm or wild, and the clock and the releases count too. Only HIDDEN tells of the week. Everything else in the fields of the market is noise."""
    rng, day = np.random.default_rng(seed), pd.bdate_range("2009-06-01", "2012-12-31")
    clocks = ("03:00", "08:00", "08:05", "08:30", "08:35", "13:35", "14:00")
    time = pd.DatetimeIndex(np.sort(np.concatenate([(day + pd.Timedelta(f"{c}:00")).to_numpy() for c in clocks]))).tz_localize(label.ZONE).tz_convert("UTC")
    bars, n = np.where(time.minute % 30 == 0, label.LONG, label.SHORT), len(time)
    rows = pd.DataFrame(dict(at=np.arange(n) + 50, bars=bars, time=time, end=time + pd.to_timedelta(bars * 5, unit="min")))
    wild = np.repeat(rng.normal(size=len(day) // 5 + 1), 5 * len(clocks))[:n]
    x = pd.DataFrame(np.exp(rng.normal(size=(n, len(FIELDS)))), columns=FIELDS)
    x["ny_minute"], x["weekday"], x["offset"] = new_york.minute(rows.time), new_york.weekday(rows.time), bars * 5
    x[HIDDEN] = np.exp(wild + rng.normal(size=n) / 4)
    minute = new_york.local(rows.time).to_numpy().astype("datetime64[m]").astype(np.int64)
    for k, kind in enumerate(EVENTS):
        dates = (np.sort(rng.choice(day, len(day) // 15, replace=False)) + np.timedelta64(8 * 60 + 30 if k % 3 else 14 * 60, "m")).astype("datetime64[m]").astype(np.int64)
        x[f"to_{kind}"] = np.minimum(np.append(dates, 2**40)[np.searchsorted(dates, minute)] - minute, 4320)
        x[f"since_{kind}"] = np.minimum(minute - np.append(-(2**40), dates)[np.searchsorted(dates, minute)], 1440)
    near = ((x.filter(regex="^to_").to_numpy() < x.offset.to_numpy()[:, None]) | (x.filter(regex="^since_").to_numpy() == 5)).any(1)
    x["soon"] = near.astype(float)
    lift = -2 + 1.2 * wild + 1.0 * near + 0.8 * np.isin(x.ny_minute, (510, 515, 840))
    size = np.exp(0.5 * lift + 0.4 * rng.normal(size=n))
    return rows.assign(size=size, clean=(rng.random(n) < expit(lift)).astype(float)), x.astype(np.float32)


def told(rows, x, year=2012):
    """One year in this process."""
    trees._hold(steady.shared(rows, x))
    return steady.one_fold(year)


@pytest.fixture(scope="module")
def planted():
    return market()


@pytest.fixture(scope="module")
def found(planted):
    return told(*planted)


def test_a_planted_field_is_found_by_those_who_see_it(planted, found):
    (rows, x), (test, scores, sizes, note) = planted, found
    assert list(scores) == ["TABLE", "RULE", "CLOCK", "TREES"] and list(sizes) == ["CLOCK", "TREES"] and (rows.time.iloc[test].dt.year == 2012).all() and len(test) == (rows.time.dt.year == 2012).sum()
    score = {n: roc_auc_score(rows.clean.to_numpy()[test], v) for n, v in scores.items()}
    assert min(score["TABLE"], score["CLOCK"]) > 0.55 and min(score["RULE"], score["TREES"]) > max(score["TABLE"], score["CLOCK"]) + 0.12
    assert min(score["RULE"], score["TREES"]) > roc_auc_score(rows.clean.to_numpy()[test], x[HIDDEN].to_numpy()[test])  # the clock and the releases count too
    log = np.log(rows["size"].to_numpy())[test]
    loss = {n: np.mean([np.maximum(a * (d := log - q[:, i]), (a - 1) * d).mean() for i, a in enumerate((0.5, 0.75, 0.9))]) for n, q in sizes.items()}
    assert loss["TREES"] < 0.85 * loss["CLOCK"] and all(q.shape == (len(test), 3) and np.allclose((log[:, None] <= q).mean(0), (0.5, 0.75, 0.9), atol=0.07) for q in sizes.values())
    fold, = trees.folds(rows, [2012])
    assert note["rows"] == {k: len(getattr(fold, k)) for k in ("fit", "stop", "learn", "test")} and next(iter(note["strongest"])) == HIDDEN and len(note["strongest"]) == 15
    assert {k: len(v) for k, v in note["trees"].items()} == {k: len(v) for k, v in note["size_trees"].items()} == dict(CLOCK=3, TREES=3)


def test_each_model_is_what_its_name_says(planted, found, monkeypatch):
    """CLOCK sees the clock and the releases, TREES the unrest of gold and the VIX too, and the forecast is the mean of three seeds. TABLE and RULE are counted on `learn`,
    and RULE learns from a TABLE without the own fifth."""
    rows, x = planted
    fold, = trees.folds(rows, [2012])
    odds, clean = trees.table(*trees.cells(rows, x), rows.clean.to_numpy(), fold.learn, np.arange(len(rows))), rows.clean.to_numpy()
    np.testing.assert_array_equal(found[1]["TABLE"], odds[fold.test])
    fair = odds.copy()
    for part in fifths(fold.learn):
        fair[part] = trees.table(*trees.cells(rows, x), clean, np.r_[fold.learn[fold.learn < part[0]], fold.learn[fold.learn > part[-1]]], part)
    np.testing.assert_array_equal(found[1]["RULE"], steady.rule(fair, x, clean, fold.learn, fold.test))
    assert (found[1]["RULE"] != steady.rule(odds, x, clean, fold.learn, fold.test)).all()
    asked, answer = [], {("binary", s): 10.0**s for s in (1, 2, 3)} | {("quantile", 1, q): q for q in (0.5, 0.75, 0.9)}
    monkeypatch.setattr(trees, "grown", lambda see, y, fold, hows: asked.append((see(fold.stop, 0), y)) or (np.array([np.full(len(fold.test), answer[tuple(h[k] for k in ("objective", "seed", "alpha") if k in h)]) for h in hows]),
                                                                                                                 [20] * len(hows), np.ones(asked[-1][0].shape[1])))
    _, scores, sizes, _ = told(rows.assign(size=np.r_[0.0, rows["size"][1:]]), x)
    assert all((scores[n] == 370).all() and (sizes[n] == [0.5, 0.75, 0.9]).all() for n in ("CLOCK", "TREES"))
    for (v, y), name, log in zip(asked, ("CLOCK", "CLOCK", "TREES", "TREES"), (False, True, False, True)):
        np.testing.assert_array_equal(v, x[FIELDS[:20] if name == "CLOCK" else FIELDS].to_numpy()[fold.stop])
        np.testing.assert_allclose(y, np.log(np.r_[0.01, rows["size"][1:]]) if log else rows.clean, rtol=1e-12)
    assert len(asked) == 4 and FIELDS[19:21] == ["soon", "h1_level"]


def test_no_answer_or_field_from_the_gap_or_later_changes_what_was_learned(planted, found):
    """Everything from the gap on is exchanged: answers, and the fields of other starts. The fields of the tested starts in the first half-year are left. An answer before the gap does count."""
    rows, x = (d.copy() for d in planted)
    rng, late = np.random.default_rng(5), (rows.end > utc("2012-01-01") - trees.GAP).to_numpy()
    asked = ((rows.time >= "2012-01-01") & (rows.time < "2012-07-01")).to_numpy()
    rows.loc[late, "clean"], rows.loc[late, "size"] = 1 - rows.clean[late], rng.permutation(9 * rows["size"][late])
    x[late & ~asked] = np.exp(rng.normal(size=(int((late & ~asked).sum()), x.shape[1])) * 3).astype(np.float32)
    test, scores, sizes, note = told(rows, x)
    same = asked[test]
    assert same.sum() > 800 and note["trees"] == found[3]["trees"] and note["size_trees"] == found[3]["size_trees"]
    for before, now in ((found[1], scores), (found[2], sizes)):
        for name in before:
            np.testing.assert_array_equal(before[name][same], now[name][same], err_msg=name)
    early = np.flatnonzero(~late)[-400:]
    other = planted[0].copy()
    other.loc[early, "clean"] = 1 - other.clean[early]
    assert all((v != found[1][n]).mean() > 0.9 for n, v in told(other, planted[1])[1].items())


def test_the_walk_in_other_processes_gives_the_same(planted, found):
    """The walk is that of the older trees, with the one job for a year exchanged."""
    rows, x = planted
    scores, sizes, notes = trees.walk(rows, x, None, [2011, 2012], 2, steady.one_fold, steady.shared(rows, x))
    assert list(scores) == ["TABLE", "RULE", "CLOCK", "TREES"] and list(sizes) == ["CLOCK", "TREES"] and [n["year"] for n in notes] == [2011, 2012]
    inside = rows.time.dt.year.isin([2011, 2012]).to_numpy()
    for v in (*scores.values(), *sizes.values()):
        assert v.dtype == np.float32 and len(v) == len(rows) and np.array_equal(np.isfinite(v if v.ndim == 1 else v.sum(1)), inside)
    for whole, part in ((scores, found[1]), (sizes, found[2])):
        for name in whole:
            np.testing.assert_array_equal(whole[name][found[0]], part[name].astype(np.float32), err_msg=name)


def test_fields_that_do_not_fit_stop_the_run(planted):
    rows, x = planted
    for wrong in (x.drop(columns=HIDDEN), x.iloc[1:], x.assign(more=1.0), x[FIELDS[::-1]]):
        with pytest.raises(ValueError, match="FIELDS_DIFFER"):
            steady.shared(rows, wrong)


# The network


@pytest.fixture
def quick(monkeypatch):
    for name, value in dict(BATCH=128, RATE=5e-3, AVERAGE=0.95, PASSES=2).items():
        monkeypatch.setattr(net, name, value)


def test_empty_markets_say_nothing_to_the_network(world, quick, monkeypatch, tmp_path, capsys):
    """The run with no HMM and no other market goes through, and gives the same to the last digit as one where the four markets have their first price after all learning was done."""
    some = np.arange(3, len(world.rows), 9)
    rows, x = (d.iloc[some].reset_index(drop=True) for d in (world.rows, world.x))
    ends = []
    monkeypatch.setattr(steady, "ready", lambda end: ends.append(end) or trees.Ready(world.bars, world.wide, rows, x, None))
    monkeypatch.setattr(unrest, "outside_prices", lambda: pytest.fail("another market was read"))
    monkeypatch.setattr(net.checked, "code", lambda: {"a": "b"})
    net.run((2012, 2012), 2, tmp_path, CPU, "2013-01-01", steady, steady.NO_MARKETS)
    saved, page = np.load(tmp_path / "NET_2.npz"), json.loads((tmp_path / "NET_2.json").read_text())
    asked = (rows.time.dt.year == 2012).to_numpy()
    assert ends == ["2013-01-01"] and page["question"] == "gx1.models.steady_expansion" and page["source"] == {"a": "b"} and np.array_equal(saved["at"], rows["at"])
    assert asked.sum() > 250 and np.array_equal(np.isfinite(saved["score"]), asked) and np.array_equal(np.isfinite(saved["size"]).all(1), asked) and "loss" not in capsys.readouterr().out
    rng, t = np.random.default_rng(1), pd.DatetimeIndex(world.bars.time[world.bars.time >= "2012-01-02"]) + FIVE
    late = {m: pd.Series(rng.normal(0, 1e-4, len(t)).cumsum(), t) for m in unrest.MARKETS}
    eyes = net.Market(world.bars, world.wide, rows, late, CPU).steps(torch.tensor([len(rows) - 1]), torch.ones(1))[0]
    assert eyes[:, 7:11].isfinite().all() and not eyes[:, 11:].any()  # they are there at the end
    score, size, _ = net.walk(rows, x, None, world.bars, world.wide, [2012], 2, CPU, late)
    np.testing.assert_array_equal(score, saved["score"])
    np.testing.assert_array_equal(size, saved["size"])


def test_no_weight_on_an_empty_market_and_no_hmm_reaches_the_forecast(world):
    inputs = net.Inputs(net.Market(world.bars, world.wide, world.rows, steady.NO_MARKETS, CPU), world.rows, world.x, None, np.arange(4000))
    assert inputs.fields.shape[1] == 2 * len(FIELDS) + 2 * 6  # each field and whether it is missing, and what is due. No regime among them
    torch.manual_seed(5)
    made, pick = net.Network(inputs.fields.shape[1], [0.0] * 4), np.arange(4000, 4400)
    torch.nn.init.normal_(made.out.weight)
    before = net.forecast(made, inputs, pick)
    steps = inputs(torch.as_tensor(pick), torch.ones(400))[0]
    assert not steps[:, :, 7:].any() and steps[:, :, :4].std((0, 1)).min() > 0.1 and len(before[:, 0].unique()) > 390
    with torch.no_grad():
        made.read.weight[:, 7:] = 1e6
    assert torch.equal(net.forecast(made, inputs, pick), before)


def test_steps_of_the_network_are_in_the_ruler(world):
    market_, last = net.Market(world.bars, world.wide, world.rows, steady.NO_MARKETS, CPU), world.rows["at"].to_numpy() - 1
    for i in (700, 5001):
        b, unit = world.bars.iloc[last[i] - 95 : last[i] + 1], world.wide[last[i]]
        steps = market_.steps(torch.tensor([i]), torch.ones(1))[0].numpy()
        np.testing.assert_allclose(steps[:, 0], np.log((b.high - b.low) / unit + 0.02), atol=1e-4)
        np.testing.assert_allclose(steps[:, 3], (b.close - b.close.iloc[-1]) / unit, atol=1e-4)


def test_the_guarded_way_in(monkeypatch, tmp_path):
    """Nothing is learned here: the run itself is exchanged."""
    asked = []
    monkeypatch.setattr(net, "run", lambda *a: asked.append(a))
    call = ["x", "--device", "cuda", "--out-dir", str(tmp_path / "new"), "--kind", "steady"]
    monkeypatch.setattr(sys, "argv", [*call, "--years", "2010-2026", "--seed", "3"])
    networks.main()
    assert asked == [((2010, 2026), 3, tmp_path / "new", torch.device("cuda"), "2026-07-01", steady, steady.NO_MARKETS)] and (tmp_path / "new").is_dir()
    for wrong in (["--years", "2009-2026", "--seed", "1"], ["--years", "2010-2027", "--seed", "1"], ["--years", "2010-2026"], ["--years", "2010-2026", "--seed", "1", "--rehearse"]):
        monkeypatch.setattr(sys, "argv", [*call[:4], str(tmp_path / "other"), *call[5:], *wrong])
        with pytest.raises(ValueError):
            networks.main()
    assert len(asked) == 1 and not (tmp_path / "other").exists()


def test_constants_are_those_of_the_plan():
    """One number changed by a slip would be a run of another plan."""
    assert steady.SETS == {"CLOCK": ("CLOCK", "CALENDAR"), "TREES": ("CLOCK", "CALENDAR", "VOLATILITY")} and (steady.OF_PHASE, steady.OF_KIND, steady.EDGE, steady.PARTS) == (1.0, 0.5, 1e-6, 5)
    assert (unrest.USUAL, label.FAR, label.NEAR, label.LONG, label.SHORT, net.LENGTH) == (5520, 1.5, 0.5, 12, 11, 96) and EVENTS == ["cpi", "fomc", "gdp", "nfp", "ppi", "retail"]
    assert set(steady.NO_MARKETS) == set(net.MARKETS) and all(len(v) == 0 for v in steady.NO_MARKETS.values()) and lightgbm.__version__ and trees.SEEDS == (1, 2, 3)
