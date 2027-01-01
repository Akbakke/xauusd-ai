"""The fields of unrest know nothing after T, and each is what a slow count by the clock gives. All prices are invented, except where a test says that it only looks at shapes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gx1.data import checked, outside
from gx1.features import new_york, unrest_v1 as unrest
from gx1.gbdt import data
from gx1.labels import clean_expansion

FIVE, NY = pd.Timedelta("5min"), "America/New_York"
HERE = pytest.mark.skipif(not checked.GOLD.is_dir(), reason="the price files are not on this computer")
NAMES = [k for names in unrest.GROUPS.values() for k in names]


def utc(t):
    return pd.Timestamp(t, tz="UTC")


def tape(first, last, seed, opens=18, lost=0.0):
    """M5 bars when the market is open in New York, with quiet and wild days, and some bars missing."""
    time = pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left")
    ny = time.tz_convert(NY)
    day, hour = ny.dayofweek, ny.hour
    rng = np.random.default_rng(seed)
    time = time[~((day == 5) | ((day == 4) & (hour >= 17)) | ((day == 6) & (hour < opens)) | ((hour == 17) & (opens == 18))) & (rng.random(len(time)) >= lost)]
    wild = np.exp(rng.normal(0, 0.5, 400))[(time - time[0]).days] * (1 + (time.tz_convert(NY).hour == 8))
    close = 1500 * np.exp(np.cumsum(rng.normal(0, 4e-4, len(time)) * wild))
    start = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 5e-5, len(time)))
    over, under = np.exp(rng.exponential(2e-4, len(time)) * wild), np.exp(-rng.exponential(2e-4, len(time)) * wild)
    return pd.DataFrame(dict(time=time, open=start, high=np.maximum(start, close) * over, low=np.minimum(start, close) * under, close=close, volume=1.0))


def starts(bars, atr):
    """Every window after the contract, made here in the plainest way, so that the fields are not tested with the help of another module."""
    at = {t: i for i, t in enumerate(bars.time)}
    o, h, low = (bars[k].to_numpy() for k in ("open", "high", "low"))
    out = []
    for t, i in at.items():
        n = {0: 12, 30: 12, 5: 11, 35: 11}.get(t.minute)
        if n is None or t - FIVE not in at or t + (n - 1) * FIVE not in at or not atr[i - 1] > 0:
            continue
        last = at[t + (n - 1) * FIVE]
        if last - i + 1 < n - 1:
            continue
        up, down = h[i:last + 1].max() - o[i], o[i] - low[i:last + 1].min()
        out.append((i, n, t, t + n * FIVE, (up + down) / o[i], float(max(up, down) >= 1.5 * atr[i - 1] and min(up, down) < 0.5 * atr[i - 1])))
    return pd.DataFrame(out, columns=["at", "bars", "time", "end", "reach", "clean"])


def plan(*rows):
    """kind, due, known from, seen to, came."""
    return pd.DataFrame([dict(release_utc=utc(due), event=kind, known_from=utc(a), seen_to=utc(b), came=came) for kind, due, a, b, came in rows]).sort_values("release_utc", ignore_index=True)


EVER, NEVER = "1990-01-01", "2026-07-01"
PLANS = plan(*(("nfp", f"{d} 13:30", EVER, NEVER, True) for d in ("2023-12-08", "2024-01-05", "2024-02-02", "2024-03-08")), *(("nfp", f"{d} 12:30", EVER, NEVER, True) for d in ("2023-10-06", "2023-11-03", "2024-04-05")),
             *(("cpi", f"{d} 13:30", EVER, NEVER, True) for d in ("2023-11-14", "2023-12-12", "2024-01-11", "2024-02-13")), ("cpi", "2024-03-12 12:30", EVER, NEVER, True), ("ppi", "2024-03-12 12:30", EVER, NEVER, True),
             ("ppi", "2024-01-11 13:30", EVER, NEVER, True), ("retail", "2024-02-13 13:30", EVER, "2024-02-12 05:00", False), ("retail", "2024-02-15 13:30", "2024-02-13", NEVER, True),  # moved, and that was told two days ahead
             ("gdp", "2024-01-25 13:30", EVER, "2024-01-20 05:00", True), ("gdp", "2024-01-25 13:30", "2024-01-23", NEVER, True),  # hidden for three days while an office was shut
             ("fomc", "2023-12-13 19:00", EVER, NEVER, True), ("fomc", "2024-01-31 19:00", EVER, NEVER, True), ("fomc", "2024-03-20 18:00", EVER, NEVER, True))
CHANGES = ("2023-11-05", "2024-03-10", "2024-03-31")  # summer time ends in New York (London a week before), and begins there and in London


@pytest.fixture(scope="module")
def world():
    bars = tape("2023-09-04", "2024-04-12", 1, lost=0.004)
    short = bars.time.dt.tz_convert(NY)
    bars = bars[~((short >= "2023-11-23 12:00") & (short < "2023-11-24 18:00")) & ~((short >= "2023-12-24 20:00") & (short < "2023-12-25 18:00"))].reset_index(drop=True)  # two short days: 216 bars and 24
    others = {}
    for i, (name, (opens, lost)) in enumerate(dict(note=(18, 0.2), silver=(18, 0.03), yen=(17, 0.0), euro=(17, 0.001)).items()):
        d = tape("2023-09-04" if name != "silver" else "2023-10-20", "2024-04-12", 10 + i, opens, lost)
        others[name] = pd.Series(np.log(d.close.to_numpy()), pd.DatetimeIndex(d.time) + FIVE)
    day = pd.bdate_range("2023-05-01", "2024-04-12").difference(pd.DatetimeIndex(["2023-12-25", "2024-01-01", "2024-03-29"]))
    vix = pd.Series(15 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.05, len(day)))), (day + pd.Timedelta("17h")).tz_localize(NY).tz_convert("UTC"))
    atr = data.atr(bars)
    rows = starts(bars, atr)
    return SimpleNamespace(bars=bars, atr=atr, rows=rows, plans=PLANS, markets=others, vix=vix, x=unrest.fields(bars, atr, rows, PLANS, others, vix))


def some(world, many, seed):
    """Rows at random, and rows round summer time, releases, the opening after a weekend and the turn of the day."""
    t, rng = world.rows.time, np.random.default_rng(seed)
    near = [utc(k) + pd.Timedelta(hours=h) for k in CHANGES for h in (-50, 23, 24, 30, 37)] + [d + pd.Timedelta(minutes=m) for d in PLANS.release_utc for m in (-30, 0, 5, 30)]
    return np.unique(np.r_[rng.integers(0, len(t), many), [min(t.searchsorted(k), len(t) - 1) for k in near], np.flatnonzero(new_york.minute(t) == 18 * 60 + 5)[::40]])


def test_the_columns_are_the_groups(world):
    x = world.x
    assert list(x.columns) == NAMES and len(set(NAMES)) == len(NAMES) and x.index.equals(world.rows.index) and (x.dtypes == "float32").all() and not np.isinf(x).any().any()
    assert set(unrest.GROUPS) == {"CLOCK", "CALENDAR", "VOLATILITY", "CROSS"} and len(world.rows) > 12_000
    late = x[world.rows.time > utc("2024-02-16")]
    assert late.drop(columns=[c for c in x if c.startswith(("note_", "silver_"))]).isna().mean().max() < 0.1 and late.isna().mean().max() < 0.3


def as_known(world, k, junk):
    """All that anybody had at T of row `k`. The rest is cut away, or is there with other values when `junk` is a generator."""
    t, at = world.rows.time[k], int(world.rows["at"][k])
    plans = world.plans[(world.plans.known_from <= t)].copy()
    later = (plans.release_utc > t) | ((plans.release_utc == t) & (plans.seen_to > t))
    plans.loc[later, "came"] = ~plans.came[later] if junk else True  # whether it comes at all is not known before it has
    plans.loc[plans.seen_to > t, "seen_to"] = t + pd.Timedelta("1ns") if junk else utc("2200-01-01")  # nor how long the date will stand
    rows = world.rows.copy() if junk else world.rows[:k + 1].copy()
    open_ = (rows["end"] > t).to_numpy()
    rows.loc[open_, ["reach", "clean"]] = junk.random((open_.sum(), 2)) if junk else np.nan
    if junk is None:
        return world.bars[:at], world.atr[:at], rows, plans, {m: s[s.index <= t] for m, s in world.markets.items()}, world.vix[world.vix.index <= t]
    bars, atr = world.bars.copy(), world.atr.copy()
    factor = np.exp(junk.normal(0, 0.05, len(bars) - at))
    bars.loc[at:, ["open", "high", "low", "close"]] = bars.loc[at:, ["open", "high", "low", "close"]].to_numpy() * factor[:, None]
    atr[at:] *= junk.uniform(0.5, 2, len(atr) - at)
    markets = {m: s.where(s.index <= t, s + junk.normal(0, 0.05, len(s))) for m, s in world.markets.items()}
    return bars, atr, rows, plans, markets, world.vix.where(world.vix.index <= t, world.vix * junk.uniform(0.5, 2, len(world.vix)))


def test_cutting_everything_at_t_changes_no_field_at_or_before_it(world):
    for k in some(world, 30, 5)[::3]:
        pd.testing.assert_frame_equal(unrest.fields(*as_known(world, k, None)), world.x[:k + 1], check_exact=True)


def test_other_prices_outcomes_and_news_after_t_change_no_field_at_or_before_it(world):
    junk = np.random.default_rng(6)
    for k in some(world, 30, 7)[1::3]:
        changed = unrest.fields(*as_known(world, k, junk))
        pd.testing.assert_frame_equal(changed[:k + 1], world.x[:k + 1], check_exact=True)
        far = slice(k + 60, k + 400)  # and they are seen afterwards
        if 6000 < k < len(world.rows) - 400:
            assert (np.abs(changed[far] - world.x[far]).max() > 0)[["h1_level", "r60", "today_d1", "slot_reach", "yen_rv60", "euro_move15"]].all()


def by_hand(world, k):
    """Every field of one row from lists and the clock. Times are compared as times and nothing is taken from a place in a table."""
    row, t = world.rows.loc[k], world.rows.time[k]
    ny, london = t.tz_convert(NY), t.tz_convert("Europe/London")
    bars = world.bars[world.bars.time + FIVE <= t]
    price, h1 = bars.close.iloc[-1], data.atr(bars)[-1]
    trading = (ny.tz_localize(None) + pd.Timedelta("7h")).normalize()
    out = dict(ny_minute=ny.hour * 60 + ny.minute, london_minute=london.hour * 60 + london.minute, weekday=trading.dayofweek,
               business_day=len(pd.bdate_range(trading.replace(day=1), trading)), offset=(row["end"] - t) / pd.Timedelta("1min"))

    opens = []
    for zone, at in (("Asia/Tokyo", "09:00"), ("Europe/London", "08:00"), ("Europe/London", "10:30"), (NY, "08:20"), (NY, "09:30"), ("Europe/London", "15:00"), ("Europe/London", "16:00")):
        for d in range(-2, 3):
            day = (t.tz_convert(zone).tz_localize(None).normalize() + pd.Timedelta(days=d))
            if day.dayofweek < 5:
                opens.append((pd.Timestamp(f"{day.date()} {at}", tz=zone) - t) / pd.Timedelta("1min"))
    out |= dict(opening_in=min([o for o in opens if o > 0] + [180]), opening_since=min([-o for o in opens if o <= 0] + [180]))

    near = 0
    for kind in outside.EVENTS:
        wait, since = [], []
        for p in world.plans[world.plans.event == kind].itertuples():
            away = (p.release_utc - t) / pd.Timedelta("1min")
            if p.known_from <= t < p.seen_to and away >= 0 or (away == 0 and p.came):
                wait.append(away)
            if p.came and away < 0:
                since.append(-away)
        out[f"to_{kind}"] = min(wait) if wait and min(wait) <= 4320 else 4320 if since else np.nan
        out[f"since_{kind}"] = min(min(since), 1440) if since else np.nan
        near += bool(wait) and min(wait) < 60
    out["soon"] = near

    date = ((bars.time.dt.tz_convert(NY).dt.tz_localize(None)) + pd.Timedelta("7h")).dt.normalize()
    whole = [(g.high.max(), g.low.min(), g.close.iloc[-1]) for d, g in bars.groupby(date) if d < trading and len(g) >= 100]
    atrs, was = [], None
    for high, low, close in whole:
        true = high - low if was is None else max(high, was) - min(low, was)
        atrs.append(true if not atrs else atrs[-1] + (true - atrs[-1]) / 14)
        was = close
    atrs = [np.nan] * min(13, len(atrs)) + atrs[13:]
    d1, known = (atrs[-1] if atrs else np.nan), [a for a in atrs[-60:] if a == a]
    usual_h1 = data.atr(bars)[-5520:]
    so_far = bars[date == trading]
    out |= dict(h1_level=np.log(h1 / price), d1_level=np.log(d1 / price), h1_over_d1=np.log(h1 / d1), d1_vs_60d=np.log(d1 / np.mean(known)) if len(known) >= 30 else np.nan,
                h1_vs_20d=np.log(h1 / np.nanmean(usual_h1)) if np.isfinite(usual_h1).sum() >= 2760 else np.nan,
                today_d1=(so_far.high.max() - so_far.low.min()) / d1 if len(so_far) else 0 * d1, yesterday_d1=(whole[-1][0] - whole[-1][1]) / d1)
    for n in (5, 15, 30, 60, 120, 240):
        out[f"r{n}"] = (bars.high.iloc[-n // 5:].max() - bars.low.iloc[-n // 5:].min()) / h1
    old = world.rows[world.rows["end"] <= t]
    old = old[new_york.minute(old.time) == out["ny_minute"]] if len(old) else old
    out["slot_reach"] = old.reach.iloc[-20:].mean() / (h1 / price) if len(old) >= 10 else np.nan
    out["slot_clean"] = old.clean.iloc[-60:].mean() if len(old) >= 30 else np.nan
    v = world.vix[world.vix.index <= t].tolist()
    out |= dict(vix=v[-1], vix_1d=np.log(v[-1] / v[-2]), vix_5d=np.log(v[-1] / v[-6]), vix_vs_60d=np.log(v[-1] / np.mean(v[-60:])))

    for m, s in world.markets.items():
        s = s[s.index <= t]
        gap = pd.Series(s.index).diff() / FIVE
        count = gap.where(gap <= 4).to_numpy()
        square = np.where(np.isfinite(count), np.diff(s.to_numpy(), prepend=np.nan) ** 2, np.nan)
        usual = np.sqrt(np.nansum(square[-5520:]) / np.nansum(count[-5520:])) if len(s) >= 2760 else np.nan
        for n in (15, 60):
            inside, before = np.asarray(s.index > t - pd.Timedelta(minutes=n)), s[s.index <= t - pd.Timedelta(minutes=n)]
            ok = len(s) and t - s.index[-1] <= pd.Timedelta("20min") and inside.sum() >= n / 10
            out[f"{m}_rv{n}"] = np.sqrt(np.nansum(square[inside]) / np.nansum(count[inside])) / usual if ok else np.nan
            out[f"{m}_move{n}"] = abs(s.iloc[-1] - before.iloc[-1]) / (usual * np.sqrt(n / 5)) if ok and len(before) else np.nan
    return out


def test_every_field_is_what_a_slow_count_gives(world):
    t = world.rows.time
    short_days = [np.flatnonzero((t > utc(a)) & (t < utc(b)))[::25] for a, b in (("2023-11-23", "2023-11-28"), ("2023-12-22", "2023-12-28"))]
    rows = np.unique(np.concatenate([some(world, 40, 8)[::2], np.flatnonzero(t < utc("2023-11-10"))[150::331], *short_days]))
    slow = pd.DataFrame([by_hand(world, k) for k in rows], rows)
    assert set(slow.columns) == set(NAMES)
    for name in NAMES:
        a, b = world.x.loc[rows, name].to_numpy(float), slow[name].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all(), (name, t[rows[np.isnan(a) != np.isnan(b)]].tolist())
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5, err_msg=name)
    assert slow.nunique().min() >= 2 and (slow.nunique() > 3).sum() >= 45 and slow.notna().mean().min() > 0.15  # the count said something of every field


def few(times, release=PLANS):
    """Clock and plans only need the times."""
    time = pd.DatetimeIndex([utc(t) for t in times])
    rows = pd.DataFrame(dict(time=time, bars=np.where(time.minute % 30 == 0, 12, 11)))
    now = time.as_unit("ns").asi8
    return pd.DataFrame(unrest.clock(rows, now) | unrest.calendar(now, release, 5 * rows.bars.to_numpy()), time)


def test_openings_follow_their_own_clocks_and_rest_in_the_weekend():
    x = few(["2024-01-12 14:30", "2024-01-12 14:35", "2024-01-12 20:30", "2024-01-14 23:00", "2024-01-15 00:00", "2024-03-08 08:00", "2024-03-11 08:00", "2024-03-15 14:30", "2024-03-15 15:00", "2024-04-05 07:00"])
    assert x.opening_since.tolist() == [0, 5, 180, 180, 0, 0, 0, 60, 0, 0]  # 09:30 in New York; a Friday evening; Sunday; Tokyo 09:00; London 08:00 before, between and after the two changes
    assert x.opening_in.tolist() == [30, 25, 180, 60, 180, 150, 150, 30, 60, 150]  # the evening of Friday 12 January has no Tokyo ahead, and on 15 March the fix in London is at 11:00 in New York
    assert x.ny_minute[5:8].tolist() == [180, 240, 630] and x.london_minute[5:8].tolist() == [480, 480, 870] and x.weekday.tolist() == [4, 4, 4, 0, 0, 4, 0, 4, 4, 4]
    assert few(["2024-01-14 23:05"])[["opening_since", "opening_in"]].iloc[0].tolist() == [180, 55]  # the first row of all comes before any opening of its own day
    assert few(["2024-01-31 22:30", "2024-02-29 23:00", "2024-03-29 12:00", "2024-09-30 23:00", "2023-08-31 15:05"]).business_day.tolist() == [1, 1, 21, 1, 23] and few(["2023-08-31 15:05"]).offset.tolist() == [55]


def test_what_is_due_is_what_stood_in_the_plans():
    x = few(["2024-02-09 13:30", "2024-02-10 13:30", "2024-02-12 04:30", "2024-02-12 05:00", "2024-02-13 00:00", "2024-02-13 13:00", "2024-02-13 13:30", "2024-02-13 13:35", "2024-02-15 13:30", "2024-02-15 13:35", "2024-02-16 14:00"])
    assert x.to_cpi.tolist() == [4320, 4320, 1980, 1950, 810, 30, 0, 4320, 4320, 4320, 4320] and x.since_cpi.tolist() == [1440] * 7 + [5, 1440, 1440, 1440]
    first = few(["2024-02-10 13:30", "2024-02-12 04:30", "2024-02-12 05:00", "2024-02-12 23:55", "2024-02-13 00:00", "2024-02-13 13:30", "2024-02-15 13:30", "2024-02-15 13:35"])
    np.testing.assert_array_equal(first.to_retail, [4320, 1980, np.nan, np.nan, 3690, 2880, 0, 4320])  # the first date was called off a day before, the new one told the day after
    np.testing.assert_array_equal(first.since_retail, [np.nan] * 7 + [5])  # it did not come on the thirteenth
    shut = few(["2024-01-22 13:30", "2024-01-22 23:55", "2024-01-23 00:00", "2024-01-25 13:30", "2024-01-25 13:35"])
    np.testing.assert_array_equal(shut.to_gdp, [np.nan, np.nan, 3690, 0, 4320])
    assert x.soon.tolist() == [0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0] and few(["2024-03-12 11:30", "2024-03-12 11:35", "2024-03-12 12:30", "2024-03-12 12:35"]).soon.tolist() == [0, 0, 2, 0] and few(["2024-03-12 11:35"]).to_cpi.tolist() == [55]  # 55 minutes from 11:35 end as the two come


def test_a_release_due_exactly_now_counts_also_when_its_date_stands_no_longer_than_that():
    gone = plan(("cpi", "2024-01-10 13:30", EVER, "2024-01-10 13:30", True), ("ppi", "2024-01-10 13:30", EVER, "2024-01-10 13:30", False))
    x = few(["2024-01-10 13:25", "2024-01-10 13:30", "2024-01-10 13:35"], gone)
    np.testing.assert_array_equal(x.to_cpi, [5, 0, 4320])
    np.testing.assert_array_equal(x.to_ppi, [5, np.nan, np.nan])
    assert few(["2024-01-10 13:30"], gone[:0])[["to_cpi", "since_fomc"]].isna().all(axis=None) and few(["2024-01-10 13:30"], gone[:0]).soon.tolist() == [0]


NOTHING = pd.Series([], pd.DatetimeIndex([], tz="UTC"), dtype=float)


def test_at_the_turn_of_the_day_yesterday_is_the_day_that_just_ended_and_today_is_empty():
    """Gold was open at 17:00 in New York now and then until 2012. This market is never shut but in the weekend."""
    bars = tape("2024-01-08", "2024-02-20", 4, opens=17)
    atr = data.atr(bars)
    rows = starts(bars, atr)
    x = unrest.fields(bars, atr, rows, PLANS, dict.fromkeys(unrest.MARKETS, NOTHING), NOTHING)
    assert x.filter(regex="^(vix|note|silver|yen|euro)").isna().all(axis=None)
    turn = rows[(x.ny_minute == 1020) & x.d1_level.notna()]
    assert len(turn) > 12
    for k, at in turn["at"].items():
        d1, day = np.exp(x.d1_level[k]) * bars.close[at - 1], bars[at - 288:at]
        assert x.today_d1[k] == 0 and x.today_d1[k + 1] == pytest.approx((bars.high[at] - bars.low[at]) / d1, rel=1e-4) and x.yesterday_d1[k] == pytest.approx((day.high.max() - day.low.min()) / d1, rel=1e-4)


def test_a_daily_number_lasts_ten_days_and_no_longer(world):
    old = unrest.fields(world.bars, world.atr, world.rows, PLANS, world.markets, world.vix[world.vix.index < "2024-02-10"])
    last = utc("2024-02-09 22:00") + pd.Timedelta("10D")
    for name in ("vix", "vix_1d", "vix_5d", "vix_vs_60d"):
        pd.testing.assert_series_equal(old[name].isna(), world.rows.time > last, check_names=False)


def moves(close, t):
    with np.errstate(invalid="ignore"):
        return {k: float(v[0]) for k, v in unrest.unrest(close, np.array([t.as_unit("ns").value])).items()}


def test_closes_that_are_missing_or_old():
    end = pd.date_range("2024-01-08 00:00", periods=4000, freq="5min", tz="UTC")
    close = pd.Series(np.cumsum(np.where(np.arange(4000) % 2, 1e-3, -1e-3)), end)
    t = end[3600]
    full = moves(close, t)
    assert full == pytest.approx(dict(rv15=1, rv60=1, move15=1 / np.sqrt(3), move60=0), abs=1e-9)
    assert np.isnan(list(moves(close[:2759], end[2758]).values())).all() and np.isfinite(list(moves(close[:2760], end[2759]).values())).all()

    def without(*back):
        return moves(close.drop(end[[3600 - b for b in back]]), t)

    assert np.isfinite(without(0)["rv15"]) and np.isnan(without(0, 1)["rv15"]) and np.isfinite(without(0, 1, 2, 3)["rv60"]) and np.isnan(list(without(0, 1, 2, 3, 4).values())).all()  # 20 minutes old, and 25
    assert np.isfinite(without(*range(1, 7))["rv60"]) and np.isnan(without(*range(1, 8))["rv60"])  # 6 of 12, and 5
    assert np.isnan(moves(close, end[-1] + pd.Timedelta("25min"))["rv60"]) and np.isfinite(moves(close, end[-1] + pd.Timedelta("20min"))["rv60"])
    jump = close + np.where(np.arange(4000) >= 3596, 0.05, 0)
    shut = moves(jump.drop(end[3592:3596]), t)  # shut for 25 minutes, and 0.05 away when it opens: no move of five minutes, but that is how far the price has come
    assert shut["rv60"] == pytest.approx(1, abs=0.01) and shut["move60"] == pytest.approx(0.05 / 1e-3 / np.sqrt(12), rel=0.01)
    assert moves(jump, t)["rv60"] > 5 and moves(jump.drop(end[3593:3596]), t)["rv60"] > 5  # 20 minutes are only a market where nobody traded


def test_hours_know_only_earlier_hours_and_only_those_that_have_ended(world):
    h = unrest.hours(world.bars)
    assert list(h.columns) == ["known", "x"] and h.known.is_monotonic_increasing and h.known.is_unique and h.known.iloc[-1] <= world.bars.time.iloc[-1] + FIVE
    local = (h.known - pd.Timedelta("1h")).dt.tz_convert(NY).dt.hour
    bar = world.bars.assign(hour=world.bars.time.dt.floor("h"))
    size = {k: np.log((g.high.max() - g.low.min()) / g.close.iloc[-1]) if len(g) >= 6 else np.nan for k, g in bar.groupby("hour")}
    for i in (0, 300, 455, 470, 900, 1500, 2100, 2600, 3200):
        before = [size[k - pd.Timedelta("1h")] for k in h.known[:i][local[:i] == local[i]]][-60:]
        want = size[h.known[i] - pd.Timedelta("1h")] - np.nanmean(before) if np.isfinite(before).sum() >= 20 else np.nan
        np.testing.assert_allclose(h.x[i], want, rtol=1e-9)
    assert 0.1 < h.x.isna().mean() < 0.2 and abs(h.x.mean()) < 0.2
    for cut in (20_003, 20_004, 31_111, np.flatnonzero(world.bars.time.dt.minute == 50)[2000] + 1):  # the last one ends five minutes before its hour is over
        part = unrest.hours(world.bars[:cut])
        ended = h[h.known <= world.bars.time[cut - 1] + FIVE]
        pd.testing.assert_frame_equal(part, ended, check_exact=True)
    flat = world.bars.copy()
    flat.loc[flat.time.dt.floor("h") == utc("2024-02-07 15:00"), ["open", "high", "low", "close"]] = 1500.0
    assert np.isnan(unrest.hours(flat).set_index("known").x[utc("2024-02-07 16:00")]) and np.isfinite(unrest.hours(flat).x[3300:]).all()


def test_an_hour_of_few_bars_says_nothing_and_is_in_no_mean(world):
    start = world.bars.time.dt.floor("h")
    thin = start == utc("2024-02-07 15:00")
    for left, silent in ((5, True), (6, False)):
        bars = world.bars[~(thin & (thin.cumsum() > left))].reset_index(drop=True)
        h = unrest.hours(bars).set_index("known").x
        full = unrest.hours(world.bars).set_index("known").x
        assert np.isnan(h[utc("2024-02-07 16:00")]) == silent and len(h) == len(full)
        gone = full.index != utc("2024-02-07 16:00")
        later = (full.index > utc("2024-02-07 16:00")) & (full.index.tz_convert(NY).hour == 11)
        np.testing.assert_array_equal(h[gone & ~later], full[gone & ~later])
        assert np.isfinite(h[later]).all() and (h[later][:40] != full[later][:40]).all()


def test_rows_of_other_bars_are_refused(world):
    for bad in (world.rows.assign(at=world.rows["at"] + 1), world.rows[::-1], world.rows.assign(at=world.rows["at"] - world.rows["at"].iloc[0])):
        with pytest.raises(ValueError, match="ROWS_OF_OTHER_BARS"):
            unrest.fields(world.bars, world.atr, bad, PLANS, world.markets, world.vix)
    for bad in (world.atr[1:], np.r_[np.nan, world.atr]):  # one bar off would give the ATR of another hour and not a word
        with pytest.raises(ValueError, match="ATR_OF_OTHER_BARS"):
            unrest.fields(world.bars, bad, world.rows[:-50], PLANS, world.markets, world.vix)


def test_the_rows_of_the_label_module_give_the_same_fields(world):
    rows = clean_expansion.rows(world.bars, world.atr)
    pd.testing.assert_frame_equal(rows[list(world.rows)], world.rows, check_dtype=False, rtol=1e-12)
    pd.testing.assert_frame_equal(unrest.fields(world.bars, world.atr, rows, PLANS, world.markets, world.vix), world.x, rtol=1e-6)


@HERE
def test_the_real_files_fill_the_fields():
    """Only shapes and how much is empty. Spring 2014, before there is silver."""
    bars = data.load("2014-06-01", "2013-09-01")
    atr = data.atr(bars)
    rows = starts(bars, atr)
    x = unrest.fields(bars, atr, rows)
    late = x[(rows.time >= utc("2014-01-15")).to_numpy()]
    empty = late.isna().mean()
    silver, note = ([c for c in NAMES if c.startswith(m)] for m in ("silver", "note"))
    assert list(x.columns) == NAMES and empty[silver].eq(1).all() and empty[note].max() < 0.25 and empty.drop(silver + note).max() < 0.01
    nfp = late[late.to_nfp == 0]
    assert len(nfp) == 4 and (nfp.ny_minute == 510).all() and (nfp.soon >= 1).all() and late.vix.between(10, 30).all() and late.slot_clean.between(0, 1).all()
