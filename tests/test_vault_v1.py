"""The vault stays shut until its day, lets nothing in from July to December 2026 or from after its end, and stops at what is broken. Invented prices only."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gx1.data import NEW_VAULT, SEALED_FROM, checked, gold, outside, vault
from gx1.features import unrest_v1 as unrest

ROOT = Path(__file__).resolve().parents[1]
ZONE = vault.NEW_YORK
RELEASES = ROOT / "configs/research/US_RELEASES_2027_AS_PUBLISHED_20270102.csv"
LATER_ONES = [(f"2028-{m:02}-{day} 08:30", event) for m in range(1, 9) for day, event in (("07", "nfp"), ("12", "cpi"), ("13", "ppi"), ("14", "retail"), ("27", "gdp"))] + [(f"2028-{d} 14:00", "fomc") for d in ("01-26", "03-15", "05-03", "06-14", "07-26")]  # in New York. Invented, but for the Fed in January


def utc(t):
    return pd.Timestamp(t, tz="UTC")


def tape(first, last, seed=1):
    """Whole M5 bars with both sides, when gold is open in New York."""
    rng, time = np.random.default_rng(seed), pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left")
    ny = time.tz_convert(ZONE)
    day = (ny.tz_localize(None) + pd.Timedelta("7h")).normalize()
    time = time[~((ny.dayofweek == 5) | ((ny.dayofweek == 4) & (ny.hour >= 17)) | ((ny.dayofweek == 6) & (ny.hour < 18)) | (ny.hour == 17)) & ~day.isin(pd.to_datetime([f"{y}-{d}" for y in (2026, 2027, 2028) for d in ("01-01", "12-25")]))]
    n = len(time)
    close = 3000 * np.exp(np.cumsum(rng.normal(0, 3e-4, n)))
    start = np.r_[close[0], close[:-1]]
    mid = dict(open=start, high=np.maximum(start, close) + rng.exponential(0.3, n), low=np.minimum(start, close) - rng.exponential(0.3, n), close=close)
    bars = pd.DataFrame(dict(time=pd.DatetimeIndex(time).as_unit("ns"), **mid, volume=rng.integers(1, 900, n)) | {f"{s}_{k}": v + d for s, d in (("bid", -0.2), ("ask", 0.2)) for k, v in mid.items()})
    return bars[list(vault.COLUMNS)]


def planned(**more):
    """The releases of 2027 as the offices gave them, in the form of the plan."""
    return in_form(pd.read_csv(RELEASES, parse_dates=["release_utc"]), **more)


def calendar():
    """A whole calendar: 2027 as it was published, and 2028 as it may be."""
    return in_form(pd.concat([pd.read_csv(RELEASES, parse_dates=["release_utc"]), pd.DataFrame([(pd.Timestamp(t, tz=ZONE).tz_convert("UTC"), e) for t, e in LATER_ONES], columns=["release_utc", "event"])], ignore_index=True))


def in_form(due, **more):
    return due.assign(known_from=utc("1990-01-01"), seen_to=vault.END + vault.LATER, came=True, **more)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Three good files with their checksums, and a vault whose day has come."""
    bars = tape("2027-01-03", "2027-04-10")
    days = pd.bdate_range("2027-01-04", "2027-04-09")
    monkeypatch.setattr(vault, "FOLDER", tmp_path)
    monkeypatch.setattr(vault, "END", utc("2027-04-10"))
    monkeypatch.setattr(vault, "OPENS", utc("2020-01-01"))
    monkeypatch.setattr(vault, "settled", lambda new: None)  # this short window cannot have them all. It has tests of its own
    monkeypatch.setattr(checked, "SHA", dict(checked.SHA))

    def put(name, data):
        (tmp_path / name).write_bytes(data)
        checked.SHA[tmp_path / name] = hashlib.sha256(data).hexdigest()
    put("XAU_USD_M5.parquet", bars.to_parquet(index=False))
    put("VIXCLS.csv", ("observation_date,VIXCLS\n" + "".join(f"{d:%Y-%m-%d},{'.' if d == pd.Timestamp('2027-03-26') else 15.5}\n" for d in days)).encode())
    plan = planned()
    put("EVENTS.csv", plan[plan.release_utc < vault.END].to_csv(index=False).encode())
    return put


def test_the_dates_are_those_of_the_plan():
    assert NEW_VAULT == utc("2027-01-01") and SEALED_FROM == utc("2026-07-01")  # the seal has not moved
    assert vault.END == utc("2028-09-02") and vault.END.dayofweek == 5 and vault.OPENS == utc("2028-09-09")
    assert (vault.END - utc("2027-03-08") + pd.Timedelta("2D")) / pd.Timedelta("7D") == 78
    with pytest.raises(ValueError, match="DATA_SEALED"):
        gold.load("2027-02-01")


def test_nothing_is_read_before_the_day(monkeypatch):
    def touched(*a):
        raise AssertionError("the file was looked at")
    monkeypatch.setattr(checked, "raw", touched)
    for now in ("2027-01-02", "2028-09-02", "2028-09-08 23:59"):
        with pytest.raises(ValueError, match="DATA_VAULT_OPENS 2028-09-09"):
            vault.opened(utc(now))
    vault.opened(vault.OPENS)
    if pd.Timestamp.now(tz="UTC") < vault.OPENS:
        for read in (vault.gold, vault.vix, vault.plans):
            with pytest.raises(ValueError, match="DATA_VAULT_OPENS"):
                read()


def test_a_file_without_its_checksum_or_with_another_is_refused(files, tmp_path):
    assert len(vault.gold()) and len(vault.vix()) and len(vault.plans())
    for name, read in (("XAU_USD_M5.parquet", vault.gold), ("VIXCLS.csv", vault.vix), ("EVENTS.csv", vault.plans)):
        data = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(data + b" ")
        with pytest.raises(ValueError, match="DATA_FILE_CHANGED"):
            read()
        (tmp_path / name).write_bytes(data)
        del checked.SHA[tmp_path / name]
        with pytest.raises(ValueError, match="DATA_NO_CHECKSUM"):
            read()


def test_the_real_vault_has_no_checksums_yet():
    if pd.Timestamp.now(tz="UTC") < vault.OPENS:
        assert not any(Path(p).is_relative_to(vault.FOLDER) for p in checked.SHA) and not vault.FOLDER.exists()


def test_good_bars_come_out_as_the_old_ones_do(files):
    bars, want = vault.gold(), tape("2027-01-03", "2027-04-10")
    pd.testing.assert_frame_equal(bars, want)
    assert tuple(bars.columns) == gold.COLUMNS and bars.time.iloc[0] == utc("2027-01-03 23:00")
    assert vault.missing(bars, NEW_VAULT, vault.END) == dict(days=67, share=0.0, much=False, short=[], long=0)  # 70 weekdays from 1 January, without that day, Good Friday and two holidays
    less = bars.drop(bars.index[(bars.time >= "2027-02-03 15:00") & (bars.time < "2027-02-03 15:35")])
    gone = vault.missing(less, NEW_VAULT, vault.END)
    assert gone["short"] == ["2027-02-03"] and gone["share"] == pytest.approx(7 / 276 / 67) and not gone["much"]
    day = bars.time.between("2027-02-02 23:00", "2027-02-03 21:55")
    assert vault.missing(bars[~day], NEW_VAULT, vault.END)["much"]  # one of 67 days
    at_five = pd.date_range("2027-02-04 22:00", "2027-02-04 22:55", freq="5min", tz="UTC").as_unit("ns")
    longer = pd.concat([less, bars.iloc[:12].assign(time=at_five)], ignore_index=True).sort_values("time", ignore_index=True)
    got = vault.missing(longer, NEW_VAULT, vault.END)
    assert got["long"] == 1 and got["share"] == gone["share"]  # a day with too many bars does not hide the hole


def test_bars_from_when_gold_is_shut_and_a_few_broken_ones_are_taken_out():
    bars, end = tape("2027-01-03", "2027-04-10"), utc("2027-04-10")
    dead = bars.iloc[:3].assign(time=pd.DatetimeIndex([utc(t) for t in ("2027-01-09 12:00", "2027-01-10 21:55", "2027-02-06 03:00")]).as_unit("ns"))
    got, out = vault.sound(pd.concat([bars, dead], ignore_index=True).sort_values("time", ignore_index=True), NEW_VAULT, end)
    pd.testing.assert_frame_equal(got, bars)
    assert out == dict(when_shut=3, broken=0, leaps=0, jumps=0)
    for many in (1, vault.BROKEN):
        got, out = vault.sound(bars.assign(ask_high=bars.ask_high.where(~bars.index.isin(range(50, 50 + many)), 1.0)), NEW_VAULT, end)
        assert out == dict(when_shut=0, broken=many, leaps=0, jumps=0) and len(got) == len(bars) - many and bars.time[50] not in set(got.time)
    with pytest.raises(ValueError, match="DATA_VAULT_BROKEN 21"):
        vault.sound(bars.assign(ask_high=bars.ask_high.where(~bars.index.isin(range(50, 71)), 1.0)), NEW_VAULT, end)
    cents = bars.assign(**{k: bars[k].round(2) for k in gold.MID[:4]}, **{f"{s}_{k}": (bars[k] + d).round(2) for s, d in (("bid", -0.1), ("ask", 0.11)) for k in gold.MID[:4]})
    assert vault.sound(cents, NEW_VAULT, end)[1]["broken"] == 0  # a middle given in whole cents is half a cent off


def test_a_leap_is_a_fault_and_a_wrong_clock_is_told():
    bars, end = tape("2027-01-03", "2027-04-10"), utc("2027-04-10")
    names = [c for c in bars if c not in ("time", "volume")]
    times = lambda these, much: bars.assign(**{c: bars[c].where(~bars.index.isin(these), much * bars[c]) for c in names})  # noqa: E731  wrong on all sides
    for these in ([400], list(range(400, 412)), list(range(400, 400 + 25 * 11, 25))):  # one, twelve in a row, and eleven that stand alone. The good ones after them are kept
        for much in (1.2, 0.5) + (0.0,) * (len(these) < 12):
            got, out = vault.sound(times(these, much), NEW_VAULT, end)
            assert out == dict(when_shut=0, broken=len(these), leaps=len(these) * (much > 0), jumps=0)
            pd.testing.assert_frame_equal(got, bars.drop(these).reset_index(drop=True))
    with pytest.raises(ValueError, match="DATA_VAULT_BROKEN"):
        vault.sound(times(range(9000, len(bars)), 0.5), NEW_VAULT, end)  # another market from the middle of a day
    monday = int(np.flatnonzero(bars.time.diff() > pd.Timedelta("1D"))[3])
    for first in (monday, monday + 1):  # a real move of that size over a weekend is kept and told, also when the first bar after it is broken
        new = times(range(monday, len(bars)), 1.15)
        new.loc[monday, "ask_high"] = new.ask_high[monday] if first == monday else 1.0
        got, out = vault.sound(new, NEW_VAULT, end)
        assert out == dict(when_shut=0, broken=first - monday, leaps=0, jumps=1) and len(got) == len(bars) - first + monday
    assert vault.clock(bars) == dict(opens_at_six=1.0, closes_at_five=1.0)
    assert vault.clock(bars[~bars.time.between("2027-03-25 21:00", "2027-03-27")]) == dict(opens_at_six=1.0, closes_at_five=pytest.approx(13 / 14))  # shut on Good Friday
    for late in (bars.assign(time=bars.time + pd.Timedelta("5min")), bars.assign(time=bars.time.where(bars.time > "2027-03-14", bars.time + pd.Timedelta("1h")))):
        got = vault.clock(vault.sound(late.drop_duplicates("time"), NEW_VAULT, end + pd.Timedelta("1h"))[0])
        assert min(got.values()) < 0.7


@pytest.mark.parametrize("cut, word", [
    (lambda b: b[b.time >= "2027-01-06"], "CUT_SHORT"),  # the beginning is not there
    (lambda b: b[b.time < "2027-04-01"], "CUT_SHORT"),  # the fetch stopped half way
    (lambda b: b.iloc[[0]], "CUT_SHORT"),
    (lambda b: b[~b.time.between("2027-02-01", "2027-02-14")], "HOLES"),
])
def test_a_file_that_is_not_the_whole_one_is_refused(cut, word, files, tmp_path):
    files("XAU_USD_M5.parquet", cut(tape("2027-01-03", "2027-04-10")).to_parquet(index=False))
    with pytest.raises(ValueError, match=f"DATA_VAULT_{word}"):
        vault.gold()


def test_the_control_counts_and_tells_no_price(files, tmp_path):
    want = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    checked.SHA = {k: v for k, v in checked.SHA.items() if not Path(k).is_relative_to(tmp_path)}  # it is asked before the checksums are written down
    got = vault.control()
    assert got.pop("sha256") == want and got == dict(bars=len(tape("2027-01-03", "2027-04-10")), when_shut=0, broken=0, leaps=0, jumps=0, opens_at_six=1.0, closes_at_five=1.0, days=67, share=0.0, much=False, short=[], long=0, vix=69, events=18, came=18, not_come=0, told_later=0, new_dates=0, other_clock=0, on_weekends=0, fewest_days_between=26)


@pytest.mark.parametrize("fault, word", [
    (lambda b: pd.concat([tape("2026-12-30 20:00", "2026-12-30 20:05"), b], ignore_index=True), "TIMES"),  # one bar of the sealed half-year
    (lambda b: pd.concat([b, tape("2027-04-12", "2027-04-12 00:05")], ignore_index=True), "TIMES"),  # one from after the end
    (lambda b: pd.concat([b.iloc[:5], b.iloc[4:]], ignore_index=True), "TIMES"),
    (lambda b: b.iloc[[1, 0, *range(2, len(b))]].reset_index(drop=True), "TIMES"),
    (lambda b: b.iloc[:0], "TIMES"),
    (lambda b: b.assign(time=b.time + pd.Timedelta("1min")), "CLOCK"),
    (lambda b: b[[c for c in b if c != "ask_low"]], "COLUMNS"),
    (lambda b: b[[*b.columns[1:], "time"]], "COLUMNS"),
    (lambda b: b.assign(volume=b.volume.astype(float)), "COLUMNS"),
])
def test_bars_from_another_time_or_in_another_form_stop_the_reading(fault, word):
    with pytest.raises(ValueError, match=f"DATA_VAULT_{word}"):
        vault.sound(fault(tape("2027-01-03", "2027-04-10")), NEW_VAULT, utc("2027-04-10"))


@pytest.mark.parametrize("fault", [
    lambda b: b.assign(close=b.close.where(b.index != 9)),
    lambda b: b.assign(low=b.low.where(b.index != 9, 0.0)),
    lambda b: b.assign(high=b.high.where(b.index != 9, b.close - 1)),
    lambda b: b.assign(high=b.high.where(b.index != 9, b.ask_high + 50)),  # the middle outside its sides
    lambda b: b.assign(ask_low=b.ask_low.where(b.index != 9, b.ask_high + 1)),
    lambda b: b.assign(volume=b.volume.where(b.index != 9, -1)),
    lambda b: b.assign(**{f"ask_{k}": b[f"ask_{k}"].where(b.index != 9, b[f"ask_{k}"] - 1) for k in gold.MID[:4]}),
    lambda b: b.assign(**{f"{s}_{k}": b[f"{s}_{k}"].where(b.index != 9, b[f"{s}_{k}"] + 0.1) for s in vault.SIDES for k in gold.MID[:4]}),
])
def test_every_kind_of_broken_bar_is_found(fault):
    bars = tape("2027-01-03", "2027-01-16")
    got, out = vault.sound(fault(bars), NEW_VAULT, utc("2027-01-16"))
    assert out["when_shut"] == 0 and out["broken"] == 1
    pd.testing.assert_frame_equal(got, bars.drop(9).reset_index(drop=True))


def test_the_checks_hold_for_the_old_bars():
    bars = tape("2026-01-02", "2026-03-01")
    vault.whole(vault.sound(bars, utc("2026-01-01"), utc("2026-03-01"))[0], utc("2026-01-01"), utc("2026-02-28"))
    with pytest.raises(ValueError, match="DATA_VAULT_TIMES"):
        vault.sound(bars, NEW_VAULT, vault.END)


def test_vix_is_known_at_five_and_of_these_days_alone(files):
    v = vault.vix()
    assert len(v) == 69 and v.index[0] == utc("2027-01-04 22:00") and v.index[-1] == utc("2027-04-09 21:00") and v.eq(15.5).all()  # winter and summer
    assert pd.Timestamp("2027-03-26 17:00", tz=ZONE) not in v.index  # Good Friday had none
    head, line = "observation_date,VIXCLS\n", [f"{d:%Y-%m-%d},15.5\n" for d in pd.bdate_range("2027-01-04", "2027-04-09")]
    for wrong in ([*line, "2027-04-10,15.5\n"], ["2026-12-31,15.5\n", *line], [*line[:-1], "2027-04-09,15.5,1\n"]):
        with pytest.raises(ValueError, match="DATA_VAULT_VIX_DAYS"):
            vault.daily(head + "".join(wrong), NEW_VAULT, vault.END)
    for other in ("", "observation_date,DFII10\n", line[0]):
        with pytest.raises(ValueError, match="DATA_VAULT_VIX_HEAD"):
            vault.daily(other + "".join(line), NEW_VAULT, vault.END)
    for wrong in (line[:-8], line[:20] + line[28:], line[::-1], [line[0], *line], [*line[:-1], "2027-04-09,-1\n"]):
        with pytest.raises(ValueError, match="DATA_VAULT_VIX"):
            vault.daily(head + "".join(wrong), NEW_VAULT, vault.END)


def test_the_releases_of_2027_are_those_that_were_published():
    due = planned()
    ny = due.release_utc.dt.tz_convert(ZONE)
    assert len(due) == 67 and due.event.value_counts().to_dict() == dict(nfp=12, cpi=12, ppi=12, retail=12, gdp=12, fomc=7) and (due.release_utc < "2027-07-01").sum() == 34
    assert set(ny[due.event != "fomc"].dt.strftime("%H:%M")) == {"08:30"} and ny[due.event == "fomc"].dt.strftime("%m-%d %H:%M").tolist() == [f"{d} 14:00" for d in ("01-27", "03-17", "04-28", "06-09", "07-28", "09-15", "11-17")]
    assert (ny.dt.dayofweek < 5).all()


def test_a_release_of_2027_is_seen_coming(files):
    """The old plans end at the seal. Used for 2027 they would never see a release before it came."""
    plans = vault.plans()
    assert set(plans.columns) == set(outside.plans().columns) and (plans.release_utc < SEALED_FROM).sum() == len(outside.plans()) and not plans.release_utc.between(SEALED_FROM, NEW_VAULT).any()
    at = pd.DatetimeIndex([utc(t) for t in ("2027-01-04 00:00", "2027-01-08 13:00", "2027-01-08 13:30", "2027-01-08 13:35")]).as_unit("ns").asi8
    x = pd.DataFrame(unrest.calendar(at, plans, np.full(4, 60.0)))
    assert x.to_nfp.tolist() == [4320, 30, 0, 4320] and x.since_nfp.iloc[-1] == 5 and not x.isna().any().any() and x.soon.tolist() == [0, 1, 1, 0]
    blind = pd.DataFrame(unrest.calendar(at, plans.assign(seen_to=SEALED_FROM), np.full(4, 60.0)))
    assert blind.to_nfp.iloc[1] == 4320 and blind.soon.iloc[1] == 0


def test_releases_that_were_moved_or_hidden(files):
    """Called off with its day, a new date told the day before, and one that was hidden for a while."""
    rows = planned()
    moved = rows[(rows.event == "cpi") & (rows.release_utc < "2027-03-01")]
    one = moved.iloc[[1]]
    off, new = one.assign(came=False, seen_to=utc("2027-02-05")), one.assign(release_utc=utc("2027-02-18 13:30"), known_from=utc("2027-02-06"))
    hidden = moved.iloc[[0]]
    parts = [hidden.assign(seen_to=utc("2027-01-06")), hidden.assign(known_from=utc("2027-01-09"))]
    rest = rows[(rows.release_utc < vault.END) & ~rows.index.isin(moved.index[:2])]
    good = pd.concat([rest, off, new, *parts], ignore_index=True)
    assert len(vault.joined(good, NEW_VAULT, vault.END)) == len(outside.plans()) + len(good)
    told_as_it_came = vault.joined(pd.concat([rest, off, new.assign(known_from=new.release_utc), *parts], ignore_index=True), NEW_VAULT, vault.END)  # nobody knows when it was told
    at = pd.DatetimeIndex([utc("2027-02-18 13:25"), utc("2027-02-18 13:30")]).as_unit("ns").asi8
    x = pd.DataFrame(unrest.calendar(at, told_as_it_came, np.full(2, 60.0)))
    assert x.to_cpi.tolist() == [4320, 0]
    for wrong, word in (((rest, off, new, parts[0]), "RELEASE_NOBODY_SAW"), ((rest, off, new.assign(known_from=new.release_utc + pd.Timedelta("1min"))), "EVENT_TIMES"), ((rest, rest), "EVENT_TWICE"), ((rest, one, off), "EVENT_TWICE"), ((rest, parts[0], parts[1].assign(came=False)), "EVENT_TWICE"), ((rest, one.assign(release_utc=utc("2026-12-10 13:30"))), "EVENT_TIMES"), ((rest[rest.event != "gdp"],), "EVENTS")):
        with pytest.raises(ValueError, match=f"DATA_VAULT_{word}"):
            vault.joined(pd.concat(wrong, ignore_index=True), NEW_VAULT, vault.END)


def test_the_calendar_must_be_the_whole_one():
    good = calendar()
    vault.settled(good)
    assert len(vault.joined(good, NEW_VAULT, vault.END)) == len(outside.plans()) + 67 + len(LATER_ONES)
    off = good.assign(came=good.event != "ppi", seen_to=good.seen_to.where(good.event != "ppi", utc("2026-12-01")))
    vault.settled(off)  # what was called off is still in the list
    an_hour = good.assign(release_utc=good.release_utc.where(good.release_utc != utc("2028-07-07 12:30"), utc("2028-07-07 13:30")))
    assert (an_hour.release_utc != good.release_utc).sum() == 1
    for wrong, word in ((planned(), "EVENTS_LOST 1"), (good.drop(5), "EVENTS_LOST 1"), (good[(good.release_utc < "2028-03-01")], "EVENTS_OF_2028"), (good[(good.release_utc < "2028-01-01") | (good.event != "gdp")], "EVENTS_OF_2028"), (an_hour, "EVENT_CLOCK")):
        with pytest.raises(ValueError, match=f"DATA_VAULT_{word}"):
            vault.settled(wrong)
    with pytest.MonkeyPatch.context() as patch:  # summer time for good from November 2027: the numbers come at 08:30 as before, one hour earlier in UTC
        patch.setattr(vault, "NEW_YORK", "Etc/GMT+4")
        later = good.release_utc.dt.strftime("%H:%M").isin(["13:30", "19:00"])
        always = good.assign(release_utc=good.release_utc.where(~later, good.release_utc - pd.Timedelta("1h")))
        vault.settled(always)
        with pytest.raises(ValueError, match="DATA_VAULT_EVENT_CLOCK"):
            vault.settled(good)
    vault.settled(an_hour.assign(known_from=an_hour.known_from.where(an_hour.release_utc == good.release_utc, utc("2028-07-06"))))  # told by itself that it would come an hour later
    assert hashlib.sha256(RELEASES.read_bytes()).hexdigest() == vault.PUBLISHED_SHA and vault.PUBLISHED == RELEASES


def test_the_calendar_is_asked_about_by_itself_and_before_the_day(tmp_path):
    """It holds no price. The file is written as the plan says."""
    path = tmp_path / "EVENTS.csv"
    calendar().to_csv(path, index=False)
    assert path.read_text().splitlines()[1] == "2027-01-08 13:30:00+00:00,nfp,1990-01-01 00:00:00+00:00,2028-09-05 00:00:00+00:00,True"
    got = subprocess.run([sys.executable, "-m", "gx1.data.vault", "--calendar", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert got.returncode == 0 and json.loads(got.stdout) == dict(events=112, came=112, not_come=0, told_later=0, new_dates=0, other_clock=0, on_weekends=int((calendar().release_utc.dt.tz_convert(ZONE).dt.dayofweek > 4).sum()), fewest_days_between=26), got.stderr  # the invented days of 2028 fall on a weekend now and then
    planned().to_csv(path, index=False)
    got = subprocess.run([sys.executable, "-m", "gx1.data.vault", "--calendar", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert got.returncode != 0 and "DATA_VAULT_EVENTS_LOST 1" in got.stderr
    if pd.Timestamp.now(tz="UTC") < vault.OPENS:
        got = subprocess.run([sys.executable, "-m", "gx1.data.vault"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert got.returncode != 0 and "DATA_VAULT_OPENS 2028-09-09" in got.stderr


def test_days_with_and_without_a_clock_are_read_alike():
    """Mixed in one column they came out as words, and the check of the clock was asked nothing."""
    good = calendar()
    written = good.assign(known_from="1990-01-01", seen_to="2028-09-05")
    mixed = written.assign(known_from=["1990-01-01 00:00:00+00:00", *written.known_from[1:]], seen_to=["2028-09-05T00:00:00Z", *written.seen_to[1:]])
    for rows in (written, mixed, written.assign(release_utc=good.release_utc.dt.strftime("%Y-%m-%d %H:%M"))):
        pd.testing.assert_frame_equal(vault._events(rows.to_csv(index=False).encode()), vault._events(good.to_csv(index=False).encode()))
        an_hour = rows.assign(release_utc=[t.replace("2028-05-12 12:30", "2028-05-12 13:30") for t in rows.release_utc.astype(str)])
        assert (an_hour.release_utc != rows.release_utc.astype(str)).sum() == 1
        with pytest.raises(ValueError, match="DATA_VAULT_EVENT_CLOCK"):
            vault._events(an_hour.to_csv(index=False).encode())
    twice = good.assign(release_utc=good.release_utc.where(good.release_utc != utc("2027-06-10 12:30"), good.release_utc))
    moved = pd.concat([twice, good[(good.event == "cpi")].iloc[[4]].assign(release_utc=lambda d: d.release_utc + pd.Timedelta("8D"), known_from=utc("2027-05-10"))], ignore_index=True)  # marked as come on both days
    got = vault.calendar(moved.to_csv(index=False).encode())
    assert got["fewest_days_between"] == 8 and (got["new_dates"], got["not_come"], got["other_clock"]) == (1, 0, 0)
    moved.loc[len(moved) - 1, "release_utc"] += pd.Timedelta("1h")
    assert vault.calendar(moved.to_csv(index=False).encode())["other_clock"] == 1
    early = written.assign(release_utc=[t.replace("2028-05-12 12:30", "2028-05-12 13:30") for t in written.release_utc.astype(str)], known_from="1989-12-31")
    with pytest.raises(ValueError, match="DATA_VAULT_EVENT_CLOCK"):  # a day before the usual one is no way round
        vault._events(early.to_csv(index=False).encode())


def test_quiet_days():
    days = vault.quiet(pd.Timestamp("2027-01-01"), pd.Timestamp("2028-09-01"))
    for d in ("2027-01-01", "2027-01-18", "2027-03-26", "2027-07-05", "2027-11-25", "2027-11-26", "2027-12-24", "2028-04-14", "2028-07-04"):
        assert pd.Timestamp(d) in days, d
    for d in ("2027-01-04", "2027-03-25", "2027-11-24", "2028-04-17", "2028-06-20"):
        assert pd.Timestamp(d) not in days, d
