"""Files with another checksum are refused, nothing from 1 July 2026 is read, and the gold bars hold no dead weekends."""

import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.data import NEW_VAULT, SEALED_FROM, checked, gold, outside, until

HERE = pytest.mark.skipif(not checked.GOLD.is_dir(), reason="the price files are not on this computer")


def test_the_locked_dates():
    assert SEALED_FROM == pd.Timestamp("2026-07-01", tz="UTC") and NEW_VAULT == pd.Timestamp("2027-01-01", tz="UTC")
    assert until("2026-07-01") == SEALED_FROM == until(SEALED_FROM)
    for late in ("2026-07-02", "2026-12-31", "2027-02-01"):
        with pytest.raises(ValueError, match="SEALED_PRICES"):
            until(late)
        with pytest.raises(ValueError, match="SEALED_PRICES"):
            gold.load(late)


def test_a_changed_or_unknown_file_is_refused(tmp_path, monkeypatch):
    f = tmp_path / "events.csv"
    f.write_text("release_utc,event\n2020-01-01 13:30:00+00:00,cpi\n")
    with pytest.raises(ValueError, match="NO_CHECKSUM"):
        checked.raw(f)
    monkeypatch.setitem(checked.SHA, f, hashlib.sha256(f.read_bytes()).hexdigest())
    assert checked.raw(f) == f.read_bytes()
    f.write_text(f.read_text().replace("13:30", "13:31"))
    with pytest.raises(ValueError, match="FILE_CHANGED"):
        checked.raw(f)


def test_every_reader_of_an_outside_file_goes_through_the_check(monkeypatch):
    """One wrong digit in the table and nothing is read."""
    from gx1.features import market_panel_v1, outside_markets_v1
    from gx1.gbdt import data
    from gx1.setups import leads, macro, rate_agreement

    seen, bars = [], pd.DataFrame(dict(time=[], close=[]))
    monkeypatch.setattr(checked, "raw", lambda path, sha=None: seen.append((path, sha or checked.SHA.get(path))) or (_ for _ in ()).throw(ValueError("stopped")))
    for read in (lambda: leads.outside("USB10Y_USD"), lambda: leads.outside("XAG_USD"), leads.euro, lambda: rate_agreement.notes("2026-07-01"), macro.calendar, outside.events, gold.load,
                 lambda: outside_markets_v1.load("USB10Y_USD"), lambda: market_panel_v1.load("USB10Y_USD"), lambda: data.others(bars)):
        with pytest.raises(ValueError, match="stopped"):
            read()
    assert len(seen) == 10 and all(sha for _, sha in seen)


def test_nothing_reads_an_outside_folder_behind_the_check():
    """Only gx1/data knows where the files lie. A tool that fetches or builds them once may write there."""
    root = Path(__file__).resolve().parents[1] / "gx1"
    for part in ("features", "gbdt", "setups", "judge", "labels", "studies"):
        for f in (root / part).rglob("*.py"):
            assert not re.search(r"read_parquet\([^)]*(PANEL|OUTSIDE|NOTES|EURO|GX1_DATA)", f.read_text()), f


def test_the_two_tapes_join_without_weekends_and_without_overlap():
    old = pd.DataFrame(dict(time=pd.date_range("2009-05-29", "2009-06-02", freq="1h", tz="UTC"), n=0))
    clean = pd.DataFrame(dict(time=pd.date_range("2009-06-01", periods=30, freq="1h", tz="UTC"), n=1))
    both = gold.joined(old, clean)
    assert both.time.is_unique and both.time.is_monotonic_increasing and (both.n == (both.time >= "2009-06-01")).all()
    weekend = both.time[both.n == 0]
    assert not scheduled_weekly_closure_mask(both.time).any() and weekend.max() == pd.Timestamp("2009-05-31 23:00", tz="UTC") and pd.Timestamp("2009-05-30 12:00", tz="UTC") not in set(weekend)


@HERE
def test_the_gold_bars():
    bars = gold.load()
    assert bars.time.iloc[0] < pd.Timestamp("2006-04-01", tz="UTC") and pd.Timestamp("2026-06-30", tz="UTC") < bars.time.iloc[-1] < SEALED_FROM
    assert bars.time.is_unique and bars.time.is_monotonic_increasing and not scheduled_weekly_closure_mask(bars.time).any()
    assert list(bars.columns) == list(gold.COLUMNS) and np.isfinite(bars.drop(columns="time").to_numpy(float)).all()
    late = gold.load("2016-01-01", "2010-01-01")
    pd.testing.assert_frame_equal(late, bars[(bars.time >= "2010-01-01") & (bars.time < "2016-01-01")].reset_index(drop=True))


@HERE
def test_stored_rows_find_the_same_bar_again():
    from gx1.gbdt import data
    from gx1.scripts import run_selective_direction_v1 as run

    old, bars = run.load_tape(), gold.load("2013-01-01")
    rows = np.flatnonzero(old.time < pd.Timestamp("2013-06-01", tz="UTC"))[::7]
    now, there = data.same_bars(rows, bars)
    assert (old.time.to_numpy()[rows[there]] == bars.time.to_numpy()[now[there]]).all()
    np.testing.assert_array_equal(old.close.to_numpy()[rows[there]], bars.close.to_numpy()[now[there]])
    gone = old.time.iloc[rows[~there]]
    assert (scheduled_weekly_closure_mask(gone) | (gone >= pd.Timestamp("2013-01-01", tz="UTC")).to_numpy()).all() and scheduled_weekly_closure_mask(gone).any()


def test_code_that_changed_after_the_run_began_is_not_written_down(monkeypatch):
    from gx1.gbdt import evaluate

    names = checked.code()
    assert {"data/checked.py", "gbdt/evaluate.py"} <= set(names) and checked.code(evaluate) == {"gbdt/evaluate.py": names["gbdt/evaluate.py"]}
    monkeypatch.setattr(checked, "BEGAN", 0.0)
    with pytest.raises(ValueError, match="CODE_CHANGED_WHILE_RUNNING"):
        checked.code()


@HERE
def test_the_outside_files():
    note, e = outside.notes(), outside.events()
    assert note.index[0] < pd.Timestamp("2011-12-01", tz="UTC") and note.index[-1] <= SEALED_FROM and np.isfinite(note).all()
    assert e.event.value_counts().to_dict() == dict(retail=205, gdp=203, nfp=204, ppi=204, cpi=204, fomc=107) and e.release_utc.max() < SEALED_FROM
    days = {k: set(g.release_utc.dt.strftime("%Y-%m-%d")) for k, g in e.groupby("event")}
    assert {"2009-08-27", "2013-11-07", "2014-09-26", "2021-08-26", "2021-09-30"} <= days["gdp"] and not {"2014-09-17", "2016-09-08", "2023-11-17"} & days["gdp"] and "2023-04-24" not in days["retail"]
    assert e.release_utc[(e.event == "fomc") & (e.release_utc.dt.year == 2013)].iloc[0] == pd.Timestamp("2013-01-30 19:15", tz="UTC")
    by_month = e.groupby(["event", e.release_utc.dt.strftime("%Y-%m")]).size().unstack(0)
    assert set(by_month.index[by_month.retail > 1]) == {"2019-04", "2026-04"} and set(by_month.index[by_month.gdp > 1]) == {"2013-12", "2026-04"}  # moved by shutdowns


@HERE
def test_the_plans_are_those_of_their_own_time():
    """While the state was shut nobody knew when the numbers would come."""
    from gx1.features.regime_macro import minutes_to_and_from

    def one(now):
        after, before = minutes_to_and_from([pd.Timestamp(now, tz="UTC")], outside.plans(), outside.UNSURE)
        return None if np.isnan(after[0]) else str(pd.Timestamp(now) + pd.Timedelta(minutes=round(after[0])))[:16], str(pd.Timestamp(now) - pd.Timedelta(minutes=round(before[0])))[:16]

    assert one("2025-09-26 10:00") == ("2025-10-03 12:30", "2025-09-25 12:30") and one("2025-10-01 03:55")[0] == "2025-10-03 12:30"
    for shut in ("2025-10-01 04:00", "2025-10-02 10:00", "2025-10-12 23:00", "2025-11-05 10:00", "2025-11-21 23:55", "2013-10-01 04:00", "2013-10-16 12:00", "2018-01-22 12:00", "2019-01-16 12:00", "2019-01-30 12:00", "2026-02-02 10:00", "2026-02-04 23:55"):
        assert one(shut)[0] is None, shut
    assert one("2025-10-12 23:00")[1] == "2025-09-25 12:30" and one("2025-11-05 10:00")[1] == "2025-10-29 18:00"  # the last one is known all the time
    assert one("2025-11-22 00:00")[0] == "2025-11-25 13:30" and one("2013-09-27 10:00")[0] == "2013-10-04 12:30" and one("2013-10-18 10:00")[0] == "2013-10-22 12:30"
    assert one("2018-01-23 00:00")[0] == "2018-01-26 13:30" and one("2019-01-15 13:25")[0] == "2019-01-15 13:30" and one("2019-01-31 00:00")[0] == "2019-02-01 13:30"
    assert one("2026-01-30 20:00")[0] == "2026-02-06 13:30" and one("2026-02-05 00:00")[0] == "2026-02-10 13:30" and one("2026-02-10 14:00")[0] == "2026-02-11 13:30"


@HERE
def test_no_wait_for_news_is_longer_than_the_plans_were():
    """A long wait that no plan showed would tell how long a shutdown lasted."""
    from gx1.features.regime_macro import minutes_to_and_from

    hours = pd.date_range("2013-01-31", "2026-06-20", freq="h", tz="UTC")
    after, _ = minutes_to_and_from(hours, outside.plans(), outside.UNSURE)
    assert np.nanmax(after) / 1440 < 23 and 0.01 < np.isnan(after).mean() < 0.025
