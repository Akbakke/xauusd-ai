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
    for read in (lambda: leads.outside("USB10Y_USD"), lambda: leads.outside("XAG_USD"), leads.euro, lambda: rate_agreement.notes("2026-07-01"), macro.calendar, outside.events, outside.yen, gold.load,
                 lambda: outside_markets_v1.load("USB10Y_USD"), lambda: market_panel_v1.load("USB10Y_USD"), lambda: data.others(bars)):
        with pytest.raises(ValueError, match="stopped"):
            read()
    assert len(seen) == 11 and all(sha for _, sha in seen)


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
def test_the_two_yen_files_join_without_overlap_and_without_weekends():
    """The old file ends with the bar that the new one goes on from. 2026 has a close at the end of nearly every gold bar, and so has 2012."""
    yen = outside.yen()
    opened = (yen.index - outside.FIVE).tz_convert("America/New_York")
    minute = opened.dayofweek * 1440 + opened.hour * 60 + opened.minute
    assert yen.index.is_unique and yen.index.is_monotonic_increasing and np.isfinite(yen).all() and yen.index[0] < pd.Timestamp("2005-01-04", tz="UTC") and yen.index[-1] <= SEALED_FROM
    assert not ((minute >= 4 * 1440 + 17 * 60) & (minute < 6 * 1440 + 17 * 60)).any() and (minute == 6 * 1440 + 17 * 60).sum() > 800
    seam = pd.Timestamp("2015-10-01", tz="UTC")
    assert {seam, seam + outside.FIVE} <= set(yen.index) and abs(yen[seam + outside.FIVE] - yen[seam]) < 0.002
    pd.testing.assert_series_equal(yen[yen.index > "2026-06-01"], outside.five_minute("USD_JPY")[lambda s: s.index > "2026-06-01"])


@HERE
def test_the_plans_are_those_of_their_own_time():
    """While an office was shut nobody knew when its numbers would come. The Fed kept its dates, and so did the offices that had money."""
    from gx1.features.regime_macro import minutes_to_and_from

    def one(now):
        after, before = minutes_to_and_from([pd.Timestamp(now, tz="UTC")], outside.plans())
        return None if np.isnan(after[0]) else str(pd.Timestamp(now) + pd.Timedelta(minutes=round(after[0])))[:16], str(pd.Timestamp(now) - pd.Timedelta(minutes=round(before[0])))[:16]

    assert one("2025-09-26 10:00") == ("2025-10-03 12:30", "2025-09-25 12:30") and one("2025-10-01 03:55")[0] == "2025-10-03 12:30"
    known = {"2010-02-08 10:00": "2010-02-11 13:30", "2010-02-10 23:55": "2010-02-11 13:30", "2010-02-11 00:00": "2010-02-12 13:30",  # snow
             "2013-10-01 04:00": "2013-10-30 18:00", "2013-10-16 12:00": "2013-10-30 18:00", "2018-01-22 12:00": "2018-01-31 19:00",
             "2019-01-16 12:00": "2019-01-30 19:00", "2019-01-30 19:05": "2019-02-01 13:30",  # jobs and prices kept their dates
             "2025-10-01 04:00": "2025-10-29 18:00", "2025-10-10 20:00": "2025-10-29 18:00", "2025-10-11 00:00": "2025-10-24 12:30", "2025-10-24 13:00": "2025-10-29 18:00",
             "2025-11-05 10:00": "2025-12-10 19:00", "2025-11-14 23:55": "2025-12-10 19:00", "2025-11-15 00:00": "2025-11-20 13:30", "2025-11-21 23:55": "2025-12-10 19:00",
             "2026-01-31 05:00": "2026-02-10 13:30", "2026-02-04 23:55": "2026-02-10 13:30"}  # retail sales: that office had money
    for now, due in known.items():
        assert one(now)[0] == due, (now, one(now)[0])
    assert one("2025-10-12 23:00")[1] == "2025-09-25 12:30" and one("2025-11-05 10:00")[1] == "2025-10-29 18:00"  # the last one is known all the time
    assert one("2025-11-22 00:00")[0] == "2025-11-25 13:30" and one("2013-09-27 10:00")[0] == "2013-10-04 12:30" and one("2013-10-18 10:00")[0] == "2013-10-22 12:30"
    assert one("2018-01-23 00:00")[0] == "2018-01-26 13:30" and one("2019-01-15 13:25")[0] == "2019-01-15 13:30" and one("2019-01-31 00:00")[0] == "2019-02-01 13:30"
    assert one("2026-01-30 20:00")[0] == "2026-02-06 13:30" and one("2026-02-05 00:00")[0] == "2026-02-10 13:30" and one("2026-02-10 14:00")[0] == "2026-02-11 13:30"


@HERE
def test_no_wait_for_news_tells_how_long_a_shutdown_lasted():
    """A wait longer than usual is one that everybody could see then: to the next Fed meeting, with no other date in the plans."""
    from gx1.features.regime_macro import minutes_to_and_from

    hours, plan = pd.date_range("2013-01-31", "2026-06-20", freq="h", tz="UTC"), outside.plans()
    after, _ = minutes_to_and_from(hours, plan)
    fed = set(plan.release_utc[plan.event == "fomc"])
    long = np.flatnonzero(after / 1440 > 23)
    assert not np.isnan(after).any() and after.max() / 1440 <= 42 and len(long) and set((hours[long] + pd.to_timedelta(after[long].round(), unit="min"))) <= fed
    assert set(hours[long].strftime("%Y-%m")) == {"2013-10", "2025-10", "2025-11"}


@HERE
def test_no_date_is_used_before_it_was_told():
    plan = outside.plans()
    for (event, due), told in outside.TOLD.items():
        rows = plan[(plan.event == event) & (plan.release_utc == pd.Timestamp(due, tz="UTC"))]
        assert len(rows) == 1 and rows.came.all() and rows.known_from.iloc[0] == pd.Timestamp(told, tz="UTC") < pd.Timestamp(due, tz="UTC")
    for first, told, whose in outside.UNSURE:
        a, b = (pd.Timestamp(t, tz="UTC") for t in (first, told))
        waiting = plan[plan.event.isin(whose) & (plan.release_utc > a) & (plan.known_from <= a) & (plan.seen_to > a)]
        assert waiting.empty, (first, waiting)
    e = outside.events()
    pd.testing.assert_frame_equal(plan[plan.came][["release_utc", "event"]].drop_duplicates(ignore_index=True), e)


def test_older_tools_stop_at_the_seal(tmp_path):
    """They are told which file or end date to use, so they must refuse a later one before any price is read."""
    from gx1.features import entry_model_native_feature_layers_v1 as layers
    from gx1.scripts import fit_volatility_squeeze_artifacts_v1 as squeeze, materialize_build_canonical_features_v1 as basics, research_ta_campaign_v1 as campaign

    def file(last, name):
        path = tmp_path / name / "year=2026" / "part-000.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame(dict(time=pd.date_range(end=last, periods=4, freq="5min", tz="UTC"), open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0)).to_parquet(path, index=False)
        return path

    good, bad = file("2026-06-30 23:55", "good"), file("2026-07-01 00:00", "bad")
    assert checked.before_seal(good) == good and len(squeeze._read_ohlcv(good)) == len(basics.load_m5_tape(good.parents[1])) == 4
    for read in (checked.before_seal, squeeze._read_ohlcv, lambda p: basics.load_m5_tape(p.parents[1]), lambda p: layers._read_v29_price_source(p, context="X")):
        with pytest.raises(ValueError, match="SEALED_PRICES"):
            read(bad)
    assert campaign.sealed_period_read_end({"test_seal_utc": "2026-07-01T00:00:00Z"}) == SEALED_FROM
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        campaign.sealed_period_read_end({"test_seal_utc": "2026-08-01T00:00:00Z"})
    root = Path(checked.__file__).parents[1]
    for name in ("scripts/prebuild_multi_tf_cache_v4.py", "scripts/augment_forward_outcome_v2.py", "contracts/xau_tape_provenance_v1.py"):  # the read is deep inside a long job
        text = (root / name).read_text()
        assert "read_parquet(before_seal(" in text and "read_parquet(part)" not in text


def test_the_pattern_tool_stops_at_the_seal(tmp_path):
    from gx1.scripts import research_entry_pattern_primitives_v1 as pattern

    part = tmp_path / "year=2026" / "part-000.parquet"
    part.parent.mkdir()
    (tmp_path / "MANIFEST.json").write_text("{}")
    pd.DataFrame(dict(time=pd.date_range("2026-06-30 23:00", periods=24, freq="5min", tz="UTC"), **{k: 1.0 for k in ("open", "high", "low", "close", "volume", "bid_close", "ask_close")})).to_parquet(part, index=False)
    assert pattern.load_tape_ohlcv(tmp_path, truncate_before=SEALED_FROM).time.max() == pd.Timestamp("2026-06-30 23:55", tz="UTC")
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        pattern.load_tape_ohlcv(tmp_path, truncate_before=pd.Timestamp("2026-07-01 00:05", tz="UTC"))


def test_positions_and_ticks_from_the_seal_on_are_not_read(tmp_path, monkeypatch):
    import json

    from gx1.scripts import research_ta_campaign_v1 as campaign

    def positions(day):
        return ("<pre>GOLD - COMMODITY EXCHANGE INC.   Code-088691\nFUTURES ONLY POSITIONS AS OF " + day + " |\n NON-COMMERCIAL | COMMERCIAL | TOTAL | POSITIONS\n"
                " LONG | SHORT | SPREADS | LONG | SHORT | LONG | SHORT | LONG | SHORT\n(CONTRACTS OF 100 TROY OUNCES)  OPEN INTEREST:  1,000\nCOMMITMENTS\n"
                " 500 100 100 300 700 900 900 100 100\n</pre>").encode()
    assert campaign.parse_cot_gold_snapshot(positions("06/30/26")).observation_date[0] == "2026-06-30"
    with pytest.raises(RuntimeError, match="SEALED_PRICES"):
        campaign.parse_cot_gold_snapshot(positions("07/07/26"))

    opened = []
    monkeypatch.setattr(campaign, "decode_dukascopy_bi5", lambda raw: opened.append(raw) or np.array([[1.0, 2000.2, 2000.0, 1.0, 1.0]]))
    (tmp_path / "spec.json").write_text("{}")
    for month, ok in (("05", True), ("06", False), ("07", False)):
        path = tmp_path / "XAUUSD/2026" / month / "14/13h_ticks.bi5"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        spec = dict(output_directory=str(tmp_path / f"out{month}"), files=[dict(path=str(path), bytes=1, sha256=hashlib.sha256(b"x").hexdigest())], format_reference="none")
        if ok:
            assert campaign.audit_dukascopy_cache(spec, tmp_path / "spec.json")["structurally_valid_files"] == 1 and len(opened) == 1
        else:
            with pytest.raises(RuntimeError, match="SEALED_PRICES"):
                campaign.audit_dukascopy_cache(spec, tmp_path / "spec.json")
            assert len(opened) == 1 and json.loads((tmp_path / f"out{month}/TERMINAL.json").read_text())["status"] == "FAILED"


def test_a_tape_that_goes_past_the_seal_is_not_unpacked(tmp_path, monkeypatch):
    import json

    from gx1.contracts import xau_tape_provenance_v1 as tape
    from tests.test_oanda_backfill_vedtak_gate import materialize_native_xau_test_bundle

    root = tmp_path / "native"
    materialize_native_xau_test_bundle(root, timeframe="M5")
    page, unpacked, decode = root / "MANIFEST.json", [], tape._decode_source_chunk
    monkeypatch.setattr(tape, "_decode_source_chunk", lambda *a, **k: unpacked.append(1) or decode(*a, **k))
    tape.canonical_xau_source_descriptor_v1(root, timeframe="M5")
    assert unpacked
    unpacked.clear()
    page.write_text(json.dumps({**json.loads(page.read_text()), "requested_end_utc_exclusive": "2026-07-02T00:00:00+00:00"}))
    for read in (tape.canonical_xau_source_descriptor_v1, lambda p, timeframe: tape.validate_canonical_native_source_bundle(p, timeframe=timeframe, expected_declared_root=p)):
        with pytest.raises(ValueError, match="SEALED_PRICES"):
            read(root, timeframe="M5")
    assert not unpacked


def test_daily_files_that_were_fetched_whole_are_cut_before_use(tmp_path, monkeypatch):
    from gx1.scripts import research_ta_campaign_v1 as campaign

    days = pd.DatetimeIndex(["2026-06-29", "2026-06-30", "2026-07-01", "2026-07-02"])
    def put(name, header, rows):
        (tmp_path / name).write_text("\n".join([header, *rows]) + "\n")
        return dict(item=name, raw_path=str(tmp_path / name))
    files = [put("TREASURY_NOMINAL_2026", "Date,2 Yr,10 Yr", [f"{d:%m/%d/%Y},4.0,4.5" for d in days]), put("TREASURY_REAL_2026", "Date,10 YR", [f"{d:%m/%d/%Y},2.0" for d in days]),
             put("VIX_HISTORY", "DATE,OPEN,HIGH,LOW,CLOSE", [f"{d:%m/%d/%Y},15,15,15,{15 if d < campaign.SEALED_DAY else 'unread'}" for d in days]),
             put("GLD", "Date,Total Net Asset Value Tonnes in the Trust as at 4.15 p.m. NYT", [f"{d:%d-%b-%Y},900.0" for d in days]),
             put("H10", "Time Period,JRXWTFB_N.B", [f"{d:%Y-%m-%d},120.0" for d in days])]
    monkeypatch.setattr(campaign, "_retrieval_records", lambda binding, start: [r for r in files if r["item"].startswith(start)])
    for table in (campaign.parse_treasury_yields({}), campaign.parse_vix_history({}), campaign.parse_gld_archive_csv({}, "GLD"), campaign.parse_fed_h10_broad_index({}, "H10")):
        assert list(table.Date) == list(days[:2])
    page = "SPDR Gold Shares (New York Stock Exchange Arca)\nDate,Total Net Asset Value Tonnes in the Trust as at 4.15 p.m. NYT\n" + "\n".join(f"{d:%d-%b-%Y},900.0" for d in days)
    assert list(campaign.parse_gld_holdings_snapshot(page.encode()).observation_date) == ["2026-06-29", "2026-06-30"]
    rate = dict(series="DFF", start_date="2026-06-29")
    assert len(campaign.funding_dates({**rate, "end_date": "2026-06-30"})) == 2
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        campaign.funding_dates({**rate, "end_date": "2026-07-01"})
    late = {"test_seal_utc": "2026-08-01T00:00:00Z", "drivers": {}, "dollar": {}}
    for build in (campaign.build_driver_components, campaign.build_dollar_components):
        with pytest.raises(ValueError, match="SEALED_PRICES"):
            build(late)
