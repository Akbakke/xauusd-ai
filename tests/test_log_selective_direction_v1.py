"""The forward log reads one price series, never repeats a forecast and never fills in a missed one."""

import io
from pathlib import Path
import urllib.error

import pandas as pd
import pytest

from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import log_selective_direction_v1 as log
from gx1.scripts import run_selective_direction_v1 as run
from tests.test_native_m5_selective_direction_v1 import bars, frozen, known


def body(frame, forming=False):
    candles = [dict(complete=True, time=r.time.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"), volume=int(r.volume),
                    mid=dict(o=repr(r.open), h=repr(r.high), l=repr(r.low), c=repr(r.close))) for r in frame.itertuples()]
    if forming:
        candles[-1]["complete"] = False
    return dict(instrument="XAU_USD", granularity="M5", candles=candles)


@pytest.fixture
def market():
    """1000 tape bars up to the end of June, then 200 later bars."""
    full = bars(1200, start="2026-06-27 12:40")
    assert full.time.iloc[999] == pd.Timestamp("2026-06-30 23:55", tz="UTC")
    return full, full.iloc[:1000].reset_index(drop=True)


def runner(tmp_path, full, tape, root):
    calls = []

    def at(cut, seconds=15):
        def fetch(start, token):
            calls.append(start)
            now = full.iloc[:cut]
            return now[now.time >= start].reset_index(drop=True)

        moment = known(full.iloc[:cut]) + seconds * 10**9
        return log.step(tmp_path, root, tape, "secret", fetch=fetch, now_ns=lambda: moment, sleep=lambda s: None)

    return at, calls


def test_first_run_then_next_bar_then_gap(tmp_path, market):
    full, tape = market
    at, calls = runner(tmp_path, full, tape, frozen(tmp_path / "m"))
    assert at(1100)["result"] == "LOGGED" and at(1100, 40)["result"] == "ALREADY_LOGGED"
    assert at(1101)["forecasts"] == 2 and at(1110)["forecasts"] == 3  # nine missed bars stay missed
    entries, _ = run.read_log(tmp_path / "LOG.jsonl")
    assert [e["known_ns"] for e in entries] == [known(full.iloc[:c]) for c in (1100, 1101, 1110)]
    assert calls[0] == log.OVERLAP_START and calls[-1] == full.time.iloc[1101]
    saved = pd.read_parquet(tmp_path / "BARS.parquet")
    pd.testing.assert_frame_equal(saved, full.iloc[1000:1110].reset_index(drop=True))
    assert "secret" not in (tmp_path / "STATUS.json").read_text() + (tmp_path / "LOG.jsonl").read_text()


def test_closed_market_logs_nothing(tmp_path, market):
    full, tape = market
    at, calls = runner(tmp_path, full, tape, frozen(tmp_path / "m"))
    assert at(1100, 40 * 3600)["result"] == "NO_NEW_BAR" and len(calls) == 1
    assert not (tmp_path / "LOG.jsonl").exists()


def test_changed_history_is_refused(tmp_path, market):
    full, tape = market
    full.loc[995, "volume"] += 1
    at, _ = runner(tmp_path, full, tape, frozen(tmp_path / "m"))
    with pytest.raises(ValueError, match="TAPE_OVERLAP"):
        at(1100)
    assert not (tmp_path / "BARS.parquet").exists()


def test_pages_join_and_forming_bar_is_dropped(monkeypatch):
    full = bars(12)
    monkeypatch.setattr(log, "PAGE", 5)
    starts = []

    def get(start, token):
        starts.append(start)
        rest = full[full.time >= start].iloc[:5]
        return body(rest, forming=len(rest) < 5)

    pd.testing.assert_frame_equal(log.fetch(full.time[0], "t", get=get), full.iloc[:11])
    assert starts == [full.time[0], full.time[5], full.time[10]]


def test_only_one_read_request_is_possible(monkeypatch):
    seen = []

    class Opener:
        def open(self, request, timeout):
            seen.append(request)
            if len(seen) == 2:
                raise urllib.error.HTTPError(request.full_url, 401, "no", {"Authorization": "secret"}, None)
            return io.BytesIO(b"{}")

    monkeypatch.setattr(log.urllib.request, "build_opener", lambda *a: Opener())
    start = pd.Timestamp("2026-07-01", tz="UTC")
    log.get(start, "secret")
    assert seen[0].get_method() == "GET" and seen[0].data is None
    assert seen[0].full_url.startswith(log.URL + "?granularity=M5&price=M&") and "secret" not in seen[0].full_url
    with pytest.raises(RuntimeError, match="^OANDA_HTTP_401$"):
        log.get(start, "secret")
    text = Path(log.__file__).read_text()
    assert text.count("https://") == 1 and "practice" in log.URL and not any(w in text for w in ("/orders", "/accounts", "/trades"))


def test_token_needs_practice(tmp_path):
    env = tmp_path / ".env"
    env.write_text('OANDA_ENV=practice\nexport OANDA_API_TOKEN="abc"\n')
    assert log.read_token(env) == "abc"
    env.write_text("OANDA_ENV=live\nOANDA_API_TOKEN=abc\n")
    with pytest.raises(ValueError, match="PRACTICE_TOKEN"):
        log.read_token(env)


def test_limit_is_one_bar():
    assert run.ISSUE_LIMIT_NS == model.BAR_NS and log.WAIT_SECONDS * 10**9 < run.ISSUE_LIMIT_NS
