"""One run of the forward log: read new closed XAU_USD M5 bars, then log one forecast.

Operator decision 26.12.2026. The only request this file can make is a GET of
XAU_USD M5 mid candles from the OANDA practice server. No account, order, M1 or
other instrument. A bar missed while the machine was off gets no forecast.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

URL = "https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/candles"
OVERLAP_START = pd.Timestamp("2026-06-30 12:00", tz="UTC")
PAGE = 5000
WAIT_SECONDS = 90
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read_token(path=ENV_FILE):
    values = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep:
            values[key.strip()] = value.strip().strip("\"'")
    model.need(values.get("OANDA_ENV", "practice").lower() == "practice" and values.get("OANDA_API_TOKEN"), "PRACTICE_TOKEN")
    return values["OANDA_API_TOKEN"]


def get(start, token):
    query = urllib.parse.urlencode(dict(granularity="M5", price="M", count=PAGE, includeFirst="true",
                                        **{"from": start.strftime("%Y-%m-%dT%H:%M:%SZ")}))
    request = urllib.request.Request(f"{URL}?{query}", headers={"Authorization": f"Bearer {token}"}, method="GET")
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"OANDA_HTTP_{error.code}") from None


def fetch(start, token, get=get):
    """Every complete bar from start. The bar still forming is dropped."""
    rows = []
    while True:
        body = get(start, token)
        model.need(body.get("instrument") == "XAU_USD" and body.get("granularity") == "M5", "RESPONSE")
        candles = body["candles"]
        rows += [(c["time"], *(float(c["mid"][k]) for k in "ohlc"), int(c["volume"])) for c in candles if c["complete"] is True]
        if len(candles) < PAGE:
            break
        start = pd.Timestamp(candles[-1]["time"]) + pd.Timedelta("5min")
    frame = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    frame["time"] = pd.to_datetime(frame.time, utc=True)
    return model.check_bars(frame) if len(frame) else frame


def join(tape, old, new):
    """Append only. The first download must repeat the last tape bars exactly."""
    if old is not None:
        model.need(new.empty or new.time.iloc[0] > old.time.iloc[-1], "OVERLAPPING_BARS")
        return old if new.empty else pd.concat([old, new], ignore_index=True)
    shared = tape[tape.time >= OVERLAP_START].reset_index(drop=True)
    again = new[new.time <= tape.time.iloc[-1]].reset_index(drop=True)
    columns = list(model.COLUMNS)
    model.need(len(shared) > 100 and len(shared) == len(again)
               and all((shared[k].to_numpy() == again[k].to_numpy()).all() for k in columns), "TAPE_OVERLAP")
    return new[new.time > tape.time.iloc[-1]].reset_index(drop=True)


def replace(path, write):
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def step(root, frozen, tape, token, *, fetch=fetch, now_ns=time.time_ns, sleep=time.sleep):
    path, log = root / "BARS.parquet", root / "LOG.jsonl"
    bars = pd.read_parquet(path) if path.exists() else None
    expected = pd.Timestamp(now_ns() // model.BAR_NS * model.BAR_NS - model.BAR_NS, tz="UTC")
    deadline = now_ns() + WAIT_SECONDS * 10**9
    while True:
        before = 0 if bars is None else len(bars)
        start = OVERLAP_START if bars is None else bars.time.iloc[-1] + pd.Timedelta("5min")
        bars = join(tape, bars, fetch(start, token))
        if len(bars) > before:
            replace(path, lambda p: bars.to_parquet(p, index=False))
        if bars.time.iloc[-1] >= expected or now_ns() >= deadline:
            break
        if expected - bars.time.iloc[-1] > pd.Timedelta("30min"):
            break  # market closed: do not keep asking
        sleep(5)
    status = dict(checked_ns=now_ns(), bars=len(bars), last_bar=str(bars.time.iloc[-1]))
    known = int(model.clock(bars)[-1]) + model.BAR_NS
    entries, _ = run.read_log(log)
    if now_ns() - known >= run.ISSUE_LIMIT_NS:
        status["result"] = "NO_NEW_BAR"
    elif entries and entries[-1]["known_ns"] >= known:
        status["result"] = "ALREADY_LOGGED"
    else:
        entry = run.issue(frozen, run.extend(tape, path), log, now_ns())
        status.update(result="LOGGED", call=entry["call"], p_up=entry["p_up"], delay_seconds=round((entry["issued_ns"] - known) / 1e9, 1))
    status["forecasts"] = len(entries) + (status["result"] == "LOGGED")
    replace(root / "STATUS.json", lambda p: p.write_text(json.dumps(status, indent=1) + "\n"))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True)
    with open(a.root / "LOCK", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(step(a.root, a.model, run.load_tape(), read_token())))


if __name__ == "__main__":
    main()
