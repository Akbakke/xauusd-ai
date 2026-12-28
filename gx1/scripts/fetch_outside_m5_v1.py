"""Read closed five-minute bid, ask and mid prices for markets beside gold from the OANDA practice server, once.

The manifest fixes markets, times and folder before anything is asked for. Candles only: no account, order or other request
is made, no price is printed, and nothing from 1 July 2026 can be asked for. Markets are read at the same time. A stopped fetch
goes on with the markets that are missing. Nothing is written over, and a folder with a receipt is never written to.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model

SCHEMA, SEALED = "gx1_outside_m5_manifest_v1", pd.Timestamp("2026-07-01", tz="UTC")
MARKETS = ("USB10Y_USD", "USD_JPY", "GBP_USD", "USD_CAD", "XAG_USD")
QUOTES = tuple(f"{s}_{k}" for s in ("bid", "ask") for k in ("open", "high", "low", "close"))
COLUMNS = ("time", "open", "high", "low", "close", *QUOTES, "volume")


def scope(manifest):
    model.need(manifest["schema"] == SCHEMA and manifest["granularity"] == "M5" and manifest["markets"] and set(manifest["markets"]) <= set(MARKETS), "MANIFEST")
    model.need(not any(manifest[k] for k in ("orders_allowed", "account_read_allowed", "spending_allowed")), "MANIFEST_SCOPE")
    start, stop = (pd.Timestamp(manifest[k]) for k in ("from_utc", "to_utc_exclusive"))
    model.need(start < stop <= SEALED, "MANIFEST_TIMES")
    return start, stop


def checked(frame, start, stop):
    d = frame.reset_index()
    d = d.rename(columns={d.columns[0]: "time"})[list(COLUMNS)]
    d["time"] = d.time.astype("datetime64[ns, UTC]")
    model.need(d.time.is_unique and d.time.is_monotonic_increasing and d.time.iloc[0] >= start and d.time.iloc[-1] < stop, "TIMES")
    model.need(np.isfinite(d[["open", "high", "low", "close", *QUOTES]].to_numpy(float)).all() and (d.ask_close >= d.bid_close).all(), "QUOTES")
    return d


def one(maker, start, stop, out, market):
    path = out / f"{market}_M5.parquet"
    if not path.exists():
        d = checked(maker().get_candles_chunked(market, "M5", start, stop), start, stop)
        part = path.with_suffix(".part")
        d.to_parquet(part, index=False)
        part.rename(path)
    d = checked(pd.read_parquet(path).set_index("time"), start, stop)
    return market, dict(rows=len(d), first=str(d.time.iloc[0]), last=str(d.time.iloc[-1]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def fetch(manifest, maker, out, each=map):
    """`maker` gives a price client, `each` runs the markets."""
    start, stop = scope(manifest)
    model.need(not (out / "RECEIPT.json").exists(), "ALREADY_FETCHED")
    out.mkdir(parents=True, exist_ok=True)
    return dict(each(partial(one, maker, start, stop, out), manifest["markets"]))


def practice():
    from gx1.execution.oanda_client import OandaClient

    client = OandaClient.from_env(timeout=30)
    model.need(client.env == "practice", "PRACTICE_ONLY")
    return client


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    a = parser.parse_args()
    raw = a.manifest.read_bytes()
    model.need(hashlib.sha256(raw).hexdigest() == a.sha256, "MANIFEST_CHANGED")
    manifest = json.loads(raw)
    practice()
    out = Path(manifest["data_directory"])
    with ProcessPoolExecutor(len(manifest["markets"])) as pool:
        got = fetch(manifest, practice, out, pool.map)
    print(json.dumps(got, indent=1))
    (out / "RECEIPT.json").write_text(json.dumps(dict(manifest=a.sha256, server="practice", account_read=False, orders=False, bars=got), indent=1) + "\n")


if __name__ == "__main__":
    main()
