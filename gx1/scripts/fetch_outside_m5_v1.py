"""Read closed five-minute bid, ask and mid prices for markets beside gold from the OANDA practice server, once.

The manifest fixes markets, times and folder before anything is asked for. Candles only: no account, order or other request
is made, no price is printed, an existing folder is never written to, and nothing from 1 July 2026 can be asked for.
"""

import argparse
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


def fetch(manifest, client, out):
    start, stop = scope(manifest)
    out.mkdir(parents=True, exist_ok=False)
    got = {}
    for m in manifest["markets"]:
        d = checked(client.get_candles_chunked(m, "M5", start, stop), start, stop)
        path = out / f"{m}_M5.parquet"
        d.to_parquet(path, index=False)
        got[m] = dict(rows=len(d), first=str(d.time.iloc[0]), last=str(d.time.iloc[-1]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(m, got[m]["rows"], got[m]["first"], got[m]["last"], flush=True)
    return got


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    a = parser.parse_args()
    raw = a.manifest.read_bytes()
    model.need(hashlib.sha256(raw).hexdigest() == a.sha256, "MANIFEST_CHANGED")
    from gx1.execution.oanda_client import OandaClient

    manifest, client = json.loads(raw), OandaClient.from_env(timeout=30)
    model.need(client.env == "practice", "PRACTICE_ONLY")
    out = Path(manifest["data_directory"])
    got = fetch(manifest, client, out)
    (out / "RECEIPT.json").write_text(json.dumps(dict(manifest=a.sha256, server="practice", account_read=False, orders=False, bars=got), indent=1) + "\n")


if __name__ == "__main__":
    main()
